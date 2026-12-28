# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "onnx2oracle",
#   "sentence-transformers>=5",
#   "torch>=2.6",
#   "pyarrow>=16",
# ]
#
# [tool.uv.sources]
# onnx2oracle = { path = ".." }
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Measure models inside Oracle AI Database against sentence-transformers.

    ORACLE_DSN=user/password@host:port/service uv run benchmarks/run.py

Five measurements, all written to benchmarks/results.json:

* drift: one sentence in 11 languages, embedded in Oracle by models that were converted in three ways, compared with
  the original model. The other two are onnxruntime-extensions' gen_processing_models with its defaults, and, for
  all-MiniLM-L12-v2, the file that Oracle publishes.
* retrieval: NDCG@10 on BEIR SciFact. Documents are embedded with VECTOR_EMBEDDING and searched with
  VECTOR_DISTANCE; the baseline runs the same model in sentence-transformers (PyTorch) and NumPy.
* reranking: the top 20 of the first model reordered with PREDICTION, against sentence-transformers' CrossEncoder.
* speed: SciFact abstracts per second, embedded or reranked by one session. Best of three runs.
* memory: process memory each session needs, with and without --share-weights.

The script creates tables called O2O_BENCH_* and models called O2O_BENCH_*, and drops them at the end.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import os
import platform
import time
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import oracledb
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from onnx import TensorProto, helper
from tokenizers import Tokenizer

from onnx2oracle.connection import DSN, resolve_dsn
from onnx2oracle.graph import CONTRIB, GraphBuilder
from onnx2oracle.hub import Repo, transformer_file
from onnx2oracle.loader import SharedWeightsError, drop_model, find_model, list_models, load_model, supported_profile
from onnx2oracle.pipeline import build, embedding_graph, load_transformer, reference_for
from onnx2oracle.presets import PRESETS, EmbeddingSpec
from onnx2oracle.reference import run_session
from onnx2oracle.verify import embed_texts, score_pairs

HERE = Path(__file__).parent
EMBEDDERS = {
    "all-MiniLM-L6-v2": ("", ""),
    "bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "all-mpnet-base-v2": ("", ""),
    "multilingual-e5-small": ("query: ", "passage: "),
}
"""Preset -> (query prompt, document prompt), as each model card asks for."""
RERANKER = "ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20
THREADS = 6
PREFIX = f"O2O_BENCH_{os.getpid()}_"
DOCS, VECTORS = f"{PREFIX}DOCS", f"{PREFIX}VECTORS"


# --- Data ----------------------------------------------------------------------------------------------


def _parquet(repo: str, folder: str) -> list[dict]:
    files = [
        f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(folder) and f.endswith(".parquet")
    ]
    return [row for f in files for row in pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist()]


def load_scifact() -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Documents, test queries and relevance judgments."""
    documents = {}
    for row in _parquet("BeIR/scifact", "corpus"):
        text = f"{row['title']} {row['text']}".strip()
        # A VARCHAR2 column holds 4,000 bytes. Both sides get the same text, and it is past every model's limit.
        documents[str(row["_id"])] = text.encode()[:4000].decode(errors="ignore")
    judgments: dict[str, dict[str, int]] = defaultdict(dict)
    qrels = hf_hub_download("BeIR/scifact-qrels", "test.tsv", repo_type="dataset")
    for line in Path(qrels).read_text().splitlines()[1:]:
        query, document, relevance = line.split("\t")
        judgments[query][document] = int(relevance)
    queries = {
        str(row["_id"]): row["text"] for row in _parquet("BeIR/scifact", "queries") if str(row["_id"]) in judgments
    }
    return documents, queries, dict(judgments)


def ndcg_at_10(rankings: dict[str, list[str]], judgments: dict[str, dict[str, int]]) -> float:
    total = 0.0
    for query, relevant in judgments.items():
        gain = sum(relevant.get(doc, 0) / math.log2(rank + 2) for rank, doc in enumerate(rankings[query][:10]))
        ideal = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(sorted(relevant.values(), reverse=True)[:10]))
        total += gain / ideal
    return total / len(judgments)


# --- Oracle side ----------------------------------------------------------------------------------------


def _drop_table(conn: oracledb.Connection, table: str) -> None:
    conn.cursor().execute(f"DROP TABLE IF EXISTS {table} PURGE")


def install(conn: oracledb.Connection, preset: str, precision: str = "fp32", shared: bool = False) -> str:
    name = f"{PREFIX}{'S' if shared else 'M'}"
    if find_model(conn, name):
        drop_model(conn, name)
    spec = dataclasses.replace(PRESETS[preset], oracle_name=name, precision=precision)
    profile = supported_profile(conn)
    load_model(conn, build(spec, profile=profile).graph, spec, profile=profile, shared_weights=shared)
    return name


def create_corpus(conn: oracledb.Connection, documents: dict[str, str]) -> None:
    _drop_table(conn, DOCS)
    cur = conn.cursor()
    cur.execute(f"CREATE TABLE {DOCS} (id VARCHAR2(20) PRIMARY KEY, body VARCHAR2(4000))")
    cur.setinputsizes(None, 4000)
    cur.executemany(f"INSERT INTO {DOCS} VALUES (:1, :2)", list(documents.items()))
    conn.commit()


def search_in_oracle(
    conn: oracledb.Connection, model: str, prompts: tuple[str, str], queries: dict[str, str]
) -> tuple[dict[str, list[str]], np.ndarray, float]:
    """Rankings, document vectors (ordered by id) and seconds spent embedding the corpus. Everything is SQL."""
    cur = conn.cursor()
    _drop_table(conn, VECTORS)
    started = time.perf_counter()
    cur.execute(
        f"CREATE TABLE {VECTORS} AS SELECT id, "
        f"VECTOR_EMBEDDING({model} USING '{prompts[1]}' || SUBSTRB(body, 1, {4000 - len(prompts[1])}) AS DATA) AS v "
        f"FROM {DOCS}"
    )
    seconds = time.perf_counter() - started
    rankings = {}
    for query_id, text in queries.items():
        cur.execute(
            f"""SELECT id FROM {VECTORS}
                ORDER BY VECTOR_DISTANCE(v, (SELECT VECTOR_EMBEDDING({model} USING :q AS DATA)), COSINE)
                FETCH FIRST 100 ROWS ONLY""",
            q=prompts[0] + text,
        )
        rankings[query_id] = [doc for (doc,) in cur.fetchall()]
    cur.arraysize = 1000
    cur.execute(f"SELECT v FROM {VECTORS} ORDER BY id")
    vectors = np.array([np.asarray(v, dtype=np.float32) for (v,) in cur.fetchall()])
    return rankings, vectors, seconds


# --- sentence-transformers side ---------------------------------------------------------------------------


def search_with_sentence_transformers(
    preset: str, prompts: tuple[str, str], documents: dict[str, str], queries: dict[str, str]
) -> tuple[dict[str, list[str]], np.ndarray]:
    ids = sorted(documents)
    cached = HERE / ".cache" / f"{preset}-{PRESETS[preset].revision}.npz"
    if not cached.exists():
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(THREADS)
        spec = PRESETS[preset]
        model = SentenceTransformer(spec.hf_repo, revision=spec.revision, device="cpu")
        texts = [(prompts[1] + documents[i]).encode()[:4000].decode(errors="ignore") for i in ids]
        options = {"normalize_embeddings": True, "batch_size": 16, "prompt": "", "show_progress_bar": False}
        cached.parent.mkdir(exist_ok=True)
        np.savez(
            cached,
            documents=model.encode(texts, **options),
            queries=model.encode([prompts[0] + text for text in queries.values()], **options),
        )
    stored = np.load(cached)
    vectors = stored["documents"]
    order = np.argsort(-(stored["queries"] @ vectors.T), axis=1, kind="stable")[:, :100]
    return {query: [ids[j] for j in row] for query, row in zip(queries, order, strict=True)}, vectors


# --- Measurements -------------------------------------------------------------------------------------------


SENTENCES = {
    "English": "The library opens at nine in the morning.",
    "Spanish": "La biblioteca abrirá mañana a las nueve de la mañana.",
    "French": "La bibliothèque rouvrira à neuf heures après l'été.",
    "Portuguese": "A biblioteca abrirá amanhã às nove da manhã.",
    "German": "Die Bücherei öffnet morgen früh um neun für Schüler.",
    "Polish": "Biblioteka zostanie otwarta jutro o dziewiątej rano, proszę przyjść później.",
    "Czech": "Knihovna se otevře zítra ráno v devět hodin.",
    "Turkish": "Kütüphane yarın sabah saat dokuzda açılacak.",
    "Vietnamese": "Thư viện sẽ mở cửa lúc chín giờ sáng ngày mai.",
    "Hindi": "पुस्तकालय कल सुबह नौ बजे खुलेगा।",
    "Korean": "도서관은 내일 아침 아홉 시에 문을 엽니다.",
}
DRIFT_MODELS = ("all-MiniLM-L12-v2", "all-MiniLM-L6-v2", "bge-small-en-v1.5")
ORACLE_PREBUILT = {
    # https://blogs.oracle.com/machinelearning/use-our-prebuilt-onnx-model-now-available-for-embedding-generation-in-oracle-database-23ai
    "all-MiniLM-L12-v2": "https://adwc4pm.objectstorage.us-ashburn-1.oci.customer-oci.com/p/"
    "TtH6hL2y25EypZ0-rrczRZ1aXp7v1ONbRBfCiT-BDBN8WLKQ3lgyW6RxCfIFLdA6/n/adwc4pm/b/OML-ai-models/o/"
    "all_MiniLM_L12_v2_augmented.zip"
}


def _load_foreign(conn: oracledb.Connection, graph: bytes, suffix: str) -> str:
    """Register a graph that onnx2oracle did not build, with Oracle's defaults."""
    name = f"{PREFIX}{suffix}"
    cur = conn.cursor()
    cur.setinputsizes(graph=oracledb.DB_TYPE_BLOB)
    cur.execute("BEGIN DBMS_VECTOR.LOAD_ONNX_MODEL(:name, :graph); END;", name=name, graph=graph)
    return name


def _with_default_tokenizer(spec: EmbeddingSpec, repo: Repo, source: Path) -> tuple[bytes, Tokenizer]:
    """The model behind the tokenizer that gen_processing_models produces, as most tutorials build it."""
    from onnxruntime_extensions import gen_processing_models
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo, revision=repo.commit)
    node = next(n for n in gen_processing_models(tokenizer, pre_kwargs={})[0].graph.node if "Tokenizer" in n.op_type)
    b = GraphBuilder()
    attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    ids = b.op(node.op_type, "input", domain=CONTRIB, outputs=3, **attributes)
    ids = b.op("Slice", ids, b.ints(0), b.ints(spec.max_length), b.ints(0))
    batch = b.op("Unsqueeze", ids, b.ints(0))
    shape = b.op("Shape", batch)
    inputs = {
        "input_ids": batch,
        "attention_mask": b.op("ConstantOfShape", shape, value=helper.make_tensor("one", TensorProto.INT64, [1], [1])),
        "token_type_ids": b.op("ConstantOfShape", shape, value=helper.make_tensor("nil", TensorProto.INT64, [1], [0])),
    }
    return embedding_graph(spec, load_transformer(source), b, inputs), repo.tokenizer()


def measure_drift(conn: oracledb.Connection) -> list[dict]:
    rows, artwork = [], {}
    texts = list(SENTENCES.values())
    for preset in DRIFT_MODELS:
        spec = PRESETS[preset]
        assert isinstance(spec, EmbeddingSpec)
        repo = Repo.resolve(spec.hf_repo, spec.revision)
        source = transformer_file(repo, spec.task, HERE)
        reference = reference_for(spec, repo, source)
        default_graph, tokenizer = _with_default_tokenizer(spec, repo, source)
        converted = {
            "onnx2oracle": embed_texts(conn, install(conn, preset), texts),
            "extensions": embed_texts(conn, _load_foreign(conn, default_graph, "E"), texts),
        }
        drop_model(conn, f"{PREFIX}E")
        if preset in ORACLE_PREBUILT:
            with urllib.request.urlopen(ORACLE_PREBUILT[preset]) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            graph = next(archive.read(name) for name in archive.namelist() if name.endswith(".onnx"))
            converted["oracle_prebuilt"] = embed_texts(conn, _load_foreign(conn, graph, "O"), texts)
            drop_model(conn, f"{PREFIX}O")
        for i, (language, text) in enumerate(SENTENCES.items()):
            original = reference.embed(text)
            cosines = {
                name: round(float(vectors[i] @ original / np.linalg.norm(vectors[i]) / np.linalg.norm(original)), 6)
                for name, vectors in converted.items()
            }
            rows.append({"model": preset, "language": language, **cosines})
            if preset == DRIFT_MODELS[0] and language in ("English", "German"):
                vectors = {"original": original, **{name: found[i] for name, found in converted.items()}}
                artwork[language] = {"text": text} | {k: [round(float(x), 5) for x in v] for k, v in vectors.items()}
                default = _default_tokens(default_graph, text)
                artwork[language]["tokens"] = tokenizer.encode(text).tokens
                artwork[language]["extensions_tokens"] = [tokenizer.id_to_token(token) for token in default]
        print(*(row for row in rows if row["model"] == preset), sep="\n", flush=True)
    (HERE / "vectors.json").write_text(json.dumps(artwork, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def _default_tokens(graph: bytes, text: str) -> list[int]:
    model = onnx.load_from_string(graph)
    ids = next(node.output[0] for node in model.graph.node if node.op_type.endswith("Tokenizer"))
    model.graph.output.append(helper.make_tensor_value_info(ids, TensorProto.INT64, [None]))
    session = run_session(model.SerializeToString(), custom_ops=True)
    return session.run([ids], {"input": np.array([text])})[0].tolist()


def measure_retrieval(conn: oracledb.Connection, documents, queries, judgments, rows: list[dict], save) -> None:
    done = {(row["model"], row["precision"]) for row in rows}
    for preset, prompts in EMBEDDERS.items():
        baseline, expected = search_with_sentence_transformers(preset, prompts, documents, queries)
        for precision in ("fp32", "int8"):
            if (preset, precision) in done:
                continue
            model = install(conn, preset, precision)
            rankings, vectors, seconds = search_in_oracle(conn, model, prompts, queries)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            cosines = (vectors * expected).sum(axis=1)
            rows.append(
                {
                    "model": preset,
                    "precision": precision,
                    "ndcg10_oracle": round(ndcg_at_10(rankings, judgments), 4),
                    "ndcg10_sentence_transformers": round(ndcg_at_10(baseline, judgments), 4),
                    "same_top10": round(float(np.mean([rankings[q][:10] == baseline[q][:10] for q in queries])), 4),
                    "min_cosine": round(float(cosines.min()), 7),
                    "mean_cosine": round(float(cosines.mean()), 7),
                    "documents_per_second": round(len(documents) / seconds, 1),
                }
            )
            print(rows[-1], flush=True)
            save()


def measure_reranking(conn: oracledb.Connection, documents, queries, judgments) -> dict:
    import torch
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(THREADS)
    retriever = install(conn, "all-MiniLM-L6-v2")
    first_stage, _, _ = search_in_oracle(conn, retriever, EMBEDDERS["all-MiniLM-L6-v2"], queries)
    spec = PRESETS[RERANKER]
    model = install(conn, RERANKER)
    baseline = CrossEncoder(spec.hf_repo, revision=spec.revision, device="cpu")
    in_oracle, in_python, worst = {}, {}, 0.0
    started = time.perf_counter()
    scores = {
        q: score_pairs(conn, model, queries[q], [documents[d] for d in first_stage[q][:CANDIDATES]]) for q in queries
    }
    seconds = time.perf_counter() - started
    for query, values in scores.items():
        candidates = first_stage[query][:CANDIDATES]
        expected = baseline.predict([(queries[query], documents[d]) for d in candidates])
        worst = max(worst, float(np.abs(np.array(values) - expected).max()))
        in_oracle[query] = [candidates[i] for i in np.argsort(-np.array(values), kind="stable")]
        in_python[query] = [candidates[i] for i in np.argsort(-expected, kind="stable")]
    return {
        "model": RERANKER,
        "candidates": CANDIDATES,
        "ndcg10_before": round(ndcg_at_10(first_stage, judgments), 4),
        "ndcg10_oracle": round(ndcg_at_10(in_oracle, judgments), 4),
        "ndcg10_sentence_transformers": round(ndcg_at_10(in_python, judgments), 4),
        "max_score_difference": round(worst, 6),
        "pairs_per_second": round(len(queries) * CANDIDATES / seconds, 1),
    }


def measure_sessions(dsn: DSN, conn: oracledb.Connection) -> list[dict]:
    """Memory per session after its first embedding, for the default and the shared layout."""
    rows = []
    for shared in (False, True):
        try:
            model = install(conn, "all-MiniLM-L6-v2", shared=shared)
        except SharedWeightsError as exc:
            print(f"skipping shared weights: {exc}")
            continue
        sessions = [dsn.connect() for _ in range(8)]
        try:
            ids = []
            for session in sessions:
                cur = session.cursor()
                cur.execute(
                    "SELECT p.pga_alloc_mem FROM v$session s JOIN v$process p ON p.addr = s.paddr "
                    "WHERE s.sid = SYS_CONTEXT('userenv', 'sid')"
                )
                before = cur.fetchone()[0]
                cur.execute(f"SELECT VECTOR_EMBEDDING({model} USING 'hello' AS DATA) FROM dual").fetchall()
                cur.execute(
                    "SELECT p.pga_alloc_mem FROM v$session s JOIN v$process p ON p.addr = s.paddr "
                    "WHERE s.sid = SYS_CONTEXT('userenv', 'sid')"
                )
                ids.append((cur.fetchone()[0] - before) / 1e6)
            rows.append(
                {"shared_weights": shared, "sessions": len(ids), "mb_per_session": round(float(np.median(ids)), 1)}
            )
        finally:
            for session in sessions:
                session.close()
        print(rows[-1], flush=True)
        drop_model(conn, model)
    return rows


def measure_speed(conn: oracledb.Connection, documents: dict[str, str], queries: dict[str, str]) -> list[dict]:
    """How long SciFact abstracts take in one session."""
    texts = list(documents.values())[:100]
    tokenizer = Repo.resolve(PRESETS["all-MiniLM-L6-v2"].hf_repo, PRESETS["all-MiniLM-L6-v2"].revision).tokenizer()
    tokens = round(float(np.mean([len(tokenizer.encode(text).ids) for text in texts])))
    question = next(iter(queries.values()))
    rows = []

    def record(model: str, precision: str, run: Callable[[], object]) -> None:
        run()  # the first call loads the model into the session
        seconds = []
        for _ in range(3):
            started = time.perf_counter()
            run()
            seconds.append(time.perf_counter() - started)
        rate = round(len(texts) / min(seconds), 1)
        rows.append({"model": model, "precision": precision, "tokens": tokens, "per_second": rate})
        print(rows[-1], [round(s, 1) for s in seconds], flush=True)

    for preset in EMBEDDERS:
        for precision in ("fp32", "int8"):
            name = install(conn, preset, precision)
            record(preset, precision, lambda name=name: embed_texts(conn, name, texts))
    reranker = install(conn, RERANKER)
    record(RERANKER, "fp32", lambda: score_pairs(conn, reranker, question, texts))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument(
        "--only", choices=["drift", "retrieval", "reranking", "speed", "memory"], help="Update one part."
    )
    parser.add_argument("--resume", action="store_true", help="Keep the retrieval rows that are already there.")
    args = parser.parse_args()
    dsn = resolve_dsn(cli_dsn=None, target=None, default_local=True)
    results: dict[str, Any] = {}

    def stored() -> dict[str, Any]:
        return json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}

    def save() -> None:
        text = json.dumps(stored() | results, indent=2, ensure_ascii=False)
        args.output.write_text(text + "\n", encoding="utf-8")

    with dsn.connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT banner_full FROM v$version")
        banner = cur.fetchone()[0].splitlines()[-1]
        cur.execute("SELECT value FROM v$parameter WHERE name = 'cpu_count'")
        results["environment"] = {
            "database": banner,
            "database_cpu_count": int(cur.fetchone()[0]),
            "cpu": next(
                (
                    line.split(":")[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                platform.processor(),
            ),
            "date": time.strftime("%Y-%m-%d"),
        }
        try:
            if args.only in (None, "drift"):
                results["drift"] = measure_drift(conn)
            if args.only in (None, "memory"):
                results["memory"] = measure_sessions(dsn, conn)
            if args.only in (None, "speed"):
                documents, queries, _ = load_scifact()
                results["speed"] = measure_speed(conn, documents, queries)
            if args.only in (None, "retrieval", "reranking"):
                documents, queries, judgments = load_scifact()
                results["dataset"] = {"name": "BEIR SciFact", "documents": len(documents), "queries": len(queries)}
                create_corpus(conn, documents)
                if args.only != "reranking":
                    results["retrieval"] = stored().get("retrieval", []) if args.resume else []
                    measure_retrieval(conn, documents, queries, judgments, results["retrieval"], save)
                if args.only != "retrieval":
                    results["reranking"] = measure_reranking(conn, documents, queries, judgments)
                    print(results["reranking"])
        finally:
            for table in (DOCS, VECTORS):
                _drop_table(conn, table)
            for model in list_models(conn):
                if model.name.startswith(PREFIX):
                    drop_model(conn, model.name)
    save()


if __name__ == "__main__":
    main()
