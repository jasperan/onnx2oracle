"""Fuse tokenizer, transformer and pooling into one ONNX graph that Oracle can call from SQL.

Embedding models take one string and return a vector (``VECTOR_EMBEDDING``)::

    input: string[1] -> tokenizer -> transformer -> pooling -> L2 norm -> embedding: float32[dims]

Rerankers take a query and a document and return one score (``PREDICTION``)::

    query, document: string[1] -> tokenizers -> [CLS] q [SEP] d [SEP] -> transformer -> score: float32

The transformer itself is the ONNX file published in the HuggingFace repository. Every graph is compared with
:class:`onnx2oracle.reference.Reference` before it is returned, so one that disagrees with the original model never
reaches a database.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import struct
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, version_converter
from tokenizers import Tokenizer

from onnx2oracle import __version__
from onnx2oracle.graph import CONTRIB, IR_VERSION, ML, OPSETS, PREFIX, GraphBuilder
from onnx2oracle.hub import Repo, position_limit, transformer_file
from onnx2oracle.presets import EmbeddingSpec, ModelSpec, RerankerSpec
from onnx2oracle.reference import (
    MAX_SCORE_ERROR,
    MAX_VECTOR_ERROR,
    PROBE_QUERY,
    PROBES,
    Parity,
    Reference,
    compare_scores,
    compare_vectors,
    run_model,
    run_session,
)
from onnx2oracle.tokenization import Profile, UnsupportedModelError, add_model_inputs, tokenizer_family

logger = logging.getLogger(__name__)

CACHE_DIR_ENV = "ONNX2ORACLE_CACHE_DIR"
MAX_GRAPH_BYTES = 2**31 - 1
"""Protobuf's limit, which is also the documented limit of the BLOB form of LOAD_ONNX_MODEL."""

EMBEDDING_INPUT, EMBEDDING_OUTPUT = "input", "embedding"
"""The names LOAD_ONNX_MODEL assumes, so an exported file loads without any metadata."""
RERANKER_INPUTS, RERANKER_OUTPUT = ("query", "document"), "score"


class ParityError(RuntimeError):
    """The fused graph does not reproduce the original model."""


# --- Transformer ---------------------------------------------------------------------------------------


def main_output(model: onnx.ModelProto, task: str) -> str:
    """Name of the output to build on: token-level hidden states, or a reranker's logits."""
    outputs = list(model.graph.output)
    rank, preferred = (2, "logits") if task == "reranker" else (3, "last_hidden_state")
    for output in outputs:
        if output.name == preferred:
            return output.name
    for output in outputs:
        tensor = output.type.tensor_type
        if tensor.elem_type == TensorProto.FLOAT and len(tensor.shape.dim) == rank:
            return output.name
    raise UnsupportedModelError(
        f"The ONNX file has no rank-{rank} float output to use as {preferred}; it has "
        f"{', '.join(output.name for output in outputs) or 'none'}."
    )


def quantize_int8(source: Path, target: Path) -> Path:
    """Dynamic int8 quantization of the weights: about a quarter of the size, small loss of accuracy."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    big = source.stat().st_size + sum(f.stat().st_size for f in source.parent.glob("*_data")) > MAX_GRAPH_BYTES
    # It logs advice about static quantization on the root logger, which does not apply here.
    logging.disable(logging.WARNING)
    try:
        quantize_dynamic(
            source,
            target,
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
            per_channel=True,
            weight_type=QuantType.QInt8,
            use_external_data_format=big,
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        logging.disable(logging.NOTSET)
    return target


def _optimize(graph: bytes) -> bytes:
    """Apply ONNX Runtime's portable graph optimizations ahead of time, because Oracle does not apply any.

    Fused integer operators make int8 models about a third faster in the database. For fp32 the gain is within the
    noise, so those keep the publisher's graph.
    """
    from onnxruntime_extensions import get_library_path

    with tempfile.TemporaryDirectory(prefix="onnx2oracle-") as tmp:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        options.optimized_model_filepath = str(Path(tmp) / "optimized.onnx")
        options.register_custom_ops_library(get_library_path())
        ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
        model = onnx.load(options.optimized_model_filepath)
    used = {node.domain for node in model.graph.node}
    opsets = [entry for entry in model.opset_import if entry.domain in used]
    model.ClearField("opset_import")
    model.opset_import.extend(opsets)
    model.ir_version = IR_VERSION
    return model.SerializeToString()


def load_transformer(path: Path) -> onnx.ModelProto:
    """Read a transformer, with its external data, at the operator set version of the fused graph."""
    model = onnx.load(str(path))
    if model.ByteSize() > MAX_GRAPH_BYTES:
        raise UnsupportedModelError("The model is larger than 2 GB, Oracle's limit; use --precision int8.")
    opset = next(entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx"))
    if opset < OPSETS[""]:
        model = version_converter.convert_version(model, OPSETS[""])
    return model


def _fuse(
    transformer: onnx.ModelProto,
    b: GraphBuilder,
    model_inputs: dict[str, str],
    head: GraphBuilder,
    inputs: Sequence[str],
    output: tuple[str, str, list[int]],
) -> onnx.ModelProto:
    """Put *b* in front of the transformer and *head* behind it, in place, and return the combined model."""
    graph = transformer.graph
    required = [item.name for item in graph.input]
    unknown = sorted(set(required) - set(model_inputs))
    if unknown:
        raise UnsupportedModelError(f"The transformer needs inputs that text alone cannot provide: {unknown}.")
    used = {name for node in graph.node for name in (*node.input, *node.output)}
    assert not any(name.startswith(PREFIX) for name in used), "tensor name collision"

    # The transformer reads its inputs by their original names, so those names are given to our tensors.
    for name in required:
        b.nodes.append(helper.make_node("Identity", [model_inputs[name]], [name], name=f"{PREFIX}{name}"))
    produced, name, shape = output
    head.nodes.append(helper.make_node("Identity", [produced], [name], name=f"{PREFIX}{name}"))

    nodes = [*b.nodes, *graph.node, *head.nodes]
    graph.ClearField("node")
    graph.node.extend(nodes)
    graph.initializer.extend([*b.initializers, *head.initializers])
    graph.ClearField("input")
    graph.input.extend(helper.make_tensor_value_info(item, TensorProto.STRING, [1]) for item in inputs)
    graph.ClearField("output")
    graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    graph.ClearField("value_info")  # shapes recorded for a dynamic batch; the batch is now always 1

    opsets = {entry.domain or "": entry.version for entry in transformer.opset_import}
    opsets.pop("ai.onnx", None)
    opsets = {**opsets, CONTRIB: OPSETS[CONTRIB], ML: max(OPSETS[ML], opsets.get(ML, 0))}
    transformer.ClearField("opset_import")
    transformer.opset_import.extend(helper.make_opsetid(domain, version) for domain, version in opsets.items())
    transformer.ir_version = IR_VERSION
    transformer.producer_name = "onnx2oracle"
    transformer.producer_version = __version__
    return transformer


def embedding_graph(
    spec: EmbeddingSpec, transformer: onnx.ModelProto, b: GraphBuilder, model_inputs: dict[str, str]
) -> bytes:
    """Fuse the tokenizer that *b* built, whose results are *model_inputs*, with the transformer and pooling."""
    hidden = main_output(transformer, spec.task)
    head = _HeadBuilder()
    # The batch is a single text without padding, so an unmasked mean equals the attention-masked mean.
    if spec.pooling == "mean":
        pooled = head.op("ReduceMean", hidden, head.ints(1), keepdims=0)
    else:
        pooled = head.op("Gather", hidden, head.scalar(0), axis=1)
    if spec.normalize:
        pooled = head.op("LpNormalization", pooled, axis=-1, p=2)
    vector = head.op("Squeeze", pooled, head.ints(0))
    model = _fuse(transformer, b, model_inputs, head, [EMBEDDING_INPUT], (vector, EMBEDDING_OUTPUT, [spec.dims]))
    return model.SerializeToString()


def _embedding_graph(spec: EmbeddingSpec, repo: Repo, transformer: onnx.ModelProto, profile: Profile) -> bytes:
    b = GraphBuilder()
    model_inputs = add_model_inputs(b, repo.tokenizer(), [EMBEDDING_INPUT], spec.max_length, profile)
    return embedding_graph(spec, transformer, b, model_inputs)


def _reranker_graph(spec: RerankerSpec, repo: Repo, transformer: onnx.ModelProto, profile: Profile) -> bytes:
    logits = main_output(transformer, spec.task)
    b, head = GraphBuilder(), _HeadBuilder()
    model_inputs = add_model_inputs(b, repo.tokenizer(), list(RERANKER_INPUTS), spec.max_length, profile)
    score = head.op("Reshape", logits, head.array(np.zeros([0], dtype=np.int64)))
    return _fuse(transformer, b, model_inputs, head, RERANKER_INPUTS, (score, RERANKER_OUTPUT, [])).SerializeToString()


class _HeadBuilder(GraphBuilder):
    """Builder for the nodes after the transformer; its tensor names must differ from the ones in front."""

    def _fresh(self, hint: str) -> str:
        return super()._fresh(f"head/{hint}")


# --- Parity with the original model ----------------------------------------------------------------------


def transformer_for(spec: ModelSpec, repo: Repo, workdir: Path) -> Path:
    """The transformer's ONNX file in the precision of *spec*."""
    source = transformer_file(repo, spec.task, workdir)
    return quantize_int8(source, workdir / "int8.onnx") if spec.precision == "int8" else source


def reference_for(spec: ModelSpec, repo: Repo, source: Path) -> Reference:
    """The original model, run without onnx2oracle's graph. *source* is the transformer's ONNX file."""
    output = main_output(onnx.load(str(source), load_external_data=False), spec.task)
    return Reference(spec, repo.tokenizer(), source, output)


def split_probes(profile: Profile, tokenizer: Tokenizer) -> tuple[list[str], list[str]]:
    """The probe texts that a graph has to reproduce, and those its tokenizer is known to get wrong.

    The second list is empty except for WordPiece models in the ``compat`` profile, whose tokenizer op is only right
    for Western European text.
    """
    if profile == "exact" or tokenizer_family(tokenizer) != "wordpiece":
        return list(PROBES), []
    promised, other = [], []
    for text in PROBES:
        western = all(ord(ch) < 0x100 for ch in text)
        (promised if western else other).append(text)
    return promised, other


def check_parity(spec: ModelSpec, graph: bytes, reference: Reference, texts: Sequence[str] = PROBES) -> Parity:
    """Run the fused graph and the original model on the same texts, and raise if they disagree."""
    session = run_session(graph, custom_ops=True)
    if isinstance(spec, EmbeddingSpec):
        actual = [run_model(session, {EMBEDDING_INPUT: np.array([text])}, EMBEDDING_OUTPUT) for text in texts]
        parity = compare_vectors(texts, actual, [reference.embed(text) for text in texts])
        limit = MAX_VECTOR_ERROR
    else:
        query, document = RERANKER_INPUTS
        scores = [
            float(run_model(session, {query: np.array([PROBE_QUERY]), document: np.array([text])}, RERANKER_OUTPUT))
            for text in texts
        ]
        parity = compare_scores(texts, scores, [reference.score(PROBE_QUERY, text) for text in texts])
        limit = MAX_SCORE_ERROR
    if not parity.within(limit):
        raise ParityError(
            f"The graph built for {spec.hf_repo} does not reproduce the original model: it is off by "
            f"{parity.worst_difference:.2g} on {parity.worst_text[:60]!r}. Please report it."
        )
    return parity


def int8_cost(spec: ModelSpec, repo: Repo, quantized: Reference, texts: Sequence[str]) -> float:
    """Lowest cosine similarity between the vectors of the quantized transformer and those of the original."""
    full = dataclasses.replace(spec, precision="fp32")
    with tempfile.TemporaryDirectory(prefix="onnx2oracle-") as tmp:
        original = reference_for(full, repo, transformer_file(repo, spec.task, Path(tmp)))
        expected = [original.embed(text) for text in texts]
    return compare_vectors(texts, [quantized.embed(text) for text in texts], expected).worst_cosine


# --- Build and cache ---------------------------------------------------------------------------------------


def cache_dir() -> Path:
    override = os.environ.get(CACHE_DIR_ENV)
    return Path(override).expanduser() if override else Path.home() / ".onnx2oracle" / "cache"


_HEADER = struct.Struct("<32sd")
"""SHA-256 of the graph, and the cosine similarity of an int8 model to the original (NaN for others)."""


@dataclass(frozen=True)
class Built:
    """A graph that reproduced the original model."""

    graph: bytes
    western_only: bool
    """Whether that was only required for Western European text (see :func:`split_probes`)."""
    fp32_cosine: float | None = None
    """For int8, the lowest cosine similarity to the fp32 model: what quantization costs."""
    reused: bool = False
    """Whether it came from the cache, so that the comparison happened in an earlier run."""


def _cache_file(spec: ModelSpec, profile: Profile) -> Path:
    fields = dataclasses.asdict(spec)
    for name in ("oracle_name", "approx_size_mb"):  # neither changes the graph
        del fields[name]
    sources = hashlib.sha256()
    for module in ("graph.py", "hub.py", "pipeline.py", "reference.py", "tokenization.py"):
        sources.update((Path(__file__).parent / module).read_bytes())
    key = {
        "spec": fields,
        "profile": profile,
        "sources": sources.hexdigest(),
        "libraries": {name: metadata.version(name) for name in ("onnx", "onnxruntime", "tokenizers")},
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return cache_dir() / f"{re.sub(r'[^A-Za-z0-9._-]', '_', spec.hf_repo)}-{spec.precision}-{digest}.graph"


def _store(path: Path, built: Built) -> None:
    """Write atomically, with a header to check the file by. A cache that cannot be written never fails the build."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
            tmp.write(_HEADER.pack(hashlib.sha256(built.graph).digest(), built.fp32_cosine or float("nan")))
            tmp.write(built.graph)
        try:
            os.replace(tmp.name, path)
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(tmp.name)
            raise
    except OSError as exc:
        logger.warning("Could not write the build cache %s: %s", path, exc)


def _cached(path: Path, western_only: bool) -> Built | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    graph = data[_HEADER.size :]
    if len(data) < _HEADER.size or _HEADER.unpack_from(data)[0] != hashlib.sha256(graph).digest():
        logger.warning("The cached graph %s is damaged; building it again", path)
        return None
    cosine = _HEADER.unpack_from(data)[1]
    return Built(graph, western_only, None if math.isnan(cosine) else cosine, reused=True)


def build(
    spec: ModelSpec, *, profile: Profile = "exact", hf_cache: Path | None = None, use_cache: bool = True
) -> Built:
    """Fuse the model described by *spec* and compare it with the original.

    *profile* is ``"exact"`` for Oracle AI Database 23.26.3 and later, ``"compat"`` for older releases (it only
    differs for WordPiece models, see :mod:`onnx2oracle.tokenization`). The result is cached on disk.
    """
    if spec.precision == "int8" and isinstance(spec, RerankerSpec):
        raise UnsupportedModelError("int8 moves reranker scores by several points, so rerankers are fp32 only.")
    repo = Repo.resolve(spec.hf_repo, spec.revision, hf_cache)
    spec = dataclasses.replace(spec, revision=repo.commit)
    limit = position_limit(repo.json("config.json"))
    if limit and spec.max_length > limit:
        raise UnsupportedModelError(f"{spec.hf_repo} reads at most {limit} tokens, not {spec.max_length}.")
    promised, other = split_probes(profile, repo.tokenizer())
    cached = _cache_file(spec, profile)
    if use_cache and (reused := _cached(cached, western_only=bool(other))):
        return reused

    with tempfile.TemporaryDirectory(prefix="onnx2oracle-") as tmp:
        source = transformer_for(spec, repo, Path(tmp))
        reference = reference_for(spec, repo, source)
        transformer = load_transformer(source)
        if isinstance(spec, EmbeddingSpec):
            graph = _embedding_graph(spec, repo, transformer, profile)
        else:
            graph = _reranker_graph(spec, repo, transformer, profile)
        del transformer
        if spec.precision == "int8":
            graph = _optimize(graph)
        check_parity(spec, graph, reference, promised)
        fp32_cosine = None
        if spec.precision == "int8":
            fp32_cosine = int8_cost(spec, repo, reference, promised)
    built = Built(graph, western_only=bool(other), fp32_cosine=fp32_cosine)
    if use_cache:
        _store(cached, built)
    return built
