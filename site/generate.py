"""Rewrite the generated tables in README.md and docs/*.md from the code and the benchmark results.

    uv run site/generate.py           # update the files
    uv run site/generate.py --check   # fail if they are out of date (CI)

A table lives between <!-- generated:NAME --> and <!-- /generated -->.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from typer.main import get_command

from onnx2oracle.cli import app
from onnx2oracle.presets import PRESETS, EmbeddingSpec

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
MIT = {"bge-small-en-v1.5", "bge-base-en-v1.5", "multilingual-e5-small"}
"""Presets under the MIT license, by their model cards; the others are under Apache 2.0."""
LANGUAGES = {
    "multilingual-e5-small": "94 languages",
    "paraphrase-multilingual-MiniLM-L12-v2": "50+ languages",
}
BLOCK = re.compile(r"(<!-- generated:([\w-]+) -->\n).*?(<!-- /generated -->)", re.DOTALL)


def table(header: Iterable[str], rows: Iterable[Iterable[object]], right: Iterable[int] = ()) -> str:
    header, right = list(header), set(right)
    lines = [
        "|" + "|".join(header) + "|",
        "|" + "|".join("--:" if i in right else "---" for i in range(len(header))) + "|",
    ]
    lines += ["|" + "|".join(str(cell) for cell in row) + "|" for row in rows]
    return "\n".join(lines) + "\n"


def presets() -> str:
    def link(name: str, repo: str) -> str:
        return f"[`{name}`](https://huggingface.co/{repo})"

    embedders, rerankers = [], []
    for name, spec in PRESETS.items():
        common = (f"{spec.max_length:,}", f"{spec.approx_size_mb:,} MB", LANGUAGES.get(name, "English"))
        common += ("MIT" if name in MIT else "Apache 2.0",)
        if isinstance(spec, EmbeddingSpec):
            embedders.append((link(name, spec.hf_repo), spec.dims, *common))
        else:
            rerankers.append((link(name, spec.hf_repo), *common))
    return (
        table(["Embedding model", "Dimensions", "Max tokens", "Size", "Languages", "License"], embedders, (1, 2, 3))
        + "\n"
        + table(["Reranker", "Max tokens", "Size", "Languages", "License"], rerankers, (1, 2))
    )


def drift() -> str:
    rows = [row for row in RESULTS["drift"] if "oracle_prebuilt" in row]
    return table(
        ["Language", "onnxruntime-extensions", "Oracle's prebuilt model", "onnx2oracle"],
        (
            (r["language"], f"{r['extensions']:.3f}", f"{r['oracle_prebuilt']:.3f}", f"{r['onnx2oracle']:.6f}")
            for r in rows
        ),
        (1, 2, 3),
    )


def drift_all() -> str:
    by = {(row["model"], row["language"]): row for row in RESULTS["drift"]}
    models = list(dict.fromkeys(model for model, _ in by))
    return table(
        ["Language", *(f"{model}, extensions" for model in models), f"{models[0]}, Oracle", "onnx2oracle, all three"],
        (
            (
                language,
                *(f"{by[model, language]['extensions']:.3f}" for model in models),
                f"{by[models[0], language]['oracle_prebuilt']:.3f}",
                f"{min(by[model, language]['onnx2oracle'] for model in models):.6f}",
            )
            for language in dict.fromkeys(language for _, language in by)
        ),
        range(1, len(models) + 3),
    )


def retrieval() -> str:
    def share(value: float) -> str:
        return f"{value:.0%}" if value in (0, 1) else f"{value:.1%}"

    return table(
        ["Model", "Precision", "sentence-transformers", "In Oracle", "Same top 10", "Mean cosine"],
        (
            (
                f"`{row['model']}`",
                row["precision"],
                f"{row['ndcg10_sentence_transformers']:.4f}",
                f"{row['ndcg10_oracle']:.4f}",
                share(row["same_top10"]),
                f"{row['mean_cosine']:.6f}",
            )
            for row in RESULTS["retrieval"]
        ),
        range(2, 6),
    )


def scores() -> str:
    rows = {(row["model"], row["precision"]): row for row in RESULTS["retrieval"]}
    return table(
        ["Model", "sentence-transformers", "In Oracle", "In Oracle, int8"],
        (
            (
                f"`{model}`",
                f"{row['ndcg10_sentence_transformers']:.4f}",
                f"{row['ndcg10_oracle']:.4f}",
                f"{rows[model, 'int8']['ndcg10_oracle']:.4f}",
            )
            for (model, precision), row in rows.items()
            if precision == "fp32"
        ),
        range(1, 4),
    )


def reranking() -> str:
    row = RESULTS["reranking"]
    return f"The first {row['candidates']} results of `all-MiniLM-L6-v2`, reordered by `{row['model']}`:\n\n" + table(
        ["", "NDCG@10"],
        [
            ("Vector search in Oracle", f"{row['ndcg10_before']:.4f}"),
            ("Vector search and reranking in Oracle", f"{row['ndcg10_oracle']:.4f}"),
            ("The same reranker in sentence-transformers", f"{row['ndcg10_sentence_transformers']:.4f}"),
        ],
        [1],
    )


def speed() -> str:
    rows = {(row["model"], row["precision"]): row for row in RESULTS["speed"]}
    reranker = RESULTS["reranking"]["model"]
    body = [
        (f"`{model}`", f"{row['per_second']:.1f}", f"{rows[model, 'int8']['per_second']:.1f}")
        for (model, precision), row in rows.items()
        if precision == "fp32" and model != reranker
    ]
    pairs, mini = rows[reranker, "fp32"]["per_second"], rows["all-MiniLM-L6-v2", "fp32"]["per_second"]
    return (
        f"One session, in a database limited to {RESULTS['environment']['database_cpu_count']} CPUs, on SciFact "
        f"abstracts of {rows[reranker, 'fp32']['tokens']} tokens on average:\n\n"
        + table(["Abstracts embedded per second", "fp32", "int8"], body, (1, 2))
        + f"\n`{reranker}` scores {pairs:.0f} abstracts per second, so reranking 20 takes "
        f"about {20 / pairs:.0f} seconds. Short passages are faster in proportion to their length.\n\n"
        f"To estimate a job: `all-MiniLM-L6-v2` takes about {100_000 / mini / 3600:.1f} hours for 100,000 abstracts "
        "in one session. Several sessions share the CPUs of the database, so more CPUs help and more sessions alone do "
        "not. The host was busy with other work during the measurement.\n"
    )


def memory() -> str:
    labels = {False: "Default", True: "`--share-weights`"}
    return table(
        ["`all-MiniLM-L6-v2`", "Memory per session"],
        ((labels[r["shared_weights"]], f"{r['mb_per_session']:,.1f} MB") for r in RESULTS["memory"]),
        [1],
    )


def environment() -> str:
    found = RESULTS["environment"]
    rows = [
        ("Database", f"Oracle AI Database Free {found['database'].removeprefix('Version ')}"),
        ("CPUs available to the database", found["database_cpu_count"]),
        ("CPU", found["cpu"]),
        ("Date", found["date"]),
    ]
    return table(["Setting", "Value"], rows)


def cli() -> str:
    def options(command: Any) -> str:
        rows = []
        for parameter in command.params:
            if parameter.name == "help":
                continue
            if parameter.param_type_name == "argument":
                name = f"`{(parameter.metavar or parameter.name or '').upper()}`"
            else:
                name = ", ".join(f"`{o}`" for o in [*parameter.opts, *parameter.secondary_opts])
            help_text = " ".join((getattr(parameter, "help", "") or "").split())
            rows.append((name, help_text.replace("|", "\\|")))
        return "\n" + table(["Option", "Meaning"], rows) if rows else ""

    # Recent Typer versions bundle their own copy of Click, so its classes cannot be compared with click's.
    root: Any = get_command(app)
    out = []
    for name, command in root.commands.items():
        members = command.commands.items() if hasattr(command, "commands") else [("", command)]
        for sub, leaf in members:
            title = f"onnx2oracle {name} {sub}".strip()
            text = re.sub(r"\s+", " ", (leaf.help or "").replace("\b", "")).strip()
            out.append(f"## {title}\n\n{text}\n{options(leaf)}")
    return "\n".join(out)


BLOCKS: dict[str, Callable[[], str]] = {
    "presets": presets,
    "drift": drift,
    "drift-all": drift_all,
    "scores": scores,
    "retrieval": retrieval,
    "reranking": reranking,
    "speed": speed,
    "memory": memory,
    "environment": environment,
    "cli": cli,
}


def render(text: str) -> str:
    return BLOCK.sub(lambda m: f"{m[1]}\n{BLOCKS[m[2]]()}\n{m[3]}", text)


def main() -> None:
    stale = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = path.read_text(encoding="utf-8")
        updated = render(text)
        if updated != text:
            stale.append(str(path.relative_to(ROOT)))
            if "--check" not in sys.argv:
                path.write_text(updated, encoding="utf-8")
    if "--check" in sys.argv and stale:
        sys.exit(f"Out of date: {', '.join(stale)}. Run: uv run site/generate.py")
    print("updated: " + ", ".join(stale) if stale else "up to date")


if __name__ == "__main__":
    main()
