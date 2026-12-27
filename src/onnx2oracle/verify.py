"""Run registered models from SQL, and check them against the original model.

A smoke test such as "king is closer to queen than to banana" passes even when a tokenizer is broken, so
``verify_model`` does something stronger: it reads from the database which repository and commit a model came
from, runs that original model locally, and compares the outputs on texts in 14 writing systems.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import oracledb

from onnx2oracle._ident import validate_oracle_name
from onnx2oracle.hub import Repo, detect
from onnx2oracle.loader import RegisteredModel, find_model, list_models, spec_from_metadata
from onnx2oracle.pipeline import reference_for, split_probes, transformer_for
from onnx2oracle.presets import EmbeddingSpec, ModelSpec, Task
from onnx2oracle.reference import (
    MAX_SCORE_ERROR,
    MAX_VECTOR_ERROR,
    PROBE_QUERY,
    Parity,
    Reference,
    compare_scores,
    compare_vectors,
)
from onnx2oracle.tokenization import UnsupportedModelError

_T = TypeVar("_T")


class ModelNotFoundError(LookupError):
    """No ONNX model of that name (and task) is registered in the connected schema."""


def require_model(conn: oracledb.Connection, oracle_name: str, task: Task | None = None) -> RegisteredModel:
    model = find_model(conn, oracle_name)
    if model is None:
        raise ModelNotFoundError(f"No ONNX model called {oracle_name} in this schema. Try `onnx2oracle list`.")
    if task is not None and model.task != task:
        other = "rerank" if model.task == "reranker" else "embed"
        raise ModelNotFoundError(f"{oracle_name} is a {model.task} model; use `onnx2oracle {other}` with it.")
    return model


def only_model(conn: oracledb.Connection, task: Task) -> RegisteredModel:
    """The one model for *task* in this schema, for when nobody said which."""
    models = [model for model in list_models(conn) if model.task == task]
    if not models:
        raise ModelNotFoundError(f"No {task} model is registered in this schema. Load one with `onnx2oracle load`.")
    if len(models) > 1:
        names = ", ".join(model.name for model in models)
        raise ModelNotFoundError(f"Several {task} models are registered; choose one with --name: {names}.")
    return models[0]


def _per_text(
    conn: oracledb.Connection, oracle_name: str, operator: str, texts: Sequence[str], **binds: str
) -> list[Any]:
    """Apply an ONNX *operator* to every text in one statement and return the results in input order.

    *operator* is a template with ``{name}`` for the model; the text is column ``t``.
    """
    call = operator.format(name=validate_oracle_name(oracle_name))
    if not texts:
        return []
    rows = " UNION ALL ".join(f"SELECT {i} AS idx, :t{i} AS t FROM dual" for i in range(len(texts)))
    cur = conn.cursor()
    cur.execute(
        f"SELECT idx, {call} FROM ({rows}) ORDER BY idx", {**binds, **{f"t{i}": text for i, text in enumerate(texts)}}
    )
    return [result for _, result in cur.fetchall()]


def embed_texts(conn: oracledb.Connection, oracle_name: str, texts: Sequence[str]) -> list[np.ndarray | None]:
    """Embed *texts* in one round trip. A text Oracle treats as NULL (an empty string) yields ``None``."""
    vectors = _per_text(conn, oracle_name, "VECTOR_EMBEDDING({name} USING t AS DATA)", texts)
    return [None if vector is None else np.asarray(vector, dtype=np.float32) for vector in vectors]


def score_pairs(
    conn: oracledb.Connection, oracle_name: str, query: str, documents: Sequence[str]
) -> list[float | None]:
    """Score every document against *query* in one round trip, in input order."""
    scores = _per_text(
        conn, oracle_name, "PREDICTION({name} USING :query AS DATA1, t AS DATA2)", documents, query=query
    )
    return [None if score is None else float(score) for score in scores]


@dataclass(frozen=True)
class Verification:
    """Result of comparing a registered model with the one it was built from."""

    model: RegisteredModel
    ok: bool
    parity: Parity
    """Over the texts the graph promises to reproduce, against the original in the same precision."""
    known_limits: Parity | None
    """Over the texts that the ``compat`` WordPiece tokenizer is known to get wrong."""
    fp32_cosine: float | None
    """For int8 models, the lowest cosine similarity to the fp32 original."""
    overrides: tuple[str, ...]
    """Settings that were chosen at load time and differ from what the repository says."""


def _overrides(spec: ModelSpec, hf_cache: Path | None) -> tuple[str, ...]:
    if not isinstance(spec, EmbeddingSpec):
        return ()
    try:
        original = detect(spec.hf_repo, revision=spec.revision, cache_dir=hf_cache, task=spec.task)
    except UnsupportedModelError:
        return ()  # the repository does not say, which is why the settings were given
    assert isinstance(original.spec, EmbeddingSpec)
    if original.notes:
        return ()
    found = []
    if spec.pooling != original.spec.pooling:
        found.append(f"{spec.pooling} pooling instead of {original.spec.pooling}")
    if spec.normalize != original.spec.normalize:
        found.append("normalized" if spec.normalize else "not normalized")
    return tuple(found)


def verify_model(conn: oracledb.Connection, oracle_name: str, *, hf_cache: Path | None = None) -> Verification:
    """Compare ``oracle_name`` with the original HuggingFace model, running the database side through SQL.

    Raises :class:`ModelNotFoundError` if the model is missing or was not loaded by onnx2oracle, because then
    there is no record of what it should be equal to.
    """
    model = require_model(conn, oracle_name)
    recovered = spec_from_metadata(model.metadata, model.name)
    if recovered is None:
        raise ModelNotFoundError(
            f"{oracle_name} was not loaded by onnx2oracle 0.3 or later, so there is no record of the original "
            "model to compare it with. Load it again with --force."
        )
    spec, profile = recovered
    repo = Repo.resolve(spec.hf_repo, spec.revision, hf_cache)
    promised, other = split_probes(profile, repo.tokenizer())

    def compare(texts: list[str], reference: Reference) -> Parity:
        if isinstance(spec, EmbeddingSpec):
            vectors = zip(embed_texts(conn, model.name, texts), texts, strict=True)
            actual = [_present(vector, text) for vector, text in vectors]
            return compare_vectors(texts, actual, [reference.embed(text) for text in texts])
        scores = zip(score_pairs(conn, model.name, PROBE_QUERY, texts), texts, strict=True)
        expected = [reference.score(PROBE_QUERY, text) for text in texts]
        return compare_scores(texts, [_present(score, text) for score, text in scores], expected)

    with tempfile.TemporaryDirectory(prefix="onnx2oracle-") as tmp:
        reference = reference_for(spec, repo, transformer_for(spec, repo, Path(tmp)))
        parity = compare(promised, reference)
        known_limits = compare(other, reference) if other else None
        fp32_cosine = None
        if spec.precision == "int8":
            full = replace(spec, precision="fp32")
            with tempfile.TemporaryDirectory(prefix="onnx2oracle-") as second:
                original = reference_for(full, repo, transformer_for(full, repo, Path(second)))
                fp32_cosine = compare(promised, original).worst_cosine
    limit = MAX_VECTOR_ERROR if isinstance(spec, EmbeddingSpec) else MAX_SCORE_ERROR
    ok = parity.within(limit)
    return Verification(model, ok, parity, known_limits, fp32_cosine, _overrides(spec, hf_cache))


def _present(value: _T | None, text: str) -> _T:
    if value is None:
        raise RuntimeError(f"The database returned NULL for {text[:60]!r}.")
    return value
