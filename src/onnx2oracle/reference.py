"""The independent answer that a fused graph, local or in the database, is compared against.

The reference runs the way sentence-transformers would: HuggingFace's own tokenizer library, then the
transformer's ONNX file as published, then pooling in NumPy. None of the graph that onnx2oracle builds is involved.

It does share its inputs with the build: which files are used, and the pooling, normalization and length in the
spec. ``verify`` therefore also compares those settings with the repository, and ``benchmarks/run.py`` compares
the results with sentence-transformers on PyTorch.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Encoding, Tokenizer

from onnx2oracle.presets import EmbeddingSpec, RerankerSpec

PROBES: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "Café déjà vu: naïve résumé, coöperation, Ångström",
    "Größe, Straße, Übergröße; İstanbul'da ılık bir gün",
    "¿Dónde está la biblioteca? ¡Mañana, señor!",
    "Zażółć gęślą jaźń. Příliš žluťoučký kůň",
    "Москва — столица России. Київ і Мінськ",
    "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας ΣΑΣ",
    "北京是中国的首都。東京は日本の首都です。カタカナ",
    "서울은 대한민국의 수도이다.",
    "हिन्दी में एक वाक्य और தமிழ் மொழி",
    "العربية لغة جميلة، والقاهرة مدينة كبيرة",
    "עברית היא שפה יפה. ภาษาไทยไม่มีช่องว่าง",
    "Tiếng Việt có nhiều dấu thanh điệu",
    "It's $5.00 (50% off)! Email: a.b@example.com, C++/C#, x^2 <= y_3",
    "SELECT id, name FROM t WHERE a >= 1 AND b <> 'x'; -- comment",
    "emoji 🎉🚀 family 👩‍👩‍👧, ﬁligature ½ ™ № ℃",
    "tabs\tand\nnew lines   and  runs of spaces\u00a0nbsp\u200bzwsp",
    "state-of-the-art co-op re-use 3.14159 1,000,000 2026-01-31T10:00Z",
    "Pneumonoultramicroscopicsilicovolcanoconiosis " + "a" * 120,
    "x",
    # Longer than 512 tokens, to compare truncation, and shorter than the 4,000 bytes SQL accepts.
    ("Oracle AI Database runs the model next to the rows. " * 70).strip(),
)
"""Texts chosen to break tokenizers: 14 writing systems, accents, symbols, very long words, truncation."""

PROBE_QUERY = "¿Cuántas personas viven en Berlín? How many people live in Berlin?"


class ModelRunError(RuntimeError):
    """ONNX Runtime could not load or run a model."""


@contextmanager
def _runtime_errors() -> Iterator[None]:
    try:
        yield
    except Exception as exc:  # onnxruntime's exceptions have no common base class below Exception
        raise ModelRunError(f"ONNX Runtime: {str(exc).splitlines()[0][:300]}") from exc


def run_session(
    path_or_bytes: str | bytes, *, custom_ops: bool = False, optimize: bool = False
) -> ort.InferenceSession:
    """Oracle runs graphs as they are, without ONNX Runtime's optimizer, and so does this by default. It makes a
    difference for int8, where fusing operators moves the points at which values are rounded."""
    options = ort.SessionOptions()
    level = ort.GraphOptimizationLevel
    options.graph_optimization_level = level.ORT_ENABLE_EXTENDED if optimize else level.ORT_DISABLE_ALL
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.log_severity_level = 3
    if custom_ops:
        from onnxruntime_extensions import get_library_path

        options.register_custom_ops_library(get_library_path())
    with _runtime_errors():
        return ort.InferenceSession(path_or_bytes, sess_options=options, providers=["CPUExecutionProvider"])


def run_model(session: ort.InferenceSession, feeds: dict[str, np.ndarray], output: str) -> np.ndarray:
    with _runtime_errors():
        return np.asarray(session.run([output], feeds)[0])


class Reference:
    """Runs a model the way its publisher intended, without onnx2oracle's graph."""

    def __init__(
        self, spec: EmbeddingSpec | RerankerSpec, tokenizer: Tokenizer, transformer: Path, output: str
    ) -> None:
        self._spec = spec
        self._tokenizer = Tokenizer.from_str(tokenizer.to_str())
        self._tokenizer.enable_truncation(spec.max_length, strategy="longest_first")
        # Text such as "[SEP]" in a document is data. Neither the fused graph nor this treats it as a special token.
        self._tokenizer.encode_special_tokens = True
        self._session = run_session(str(transformer), optimize=True)
        self._output = output
        self._inputs = [item.name for item in self._session.get_inputs()]

    def _run(self, encoding: Encoding) -> np.ndarray:
        values = {
            "input_ids": encoding.ids,
            "attention_mask": encoding.attention_mask,
            "token_type_ids": encoding.type_ids,
        }
        feeds = {name: np.array([values[name]], dtype=np.int64) for name in self._inputs}
        return run_model(self._session, feeds, self._output)[0]

    def embed(self, text: str) -> np.ndarray:
        assert isinstance(self._spec, EmbeddingSpec)
        hidden = self._run(self._tokenizer.encode(text.strip()))
        vector = hidden[0] if self._spec.pooling == "cls" else hidden.mean(axis=0)
        return vector / np.linalg.norm(vector) if self._spec.normalize else vector

    def score(self, query: str, document: str) -> float:
        return float(self._run(self._tokenizer.encode(query.strip(), document.strip()))[0])


MAX_VECTOR_ERROR = 1e-3
MAX_SCORE_ERROR = 1e-2
"""Limits for :attr:`Parity.worst_difference`. Correct graphs stay around 1e-6; the room is for other CPUs."""


@dataclass(frozen=True)
class Parity:
    """How far a set of outputs is from the reference."""

    count: int
    worst_cosine: float
    """Lowest cosine similarity to the reference (embeddings); 1.0 for rerankers."""
    worst_difference: float
    """Embeddings: the largest distance to the reference vector, relative to its length, so that a wrong scale counts
    as much as a wrong direction. Rerankers: the largest difference between scores. NaN if any output was."""
    worst_text: str

    def within(self, limit: float) -> bool:
        return self.worst_difference <= limit  # False for NaN


def compare_vectors(texts: Sequence[str], actual: Sequence[np.ndarray], expected: Sequence[np.ndarray]) -> Parity:
    pairs = list(zip(actual, expected, strict=True))
    if any(a.shape != e.shape for a, e in pairs):
        return Parity(len(texts), float("nan"), float("nan"), texts[0])
    errors = [float(np.linalg.norm(a - e) / np.linalg.norm(e)) for a, e in pairs]
    cosines = [float(a @ e / (np.linalg.norm(a) * np.linalg.norm(e))) for a, e in pairs]
    worst = int(np.argmax(errors))  # argmax returns the first NaN, if there is one
    return Parity(len(texts), float(np.min(cosines)), errors[worst], texts[worst])


def compare_scores(texts: Sequence[str], actual: Sequence[float], expected: Sequence[float]) -> Parity:
    differences = [abs(a - e) for a, e in zip(actual, expected, strict=True)]
    worst = int(np.argmax(differences))
    return Parity(len(texts), 1.0, differences[worst], texts[worst])
