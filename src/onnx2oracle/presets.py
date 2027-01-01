"""Curated registry of models that are verified against a live Oracle AI Database."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

Task = Literal["embedding", "reranker"]
Pooling = Literal["mean", "cls"]
Precision = Literal["fp32", "int8"]


@dataclass(frozen=True)
class EmbeddingSpec:
    """Everything needed to build a text embedding model."""

    hf_repo: str
    dims: int
    pooling: Pooling
    normalize: bool
    oracle_name: str
    max_length: int = 512
    revision: str | None = None
    """Commit of the HuggingFace repository; ``None`` means the current ``main``."""
    precision: Precision = "fp32"
    approx_size_mb: int = 0  # informational
    task: Literal["embedding"] = "embedding"


@dataclass(frozen=True)
class RerankerSpec:
    """Everything needed to build a cross-encoder reranker."""

    hf_repo: str
    oracle_name: str
    max_length: int = 512
    revision: str | None = None
    precision: Precision = "fp32"
    approx_size_mb: int = 0  # informational
    task: Literal["reranker"] = "reranker"


ModelSpec: TypeAlias = EmbeddingSpec | RerankerSpec


PRESETS: dict[str, ModelSpec] = {
    "all-MiniLM-L6-v2": EmbeddingSpec(
        hf_repo="sentence-transformers/all-MiniLM-L6-v2",
        dims=384,
        pooling="mean",
        normalize=True,
        oracle_name="ALL_MINILM_L6_V2",
        max_length=256,
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        approx_size_mb=91,
    ),
    "all-MiniLM-L12-v2": EmbeddingSpec(
        hf_repo="sentence-transformers/all-MiniLM-L12-v2",
        dims=384,
        pooling="mean",
        normalize=True,
        oracle_name="ALL_MINILM_L12_V2",
        max_length=128,
        revision="a50ef00143b4d5391434df20ae11632588ac25be",
        approx_size_mb=134,
    ),
    "all-mpnet-base-v2": EmbeddingSpec(
        hf_repo="sentence-transformers/all-mpnet-base-v2",
        dims=768,
        pooling="mean",
        normalize=True,
        oracle_name="ALL_MPNET_BASE_V2",
        max_length=384,
        revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
        approx_size_mb=436,
    ),
    "all-distilroberta-v1": EmbeddingSpec(
        hf_repo="sentence-transformers/all-distilroberta-v1",
        dims=768,
        pooling="mean",
        normalize=True,
        oracle_name="ALL_DISTILROBERTA_V1",
        max_length=512,
        revision="842eaed40bee4d61673a81c92d5689a8fed7a09f",
        approx_size_mb=327,
    ),
    "bge-small-en-v1.5": EmbeddingSpec(
        hf_repo="BAAI/bge-small-en-v1.5",
        dims=384,
        pooling="cls",
        normalize=True,
        oracle_name="BGE_SMALL_EN_V1_5",
        max_length=512,
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        approx_size_mb=134,
    ),
    "bge-base-en-v1.5": EmbeddingSpec(
        hf_repo="BAAI/bge-base-en-v1.5",
        dims=768,
        pooling="cls",
        normalize=True,
        oracle_name="BGE_BASE_EN_V1_5",
        max_length=512,
        revision="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        approx_size_mb=436,
    ),
    "nomic-embed-text-v1": EmbeddingSpec(
        hf_repo="nomic-ai/nomic-embed-text-v1",
        dims=768,
        pooling="mean",
        normalize=True,
        oracle_name="NOMIC_EMBED_TEXT_V1",
        # The model accepts 8,192 tokens, but attention over that many needs more PGA than Oracle Free allows.
        max_length=2048,
        revision="3ac47f125a41961d13b397d0332866be2f9152e1",
        approx_size_mb=548,
    ),
    "multilingual-e5-small": EmbeddingSpec(
        hf_repo="intfloat/multilingual-e5-small",
        dims=384,
        pooling="mean",
        normalize=True,
        oracle_name="MULTILINGUAL_E5_SMALL",
        max_length=512,
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        approx_size_mb=475,
    ),
    "paraphrase-multilingual-MiniLM-L12-v2": EmbeddingSpec(
        hf_repo="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dims=384,
        pooling="mean",
        normalize=False,
        oracle_name="PARAPHRASE_MULTILINGUAL_MINILM_L12_V2",
        max_length=128,
        revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        approx_size_mb=475,
    ),
    "ms-marco-MiniLM-L-6-v2": RerankerSpec(
        hf_repo="cross-encoder/ms-marco-MiniLM-L6-v2",
        oracle_name="MS_MARCO_MINILM_L_6_V2",
        max_length=512,
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        approx_size_mb=93,
    ),
    "ms-marco-MiniLM-L-12-v2": RerankerSpec(
        hf_repo="cross-encoder/ms-marco-MiniLM-L12-v2",
        oracle_name="MS_MARCO_MINILM_L_12_V2",
        max_length=512,
        revision="7b0235231ca2674cb8ca8f022859a6eba2b1c968",
        approx_size_mb=135,
    ),
    "mxbai-rerank-xsmall-v1": RerankerSpec(
        hf_repo="mixedbread-ai/mxbai-rerank-xsmall-v1",
        oracle_name="MXBAI_RERANK_XSMALL_V1",
        max_length=512,
        revision="b5c6e9da73abc3711f593f705371cdbe9e0fe422",
        approx_size_mb=289,
    ),
    "tool-output-reranker": RerankerSpec(
        # The publisher's file is already in 8 bits with its operators fused, so it is loaded as it is.
        hf_repo="jasperan/tool-output-reranker-ONNX-int8",
        oracle_name="TOOL_OUTPUT_RERANKER",
        max_length=512,
        revision="5f6dadf0bb16b27222b0a940e568fc525e53afc0",
        approx_size_mb=25,
    ),
}


PROMPTS: dict[str, dict[str, str]] = {
    "bge-small-en-v1.5": {"query": "Represent this sentence for searching relevant passages: "},
    "bge-base-en-v1.5": {"query": "Represent this sentence for searching relevant passages: "},
    "multilingual-e5-small": {"query": "query: ", "document": "passage: "},
    "nomic-embed-text-v1": {"query": "search_query: ", "document": "search_document: "},
}
"""Text that a model card asks to put in front of queries and documents. The repositories of these models only say so in
prose, so it cannot be detected."""
