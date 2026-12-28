"""Read everything onnx2oracle needs to know about a model from its HuggingFace repository.

sentence-transformers repositories describe their own pipeline (``modules.json``, ``1_Pooling/config.json``,
``sentence_bert_config.json``), so nobody should have to look up pooling, dimensions or sequence length and
type them on a command line, where a wrong value produces plausible but wrong vectors.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from typing import Any

import onnx
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from onnx import TensorProto
from tokenizers import Tokenizer

from onnx2oracle.presets import EmbeddingSpec, ModelSpec, Pooling, RerankerSpec, Task
from onnx2oracle.tokenization import UnsupportedModelError, load_tokenizer

logger = logging.getLogger(__name__)

ONNX_CANDIDATES = ("onnx/model.onnx", "model.onnx")
_SUPPORTED_MODULES = frozenset({"Transformer", "Pooling", "Normalize"})


@dataclass(frozen=True)
class Repo:
    """One revision of a HuggingFace repository. ``commit`` is the resolved commit hash."""

    name: str
    commit: str
    cache_dir: Path | None = None

    @classmethod
    def resolve(cls, name: str, revision: str | None = None, cache_dir: Path | None = None) -> Repo:
        """Pin *revision* (a branch, tag or commit; default ``main``) to a commit. Works offline once cached."""
        try:
            path = Path(hf_hub_download(name, "config.json", revision=revision, cache_dir=_dir(cache_dir)))
        except GatedRepoError as exc:
            raise UnsupportedModelError(
                f"{name} is gated: accept its terms on huggingface.co and set HF_TOKEN."
            ) from exc
        except RepositoryNotFoundError as exc:
            raise UnsupportedModelError(
                f"There is no public repository {name} on HuggingFace. If it is private, set HF_TOKEN."
            ) from exc
        except RevisionNotFoundError as exc:
            raise UnsupportedModelError(f"{name} has no revision {revision!r}.") from exc
        except LocalEntryNotFoundError as exc:
            raise OSError(f"Could not reach HuggingFace to download {name}, and it is not in the local cache.") from exc
        except EntryNotFoundError as exc:
            raise UnsupportedModelError(f"{name} has no config.json, so it is not a transformer repository.") from exc
        # <cache>/models--org--name/snapshots/<commit>/config.json
        return cls(name, path.parent.name, cache_dir)

    def file(self, path: str) -> Path | None:
        """Download one file (or find it in the cache); ``None`` when the repository does not have it."""
        try:
            return Path(hf_hub_download(self.name, path, revision=self.commit, cache_dir=_dir(self.cache_dir)))
        except LocalEntryNotFoundError:
            raise  # a network problem, not a missing file
        except EntryNotFoundError:
            return None

    def json(self, path: str) -> Any:
        """Parsed content of a JSON file, or ``None`` when the repository does not have it."""
        found = self.file(path)
        return None if found is None else json.loads(found.read_text(encoding="utf-8"))

    def snapshot(self) -> Path:
        return Path(
            snapshot_download(
                self.name,
                revision=self.commit,
                cache_dir=_dir(self.cache_dir),
                allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "pytorch_model*.bin"],
            )
        )

    def tokenizer(self) -> Tokenizer:
        path = self.file("tokenizer.json")
        if path is None:
            raise UnsupportedModelError(f"{self.name} does not publish a tokenizer.json (fast tokenizer).")
        return load_tokenizer(path, self.json("tokenizer_config.json") or {})


def _dir(cache_dir: Path | None) -> str | None:
    return None if cache_dir is None else str(cache_dir)


# --- Detection -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Detected:
    """What a repository says about itself, plus notes for the user."""

    spec: ModelSpec
    prompts: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _module_names(repo: Repo) -> list[str] | None:
    modules = repo.json("modules.json")
    # "sentence_transformers.models.Pooling" and later module paths all end in the class name.
    return None if modules is None else [module["type"].rsplit(".", 1)[-1] for module in modules]


def _detect_task(config: dict[str, Any], modules: list[str] | None) -> Task:
    architectures = config.get("architectures") or []
    if modules is None and any(name.endswith("ForSequenceClassification") for name in architectures):
        return "reranker"
    return "embedding"


def _detect_pooling(repo: Repo, pooling_config: dict[str, Any]) -> Pooling:
    enabled = {key.removeprefix("pooling_mode_") for key, on in pooling_config.items() if on is True}
    enabled -= {"include_prompt"}
    if isinstance(pooling_config.get("pooling_mode"), str):
        enabled = {pooling_config["pooling_mode"]}
    if enabled in ({"cls_token"}, {"cls"}):
        return "cls"
    if enabled in ({"mean_tokens"}, {"mean"}):
        return "mean"
    raise UnsupportedModelError(
        f"{repo.name} uses {' + '.join(sorted(enabled)) or 'unknown'} pooling; only mean and cls are supported."
    )


def position_limit(config: dict[str, Any]) -> int | None:
    """The longest input the model has position embeddings for, or ``None`` if it does not say."""
    positions = config.get("max_position_embeddings") or config.get("n_positions")
    if positions and config.get("model_type") in ("roberta", "xlm-roberta", "mpnet", "camembert"):
        positions -= 2  # these models number positions from pad_token_id + 1
    return positions


def _detect_dims(repo: Repo, config: dict[str, Any], pooling_config: dict[str, Any]) -> int:
    dims = pooling_config.get("word_embedding_dimension") or config.get("hidden_size") or config.get("dim")
    if not dims:
        raise UnsupportedModelError(f"{repo.name} does not say how many dimensions its vectors have.")
    return int(dims)


def _detect_max_length(repo: Repo, config: dict[str, Any]) -> int:
    limits = [
        (repo.json("sentence_bert_config.json") or {}).get("max_seq_length"),
        (repo.json("tokenizer_config.json") or {}).get("model_max_length"),
        position_limit(config),
    ]
    # tokenizer_config uses a huge float to mean "no limit".
    known = [int(limit) for limit in limits if limit and limit < 1_000_000]
    return min(known) if known else 512


def oracle_name_for(repo_name: str) -> str:
    """``BAAI/bge-base-en-v1.5`` -> ``BGE_BASE_EN_V1_5``."""
    name = repo_name.rsplit("/", 1)[-1].upper()
    return "".join(ch if ch.isascii() and ch.isalnum() else "_" for ch in name)


def detect(
    repo_name: str,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
    oracle_name: str | None = None,
    task: Task | None = None,
) -> Detected:
    """Describe *repo_name* as a :class:`ModelSpec` using only the repository's own configuration files."""
    repo = Repo.resolve(repo_name, revision, cache_dir)
    config = repo.json("config.json")
    modules = _module_names(repo)
    task = task or _detect_task(config, modules)
    oracle_name = oracle_name or oracle_name_for(repo_name)
    max_length = _detect_max_length(repo, config)

    if task == "reranker":
        labels = config.get("num_labels") or len(config.get("id2label") or {}) or 2
        if labels != 1:
            raise UnsupportedModelError(f"{repo_name} has {labels} output labels; a reranker must have exactly one.")
        return Detected(
            RerankerSpec(hf_repo=repo_name, oracle_name=oracle_name, max_length=max_length, revision=repo.commit)
        )

    notes: list[str] = []
    pooling_config = repo.json("1_Pooling/config.json") or {}
    if modules is None:
        pooling: Pooling = "mean"
        normalize = True
        notes.append(
            "No sentence-transformers configuration in this repository: assuming mean pooling and L2 "
            "normalization. Check the model card, and pass --pooling or --no-normalize if it disagrees."
        )
    else:
        unsupported = sorted(set(modules) - _SUPPORTED_MODULES)
        if unsupported:
            raise UnsupportedModelError(
                f"{repo_name} has a {', '.join(unsupported)} module after pooling, which is not supported."
            )
        if (repo.json("sentence_bert_config.json") or {}).get("do_lower_case"):
            lowercases = "Lowercase" in repo.tokenizer().to_str() or '"lowercase":true' in repo.tokenizer().to_str()
            if not lowercases:
                raise UnsupportedModelError(f"{repo_name} lowercases text outside its tokenizer; not supported.")
        pooling = _detect_pooling(repo, pooling_config)
        normalize = "Normalize" in modules

    prompts = (repo.json("config_sentence_transformers.json") or {}).get("prompts") or {}
    return Detected(
        EmbeddingSpec(
            hf_repo=repo_name,
            dims=_detect_dims(repo, config, pooling_config),
            pooling=pooling,
            normalize=normalize,
            oracle_name=oracle_name,
            max_length=max_length,
            revision=repo.commit,
        ),
        prompts={name: prompt for name, prompt in prompts.items() if prompt},
        notes=tuple(notes),
    )


# --- The transformer -------------------------------------------------------------------------------


def _external_files(model: onnx.ModelProto) -> list[str]:
    """Repository-relative names of the files that hold the model's large tensors."""
    names = {
        entry.value
        for tensor in model.graph.initializer
        if tensor.data_location == TensorProto.EXTERNAL
        for entry in tensor.external_data
        if entry.key == "location"
    }
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise UnsupportedModelError(f"Unsafe external data location in the ONNX file: {name!r}")
    return sorted(names)


def transformer_file(repo: Repo, task: Task, workdir: Path) -> Path:
    """Path of the transformer as ONNX: the file the repository publishes, else a PyTorch export into *workdir*."""
    for candidate in ONNX_CANDIDATES:
        path = repo.file(candidate)
        if path is None:
            continue
        external = _external_files(onnx.load(str(path), load_external_data=False))
        if not external:
            return path
        # onnx refuses external data behind links, and the HuggingFace cache consists of links, so copy the files.
        folder = PurePosixPath(candidate).parent
        for name in (path.name, *external):
            source = repo.file(str(folder / name))
            if source is None:
                raise UnsupportedModelError(f"{repo.name} is missing {folder / name}, which its ONNX file refers to.")
            (workdir / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, workdir / name)
        return workdir / path.name
    return _export_with_torch(repo, task, workdir / "model.onnx")


def _export_with_torch(repo: Repo, task: Task, path: Path) -> Path:
    if find_spec("torch") is None or find_spec("transformers") is None:
        raise RuntimeError(
            f"{repo.name} does not publish an ONNX file, so it has to be exported from PyTorch. "
            'Install the optional extra with `pip install "onnx2oracle[export]"` and retry.'
        )
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import AutoModel, AutoModelForSequenceClassification  # pyright: ignore[reportMissingImports]

    logger.info("%s has no ONNX file; exporting it from PyTorch", repo.name)
    model_class = AutoModelForSequenceClassification if task == "reranker" else AutoModel
    model = model_class.from_pretrained(repo.snapshot(), attn_implementation="eager", dtype="float32")
    model.eval()

    encoding = repo.tokenizer().encode("a photo", "of a cat") if task == "reranker" else None
    encoding = encoding or repo.tokenizer().encode("a photo of a cat")
    names = ["input_ids", "attention_mask"]
    if getattr(model.config, "type_vocab_size", 0) > 1:
        names.append("token_type_ids")
    values = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask, "token_type_ids": encoding.type_ids}
    output = "logits" if task == "reranker" else "last_hidden_state"

    class Exported(torch.nn.Module):
        def forward(self, *args: Any) -> Any:
            return getattr(model(**dict(zip(names, args, strict=True))), output)

    torch.onnx.export(
        Exported(),
        tuple(torch.tensor([values[name]]) for name in names),  # pyright: ignore[reportPrivateImportUsage]
        str(path),
        input_names=names,
        output_names=[output],
        dynamic_axes={name: {0: "batch", 1: "sequence"} for name in names},
        opset_version=17,
        dynamo=False,
    )
    return path
