"""Tiny HuggingFace repositories on disk, so the whole pipeline can be tested offline and in milliseconds.

The "transformer" is a real ONNX graph with the inputs and outputs of BERT. Its hidden state depends on the token,
its position, its segment and the attention mask, so any mistake in ids, order, truncation, token types or pooling
changes the output.
"""

from __future__ import annotations

import base64
import json
import lzma
import string
from pathlib import Path

import numpy as np
import onnx
import pytest
from huggingface_hub.errors import EntryNotFoundError
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer

from onnx2oracle import hub

COMMIT = "c0ffee" * 6 + "c0ff"
DIMS = 8
DATA = Path(__file__).parent / "data"

_WORDS = "the cat sat on mat cafe resume naive uber hello world oracle paris 北 京 , . ! ? ' - $ 5 # [ ] sep"
WORDS = _WORDS.split()
_LETTERS = string.ascii_lowercase + string.digits + "абвгдежзиклмнопрстя"


def _bert_normalizer(lowercase: bool = True) -> dict:
    return {
        "type": "BertNormalizer",
        "clean_text": True,
        "handle_chinese_chars": True,
        "strip_accents": None,
        "lowercase": lowercase,
    }


def _template(cls: str, sep: str, ids: dict[str, int], pair_separator: list[str]) -> dict:
    def special(token: str, kind: int) -> dict:
        return {"SpecialToken": {"id": token, "type_id": kind}}

    def sequence(name: str, kind: int) -> dict:
        return {"Sequence": {"id": name, "type_id": kind}}

    pair = [special(cls, 0), sequence("A", 0), special(sep, 0)]
    pair += [special(token, 0) for token in pair_separator]
    pair += [sequence("B", 1), special(sep, 1)]
    return {
        "type": "TemplateProcessing",
        "single": [special(cls, 0), sequence("A", 0), special(sep, 0)],
        "pair": pair,
        "special_tokens": {t: {"id": t, "ids": [ids[t]], "tokens": [t]} for t in (cls, sep)},
    }


def _added(vocab: dict[str, int], tokens: list[str]) -> list[dict]:
    flags = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    return [{"id": vocab[token], "content": token, **flags} for token in tokens]


def wordpiece_tokenizer(cls: str = "[CLS]", sep: str = "[SEP]", lowercase: bool = True) -> dict:
    """A BERT tokenizer; pass ``<s>`` and ``</s>`` for the MPNet variant."""
    tokens = ["[PAD]", "[UNK]", cls, sep, *WORDS]
    tokens += [letter for letter in _LETTERS if letter not in tokens]
    tokens += [f"##{letter}" for letter in _LETTERS] + ["##ing", "##at", "##é"]
    vocab = {token: index for index, token in enumerate(dict.fromkeys(tokens))}
    return {
        "version": "1.0",
        "added_tokens": _added(vocab, ["[PAD]", "[UNK]", cls, sep]),
        "normalizer": _bert_normalizer(lowercase),
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": _template(cls, sep, vocab, []),
        "decoder": None,
        "model": {
            "type": "WordPiece",
            "vocab": vocab,
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
        },
    }


def unigram_tokenizer() -> dict:
    """An XLM-RoBERTa style tokenizer, whose pairs are separated by two ``</s>``."""
    pieces = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), ("▁", -4.0)]
    pieces += [(f"▁{word}", -3.0 - index / 10) for index, word in enumerate(WORDS)]
    pieces += [(letter, -8.0) for letter in dict.fromkeys(_LETTERS + "é北京,.!?'-$#[]")]
    vocab = {piece: index for index, (piece, _) in enumerate(pieces)}
    # SentencePiece's own nmt_nfkc table, as XLM-RoBERTa models ship it.
    charsmap = base64.b64encode(lzma.decompress((DATA / "nmt_nfkc.charsmap.xz").read_bytes())).decode()
    return {
        "version": "1.0",
        "added_tokens": _added(vocab, ["<s>", "<pad>", "</s>", "<unk>"]),
        "normalizer": {"type": "Precompiled", "precompiled_charsmap": charsmap},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
            ],
        },
        "post_processor": _template("<s>", "</s>", vocab, ["</s>"]),
        "decoder": None,
        "model": {"type": "Unigram", "unk_id": 3, "vocab": [list(piece) for piece in pieces]},
    }


def bpe_tokenizer() -> dict:
    """A RoBERTa style byte-level BPE tokenizer."""
    from tokenizers.pre_tokenizers import ByteLevel

    tokens = ["<s>", "<pad>", "</s>", *sorted(ByteLevel.alphabet())]
    merges = [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("Ġ", "w"), ("Ġw", "o"), ("c", "a"), ("ca", "t")]
    tokens += ["".join(pair) for pair in merges]
    vocab = {token: index for index, token in enumerate(tokens)}
    return {
        "version": "1.0",
        "added_tokens": _added(vocab, ["<s>", "<pad>", "</s>"]),
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": _template("<s>", "</s>", vocab, ["</s>"]),
        "decoder": None,
        "model": {"type": "BPE", "vocab": vocab, "merges": [list(pair) for pair in merges], "unk_token": None},
    }


def transformer(vocab_size: int, reranker: bool = False, opset: int = 14) -> onnx.ModelProto:
    """``hidden[b, s, d] = table[ids] + 0.1 * types + 0.01 * position``, scaled per feature; ``logits`` sums it."""
    rng = np.random.default_rng(7)
    table = rng.normal(size=(vocab_size, DIMS)).astype(np.float32)
    mix = rng.normal(size=(DIMS, DIMS)).astype(np.float32)
    constants = {
        "table": table,
        "mix": mix,
        "axis": np.array(1, dtype=np.int64),
        "last": np.array([-1], dtype=np.int64),
        "tenth": np.array(0.1, dtype=np.float32),
        "hundredth": np.array(0.01, dtype=np.float32),
        "sum_axes": np.array([1], dtype=np.int64),
        "head": rng.normal(size=(DIMS, 1)).astype(np.float32),
    }
    node = helper.make_node
    nodes = [
        node("Gather", ["table", "input_ids"], ["tokens"]),
        node("CumSum", ["attention_mask", "axis"], ["position"]),
        node("Cast", ["position"], ["position_f"], to=TensorProto.FLOAT),
        node("Cast", ["token_type_ids"], ["types_f"], to=TensorProto.FLOAT),
        node("Mul", ["position_f", "hundredth"], ["p"]),
        node("Mul", ["types_f", "tenth"], ["t"]),
        node("Add", ["p", "t"], ["extra"]),
        node("Unsqueeze", ["extra", "last"], ["extra_3d"]),
        node("Add", ["tokens", "extra_3d"], ["mixed"]),
        node("MatMul", ["mixed", "mix"], ["last_hidden_state"]),
    ]
    output = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["batch", "sequence", DIMS])
    if reranker:
        nodes += [
            node("ReduceSum", ["last_hidden_state", "sum_axes"], ["pooled"], keepdims=0),
            node("MatMul", ["pooled", "head"], ["logits"]),
        ]
        output = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 1])
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "sequence"])
        for name in ("input_ids", "attention_mask", "token_type_ids")
    ]
    initializers = [numpy_helper.from_array(value, name) for name, value in constants.items()]
    graph = helper.make_graph(nodes, "tiny", inputs, [output], initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


class FakeHub:
    """Serves repositories from a directory in place of huggingface.co."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.downloads: list[str] = []

    def add(
        self,
        name: str,
        tokenizer: dict,
        *,
        reranker: bool = False,
        pooling: str = "mean_tokens",
        normalize: bool = True,
        max_length: int = 32,
        files: dict[str, object] | None = None,
    ) -> str:
        """Create a repository. *files* adds or (with ``None``) removes JSON files."""
        folder = self.root / name / COMMIT
        architecture = "BertForSequenceClassification" if reranker else "BertModel"
        config: dict[str, object] = {
            "config.json": {
                "architectures": [architecture],
                "hidden_size": DIMS,
                "id2label": {"0": "LABEL_0"},
                "max_position_embeddings": 512,
                "model_type": "bert",
            },
            "tokenizer.json": tokenizer,
            "tokenizer_config.json": {"model_max_length": max_length},
        }
        if not reranker:
            modules = ["Transformer", "Pooling", *(["Normalize"] if normalize else [])]
            config["modules.json"] = [{"type": f"sentence_transformers.models.{module}"} for module in modules]
            config["1_Pooling/config.json"] = {
                "word_embedding_dimension": DIMS,
                "pooling_mode_cls_token": pooling == "cls_token",
                "pooling_mode_mean_tokens": pooling == "mean_tokens",
                "pooling_mode_max_tokens": pooling == "max_tokens",
            }
            config["sentence_bert_config.json"] = {"max_seq_length": max_length, "do_lower_case": False}
        config |= files or {}
        for path, content in config.items():
            if content is not None:
                target = folder / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(content), encoding="utf-8")
        size = Tokenizer.from_str(json.dumps(tokenizer)).get_vocab_size()
        (folder / "onnx").mkdir(parents=True, exist_ok=True)
        onnx.save(transformer(size, reranker), folder / "onnx" / "model.onnx")
        return name

    def path(self, name: str, file: str) -> Path:
        return self.root / name / COMMIT / file

    def download(self, name: str, file: str, **_kwargs: object) -> str:
        self.downloads.append(file)
        path = self.path(name, file)
        if not path.is_file():
            raise EntryNotFoundError(f"404: {name}/{file}")
        return str(path)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
        monkeypatch.setattr(hub, "hf_hub_download", self.download)
        return self
