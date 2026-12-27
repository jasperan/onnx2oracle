"""Compile a HuggingFace tokenizer into ONNX nodes that Oracle's bundled runtime can execute.

``tokenizer.json`` is the only input, read with the ``tokenizers`` library: the same Rust code that
``transformers`` and ``sentence-transformers`` run. Three families cover practically every embedding model:

WordPiece (BERT, MPNet, BGE, GTE, Nomic, ms-marco)
    The BERT normalizer and pre-tokenizer treat every code point independently of its neighbours, so the pair
    is a function ``code point -> text``. :func:`_char_rules` obtains that function by *running the reference
    tokenizer* on all 1,112,063 code points instead of re-implementing Unicode rules, and the graph applies it
    with string ops. Oracle's all-in-one ``BertTokenizer`` op is not equivalent: by default it does not strip
    accents (``Café`` turns into ``[UNK]``) and it keeps the first pieces of a word it could not finish.
Unigram (XLM-RoBERTa, multilingual E5, BGE-M3, DeBERTa-v3)
    The vocabulary is re-packed as a SentencePiece model whose piece order is the HuggingFace id order, so the
    ``SentencepieceTokenizer`` op returns HuggingFace ids directly.
Byte-level BPE (RoBERTa)
    The ``GPT2Tokenizer`` op takes the vocabulary and merges as they are.

The WordPiece string ops exist in Oracle AI Database 23.26.3 and later. For older releases the ``compat``
profile uses ``BertTokenizer`` configured from the model: identical for ASCII and Western European text, but
approximate for scripts whose letters are missing from the vocabulary. The other two families are the same
in both profiles, except that BPE keeps spaces around the text in ``compat``.
"""

from __future__ import annotations

import base64
import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from onnx import TensorProto
from tokenizers import Tokenizer
from tokenizers.normalizers import Normalizer

from onnx2oracle.graph import CONTRIB, ML, GraphBuilder

Profile = Literal["exact", "compat"]
Family = Literal["wordpiece", "unigram", "bpe"]

_FAMILIES: dict[str, Family] = {"WordPiece": "wordpiece", "Unigram": "unigram", "BPE": "bpe"}

_DELETED = "\ue000"
"""Stands in for removed characters while the text is mapped (``StringMapping`` cannot map to nothing)."""
_WIDE_RANGE = 256
"""Runs of code points at least this long (CJK, private use) become regex ranges instead of table entries."""


class UnsupportedModelError(ValueError):
    """The model needs something onnx2oracle cannot express as a graph Oracle runs."""


# --- Loading ---------------------------------------------------------------------------------------


def load_tokenizer(tokenizer_json: Path, tokenizer_config: dict[str, Any]) -> Tokenizer:
    """Load ``tokenizer.json`` the way ``transformers`` does, without truncation or padding.

    ``transformers`` lets ``tokenizer_config.json`` override the BERT normalizer flags; so does this.
    """
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    state = json.loads(tokenizer.to_str())
    normalizer = state.get("normalizer") or {}
    if normalizer.get("type") == "BertNormalizer":
        flags = {
            "lowercase": tokenizer_config.get("do_lower_case", normalizer["lowercase"]),
            "strip_accents": tokenizer_config.get("strip_accents", normalizer["strip_accents"]),
            "handle_chinese_chars": tokenizer_config.get("tokenize_chinese_chars", normalizer["handle_chinese_chars"]),
        }
        if any(normalizer[key] != value for key, value in flags.items()):
            state["normalizer"] = {**normalizer, **flags}
            tokenizer = Tokenizer.from_str(json.dumps(state))
    return tokenizer


def tokenizer_state(tokenizer: Tokenizer) -> dict[str, Any]:
    return json.loads(tokenizer.to_str())


def tokenizer_family(tokenizer: Tokenizer) -> Family:
    kind = tokenizer_state(tokenizer)["model"]["type"]
    if kind not in _FAMILIES:
        raise UnsupportedModelError(f"{kind} tokenizers are not supported (only WordPiece, Unigram and BPE).")
    return _FAMILIES[kind]


# --- Special tokens --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    """Special token ids around one text (``[CLS] a [SEP]``) or a pair (``[CLS] a [SEP] b [SEP]``).

    ``parts`` has one more entry than there are texts: the ids before the first text, between texts, and after
    the last one. ``part_types`` and ``text_types`` are the matching token type ids.
    """

    parts: tuple[tuple[int, ...], ...]
    part_types: tuple[tuple[int, ...], ...]
    text_types: tuple[int, ...]

    @property
    def size(self) -> int:
        """How many positions the special tokens take out of the model's maximum length."""
        return sum(len(part) for part in self.parts)


def read_template(tokenizer: Tokenizer, pair: bool) -> Template:
    """Read the template off the reference tokenizer by encoding a letter (or two)."""
    encoding = tokenizer.encode("a", "a") if pair else tokenizer.encode("a")
    parts: list[list[int]] = [[]]
    part_types: list[list[int]] = [[]]
    text_types: list[int] = []
    previous = None
    for token_id, type_id, sequence in zip(encoding.ids, encoding.type_ids, encoding.sequence_ids, strict=True):
        if sequence is None:
            parts[-1].append(token_id)
            part_types[-1].append(type_id)
        elif sequence != previous:
            text_types.append(type_id)
            parts.append([])
            part_types.append([])
        previous = sequence
    if len(text_types) != (2 if pair else 1):
        raise UnsupportedModelError("Could not work out where this tokenizer places its special tokens.")
    return Template(tuple(map(tuple, parts)), tuple(map(tuple, part_types)), tuple(text_types))


# --- WordPiece -------------------------------------------------------------------------------------


def _code_points() -> Iterator[int]:
    """Every Unicode scalar value except NUL, which cannot reach the graph (strings are NUL-terminated)."""
    yield from range(1, 0xD800)
    yield from range(0xE000, 0x110000)


@lru_cache(maxsize=4)
def _char_rules(normalizer_json: str, pre_tokenizer_json: str) -> dict[int, str]:
    """What the reference normalizer and pre-tokenizer turn each code point into, where that is not itself.

    A code point maps to ``""`` (removed), to text such as ``e`` for ``é``, or to text with spaces around it
    when it is always a word of its own (punctuation, CJK).
    """
    probe = Tokenizer.from_str(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [],
                "normalizer": json.loads(normalizer_json),
                "pre_tokenizer": json.loads(pre_tokenizer_json),
                "model": {
                    "type": "WordPiece",
                    "vocab": {"a": 0},
                    "unk_token": "a",
                    "continuing_subword_prefix": "##",
                    "max_input_chars_per_word": 100,
                },
            }
        )
    )
    normalizer, pre_tokenizer = probe.normalizer, probe.pre_tokenizer
    assert isinstance(normalizer, Normalizer) and pre_tokenizer is not None

    rules: dict[int, str] = {}
    batch_size = 4096
    points = list(_code_points())
    # Each code point sits between two letters, so removal and added spaces both show. "0" separates samples.
    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        sample = " 0 ".join(f"x{chr(point)}y" for point in batch)
        words = [word for word, _ in pre_tokenizer.pre_tokenize_str(normalizer.normalize_str(sample))]
        results: list[str] = []
        current: list[str] = []
        for word in words:
            if word == "0" and current and current[-1].endswith("y"):
                results.append(" ".join(current))
                current = []
            else:
                current.append(word)
        results.append(" ".join(current))
        if len(results) != len(batch):  # pragma: no cover - a normalizer that is not per-character
            raise UnsupportedModelError("This WordPiece tokenizer's normalizer depends on neighbouring characters.")
        for point, result in zip(batch, results, strict=True):
            replacement = result[1:-1]
            if replacement != chr(point):
                rules[point] = replacement
    return rules


def _ranges(points: list[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for point in points:
        if ranges and ranges[-1][1] == point - 1:
            ranges[-1] = (ranges[-1][0], point)
        else:
            ranges.append((point, point))
    return ranges


def _regex_class(ranges: list[tuple[int, int]]) -> str:
    return "[" + "".join(f"\\x{{{low:X}}}-\\x{{{high:X}}}" for low, high in ranges) + "]"


def _normalize_words(b: GraphBuilder, text: str, rules: dict[int, str]) -> str:
    """Apply *rules* to a string tensor and split it: ``string[1] -> string[words]``."""
    removed = [r for r in _ranges([p for p, v in rules.items() if v == ""]) if r[1] - r[0] >= _WIDE_RANGE]
    isolated = [r for r in _ranges([p for p, v in rules.items() if v == f" {chr(p)} "]) if r[1] - r[0] >= _WIDE_RANGE]
    in_regex = {p for low, high in (*removed, *isolated) for p in range(low, high + 1)}
    # The table is newline- and tab-separated, so those two characters are handled by the regex below.
    table = "\n".join(
        f"{chr(point)}\t{value or _DELETED}"
        for point, value in rules.items()
        if point not in in_regex and chr(point) not in "\t\n\r"
    )

    def replace(tensor: str, pattern: str, rewrite: str) -> str:
        return b.op("StringRegexReplace", tensor, b.strings(pattern), b.strings(rewrite), domain=CONTRIB)

    empty = b.strings("")
    text = replace(text, r"[ \t\r\n]+", " ")
    # Patterns are compiled on every call but the table is hashed once at load time, so the thousands of
    # single-character rules live in the table and only a handful of wide ranges are left to a regex.
    chars = b.op("StringRegexSplitWithOffsets", text, b.strings("(.)"), b.strings("."), domain=CONTRIB, outputs=4)
    mapped = b.op("StringMapping", chars, domain=CONTRIB, map=table)
    text = b.op("StringJoin", mapped, empty, b.ints(0), domain=CONTRIB)
    text = replace(text, _regex_class([(ord(_DELETED), ord(_DELETED)), *removed]), "")
    if isolated:
        text = replace(text, f"({_regex_class(isolated)})", r" \1 ")
    return b.op("StringRegexSplitWithOffsets", text, b.strings("( +)"), empty, domain=CONTRIB, outputs=4)


def _wordpiece_exact(b: GraphBuilder, tokenizer: Tokenizer, text: str) -> str:
    state = tokenizer_state(tokenizer)
    model, vocab = state["model"], state["model"]["vocab"]
    unknown = vocab[model["unk_token"]]
    rules = _char_rules(json.dumps(state["normalizer"]), json.dumps(state["pre_tokenizer"]))
    words = _normalize_words(b, text, rules)

    pieces, _, first, end = b.multi(
        "WordpieceTokenizer",
        words,
        b.array(np.zeros([0], dtype=np.int64)),
        domain=CONTRIB,
        outputs=4,
        vocab=json.dumps(vocab),
        suffix_indicator=model["continuing_subword_prefix"],
        unknown_token=model["unk_token"],
        max_input_chars_per_word=model["max_input_chars_per_word"],
    )
    ids = b.op(
        "LabelEncoder",
        pieces,
        domain=ML,
        keys_strings=list(vocab),
        values_int64s=list(vocab.values()),
        default_int64=unknown,
    )

    # A word that cannot be finished must be a single [UNK], but the op emits the pieces it had matched and then
    # [UNK]. Find the words whose last piece is [UNK] and keep only that piece.
    is_unknown = b.op("Equal", ids, b.scalar(unknown))
    word_failed = b.op("Gather", is_unknown, b.op("Sub", end, b.ints(1)))
    word_starts = b.op(
        "ScatterND", b.filled(b.length(ids), 0), b.op("Unsqueeze", first, b.ints(1)), b.filled(b.length(first), 1)
    )
    word_of_piece = b.op("Sub", b.op("CumSum", word_starts, b.scalar(0)), b.ints(1))
    leftover = b.op("And", b.op("Gather", word_failed, word_of_piece), b.op("Not", is_unknown))
    return b.op("Compress", ids, b.op("Not", leftover), axis=0)


def _wordpiece_compat(b: GraphBuilder, tokenizer: Tokenizer, text: str) -> str:
    state = tokenizer_state(tokenizer)
    model, normalizer = state["model"], state["normalizer"]
    vocab = sorted(model["vocab"], key=model["vocab"].__getitem__)
    template = read_template(tokenizer, pair=False)
    lowercase = bool(normalizer["lowercase"])
    strip = normalizer["strip_accents"]
    ids = b.op(
        "BertTokenizer",
        text,
        domain=CONTRIB,
        outputs=3,
        vocab_file="\n".join(vocab),
        do_lower_case=int(lowercase),
        # HuggingFace reads an unset strip_accents as "same as lowercase".
        strip_accents=int(lowercase if strip is None else strip),
        tokenize_chinese_chars=int(normalizer["handle_chinese_chars"]),
        suffix_indicator=model["continuing_subword_prefix"],
        unk_token=model["unk_token"],
        cls_token=vocab[template.parts[0][0]],
        sep_token=vocab[template.parts[-1][-1]],
        # Never emitted here, but the op refuses to load unless both exist in the vocabulary.
        pad_token=model["unk_token"],
        mask_token=model["unk_token"],
    )
    return b.op("Slice", ids, b.ints(1), b.ints(-1))


# --- Unigram (SentencePiece) -----------------------------------------------------------------------


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        value, low = value >> 7, value & 0x7F
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, value: int | bytes) -> bytes:
    """One protobuf field: varint for ints, length-delimited for bytes."""
    if isinstance(value, bytes):
        return _varint(number << 3 | 2) + _varint(len(value)) + value
    return _varint(number << 3) + _varint(value)


def _precompiled_charsmap(normalizer: Any) -> bytes | None:
    """The SentencePiece normalization table inside a tokenizer.json normalizer (possibly in a Sequence)."""
    if isinstance(normalizer, dict):
        if normalizer.get("type") == "Precompiled":
            return base64.b64decode(normalizer["precompiled_charsmap"])
        return _precompiled_charsmap(normalizer.get("normalizers"))
    if isinstance(normalizer, list):
        return next((found for item in normalizer if (found := _precompiled_charsmap(item)) is not None), None)
    return None


def sentencepiece_model(state: dict[str, Any]) -> bytes:
    """Encode a Unigram ``tokenizer.json`` as a SentencePiece ``ModelProto`` with piece ids equal to HF ids.

    Building it, rather than shipping the repository's ``.model`` file, removes the id offset between the two
    vocabularies and supports repositories that only publish ``tokenizer.json``.
    """
    normal, unknown, control = 1, 2, 3
    model = state["model"]
    # A special token typed by a user stays ordinary text: control pieces are never matched against input.
    special = {token["id"] for token in state["added_tokens"] if token["special"]}
    out = bytearray()
    for token_id, (piece, score) in enumerate(model["vocab"]):
        kind = unknown if token_id == model["unk_id"] else control if token_id in special else normal
        packed_score = _varint(2 << 3 | 5) + struct.pack("<f", score)
        out += _field(1, _field(1, piece.encode()) + packed_score + _field(3, kind))
    absent = 2**64 - 1  # -1 as a varint: the model declares no bos/eos/pad piece of its own
    trainer = _field(3, 1) + _field(40, model["unk_id"]) + b"".join(_field(n, absent) for n in (41, 42, 43))
    normalizer = _field(2, _precompiled_charsmap(state["normalizer"]) or b"")
    normalizer += _field(3, 1) + _field(4, 1) + _field(5, 1)  # dummy prefix, collapse spaces, escape spaces
    return bytes(out + _field(2, trainer) + _field(3, normalizer))


def _unigram(b: GraphBuilder, tokenizer: Tokenizer, text: str) -> str:
    false = b.array(np.array([False]))
    ids = b.op(
        "SentencepieceTokenizer",
        text,
        b.ints(0),  # nbest_size
        b.array(np.array([0], dtype=np.float32)),  # alpha
        false,  # add_bos
        false,  # add_eos
        false,  # reverse
        false,  # fairseq
        domain=CONTRIB,
        outputs=3,
        model=sentencepiece_model(tokenizer_state(tokenizer)),
    )
    return b.op("Cast", ids, to=TensorProto.INT64)


# --- Byte-level BPE --------------------------------------------------------------------------------


def _bpe(b: GraphBuilder, tokenizer: Tokenizer, text: str, profile: Profile) -> str:
    state = tokenizer_state(tokenizer)
    model, pre = state["model"], state["pre_tokenizer"] or {}
    if state["normalizer"] or pre.get("type") != "ByteLevel" or pre.get("add_prefix_space"):
        raise UnsupportedModelError("Only RoBERTa-style byte-level BPE tokenizers are supported.")
    if profile == "exact":
        # sentence-transformers strips its input, which matters here because a leading space changes the tokens.
        blank = r"[\s\pZ\x{0B}\x{85}\x{1C}-\x{1F}]"
        text = b.op("StringRegexReplace", text, b.strings(f"^{blank}+|{blank}+$"), b.strings(""), domain=CONTRIB)
    merges = "\n".join(merge if isinstance(merge, str) else " ".join(merge) for merge in model["merges"])
    ids = b.op("GPT2Tokenizer", text, domain=CONTRIB, outputs=2, vocab=json.dumps(model["vocab"]), merges=merges)
    return b.op("Reshape", ids, b.ints(-1))


# --- Assembly --------------------------------------------------------------------------------------


def add_tokenizer(b: GraphBuilder, tokenizer: Tokenizer, text: str, profile: Profile) -> str:
    """Tokenize the ``string[1]`` tensor *text* into ``int64[n]`` ids, without special tokens."""
    family = tokenizer_family(tokenizer)
    if family == "unigram":
        return _unigram(b, tokenizer, text)
    if family == "bpe":
        return _bpe(b, tokenizer, text, profile)
    if (tokenizer_state(tokenizer).get("normalizer") or {}).get("type") != "BertNormalizer":
        raise UnsupportedModelError("Only WordPiece tokenizers with the BERT normalizer are supported.")
    return (_wordpiece_exact if profile == "exact" else _wordpiece_compat)(b, tokenizer, text)


def _pair_budgets(b: GraphBuilder, first: str, second: str, budget: int) -> tuple[str, str]:
    """Lengths to keep of each side: ``longest_first`` truncation, as the ``tokenizers`` library computes it."""
    a, c = b.length(first), b.length(second)
    total = b.ints(budget)
    short = b.op("Min", a, c)
    # Shorten the longer side first; if that is not enough, split the budget in half.
    long_kept = b.op("Max", short, b.op("Sub", total, short))
    fits = b.op("LessOrEqual", b.op("Add", a, c), total)
    halves_needed = b.op("Greater", b.op("Add", short, long_kept), total)
    short_cut = b.op("Where", halves_needed, b.ints(budget // 2), short)
    long_cut = b.op("Where", halves_needed, b.ints(budget // 2 + budget % 2), long_kept)
    swapped = b.op("Greater", a, c)
    first_cut = b.op("Where", swapped, long_cut, short_cut)
    second_cut = b.op("Where", swapped, short_cut, long_cut)
    return b.op("Where", fits, a, first_cut), b.op("Where", fits, c, second_cut)


def add_model_inputs(
    b: GraphBuilder, tokenizer: Tokenizer, texts: list[str], max_length: int, profile: Profile
) -> dict[str, str]:
    """Tokenize one or two texts into the transformer inputs, each ``int64[1, sequence]``.

    Truncation and special tokens match ``tokenizer(*texts, truncation=True, max_length=max_length)``.
    """
    template = read_template(tokenizer, pair=len(texts) == 2)
    budget = max_length - template.size
    if budget < 1:
        raise ValueError(f"max_length={max_length} leaves no room for text after {template.size} special tokens.")

    ids = [add_tokenizer(b, tokenizer, text, profile) for text in texts]
    kept = [b.ints(budget)] if len(ids) == 1 else list(_pair_budgets(b, ids[0], ids[1], budget))
    ids = [b.head(tensor, count) for tensor, count in zip(ids, kept, strict=True)]

    id_parts: list[str] = []
    type_parts: list[str] = []
    for index, (part, part_types) in enumerate(zip(template.parts, template.part_types, strict=True)):
        if part:
            id_parts.append(b.ints(*part))
            type_parts.append(b.ints(*part_types))
        if index < len(ids):
            id_parts.append(ids[index])
            type_parts.append(b.filled(b.length(ids[index]), template.text_types[index]))

    batch = b.ints(0)
    input_ids = b.op("Unsqueeze", b.concat(id_parts), batch)
    return {
        "input_ids": input_ids,
        "attention_mask": b.filled(b.op("Shape", input_ids), 1),
        "token_type_ids": b.op("Unsqueeze", b.concat(type_parts), batch),
    }
