"""Compiled tokenizers must give the ids the HuggingFace ``tokenizers`` library gives."""

import json
import unicodedata

import numpy as np
import pytest
from onnx import TensorProto, helper
from tokenizers import Tokenizer

from onnx2oracle.graph import GraphBuilder, as_model
from onnx2oracle.reference import PROBES, run_session
from onnx2oracle.tokenization import (
    UnsupportedModelError,
    _code_points,
    add_model_inputs,
    load_tokenizer,
    read_template,
)

from ._models import bpe_tokenizer, unigram_tokenizer, wordpiece_tokenizer

TOKENIZERS = {
    "wordpiece": wordpiece_tokenizer(),
    "wordpiece-cased": wordpiece_tokenizer(lowercase=False),
    "wordpiece-mpnet": wordpiece_tokenizer("<s>", "</s>"),
    "unigram": unigram_tokenizer(),
    "bpe": bpe_tokenizer(),
}


def compiled(state: dict, max_length: int, pair: bool = False, profile: str = "exact"):
    """The tokenizer as an ONNX graph; returns a function from texts to (ids, attention mask, token types)."""
    b = GraphBuilder()
    names = ["first", "second"][: 2 if pair else 1]
    outputs = add_model_inputs(b, Tokenizer.from_str(json.dumps(state)), names, max_length, profile)
    model = as_model(
        b.nodes,
        b.initializers,
        [helper.make_tensor_value_info(name, TensorProto.STRING, [1]) for name in names],
        [helper.make_tensor_value_info(name, TensorProto.INT64, None) for name in outputs.values()],
    )
    session = run_session(model.SerializeToString(), custom_ops=True)

    def run(*texts: str):
        feeds = {name: np.array([text]) for name, text in zip(names, texts, strict=True)}
        return [output[0].tolist() for output in session.run(list(outputs.values()), feeds)]

    return run


def reference(state: dict, max_length: int):
    tokenizer = Tokenizer.from_str(json.dumps(state))
    tokenizer.enable_truncation(max_length, strategy="longest_first")
    tokenizer.encode_special_tokens = True

    def run(*texts: str):
        encoding = tokenizer.encode(*(text.strip() for text in texts))
        return [encoding.ids, encoding.attention_mask, encoding.type_ids]

    return run


@pytest.mark.parametrize("family", TOKENIZERS)
def test_single_texts_match_the_reference(family):
    state = TOKENIZERS[family]
    ours, theirs = compiled(state, 48), reference(state, 48)
    for text in [*PROBES, "  padded  "]:
        assert ours(text) == theirs(text), text


@pytest.mark.parametrize("family", TOKENIZERS)
def test_pairs_match_the_reference_for_every_combination_of_lengths(family):
    state, limit = TOKENIZERS[family], 13
    ours, theirs = compiled(state, limit, pair=True), reference(state, limit)
    for first in range(1, 15):
        for second in range(1, 15):
            texts = " ".join(["cat"] * first), " ".join(["mat"] * second)
            assert ours(*texts) == theirs(*texts), (first, second)


def test_wordpiece_matches_the_reference_on_every_code_point():
    """The property the exact profile exists for. Each code point is tested in the middle of a word."""
    state = TOKENIZERS["wordpiece"]
    ours, theirs = compiled(state, 10**6), reference(state, 10**6)
    points = list(_code_points())
    for start in range(0, len(points), 4000):
        text = " ".join(f"at{chr(point)}ing" for point in points[start : start + 4000])
        assert ours(text) == theirs(text), hex(points[start])


@pytest.mark.parametrize("family", TOKENIZERS)
def test_special_tokens_typed_by_a_user_stay_text(family):
    """A document must not be able to end the sequence early or forge a pair."""
    special = {token["id"] for token in TOKENIZERS[family]["added_tokens"] if "unk" not in token["content"].lower()}
    ids, _, _ = compiled(TOKENIZERS[family], 48)("cat [SEP] [CLS] </s> <s> <pad> mat")
    assert len(ids) > 8
    assert not special & set(ids[1:-1])


def test_a_word_with_an_unknown_letter_is_one_unknown_token():
    state = TOKENIZERS["wordpiece"]
    vocab = state["model"]["vocab"]
    ids, _, _ = compiled(state, 48)("cat☃ sat")
    assert ids == [vocab["[CLS]"], vocab["[UNK]"], vocab["sat"], vocab["[SEP]"]]


@pytest.mark.parametrize("family", ["wordpiece", "wordpiece-mpnet"])
def test_compat_profile_handles_ascii_accents_and_special_tokens(family):
    state = TOKENIZERS[family]
    ours, theirs = compiled(state, 16, profile="compat"), reference(state, 16)
    for text in ["The cat, sat on the mat!", "Café naïve ÜBER résumé", "hello " * 40]:
        assert ours(text) == theirs(text), text


def test_blank_text_becomes_only_special_tokens():
    state = TOKENIZERS["wordpiece"]
    assert compiled(state, 16)("   ") == reference(state, 16)("   ")


def test_template_is_read_from_the_tokenizer_not_assumed():
    template = read_template(Tokenizer.from_str(json.dumps(unigram_tokenizer())), pair=True)
    assert template.parts == ((0,), (2, 2), (2,))
    assert template.size == 4


def test_max_length_without_room_for_text_is_an_error():
    with pytest.raises(ValueError, match="leaves no room"):
        compiled(TOKENIZERS["wordpiece"], 2)


def test_tokenizer_config_overrides_the_normalizer(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(wordpiece_tokenizer(lowercase=False)))
    assert load_tokenizer(path, {}).encode("CAT").tokens[1] == "[UNK]"
    assert load_tokenizer(path, {"do_lower_case": True}).encode("CAT").tokens[1] == "cat"


def test_truncation_stored_in_the_tokenizer_file_is_ignored(tmp_path):
    state = wordpiece_tokenizer()
    state["truncation"] = {"direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0}
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(state))
    assert len(load_tokenizer(path, {}).encode("the cat sat on the mat").ids) == 8


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"normalizer": {"type": "NFC"}}, "byte-level BPE"),
        ({"pre_tokenizer": {"type": "Whitespace"}}, "byte-level BPE"),
    ],
)
def test_unsupported_bpe_variants_are_refused(change, message):
    with pytest.raises(UnsupportedModelError, match=message):
        compiled({**bpe_tokenizer(), **change}, 16)


@pytest.mark.parametrize("family", TOKENIZERS)
def test_every_kind_of_space_around_a_text_is_ignored(family):
    tokenize = compiled(TOKENIZERS[family], 16)
    plain = tokenize("the cat")[0]
    spaces = {ch for ch in map(chr, range(0x3001)) if ch.isspace()}
    if family == "unigram":
        spaces -= {"\x85"}  # one of the two characters SentencePiece normalizes differently, see docs/how-it-works.md
    for ch in spaces:
        assert tokenize(f"{ch}the cat{ch}")[0] == plain, repr(ch)


def test_unigram_composes_decomposed_text_as_sentencepiece_does():
    """HuggingFace's port of the normalizer leaves long decomposed clusters apart; the original does not."""
    tokenize = compiled(TOKENIZERS["unigram"], 32)
    for text in ("cafe\u0301", "e\u0301cole", "\u1109\u1165\u110b\u116e\u11af"):
        assert tokenize(text)[0] == tokenize(unicodedata.normalize("NFC", text))[0]
