"""Fused graphs must reproduce the original model, and a graph that does not must never be returned."""

import dataclasses
import json

import numpy as np
import onnx
import pytest
from tokenizers import Tokenizer

from onnx2oracle import pipeline
from onnx2oracle.hub import Repo, detect
from onnx2oracle.pipeline import ParityError, build, check_parity, reference_for
from onnx2oracle.presets import PRESETS
from onnx2oracle.reference import run_session
from onnx2oracle.tokenization import UnsupportedModelError

from ._models import FakeHub, bpe_tokenizer, transformer, unigram_tokenizer, wordpiece_tokenizer

TOKENIZERS = {
    "wordpiece": wordpiece_tokenizer(),
    "mpnet": wordpiece_tokenizer("<s>", "</s>"),
    "unigram": unigram_tokenizer(),
    "bpe": bpe_tokenizer(),
}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setenv(pipeline.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return FakeHub(tmp_path / "hub").install(monkeypatch)


def parity(name: str, graph: bytes, hub: FakeHub):
    spec = detect(name).spec
    return check_parity(spec, graph, reference_for(spec, Repo.resolve(name), hub.path(name, "onnx/model.onnx")))


@pytest.mark.parametrize("family", TOKENIZERS)
@pytest.mark.parametrize("pooling", ["mean_tokens", "cls_token"])
@pytest.mark.parametrize("normalize", [True, False])
def test_embedding_graphs_match_the_original_model(hub, family, pooling, normalize):
    hub.add("org/m", TOKENIZERS[family], pooling=pooling, normalize=normalize)
    result = parity("org/m", build(detect("org/m").spec).graph, hub)
    assert result.worst_difference < 1e-5


@pytest.mark.parametrize("family", TOKENIZERS)
def test_reranker_graphs_match_the_original_model(hub, family):
    hub.add("org/r", TOKENIZERS[family], reranker=True)
    assert parity("org/r", build(detect("org/r").spec).graph, hub).worst_difference < 1e-4


def test_graph_loads_with_the_names_and_versions_oracle_expects(hub):
    """LOAD_ONNX_MODEL assumes ``input`` and ``embedding``; Oracle 23.26.1 embeds ONNX Runtime 1.20."""
    hub.add("org/m", TOKENIZERS["wordpiece"])
    model = onnx.load_from_string(build(detect("org/m").spec).graph)
    assert [i.name for i in model.graph.input] == ["input"]
    assert [o.name for o in model.graph.output] == ["embedding"]
    assert model.ir_version <= 10
    assert {o.domain: o.version for o in model.opset_import}[""] <= 21


@pytest.mark.parametrize("change", [{"pooling": "cls"}, {"normalize": False}, {"max_length": 24}])
def test_a_graph_that_disagrees_with_the_original_is_not_returned(hub, monkeypatch, change):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    spec = detect("org/m").spec
    real = pipeline._embedding_graph
    wrong = dataclasses.replace(spec, **change)
    monkeypatch.setattr(pipeline, "_embedding_graph", lambda _spec, *rest: real(wrong, *rest))
    with pytest.raises(ParityError, match="does not reproduce"):
        build(spec)
    assert not list(pipeline.cache_dir().glob("*"))


@pytest.mark.parametrize("reranker", [False, True])
def test_a_graph_that_returns_nan_is_refused(hub, monkeypatch, reranker):
    hub.add("org/m", TOKENIZERS["wordpiece"], reranker=reranker)
    real = pipeline.run_model
    monkeypatch.setattr(pipeline, "run_model", lambda *args: real(*args) * np.float32("nan"))
    with pytest.raises(ParityError, match="off by nan"):
        build(detect("org/m").spec)


@pytest.mark.parametrize("profile", ["exact", "compat"])
def test_a_wrong_tokenizer_is_refused_in_both_profiles(hub, monkeypatch, profile):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    real = pipeline.add_model_inputs
    wrong = Tokenizer.from_str(json.dumps(wordpiece_tokenizer("[UNK]", "[UNK]")))
    monkeypatch.setattr(pipeline, "add_model_inputs", lambda b, _tokenizer, *rest: real(b, wrong, *rest))
    with pytest.raises(ParityError):
        build(detect("org/m").spec, profile=profile)


def test_a_compat_build_says_which_text_was_checked(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    hub.add("org/u", TOKENIZERS["unigram"])
    assert build(detect("org/m").spec, profile="compat").western_only
    assert not build(detect("org/m").spec).western_only
    assert not build(detect("org/u").spec, profile="compat").western_only


def test_a_length_beyond_the_position_embeddings_is_refused(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"], files={"config.json": {"max_position_embeddings": 32, "dim": 8}})
    with pytest.raises(UnsupportedModelError, match="reads at most 32 tokens"):
        build(dataclasses.replace(detect("org/m").spec, max_length=64))


def test_a_damaged_cache_entry_is_built_again(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    spec = detect("org/m").spec
    first = build(spec)
    [entry] = pipeline.cache_dir().iterdir()
    entry.write_bytes(entry.read_bytes()[:-100])
    again = build(spec)
    assert (again.graph, again.reused) == (first.graph, False)
    assert build(spec).reused


def test_an_int8_build_reports_what_it_costs_also_when_reused(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    spec = dataclasses.replace(detect("org/m").spec, precision="int8")
    first, again = build(spec), build(spec)
    assert 0.5 < first.fp32_cosine < 0.9999999
    assert (again.fp32_cosine, again.reused) == (first.fp32_cosine, True)
    assert build(detect("org/m").spec).fp32_cosine is None


def test_a_build_is_reused_until_something_that_matters_changes(hub, monkeypatch):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    spec = detect("org/m").spec
    first = build(spec).graph
    monkeypatch.setattr(pipeline, "_embedding_graph", lambda *_: pytest.fail("rebuilt"))
    assert build(spec).graph == first
    assert build(dataclasses.replace(spec, oracle_name="OTHER")).graph == first
    for change in ({"max_length": 16}, {"pooling": "cls"}, {"precision": "int8"}):
        with pytest.raises(pytest.fail.Exception, match="rebuilt"):
            build(dataclasses.replace(spec, **change))
    with pytest.raises(pytest.fail.Exception, match="rebuilt"):
        build(spec, use_cache=False)


def test_an_unwritable_cache_does_not_fail_the_build(hub, monkeypatch, tmp_path):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv(pipeline.CACHE_DIR_ENV, str(tmp_path / "file"))
    hub.add("org/m", TOKENIZERS["wordpiece"])
    assert build(detect("org/m").spec).graph


def test_external_weights_are_downloaded_and_inlined(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    path = hub.path("org/m", "onnx/model.onnx")
    onnx.save(onnx.load(path), path, save_as_external_data=True, location="model.onnx_data", size_threshold=1024)
    graph = build(detect("org/m").spec).graph
    assert "onnx/model.onnx_data" in hub.downloads
    assert run_session(graph, custom_ops=True).run(None, {"input": np.array(["the cat"])})[0].shape == (8,)


def test_external_weights_outside_the_repository_are_refused(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    path = hub.path("org/m", "onnx/model.onnx")
    model = onnx.load(path)
    tensor = model.graph.initializer[0]
    tensor.data_location = onnx.TensorProto.EXTERNAL
    tensor.external_data.add(key="location", value="../../../etc/passwd")
    path.write_bytes(model.SerializeToString())
    with pytest.raises(UnsupportedModelError, match="Unsafe external data"):
        build(detect("org/m").spec)


def test_a_transformer_with_inputs_text_cannot_provide_is_refused(hub):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    path = hub.path("org/m", "onnx/model.onnx")
    model = transformer(200)
    model.graph.input.append(onnx.helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, [1]))
    onnx.save(model, path)
    with pytest.raises((UnsupportedModelError, KeyError), match="pixel_values"):
        build(detect("org/m").spec)


def test_repositories_without_onnx_point_at_the_export_extra(hub, monkeypatch):
    hub.add("org/m", TOKENIZERS["wordpiece"])
    hub.path("org/m", "onnx/model.onnx").unlink()
    monkeypatch.setattr("onnx2oracle.hub.find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match=r"onnx2oracle\[export\]"):
        build(detect("org/m").spec)


# --- Real models (network) -----------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("name", PRESETS)
def test_presets_agree_with_their_repositories_and_the_original_model(name):
    spec = PRESETS[name]
    detected = detect(spec.hf_repo, revision=spec.revision, oracle_name=spec.oracle_name).spec
    known = dataclasses.replace(spec, approx_size_mb=0)
    if name == "nomic-embed-text-v1":  # deliberately shorter than the model allows
        detected = dataclasses.replace(detected, max_length=spec.max_length)
    assert detected == known
    size = len(build(spec, use_cache=False).graph) / 1e6
    assert abs(size - spec.approx_size_mb) < 0.05 * spec.approx_size_mb + 2
