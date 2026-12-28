"""Loading, replacing and verifying models, against a fake Oracle that runs the graphs it is given."""

import dataclasses

import numpy as np
import pytest

from onnx2oracle import loader
from onnx2oracle.connection import DSN
from onnx2oracle.hub import detect
from onnx2oracle.pipeline import build
from onnx2oracle.preflight import run_preflight
from onnx2oracle.verify import ModelNotFoundError, embed_texts, require_model, score_pairs, verify_model

from ._fake_oracle import FakeOracle, isolate_cli, oracle_error
from ._models import FakeHub, unigram_tokenizer, wordpiece_tokenizer


@pytest.fixture
def specs(tmp_path, monkeypatch):
    """One embedding model and one reranker, with their built graphs."""
    isolate_cli(monkeypatch, tmp_path)
    hub = FakeHub(tmp_path / "hub").install(monkeypatch)
    hub.add("org/embedder", wordpiece_tokenizer())
    hub.add("org/ranker", unigram_tokenizer(), reranker=True)
    return {name: detect(f"org/{name}").spec for name in ("embedder", "ranker")}


@pytest.fixture
def db(monkeypatch):
    return FakeOracle().install(monkeypatch)


@pytest.fixture
def conn(db):
    return DSN("system", "pw", "localhost", 1521, "FREEPDB1").connect()


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("name", ["embedder", "ranker"])
def test_a_loaded_model_verifies_against_the_original(conn, specs, name, shared):
    spec = specs[name]
    loader.load_model(conn, build(spec).graph, spec, shared_weights=shared)
    result = verify_model(conn, spec.oracle_name)
    assert result.ok
    assert result.model.shared_weights is shared
    assert loader.spec_from_metadata(result.model.metadata, spec.oracle_name) == (spec, "exact")


@pytest.mark.parametrize("precision", ["fp32", "int8"])
@pytest.mark.parametrize("change", [{"pooling": "cls"}, {"normalize": False}, {"max_length": 24}])
def test_verify_detects_a_graph_that_is_not_what_its_metadata_says(conn, specs, precision, change):
    spec = dataclasses.replace(specs["embedder"], precision=precision)
    loader.load_model(conn, build(dataclasses.replace(spec, **change)).graph, spec)
    assert not verify_model(conn, spec.oracle_name).ok


def test_verify_reports_settings_that_differ_from_the_repository(conn, specs):
    spec = dataclasses.replace(specs["embedder"], pooling="cls", normalize=False)
    loader.load_model(conn, build(spec).graph, spec)
    result = verify_model(conn, spec.oracle_name)
    assert result.ok
    assert result.overrides == ("cls pooling instead of mean", "not normalized")


def test_verify_measures_what_int8_costs(conn, specs):
    spec = dataclasses.replace(specs["embedder"], precision="int8")
    loader.load_model(conn, build(spec).graph, spec)
    result = verify_model(conn, spec.oracle_name)
    assert result.ok
    assert result.parity.worst_difference < 1e-4
    assert 0.5 < result.fp32_cosine < 0.9999999


def test_verify_refuses_models_without_a_record_of_their_origin(conn, db, specs):
    spec = specs["embedder"]
    loader.load_model(conn, build(spec).graph, spec)
    del db.models[spec.oracle_name].metadata["modelDescription"]
    with pytest.raises(ModelNotFoundError, match="no record of the original"):
        verify_model(conn, spec.oracle_name)


# --- Shared weights ------------------------------------------------------------------------------------


def test_shared_weights_leave_a_small_graph_and_no_files_behind(conn, db, specs):
    spec = specs["embedder"]
    graph = build(spec).graph
    loader.load_model(conn, graph, spec, shared_weights=True)
    assert db.files == {}
    sizes = {name.rsplit(".", 1)[-1]: len(content) for name, content in db.files_seen.items()}
    assert sorted(sizes) == ["data", "json", "onnx"]
    assert sizes["onnx"] + sizes["data"] < len(graph) + 5000


def test_files_in_the_shared_directory_are_never_overwritten(conn, db, specs):
    spec = specs["embedder"]
    db.files = {"embedder.onnx": b"mine", "embedder.data": b"mine"}
    loader.load_model(conn, build(spec).graph, spec, shared_weights=True)
    assert db.files == {"embedder.onnx": b"mine", "embedder.data": b"mine"}


def test_files_are_removed_when_the_load_fails(conn, db, specs):
    db.errors["LOAD_ONNX_MODEL( directory"] = oracle_error("ORA-04036: PGA memory")
    with pytest.raises(type(oracle_error("")), match="ORA-04036"):
        loader.load_model(conn, build(specs["embedder"]).graph, specs["embedder"], shared_weights=True)
    assert db.files == {}


def test_a_full_shared_memory_area_leaves_a_usable_model(conn, db, specs):
    spec = specs["embedder"]
    db.errors["INMEMORY_ONNX_MODEL"] = oracle_error("ORA-54483: not enough memory")
    with pytest.raises(loader.SharedWeightsError, match="loaded and usable"):
        loader.load_model(conn, build(spec).graph, spec, shared_weights=True)
    assert verify_model(conn, spec.oracle_name).ok


# --- Replacing -----------------------------------------------------------------------------------------


def test_replacing_a_model_keeps_the_old_one_when_oracle_rejects_the_new(conn, db, specs):
    spec = specs["embedder"]
    loader.load_model(conn, build(spec).graph, spec)
    before = db.models[spec.oracle_name]
    db.errors["LOAD_ONNX_MODEL"] = oracle_error("ORA-54401: ONNX runtime error")
    with pytest.raises(type(oracle_error("")), match="ORA-54401"):
        loader.load_model(conn, build(spec).graph, spec, replace=True)
    assert db.models == {spec.oracle_name: before}


def test_replacing_a_model_leaves_no_temporary_names(conn, db, specs):
    spec = specs["embedder"]
    loader.load_model(conn, build(spec).graph, spec)
    shorter = dataclasses.replace(spec, max_length=8)
    loader.load_model(conn, build(shorter).graph, shorter, replace=True)
    assert list(db.models) == [spec.oracle_name]
    assert db.models[spec.oracle_name].metadata["maxSequenceLength"] == 8


def test_replacing_a_model_keeps_its_grants(conn, db, specs):
    spec = specs["embedder"]
    loader.load_model(conn, build(spec).graph, spec)
    db.grants[spec.oracle_name] = granted = [("PUBLIC", "SELECT", "NO"), ("Mixed", "ALTER", "YES")]
    loader.load_model(conn, build(spec).graph, spec, replace=True)
    assert sorted(db.grants[spec.oracle_name]) == sorted(granted)


@pytest.mark.parametrize("moment", ["old model aside", "new model in"])
def test_a_failed_swap_puts_the_old_model_back(conn, db, specs, moment):
    spec = specs["embedder"]
    loader.load_model(conn, build(spec).graph, spec)
    before = db.models[spec.oracle_name]
    if moment == "old model aside":
        db.errors["RENAME_MODEL"] = lambda params: params["old"] == spec.oracle_name
    else:
        db.errors["RENAME_MODEL"] = lambda params: params["old"].startswith("O2O_LOADING")
    with pytest.raises(type(oracle_error("")), match="injected"):
        loader.load_model(conn, build(spec).graph, spec, replace=True)
    assert db.models == {spec.oracle_name: before}


# --- Old releases --------------------------------------------------------------------------------------


def test_profile_is_found_by_asking_the_database(monkeypatch):
    for string_ops, expected in ((True, "exact"), (False, "compat")):
        db = FakeOracle(string_ops=string_ops).install(monkeypatch)
        assert loader.supported_profile(DSN("u", "p", "h", 1, "s").connect()) == expected
        assert db.models == {}


def test_compat_graph_loads_on_an_old_release_and_matches_on_ascii(monkeypatch, specs):
    FakeOracle(string_ops=False, shared_weights=False).install(monkeypatch)
    conn = DSN("u", "p", "h", 1, "s").connect()
    spec = specs["embedder"]
    loader.load_model(conn, build(spec, profile="compat").graph, spec, profile="compat")
    new = FakeOracle().install(monkeypatch)
    exact = DSN("u", "p", "h", 1, "s").connect()
    loader.load_model(exact, build(spec).graph, spec)
    texts = ["The cat sat on the mat.", "Café naïve"]
    for old_vector, new_vector in zip(
        embed_texts(conn, spec.oracle_name, texts), embed_texts(exact, spec.oracle_name, texts), strict=True
    ):
        assert np.allclose(old_vector, new_vector, atol=1e-6)
    assert loader.list_models(conn)[0].shared_weights is False
    assert new.models


def test_preflight_reports_missing_privileges_as_a_failed_requirement(conn, db):
    db.errors["LOAD_ONNX_MODEL"] = oracle_error("ORA-01031: insufficient privileges")
    failed = [check for check in run_preflight(conn) if check.required and not check.ok]
    assert "CREATE MINING MODEL" in failed[0].detail


# --- Queries -------------------------------------------------------------------------------------------


def test_results_follow_input_order_and_null_stays_in_place(conn, specs):
    spec = specs["embedder"]
    loader.load_model(conn, build(spec).graph, spec)
    a, missing, b = embed_texts(conn, spec.oracle_name, ["the cat", "", "paris"])
    assert missing is None
    assert np.allclose(b, embed_texts(conn, spec.oracle_name, ["paris"])[0])
    assert not np.allclose(a, b)
    assert embed_texts(conn, spec.oracle_name, []) == []


def test_all_documents_are_scored_in_one_statement(conn, db, specs):
    spec = specs["ranker"]
    loader.load_model(conn, build(spec).graph, spec)
    db.statements.clear()
    assert len(score_pairs(conn, spec.oracle_name, "cat", ["the cat", "paris", "oracle"])) == 3
    assert len(db.statements) == 1


@pytest.mark.parametrize("name", ["A; DROP TABLE t", "a", "A\n", "1A", "A" * 124])
def test_unsafe_names_never_reach_the_database(conn, db, name):
    for call in (
        lambda: embed_texts(conn, name, ["x"]),
        lambda: score_pairs(conn, name, "q", ["x"]),
        lambda: loader.drop_model(conn, name),
        lambda: loader.find_model(conn, name),
    ):
        with pytest.raises(ValueError, match="Invalid Oracle model name"):
            call()
    assert db.statements == []


def test_asking_for_the_wrong_kind_of_model_names_the_right_command(conn, specs):
    spec = specs["ranker"]
    loader.load_model(conn, build(spec).graph, spec)
    with pytest.raises(ModelNotFoundError, match="onnx2oracle rerank"):
        require_model(conn, spec.oracle_name, "embedding")
