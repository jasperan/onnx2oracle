"""The command line, end to end: HuggingFace repository on disk, fake Oracle that runs the model."""

import json

import pytest
from typer.testing import CliRunner

import onnx2oracle.cli as cli
import onnx2oracle.cli_docker as cli_docker
from onnx2oracle import __version__

from ._fake_oracle import DSN_ARGS, FakeOracle, isolate_cli, oracle_error
from ._models import COMMIT, FakeHub, unigram_tokenizer, wordpiece_tokenizer

runner = CliRunner()


@pytest.fixture
def env(monkeypatch, tmp_path):
    return isolate_cli(monkeypatch, tmp_path)


@pytest.fixture
def db(env, monkeypatch, tmp_path):
    hub = FakeHub(tmp_path / "hub").install(monkeypatch)
    hub.add("org/embedder", wordpiece_tokenizer())
    hub.add("org/ranker", unigram_tokenizer(), reranker=True)
    return FakeOracle().install(monkeypatch)


def run(*args: str, code: int = 0) -> str:
    result = runner.invoke(cli.app, list(args))
    assert result.exit_code == code, result.output
    return result.output


# --- The main path ---------------------------------------------------------------------------------------


def test_load_verify_list_embed_drop(db):
    output = run("load", "org/embedder", *DSN_ARGS)
    assert "8 dims, mean pooling, normalized, max 32 tokens, fp32" in output
    assert "SELECT VECTOR_EMBEDDING(EMBEDDER USING 'hello world' AS DATA) FROM dual" in output
    assert "matches the original model" in run("verify", "--name", "EMBEDDER", *DSN_ARGS)
    assert f"org/embedder@{COMMIT[:7]}" in run("list", *DSN_ARGS)
    records = json.loads(run("embed", "the cat", "paris", "--name", "EMBEDDER", "--json", *DSN_ARGS))
    assert [(r["text"], r["dims"], len(r["embedding"])) for r in records] == [("the cat", 8, 8), ("paris", 8, 8)]
    assert records[0]["norm"] == pytest.approx(1, abs=1e-5)
    run("drop", "EMBEDDER", *DSN_ARGS)
    assert "No ONNX models" in run("list", *DSN_ARGS)
    assert db.open_connections == 0


def test_load_and_use_a_reranker(db):
    assert "PREDICTION(RANKER" in run("load", "org/ranker", *DSN_ARGS)
    args = ["rerank", "--name", "RANKER", "-q", "cat", "-d", "paris", "-d", "the cat sat", *DSN_ARGS]
    ranked = json.loads(run(*args, "--json"))
    assert ranked == sorted(ranked, key=lambda item: -item["score"])
    assert {item["document"] for item in ranked} == {"paris", "the cat sat"}
    assert "matches the original model" in run("verify", "--name", "RANKER", *DSN_ARGS)


def test_the_name_can_be_left_out_when_there_is_only_one_candidate(db):
    assert "No embedding model is registered" in run("embed", "cat", *DSN_ARGS, code=1)
    assert "no model to verify" in run("verify", *DSN_ARGS, code=1)
    run("load", "org/embedder", *DSN_ARGS)
    run("load", "org/ranker", *DSN_ARGS)
    assert "8 dims" in run("embed", "cat", *DSN_ARGS)
    assert "the cat sat" in run("rerank", "-q", "cat", "-d", "the cat sat", *DSN_ARGS)
    assert run("verify", *DSN_ARGS).count("matches the original model") == 2
    run("load", "org/embedder", "--name", "SECOND", *DSN_ARGS)
    assert "choose one with --name: EMBEDDER, SECOND" in run("embed", "cat", *DSN_ARGS, code=1)


def test_verify_checks_every_model_before_failing(db):
    run("load", "org/embedder", *DSN_ARGS)
    run("load", "org/ranker", *DSN_ARGS)
    db.models["EMBEDDER"].metadata["modelDescription"]["onnx2oracle"]["max_length"] = 24
    output = run("verify", *DSN_ARGS, code=1)
    assert "EMBEDDER does NOT match" in output and "RANKER matches the original model" in output


def test_replacing_a_shared_model_keeps_it_shared(db):
    run("load", "org/embedder", "--share-weights", *DSN_ARGS)
    run("load", "org/embedder", "--force", *DSN_ARGS)
    assert db.models["EMBEDDER"].in_memory
    run("load", "org/embedder", "--force", "--no-share-weights", *DSN_ARGS)
    assert not db.models["EMBEDDER"].in_memory


def test_share_weights(db):
    assert "shared between sessions" in run("load", "org/embedder", "--share-weights", *DSN_ARGS)
    assert json.loads(run("list", "--json", *DSN_ARGS))[0]["shared_weights"] is True


def test_share_weights_on_an_old_release_fails_before_building(db, monkeypatch):
    old = FakeOracle(shared_weights=False).install(monkeypatch)
    assert "needs Oracle AI Database 23.26.1" in run("load", "org/embedder", "--share-weights", *DSN_ARGS, code=1)
    assert old.models == {}


def test_verify_explains_what_the_compat_profile_covers(db, monkeypatch):
    FakeOracle(string_ops=False).install(monkeypatch)
    output = run("load", "org/embedder", *DSN_ARGS)
    assert "compat tokenizer" in output and "other scripts do not" in output
    output = run("verify", "--name", "EMBEDDER", *DSN_ARGS)
    assert "matches the original model" in output and "other scripts do not" in output


def test_export_writes_a_file_and_the_statement_to_load_it(db, tmp_path):
    target = tmp_path / "embedder.onnx"
    output = run("export", "org/embedder", "-o", str(target))
    assert target.stat().st_size > 1000
    assert "file_name  => 'embedder.onnx'" in output
    assert db.dsns == []


def test_export_takes_the_same_settings_as_load(db, tmp_path):
    options = ["--pooling", "cls", "--no-normalize", "--name", "MINE"]
    output = run("export", "org/embedder", "-o", str(tmp_path / "m.onnx"), *options)
    assert "cls pooling, not normalized" in output
    assert "model_name => 'MINE'" in output


def test_inspect_shows_what_was_detected(db):
    output = run("inspect", "org/ranker")
    assert "unigram" in output
    assert "reranker" in output
    assert db.dsns == []


# --- Existing models -----------------------------------------------------------------------------------------


def test_an_existing_model_is_left_alone_without_force(db):
    run("load", "org/embedder", *DSN_ARGS)
    before = db.models["EMBEDDER"]
    assert "already registered with these settings" in run("load", "org/embedder", *DSN_ARGS)
    assert db.models["EMBEDDER"] is before
    run("load", "org/embedder", "--force", *DSN_ARGS)
    assert db.models["EMBEDDER"] is not before


@pytest.mark.parametrize(
    ("args", "difference"),
    [
        (["org/embedder", "--precision", "int8"], "precision is fp32, not int8"),
        (
            ["org/embedder", "--max-length", "16", "--pooling", "cls"],
            "max tokens is 32, not 16; pooling is mean, not cls",
        ),
        (["org/ranker", "--name", "EMBEDDER"], "it is a model for embedding, not reranker"),
    ],
)
def test_asking_for_something_else_under_a_taken_name_is_an_error(db, args, difference):
    """Exiting with 0 would let a deployment believe that it got what it asked for."""
    run("load", "org/embedder", *DSN_ARGS)
    before = db.models["EMBEDDER"]
    assert difference in run("load", *args, *DSN_ARGS, code=1)
    assert db.models["EMBEDDER"] is before


def test_list_fits_a_narrow_terminal(db, monkeypatch):
    run("load", "org/embedder", *DSN_ARGS)
    monkeypatch.setattr(cli.console, "_width", 60)
    output = run("list", *DSN_ARGS)
    assert f"  org/embedder@{COMMIT[:7]}" in output.splitlines()


# --- Errors ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["load", "nope"], "Unknown preset 'nope'"),
        (["load", "bge-small-en-v15"], "Did you mean bge-small-en-v1.5?"),
        (["load", "org/missing"], "no config.json"),
        (["load", "org/embedder", "--precision", "fp16"], "--precision must be fp32 or int8"),
        (["load", "org/ranker", "--precision", "int8"], "rerankers are fp32 only"),
        (["load", "org/ranker", "--pooling", "cls"], "only apply to embedding models"),
        (["load", "all-MiniLM-L6-v2", "--pooling", "cls"], "is a preset with fixed settings"),
        (["load", "org/embedder", "--name", "lower"], "Invalid Oracle model name"),
        (["load", "org/embedder", "--max-length", "600"], "reads at most 512 tokens"),
        (["verify", "--name", "MISSING"], "No ONNX model called MISSING"),
        (["embed", "x", "--name", "bad-name"], "Invalid Oracle model name"),
        (["verify", "--target", "prod"], "--target must be 'local'"),
    ],
)
def test_mistakes_get_a_message_not_a_traceback(db, args, message):
    result = runner.invoke(cli.app, [*args, *DSN_ARGS])
    assert result.output.count("Error") == 1
    assert result.exit_code in (1, 2)
    assert message in result.output
    assert isinstance(result.exception, SystemExit)


def test_database_errors_come_with_a_hint(db):
    run("load", "org/embedder", *DSN_ARGS)
    db.errors["VECTOR_EMBEDDING"] = oracle_error("ORA-22835: Buffer too small for CLOB to CHAR conversion")
    assert "at most 4,000 bytes" in run("embed", "x", "--name", "EMBEDDER", *DSN_ARGS, code=1)


def test_an_empty_text_is_an_error(db):
    run("load", "org/embedder", *DSN_ARGS)
    assert "empty string has no embedding" in run("embed", "", "--name", "EMBEDDER", *DSN_ARGS, code=1)


def test_text_from_the_database_cannot_drive_the_terminal(db):
    db.connect_error = OSError("bad \x1b[2J\x1b]52;c;QQ==\x07 [bold]markup[/bold]")
    output = run("verify", *DSN_ARGS, code=1)
    assert "\x1b[2J" not in output
    assert "[bold]markup[/bold]" in output


def test_a_malformed_dsn_does_not_echo_the_password(env):
    output = run("verify", "--dsn", "user/S3cr3t-no-host", code=2)
    assert "Malformed DSN" in output
    assert "S3cr3t" not in output


# --- Which database ----------------------------------------------------------------------------------------------


def test_the_target_flag_wins_over_the_environment(db, monkeypatch):
    monkeypatch.setenv("ORACLE_DSN", "u/p@remote.example.com:1522/SVC")
    run("list")
    run("list", "--target", "local")
    assert [dsn.host for dsn in db.dsns] == ["remote.example.com", "localhost"]


def test_without_configuration_the_local_database_is_used(db):
    run("list")
    assert (db.dsns[0].user, db.dsns[0].host, db.dsns[0].port) == ("system", "localhost", 1521)


# --- Presets, version, docker --------------------------------------------------------------------------------------


def test_presets_json_is_machine_readable():
    records = {record["name"]: record for record in json.loads(run("presets", "--json"))}
    assert records["bge-small-en-v1.5"]["pooling"] == "cls"
    assert records["ms-marco-MiniLM-L-6-v2"]["dims"] is None


def test_version():
    assert run("--version").strip() == run("version").strip() == f"onnx2oracle {__version__}"


@pytest.fixture
def compose(monkeypatch):
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(cli_docker, "_compose", lambda *args: calls.append(args) or 0)
    return calls


def test_docker_up_waits_with_a_bounded_sql_probe(compose):
    run("docker", "up", "--wait-timeout", "7", "--wait-interval", "2")
    assert compose[0] == ("up", "-d")
    probe = compose[1][-1]
    assert "SECONDS + 7" in probe
    assert "sleep 2" in probe


def test_docker_down_can_remove_the_volume(compose):
    run("docker", "up", "--no-wait")
    run("docker", "down", "--volumes")
    assert compose == [("up", "-d"), ("down", "--volumes")]
