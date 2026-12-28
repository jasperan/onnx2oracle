"""Every preset, loaded into and verified inside a live Oracle AI Database.

ORACLE_DSN=user/password@host:port/service uv run pytest tests/test_integration.py --run-integration -v

Use an ordinary schema: the tablespace of SYSTEM cannot hold the VECTOR columns the SQL examples create.
"""

import dataclasses
import re
import secrets
from pathlib import Path

import pytest

from onnx2oracle import loader
from onnx2oracle.connection import resolve_dsn
from onnx2oracle.hub import Repo
from onnx2oracle.pipeline import build
from onnx2oracle.presets import PRESETS
from onnx2oracle.tokenization import tokenizer_family
from onnx2oracle.verify import verify_model

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def conn():
    with resolve_dsn(cli_dsn=None, target=None, default_local=True).connect() as connection:
        yield connection


def _uses_wordpiece(spec) -> bool:
    return tokenizer_family(Repo.resolve(spec.hf_repo, spec.revision).tokenizer()) == "wordpiece"


def _roundtrip(conn, spec, **options):
    """Load *spec* under a throwaway name, verify it through SQL, and always remove it."""
    spec = dataclasses.replace(spec, oracle_name=f"O2O_TEST_{secrets.token_hex(4).upper()}")
    profile = loader.supported_profile(conn)
    graph = build(spec, profile=profile).graph
    try:
        loader.load_model(conn, graph, spec, profile=profile, **options)
        return verify_model(conn, spec.oracle_name)
    finally:
        loader.drop_model(conn, spec.oracle_name)


@pytest.mark.parametrize("name", PRESETS)
def test_preset_matches_the_original_model_inside_oracle(conn, name):
    result = _roundtrip(conn, PRESETS[name])
    assert result.ok, result.parity
    # The documented limit of databases before 23.26.3, and only of those.
    limited = loader.supported_profile(conn) == "compat" and _uses_wordpiece(PRESETS[name])
    assert (result.known_limits is not None) == limited


def test_int8_stays_close_to_the_original_model(conn):
    assert _roundtrip(conn, dataclasses.replace(PRESETS["all-MiniLM-L6-v2"], precision="int8")).ok


def test_shared_weights_give_the_same_answers(conn):
    if not loader.supports_shared_weights(conn):
        pytest.skip("needs 23.26.1")
    result = _roundtrip(conn, PRESETS["all-MiniLM-L6-v2"], shared_weights=True)
    assert result.ok
    assert result.model.shared_weights


def test_replace_swaps_the_model_in_place(conn):
    spec = dataclasses.replace(PRESETS["all-MiniLM-L6-v2"], oracle_name=f"O2O_TEST_{secrets.token_hex(4).upper()}")
    profile = loader.supported_profile(conn)
    try:
        loader.load_model(conn, build(spec, profile=profile).graph, spec, profile=profile)
        conn.cursor().execute(f"GRANT SELECT ON MINING MODEL {spec.oracle_name} TO PUBLIC")
        shorter = dataclasses.replace(spec, max_length=64)
        loader.load_model(conn, build(shorter, profile=profile).graph, shorter, profile=profile, replace=True)
        assert loader.find_model(conn, spec.oracle_name).metadata["maxSequenceLength"] == 64
        assert loader._grants(conn, spec.oracle_name) == [("PUBLIC", "SELECT", False)]
        leftovers = ("O2O_LOADING", "O2O_REPLACED")
        assert not [m.name for m in loader.list_models(conn) if m.name.startswith(leftovers)]
    finally:
        loader.drop_model(conn, spec.oracle_name)


def _statements(page: str) -> list[str]:
    text = (Path(__file__).parent.parent / "docs" / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```sql\n(.*?)```", text, re.DOTALL)
    found = []
    for block in blocks:
        if re.search(r"^/$", block, re.MULTILINE):  # PL/SQL keeps its semicolons
            found.append(block.rsplit("/", 1)[0].strip())
        else:
            found += [statement.strip() for statement in re.split(r";\s*(?:\n|$)", block) if statement.strip()]
    return found


@pytest.fixture(scope="module")
def models(conn):
    """The two models of the examples, under names that cannot clash with anything in the schema."""
    names = {}
    for preset in ("all-MiniLM-L6-v2", "ms-marco-MiniLM-L-6-v2"):
        name = f"O2O_TEST_{secrets.token_hex(4).upper()}"
        spec = dataclasses.replace(PRESETS[preset], oracle_name=name)
        profile = loader.supported_profile(conn)
        loader.load_model(conn, build(spec, profile=profile).graph, spec, profile=profile)
        names[PRESETS[preset].oracle_name] = name
    # Any embedding model will do to show the prompt syntax.
    names["MULTILINGUAL_E5_SMALL"] = names["ALL_MINILM_L6_V2"]
    yield names
    for name in set(names.values()):
        loader.drop_model(conn, name)


@pytest.mark.parametrize("page", ["quickstart.md", "sql.md"])
def test_documented_sql_runs(conn, models, page):
    table = f"o2o_test_{secrets.token_hex(4)}"
    question, answer = "How many people live in Berlin?", "Berlin has a population of 3.7 million."
    cur = conn.cursor()
    results = []
    try:
        for statement in _statements(page):
            for documented, name in models.items():
                statement = statement.replace(documented, name)
            statement = statement.replace("articles", table)
            cur.execute(statement, **({"question": question} if ":question" in statement else {}))
            if cur.description:
                results.append(cur.fetchall())
            elif statement.startswith("CREATE TABLE") and page == "sql.md":
                bodies = [
                    (answer,),
                    ("The Brandenburg Gate is a famous landmark.",),
                    ("Bananas are rich in potassium.",),
                ]
                cur.executemany(f"INSERT INTO {table} (body) VALUES (:1)", bodies)
        assert results
        if page == "quickstart.md":
            assert results[-1] == [(answer,)]
        else:
            ranked = next(rows for rows in results if len(rows[0]) == 3 and isinstance(rows[0][2], float))
            assert ranked[0][1] == answer
    finally:
        cur.execute(f"DROP TABLE IF EXISTS {table} PURGE")
