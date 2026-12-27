"""An in-memory Oracle that really runs the ONNX models it is given.

``FakeOracle().install(monkeypatch)`` makes every ``DSN.connect()`` return a connection to it. Loaded graphs are
executed with ONNX Runtime when a test calls ``VECTOR_EMBEDDING`` or ``PREDICTION``, so the tests cover the graph,
its metadata and the SQL together. SQL the fake does not know fails the test.

``string_ops=False`` imitates releases before 23.26.3 and ``shared_weights=False`` those before 23.26.1.
"""

from __future__ import annotations

import array
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import oracledb
import pytest

from onnx2oracle import connection
from onnx2oracle.connection import DSN
from onnx2oracle.reference import run_session

DSN_ARGS = ["--dsn", "system/pw@localhost:1521/FREEPDB1"]
_STRING_OPS = {"StringRegexReplace", "StringRegexSplitWithOffsets", "StringMapping", "StringJoin", "WordpieceTokenizer"}


def oracle_error(text: str) -> oracledb.DatabaseError:
    return oracledb.DatabaseError(text)


class StoredModel:
    def __init__(self, graph: bytes, metadata: dict[str, Any], external: bool) -> None:
        self.metadata = metadata
        self.external = external
        self.in_memory = False
        self.size = len(graph)
        self._session = run_session(graph, custom_ops=True)

    @property
    def function(self) -> str:
        return self.metadata["function"].upper()

    def run(self, columns: dict[str, str]) -> np.ndarray:
        feeds = {tensor: np.array([columns[names[0]]]) for tensor, names in self.metadata["input"].items()}
        output = self.metadata.get("embeddingOutput") or self.metadata["regressionOutput"]
        return np.asarray(self._session.run([output], feeds)[0])


class FakeCursor:
    def __init__(self, db: FakeOracle) -> None:
        self._db = db
        self._rows: list[tuple[Any, ...]] = []

    def setinputsizes(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> FakeCursor:
        db, params = self._db, params or {}
        statement = " ".join(sql.split())
        db.statements.append(statement)
        for fragment, error in db.errors.items():
            if fragment in statement and (callable(error) is False or error(params)):
                raise error if isinstance(error, BaseException) else oracle_error("ORA-00600: injected")
        for pattern, handler in _HANDLERS:
            match = re.search(pattern, statement)
            if match:
                self._rows = handler(db, params, *match.groups()) or []
                return self
        raise AssertionError(f"FakeOracle does not understand: {statement}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows.pop(0) if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows, self._rows = self._rows, []
        return rows


class FakeConnection:
    def __init__(self, db: FakeOracle) -> None:
        self._db = db

    def cursor(self) -> FakeCursor:
        return FakeCursor(self._db)

    def close(self) -> None:
        self._db.open_connections -= 1


class FakeOracle:
    def __init__(self, *, string_ops: bool = True, shared_weights: bool = True) -> None:
        self.string_ops = string_ops
        self.shared_weights = shared_weights
        self.models: dict[str, StoredModel] = {}
        self.grants: dict[str, list[tuple[str, str, str]]] = {}
        self.files: dict[str, bytes] = {}
        self.files_seen: dict[str, bytes] = {}
        self.statements: list[str] = []
        self.dsns: list[DSN] = []
        self.open_connections = 0
        self.connect_error: Exception | None = None
        self.errors: dict[str, Any] = {}
        """Raise the mapped exception for any statement containing the key. A function decides by the parameters."""

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeOracle:
        def connect(dsn: DSN, *_args: Any, **_kwargs: Any) -> FakeConnection:
            self.dsns.append(dsn)
            if self.connect_error is not None:
                raise self.connect_error
            self.open_connections += 1
            return FakeConnection(self)

        monkeypatch.setattr(DSN, "connect", connect)
        return self

    def store(self, name: str, graph: onnx.ModelProto, metadata: dict[str, Any], external: bool = False) -> None:
        if name in self.models:
            raise oracle_error(f"ORA-40290: model {name} already exists")
        used = {node.op_type for node in graph.graph.node}
        if not self.string_ops and used & _STRING_OPS:
            op = sorted(used & _STRING_OPS)[0]
            raise oracle_error(f"ORA-54401: Fatal error: ai.onnx.contrib:{op}(-1) is not a registered function/op")
        if metadata["function"] == "regression" and "maxSequenceLength" in metadata:
            raise oracle_error('ORA-54435: Invalid JSON field: "maxSequenceLength"')
        self.models[name] = StoredModel(graph.SerializeToString(), metadata, external)

    def require(self, name: str, function: str) -> StoredModel:
        model = self.models.get(name)
        if model is None or model.function != function:
            raise oracle_error(f"ORA-40284: model {name} does not exist")
        return model


# --- Statements ------------------------------------------------------------------------------------------


def _load_blob(db: FakeOracle, p: dict[str, Any]) -> None:
    db.store(p["model_name"], onnx.load_from_string(p["model_data"]), json.loads(p["metadata"]))


def _load_files(db: FakeOracle, p: dict[str, Any]) -> None:
    """Rebuild the model the way Oracle does: tensors come from the manifest's offsets, not from the graph."""
    graph = onnx.load_from_string(db.files[p["file_name"]])
    manifest = json.loads(db.files[p["file_name"].removesuffix(".onnx") + "_external_data.json"])
    tensors = {}
    for group in manifest["external_data_groups"]:
        content = db.files[group["group_name"]]
        assert sum(t["size"] for t in group["tensors"]) == len(content)  # ORA-54471
        for t in group["tensors"]:
            tensors[t["name"]] = (t, content[t["offset"] : t["offset"] + t["size"]])
    for tensor in graph.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            entry, raw = tensors.pop(tensor.name)
            assert entry["type"] == onnx.TensorProto.DataType.Name(tensor.data_type)  # ORA-54472
            assert entry["shape"] == list(tensor.dims)
            tensor.ClearField("external_data")
            tensor.data_location = onnx.TensorProto.DEFAULT
            tensor.raw_data = raw
    assert not tensors, "manifest lists tensors the graph does not reference"
    db.store(p["model_name"], graph, json.loads(p["metadata"]), external=True)


def _drop(db: FakeOracle, p: dict[str, Any]) -> None:
    db.models.pop(p["name"], None)
    db.grants.pop(p["name"], None)


def _grants(db: FakeOracle, p: dict[str, Any]) -> list[tuple[str, str, str]]:
    return sorted(db.grants.get(p["name"], []))


def _grant(db: FakeOracle, _p: dict[str, Any], privilege: str, name: str, grantee: str, option: str | None) -> None:
    db.grants.setdefault(name, []).append((grantee.strip('"'), privilege, "YES" if option else "NO"))


def _rename(db: FakeOracle, p: dict[str, Any]) -> None:
    assert p["new"] not in db.models  # ORA-40290
    db.models[p["new"]] = db.models.pop(p["old"])
    db.grants[p["new"]] = db.grants.pop(p["old"], [])


def _share(db: FakeOracle, p: dict[str, Any]) -> None:
    model = db.models[p["name"]]
    if not model.external:
        raise oracle_error("ORA-54485: Only ONNX models with external initializers can be INMEMORY-enabled.")
    model.in_memory = True


def _write_file(db: FakeOracle, p: dict[str, Any]) -> None:
    db.files[p["file_name"]] = db.files_seen[p["file_name"]] = bytes(p["content"])


def _columns(db: FakeOracle, _p: dict[str, Any]) -> list[tuple[str]]:
    return [("MODEL_NAME",), *([("INMEMORY",)] if db.shared_weights else [])]


def _catalog(db: FakeOracle, p: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (name, model.function, model.size, "YES" if model.in_memory else "NO")
        for name, model in sorted(db.models.items())
        if p.get("name", name) == name
    ]


def _metadata(db: FakeOracle, _p: dict[str, Any], name: str) -> list[tuple[str]]:
    return [(json.dumps(db.models[name].metadata),)]


def _texts(p: dict[str, Any]) -> list[str]:
    return [p[f"t{i}"] for i in range(sum(1 for key in p if re.fullmatch(r"t\d+", key)))]


def _embed(db: FakeOracle, p: dict[str, Any], name: str) -> list[tuple[Any, ...]]:
    model = db.require(name, "EMBEDDING")
    return [(i, array.array("f", model.run({"DATA": text})) if text else None) for i, text in enumerate(_texts(p))]


def _predict(db: FakeOracle, p: dict[str, Any], name: str) -> list[tuple[Any, ...]]:
    model = db.require(name, "REGRESSION")
    rows = enumerate(_texts(p))
    return [(i, float(model.run({"DATA1": p["query"], "DATA2": text})) if text else None) for i, text in rows]


_HANDLERS: list[tuple[str, Any]] = [
    (r"LOAD_ONNX_MODEL\( model_name => :model_name, model_data", _load_blob),
    (r"LOAD_ONNX_MODEL\( directory => ", _load_files),
    (r"DROP_ONNX_MODEL", _drop),
    (r"RENAME_MODEL", _rename),
    (r"FROM user_tab_privs", _grants),
    (r"GRANT (\w+) ON MINING MODEL (\w+) TO (\S+)( WITH GRANT OPTION)?", _grant),
    (r"INMEMORY_ONNX_MODEL", _share),
    (r"UTL_FILE\.FOPEN", _write_file),
    (r"UTL_FILE\.FREMOVE", lambda db, p: db.files.pop(p["file_name"]) and None),
    (r"FROM all_tab_columns", _columns),
    (r"FROM user_mining_models", _catalog),
    (r"FROM DM\$VJ(\w+)", _metadata),
    (r"FROM product_component_version", lambda db, _p: [("23.26.4.0.0" if db.string_ops else "23.26.1.0.0",)]),
    (r"VECTOR_EMBEDDING\((\w+) USING t AS DATA\)", _embed),
    (r"PREDICTION\((\w+) USING :query AS DATA1, t AS DATA2\)", _predict),
]


def isolate_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Detach the CLI from the developer's environment; returns the (non-existent) config file path."""
    for var in ("ORACLE_DSN", "ORACLE_PWD", "ORACLE_PORT"):
        monkeypatch.delenv(var, raising=False)
    config_path = tmp_path / ".onnx2oracle" / "config.toml"
    monkeypatch.setattr(connection, "DEFAULT_CONFIG_PATH", config_path)
    monkeypatch.setenv("ONNX2ORACLE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COLUMNS", "200")
    return config_path
