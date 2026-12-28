"""Register, list, replace and drop ONNX models in Oracle AI Database."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import onnx
import oracledb
from onnx import TensorProto, helper, numpy_helper

from onnx2oracle import __version__
from onnx2oracle._ident import validate_oracle_name
from onnx2oracle.graph import CONTRIB, IR_VERSION, OPSETS, string_tensor
from onnx2oracle.pipeline import EMBEDDING_INPUT, EMBEDDING_OUTPUT, RERANKER_INPUTS, RERANKER_OUTPUT
from onnx2oracle.presets import EmbeddingSpec, ModelSpec, RerankerSpec, Task
from onnx2oracle.tokenization import Profile

logger = logging.getLogger(__name__)

RERANKER_COLUMNS = ("DATA1", "DATA2")
_PROVENANCE = "onnx2oracle"


class SharedWeightsError(RuntimeError):
    """The database cannot hold this model with shared weights."""


# --- Metadata --------------------------------------------------------------------------------------


def build_metadata(spec: ModelSpec, profile: Profile) -> dict[str, Any]:
    """The JSON that tells Oracle how to call the graph, plus where the model came from.

    Oracle stores it with the model, which is how ``list`` and ``verify`` know what they are looking at.
    """
    provenance: dict[str, Any] = {
        "version": __version__,
        "repo": spec.hf_repo,
        "revision": spec.revision,
        "precision": spec.precision,
        "tokenizer": profile,
        "max_length": spec.max_length,
    }
    if isinstance(spec, RerankerSpec):
        return {
            "function": "regression",
            "regressionOutput": RERANKER_OUTPUT,
            "input": {name: [column] for name, column in zip(RERANKER_INPUTS, RERANKER_COLUMNS, strict=True)},
            "modelDescription": {_PROVENANCE: provenance},
        }
    provenance |= {"pooling": spec.pooling, "normalize": spec.normalize, "dims": spec.dims}
    return {
        "function": "embedding",
        "embeddingOutput": EMBEDDING_OUTPUT,
        "input": {EMBEDDING_INPUT: ["DATA"]},
        "maxSequenceLength": spec.max_length,
        "pooling": spec.pooling,
        "suitableDistanceMetrics": ["COSINE"],
        "modelDescription": {_PROVENANCE: provenance},
    }


def spec_from_metadata(metadata: dict[str, Any], oracle_name: str) -> tuple[ModelSpec, Profile] | None:
    """Recover the spec from stored metadata; ``None`` for models that onnx2oracle did not load."""
    provenance = (metadata.get("modelDescription") or {}).get(_PROVENANCE)
    if not provenance:
        return None
    common: dict[str, Any] = {
        "hf_repo": provenance["repo"],
        "revision": provenance["revision"],
        "precision": provenance["precision"],
        "max_length": int(provenance["max_length"]),
        "oracle_name": oracle_name,
    }
    if metadata["function"] == "regression":
        return RerankerSpec(**common), provenance["tokenizer"]
    spec = EmbeddingSpec(
        **common,
        dims=int(provenance["dims"]),
        pooling=provenance["pooling"],
        normalize=provenance["normalize"],
    )
    return spec, provenance["tokenizer"]


# --- Catalog ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RegisteredModel:
    """One ONNX model in the connected schema."""

    name: str
    task: Task
    size_bytes: int
    shared_weights: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def provenance(self) -> dict[str, Any]:
        return (self.metadata.get("modelDescription") or {}).get(_PROVENANCE) or {}


def _columns(conn: oracledb.Connection, view: str) -> set[str]:
    cur = conn.cursor()
    cur.execute("SELECT column_name FROM all_tab_columns WHERE table_name = :v", {"v": view})
    return {name for (name,) in cur.fetchall()}


def _stored_metadata(conn: oracledb.Connection, oracle_name: str) -> dict[str, Any]:
    name = validate_oracle_name(oracle_name)
    cur = conn.cursor()
    try:
        cur.execute(f"SELECT JSON_SERIALIZE(metadata RETURNING CLOB) FROM DM$VJ{name}")
        row = cur.fetchone()
    except oracledb.DatabaseError:  # the view only exists for ONNX models
        return {}
    if not row or row[0] is None:
        return {}
    text = row[0] if isinstance(row[0], str) else row[0].read()
    return json.loads(text)


def list_models(conn: oracledb.Connection, oracle_name: str | None = None) -> list[RegisteredModel]:
    """The ONNX models of the connected schema, optionally only the one called *oracle_name*."""
    if oracle_name is not None:
        validate_oracle_name(oracle_name)
    # INMEMORY appeared in 23.26.1; older releases have no way to share weights.
    shared = "inmemory" if "INMEMORY" in _columns(conn, "ALL_MINING_MODELS") else "'NO'"
    query = f"SELECT model_name, mining_function, model_size, {shared} FROM user_mining_models WHERE algorithm = 'ONNX'"
    cur = conn.cursor()
    if oracle_name is None:
        cur.execute(query + " ORDER BY model_name")
    else:
        cur.execute(query + " AND model_name = :name", {"name": oracle_name})
    return [
        RegisteredModel(
            name,
            "reranker" if function == "REGRESSION" else "embedding",
            int(size or 0),
            in_memory == "YES",
            _stored_metadata(conn, name),
        )
        for name, function, size, in_memory in cur.fetchall()
    ]


def find_model(conn: oracledb.Connection, oracle_name: str) -> RegisteredModel | None:
    return next(iter(list_models(conn, oracle_name)), None)


def drop_model(conn: oracledb.Connection, oracle_name: str) -> None:
    cur = conn.cursor()
    cur.execute(
        "BEGIN DBMS_VECTOR.DROP_ONNX_MODEL(model_name => :name, force => TRUE); END;",
        {"name": validate_oracle_name(oracle_name)},
    )


def _grants(conn: oracledb.Connection, oracle_name: str) -> list[tuple[str, str, bool]]:
    """Who may use the model: grantee, privilege, and whether they may pass it on."""
    cur = conn.cursor()
    cur.execute(
        "SELECT grantee, privilege, grantable FROM user_tab_privs "
        "WHERE owner = USER AND grantor = USER AND table_name = :name ORDER BY grantee, privilege",
        {"name": oracle_name},
    )
    return [(grantee, privilege, grantable == "YES") for grantee, privilege, grantable in cur.fetchall()]


def _grant(conn: oracledb.Connection, oracle_name: str, grantee: str, privilege: str, grantable: bool) -> None:
    if not re.fullmatch(r"[A-Z ]+", privilege) or '"' in grantee:
        raise ValueError(f"Unexpected grant of {privilege!r} to {grantee!r}")
    receiver = "PUBLIC" if grantee == "PUBLIC" else f'"{grantee}"'
    option = " WITH GRANT OPTION" if grantable else ""
    conn.cursor().execute(
        f"GRANT {privilege} ON MINING MODEL {validate_oracle_name(oracle_name)} TO {receiver}{option}"
    )


def _rename_model(conn: oracledb.Connection, old: str, new: str) -> None:
    cur = conn.cursor()
    cur.execute(
        "BEGIN DBMS_DATA_MINING.RENAME_MODEL(model_name => :old, new_model_name => :new); END;",
        {"old": validate_oracle_name(old), "new": validate_oracle_name(new)},
    )


# --- What the database's ONNX runtime can do ----------------------------------------------------------


def _probe_graph() -> bytes:
    """A graph of a few hundred bytes that uses the string ops the exact WordPiece tokenizer relies on."""
    nodes = [
        helper.make_node("StringRegexReplace", ["input", "from", "to"], ["a"], domain=CONTRIB),
        helper.make_node("StringMapping", ["a"], ["b"], domain=CONTRIB, map="a\tb"),
        helper.make_node("Shape", ["b"], ["c"]),
        helper.make_node("Cast", ["c"], ["embedding"], to=TensorProto.FLOAT),
    ]
    constants = [string_tensor(name, "x") for name in ("from", "to")]
    graph = helper.make_graph(
        nodes,
        "probe",
        [helper.make_tensor_value_info("input", TensorProto.STRING, [1])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1])],
        constants,
    )
    opsets = [helper.make_opsetid(domain, OPSETS[domain]) for domain in ("", CONTRIB)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=IR_VERSION).SerializeToString()


def _temporary_name(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(4).upper()}"


def supported_profile(conn: oracledb.Connection) -> Profile:
    """Find out, by loading a tiny graph, whether this database has the ops of the exact tokenizer.

    Asking the database beats comparing version numbers, and it also proves the privileges a real load needs.
    """
    name = _temporary_name("O2O_PROBE")
    metadata = {"function": "embedding", "embeddingOutput": "embedding", "input": {"input": ["DATA"]}}
    try:
        _load_blob(conn, name, _probe_graph(), metadata)
    except oracledb.DatabaseError as exc:
        if "not a registered function/op" in str(exc):
            return "compat"
        raise
    drop_model(conn, name)
    return "exact"


# --- Loading -----------------------------------------------------------------------------------------


def _load_blob(conn: oracledb.Connection, oracle_name: str, graph: bytes, metadata: dict[str, Any]) -> None:
    cur = conn.cursor()
    cur.setinputsizes(model_data=oracledb.DB_TYPE_BLOB)
    cur.execute(
        """
        BEGIN
            DBMS_VECTOR.LOAD_ONNX_MODEL(
                model_name => :model_name, model_data => :model_data, metadata => JSON(:metadata));
        END;
        """,
        {
            "model_name": validate_oracle_name(oracle_name),
            "model_data": graph,
            "metadata": json.dumps(metadata),
        },
    )


_MIN_EXTERNAL_BYTES = 1024
"""Smaller tensors stay in the graph: sharing them saves nothing."""


def split_weights(graph: bytes, file_name: str) -> tuple[bytes, bytes, dict[str, Any]]:
    """Separate a graph from its large float and int8 tensors.

    Returns the graph with references to *file_name*, the contents of that file, and the manifest Oracle needs to
    find each tensor in it. The manifest format is the one ``LOAD_ONNX_MODEL`` parses from
    ``<file name>_external_data.json``.
    """
    model = onnx.load_from_string(graph)
    weights = bytearray()
    tensors = []
    for tensor in model.graph.initializer:
        if tensor.data_type not in (TensorProto.FLOAT, TensorProto.INT8, TensorProto.UINT8):
            continue
        raw = numpy_helper.to_array(tensor).tobytes()
        if len(raw) < _MIN_EXTERNAL_BYTES:
            continue
        location = {"location": file_name, "offset": str(len(weights)), "length": str(len(raw))}
        tensors.append(
            {
                "name": tensor.name,
                "offset": len(weights),
                "size": len(raw),
                "shape": list(tensor.dims),
                "type": TensorProto.DataType.Name(tensor.data_type),
            }
        )
        for value in ("raw_data", "float_data", "int32_data"):
            tensor.ClearField(value)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in location.items():
            tensor.external_data.add(key=key, value=value)
        weights += raw
    manifest = {"external_data_groups": [{"group_name": file_name, "tensors": tensors}]}
    return model.SerializeToString(), bytes(weights), manifest


_WRITE_FILE = """
DECLARE
    content BLOB := :content;
    total   INTEGER := DBMS_LOB.GETLENGTH(content);
    position INTEGER := 1;
    f UTL_FILE.FILE_TYPE := UTL_FILE.FOPEN(:directory, :file_name, 'wb', 32767);
BEGIN
    WHILE position <= total LOOP
        UTL_FILE.PUT_RAW(f, DBMS_LOB.SUBSTR(content, 32767, position));
        position := position + 32767;
    END LOOP;
    UTL_FILE.FCLOSE(f);
END;
"""


@contextmanager
def _staged_files(conn: oracledb.Connection, directory: str, files: dict[str, bytes]) -> Iterator[None]:
    """Write *files* into a database DIRECTORY over the SQL connection, and remove them afterwards."""
    cur = conn.cursor()
    written: list[str] = []
    try:
        for file_name, content in files.items():
            cur.setinputsizes(content=oracledb.DB_TYPE_BLOB)
            written.append(file_name)
            cur.execute(_WRITE_FILE, {"content": content, "directory": directory, "file_name": file_name})
        yield
    finally:
        for file_name in written:
            with contextlib.suppress(oracledb.DatabaseError):
                cur.execute(
                    "BEGIN UTL_FILE.FREMOVE(:directory, :file_name); END;",
                    {"directory": directory, "file_name": file_name},
                )


def _load_shared(
    conn: oracledb.Connection, oracle_name: str, graph: bytes, metadata: dict[str, Any], directory: str
) -> None:
    # The directory is shared, so the names must not meet anyone else's files, nor another load of the same model.
    stem = _temporary_name("O2O").lower()
    small_graph, weights, manifest = split_weights(graph, f"{stem}.data")
    files = {
        f"{stem}.onnx": small_graph,
        f"{stem}.data": weights,
        f"{stem}_external_data.json": json.dumps(manifest).encode(),
    }
    cur = conn.cursor()
    with _staged_files(conn, directory, files):
        cur.execute(
            """
            BEGIN
                DBMS_VECTOR.LOAD_ONNX_MODEL(
                    directory => :directory, file_name => :file_name, model_name => :model_name,
                    metadata => JSON(:metadata));
            END;
            """,
            {
                "directory": directory,
                "file_name": f"{stem}.onnx",
                "model_name": validate_oracle_name(oracle_name),
                "metadata": json.dumps(metadata),
            },
        )


def _share_weights(conn: oracledb.Connection, oracle_name: str) -> None:
    cur = conn.cursor()
    cur.execute(
        "BEGIN DBMS_VECTOR.INMEMORY_ONNX_MODEL(model_name => :name); END;",
        {"name": validate_oracle_name(oracle_name)},
    )


def differences(existing: RegisteredModel, spec: ModelSpec) -> list[str]:
    """What would change if *spec* replaced *existing*. Empty when it is the same model with the same settings."""
    if existing.task != spec.task:
        return [f"it is a model for {existing.task}, not {spec.task}"]
    recovered = spec_from_metadata(existing.metadata, existing.name)
    if recovered is None:
        return ["it was not loaded by onnx2oracle 0.3 or later"]
    before, after = (dataclasses.asdict(s) for s in (recovered[0], spec))
    labels = {
        "hf_repo": "repository",
        "revision": "commit",
        "precision": "precision",
        "max_length": "max tokens",
        "pooling": "pooling",
        "normalize": "normalized",
    }
    return [
        f"{label} is {before[key]}, not {after[key]}"
        for key, label in labels.items()
        if key in before and before[key] != after[key]
    ]


def _swap(conn: oracledb.Connection, name: str, replacement: str) -> None:
    """Give *replacement* the name and the grants of the model *name*, and drop the old one.

    Renaming keeps grants, so they are copied before anything changes. Between the two renames the name is free for a
    moment, and a query that starts right then fails with ORA-40284.
    """
    for grantee, privilege, grantable in _grants(conn, name):
        _grant(conn, replacement, grantee, privilege, grantable)
    old = _temporary_name("O2O_REPLACED")
    _rename_model(conn, name, old)
    try:
        _rename_model(conn, replacement, name)
    except BaseException:
        _rename_model(conn, old, name)
        raise
    drop_model(conn, old)


def load_model(
    conn: oracledb.Connection,
    graph: bytes,
    spec: ModelSpec,
    *,
    profile: Profile = "exact",
    replace: bool = False,
    shared_weights: bool = False,
    directory: str = "DATA_PUMP_DIR",
) -> None:
    """Register *graph* as ``spec.oracle_name``.

    With *replace*, the new model is loaded under a temporary name and takes over the name and the grants of the old
    one only after Oracle has accepted it. If anything fails before that, the old model stays in service.

    With *shared_weights*, the tensors are stored outside the graph and populated once into shared memory, instead of
    once per session. The files pass through the database DIRECTORY object *directory*.
    """
    name = validate_oracle_name(spec.oracle_name)
    metadata = build_metadata(spec, profile)
    loading_as = _temporary_name("O2O_LOADING") if replace else name
    try:
        if shared_weights:
            _load_shared(conn, loading_as, graph, metadata, directory)
        else:
            _load_blob(conn, loading_as, graph, metadata)
        if replace:
            _swap(conn, name, loading_as)
    except BaseException:
        if replace:
            with contextlib.suppress(oracledb.Error):
                drop_model(conn, loading_as)
        raise
    if shared_weights:
        try:
            _share_weights(conn, name)
        except oracledb.DatabaseError as exc:
            raise SharedWeightsError(
                f"{name} is loaded and usable, but its weights could not be moved to shared memory: {exc}"
            ) from exc


def supports_shared_weights(conn: oracledb.Connection) -> bool:
    return "INMEMORY" in _columns(conn, "ALL_MINING_MODELS")
