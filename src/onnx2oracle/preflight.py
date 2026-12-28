"""Find out whether, and how well, a database can run ONNX models."""

from __future__ import annotations

from dataclasses import dataclass

import oracledb

from onnx2oracle.loader import supported_profile, supports_shared_weights


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def run_preflight(conn: oracledb.Connection) -> list[Check]:
    """Load and drop a tiny model instead of guessing from version numbers and privilege views."""
    cur = conn.cursor()
    cur.execute("SELECT version_full FROM product_component_version FETCH FIRST 1 ROW ONLY")
    (version,) = cur.fetchone() or ("unknown",)
    try:
        profile = supported_profile(conn)
    except oracledb.DatabaseError as exc:
        reason = str(exc).splitlines()[0]
        hint = " (needs CREATE MINING MODEL)" if "ORA-01031" in reason else ""
        return [Check(f"Oracle AI Database {version}", True, ""), Check("Load an ONNX model", False, reason + hint)]
    shared = supports_shared_weights(conn)
    return [
        Check(f"Oracle AI Database {version}", True, ""),
        Check("Load an ONNX model", True, "loaded and dropped a test model"),
        Check(
            "Exact WordPiece tokenizer",
            profile == "exact",
            "" if profile == "exact" else "needs 23.26.3; approximate for non-Latin text, other models unaffected",
            required=False,
        ),
        Check("Shared weights (--share-weights)", shared, "" if shared else "needs 23.26.1 or later", required=False),
    ]
