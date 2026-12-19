"""Architecture guards: rules a refactor could break without any behavioural test noticing.

Each test names the rule it protects and says what to do when it fails.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

from typer.testing import CliRunner

import onnx2oracle.cli as cli

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "onnx2oracle"
PYTHON_SOURCES = sorted([*PACKAGE.glob("*.py"), *(ROOT / "scripts").glob("*.py")])


# --- SQL text is built only from validated names ---------------------------------------

# This code base writes SQL keywords in upper case. A string that holds a statement matches one of these.
_SQL_TEXT = re.compile(
    r"\bSELECT\b.*\bFROM\b|\bINSERT\s+INTO\b|\bUPDATE\b.*\bSET\b|\bDELETE\s+FROM\b|\bMERGE\s+INTO\b"
    r"|\b(?:DROP|ALTER|CREATE|TRUNCATE)\s+[A-Z]+|\bBEGIN\b|\bVECTOR_EMBEDDING\b|\bPREDICTION\b",
    re.DOTALL,
)


def _literal_text(node: ast.AST) -> str:
    """The fixed text of a string expression: a constant, or the constant pieces of an f-string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_literal_text(part) for part in node.values)
    return ""


def _interpolates_sql(node: ast.AST) -> bool:
    """True for an f-string, ``%``, ``+`` or ``.format()`` expression that puts values into SQL text."""
    if isinstance(node, ast.JoinedStr):
        has_value = any(isinstance(part, ast.FormattedValue) for part in node.values)
        return has_value and bool(_SQL_TEXT.search(_literal_text(node)))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod | ast.Add):
        sides = (node.left, node.right)
        has_dynamic_side = any(not isinstance(side, ast.Constant) for side in sides)
        return has_dynamic_side and any(_SQL_TEXT.search(_literal_text(side)) for side in sides)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return bool(node.args or node.keywords) and bool(_SQL_TEXT.search(_literal_text(node.func.value)))
    return False


def _calls_validate_oracle_name(function: ast.AST) -> bool:
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            target = node.func
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", None)
            if name == "validate_oracle_name":
                return True
    return False


def _sql_interpolations(path: Path) -> list[tuple[int, str | None, bool]]:
    """(line, enclosing function, whether an enclosing function validates names) per interpolated SQL string."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    found = []
    for node in ast.walk(tree):
        if not _interpolates_sql(node):
            continue
        enclosing: list[ast.AST] = []
        parent = parents.get(node)
        while parent is not None:
            if isinstance(parent, ast.FunctionDef | ast.AsyncFunctionDef):
                enclosing.append(parent)
            parent = parents.get(parent)
        name = getattr(enclosing[0], "name", None) if enclosing else None
        found.append((node.lineno, name, any(_calls_validate_oracle_name(fn) for fn in enclosing)))
    return found


def test_sql_text_is_interpolated_only_in_functions_that_validate_oracle_names():
    """Oracle takes a model name in ``VECTOR_EMBEDDING(<name> ...)`` as a SQL token, not a bind variable.

    Whatever puts a name into SQL text must therefore call ``validate_oracle_name`` first (see ``_ident.py``);
    values go through bind variables. If this fails, validate the name in the function that builds the
    statement, or pass the value as a bind.
    """
    found = {path: _sql_interpolations(path) for path in PYTHON_SOURCES}
    # The detector must keep seeing the statements that exist today, or this test passes vacuously.
    assert sum(len(hits) for hits in found.values()) >= 3

    unvalidated = [
        f"{path.relative_to(ROOT)}:{line} in {function or '<module>'}()"
        for path, hits in found.items()
        for line, function, validated in hits
        if not validated
    ]
    assert not unvalidated, (
        "SQL text is built by interpolation without validate_oracle_name() in: " + ", ".join(unvalidated)
    )


# --- The Go TUI decodes `presets --json` ------------------------------------------------

GO_PRESETS = ROOT / "gotui" / "internal" / "presets" / "presets.go"
_GO_FIELD = re.compile(r"^\s*\w+\s+(?P<pointer>\*?)(?P<type>string|int)\s+`json:\"(?P<key>\w+)\"`\s*$", re.MULTILINE)


def test_presets_json_provides_every_field_the_go_tui_decodes_with_the_type_it_expects():
    """``onnx2oracle presets --json`` is the interface the Go TUI reads (it must not scrape the Rich table).

    The ``wire`` struct in gotui/internal/presets/presets.go lists the keys and types it decodes; a renamed key
    or a changed type on the Python side would only surface when someone runs the TUI.
    """
    go_source = GO_PRESETS.read_text(encoding="utf-8")
    struct = re.search(r"type wire struct \{(?P<body>.*?)^\}", go_source, re.DOTALL | re.MULTILINE)
    assert struct, "presets.go no longer declares `type wire struct`; update this test with the decoder"
    fields = list(_GO_FIELD.finditer(struct["body"]))
    assert len(fields) >= 6

    result = CliRunner().invoke(cli.app, ["presets", "--json"])
    assert result.exit_code == 0, result.output
    records = json.loads(result.stdout)
    assert records

    python_types = {"string": str, "int": int}
    for record in records:
        for field in fields:
            key, expected = field["key"], python_types[field["type"]]
            assert key in record, f"presets --json omits {key!r}, which the Go TUI decodes"
            value = record[key]
            if field["pointer"] and value is None:
                continue
            assert isinstance(value, expected) and not isinstance(value, bool), (
                f"preset {record.get('name')!r}: {key!r} is {value!r}, the Go TUI decodes {field['type']}"
            )


# --- Dependency debt ---------------------------------------------------------------------


def test_transformers_stays_below_5_while_the_export_path_imports_transformers_onnx():
    """The PyTorch export fallback and the reranker export use ``transformers.onnx``, removed in transformers 5.

    Lifting the ``<5`` pin first requires migrating those exports (to Optimum); until then the pin must stay.
    """
    uses_removed_module = [
        path.name for path in sorted(PACKAGE.glob("*.py")) if "transformers.onnx" in path.read_text(encoding="utf-8")
    ]
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirement = next(dep for dep in pyproject["project"]["dependencies"] if re.match(r"transformers\b", dep))

    assert uses_removed_module, "nothing imports transformers.onnx any more: drop this test and the pin"
    assert re.search(r"<\s*5\b", requirement), (
        f"{requirement!r} no longer excludes transformers 5, but {', '.join(uses_removed_module)} still import "
        "transformers.onnx; migrate the exports before lifting the pin"
    )
