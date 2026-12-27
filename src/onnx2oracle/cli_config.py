"""``onnx2oracle config``: read and write ``~/.onnx2oracle/config.toml``."""

from __future__ import annotations

import contextlib
import os
import re
import sys
import tempfile
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import typer
from rich.markup import escape
from rich.text import Text

from onnx2oracle import connection
from onnx2oracle.connection import DSN
from onnx2oracle.terminal import console, fail

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

config_app = typer.Typer(help="Manage ~/.onnx2oracle/config.toml.", no_args_is_help=True)

_CONFIG_KEY = re.compile(r"[A-Za-z0-9_-]+")
_KEY_LINE = re.compile(r"\s*(?P<key>[A-Za-z0-9_-]+|\"[^\"]*\"|'[^']*')\s*=")
_TABLE_HEADER = re.compile(r"\s*(?P<open>\[\[?)\s*(?P<name>[^\[\]#]*?)\s*\]\]?\s*(?:#.*)?")
_SECRET_KEY = re.compile(r"pass|secret|token|credential|api[_-]?key", re.IGNORECASE)
_TOML_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}


def _toml_string(value: str) -> str:
    """Encode *value* as a TOML basic string: quotes, backslashes and control characters escaped."""
    out = []
    for ch in value:
        if ch in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _table_name(line: str) -> str | None:
    """The table a ``[table]`` header line opens, ``"[name]"`` for ``[[array-of-tables]]``, else ``None``."""
    m = _TABLE_HEADER.fullmatch(line)
    if m is None:
        return None
    name = m["name"].strip("\"' ")
    return name if m["open"] == "[" else f"[{name}]"


def _line_key(line: str) -> str | None:
    m = _KEY_LINE.match(line)
    return m["key"].strip("\"'") if m else None


def _set_default_key(text: str, key: str, value: str) -> str:
    """Return *text* with ``key = "value"`` set in its ``[default]`` table.

    An existing line for *key* in that table is replaced whatever its spacing; otherwise the key is added at the
    end of the table. A file without a ``[default]`` table gets one appended. Everything else is left as is.
    """
    new_line = f"{key} = {_toml_string(value)}"
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()

    start = next((i for i, line in enumerate(lines) if _table_name(line) == "default"), None)
    if start is None:
        lines += ["", "[default]", new_line] if lines else ["[default]", new_line]
        return "\n".join(lines) + "\n"

    end = next((i for i in range(start + 1, len(lines)) if _table_name(lines[i]) is not None), len(lines))
    matches = [i for i in range(start + 1, end) if _line_key(lines[i]) == key]
    if matches:
        lines[matches[0]] = new_line
        for i in reversed(matches[1:]):
            del lines[i]
    else:
        insert_at = end
        while insert_at > start + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        lines.insert(insert_at, new_line)
    return "\n".join(lines) + "\n"


def _toml_key(key: str) -> str:
    return key if _CONFIG_KEY.fullmatch(key) else _toml_string(key)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return repr(value)  # int or float; repr gives TOML's spelling of nan/inf too


def _render_config(data: dict[str, Any]) -> str:
    """Render parsed config *data* as TOML: a table's own values first, then its sub-tables as ``[headers]``."""
    lines: list[str] = []

    def emit(table: dict[str, Any], path: tuple[str, ...]) -> None:
        if path:
            if lines:
                lines.append("")
            lines.append("[" + ".".join(_toml_key(part) for part in path) + "]")
        for key, value in table.items():
            if not isinstance(value, dict):
                lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
        for key, value in table.items():
            if isinstance(value, dict):
                emit(value, (*path, key))

    emit(data, ())
    return "\n".join(lines)


def _mask_dsn(raw: str) -> str:
    """``user/password@target`` -> ``user/***@target`` (just ``***`` if *raw* is not a parseable DSN)."""
    try:
        parsed = DSN.parse(raw)
    except ValueError:
        return "***"
    return f"{parsed.user}/***@{parsed.to_oracle_dsn()}"


def _mask(key: str, value: Any, secret: bool = False) -> Any:
    """*value* as ``config show`` displays it: DSN passwords, and everything under a password/token/secret-like
    key, replaced by ``***``. Works on parsed TOML, so every spelling of a key (dotted, inline table, multi-line
    string) is covered.
    """
    secret = secret or bool(_SECRET_KEY.search(key))
    if isinstance(value, dict):
        return {k: _mask(k, v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_mask(key, v, secret) for v in value]
    if secret:
        return "***"
    if key == "dsn" and isinstance(value, str):
        return _mask_dsn(value)
    return value


def _write_private(path: Path, text: str) -> None:
    """Write *text* to *path* atomically with mode 0600 (the directory is created 0700 if missing)."""
    real = Path(os.path.realpath(path))  # keep a symlinked config pointing where it did
    real.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp_name = tempfile.mkstemp(dir=real.parent, prefix=".config.", suffix=".tmp")  # created 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp_name, real)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


@config_app.command("show")
def config_show() -> None:
    """Print the config file's contents (passwords and tokens masked, comments omitted)."""
    path = connection.DEFAULT_CONFIG_PATH
    if not path.exists():
        console.print(f"[dim]No config at {escape(str(path))}[/dim]")
        return
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        fail(f"{path} is not valid TOML ({exc}). Fix it by hand, or rewrite a key with `onnx2oracle config set`.")
    console.print(Text(f"# {path} (passwords and tokens masked, comments omitted)", style="dim"), soft_wrap=True)
    console.print(_render_config(_mask("", data)), markup=False, highlight=False, emoji=False, soft_wrap=True)


@config_app.command("set")
def config_set(kv: str = typer.Argument(..., help="key=value (stored in the [default] table)")) -> None:
    """Set a key in ~/.onnx2oracle/config.toml (file mode 0600)."""
    key, sep, value = kv.partition("=")
    if not sep:
        fail("Expected key=value", 2)
    key = key.strip()
    if not _CONFIG_KEY.fullmatch(key):
        fail(f"Invalid config key {key!r}: use letters, digits, '_' and '-' only.", 2)

    path = connection.DEFAULT_CONFIG_PATH
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    updated = _set_default_key(existing, key, value)
    # Never leave behind a file that does not parse or does not hold exactly what was asked for.
    try:
        stored = tomllib.loads(updated).get("default", {}).get(key)
    except tomllib.TOMLDecodeError as exc:
        fail(f"Refusing to write {path}: the result would not be valid TOML ({exc}). Fix or remove that file.")
    if stored != value:
        fail(f"Refusing to write {path}: could not store {key!r} in its [default] table. Fix or remove that file.")

    try:
        _write_private(path, updated)
    except (OSError, UnicodeError) as exc:
        fail(f"Could not write {path}: {exc}")
    console.print(f"[green]Wrote {escape(key)} to {escape(str(path))}[/green]")
