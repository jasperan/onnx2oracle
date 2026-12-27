"""Console output shared by the CLI modules. External text is never interpreted as markup or control codes."""

from __future__ import annotations

import re
from typing import NoReturn

import typer
from rich.console import Console
from rich.text import Text

console = Console(highlight=False)
errors = Console(stderr=True, highlight=False)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def inert(text: str) -> str:
    """Drop control bytes (ESC, CSI, OSC...) so text from a server cannot drive the terminal."""
    return _CONTROL_CHARS.sub("", text)


def fail(message: str, code: int = 1) -> NoReturn:
    """Print ``Error: <message>`` to stderr and exit."""
    errors.print(Text.assemble(("Error: ", "bold red"), inert(message)), soft_wrap=True)
    raise typer.Exit(code)


def check(ok: bool, label: str, detail: str = "") -> None:
    """Print one ``✓``/``✗`` line."""
    mark = ("✓ ", "green") if ok else ("✗ ", "red")
    console.print(Text.assemble(mark, inert(label), (f"  {inert(detail)}" if detail else "", "dim")), soft_wrap=True)


def step(label: str, detail: str = "") -> None:
    check(True, label, detail)
