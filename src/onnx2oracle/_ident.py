"""Shared Oracle identifier validation."""

from __future__ import annotations

import re

# Oracle builds object names such as DM$VJ<name> from it, which leaves 123 of its 128 characters.
_SAFE_ORACLE_IDENT = re.compile(r"[A-Z_][A-Z0-9_]{0,122}")


def validate_oracle_name(name: str) -> str:
    if not _SAFE_ORACLE_IDENT.fullmatch(name):
        raise ValueError(
            f"Invalid Oracle model name {name!r}: must match /^[A-Z_][A-Z0-9_]*$/ "
            "(uppercase letters, digits, and underscores only, at most 123 characters)."
        )
    return name
