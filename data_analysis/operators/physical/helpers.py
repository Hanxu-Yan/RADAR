"""Shared physical-op utilities for SQL identity and naming.

Not a junk drawer; each function is a common primitive shared across multiple
physical impls.
"""
from __future__ import annotations

import hashlib


def q(ident: str) -> str:
    """Quote a SQL identifier (column/table) with double-quotes."""
    return '"' + ident.replace('"', '""') + '"'


def h(s: str, n: int = 8) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:n]


def mangle_table(prefix: str, seed: str) -> str:
    """Temp-table naming: prefix + signature hash, avoids cross-op collisions."""
    return f"_{prefix}_{h(seed)}"
