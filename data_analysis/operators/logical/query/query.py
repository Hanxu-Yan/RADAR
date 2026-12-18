"""Query -- primary DuckDB compute op.

The SQL body is free-form, while ``inputs`` and ``output`` explicitly declare
its data dependencies and landing table.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp


@dataclass
class Query(LogicalOp):
    """Typed envelope around a free-form DuckDB SQL expression."""
    sql: str = ""
    inputs: tuple[str, ...] = ()
    output: str = ""
