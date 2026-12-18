"""Scan -- leaf op that reads a single file into a Table."""
from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp, ColumnRef


@dataclass
class Scan(LogicalOp):
    """Load a single file into a Table.

    `columns`          when provided, used as a projection hint (execution
                       layer decides whether to pushdown).
    `skip`             number of rows to skip before the header.
    `encoding`         encoding (loader auto-detects; this is only a hint).
    """
    file: str = ""
    columns: tuple[ColumnRef, ...] = ()
    skip: int = 0
    encoding: str = "utf-8"
