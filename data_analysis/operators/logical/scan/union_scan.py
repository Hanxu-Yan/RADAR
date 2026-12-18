"""UnionScan -- leaf op that UNION ALL BY NAME's multiple files."""
from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp, ColumnRef


@dataclass
class UnionScan(LogicalOp):
    """Load multiple files and UNION ALL BY NAME them.

    Injects a `src_col` column (default `__src`) whose value is the file
    relative path, allowing downstream Query to do cross-source dispatch.
    The `files` input typically comes from a Discover op.
    """
    files: tuple[str, ...] = ()
    columns: tuple[ColumnRef, ...] = ()
    skip: int = 0
    encoding: str = "utf-8"
    src_col: str = "__src"
