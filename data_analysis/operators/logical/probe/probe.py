"""Probe -- pure exploration primitive that inspects the real value
distribution of an already-loaded table.

Distinction from Discover:
  Discover lives at the filesystem layer (pre-load), finding candidate files
    via BM25 over filenames / pre-generated summaries. It does not touch
    file contents.
  Probe lives at the DuckDB layer (post-load), running DISTINCT / MIN / MAX
    / NULL% one-shot snapshots on a loaded table to see "what the real
    values look like". It does not touch the filesystem.

Why a dedicated op (instead of letting the agent write Query):
  Every op is recorded in the trajectory and counts against the step
  budget. If "exploratory SELECT DISTINCT" and "productive SELECT answer"
  are treated equivalently, the agent under budget pressure skips
  exploration and guesses values directly in production SQL. Probe is
  explicitly "non-committal exploration": it does not land a table, does
  not occupy a loaded_tables slot, and yields a text report -- the main
  agent sees what was done at a cost far lower than Query.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp


@dataclass
class Probe(LogicalOp):
    """Look at the real value distribution of an already-loaded table.

    Inputs:
      table:          DuckDB alias / table name (must already be in
                      state.loaded_tables).  Required.
      columns:        Column whitelist; empty → probe all columns up to
                      max_columns.
      max_values:     Cap on distinct values listed per column (default 10).
      include_range:  Also report min/max/null% for numeric columns.
      max_columns:    Cap on columns shown (default 12) when `columns` is
                      empty — avoids wide-table token blowup.
    """
    table: str = ""
    columns: tuple[str, ...] = ()
    max_values: int = 10
    include_range: bool = True
    max_columns: int = 12
