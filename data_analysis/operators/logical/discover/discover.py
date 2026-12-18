"""Source retrieval for an analysis question."""
from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp


@dataclass
class Discover(LogicalOp):
    """Retrieve up to top_k candidates, skipping excluded paths."""
    query: str = ""
    top_k: int = 8
    excluded: tuple[str, ...] = ()
