"""Python -- notebook-style compute op.

``inputs`` declares the loaded tables exposed through ``tables[name]``;
``output`` names a DataFrame/Series result table. The runtime also observes
streams, scalar values, final expressions, and written artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp


@dataclass
class Python(LogicalOp):
    """Typed envelope around a free-form Python code block."""
    code: str = ""
    inputs: tuple[str, ...] = ()
    output: str = ""
