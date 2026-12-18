from __future__ import annotations

from dataclasses import dataclass

from ..base import LogicalOp


@dataclass
class Bash(LogicalOp):
    """Execute an unrestricted shell command within the dataset directory."""

    command: str = ""

