"""Shared types for logical operators."""
from __future__ import annotations

from dataclasses import dataclass


ColumnRef = str       # raw column name, no qualifier


@dataclass
class LogicalOp:
    """Marker base class for typed operations in the flat trajectory."""
