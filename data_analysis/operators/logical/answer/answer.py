"""Answer -- explicit terminal result."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..base import LogicalOp


ResultType = Literal[
    "number", "string", "boolean", "list", "json", "table", "artifact",
]

VALID_RESULT_TYPES: tuple[str, ...] = (
    "number", "string", "boolean", "list", "json", "table", "artifact",
)


@dataclass(kw_only=True)
class Answer(LogicalOp):
    """Terminate execution with an explicit result.

    `result` is always the final payload: an inline value for number/string/
    boolean/list/json/table, or file path(s) for artifact. Answer never pulls a
    value from an earlier table or trajectory step implicitly.
    """

    result_type: ResultType
    result: Any
