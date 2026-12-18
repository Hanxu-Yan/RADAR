"""Deterministic presentation formatting for typed scalar answers."""
from __future__ import annotations

import math
import re
from typing import Any


_YESNO_RE = re.compile(
    r"\byes\b\W{0,5}\bor\b\W{0,5}\bno\b",
    re.IGNORECASE,
)
_TRUEFALSE_RE = re.compile(
    r"\btrue\b\W{0,5}\bor\b\W{0,5}\bfalse\b",
    re.IGNORECASE,
)
_AS_INT_PATTERNS = (
    "as an integer",
    "as integer",
    "express as integer",
    "express the number as an integer",
    "nearest integer",
    "nearest whole number",
)
_WORD_TO_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}
_ROUND_DIGIT_RE = re.compile(
    r"round(?:ed)?\b[^.\d]{0,40}?(\d+)\s*(?:decimal|decimals?|dp|places?)",
    re.IGNORECASE,
)
_ROUND_WORD_RE = re.compile(
    r"round(?:ed)?\b[^.]{0,40}?("
    + "|".join(_WORD_TO_NUM)
    + r")\s*(?:decimal|decimals?|dp|places?)",
    re.IGNORECASE,
)
_DECIMAL_DIGIT_RE = re.compile(
    r"\bto\s+(\d+)\s*(?:decimal|decimals?|dp|places?)",
    re.IGNORECASE,
)
_DECIMAL_WORD_RE = re.compile(
    r"\bto\s+("
    + "|".join(_WORD_TO_NUM)
    + r")\s*(?:decimal|decimals?|dp|places?)",
    re.IGNORECASE,
)


def _detect_round_n(question: str) -> int | None:
    for pattern in (_ROUND_DIGIT_RE, _DECIMAL_DIGIT_RE):
        match = pattern.search(question)
        if match:
            return int(match.group(1))
    for pattern in (_ROUND_WORD_RE, _DECIMAL_WORD_RE):
        match = pattern.search(question)
        if match:
            return _WORD_TO_NUM[match.group(1).lower()]
    return None


def coerce_answer_to_question_format(
    value: Any,
    question: str,
    result_type: str,
) -> tuple[Any, str]:
    """Return the question-formatted value and its final output type."""
    if value is None:
        return None, result_type

    question_lower = (question or "").lower()
    if result_type == "boolean":
        if _YESNO_RE.search(question_lower):
            return ("Yes" if value else "No"), "string"
        if _TRUEFALSE_RE.search(question_lower):
            return ("True" if value else "False"), "string"
        return value, result_type

    if result_type != "number":
        return value, result_type

    decimals = _detect_round_n(question_lower)
    if decimals is not None:
        return round(float(value), decimals), result_type
    if any(pattern in question_lower for pattern in _AS_INT_PATTERNS):
        return int(round(float(value))), result_type
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value), result_type
    return value, result_type
