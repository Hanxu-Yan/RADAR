"""Small utilities."""
from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any


# Reasoning-model output often contains <think>...</think>. Kept in sync with
# planning/agent.py::_extract_json; explore / planner LLM calls share this entry.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(
    r"<think>(?:(?!</think>)[\s\S])*$", re.IGNORECASE,
)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


_OBJ_NONGREEDY_RE = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def _try_parse(s: str) -> "dict | None":
    """Try several flavours of JSON parse, strict to lenient."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # strict=False allows unescaped tab/newline / control chars inside strings.
    # Explore inspector's row_excerpt is often a file's first line (may contain
    # control chars); the LLM does not escape these, so strict json.loads dies.
    try:
        return json.loads(s, strict=False)
    except json.JSONDecodeError:
        pass
    return None


def robust_json_loads(content: str) -> dict:
    """JSON loads tolerant to reasoning-model preambles.

    Order:
      1. Strip paired <think>...</think> + unclosed <think>...$
      2. ```fenced``` code block first
      3. plain json.loads(strict=True) -> json.loads(strict=False)
      4. Fallback to outermost {...} slice
      5. Multiple {...} candidates (LLM occasionally emits two JSON blocks)
    Raises json.JSONDecodeError matching json.loads, so callers need no
    exception-handling changes.
    """
    if not content:
        raise json.JSONDecodeError("empty content", content or "", 0)
    raw = _THINK_RE.sub("", content)
    raw = _UNCLOSED_THINK_RE.sub("", raw).strip()
    if raw:
        m = _FENCE_RE.search(raw)
        if m:
            parsed = _try_parse(m.group(1).strip())
            if parsed is not None:
                return parsed
        parsed = _try_parse(raw)
        if parsed is not None:
            return parsed
        m = _OBJ_RE.search(raw)
        if m:
            parsed = _try_parse(m.group(0))
            if parsed is not None:
                return parsed
        # Fallback 2: multiple balanced {...} candidates, try each with strict=False.
        # Guards against LLM emitting two JSON blocks or greedy match mixing
        # outer and inner objects.
        for cand in _OBJ_NONGREEDY_RE.findall(raw):
            parsed = _try_parse(cand)
            if isinstance(parsed, dict):
                return parsed
    raise json.JSONDecodeError(
        f"could not extract JSON: {content[:200]!r}", content, 0,
    )


def coerce_list(value: Any) -> list:
    """LLM often emits {"key": null} instead of {"key": []}; dict.get(key, [])
    returns None when key is present with null value, and iterating triggers
    TypeError: 'NoneType' object is not iterable. This helper wraps
    "non-list -> []" so callers write `coerce_list(raw.get("key"))` and avoid
    the None default trap entirely.
    """
    return value if isinstance(value, list) else []


def make_json_safe(obj: Any) -> Any:
    """Recursively convert non-JSON-native values to JSON-safe ones.

    Handles: Decimal → float, tuple → list, set → list, bytes → str,
    datetime-like → str(). Plain dict / list / scalar types pass through.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (tuple, list)):
        return [make_json_safe(x) for x in obj]
    if isinstance(obj, set):
        return [make_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, bytes):
        try:
            return obj.decode("utf-8")
        except UnicodeDecodeError:
            return obj.hex()
    # datetime, numpy scalars, etc. → fall back to repr
    return str(obj)
