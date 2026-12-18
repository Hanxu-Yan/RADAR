"""Layer 1.5 query understanding.

The LLM reads only the user query and initializes the three-field analysis
intent consumed by later exploration stages: target, output, and needs.
"""

from __future__ import annotations

from .._chat import explore_chat
from ...config import LLMConfig
from ...utils import coerce_list, robust_json_loads


_DECOMPOSE_SYSTEM = """\
You read a data-analysis query and summarize what is required to answer it.

Requirements:
1. Determine the required answer format (only include requirements
   stated in the query; do not make assumptions), including its shape, unit,
   precision, presentation, and any other output requirements.
2. Understand the intent of the query. In target, briefly summarize what the
   query asks us to determine. In needs, separately list each piece of data, 
   rule, or other information that must be known to answer it.

Output:

Return only this flat JSON object:

{
  "target": "a brief summary of what the query asks us to determine",
  "output": "the required answer format",
  "needs": ["data, rule, or other information that must be known"]
}

Use a string for target and output, and an array of strings for needs. Return no
other fields.
"""


def _string_list(value: object) -> list[str]:
    """Keep only non-empty strings from an LLM-produced JSON list."""
    return [
        item.strip()
        for item in coerce_list(value)
        if isinstance(item, str) and item.strip()
    ]


def _normalize_decomposition(raw: dict, query: str) -> dict:
    """Normalize Layer 1.5 output to the flat three-field JSON contract."""
    target = raw.get("target")
    output = raw.get("output")
    needs = _string_list(raw.get("needs"))
    return {
        "target": target.strip() if isinstance(target, str) and target.strip() else query,
        "output": output.strip() if isinstance(output, str) else "",
        "needs": needs or [query],
    }


def decompose_query(
    query: str,
    cfg: LLMConfig,
    *,
    usage_tally: "TokenTally | None" = None,
) -> dict:
    """Initialize the flat three-field analysis intent for a query.

    Falls back to the original query as both target and sole need on failure.
    """
    client = cfg.make_client()
    try:
        resp = explore_chat(
            client,
            usage_tally=usage_tally,
            trace_stage="explore.query_understanding",
            model=cfg.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _DECOMPOSE_SYSTEM},
                {"role": "user", "content": f"Query: {query}"},
            ],
        )
        content = resp.choices[0].message.content or "{}"
        raw = robust_json_loads(content)
        return _normalize_decomposition(raw, query)
    except Exception:
        return _normalize_decomposition({}, query)
