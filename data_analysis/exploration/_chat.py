"""Share model calls and token accounting across exploration stages.

EXPLORE_LLM_TIMEOUT limits each attempt. If both attempts fail, the caller
decides how to handle the error."""
from __future__ import annotations

from contextlib import nullcontext
import os
import threading
from typing import Any

from ..llm_trace import llm_trace_stage


def _default_timeout() -> float:
    return float(os.environ.get("EXPLORE_LLM_TIMEOUT", "90"))


def extract_cached_input_tokens(usage: Any) -> int:
    """Read `usage.prompt_tokens_details.cached_tokens` defensively.

    Standard OpenAI-compatible usage field: with prefix caching enabled, the
    server reports the number of cache-hit input tokens in
    prompt_tokens_details.cached_tokens. The SDK may expose it as an attr
    or a dict; both are handled here. Returns 0 for endpoints where it is
    disabled / unsupported.
    """
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None and hasattr(usage, "get"):
        try:
            details = usage.get("prompt_tokens_details")
        except Exception:
            details = None
    if details is None:
        return 0
    v = getattr(details, "cached_tokens", None)
    if v is None and hasattr(details, "get"):
        try:
            v = details.get("cached_tokens")
        except Exception:
            v = None
    return int(v) if v is not None else 0


class TokenTally:
    """Thread-safely accumulate token usage across production Explore LLM stages."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.cached_input_tokens = 0
        self.n_calls = 0
        self._lock = threading.Lock()

    def add(self, usage: Any) -> None:
        if usage is None:
            return
        # OpenAI usage shape: prompt_tokens / completion_tokens / total_tokens.
        # SDKs may expose this as attr or dict — handle both.
        def _get(name: str) -> int:
            v = getattr(usage, name, None)
            if v is None and hasattr(usage, "get"):
                try:
                    v = usage.get(name)
                except Exception:
                    v = None
            return int(v) if v is not None else 0
        cached = extract_cached_input_tokens(usage)
        with self._lock:
            self.input_tokens += _get("prompt_tokens")
            self.output_tokens += _get("completion_tokens")
            self.total_tokens += _get("total_tokens")
            self.cached_input_tokens += cached
            self.n_calls += 1

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "input": self.input_tokens,
                "output": self.output_tokens,
                "total": self.total_tokens,
                "cached_input": self.cached_input_tokens,
                "n_calls": self.n_calls,
            }


def _looks_like_truncated_json(content: str | None) -> bool:
    """Detect JSON content that was likely truncated by max_tokens.

    When callers use response_format=json_object but thinking burns the
    max_tokens budget, content gets cut and the caller's robust_json_loads
    raises JSONDecodeError outside this module's try-block, so the no-think
    fallback never fires. By proactively try-parsing on the main response,
    parse failure is treated as an API exception and routed to fallback.

    Truncated iff content is empty / not dict-shaped / json.loads raises.
    """
    if not content or not content.strip():
        return True
    s = content.strip()
    if not (s.startswith("{") or s.startswith("[")):
        return False
    import json
    try:
        json.loads(s)
        return False
    except json.JSONDecodeError:
        return True


def explore_chat(
    client: Any,
    *,
    usage_tally: TokenTally | None = None,
    trace_stage: str | None = None,
    **kwargs: Any,
) -> Any:
    """Wrapper around `client.chat.completions.create` with timeout + no-think fallback.

    All kwargs are forwarded; the default timeout is injected only when the
    caller hasn't explicitly passed `timeout`.

    Fallback path (retry once with thinking disabled + larger max_tokens) fires when:
      a) the main call raises (timeout / network / API error), OR
      b) `response_format={"type":"json_object"}` is set but returned content
         isn't valid JSON (thinking burned the max_tokens budget, cutting
         the JSON body).

    `usage_tally` (keyword-only, default None): if provided, response.usage
    from the main call and any no-think retry are both added. When omitted,
    behaviour is identical to the pre-tally version.
    """
    kwargs.setdefault("timeout", _default_timeout())
    wants_json = (
        isinstance(kwargs.get("response_format"), dict)
        and kwargs["response_format"].get("type") == "json_object"
    )
    main_exc: Exception | None = None
    resp = None
    try:
        scope = (
            llm_trace_stage(trace_stage) if trace_stage else nullcontext()
        )
        with scope:
            resp = client.chat.completions.create(**kwargs)
        if usage_tally is not None:
            usage_tally.add(getattr(resp, "usage", None))
    except Exception as e:
        main_exc = e

    if main_exc is None and resp is not None:
        if not wants_json:
            return resp
        content = getattr(resp.choices[0].message, "content", "") or ""
        if not _looks_like_truncated_json(content):
            return resp

    model = str(kwargs.get("model", ""))
    is_gpt56 = model == "gpt-5.6" or model.startswith("gpt-5.6-")
    if is_gpt56:
        kwargs.pop("temperature", None)
        kwargs["reasoning_effort"] = "none"
        extra = dict(kwargs.get("extra_body") or {})
        extra.pop("chat_template_kwargs", None)
        if extra:
            kwargs["extra_body"] = extra
        else:
            kwargs.pop("extra_body", None)
    else:
        extra = dict(kwargs.get("extra_body") or {})
        tpl_kw = dict(extra.get("chat_template_kwargs", {}))
        tpl_kw["enable_thinking"] = False
        extra["chat_template_kwargs"] = tpl_kw
        kwargs["extra_body"] = extra
    kwargs["max_tokens"] = max(int(kwargs.get("max_tokens") or 0), 32768)
    retry_stage = (
        f"{trace_stage}.no_think_retry" if trace_stage else None
    )
    scope = llm_trace_stage(retry_stage) if retry_stage else nullcontext()
    with scope:
        resp2 = client.chat.completions.create(**kwargs)
    if usage_tally is not None:
        usage_tally.add(getattr(resp2, "usage", None))
    return resp2
