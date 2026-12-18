from __future__ import annotations

from datetime import datetime, timezone
import inspect
import os
import time
from urllib.parse import urlsplit

from ..llm_trace import (
    current_llm_trace_stage,
    llm_trace_active,
    record_llm_call,
)
from ..utils import make_json_safe


def _default_max_tokens() -> int:
    return int(os.environ.get("RADAR_MAX_OUTPUT_TOKENS", "32768"))


def _default_timeout() -> float:
    return float(os.environ.get("RADAR_LLM_TIMEOUT", "300"))


def _apply_provider_routing(kwargs, provider: str) -> None:
    if provider:
        extra = dict(kwargs.get("extra_body") or {})
        routing = dict(extra.get("provider") or {})
        routing.update(only=[provider], allow_fallbacks=False, require_parameters=True)
        extra["provider"] = routing
        kwargs["extra_body"] = extra


class _ChatCompletionsWrap:
    """Wrap openai.resources.chat.completions.Completions — injects:
      - extra_body.chat_template_kwargs.enable_thinking (if thinking disabled)
      - max_tokens default (avoid 4096 truncation)
      - timeout default (guard against LLM endpoint long-tail stall hanging one op)
    """

    def __init__(self, inner, disable_thinking: bool = False, provider: str = ""):
        self._inner = inner
        self._disable_thinking = disable_thinking
        self._provider = provider

    def create(self, **kwargs):
        model = str(kwargs.get("model", ""))
        is_gpt56 = model == "gpt-5.6" or model.startswith("gpt-5.6-")
        if is_gpt56:
            # GPT-5.6 accepts the default temperature and no third-party chat template parameters.
            kwargs.pop("temperature", None)
            extra = dict(kwargs.get("extra_body") or {})
            extra.pop("chat_template_kwargs", None)
            if extra:
                kwargs["extra_body"] = extra
            else:
                kwargs.pop("extra_body", None)
        elif self._disable_thinking:
            extra = kwargs.pop("extra_body", None) or {}
            tpl_kw = dict(extra.get("chat_template_kwargs", {}))
            tpl_kw.setdefault("enable_thinking", False)
            extra["chat_template_kwargs"] = tpl_kw
            kwargs["extra_body"] = extra
        if is_gpt56:
            if kwargs.get("tools"):
                # Use Responses for GPT-5.6 tool calls that require reasoning.
                # Chat Completions tool calls disable reasoning.
                kwargs["reasoning_effort"] = "none"
            else:
                reasoning_effort = os.environ.get("RADAR_REASONING_EFFORT")
                if reasoning_effort:
                    kwargs.setdefault("reasoning_effort", reasoning_effort)
        # Use max_completion_tokens for GPT-5.6 and preserve the caller budget.
        if is_gpt56:
            max_tokens = kwargs.pop("max_tokens", None)
            if max_tokens is not None:
                kwargs.setdefault("max_completion_tokens", max_tokens)
            kwargs.setdefault("max_completion_tokens", _default_max_tokens())
        else:
            kwargs.setdefault("max_tokens", _default_max_tokens())
        _apply_provider_routing(kwargs, self._provider)
        kwargs.setdefault("timeout", _default_timeout())
        trace_active = llm_trace_active()
        started_at = (
            datetime.now(timezone.utc).isoformat() if trace_active else ""
        )
        started = time.perf_counter() if trace_active else 0.0
        call_site = _caller_name() if trace_active else ""
        try:
            response = self._inner.create(**kwargs)
        except Exception as error:
            if trace_active:
                _record_call(
                    kwargs,
                    response=None,
                    error=error,
                    started=started,
                    started_at=started_at,
                    call_site=call_site,
                )
            raise
        if trace_active:
            _record_call(
                kwargs,
                response=response,
                error=None,
                started=started,
                started_at=started_at,
                call_site=call_site,
            )
        return response


class _ResponsesWrap:
    """Wrap Responses API calls with the same defaults and trace as Chat."""

    def __init__(self, inner, provider: str = ""):
        self._inner = inner
        self._provider = provider

    def create(self, **kwargs):
        model = str(kwargs.get("model", ""))
        is_gpt56 = model == "gpt-5.6" or model.startswith("gpt-5.6-")
        if is_gpt56:
            reasoning_effort = os.environ.get("RADAR_REASONING_EFFORT")
            if reasoning_effort:
                reasoning = dict(kwargs.get("reasoning") or {})
                reasoning.setdefault("effort", reasoning_effort)
                kwargs["reasoning"] = reasoning
        kwargs.setdefault("max_output_tokens", _default_max_tokens())
        _apply_provider_routing(kwargs, self._provider)
        kwargs.setdefault("timeout", _default_timeout())
        trace_active = llm_trace_active()
        started_at = (
            datetime.now(timezone.utc).isoformat() if trace_active else ""
        )
        started = time.perf_counter() if trace_active else 0.0
        call_site = _caller_name() if trace_active else ""
        try:
            response = self._inner.create(**kwargs)
        except Exception as error:
            if trace_active:
                _record_call(
                    kwargs,
                    response=None,
                    error=error,
                    started=started,
                    started_at=started_at,
                    call_site=call_site,
                )
            raise
        if trace_active:
            _record_call(
                kwargs,
                response=response,
                error=None,
                started=started,
                started_at=started_at,
                call_site=call_site,
            )
        return response


class _ChatWrap:
    def __init__(self, inner, disable_thinking: bool = False, provider: str = ""):
        self.completions = _ChatCompletionsWrap(inner.completions, disable_thinking, provider)


class _ClientWrap:
    """Drop-in for openai.OpenAI — injects defaults into chat.completions.create."""

    def __init__(self, inner, disable_thinking: bool = False, provider: str = ""):
        self._inner = inner
        self.chat = _ChatWrap(inner.chat, disable_thinking, provider)
        if hasattr(inner, "responses"):
            self.responses = _ResponsesWrap(inner.responses, provider)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def make_openai_client(api_key: str, base_url: str):
    """Create an OpenAI-compatible client with the configured request defaults."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    disable_thinking = os.environ.get("RADAR_DISABLE_THINKING", "0") in (
        "1", "true", "True",
    )
    provider = ""
    if urlsplit(str(client.base_url)).hostname == "openrouter.ai":
        provider = os.environ.get("RADAR_OPENROUTER_PROVIDER", "").strip()
    return _ClientWrap(client, disable_thinking=disable_thinking, provider=provider)


_SECRET_KEYS = {
    "api-key", "apikey", "authorization", "proxy-authorization",
    "x-api-key", "access-token", "refresh-token",
}


def _caller_name() -> str:
    """Return create's direct call site so the main agent and specialists can be distinguished."""

    frame = inspect.currentframe()
    caller = frame.f_back.f_back if frame and frame.f_back else None
    try:
        if caller is None:
            return ""
        module = caller.f_globals.get("__name__", "")
        return f"{module}:{caller.f_code.co_name}"
    finally:
        del frame
        del caller


def _as_json_value(value):
    if hasattr(value, "model_dump"):
        try:
            return _as_json_value(value.model_dump())
        except Exception:
            pass
    if isinstance(value, dict):
        return {
            str(key): _as_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_as_json_value(item) for item in value]
    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes)):
        try:
            return _as_json_value(vars(value))
        except Exception:
            pass
    return make_json_safe(value)


def _strip_opaque_response_fields(value):
    if isinstance(value, dict):
        return {
            key: _strip_opaque_response_fields(item)
            for key, item in value.items()
            if key != "encrypted_content"
        }
    if isinstance(value, list):
        return [_strip_opaque_response_fields(item) for item in value]
    return value


def _redact_secrets(value):
    """Redact only authentication fields; preserve prompts and data content for reproducibility."""

    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            normalized = str(key).strip().lower().replace("_", "-")
            if normalized in _SECRET_KEYS:
                out[str(key)] = "[REDACTED]"
            else:
                out[str(key)] = _redact_secrets(item)
        return out
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    return value


def _response_record(response) -> dict:
    choices = getattr(response, "choices", None) or []
    if not choices:
        output = _strip_opaque_response_fields(
            _as_json_value(getattr(response, "output", None)) or []
        )
        if not isinstance(output, list):
            output = [output]
        tool_calls = [
            item for item in output
            if isinstance(item, dict) and item.get("type") == "function_call"
        ]
        reasoning_parts = []
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            for part in item.get("summary") or []:
                if isinstance(part, dict) and part.get("text"):
                    reasoning_parts.append(str(part["text"]))
        return {
            "id": getattr(response, "id", None),
            "model": getattr(response, "model", None),
            "finish_reason": getattr(response, "status", None),
            "content": getattr(response, "output_text", None),
            "reasoning_content": "\n".join(reasoning_parts) or None,
            "tool_calls": tool_calls,
            "output": output,
            "usage": _as_json_value(getattr(response, "usage", None)),
        }
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice is not None else None
    message_payload = _as_json_value(message) if message is not None else {}
    if not isinstance(message_payload, dict):
        message_payload = {"value": message_payload}

    reasoning = None
    for key in ("reasoning_content", "reasoning", "thinking", "thought"):
        candidate = message_payload.get(key)
        if candidate is None and message is not None:
            candidate = getattr(message, key, None)
        if isinstance(candidate, str) and candidate:
            reasoning = candidate
            break

    return {
        "id": getattr(response, "id", None),
        "model": getattr(response, "model", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "content": (
            getattr(message, "content", None) if message is not None else None
        ),
        "reasoning_content": reasoning,
        "tool_calls": message_payload.get("tool_calls"),
        "message": message_payload,
        "usage": _as_json_value(getattr(response, "usage", None)),
    }


def _record_call(
    request_kwargs: dict,
    *,
    response,
    error: Exception | None,
    started: float,
    started_at: str,
    call_site: str,
) -> None:
    """Trace construction is fail-open; no exception may propagate to the main flow."""

    try:
        record_llm_call({
            "stage": current_llm_trace_stage() or "unscoped",
            "call_site": call_site,
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.perf_counter() - started, 3),
            "status": "error" if error is not None else "ok",
            "request": _redact_secrets(_as_json_value(request_kwargs)),
            "response": (
                _response_record(response) if response is not None else None
            ),
            "error": (
                {
                    "type": type(error).__name__,
                    "message": str(error),
                }
                if error is not None else None
            ),
        })
    except Exception:
        return
