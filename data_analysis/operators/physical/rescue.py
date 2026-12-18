"""Retry a failed operator with model-generated SQL or Python corrections.

Each attempt uses execution feedback from the same operator. Set
OP_SPECIALIST_BUDGET to limit repair turns (default 3) or OP_SPECIALIST=0
to disable retries."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

from ...exploration._chat import extract_cached_input_tokens


@dataclass
class SpecialistConfig:
    api_key: str
    base_url: str
    model: str
    budget: int
    enabled: bool
    max_tokens: int = 8192
    disable_thinking: bool = False

    @classmethod
    def from_env(cls) -> "SpecialistConfig":
        budget = int(os.environ.get("OP_SPECIALIST_BUDGET", "3"))
        enabled_flag = (
            os.environ.get("OP_SPECIALIST", "1") not in ("0", "false", "False")
        )
        max_tokens = int(os.environ.get("OP_SPECIALIST_MAX_TOKENS", "8192"))
        # Default disable_thinking="1" (unset env counts as on). Only explicit
        # "0"/"false" keeps thinking enabled.
        disable_thinking = os.environ.get(
            "OP_SPECIALIST_DISABLE_THINKING", "1"
        ) not in ("0", "false", "False")
        from ...runtime_settings import resolve_agent_endpoint, resolve_model
        key, base_url = resolve_agent_endpoint(required=False)
        return cls(
            api_key=key,
            base_url=base_url,
            model=resolve_model(os.environ.get(
                "OP_SPECIALIST_MODEL",
                os.environ.get(
                    "AGENT_MODEL",
                    os.environ.get("EXPLORE_MODEL", "deepseek-v4-flash"),
                ),
            )),
            budget=budget,
            enabled=enabled_flag and bool(key and base_url),
            max_tokens=max_tokens, disable_thinking=disable_thinking,
        )


def _client(cfg: SpecialistConfig):
    from ...runtime_settings import get_openai_client
    return get_openai_client(cfg.api_key, cfg.base_url)


@dataclass
class SpecialistResult:
    """Outcome of an in-op rescue attempt."""
    success: bool
    final_payload: str = ""
    final_tool_output: str = ""
    trace: list[dict] = field(default_factory=list)
    giveup: bool = False
    turns_used: int = 0
    tokens: dict = field(default_factory=lambda: {
        "in": 0, "out": 0, "cached_input": 0,
    })


def _value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _uses_responses_api(model: str) -> bool:
    return model == "gpt-5.6" or model.startswith("gpt-5.6-")


def _responses_input(
    messages: list[dict[str, Any]],
    start: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages[start:]:
        role = str(message.get("role") or "")
        if role in {"system", "assistant"}:
            continue
        content = str(message.get("content") or "")
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": str(message.get("tool_call_id") or ""),
                "output": content,
            })
        else:
            items.append({"role": role or "user", "content": content})
    return items


def _responses_output_items(response: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in _value(response, "output", None) or []:
        if isinstance(item, dict):
            items.append(dict(item))
        elif hasattr(item, "model_dump"):
            items.append(item.model_dump(exclude_none=True))
        else:
            items.append({
                key: value
                for key, value in vars(item).items()
                if value is not None
            })
    return items


def _adapt_responses_response(response: Any) -> Any:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls: list[Any] = []
    for item in _value(response, "output", None) or []:
        item_type = str(_value(item, "type", "") or "")
        if item_type == "function_call":
            calls.append(SimpleNamespace(
                id=str(
                    _value(item, "call_id", "")
                    or _value(item, "id", "")
                ),
                function=SimpleNamespace(
                    name=str(_value(item, "name", "") or ""),
                    arguments=str(_value(item, "arguments", "{}") or "{}"),
                ),
            ))
        elif item_type == "message":
            for part in _value(item, "content", None) or []:
                text = _value(part, "text", "")
                if text:
                    content_parts.append(str(text))
        elif item_type == "reasoning":
            for part in _value(item, "summary", None) or []:
                text = _value(part, "text", "")
                if text:
                    reasoning_parts.append(str(text))

    content = str(_value(response, "output_text", "") or "")
    if not content:
        content = "\n".join(content_parts)
    raw_usage = _value(response, "usage", None)
    if raw_usage is None:
        usage = None
    else:
        input_tokens = int(_value(raw_usage, "input_tokens", 0) or 0)
        output_tokens = int(_value(raw_usage, "output_tokens", 0) or 0)
        usage = SimpleNamespace(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=int(
                _value(raw_usage, "total_tokens", 0)
                or input_tokens + output_tokens
            ),
            prompt_tokens_details=_value(
                raw_usage, "input_tokens_details", None,
            ),
        )
    return SimpleNamespace(
        id=_value(response, "id", None),
        usage=usage,
        choices=[SimpleNamespace(message=SimpleNamespace(
            content=content,
            reasoning_content="\n".join(reasoning_parts),
            tool_calls=calls,
        ))],
    )


def run_rescue_loop(
    *,
    system_prompt: str,
    user_prompt: str,
    tool_name: str,
    tool_schema: dict,
    tool_handler: Callable[[dict], tuple[str, bool]],
    payload_key: str,                    # "sql" for Query, "code" for Python
    cfg: SpecialistConfig | None = None,
) -> SpecialistResult:
    """Generic in-op repair loop.

    Protocol:
      1. Specialist sees system/user prompts + error context.
      2. On each turn, it MUST emit exactly one tool_call (run_sql/run_python),
         OR output a literal `GIVEUP: <reason>` to quit early.
      3. `tool_handler(args)` runs the tool and returns `(output_text, ok)`.
         `ok=True` → rescue succeeded, return immediately with `success=True`.
      4. `ok=False` → feed the tool output back as tool message, next turn.
      5. Budget exhausted without success → return `success=False` + trace.

    Callers adapt their own system/user prompt to frame the task;
    this loop just manages the turn-by-turn orchestration.
    """
    if cfg is None:
        cfg = SpecialistConfig.from_env()
    out = SpecialistResult(success=False)
    if not cfg.enabled:
        return out

    client = _client(cfg)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tools = [{"type": "function", "function": tool_schema}]
    use_responses = _uses_responses_api(cfg.model)
    previous_response_id = ""
    sent_message_count = 0
    manual_replay = False
    replay_input: list[dict[str, Any]] = []

    extra_body: dict[str, Any] = {}
    if cfg.disable_thinking:
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}

    for turn in range(cfg.budget):
        out.turns_used = turn + 1
        try:
            if use_responses:
                if not hasattr(client, "responses"):
                    raise RuntimeError(
                        "OpenAI client has no Responses API support"
                    )
                new_input = _responses_input(messages, sent_message_count)
                request_input = (
                    [*replay_input, *new_input]
                    if manual_replay else new_input
                )
                create_kwargs: dict[str, Any] = {
                    "model": cfg.model,
                    "instructions": system_prompt,
                    "input": request_input,
                    "tools": [{"type": "function", **dict(tool_schema)}],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "reasoning": {"effort": "high", "context": "all_turns"},
                    "max_output_tokens": cfg.max_tokens,
                    "include": ["reasoning.encrypted_content"],
                    "store": not manual_replay,
                }
                if previous_response_id:
                    create_kwargs["previous_response_id"] = previous_response_id
                raw_response = client.responses.create(**create_kwargs)
                response_id = str(_value(raw_response, "id", "") or "")
                if not response_id:
                    raise RuntimeError("Responses API returned no response id")
                resp = _adapt_responses_response(raw_response)
                replay_input.extend(new_input)
                replay_input.extend(_responses_output_items(raw_response))
                manual_replay = (
                    manual_replay
                    or _value(raw_response, "store", True) is False
                )
                previous_response_id = (
                    "" if manual_replay else response_id
                )
                sent_message_count = len(messages)
            else:
                create_kwargs = dict(
                    model=cfg.model, temperature=0.0,
                    messages=messages, tools=tools,
                    max_tokens=cfg.max_tokens,
                )
                if extra_body:
                    create_kwargs["extra_body"] = extra_body
                resp = client.chat.completions.create(**create_kwargs)
        except Exception as e:
            out.trace.append({"turn": turn + 1, "phase": "api_error",
                              "error": f"{type(e).__name__}: {str(e)[:120]}"})
            return out

        usage = resp.usage
        if usage:
            out.tokens["in"] += getattr(usage, "prompt_tokens", 0) or 0
            out.tokens["out"] += getattr(usage, "completion_tokens", 0) or 0
            out.tokens["cached_input"] += extract_cached_input_tokens(usage)

        msg = resp.choices[0].message
        text = (msg.content or "").strip()
        rc_text = ""
        if hasattr(msg, "model_dump"):
            md = msg.model_dump()
            for k in ("reasoning_content", "reasoning", "thinking", "thought"):
                v = md.get(k)
                if isinstance(v, str) and v.strip():
                    rc_text = v
                    break

        if text.upper().startswith("GIVEUP"):
            out.giveup = True
            out.trace.append({"turn": turn + 1, "phase": "giveup",
                              "reason": text[:200]})
            return out

        if not msg.tool_calls:
            out.trace.append({"turn": turn + 1, "phase": "no_tool_call",
                              "content": text})
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": text or "(empty)",
            }
            if rc_text:
                asst_msg["reasoning_content"] = rc_text
            messages.append(asst_msg)
            messages.append({
                "role": "user",
                "content": (
                    "You must emit a tool_call or a line starting with `GIVEUP: <reason>`."
                ),
            })
            continue

        # Only handle the first tool call (multi-call convergence is harder to debug).
        tc = msg.tool_calls[0]
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "content": text,
            "tool_calls": [{
                "id": tc.id, "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }],
        }
        if rc_text:
            asst_msg["reasoning_content"] = rc_text
        messages.append(asst_msg)
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}

        payload = args.get(payload_key, "") if isinstance(args, dict) else ""
        tool_output, ok = tool_handler(args if isinstance(args, dict) else {})

        # Debug-friendly: full payload / tool_output dump (the tool_output
        # shown to the model is 4000-capped; trace stores the full thing).
        out.trace.append({
            "turn": turn + 1,
            "tool": tc.function.name,
            "assistant_text": text,
            "payload": str(payload),
            "result": str(tool_output),
            "ok": ok,
        })

        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": str(tool_output)[:4000],
        })

        if ok:
            out.success = True
            out.final_payload = payload
            out.final_tool_output = tool_output
            return out

        if _is_repeat_failure(out.trace):
            messages.append({
                "role": "user",
                "content": (
                    "Your last two attempts produced an identical error with "
                    "near-identical code. Continuing to tweak the same approach "
                    "will not work. Try a different approach."
                ),
            })

    return out


_REPEAT_HEAD = 200  # compare head N chars of result, ignore line-number drift in long tracebacks


def _is_repeat_failure(trace: list[dict]) -> bool:
    """Two or more consecutive failed tool_calls where the head of both payload
    and result is nearly identical (first _REPEAT_HEAD chars), indicating a
    deterministic loop."""
    fails = [t for t in trace if t.get("tool") and t.get("ok") is False]
    if len(fails) < 2:
        return False
    a, b = fails[-2], fails[-1]
    pa, pb = str(a.get("payload", ""))[:_REPEAT_HEAD], str(b.get("payload", ""))[:_REPEAT_HEAD]
    ra, rb = str(a.get("result", ""))[:_REPEAT_HEAD], str(b.get("result", ""))[:_REPEAT_HEAD]
    return pa == pb and ra == rb
