from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
from typing import Any

from ..executor.op_executor import OpExecError, execute_typed_op
from ..executor.state import ExecState
from ..exploration._chat import extract_cached_input_tokens
from ..operators.logical import Answer, LogicalOp, Python, Query
from ..optimizer.rule import (
    RuleEngine,
    RuleReject,
    RuleRewriteOp,
    RuleSubstituteResult,
    default_engine,
)
from .agent import (
    AgentConfig,
    OpTypeError,
    _append_explain_hint,
    _client,
    _extract_json,
    _extract_reasoning_content,
    _refresh_substituted_query_result,
    parse_op,
)
from .agent_prompts import build_agent_messages


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_STRING_ARRAY = {"type": "array", "items": {"type": "string"}}

TOOLS = [
    _tool(
        "discover",
        "Find source files by semantic query or wildcard path pattern.",
        {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "default": 8},
            "excluded": _STRING_ARRAY,
        },
        ["query"],
    ),
    _tool(
        "bash",
        "List, search, or read files with a shell command in the dataset directory.",
        {"command": {"type": "string"}},
        ["command"],
    ),
    _tool(
        "scan",
        "Load one structured source as a DuckDB table.",
        {
            "file": {"type": "string"},
            "columns": _STRING_ARRAY,
            "skip": {"type": "integer", "default": 0},
            "encoding": {"type": "string", "default": "utf-8"},
        },
        ["file"],
    ),
    _tool(
        "union_scan",
        "Load and union multiple structured sources by column name.",
        {
            "files": _STRING_ARRAY,
            "columns": _STRING_ARRAY,
            "skip": {"type": "integer", "default": 0},
            "src_col": {"type": "string", "default": "__src"},
        },
        ["files"],
    ),
    _tool(
        "probe",
        "Inspect distinct values, ranges, and null rates of a loaded table.",
        {
            "table": {"type": "string"},
            "columns": _STRING_ARRAY,
            "max_values": {"type": "integer", "default": 10},
            "include_range": {"type": "boolean", "default": True},
            "max_columns": {"type": "integer", "default": 12},
        },
        ["table"],
    ),
    _tool(
        "query",
        "Run DuckDB SQL against loaded table aliases.",
        {
            "sql": {"type": "string"},
            "inputs": _STRING_ARRAY,
            "output": {"type": "string", "default": ""},
        },
        ["sql"],
    ),
    _tool(
        "python",
        "Run a Python computation with loaded tables available by declared alias.",
        {
            "code": {"type": "string"},
            "inputs": _STRING_ARRAY,
            "output": {"type": "string", "default": ""},
        },
        ["code"],
    ),
    _tool(
        "answer",
        "Return the final answer and terminate.",
        {
            "result_type": {
                "type": "string",
                "enum": [
                    "number", "string", "boolean", "list",
                    "json", "table", "artifact",
                ],
            },
            "result": {"description": "The final JSON-compatible answer."},
        },
        ["result_type", "result"],
    ),
]

_ANSWER_TOOL = [next(t for t in TOOLS if t["function"]["name"] == "answer")]
_PYTHON_TOOL = [next(t for t in TOOLS if t["function"]["name"] == "python")]

_INLINE_TOOL_RESULT_CHARS = 30 * 1024
_TOOL_RESULT_PREVIEW_CHARS = 2 * 1024



@dataclass
class _ResponsesSession:
    previous_response_id: str = ""
    sent_message_count: int = 0
    manual_replay: bool = False
    replay_input: list[dict[str, Any]] = field(default_factory=list)


def _uses_responses_api(model: str, tools: list[dict[str, Any]]) -> bool:
    return bool(tools) and (
        model == "gpt-5.6" or model.startswith("gpt-5.6-")
    )


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"type": "function", **dict(tool["function"])}
        for tool in tools
    ]


def _responses_instructions(messages: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        str(message.get("content") or "")
        for message in messages
        if message.get("role") == "system"
    )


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
    message = SimpleNamespace(
        content=content,
        reasoning_content="\n".join(reasoning_parts),
        tool_calls=calls,
    )
    return SimpleNamespace(
        id=_value(response, "id", None),
        usage=usage,
        choices=[SimpleNamespace(message=message)],
    )


def _create_response(
    client: Any,
    cfg: AgentConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    final: bool = False,
    force_tool: str = "",
    responses_session: _ResponsesSession | None = None,
) -> Any:
    forced_name = force_tool or ("answer" if final else "")
    if _uses_responses_api(cfg.model, tools):
        session = responses_session or _ResponsesSession()
        new_input = _responses_input(messages, session.sent_message_count)
        request_input = (
            [*session.replay_input, *new_input]
            if session.manual_replay else new_input
        )
        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "instructions": _responses_instructions(messages),
            "input": request_input,
            "tools": _responses_tools(tools),
            "tool_choice": (
                {"type": "function", "name": forced_name}
                if forced_name else "required"
            ),
            "reasoning": {"effort": "high", "context": "all_turns"},
            "include": ["reasoning.encrypted_content"],
            "store": not session.manual_replay,
        }
        if session.previous_response_id:
            kwargs["previous_response_id"] = session.previous_response_id
        raw_response = client.responses.create(**kwargs)
        response = _adapt_responses_response(raw_response)
        response_id = str(_value(raw_response, "id", "") or "")
        if not response_id:
            raise RuntimeError("Responses API returned no response id")
        session.replay_input.extend(new_input)
        session.replay_input.extend(_responses_output_items(raw_response))
        session.manual_replay = (
            session.manual_replay
            or _value(raw_response, "store", True) is False
        )
        session.previous_response_id = (
            "" if session.manual_replay else response_id
        )
        session.sent_message_count = len(messages)
        return response

    kwargs = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
        "tools": tools,
    }
    if forced_name:
        kwargs["tool_choice"] = {
            "type": "function",
            "function": {"name": forced_name},
        }
        kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": False},
        }
    return client.chat.completions.create(**kwargs)


def _usage(state: ExecState, usage: Any) -> None:
    if not usage:
        return
    state.total_tokens += getattr(usage, "total_tokens", 0) or 0
    state.total_input_tokens += getattr(usage, "prompt_tokens", 0) or 0
    state.total_output_tokens += getattr(usage, "completion_tokens", 0) or 0
    state.total_cached_input_tokens += extract_cached_input_tokens(usage)


def _value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _message_reasoning(message: Any) -> str:
    extracted = _extract_reasoning_content(message)
    if extracted:
        return extracted
    return str(_value(message, "reasoning_content", "") or "")


def _tool_calls(message: Any) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []
    for index, call in enumerate(_value(message, "tool_calls", None) or []):
        function = _value(call, "function", {})
        calls.append({
            "id": str(_value(call, "id", "") or f"call_{index}"),
            "name": str(_value(function, "name", "") or ""),
            "arguments": _value(function, "arguments", "{}") or "{}",
        })
    return calls


def _assistant_message(
    content: str,
    calls: list[dict[str, str]],
    reasoning_content: str = "",
) -> dict[str, Any]:
    message = {
        "role": "assistant",
        "content": content,
    }
    if calls:
        message["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call["arguments"],
                },
            }
            for call in calls
        ]
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    return message


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    parsed = json.loads(str(raw or "{}"))
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def _matching_table(state: ExecState, duckdb_name: str) -> str:
    for alias, info in reversed(tuple(state.loaded_tables.items())):
        if alias == duckdb_name or info.duckdb_name == duckdb_name:
            return f"[{alias}] {info.short_repr()}"
    return ""


def _bash_step_observation(step: Any) -> str:
    command = str(getattr(step.op, "command", "") or "")
    command_label = "  command:"
    if len(command) > 6000:
        command_label = (
            f"  command (truncated; 6000/{len(command)} chars shown):"
        )
        command = command[:6000]
    output = getattr(step.result, "_tool_full_output", None)
    if output is None:
        output = step.result.bash_output
    return "\n".join([
        f"step {step.step_idx}  Bash",
        command_label,
        command,
        "  tool_result" + (" (error):" if not step.success else ":"),
        output,
    ])


def _compact_tool_result(state: ExecState, observation: str) -> str:
    """Put only a preview of large results into context and keep the full text in a temporary file readable during this turn."""
    if len(observation) <= _INLINE_TOOL_RESULT_CHARS:
        return observation
    directory = getattr(state, "_tool_result_dir", "")
    if not directory:
        directory = tempfile.mkdtemp(prefix="radar-tool-results-")
        state._tool_result_dir = directory
        state._tool_result_count = 0
    state._tool_result_count += 1
    path = Path(directory) / (
        f"tool-result-{state._tool_result_count}.txt"
    )
    path.write_text(observation, encoding="utf-8")
    size_kb = len(observation.encode("utf-8")) / 1024
    preview = observation[:_TOOL_RESULT_PREVIEW_CHARS]
    return (
        "<persisted-output>\n"
        f"Output too large ({size_kb:.1f}KB). Full output saved to: {path}\n\n"
        "Preview (first 2KB):\n"
        f"{preview}\n"
        "</persisted-output>"
    )


def _cleanup_tool_results(state: ExecState) -> None:
    directory = getattr(state, "_tool_result_dir", "")
    if directory:
        shutil.rmtree(directory, ignore_errors=True)




def _step_observation(state: ExecState) -> str:
    """Format the completed step as a tool result."""
    if not state.trajectory:
        return "No trajectory step was recorded."
    step = state.trajectory[-1]
    lines = [
        _bash_step_observation(step)
        if step.op_kind == "Bash" and step.result is not None
        else step.short_repr()
    ]
    if step.op_kind == "Query":
        executed_sql = (
            getattr(step.result, "executed_sql", "")
            if step.result is not None else ""
        ) or getattr(step.op, "sql", "")
        original_sql = getattr(step.op, "sql", "")
        if (
            step.result is not None
            and step.result.physical_kind == "query_rescued"
            and executed_sql.strip() != original_sql.strip()
        ):
            lines.extend(["requested_sql (failed):", original_sql])
        lines.extend(["executed_sql (complete):", executed_sql])
    elif step.op_kind == "Python":
        lines.extend(["executed_code (complete):", getattr(step.op, "code", "")])
    elif step.op_kind == "Discover" and step.result is not None:
        files = list(getattr(step.result, "discover_files", None) or [])
        lines.append(f"returned_paths ({len(files)}):")
        lines.extend(files)
    if step.result is not None and step.result.duckdb_name:
        table = _matching_table(state, step.result.duckdb_name)
        if table:
            lines.extend(["table_observation:", table])
    hint = next(
        (h for h in reversed(state.explain_hints) if h.step_idx == step.step_idx),
        None,
    )
    if hint is not None:
        for rewrite in hint.applied_rewrites:
            lines.append(
                f"rewrite: {rewrite.get('rule', '?')}: "
                f"{rewrite.get('action') or rewrite.get('reason') or ''}"
            )
    return "\n".join(str(line) for line in lines if str(line))


def _failure_observation(state: ExecState, before_failures: int) -> str:
    new = state.failures[before_failures:]
    if not new:
        return "ERROR: operation was rejected without a diagnostic."
    return "ERROR:\n" + "\n".join(f.to_prompt_block() for f in new)


def _success_observation(state: ExecState, before_failures: int) -> str:
    """Immediately return structured observations from successful execution to the agent."""
    observation = _step_observation(state)
    new = state.failures[before_failures:]
    if not new:
        return observation

    lines = [observation, "", "EXECUTION OBSERVATION (non-blocking):"]
    for item in new:
        lines.append(
            f"[step {item.step_idx}] {item.kind}: {item.error_brief[:300]}"
        )
        if item.upstream_schema:
            lines.extend(["Counterevidence:", item.upstream_schema[:500]])
        if item.suggestion and item.kind != "query_empty_result":
            lines.append(f"Suggested check: {item.suggestion[:240]}")
        if item.kind == "query_empty_result":
            lines.append(
                "If this empty result is expected for a diagnostic/existence "
                "check, continue. Otherwise revise the source, join key, or "
                "filter before depending on it."
            )
    return "\n".join(lines)


def _execute_candidate(
    state: ExecState,
    op: LogicalOp,
    rationale: str,
    engine: RuleEngine,
) -> tuple[str, bool]:
    """Run one tool call through the complete existing rule-to-executor-to-state chain."""
    before_failures = len(state.failures)
    original_op = op
    before_rewrites = len(state.pending_rewrites)
    for _rewrite_round in range(3):
        action = engine.run_post_emit(state, op, rationale=rationale)
        if not isinstance(action, RuleRewriteOp):
            break
        state.pending_rewrites.append(action.rewrite_record)
        rewritten = action.rewritten_op
        if not isinstance(rewritten, LogicalOp):
            action = RuleReject(
                kind="rule_violation",
                brief="optimizer_rewrite_invalid_op",
                suggestion=(
                    "Emit a fresh valid typed op; optimizer rewrite produced "
                    "an invalid object."
                ),
            )
            break
        op = rewritten
    else:
        # Exhausting the optimization budget still leaves the original plan available.
        op = original_op
        del state.pending_rewrites[before_rewrites:]
        action = engine.run_post_emit(state, op, rationale=rationale, allow_rewrites=False)

    if isinstance(action, RuleReject):
        state.add_failure(
            kind=action.kind,
            op_repr=type(op).__name__,
            error_brief=action.brief,
            suggestion=action.suggestion,
        )
        return _failure_observation(state, before_failures), False

    if isinstance(action, RuleSubstituteResult):
        result = _refresh_substituted_query_result(
            state, op, action.reused_result,
        )
        if result is not None:
            state.pending_rewrites.append(action.rewrite_record)
            state.append_step(
                op=op,
                op_kind=type(op).__name__,
                success=True,
                result=result,
                duration_ms=0.0,
                physical_kind=(
                    "reused_via_" + action.rewrite_record.get("rule", "rule")
                ),
                rationale=rationale,
            )
            _append_explain_hint(state, op)
            if isinstance(op, Answer):
                state.last_answer = result.scalar
                state.finished_reason = "answer"
                return _step_observation(state), True
            return _step_observation(state), False

    started = time.perf_counter()
    state._current_op_rationale = rationale
    try:
        result = execute_typed_op(op, state)
        state.append_step(
            op=op,
            op_kind=type(op).__name__,
            success=True,
            result=result,
            duration_ms=(time.perf_counter() - started) * 1000,
            rationale=rationale,
            physical_kind=getattr(result, "physical_kind", "") or "",
        )
        _append_explain_hint(state, op)
    except OpExecError as error:
        state.append_step(
            op=op,
            op_kind=type(op).__name__,
            success=False,
            result=getattr(error, "result", None),
            duration_ms=(time.perf_counter() - started) * 1000,
            rationale=rationale,
            specialist_trace=getattr(error, "specialist_trace", None),
        )
        _append_explain_hint(state, op)
        if getattr(error, "record_failure", True):
            state.add_failure(
                kind=error.kind,
                op_repr=error.op_repr,
                error_brief=error.brief,
                error_detail=error.detail,
                last_sql=getattr(error, "last_sql", "") or "",
                specialist_trace=getattr(error, "specialist_trace", None),
                upstream_schema=getattr(error, "upstream_schema", "") or "",
                specialist_giveup=bool(
                    getattr(error, "specialist_giveup", False)
                ),
                suggestion=getattr(error, "suggestion", "") or "",
            )
        return (
            _failure_observation(state, before_failures)
            if len(state.failures) > before_failures
            else _step_observation(state),
            False,
        )
    except Exception as error:
        state.append_step(
            op=op,
            op_kind=type(op).__name__,
            success=False,
            result=None,
            duration_ms=(time.perf_counter() - started) * 1000,
            rationale=rationale,
        )
        _append_explain_hint(state, op)
        state.add_failure(
            kind="unexpected_error",
            op_repr=type(op).__name__,
            error_brief=f"{type(error).__name__}: {str(error)[:200]}",
        )
        return _failure_observation(state, before_failures), False

    if isinstance(op, Answer):
        state.last_answer = result.scalar
        state.finished_reason = "answer"
        return _step_observation(state), True
    return _success_observation(state, before_failures), False


def _parse_call(
    state: ExecState,
    call: dict[str, str],
    rationale: str,
) -> tuple[LogicalOp | None, str]:
    before_failures = len(state.failures)
    try:
        args = _arguments(call["arguments"])
        return parse_op({
            "op": call["name"],
            "args": args,
            "rationale": rationale,
        })[0], ""
    except (ValueError, json.JSONDecodeError, OpTypeError) as error:
        state.add_failure(
            "type_error",
            f"{call['name'] or '(tool)'}",
            str(error)[:400],
            suggestion="Call a provided tool with valid arguments.",
        )
        return None, _failure_observation(state, before_failures)


def _record_call(
    state: ExecState,
    message: Any,
    content: str,
    calls: list[dict[str, str]],
    usage: Any,
    started: float,
) -> dict[str, Any] | None:
    if os.environ.get("RADAR_TRACE_LLM_IO", "1") in ("0", "false", "False"):
        return None
    record = {
        "step": len(state.trajectory),
        "raw_response": content,
        "reasoning_content": _message_reasoning(message),
        "tool_calls": calls,
        "parsed_op_kinds": [],
        "tokens": {
            "in": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "out": getattr(usage, "completion_tokens", 0) if usage else 0,
            "cached_in": extract_cached_input_tokens(usage) if usage else 0,
        },
        "duration_s": round(time.time() - started, 3),
    }
    state.agent_llm_calls.append(record)
    return record


def _force_final_answer(
    state: ExecState,
    client: Any,
    cfg: AgentConfig,
    engine: RuleEngine,
    messages: list[dict[str, Any]],
    responses_session: _ResponsesSession | None = None,
) -> None:
    original_finished_reason = state.finished_reason
    messages.append({
        "role": "user",
        "content": (
            "This is the final turn. Do not investigate further. Call `answer` "
            "now with the completed result; never put a plan, progress update, "
            "or next step in `result`. If the original task asks you to save, "
            "create, or write an output file, you MUST use "
            "result_type='artifact' with the output path stated in the original "
            "task, even when that file has not been created yet."
        ),
    })
    try:
        response = _create_response(
            client,
            cfg,
            messages,
            _ANSWER_TOOL,
            final=True,
            responses_session=responses_session,
        )
    except Exception as error:
        state.add_failure(
            "llm_api_error",
            "(tool_final)",
            f"{type(error).__name__}: {str(error)[:200]}",
        )
        return
    _usage(state, response.usage)
    message = response.choices[0].message
    content = (_value(message, "content", "") or "").strip()
    calls = _tool_calls(message)
    rationale = content or _message_reasoning(message)
    if calls:
        op, error = _parse_call(state, calls[0], rationale[:500])
    else:
        try:
            op, rationale = parse_op(_extract_json(content))
            error = ""
        except Exception as parse_error:
            state.add_failure(
                "final_rescue_parse",
                "(tool_final)",
                f"{type(parse_error).__name__}: {str(parse_error)[:200]}",
            )
            return
    if error or not isinstance(op, Answer):
        if not error:
            state.add_failure(
                "final_rescue_wrong_op",
                "(tool_final)",
                f"expected Answer, got {type(op).__name__}",
            )
        return

    before_failures = len(state.failures)
    observation, terminal = _execute_candidate(
        state, op, rationale[:500], engine,
    )
    if terminal:
        state.finished_reason = original_finished_reason
        if state.last_answer is not None:
            state.finished_reason += "_rescued_via_final_answer"
        return

    if any(
        failure.kind == "rule_violation"
        for failure in state.failures[before_failures:]
    ):
        messages.append({
            "role": "user",
            "content": (
                "Your final Answer was rejected by an integrity rule. "
                "Use the diagnostic below and call `answer` exactly once "
                "more with a corrected final result. Do not investigate or "
                "submit progress text. If the original task asks for an "
                "output file, use result_type='artifact'.\n\n"
                + observation
            ),
        })
        try:
            response = _create_response(
                client,
                cfg,
                messages,
                _ANSWER_TOOL,
                final=True,
                responses_session=responses_session,
            )
        except Exception as error:
            state.add_failure(
                "llm_api_error",
                "(tool_final_retry)",
                f"{type(error).__name__}: {str(error)[:200]}",
            )
            return
        _usage(state, response.usage)
        message = response.choices[0].message
        content = (_value(message, "content", "") or "").strip()
        calls = _tool_calls(message)
        rationale = content or _message_reasoning(message)
        if calls:
            op, error = _parse_call(state, calls[0], rationale[:500])
        else:
            try:
                op, rationale = parse_op(_extract_json(content))
                error = ""
            except Exception as parse_error:
                state.add_failure(
                    "final_rescue_retry_parse",
                    "(tool_final_retry)",
                    f"{type(parse_error).__name__}: {str(parse_error)[:200]}",
                )
                return
        if error or not isinstance(op, Answer):
            if not error:
                state.add_failure(
                    "final_rescue_retry_wrong_op",
                    "(tool_final_retry)",
                    f"expected Answer, got {type(op).__name__}",
                )
            return

        before_failures = len(state.failures)
        observation, terminal = _execute_candidate(
            state, op, rationale[:500], engine,
        )
        if terminal:
            state.finished_reason = original_finished_reason
            if state.last_answer is not None:
                state.finished_reason += "_rescued_via_final_answer"
            return

    artifact_needs_write = any(
        failure.kind in {
            "artifact_missing", "artifact_not_written", "artifact_empty",
        }
        for failure in state.failures[before_failures:]
    )
    if op.result_type == "artifact" and artifact_needs_write:
        messages.append(_assistant_message(
            content, calls, reasoning_content=_message_reasoning(message),
        ))
        for index, call in enumerate(calls):
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": observation if index == 0 else "Skipped during final submission.",
            })
        if not calls:
            messages.append({"role": "user", "content": observation})
        _force_file_finalization(
            state,
            client,
            cfg,
            engine,
            messages,
            op,
            original_finished_reason,
            responses_session,
        )


def _force_file_finalization(
    state: ExecState,
    client: Any,
    cfg: AgentConfig,
    engine: RuleEngine,
    messages: list[dict[str, Any]],
    answer: Answer,
    original_finished_reason: str,
    responses_session: _ResponsesSession | None = None,
) -> None:
    """Use the model-declared artifact path for one final Python write."""
    raw = answer.result
    if isinstance(raw, str):
        requested = [raw]
    elif isinstance(raw, list) and raw and all(
        isinstance(path, str) for path in raw
    ):
        requested = raw
    else:
        return

    paths: list[str] = []
    for item in requested:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = Path(state.dataset_dir) / path
        paths.append(str(path.resolve()))

    messages.append({
        "role": "user",
        "content": (
            "Use this final Python call to write the completed results to the "
            "requested path(s). They will be submitted immediately afterward: "
            + json.dumps(paths, ensure_ascii=False)
        ),
    })
    try:
        response = _create_response(
            client,
            cfg,
            messages,
            _PYTHON_TOOL,
            force_tool="python",
            responses_session=responses_session,
        )
    except Exception as error:
        state.add_failure(
            "llm_api_error",
            "(tool_file_finalization)",
            f"{type(error).__name__}: {str(error)[:200]}",
        )
        return
    _usage(state, response.usage)
    message = response.choices[0].message
    content = (_value(message, "content", "") or "").strip()
    calls = _tool_calls(message)
    rationale = content or _message_reasoning(message)
    if calls:
        op, error = _parse_call(state, calls[0], rationale[:500])
    else:
        try:
            op, rationale = parse_op(_extract_json(content))
            error = ""
        except Exception as parse_error:
            state.add_failure(
                "file_finalization_parse",
                "(tool_file_finalization)",
                f"{type(parse_error).__name__}: {str(parse_error)[:200]}",
            )
            return
    if error or not isinstance(op, Python):
        if not error:
            state.add_failure(
                "file_finalization_wrong_op",
                "(tool_file_finalization)",
                f"expected Python, got {type(op).__name__}",
            )
        return

    _execute_candidate(state, op, rationale[:500], engine)
    _, terminal = _execute_candidate(
        state,
        answer,
        "Commit the model-declared output artifact(s).",
        engine,
    )
    if terminal and state.last_answer is not None:
        state.finished_reason = (
            original_finished_reason + "_rescued_via_final_answer"
        )


def _out_of_budget(
    state: ExecState, decision_steps: int,
) -> tuple[bool, str]:
    if decision_steps >= state.budget.max_steps:
        return True, "max_steps"
    if state.budget.max_total_tokens > 0 and state.tokens_left() == 0:
        return True, "max_tokens"
    if state.time_left() == 0.0:
        return True, "max_latency"
    return False, ""


def run_tool_loop(
    state: ExecState,
    cfg: AgentConfig | None = None,
    engine: RuleEngine | None = None,
) -> Any:
    """Run the agent loop from model tool calls."""
    if cfg is None:
        cfg = AgentConfig.from_env()
    if engine is None:
        engine = default_engine()
    client = _client(cfg)
    hint = engine.run_pre_emit(state)
    tools = list(TOOLS)
    messages = build_agent_messages(state, extra_system_hint=hint)
    responses_session = _ResponsesSession()

    last_hint = hint
    no_tool_streak = 0
    consecutive_rule_reject_turns = 0
    decision_steps = 0
    budget_warning_sent = False

    while True:
        out, reason = _out_of_budget(state, decision_steps)
        if out:
            state.finished_reason = f"budget_exhausted:{reason}"
            _force_final_answer(
                state,
                client,
                cfg,
                engine,
                messages,
                responses_session,
            )
            break

        hint = engine.run_pre_emit(state)
        if hint and hint != last_hint:
            messages.append({
                "role": "user",
                "content": (
                    "## Advisory hints (turn-level, soft suggestions)\n"
                    + hint.strip()
                ),
            })
        last_hint = hint

        if not budget_warning_sent and state.time_left() <= 120:
            messages.append({
                "role": "user",
                "content": (
                    "Budget is running low. Prioritize completing and checking "
                    "the requested result."
                ),
            })
            budget_warning_sent = True
        started = time.time()
        try:
            response = _create_response(
                client,
                cfg,
                messages,
                tools,
                responses_session=responses_session,
            )
        except Exception as error:
            state.add_failure(
                "llm_api_error", "?", f"{type(error).__name__}: {error}",
            )
            state.finished_reason = "fatal_error"
            break

        usage = response.usage
        _usage(state, usage)
        decision_steps += 1
        message = response.choices[0].message
        content = (_value(message, "content", "") or "").strip()
        calls = _tool_calls(message)
        reasoning_content = _message_reasoning(message)
        trace_record = _record_call(
            state, message, content, calls, usage, started,
        )

        if not calls:
            consecutive_rule_reject_turns = 0
            try:
                payload = _extract_json(content)
                # Handle endpoints that occasionally fall back to the main
                # JSON op protocol.
                op, rationale = parse_op(payload)
            except Exception as error:
                before_failures = len(state.failures)
                state.add_failure(
                    "type_error",
                    "(tool_parser)",
                    str(error)[:400],
                    suggestion="Call a provided tool with valid arguments.",
                )
                messages.append(_assistant_message(
                    content, [],
                    reasoning_content=reasoning_content,
                ))
                messages.append({
                    "role": "user",
                    "content": _failure_observation(state, before_failures),
                })
                no_tool_streak += 1
                if no_tool_streak >= 3:
                    state.finished_reason = "no_tool_loop"
                    _force_final_answer(
                        state,
                        client,
                        cfg,
                        engine,
                        messages,
                        responses_session,
                    )
                    break
                continue
            observation, terminal = _execute_candidate(
                state, op, rationale, engine,
            )
            if trace_record is not None:
                trace_record["parsed_op_kinds"] = [type(op).__name__]
                trace_record["json_fallback"] = True
            messages.append(_assistant_message(
                content, [],
                reasoning_content=reasoning_content,
            ))
            messages.append({
                "role": "user",
                "content": _compact_tool_result(state, observation),
            })
            no_tool_streak = 0
            if terminal:
                break
            continue

        no_tool_streak = 0
        messages.append(_assistant_message(
            content, calls,
            reasoning_content=reasoning_content,
        ))
        rationale = (content or reasoning_content)[:500]
        terminal = False
        parsed_kinds: list[str] = []
        before_failures = len(state.failures)
        for call in calls:
            if terminal:
                observation = "Not executed because `answer` already terminated."
            else:
                op, parse_error = _parse_call(state, call, rationale)
                if op is None:
                    observation = parse_error
                else:
                    parsed_kinds.append(type(op).__name__)
                    observation, terminal = _execute_candidate(
                        state, op, rationale, engine,
                    )
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": _compact_tool_result(state, observation),
            })
        if trace_record is not None:
            trace_record["parsed_op_kinds"] = parsed_kinds
        if terminal:
            break

        turn_has_rule_reject = any(
            failure.kind == "rule_violation"
            for failure in state.failures[before_failures:]
        )
        consecutive_rule_reject_turns = (
            consecutive_rule_reject_turns + 1
            if turn_has_rule_reject else 0
        )
        if consecutive_rule_reject_turns >= 3:
            state.finished_reason = "rule_reject_loop"
            _force_final_answer(
                state,
                client,
                cfg,
                engine,
                messages,
                responses_session,
            )
            break

    _cleanup_tool_results(state)
    return state.last_answer
