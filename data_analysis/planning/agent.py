from __future__ import annotations

from copy import deepcopy
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any

from ..executor.state import ExecState, ExplainHint
from ..operators.logical import (
    Answer, Bash, Discover, LogicalOp, Probe, Python, Query, Scan,
    UnionScan,
)
from ..operators.physical.helpers import q
from ..operators.physical.query.sql import query_output_name
from data_analysis.optimizer.rule import RuleEngine


@dataclass
class AgentConfig:
    api_key: str
    base_url: str | None = None
    model: str = "deepseek-v4-flash"
    temperature: float = 0.0
    # Maximum model-decision turns in the main loop; one turn may emit
    # multiple independent ops.
    max_steps: int = 25

    @classmethod
    def from_env(cls) -> "AgentConfig":
        from ..runtime_settings import resolve_agent_endpoint, resolve_model
        key, base_url = resolve_agent_endpoint()
        return cls(
            api_key=key,
            base_url=base_url,
            model=resolve_model(os.environ.get("AGENT_MODEL", os.environ.get("EXPLORE_MODEL", "deepseek-v4-flash"))),
            max_steps=int(os.environ.get("AGENT_MAX_STEPS", "25")),
        )



_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# A truncated response may contain a complete operation after an unclosed reasoning tag.
_OP_LIKE_RE = re.compile(r'\{\s*"op"\s*:[\s\S]*', re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(
    r"<think>(?:(?!</think>)[\s\S])*$", re.IGNORECASE
)


def _extract_reasoning_content(message: Any) -> str:
    """Read the separate reasoning field exposed by an OpenAI-compatible provider."""
    payload = message.model_dump() if hasattr(message, "model_dump") else {}
    for key in ("reasoning_content", "reasoning", "thinking", "thought"):
        value = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _extract_json(content: str) -> Any:
    """Tolerant JSON extractor for one op object or an op array.

    Order:
      1. Strip paired <think>...</think>
      2. Strip unclosed <think>...$ (truncated reasoning, discard)
      3. Fix invalid \\' escape (reasoning models often over-escape SQL single
         quotes as \\'; JSON disallows that escape, so restore to ').
      4. Prefer ```fenced``` blocks
      5. Direct json.loads
      6. Loosest fallback: scan the ORIGINAL content for `{"op": ...}`
         (catches JSON embedded inside / right after a <think> block).
    """
    raw = _THINK_RE.sub("", content)
    raw = _UNCLOSED_THINK_RE.sub("", raw)
    # Reasoning models write SQL single quotes as \\' inside JSON strings
    # (e.g. REPLACE(\"col\", \\\',\\\', \\\'\\\')), which the JSON parser
    # rejects as `Invalid \escape`. Single quotes never need escaping inside
    # JSON strings, so global \\' → ' is safe.
    raw = raw.replace("\\'", "'")
    raw = raw.strip()

    if raw:
        m = _FENCE_RE.search(raw)
        if m:
            try:
                return json.loads(m.group(1).strip())
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        m = _OBJ_RE.search(raw)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass

    m = _OP_LIKE_RE.search(content)
    if m:
        candidate = _balance_braces(m.group(0))
        if candidate:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    raise ValueError(f"agent output not parseable as JSON: {content[:300]!r}")


def _balance_braces(s: str) -> str:
    """Greedy brace balance: starting from `{`, accumulate chars, cut at
    depth==0. Used to slice balanced JSON out of `{"op":...} extra trailing
    junk`. Skips quoted strings so `}` inside a string literal isn't taken
    as the closer.
    """
    depth = 0
    in_str = False
    escape = False
    for i, ch in enumerate(s):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"' and not escape:
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[: i + 1]
    return ""


_OP_MAP = {
    "scan": Scan,
    "unionscan": UnionScan, "union_scan": UnionScan,
    "discover": Discover,
    "probe": Probe,
    "query": Query,
    "python": Python,
    "bash": Bash,
    "answer": Answer,
}


class OpTypeError(ValueError):
    """Op fields emitted by the agent are invalid; main loop pushes to
    failures so the agent re-emits."""


def parse_op(payload: dict) -> tuple[LogicalOp, str]:
    """payload → (LogicalOp, rationale). Schema violation raises OpTypeError."""
    if not isinstance(payload, dict):
        raise OpTypeError(f"top-level must be dict, got {type(payload).__name__}")
    op_name = (payload.get("op") or "").strip().lower()
    args = payload.get("args") or {}
    rationale = (payload.get("rationale") or "")[:500]
    cls = _OP_MAP.get(op_name)
    if cls is None:
        raise OpTypeError(
            f"unknown op {op_name!r}. valid: {sorted(set(_OP_MAP))}"
        )
    try:
        op = _build_op(cls, args)
    except Exception as e:
        raise OpTypeError(f"{cls.__name__} args invalid: {e}")
    return op, rationale


def _build_op(cls, args: dict) -> LogicalOp:
    """Convert LLM-output args to a typed op with minimal field validation.

    Buildable ops (1:1 with _OP_MAP):
        Discover / Probe / Scan / UnionScan / Query / Python / Bash /
        Answer
    """
    if cls is Discover:
        return Discover(
            query=str(args.get("query", "") or ""),
            top_k=int(args.get("top_k", 8) or 8),
            excluded=tuple(args.get("excluded") or []),
        )
    if cls is Probe:
        tbl = args.get("table") or ""
        if not tbl:
            raise ValueError("Probe needs `table`")
        return Probe(
            table=str(tbl),
            columns=tuple(args.get("columns") or []),
            max_values=int(args.get("max_values", 10) or 10),
            include_range=bool(args.get("include_range", True)),
            max_columns=int(args.get("max_columns", 12) or 12),
        )
    if cls is Scan:
        f = args.get("file") or ""
        if not f:
            raise ValueError("Scan needs `file`")
        return Scan(
            file=str(f),
            columns=tuple(args.get("columns") or []),
            skip=int(args.get("skip", 0) or 0),
            encoding=str(args.get("encoding", "utf-8") or "utf-8"),
        )
    if cls is UnionScan:
        files = tuple(args.get("files") or [])
        if not files:
            raise ValueError("UnionScan needs `files`")
        return UnionScan(
            files=files,
            columns=tuple(args.get("columns") or []),
            skip=int(args.get("skip", 0) or 0),
            src_col=str(args.get("src_col", "__src") or "__src"),
        )
    if cls is Query:
        allowed = {"sql", "inputs", "output", "rationale"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f"Query has unknown fields: {unknown}")
        sql = (args.get("sql") or "").strip()
        if not sql:
            raise ValueError("Query needs non-empty `sql`")
        return Query(
            sql=sql,
            inputs=tuple(args.get("inputs") or []),
            output=str(args.get("output", "") or ""),
        )
    if cls is Python:
        allowed = {"code", "inputs", "output", "rationale"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f"Python has unknown fields: {unknown}")
        code = (args.get("code") or "").rstrip()
        if not code:
            raise ValueError("Python needs non-empty `code`")
        return Python(
            code=code,
            inputs=tuple(args.get("inputs") or []),
            output=str(args.get("output", "") or ""),
        )
    if cls is Bash:
        allowed = {"command"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f"Bash has unknown fields: {unknown}")
        command = (args.get("command") or "").rstrip()
        if not command:
            raise ValueError("Bash needs non-empty `command`")
        return Bash(command=command)
    if cls is Answer:
        allowed = {"result_type", "result"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f"Answer has unknown fields: {unknown}")
        missing = sorted(allowed - set(args))
        if missing:
            raise ValueError(f"Answer needs fields: {missing}")
        result = args["result"]
        if args["result_type"] in ("number", "boolean") and isinstance(result, str):
            # Decode string-encoded JSON scalars matching the declared type.
            # Leave all other values unchanged for the existing type checks.
            try:
                decoded = json.loads(result)
                if args["result_type"] == "boolean" and type(decoded) is bool:
                    result = decoded
                elif (
                    args["result_type"] == "number"
                    and type(decoded) in (int, float)
                    and math.isfinite(decoded)
                ):
                    result = decoded
            except (ValueError, OverflowError):
                pass
        return Answer(
            result_type=str(args["result_type"]),
            result=result,
        )
    raise ValueError(f"no builder for {cls.__name__}")


def _refresh_substituted_query_result(
    state: ExecState,
    op: LogicalOp,
    reused_result: Any,
) -> Any:
    """Expose a deduplicated Query as if it had just executed.

    SubsumptionDedup skips physical execution, but the next agent turn still
    needs the complete observation and declared output binding.
    """
    if not isinstance(op, Query) or not getattr(reused_result, "duckdb_name", ""):
        return reused_result

    source_name = reused_result.duckdb_name
    prior_info = next(
        (
            info
            for info in reversed(list(state.loaded_tables.values()))
            if info.duckdb_name == source_name
        ),
        None,
    )
    if prior_info is None or state.conn is None:
        return None

    output_name = query_output_name(op, state)
    wrote_relation = output_name != source_name
    if wrote_relation:
        from duckdb import Error as DuckDBError

        # A Query output is a snapshot, including when copied from a cached result.
        try:
            state.conn.execute(
                f"CREATE OR REPLACE TABLE {q(output_name)} AS SELECT * FROM {q(source_name)}"
            )
        except DuckDBError:
            return None

    refreshed_result = deepcopy(reused_result)
    refreshed_info = deepcopy(prior_info)
    refreshed_result.duckdb_name = output_name
    refreshed_info.duckdb_name = output_name
    state.add_table(
        f"query_{len(state.loaded_tables)}", refreshed_info,
        wrote_relation=wrote_relation,
    )
    return refreshed_result



def _append_explain_hint(state: ExecState, op: LogicalOp) -> None:
    """Attach pending optimizer rewrites to the newly executed op.

    Drains state.pending_rewrites into the new hint's applied_rewrites. When a
    POST_EMIT rule rejects an op, the rewrite record is queued in
    pending_rewrites; it only "lands" on the rewrite hint of the next op the
    agent emits after seeing the hint. That keeps the causal chain visible
    (rewrite → new op) rather than orphaning the signal.
    """
    drained = list(state.pending_rewrites)
    state.pending_rewrites.clear()
    state.explain_hints.append(ExplainHint(
        step_idx=len(state.trajectory) - 1,  # append_step already ran; idx is the previous entry
        op_kind=type(op).__name__,
        applied_rewrites=drained,
    ))



def _client(cfg: AgentConfig):
    from ..runtime_settings import get_openai_client
    return get_openai_client(cfg.api_key, cfg.base_url)



def run_agent(
    state: ExecState,
    cfg: AgentConfig | None = None,
    engine: RuleEngine | None = None,
) -> Any:
    """Run the single tool-call control loop."""
    from .tool_agent import run_tool_loop

    return run_tool_loop(state, cfg=cfg, engine=engine)
