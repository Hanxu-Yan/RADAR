"""Serializable execution reports shared by applications and external adapters."""
from __future__ import annotations

import json
import os
import tempfile
import time

from .executor.state import ExecState
from .llm_trace import compact_llm_trace, current_llm_trace_snapshot
from .utils import make_json_safe


def atomic_json_dump(path: str | os.PathLike, payload, **dump_kwargs) -> None:
    """Write JSON atomically so crashes do not leave truncated files behind."""
    path = os.fspath(path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_json_",
        suffix=".json",
        dir=directory or None,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, **dump_kwargs)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def build_trace(query_id: str, state: ExecState, fatal: str | None = None) -> dict:
    llm_trace = current_llm_trace_snapshot()
    return {
        "query_id": query_id,
        "question": state.question,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "finished_reason": state.finished_reason,
        "last_answer": make_json_safe(state.last_answer),
        "explore_trace": (
            make_json_safe(_build_explore_trace_artifact(state))
            if state.explore_trace else None
        ),
        "discovered_files": list(state.discovered_files),
        "loaded_tables": [
            {"alias": a, "source": t.source_path, "rows": t.row_count,
             "columns": [c[0] for c in t.columns[:30]]}
            for a, t in state.loaded_tables.items()
        ],
        "trajectory": [
            _serialize_trajectory_op(step)
            for step in state.trajectory
        ],
        "failures": [
            {"step": f.step_idx, "kind": f.kind, "op": f.op_repr,
             "brief": f.error_brief[:300], "suggestion": f.suggestion[:200],
             "detail": f.error_detail,
             "last_sql": f.last_sql[:400],
             "upstream_schema": f.upstream_schema[:400],
             "specialist_giveup": f.specialist_giveup,
             "specialist_trace": f.specialist_trace,
             }
            for f in state.failures
        ],
        "explain_summary": _build_explain_summary(state),
        "llm_trace": compact_llm_trace(llm_trace),
        # Preserve decision batches and compatibility with analysis scripts.
        "agent_llm_calls": list(state.agent_llm_calls),
        "token_usage": {
            "total": state.total_tokens,
            "input": state.total_input_tokens,
            "output": state.total_output_tokens,
            "cached_input": state.total_cached_input_tokens,
        },
        "fatal": fatal,
    }


def _build_explore_trace_artifact(state: ExecState) -> dict:
    """Save rendered evidence; retain raw nested evidence only when requested."""
    trace = dict(state.explore_trace)
    if "table_evidence" in trace or "document_evidence" in trace:
        trace["rendered_evidence"] = state.render_explore_evidence()
        if os.environ.get("RADAR_TRACE_EXPLORE_RAW", "0").lower() not in (
            "1", "true", "yes",
        ):
            trace.pop("table_evidence", None)
            trace.pop("document_evidence", None)
    return trace


def _serialize_trajectory_op(step) -> dict:
    """Serialize an operator step as a flat trace record."""
    return {
        "step": step.step_idx,
        "op": step.op_kind,
        "success": step.success,
        "physical": step.physical_kind,
        "duration_ms": round(step.duration_ms, 1),
        "rationale": step.rationale[:200],
        "result_scalar": make_json_safe(
            step.result.scalar if step.result else None
        ),
        "result_table": step.result.duckdb_name if step.result else "",
        "result_rows": step.result.row_count if step.result else -1,
        "executed_sql": (
            getattr(step.result, "executed_sql", "") if step.result else ""
        ),
        "artifact_observations": make_json_safe(
            step.result.artifact_observations if step.result else []
        ),
        "stdout": step.result.stdout if step.result else "",
        "stderr": step.result.stderr if step.result else "",
        "stdout_total_chars": (
            step.result.stdout_total_chars if step.result else 0
        ),
        "stderr_total_chars": (
            step.result.stderr_total_chars if step.result else 0
        ),
        "value_observed": step.result.value_observed if step.result else False,
        "op_args": _op_args_dict(step.op),
        "specialist_trace": list(
            getattr(step, "specialist_trace", []) or []
        ),
    }


def _build_explain_summary(state: ExecState) -> dict:
    """Summarize rewrites, substitutions, and rule rejections for this query."""
    from collections import Counter
    rules = Counter()
    n_sub = 0
    n_failed = sum(1 for s in state.trajectory if not s.success)
    n_rejected = sum(1 for f in state.failures if f.kind == "rule_violation")
    rendered = 0
    for h in state.explain_hints:
        for r in h.applied_rewrites:
            rid = r.get("rule") or "?"
            rules[rid] += 1
        if h.applied_rewrites:
            rendered += 1
    for s in state.trajectory:
        if (s.physical_kind or "").startswith("reused_via_"):
            n_sub += 1
    rewrite_total = sum(rules.values())
    return {
        "rules_fired": dict(rules),
        "num_substitutions": n_sub,
        "num_failed_ops": n_failed,
        "num_rule_rejects": n_rejected,
        "rewrite_total_count": rewrite_total,
        "explain_blocks_rendered": rendered,
        "any_active": rewrite_total > 0 or n_sub > 0 or n_rejected > 0,
    }


def _op_args_dict(op) -> dict:
    """Serialize operator fields for tracing, excluding children."""
    if op is None:
        return {}
    out = {}
    for k, v in op.__dict__.items():
        if k == "children":
            continue
        try:
            out[k] = make_json_safe(v)
        except Exception:
            out[k] = repr(v)[:200]
    return out
