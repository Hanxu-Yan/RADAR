"""Evidence-grounding checks for explicit Answer results."""
from __future__ import annotations

import re
from typing import Any

from data_analysis.operators.logical import Answer, Query
from data_analysis.optimizer.rule.base import (
    Phase,
    Rule,
    RuleAction,
    RuleContext,
    RulePass,
    RuleReject,
)


_ZERO_ANSWER_RE = re.compile(r"^[+-]?0+(?:\.0+)?\s*%?$")


def _is_zero_answer(value: Any) -> bool:
    """Check whether an Answer is scalar zero, including zero-percent strings."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return float(value) == 0.0
    if isinstance(value, str):
        return bool(_ZERO_ANSWER_RE.fullmatch(value.strip()))
    return False


def _normalize_table_name(value: str) -> str:
    return str(value or "").strip().strip("\"'\x60").casefold()


def _loaded_row_count(state, ref: str) -> int | None:
    wanted = _normalize_table_name(ref)
    if not wanted:
        return None
    for alias, info in (getattr(state, "loaded_tables", None) or {}).items():
        names = {
            _normalize_table_name(alias),
            _normalize_table_name(getattr(info, "duckdb_name", "")),
        }
        if wanted in names:
            return getattr(info, "row_count", -1)
    return None


def _query_has_empty_inner_join_over_nonempty_inputs(step, state) -> bool:
    """Check whether a zero-row Query joins at least two known nonempty inputs."""
    if (
        step.op_kind != "Query"
        or not step.success
        or step.result is None
        or getattr(step.result, "row_count", -1) != 0
        or not isinstance(step.op, Query)
    ):
        return False

    sql = (
        getattr(step.result, "executed_sql", "")
        or getattr(step.op, "sql", "")
        or ""
    )
    try:
        import sqlglot
        from sqlglot import expressions as exp

        ast = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return False
    if ast is None:
        return False

    joins = list(ast.find_all(exp.Join))
    if not any(
        not str(join.args.get("side") or "").strip()
        and str(join.args.get("kind") or "").upper() in {"", "INNER"}
        for join in joins
    ):
        return False

    refs = list(getattr(step.op, "inputs", None) or [])
    if not refs:
        cte_names = {
            _normalize_table_name(cte.alias_or_name)
            for cte in ast.find_all(exp.CTE)
        }
        refs = [
            table.name for table in ast.find_all(exp.Table)
            if _normalize_table_name(table.name) not in cte_names
        ]

    counts = {}
    for ref in refs:
        name = _normalize_table_name(ref)
        count = _loaded_row_count(state, ref)
        if name and count is not None:
            counts[name] = count
    return len(counts) >= 2 and all(count > 0 for count in counts.values())


def _empty_inner_join_steps(state) -> list[int]:
    return [
        step.step_idx for step in state.trajectory
        if _query_has_empty_inner_join_over_nonempty_inputs(step, state)
    ]


def _has_materialized_zero_after(state, step_idx: int) -> bool:
    for step in state.trajectory:
        if (
            step.step_idx <= step_idx
            or step.op_kind not in ("Query", "Python")
            or not step.success
            or step.result is None
            or getattr(step.result, "row_count", -1) != 1
        ):
            continue
        if _is_zero_answer(getattr(step.result, "scalar", None)):
            return True
    return False


def _is_all_zero_list(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False
    seen_zero = False
    for item in value:
        if item is None:
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False
        if float(item) != 0.0:
            return False
        seen_zero = True
    return seen_zero


def _is_structured_sentinel(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False
    for item in value:
        if item is None or item == "" or item == [] or item == {}:
            continue
        if isinstance(item, (list, tuple)) and _is_structured_sentinel(item):
            continue
        return False
    return True


def _has_real_compute_output(state) -> bool:
    for step in state.trajectory:
        if not step.success or step.result is None:
            continue
        if step.op_kind == "Bash":
            if getattr(step.result, "stdout_total_chars", 0) > 0:
                return True
            continue
        if step.op_kind not in ("Query", "Python"):
            continue
        if getattr(step.result, "row_count", -1) > 0:
            return True
        scalar = getattr(step.result, "scalar", None)
        if scalar is not None and scalar != "":
            return True
    return False


class AnswerLooksLikeFallback(Rule):
    """Reject structured placeholders unsupported by a real computation."""

    name = "answer_looks_like_fallback"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Answer):
            return False
        looks_like_fallback = _is_structured_sentinel(op.result) or (
            _is_all_zero_list(op.result)
            and not _has_real_compute_output(ctx.state)
        )
        if not looks_like_fallback:
            return False
        return not any(
            failure.kind == "rule_violation"
            and "answer_looks_like_fallback" in (failure.error_brief or "")
            for failure in ctx.state.failures
        )

    def apply(self, ctx: RuleContext) -> RuleAction:
        if not self.match(ctx):
            return RulePass()
        op = ctx.candidate_op
        has_compute = _has_real_compute_output(ctx.state)
        next_step = (
            "Use the concrete values from the successful Query/Python result."
            if has_compute
            else "Run Query/Python to produce concrete values first."
        )
        return RuleReject(
            kind="rule_violation",
            brief="answer_looks_like_fallback: structured placeholder result",
            suggestion=(
                f"Answer.result={op.result!r} contains only empty/default "
                f"elements. {next_step}"
            ),
        )


class DegenerateAnswerAfterEmptyMatch(Rule):
    """Reject zero-valued Answers supported only by repeated empty inner joins."""

    name = "degenerate_answer_after_empty_match"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Answer) or not _is_zero_answer(op.result):
            return False
        steps = _empty_inner_join_steps(ctx.state)
        return len(steps) >= 2 and not _has_materialized_zero_after(
            ctx.state, steps[-1],
        )

    def apply(self, ctx: RuleContext) -> RuleAction:
        steps = _empty_inner_join_steps(ctx.state)
        shown = ", ".join(str(step) for step in steps[-4:])
        return RuleReject(
            kind="rule_violation",
            brief=(
                "degenerate_answer_after_empty_match: zero is not "
                "execution-grounded"
            ),
            suggestion=(
                f"Steps {shown}: inner joins over non-empty inputs returned 0 rows; "
                "no later Query/Python produced zero. Empty matches do not prove "
                "zero. Check join keys and recompute; "
                "else answer null."
            ),
        )

