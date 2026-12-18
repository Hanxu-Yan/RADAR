"""Validation rules for the explicit Answer result contract."""
from __future__ import annotations

import math
import re
from typing import Any

from data_analysis.operators.logical import Answer
from data_analysis.operators.logical.answer import VALID_RESULT_TYPES
from data_analysis.optimizer.rule.base import (
    Phase,
    Rule,
    RuleAction,
    RuleContext,
    RuleReject,
)
from data_analysis.optimizer.rule.hints import requests_binary_answer


def _result_matches_type(result_type: str, result: Any) -> bool:
    """Return whether an explicit JSON result satisfies its declared type."""
    if result_type == "json":
        return isinstance(result, dict)
    if result is None:
        return True
    if result_type == "number":
        return (
            isinstance(result, (int, float))
            and not isinstance(result, bool)
            and math.isfinite(float(result))
        )
    if result_type == "string":
        return isinstance(result, str)
    if result_type == "boolean":
        return isinstance(result, bool)
    if result_type == "list":
        return isinstance(result, list)
    if result_type == "table":
        return isinstance(result, list) and all(
            isinstance(row, dict) for row in result
        )
    if result_type == "artifact":
        return isinstance(result, str) or (
            isinstance(result, list)
            and bool(result)
            and all(isinstance(path, str) for path in result)
        )
    return False


class AnswerResultTypeValidate(Rule):
    """Reject an invented result type before physical execution."""

    name = "answer_result_type_validate"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        return isinstance(op, Answer) and op.result_type not in VALID_RESULT_TYPES

    def apply(self, ctx: RuleContext) -> RuleAction:
        bad = getattr(ctx.candidate_op, "result_type", "?")
        return RuleReject(
            kind="rule_violation",
            brief=f"Answer.result_type={bad!r} is invalid",
            suggestion=(
                "result_type must be one of: number, string, boolean, list, "
                "json, table, artifact."
            ),
        )


class AnswerResultTypeMismatch(Rule):
    """Reject a result whose JSON structure contradicts result_type."""

    name = "answer_result_type_mismatch"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        return (
            isinstance(op, Answer)
            and op.result_type in VALID_RESULT_TYPES
            and not _result_matches_type(op.result_type, op.result)
        )

    def apply(self, ctx: RuleContext) -> RuleAction:
        op = ctx.candidate_op
        return RuleReject(
            kind="rule_violation",
            brief=(
                f"Answer.result_type={op.result_type!r} does not match "
                f"result={type(op.result).__name__}"
            ),
            suggestion=(
                "Use a JSON number/string/boolean/list/object, a table as a "
                "list of row objects, or artifact path(s), matching result_type."
            ),
        )


class NumericAnswerForBinaryQuestion(Rule):
    """Recheck a numeric answer once, allowing explicit numeric alternatives."""

    name = "numeric_answer_for_binary_question"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Answer) or op.result_type not in ("number", "string"):
            return False
        if not requests_binary_answer(ctx.state):
            return False
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", str(op.result).strip()):
            return False
        return not any(f.error_brief.startswith(self.name + ":") for f in ctx.state.failures)

    def apply(self, ctx: RuleContext) -> RuleAction:
        return RuleReject(
            brief=f"{self.name}: You submitted {ctx.candidate_op.result} for a requested binary decision.",
            suggestion=(
                "Submit the decision supported by the evidence, or keep the number "
                "if the question requests it in this situation."
            ),
        )


_GIVEUP_VALUES = (0, 0.0, None, "", "0", "0.0")


def _is_giveup_value(value: Any) -> bool:
    if value in _GIVEUP_VALUES:
        return True
    return value == [] or value == {}


def _compute_produced_real_data(state) -> bool:
    for step in state.trajectory:
        if step.op_kind not in ("Query", "Python"):
            continue
        if not step.success or step.result is None:
            continue
        row_count = getattr(step.result, "row_count", -1)
        if row_count > 0:
            return True
    return False


class PrematureGiveUpAnswer(Rule):
    """Reject one unsupported give-up value before evidence exploration."""

    name = "premature_giveup_answer"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Answer) or not _is_giveup_value(op.result):
            return False
        if any(
            step.success and step.op_kind in ("Discover", "Probe")
            for step in ctx.state.trajectory
        ):
            return False
        if _compute_produced_real_data(ctx.state):
            return False
        return not any(
            failure.kind == "rule_violation"
            and "premature_giveup" in (failure.error_brief or "").lower()
            for failure in ctx.state.failures
        )

    def apply(self, ctx: RuleContext) -> RuleAction:
        probe_target = None
        for alias, info in reversed(list(ctx.state.loaded_tables.items())):
            source_path = getattr(info, "source_path", "") or ""
            if source_path and not source_path.startswith("("):
                probe_target = alias
                break
        if probe_target:
            next_step = (
                f'Probe(table="{probe_target}") or Discover with a different '
                "keyword."
            )
        else:
            next_step = "Discover with a different source keyword."
        return RuleReject(
            kind="rule_violation",
            brief=(
                "premature_giveup_answer: no source exploration or real "
                "compute supports this empty/default result"
            ),
            suggestion=(
                "An empty or failed computation does not prove absence. "
                f"Acquire evidence first: {next_step}"
            ),
        )
