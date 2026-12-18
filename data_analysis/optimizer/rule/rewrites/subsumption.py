"""Subsumption-based Query deduplication optimizer rule."""
from __future__ import annotations

from data_analysis.operators.logical import Query
from data_analysis.optimizer.rule.base import (
    Phase, Rule, RuleAction, RuleContext, RuleSubstituteResult,
)
from .sql_equivalence import _may_sample_rows, _prior_query_steps, _sql_ast_equal

class SubsumptionDedup(Rule):
    """DROP an AST-equivalent redundant Query and reuse the prior
    IntermResult.

    Only consider successful queries since the last table replacement.
    The original result and its inputs must still refer to the same data.
    """

    name = "subsumption_dedup"
    phase = Phase.POST_EMIT
    MAX_FIRES_PER_TRAJ: int = 5

    def _fire_count(self, state) -> int:
        return sum(
            1 for h in state.explain_hints
            for r in h.applied_rewrites
            if r.get("rule") == self.name
        )

    def _find_ast_equal_prior(self, state, q_new_sql: str):
        """Walk trajectory backward for an AST-equal (after normalize)
        prior Query that has an IntermResult.
        """
        for st in _prior_query_steps(state, q_new_sql):
            if not st.success or st.result is None:
                continue
            prior_sql = getattr(st.op, "sql", "") or ""
            if _sql_ast_equal(q_new_sql, prior_sql):
                executed_sql = getattr(st.result, "executed_sql", "")
                if _may_sample_rows(executed_sql) and not _may_sample_rows(q_new_sql):
                    continue
                return st
        return None

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Query):
            return False
        if self._fire_count(ctx.state) >= self.MAX_FIRES_PER_TRAJ:
            return False
        return self._find_ast_equal_prior(ctx.state, op.sql) is not None

    def apply(self, ctx: RuleContext) -> RuleAction:
        prior = self._find_ast_equal_prior(ctx.state, ctx.candidate_op.sql)
        assert prior is not None
        prior_sql_brief = (" ".join(
            (getattr(prior.op, "sql", "") or "").split()
        ))[:60]
        return RuleSubstituteResult(
            reused_result=prior.result,
            reused_step_idx=prior.step_idx,
            rewrite_record={
                "rule": self.name,
                "action": (
                    f"AST-equivalent to step {prior.step_idx} "
                    f"({prior_sql_brief!r}) → DROPPED, reusing prior result"
                ),
                "reason": "sqlglot canonical AST exact match (after normalize)",
            },
        )

