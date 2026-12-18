"""Identical Query loop cost-control optimizer rule."""
from __future__ import annotations

from data_analysis.operators.logical import Query
from data_analysis.optimizer.rule.base import Phase, Rule, RuleAction, RuleContext, RuleReject
from .sql_equivalence import _prior_query_steps, _sql_ast_equal

class EscalateOnIdenticalLoop(Rule):
    name = "escalate_identical_loop"
    phase = Phase.POST_EMIT
    REPEAT_THRESHOLD: int = 3

    @staticmethod
    def _result_fingerprint(res) -> tuple:
        if res is None:
            return ("none",)
        rc = getattr(res, "row_count", -1)
        sc = getattr(res, "scalar", None)
        return (rc, str(sc)[:120] if sc is not None else None)

    def _equivalent_attempts(self, q_new_sql: str, prior_sql: str) -> bool:
        """Whether the existing AST comparison identifies the same attempt."""
        return _sql_ast_equal(q_new_sql, prior_sql)

    def _consecutive_identical_run(self, state, q_new_sql: str) -> int:
        """Count, walking trajectory backward, the consecutive Query
        steps that are equivalent to the candidate AND share an
        identical result fingerprint. The candidate itself counts as 1.
        Non-Query steps (Probe/Scan) neither break nor count (we allow
        interleaved exploration). A Query step that differs in either
        SQL or fingerprint breaks the run.
        """
        run = 1
        ref_finger: tuple | None = None
        for st in _prior_query_steps(state, q_new_sql):
            prior_sql = getattr(st.op, "sql", "") or ""
            if not self._equivalent_attempts(q_new_sql, prior_sql):
                break
            if not st.success or st.result is None:
                # Failed step with same SQL still counts as repetition,
                # but there's no result fingerprint to record.
                run += 1
                continue
            finger = self._result_fingerprint(st.result)
            if ref_finger is None:
                ref_finger = finger
            elif finger != ref_finger:
                break  # same SQL, changed result: not pure repetition; pass
            run += 1
        return run

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Query):
            return False
        sql = getattr(op, "sql", "") or ""
        if not sql:
            return False
        return self._consecutive_identical_run(ctx.state, sql) >= self.REPEAT_THRESHOLD

    def apply(self, ctx: RuleContext) -> RuleAction:
        op = ctx.candidate_op
        sql = getattr(op, "sql", "") or ""
        run = self._consecutive_identical_run(ctx.state, sql)
        return RuleReject(
            kind="rule_violation",
            brief=(
                f"identical_query_loop — this Query is AST-equivalent to "
                f"the prior {run - 1} successful Query step(s) and they all "
                f"returned the same result. Re-submitting won't change it."
            ),
            suggestion=(
                "Stop retrying the same SQL. Two safe next moves:\n"
                "  1. Emit a Probe on the upstream table to see real column "
                "names / value distribution / NULL%; the SQL is failing for "
                "a structural reason you haven't discovered yet.\n"
                "  2. After Probe, write a SEMANTICALLY different Query — "
                "different predicates, columns, join keys, or aggregation — "
                "not a syntactic re-quote (e.g. quoting style / GROUP BY "
                "ordinal vs name don't count as different)."
            ),
        )
