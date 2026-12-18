"""RuleEngine — registers rules and runs them by phase.

PRE_EMIT:  run every PRE_EMIT rule, collect RuleHint.text, join
           with blank lines.
POST_EMIT: run every POST_EMIT rule, return the first strong
           action immediately (rewrite / substitute / reject); otherwise
           RulePass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .base import (
    Phase, Rule, RuleAction, RuleContext, RuleHint, RulePass, RuleReject,
    RuleRewriteOp, RuleSubstituteResult,
)

if TYPE_CHECKING:
    from ...executor.state import ExecState  # type: ignore
    from ...operators.logical import LogicalOp  # type: ignore


@dataclass
class RuleEngine:
    rules: list[Rule] = field(default_factory=list)

    def register(self, rule: Rule) -> "RuleEngine":
        if not rule.name:
            raise ValueError(f"rule {type(rule).__name__} missing name")
        if any(r.name == rule.name for r in self.rules):
            raise ValueError(f"duplicate rule name: {rule.name}")
        self.rules.append(rule)
        return self

    def _active(self, phase: Phase) -> list[Rule]:
        return [r for r in self.rules if r.phase == phase]

    def run_pre_emit(self, state: "ExecState") -> str:
        """Return the joined hint string (possibly empty)."""
        ctx = RuleContext(state=state)
        hints: list[str] = []
        for r in self._active(Phase.PRE_EMIT):
            try:
                if not r.match(ctx):
                    continue
                action = r.apply(ctx)
            except Exception:
                # A rule blowing up should not break the main flow; could log here.
                continue
            if isinstance(action, RuleHint):
                t = action.text.rstrip()
                if t:
                    hints.append(t)
        return "\n\n".join(hints)

    def run_post_emit(
        self, state: "ExecState", op: "LogicalOp", rationale: str = "",
        *, allow_rewrites: bool = True,
    ) -> RuleAction:
        """Return the first non-Pass strong action (Rewrite / Substitute /
        Reject), else Pass.

        Registration order picks the first strong action. Validity passes run
        before optimizer passes in default_engine(), so invalid ops are rejected
        before access-path rewrites. With rewrites disabled, rejects and result
        substitutions still apply.
        """
        ctx = RuleContext(state=state, candidate_op=op, rationale=rationale)
        for r in self._active(Phase.POST_EMIT):
            try:
                if not r.match(ctx):
                    continue
                action = r.apply(ctx)
            except Exception:
                continue
            if isinstance(action, RuleRewriteOp) and not allow_rewrites:
                continue
            if isinstance(action, (RuleRewriteOp, RuleReject, RuleSubstituteResult)):
                return action
        return RulePass()
