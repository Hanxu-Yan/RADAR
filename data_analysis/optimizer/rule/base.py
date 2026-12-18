"""Runtime pass framework over typed agent ops.

Each pass = matcher + apply:
- matcher: "does the current state (+ candidate op) trigger this pass?"
- apply:   "if triggered, do what — pass / reject / substitute / hint"

`Phase` is the loop-time hook:
- PRE_EMIT  (before LLM call): inspect state, produce prompt hints
- POST_EMIT (after agent emits op, before execute): validate or optimize

Built-in rules are registered in validity, optimization, and advisory groups.
These groups control registration and ablation only; they do not participate
in scheduling individual rules.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional, Union

if TYPE_CHECKING:
    from ...executor.state import ExecState  # type: ignore
    from ...operators.logical import LogicalOp  # type: ignore


class Phase(str, Enum):
    PRE_EMIT = "pre_emit"      # before LLM generates next op → produce prompt hint
    POST_EMIT = "post_emit"    # after LLM emit, before execute → may reject


@dataclass
class RuleContext:
    """Trigger context for a rule. candidate_op / rationale only present in
    POST_EMIT."""
    state: "ExecState"
    candidate_op: Optional["LogicalOp"] = None
    rationale: str = ""



@dataclass
class RulePass:
    """No-op."""


@dataclass
class RuleReject:
    """POST_EMIT: reject this op and push a StructuredFailure so the agent
    re-emits."""
    kind: str = "rule_violation"
    brief: str = ""
    suggestion: str = ""


@dataclass
class RuleSubstituteResult:
    """POST_EMIT: optimizer transparent rewrite — skip execution, reuse a
    prior IntermResult.

    Used by drop-and-reuse rules like SubsumptionDedup. The main loop,
    on seeing this action:
      1. Skips execute_typed_op
      2. append_step(success=True, result=reused_result,
                     physical_kind='reused_via_<rule>')
      3. Pushes rewrite_record onto state.pending_rewrites
      4. _append_explain_hint records the inline rewrite hint
    If op is Answer, the main loop additionally sets last_answer and breaks.

    Postgres analog: rewrite-phase "subquery flattening" / "join elimination"
    — an op in the plan tree is eliminated and never reaches the executor.
    """
    reused_result: object  # IntermResult, typed as object to avoid circular import
    reused_step_idx: int
    rewrite_record: dict   # {rule, action, reason}, queued to pending_rewrites


@dataclass
class RuleRewriteOp:
    """POST_EMIT: optimizer rewrite that replaces the candidate op before
    physical execution.

    Used for semantics-preserving changes such as access-path pruning. The
    main loop appends rewrite_record to state.pending_rewrites, reruns
    POST_EMIT on rewritten_op, then executes the rewritten op.
    """
    rewritten_op: object
    rewrite_record: dict


@dataclass
class RuleHint:
    """PRE_EMIT: short text appended after the system prompt."""
    text: str


RuleAction = Union[
    RulePass, RuleReject, RuleSubstituteResult, RuleRewriteOp, RuleHint,
]



class Rule(ABC):
    """Base class. Subclasses must set `name` / `phase` class attrs and
    implement match/apply."""

    name: str = ""
    phase: Phase = Phase.PRE_EMIT

    @abstractmethod
    def match(self, ctx: RuleContext) -> bool:
        """Cheap check. False → skip apply."""

    @abstractmethod
    def apply(self, ctx: RuleContext) -> RuleAction:
        """Runs when match=True. Returns an action."""
