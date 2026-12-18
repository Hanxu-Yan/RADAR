"""Runtime passes over typed trajectory IR.

The pass framework is intentionally split into compiler/DB-style layers:

- validity / binding passes: typed verifier checks over candidate ops. These
  reject invalid, ungrounded, or unsafe actions, but do not claim to optimize.
- optimization passes: semantics-preserving access-path rewrites, reuse, and
  cost-control passes over typed trajectory IR. This is the layer that should
  be called optimizer.
- advisory passes: PRE_EMIT prompt hints; they steer the next op but never
  reject or substitute.

`Phase` still denotes the loop hook (PRE_EMIT or POST_EMIT). Registration
functions define the validity, optimization, and advisory layers while
preserving their existing execution order.
"""
from .base import (
    Phase, Rule, RuleAction, RuleContext, RuleHint,
    RulePass, RuleReject, RuleRewriteOp, RuleSubstituteResult,
)
from .engine import RuleEngine
from .hints import (
    BooleanQuestionHint, FailureHandlingHint,
    ProbeAnomalyHint, ProbeOnFailureChainHint, ReDiscoverHint,
    SqlCheatsheetHint,
)
from .integrity import (
    AnswerLooksLikeFallback, AnswerResultTypeMismatch,
    AnswerResultTypeValidate, ColumnNotInSchema,
    DegenerateAnswerAfterEmptyMatch, NumericAnswerForBinaryQuestion,
    DiscoverLoopWithoutScan, DistinctValueCoverageMiss,
    JoinWithoutCondition, PrematureGiveUpAnswer,
    WindowFunctionMissingOrderBy,
)
from .rewrites import (
    ContainedQueryRewrite, EscalateOnIdenticalLoop,
    PartitionPruneUnionScan, SubsumptionDedup,
)


def _register_many(engine: RuleEngine, rules: list[Rule]) -> RuleEngine:
    for rule in rules:
        engine.register(rule)
    return engine


def register_answer_contract_rules(engine: RuleEngine) -> RuleEngine:
    """Validity: explicit Answer type and evidence-grounding checks."""
    return _register_many(engine, [
        AnswerResultTypeValidate(),
        AnswerResultTypeMismatch(),
        NumericAnswerForBinaryQuestion(),
        PrematureGiveUpAnswer(),
        AnswerLooksLikeFallback(),
        DegenerateAnswerAfterEmptyMatch(),
    ])

def register_data_grounding_rules(engine: RuleEngine) -> RuleEngine:
    """Validity/binding: value checks derived from Scan/Probe observations."""
    return _register_many(engine, [
        DistinctValueCoverageMiss(),
    ])


def register_schema_binding_rules(engine: RuleEngine) -> RuleEngine:
    """Register column checks against loaded table schemas."""
    return _register_many(engine, [
        ColumnNotInSchema(),
    ])


def register_relational_safety_rules(engine: RuleEngine) -> RuleEngine:
    """Validity/binding: SQL structural and cardinality sanity checks."""
    return _register_many(engine, [
        JoinWithoutCondition(),
        WindowFunctionMissingOrderBy(),
    ])


def register_source_progress_rules(engine: RuleEngine) -> RuleEngine:
    """Validity/binding: operator-boundary and exploration-progress guards."""
    return _register_many(engine, [
        DiscoverLoopWithoutScan(),
    ])


def register_reuse_control_rules(engine: RuleEngine) -> RuleEngine:
    """Optimization: access-path pruning, reuse, and loop cost-control."""
    return _register_many(engine, [
        PartitionPruneUnionScan(),
        SubsumptionDedup(),
        ContainedQueryRewrite(),
        EscalateOnIdenticalLoop(),
    ])




def register_validity_binding_rules(engine: RuleEngine) -> RuleEngine:
    """Register all typed verifier passes without changing their order."""
    register_answer_contract_rules(engine)
    register_data_grounding_rules(engine)
    register_schema_binding_rules(engine)
    register_relational_safety_rules(engine)
    register_source_progress_rules(engine)
    return engine


def register_optimization_rules(engine: RuleEngine) -> RuleEngine:
    """Register optimizer passes only; validity checks are not included."""
    register_reuse_control_rules(engine)
    return engine


def register_advisory_hint_rules(engine: RuleEngine) -> RuleEngine:
    """PRE_EMIT steering hints; these never reject or substitute an op."""
    return _register_many(engine, [
        FailureHandlingHint(),
        ReDiscoverHint(),
        ProbeOnFailureChainHint(),
        ProbeAnomalyHint(),
        BooleanQuestionHint(),
        SqlCheatsheetHint(),
    ])


RULE_LAYERS = ("validity", "optimization", "advisory")


def default_engine(disabled_layers: tuple[str, ...] = ()) -> RuleEngine:
    """Return the default engine with all built-in runtime passes.

    Validity/binding checks run first, optimizer passes next, advisory
    PRE_EMIT hints last. Pass disabled_layers to drop a whole pass layer
    for ablation, e.g. default_engine(("optimization",)). Unknown layer
    names raise instead of silently falling back to the full engine.
    """
    bad = [l for l in disabled_layers if l not in RULE_LAYERS]
    if bad:
        raise ValueError(f"unknown rule layer(s) {bad}; valid: {RULE_LAYERS}")
    engine = RuleEngine()
    if "validity" not in disabled_layers:
        register_validity_binding_rules(engine)
    if "optimization" not in disabled_layers:
        register_optimization_rules(engine)
    if "advisory" not in disabled_layers:
        register_advisory_hint_rules(engine)
    return engine


__all__ = [
    "Phase", "Rule", "RuleAction", "RuleContext",
    "RuleHint", "RulePass", "RuleReject", "RuleRewriteOp",
    "RuleSubstituteResult",
    "RuleEngine", "default_engine", "RULE_LAYERS",
    "register_answer_contract_rules", "register_data_grounding_rules",
    "register_relational_safety_rules", "register_source_progress_rules",
    "register_reuse_control_rules", "register_validity_binding_rules",
    "register_optimization_rules", "register_advisory_hint_rules",
    "AnswerResultTypeValidate", "AnswerResultTypeMismatch", "NumericAnswerForBinaryQuestion",
    "PrematureGiveUpAnswer", "AnswerLooksLikeFallback",
    "DegenerateAnswerAfterEmptyMatch",
    "DiscoverLoopWithoutScan",
    "DistinctValueCoverageMiss",
    "JoinWithoutCondition",
    "WindowFunctionMissingOrderBy",
    "PartitionPruneUnionScan", "SubsumptionDedup", "ContainedQueryRewrite",
    "EscalateOnIdenticalLoop",
    "FailureHandlingHint", "ReDiscoverHint",
    "ProbeOnFailureChainHint", "ProbeAnomalyHint",
    "BooleanQuestionHint", "SqlCheatsheetHint",
]
