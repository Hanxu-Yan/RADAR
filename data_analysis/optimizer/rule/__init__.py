"""Register validation rules, query optimizations, and agent hints."""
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


def default_engine() -> RuleEngine:
    """Register validation before optimization so checks see the proposed operation."""
    engine = RuleEngine()
    register_validity_binding_rules(engine)
    register_optimization_rules(engine)
    register_advisory_hint_rules(engine)
    return engine


__all__ = [
    "Phase", "Rule", "RuleAction", "RuleContext",
    "RuleHint", "RulePass", "RuleReject", "RuleRewriteOp",
    "RuleSubstituteResult",
    "RuleEngine", "default_engine",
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
