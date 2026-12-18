"""POST_EMIT optimizer rewrite and reuse rules."""

from .partition_pruning import (
    PartitionPruneUnionScan,
    _candidate_path_keys,
    _date_interval_partition_key,
    _date_intervals_from_question,
    _entry_verifies_singleton_year,
    _expand_union_files_for_pruning,
    _format_date_intervals,
    _merge_date_intervals,
    _mkdate,
    _overlaps,
    _path_key,
    _single_year_partition_key,
    _source_entries_by_path,
    _verified_date_interval_partition_plan,
    _verified_partition_plan,
    _verified_year_partition_plan,
    _years_from_question,
)
from .sql_equivalence import _sql_ast_equal, _strip_create_wrapper
from .subsumption import SubsumptionDedup
from .contained_query import ContainedQueryRewrite
from .identical_loop import EscalateOnIdenticalLoop

__all__ = [
    "PartitionPruneUnionScan", "SubsumptionDedup", "ContainedQueryRewrite", "EscalateOnIdenticalLoop",
    "_candidate_path_keys", "_date_interval_partition_key",
    "_date_intervals_from_question", "_entry_verifies_singleton_year",
    "_expand_union_files_for_pruning", "_format_date_intervals",
    "_merge_date_intervals", "_mkdate", "_overlaps", "_path_key",
    "_single_year_partition_key", "_source_entries_by_path",
    "_verified_date_interval_partition_plan", "_verified_partition_plan",
    "_verified_year_partition_plan", "_years_from_question",
    "_sql_ast_equal", "_strip_create_wrapper",
]
