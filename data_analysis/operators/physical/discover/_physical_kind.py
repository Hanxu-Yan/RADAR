"""Discover physical_kind constants — single source of truth for trace.physical_kind.

The set of values for step.physical_kind in trace; all strategy files +
dispatch entry import from here to avoid scattered string typos.
"""
from __future__ import annotations

PHYSICAL_BM25_RRF = "bm25_rrf"
"""Default NL retrieval — 3-field BM25 + RRF merge. See source_tools.run_search_sources_with_kind."""

PHYSICAL_PATH_GLOB_FASTPATH = "path_glob_fastpath"
"""fnmatch fast-path when query contains a glob / path-like token. See source_tools._path_pattern_listing."""

PHYSICAL_STRUCTURED_FILENAME_FILTER = "structured_filename_filter"
"""Query-derived structured filename filter. See strategies/structured_filename_filter.run."""

PHYSICAL_CONTENT_PEEK_RERANK = "content_peek_rerank"
"""BM25 top-N coarse filter + 1 LLM rerank. See strategies/content_peek_rerank.run."""

