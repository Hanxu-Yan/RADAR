"""Select a retrieval strategy and record how Discover found its candidates."""
from __future__ import annotations

import os
import re

from ...logical import Discover
from ....executor.state import ExecState, IntermResult
from ._physical_kind import (
    PHYSICAL_BM25_RRF,
    PHYSICAL_CONTENT_PEEK_RERANK,
    PHYSICAL_PATH_GLOB_FASTPATH,
    PHYSICAL_STRUCTURED_FILENAME_FILTER,
)
from .source_tools import run_search_sources_with_kind

_PATH_RE = re.compile(r"^\s*Path:\s*(\S.*\S)\s*$", re.MULTILINE)
_PATH_LISTING_HEADER_RE = re.compile(
    r"^Found \d+ matching paths \(of (\d+) total( — TRUNCATED, refine pattern)?\)"
)


def _parse_discover_paths(text: str) -> list[str]:
    return _PATH_RE.findall(text or "")


_FORCE_ENV = "RADAR_DISCOVER_FORCE"


def _wrap_result(
    files: list[str],
    physical: str,
    *,
    total_matches: int = -1,
    enumeration_complete: bool = False,
    reused: bool = False,
) -> IntermResult:
    return IntermResult(
        duckdb_name="", scalar=None,
        columns=[("path", "VARCHAR")],
        row_count=len(files),
        physical_kind=physical,
        discover_files=files,
        discover_total_matches=total_matches,
        discover_enumeration_complete=enumeration_complete,
        discover_reused=reused,
    )


def _wrap_text_result(text: str, physical: str) -> IntermResult:
    files = _parse_discover_paths(text)
    if physical != PHYSICAL_PATH_GLOB_FASTPATH:
        return _wrap_result(files, physical)
    match = _PATH_LISTING_HEADER_RE.match(text or "")
    if match is None:
        return _wrap_result(files, physical)
    return _wrap_result(
        files,
        physical,
        total_matches=int(match.group(1)),
        enumeration_complete=match.group(2) is None,
    )


def _path_request_signature(op: Discover) -> tuple | None:
    """Identity of an exact path enumeration request."""
    query = (op.query or "").strip()
    return ("query", query, tuple(sorted(op.excluded or ()))) if query else None


def _reuse_prior_path_enumeration(op: Discover, state: ExecState) -> IntermResult | None:
    signature = _path_request_signature(op)
    if signature is None:
        return None
    for step in reversed(state.trajectory):
        prior = step.result
        if (
            step.op_kind == "Discover"
            and step.success
            and prior is not None
            and prior.physical_kind == PHYSICAL_PATH_GLOB_FASTPATH
            and getattr(prior, "discover_total_matches", -1) >= 0
            and _path_request_signature(step.op) == signature
        ):
            return _wrap_result(
                list(prior.discover_files),
                PHYSICAL_PATH_GLOB_FASTPATH,
                total_matches=prior.discover_total_matches,
                enumeration_complete=prior.discover_enumeration_complete,
                reused=True,
            )
    return None


def _execute_structured(op: Discover, source_index: dict, rejected: set[str]) -> IntermResult:
    """Run query-derived structured filtering; empty results fall back to BM25."""
    from .strategies.structured_filename_filter import run_with_query as run_structured

    text, physical = run_structured(
        op.query or "", source_index["sources"], op.top_k, rejected,
    )
    if not text:
        return _execute_bm25_or_fastpath(op, source_index, rejected)
    files = _parse_discover_paths(text)
    return _wrap_result(files, physical)


def _execute_content_peek_rerank(
    op: Discover, state: ExecState, source_index: dict, rejected: set[str]
) -> IntermResult:
    """BM25 top-N pool + 1 LLM rerank. LLM/parse failure internally falls back to BM25."""
    from .strategies.content_peek_rerank import run as run_peek
    query = op.query or state.question
    text, physical = run_peek(
        query, source_index, op.top_k, rejected,
        dataset_dir=state.dataset_dir,
    )
    files = _parse_discover_paths(text)
    return _wrap_result(files, physical)


def _execute_bm25_or_fastpath(
    op: Discover, source_index: dict, rejected: set[str]
) -> IntermResult:
    """Default NL query path: implicit glob -> path_glob_fastpath, otherwise BM25+RRF.

    physical_kind is decided by run_search_sources_with_kind (implicit vs BM25);
    these two paths are recorded separately in trace.
    """
    text, physical = run_search_sources_with_kind(
        op.query, source_index, top_k=op.top_k, rejected=rejected,
    )
    return _wrap_text_result(text, physical)


def execute_discover(op: Discover, state: ExecState) -> IntermResult:
    """Use BM25 and path matching unless RADAR_DISCOVER_FORCE selects a strategy."""
    source_index = getattr(state, "_source_index", None)
    if source_index is None:
        raise RuntimeError(
            "Discover requires a source index. Call process_dataset() before querying."
        )

    rejected = set(op.excluded or ())

    force = (os.environ.get(_FORCE_ENV, "") or "").strip().lower()

    # Repeating the exact same path enumeration cannot reveal hidden paths.
    # Reuse only prior path-fastpath results; semantic retrieval is unchanged.
    if force not in {PHYSICAL_STRUCTURED_FILENAME_FILTER, PHYSICAL_CONTENT_PEEK_RERANK}:
        reused = _reuse_prior_path_enumeration(op, state)
        if reused is not None:
            return reused

    if force == PHYSICAL_STRUCTURED_FILENAME_FILTER:
        result = _execute_structured(op, source_index, rejected)
    elif force == PHYSICAL_CONTENT_PEEK_RERANK:
        result = _execute_content_peek_rerank(op, state, source_index, rejected)
    elif force == PHYSICAL_BM25_RRF or not force:
        result = _execute_bm25_or_fastpath(op, source_index, rejected)
    else:
        result = _execute_bm25_or_fastpath(op, source_index, rejected)

    state.discovered_files = list(dict.fromkeys([
        *state.discovered_files,
        *result.discover_files,
    ]))
    return result
