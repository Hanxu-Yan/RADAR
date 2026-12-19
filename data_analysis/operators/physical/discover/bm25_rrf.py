"""Retrieve Discover candidates by path matching or BM25 with reciprocal rank fusion."""
from __future__ import annotations

import re

from ...logical import Discover
from ....executor.state import ExecState, IntermResult
from ._physical_kind import PHYSICAL_PATH_GLOB_FASTPATH
from .source_tools import run_search_sources_with_kind

_PATH_RE = re.compile(r"^\s*Path:\s*(\S.*\S)\s*$", re.MULTILINE)
_PATH_LISTING_HEADER_RE = re.compile(
    r"^Found \d+ matching paths \(of (\d+) total( — TRUNCATED, refine pattern)?\)"
)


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
    files = _PATH_RE.findall(text or "")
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


def execute_discover(op: Discover, state: ExecState) -> IntermResult:
    """Reuse a previous path listing or search the source index."""
    source_index = getattr(state, "_source_index", None)
    if source_index is None:
        raise RuntimeError(
            "Discover requires a source index. Call process_dataset() before querying."
        )

    reused = _reuse_prior_path_enumeration(op, state)
    if reused is not None:
        return reused

    text, physical = run_search_sources_with_kind(
        op.query, source_index, top_k=op.top_k, rejected=set(op.excluded or ()),
    )
    result = _wrap_text_result(text, physical)
    state.discovered_files = list(dict.fromkeys([
        *state.discovered_files,
        *result.discover_files,
    ]))
    return result
