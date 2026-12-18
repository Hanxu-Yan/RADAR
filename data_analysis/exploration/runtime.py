
from __future__ import annotations

import time
from typing import Any, Sequence

from ..config import LLMConfig
from ..schema import GroupManifest
from ._chat import TokenTally
from .inspection.evidence_inspection import inspect_selected_groups
from .routing.group_retrieval import retrieve_group_candidates
from .routing.group_selection import select_source_groups
from .routing.need_decomposition import decompose_query
from .catalog.source_catalog import SourceCatalog


def _execution_units(
    execution_sources: Sequence[str],
    catalog: SourceCatalog,
) -> list[str]:
    """Use logical paths for multi-unit tables and physical paths for narrative files."""
    units: list[str] = []
    for source in execution_sources:
        if "#" in source:
            units.append(source)
            continue
        table_units = [
            unit.file_path
            for unit in catalog.units
            if unit.physical_path == source and unit.kind == "table"
        ]
        has_document = any(
            unit.physical_path == source and unit.kind == "document"
            for unit in catalog.units
        )
        if has_document or not table_units:
            units.append(source)
        if has_document:
            units.extend(
                unit.file_path for unit in catalog.units
                if unit.physical_path == source and unit.kind == "document" and "archive_member" in unit.locator
            )
        units.extend(table_units)
    return list(dict.fromkeys(units))


def _sum_token_usage(*usages: dict[str, Any]) -> dict[str, int]:
    keys = ("input", "output", "total", "cached_input", "n_calls")
    return {
        key: sum(int(usage.get(key, 0) or 0) for usage in usages)
        for key in keys
    }


def _attribute_group_needs(
    query: str,
    needs: list[str],
    selected_group_ids: Sequence[str],
    groups: Sequence[GroupManifest],
    catalog: SourceCatalog,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Assemble selected-group retrieval context from per-need local rankings."""

    attribution = retrieve_group_candidates("", needs, groups, catalog)
    rows = {
        row["group_id"]: row
        for row in attribution["variants"]["coverage_union"]
    }

    def attributed_text(view_id: str) -> str | None:
        if view_id.startswith("need_"):
            prefix = "need_"
            texts = needs
        else:
            return None
        try:
            index = int(view_id.removeprefix(prefix))
        except ValueError:
            return None
        return texts[index] if 0 <= index < len(texts) else None
    group_need_ids: dict[str, list[str]] = {}
    seed_contexts: dict[str, str] = {}
    for group_id in selected_group_ids:
        hits = [
            hit
            for hit in (rows.get(group_id) or {}).get("selected_by", [])
            if str(hit.get("view") or "").startswith("need_")
        ]
        if not hits:
            group_need_ids[group_id] = ["query"]
            seed_contexts[group_id] = query
            continue

        best_by_need: dict[str, tuple[int, float, str]] = {}
        for hit in hits:
            need_id = str(hit["view"])
            if attributed_text(need_id) is None:
                continue
            rank_key = (
                int(hit.get("view_rank") or 10**9),
                -float(hit.get("view_rrf_score") or 0.0),
                need_id,
            )
            if need_id not in best_by_need or rank_key < best_by_need[need_id]:
                best_by_need[need_id] = rank_key

        need_ids = sorted(best_by_need, key=best_by_need.__getitem__)
        if not need_ids:
            group_need_ids[group_id] = ["query"]
            seed_contexts[group_id] = query
            continue

        group_need_ids[group_id] = need_ids
        seed_contexts[group_id] = "\n".join([
            query,
            *(attributed_text(need_id) for need_id in need_ids),
        ])
    return group_need_ids, seed_contexts


def explore(
    query: str,
    catalog: SourceCatalog,
    groups: Sequence[GroupManifest],
    cfg: LLMConfig,
) -> dict[str, Any]:
    """Collect the needs, source scope, and low-cost evidence required to start the main loop."""

    started = time.time()
    layer_timing: dict[str, float] = {}

    layer_started = time.time()
    decomposition_tokens = TokenTally()
    analysis_intent = decompose_query(
        query,
        cfg,
        usage_tally=decomposition_tokens,
    )
    needs = list(analysis_intent["needs"])
    layer_timing["l15_decompose"] = round(time.time() - layer_started, 3)

    layer_started = time.time()
    selection = select_source_groups(
        query,
        needs,
        groups,
        catalog,
        cfg,
    )
    layer_timing["l2_select"] = round(time.time() - layer_started, 3)

    layer_started = time.time()
    group_need_ids, table_seed_contexts = _attribute_group_needs(
        query,
        needs,
        selection["selected_group_ids"],
        groups,
        catalog,
    )
    layer_timing["l2_attribute"] = round(time.time() - layer_started, 3)

    layer_started = time.time()
    evidence = inspect_selected_groups(
        query,
        needs,
        selection["selected_group_ids"],
        groups,
        catalog,
        table_seed_context_by_group=table_seed_contexts,
    )
    evidence["execution_units"] = _execution_units(
        evidence["execution_sources"], catalog,
    )
    layer_timing["l3_inspect"] = round(time.time() - layer_started, 3)

    return {
        "mode": "llm",
        "latency_seconds": round(time.time() - started, 3),
        "layer_timing": layer_timing,
        "n_groups": len(groups),
        "n_candidate_groups": len(selection["candidate_group_ids"]),
        "n_selected_groups": len(evidence["selected_group_ids"]),
        "n_execution_sources": len(evidence["execution_sources"]),
        "n_execution_units": len(evidence["execution_units"]),
        "analysis_intent": analysis_intent,
        "needs": needs,
        "candidate_group_ids": selection["candidate_group_ids"],
        "group_need_ids": group_need_ids,
        **evidence,
        "token_usage": _sum_token_usage(
            decomposition_tokens.to_dict(),
            selection.get("token_usage") or {},
        ),
    }
