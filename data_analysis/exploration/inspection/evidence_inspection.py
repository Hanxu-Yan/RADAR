
from __future__ import annotations

from typing import Any, Sequence

from ...schema import GroupManifest
from .document.inspection import inspect_document_group
from ..catalog.source_catalog import SourceCatalog
from .table.inspection import inspect_table_group


def _physical_path(path: str) -> str:
    return path.split("#", 1)[0]



def inspect_selected_groups(
    query: str,
    needs: Sequence[str] | str,
    selected_group_ids: Sequence[str],
    groups: Sequence[GroupManifest],
    catalog: SourceCatalog,
    *,
    table_seed_context_by_group: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Reuse existing inspectors to produce a thin Layer 3 output for the Layer 2
    selection.

    This function does not run Probe or Scan, determine coverage, or prune files.
    ``execution_sources`` always retains every physical member of the
    selected groups.
    """

    selected_ids = list(selected_group_ids)
    if not selected_ids or any(
        not isinstance(group_id, str) or not group_id.strip()
        for group_id in selected_ids
    ):
        raise ValueError("selected_group_ids must contain non-empty strings")
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("selected_group_ids must be unique")

    group_by_id = {group.group_id: group for group in groups}
    if len(group_by_id) != len(groups):
        raise ValueError("group IDs must be unique")
    missing = [group_id for group_id in selected_ids if group_id not in group_by_id]
    if missing:
        raise ValueError(f"unknown selected group IDs: {missing}")

    selected_groups = [group_by_id[group_id] for group_id in selected_ids]
    execution_sources = list(dict.fromkeys(
        _physical_path(path)
        for group in selected_groups
        for path in group.file_list
    ))

    table_evidence: list[dict[str, Any]] = []
    document_evidence: list[dict[str, Any]] = []
    for group in selected_groups:
        table_kwargs = {}
        if table_seed_context_by_group is not None:
            table_kwargs["raw_evidence_context"] = (
                table_seed_context_by_group.get(group.group_id, query)
            )
        table_report = inspect_table_group(
            query, needs, group, catalog, **table_kwargs
        )
        if table_report["n_table_units"]:
            table_evidence.append(table_report)
        document_report = inspect_document_group(
            query,
            needs,
            group,
            catalog,
        )
        if document_report["n_document_files"]:
            document_evidence.append(document_report)

    return {
        "selected_group_ids": selected_ids,
        "execution_sources": execution_sources,
        "table_evidence": table_evidence,
        "document_evidence": document_evidence,
    }
