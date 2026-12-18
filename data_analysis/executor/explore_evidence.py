
from __future__ import annotations

import json
from typing import Any


def _short_json(value: Any, limit: int = 700) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[: limit - 18].rstrip() + "... [truncated]"


def _source_ref(
    item: dict[str, Any],
    execution_units: set[str],
) -> str:
    """Return a source from Explore's execution scope that Scan or Bash can consume directly."""
    source = str(item.get("source_path") or "")
    unit_id = str(item.get("unit_id") or "")
    qualified = f"{source}#{unit_id}" if source and unit_id else source
    if qualified in execution_units:
        return qualified
    if source in execution_units:
        return source
    return ""


def _unique_sources(
    items: list[dict[str, Any]],
    execution_units: set[str],
) -> list[str]:
    return list(dict.fromkeys(
        source
        for item in items
        if (source := _source_ref(item, execution_units))
    ))



def _render_column_details(
    rendered_columns: list[tuple[str, list[str]]],
) -> list[str]:
    """Factor only exact details shared by every visible column."""
    original = [
        f"  - column {name}: " + "; ".join(details)
        for name, details in rendered_columns
    ]
    if len(rendered_columns) < 2:
        return original

    first_details = rendered_columns[0][1]
    common_positions = {
        position
        for position, detail in enumerate(first_details)
        if detail and all(
            position < len(details) and details[position] == detail
            for _, details in rendered_columns[1:]
        )
    }
    if not common_positions:
        return original

    shared = [
        detail
        for position, detail in enumerate(first_details)
        if position in common_positions
    ]
    compacted = [
        "  - shared by all "
        f"{len(rendered_columns)} columns shown below: "
        + "; ".join(shared)
    ]
    compacted.extend(
        f"  - column {name}: "
        + "; ".join(
            detail
            for position, detail in enumerate(details)
            if position not in common_positions
        )
        for name, details in rendered_columns
    )
    return (
        compacted
        if len("\n".join(compacted)) < len("\n".join(original))
        else original
    )


def _render_small_omitted_source_manifest(
    evidence: dict[str, Any],
    table_reports: list[dict[str, Any]],
    *,
    execution_units: set[str],
    max_sources: int = 16,
    max_source_chars: int = 1000,
    detailed_unit_limit: int = 4,
) -> list[str]:
    """Add a budget-bounded filename manifest when a selected group has hidden files."""
    execution_sources = list(dict.fromkeys(
        str(source)
        for source in evidence.get("execution_sources") or []
        if str(source)
    ))
    table_source_paths = {
        str(member.get("source_path") or "")
        for report in table_reports
        for source_set in report.get("source_sets") or []
        for member in source_set.get("members") or []
        if str(member.get("source_path") or "")
    }
    if table_source_paths:
        execution_sources = [
            source for source in execution_sources
            if source in table_source_paths
        ]
    if (
        not execution_sources
        or len(execution_sources) > max_sources
        or sum(len(source) for source in execution_sources) > max_source_chars
    ):
        return []

    visible_sources: set[str] = set()
    has_omitted_units = False
    for report in table_reports:
        raw_inspection = report.get("raw_inspection") or {}
        coverage = raw_inspection.get("coverage") or {}
        inspected_units = coverage.get("n_inspected_units", 0)
        candidate_units = coverage.get("n_candidate_units", 0)
        if (
            inspected_units == detailed_unit_limit
            and candidate_units > inspected_units
        ):
            has_omitted_units = True
        raw_evidence = report.get("raw_evidence") or []
        previews = [] if raw_evidence else report.get("preview_rows") or []
        source_items = [
            *(raw_inspection.get("expansions") or []),
            *raw_evidence,
            *previews,
        ]
        for source in _unique_sources(source_items, execution_units):
            visible_sources.add(source.split("#", 1)[0])

    if not has_omitted_units:
        return []
    omitted_sources = [
        source for source in execution_sources if source not in visible_sources
    ]
    if not omitted_sources:
        return []
    lines = [
        "- Other selected source files not detailed above:"
    ]
    lines.extend(f"  - {source}" for source in omitted_sources)
    return lines


def _render_table_report(
    report: dict[str, Any],
    *,
    execution_units: set[str],
    max_columns: int,
    max_preview_rows: int,
) -> list[str]:
    raw_inspection = report.get("raw_inspection") or {}
    raw_coverage = raw_inspection.get("coverage") or {}
    raw_packing = raw_inspection.get("packing") or {}
    raw_summary = ""
    if raw_inspection:
        raw_summary = (
            f", raw={raw_inspection.get('status', 'unknown')}, "
            f"units={raw_coverage.get('n_inspected_units', 0)}/"
            f"{raw_coverage.get('n_candidate_units', 0)}, "
            f"evidence_chars={raw_packing.get('used_evidence_chars', 0)}/"
            f"{raw_packing.get('max_evidence_chars', 0)}, "
            f"omitted_items={raw_packing.get('omitted_items', 0)}"
        )
        dense = ((raw_inspection.get("retrieval") or {}).get("dense") or {})
        if dense:
            raw_summary += (
                f", dense={dense.get('status', 'unknown')}, "
                f"dense_cache={dense.get('cache_hits', 0)}h/"
                f"{dense.get('cache_misses', 0)}m"
            )
    raw_evidence = report.get("raw_evidence") or []
    previews = [] if raw_evidence else report.get("preview_rows") or []
    visible_previews = previews[:max_preview_rows]
    source_items = [
        *(raw_inspection.get("expansions") or []),
        *raw_evidence,
        *visible_previews,
    ]
    lines = [
        "- table evidence summary: "
        f"{report.get('n_files', 0)} files, "
        f"{report.get('n_table_units', 0)} table units; "
        f"schema={report.get('schema_status', 'unknown')}, "
        f"homogeneity={report.get('table_homogeneity', 'unknown')}, "
        f"variants={report.get('observed_schema_variant_count', 0)}"
        f"{raw_summary}"
    ]
    for source in _unique_sources(source_items, execution_units):
        lines.append(f"  - Candidate for Scan (NOT loaded): {source}")
    eligible_dates = raw_coverage.get("ordered_date_targets", 0)
    if eligible_dates:
        located_dates = raw_coverage.get("located_ordered_date_targets", 0)
        if located_dates == eligible_dates:
            lines.append(
                "  - Verified unit ordering located original rows for all "
                f"{eligible_dates} requested dates within the recorded ranges."
            )
        else:
            lines.append(
                "  - Verified unit ordering located original rows for "
                f"{located_dates} of {eligible_dates} requested dates within "
                "the recorded ranges; the remainder is unresolved."
            )

    columns = report.get("columns") or []
    rendered_columns: list[tuple[str, list[str]]] = []
    for column in columns[:max_columns]:
        coverage = column.get("coverage") or {}
        dtypes = ",".join(
            str(item.get("dtype") or "")
            for item in column.get("observed_dtypes") or []
            if item.get("dtype")
        )
        details = [
            f"dtype={dtypes or 'unknown'}",
            (
                f"coverage={coverage.get('status', 'unknown')} "
                f"{coverage.get('n_table_units', 0)}/"
                f"{coverage.get('of_table_units', 0)} units"
            ),
        ]
        statistics = column.get("statistics") or {}
        row_scope = statistics.get("row_scope") or {}
        profiled_rows = row_scope.get("profiled_rows")
        known_total_rows = row_scope.get("known_total_rows")
        profile_status = str(row_scope.get("status") or "unknown")
        if isinstance(profiled_rows, int):
            denominator = (
                f"/{known_total_rows}"
                if isinstance(known_total_rows, int) else ""
            )
            scope = (
                "full table"
                if profile_status == "complete"
                and profiled_rows == known_total_rows
                else profile_status
            )
            details.append(
                f"profile rows={profiled_rows}{denominator} ({scope})"
            )
        null_stat = statistics.get("null_count") or {}
        null_count = null_stat.get("observed_count")
        non_null_count = None
        if (
            isinstance(profiled_rows, int)
            and isinstance(null_count, int)
            and 0 <= null_count <= profiled_rows
        ):
            non_null_count = profiled_rows - null_count
            qualifier = (
                "" if profile_status == "complete"
                and null_stat.get("status") == "complete"
                else "observed "
            )
            details.append(f"{qualifier}null rows={null_count}")
            details.append(f"{qualifier}non-null rows={non_null_count}")
        value_range = statistics.get("range") or {}
        if value_range.get("available"):
            details.append(
                f"range[{value_range.get('status', 'unknown')}]="
                f"{value_range.get('min')}..{value_range.get('max')}"
            )
        frequent = statistics.get("frequent_values") or {}
        shown_values = (frequent.get("values") or [])[:3]
        if shown_values:
            shown_counts = [item.get("observed_count") for item in shown_values]
            if (
                isinstance(non_null_count, int)
                and all(isinstance(count, int) for count in shown_counts)
            ):
                value_label = (
                    "shown non-null value counts cover "
                    f"{sum(shown_counts)}/{non_null_count} "
                    "profiled non-null rows="
                )
            else:
                value_label = "shown non-null value counts="
            details.append(
                value_label + _short_json(shown_values, 300)
            )
        rendered_columns.append((str(column.get("name") or ""), details))
    lines.extend(_render_column_details(rendered_columns))
    if len(columns) > max_columns:
        lines.append(f"  - ... {len(columns) - max_columns} more columns")

    for expansion in raw_inspection.get("expansions") or []:
        source = str(expansion.get("source_path") or "")
        unit_id = str(expansion.get("unit_id") or "")
        provenance = f"{source}#{unit_id}" if unit_id else source
        observed = expansion.get("observed_matched_rows", 0)
        if expansion.get("scan_complete"):
            coverage = f"complete scan matched {observed} rows"
        else:
            coverage = f"partial scan observed at least {observed} matching rows"
        lines.append(
            f"  - exact-value group [{provenance}; "
            f"column={expansion.get('column', '')}; "
            f"value={_short_json(expansion.get('matched_value'), 160)}]: "
            f"{coverage}; raw rows shown={expansion.get('shown_rows', 0)}"
        )

    for item in raw_evidence:
        source = str(item.get("source_path") or "")
        unit_id = str(item.get("unit_id") or "")
        locator = item.get("locator") or {}
        row_source = f"{source}#{unit_id}" if unit_id.startswith("member:") else source
        if locator.get("type") == "excel_row_range":
            columns = ",".join(locator.get("columns") or [])
            column_text = f"[{columns}]" if columns else ""
            location = (
                f"{source}#{unit_id}!{locator.get('sheet', '?')}:"
                f"{locator.get('start', '?')}-{locator.get('end', '?')}"
                f"{column_text}"
            )
        elif locator.get("type") == "sqlite_record":
            position = locator.get("primary_key") or {"observed row": locator["observed_ordinal"]}
            location = f"{source}#{unit_id} {_short_json(position)}"
        elif locator.get("type") == "byte_range":
            location = (
                f"{row_source}:bytes {locator.get('start', '?')}-"
                f"{locator.get('end', '?')}"
            )
        else:
            location = (
                f"{row_source}:{locator.get('start', '?')}-"
                f"{locator.get('end', '?')}"
            )
        reasons = ",".join(item.get("selection_reasons") or [])
        payload = (
            item.get("raw_text")
            if "raw_text" in item else item.get("decoded_rows") or []
        )
        lines.append(
            f"  - raw {item.get('evidence_type', 'row')} "
            f"[{location}; {item.get('evidence_fidelity', 'unknown')}; "
            f"reason={reasons}]: "
            f"{json.dumps(payload, ensure_ascii=False, default=str)}"
        )

    for preview in visible_previews:
        source = str(preview.get("source_path") or "")
        unit_id = str(preview.get("unit_id") or "")
        provenance = f"{source}#{unit_id}" if unit_id else source
        lines.append(
            f"  - preview [{provenance}; "
            f"{preview.get('profile_status', 'unknown')}]: "
            f"{_short_json(preview.get('row') or {}, 500)}"
        )
    return lines


def _render_document_report(
    report: dict[str, Any],
    *,
    execution_units: set[str],
    max_blocks: int | None,
) -> list[str]:
    evidence = report.get("evidence") or []
    packing = report.get("packing") or {}
    packing_text = ""
    if packing:
        packing_text = (
            f", packing={packing.get('status', 'unknown')}, "
            f"raw_chars={packing.get('used_raw_chars', 0)}/"
            f"{packing.get('max_raw_chars', 0)}, "
            f"omitted={packing.get('omitted_units', 0)}, "
            f"oversized={packing.get('oversized_units', 0)}"
        )
    visible_evidence = evidence if max_blocks is None else evidence[:max_blocks]
    lines = [
        "- document evidence summary: "
        f"status={report.get('status', 'unknown')}, "
        f"documents={report.get('n_document_files', 0)}, "
        f"matched spans={len(evidence)}{packing_text}"
    ]
    for source in _unique_sources(visible_evidence, execution_units):
        lines.append(f"  - Document source for Bash inspection: {source}")
    for item in visible_evidence:
        locator = item.get("locator") or {}
        location = (
            f"{item.get('source_path', '')}:"
            f"{locator.get('start', '?')}-{locator.get('end', '?')}"
        )
        if (
            locator.get("start_column") is not None
            and locator.get("end_column") is not None
        ):
            location += (
                f":{locator['start_column']}-{locator['end_column']}"
            )
        context = []
        if heading := " > ".join(item.get("heading_path") or []):
            context.append(heading)
        if node_path := str(item.get("node_path") or ""):
            context.append(f"path={node_path}")
        context_text = f" [{' ; '.join(context)}]" if context else ""
        raw_text = json.dumps(
            item.get("raw_text") or "",
            ensure_ascii=False,
            default=str,
        )
        lines.append(f"  - {location}{context_text}: {raw_text}")
    if max_blocks is not None and len(evidence) > max_blocks:
        lines.append(f"  - ... {len(evidence) - max_blocks} more matched spans")
    return lines


def render_explore_evidence(
    evidence: dict[str, Any],
    *,
    max_table_groups: int = 4,
    max_columns: int = 10,
    max_preview_rows: int = 2,
    max_document_groups: int = 4,
    max_document_blocks: int | None = None,
) -> str:
    """Render only decision-relevant evidence; retain complete provenance in the trace."""

    lines: list[str] = []
    execution_units = set(evidence.get("execution_units") or [])
    table_reports = list(evidence.get("table_evidence") or [])[
        :max_table_groups
    ]
    document_reports = list(evidence.get("document_evidence") or [])[
        :max_document_groups
    ]

    for report in table_reports:
        lines.extend(_render_table_report(
            report,
            execution_units=execution_units,
            max_columns=max_columns,
            max_preview_rows=max_preview_rows,
        ))
    for report in document_reports:
        lines.extend(_render_document_report(
            report,
            execution_units=execution_units,
            max_blocks=max_document_blocks,
        ))
    lines.extend(_render_small_omitted_source_manifest(
        evidence,
        table_reports,
        execution_units=execution_units,
    ))
    return "\n".join(lines) if lines else "(no initial source evidence)"
