"""Source Card-only table evidence inspection for one selected group.

The inspector is deterministic: it does not read source files, execute SQL,
or call an LLM. Query text only changes column presentation order.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

from ....schema import GroupManifest
from ...catalog.source_catalog import SourceCatalog, SourceColumn, SourceRecord
from .evidence import acquire_table_evidence


def _physical_path(path: str) -> str:
    return path.split("#", 1)[0]


def _column_key(name: str) -> str:
    normalized = re.sub(r"[\W_]+", " ", str(name).casefold(), flags=re.UNICODE)
    return " ".join(normalized.split())


def _tokens(text: str) -> set[str]:
    expanded = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text))
    return {
        token.casefold()
        for token in re.findall(r"[^\W_]+", expanded, flags=re.UNICODE)
        if token
    }


def _profile_status(unit: SourceRecord) -> str:
    if unit.n_rows is not None and unit.profiled_rows >= unit.n_rows:
        return "complete"
    return "sampled"


def _schema_status(unit: SourceRecord) -> str:
    if (
        unit.column_count is not None
        and unit.profiled_columns is not None
        and unit.profiled_columns >= unit.column_count
    ):
        return "complete"
    return "sampled"


def _schema_signature(unit: SourceRecord) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(
        (_column_key(column.name), column.dtype.upper())
        for column in unit.columns
    ))


def _register_source_set(
    units: Sequence[SourceRecord],
    source_sets: list[dict[str, Any]],
    source_set_ids: dict[tuple[str, ...], str],
) -> str | None:
    """Store the exact table-unit sources for aggregate evidence without duplicates."""
    units_by_path = {unit.file_path: unit for unit in units}
    key = tuple(sorted(units_by_path))
    if not key:
        return None
    if existing := source_set_ids.get(key):
        return existing

    source_set_id = f"source_set_{len(source_sets) + 1}"
    members = [
        {
            "source_path": unit.physical_path,
            "unit_id": unit.unit_id,
            "locator": dict(unit.locator),
        }
        for unit in (units_by_path[path] for path in key)
    ]
    source_sets.append({
        "source_set_id": source_set_id,
        "n_files": len({member["source_path"] for member in members}),
        "n_table_units": len(members),
        "members": members,
    })
    source_set_ids[key] = source_set_id
    return source_set_id


def _display_name(columns: Sequence[SourceColumn]) -> str:
    counts = Counter(column.name for column in columns)
    return sorted(counts, key=lambda name: (-counts[name], name.casefold(), name))[0]


def _column_relevance(name: str, context: str, context_tokens: set[str]) -> int:
    name_tokens = _tokens(name)
    normalized_name = _column_key(name)
    exact_phrase = bool(normalized_name and normalized_name in _column_key(context))
    return 2 * len(name_tokens & context_tokens) + (3 if exact_phrase else 0)


def _extreme(values: list[Any], *, maximum: bool) -> Any | None:
    if not values:
        return None

    numeric: list[tuple[Decimal, Any]] = []
    for value in values:
        try:
            numeric.append((Decimal(str(value)), value))
        except (InvalidOperation, TypeError, ValueError):
            numeric = []
            break
    if numeric:
        chooser = max if maximum else min
        return chooser(numeric, key=lambda item: item[0])[1]

    chooser = max if maximum else min
    return chooser(values, key=lambda value: str(value).casefold())


def _frequency_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)

def _aggregate_container_statistics(
    columns: Sequence[SourceColumn],
    *,
    base_status: str,
    frequent_value_limit: int,
) -> dict[str, Any] | None:
    profiles = [column.container for column in columns if column.container]
    if not profiles:
        return None

    profile_complete = len(profiles) == len(columns)
    status = base_status if profile_complete else "sampled"
    empty_count = sum(int(profile.get("empty_count") or 0) for profile in profiles)
    truncated_count = sum(
        int(profile.get("truncated_container_count") or 0)
        for profile in profiles
    )
    profiled_elements = sum(
        int(profile.get("profiled_element_count") or 0)
        for profile in profiles
    )

    length_mins = [
        int(value)
        for profile in profiles
        if (value := profile.get("length_min")) is not None
    ]
    length_maxs = [
        int(value)
        for profile in profiles
        if (value := profile.get("length_max")) is not None
    ]
    length_counts: Counter[int] = Counter()
    for profile in profiles:
        for item in profile.get("length_frequent_values") or []:
            if not isinstance(item, dict):
                continue
            length = item.get("value")
            count = item.get("count")
            if length is not None and count is not None:
                length_counts[int(length)] += int(count)

    element_distinct = [
        int(value)
        for profile in profiles
        if (value := profile.get("element_distinct_count")) is not None
    ]
    elements_complete = (
        status == "complete"
        and truncated_count == 0
        and len(element_distinct) == len(profiles)
    )
    element_container_counts: Counter[str] = Counter()
    element_occurrence_counts: Counter[str] = Counter()
    element_values: dict[str, Any] = {}
    for profile in profiles:
        frequent = profile.get("frequent_elements") or []
        distinct = profile.get("element_distinct_count")
        if distinct is None or int(distinct) > len(frequent):
            elements_complete = False
        for item in frequent:
            if not isinstance(item, dict):
                continue
            container_count = item.get("container_count")
            occurrence_count = item.get("occurrence_count")
            if container_count is None or occurrence_count is None:
                elements_complete = False
                continue
            value = item.get("value")
            key = _frequency_key(value)
            element_values.setdefault(key, value)
            element_container_counts[key] += int(container_count)
            element_occurrence_counts[key] += int(occurrence_count)

    frequent_elements = [
        {
            "value": element_values[key],
            "observed_container_count": element_container_counts[key],
            "observed_occurrence_count": element_occurrence_counts[key],
        }
        for key in sorted(
            element_values,
            key=lambda key: (
                -element_container_counts[key],
                -element_occurrence_counts[key],
                key,
            ),
        )[:frequent_value_limit]
    ]
    return {
        "status": status,
        "observed_empty_count": empty_count,
        "min_length": min(length_mins) if length_mins else None,
        "max_length": max(length_maxs) if length_maxs else None,
        "frequent_lengths": [
            {"length": length, "observed_count": count}
            for length, count in sorted(
                length_counts.items(), key=lambda item: (-item[1], item[0])
            )[:frequent_value_limit]
        ],
        "element_status": "complete" if elements_complete else "sampled",
        "element_distinct_count": {
            "aggregation": "per_table_unit_range",
            "min_per_table_unit": min(element_distinct) if element_distinct else None,
            "max_per_table_unit": max(element_distinct) if element_distinct else None,
        },
        "frequent_elements": frequent_elements,
        "profiled_element_count": profiled_elements,
        "truncated_container_count": truncated_count,
    }

def _aggregate_statistics(
    entries: list[tuple[SourceRecord, SourceColumn]],
    *,
    frequent_value_limit: int,
) -> dict[str, Any]:
    units = [unit for unit, _column in entries]
    columns = [column for _unit, column in entries]
    base_status = (
        "complete"
        if units and all(_profile_status(unit) == "complete" for unit in units)
        else "sampled"
    )
    total_rows = (
        sum(int(unit.n_rows) for unit in units)
        if all(unit.n_rows is not None for unit in units)
        else None
    )
    profiled_rows = sum(unit.profiled_rows for unit in units)

    dtype_counts = Counter(column.dtype for column in columns)
    dtype_values = [
        {"dtype": dtype, "n_table_units": count}
        for dtype, count in sorted(
            dtype_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]

    null_counts = [column.null_count for column in columns]
    null_known = all(value is not None for value in null_counts)
    null_status = base_status if null_known else "sampled"

    distinct_counts = [
        column.n_unique for column in columns if column.n_unique is not None
    ]
    distinct_known = len(distinct_counts) == len(columns)
    distinct_status = base_status if distinct_known else "sampled"

    min_values = [column.min_val for column in columns if column.min_val is not None]
    max_values = [column.max_val for column in columns if column.max_val is not None]
    range_known = (
        len(min_values) == len(columns) and len(max_values) == len(columns)
    )
    range_status = base_status if range_known else "sampled"

    observed_counts: Counter[str] = Counter()
    values_by_key: dict[str, Any] = {}
    frequency_complete = base_status == "complete"
    for column in columns:
        frequent = column.frequent_values
        if column.n_unique is None or column.n_unique > len(frequent):
            frequency_complete = False
        for item in frequent:
            count = item.get("count")
            if count is None:
                frequency_complete = False
                continue
            value = item.get("value")
            key = _frequency_key(value)
            values_by_key.setdefault(key, value)
            observed_counts[key] += int(count)

    frequent_values = [
        {
            "value": values_by_key[key],
            "observed_count": count,
        }
        for key, count in sorted(
            observed_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:frequent_value_limit]
    ]

    statistics = {
        "row_scope": {
            "status": base_status,
            "profiled_rows": profiled_rows,
            "known_total_rows": total_rows,
        },
        "dtype": {
            "status": base_status,
            "values": dtype_values,
        },
        "null_count": {
            "status": null_status,
            "observed_count": (
                sum(int(value) for value in null_counts if value is not None)
                if null_known else None
            ),
        },
        "distinct_count": {
            "status": distinct_status,
            "aggregation": "per_table_unit_range",
            "min_per_table_unit": min(distinct_counts) if distinct_counts else None,
            "max_per_table_unit": max(distinct_counts) if distinct_counts else None,
        },
        "range": {
            "status": range_status,
            "available": bool(min_values or max_values),
            "min": _extreme(min_values, maximum=False),
            "max": _extreme(max_values, maximum=True),
        },
        "frequent_values": {
            "status": "complete" if frequency_complete else "sampled",
            "values": frequent_values,
        },
    }
    container = _aggregate_container_statistics(
        columns,
        base_status=base_status,
        frequent_value_limit=frequent_value_limit,
    )
    if container is not None:
        statistics["container"] = container
    return statistics


def _schema_variants(
    units: list[SourceRecord],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    members_by_signature: dict[
        tuple[tuple[str, str], ...], list[SourceRecord]
    ] = {}
    for unit in units:
        members_by_signature.setdefault(_schema_signature(unit), []).append(unit)

    ordered = sorted(
        members_by_signature.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )
    variants: list[dict[str, Any]] = []
    variant_by_unit: dict[str, str] = {}
    for index, (_signature, members) in enumerate(ordered, 1):
        variant_id = f"variant_{index}"
        for member in members:
            variant_by_unit[member.file_path] = variant_id
        representative = members[0]
        declared_counts = [
            member.column_count
            for member in members
            if member.column_count is not None
        ]
        profiled_counts = [
            member.profiled_columns
            for member in members
            if member.profiled_columns is not None
        ]
        variants.append({
            "variant_id": variant_id,
            "n_files": len({member.physical_path for member in members}),
            "n_table_units": len(members),
            "schema_status": (
                "complete"
                if all(_schema_status(member) == "complete" for member in members)
                else "sampled"
            ),
            "profile_status": (
                "complete"
                if all(_profile_status(member) == "complete" for member in members)
                else "sampled"
            ),
            "columns": [
                {"name": column.name, "dtype": column.dtype}
                for column in representative.columns
            ],
            "declared_column_count_range": {
                "min": min(declared_counts) if declared_counts else None,
                "max": max(declared_counts) if declared_counts else None,
            },
            "profiled_column_count_range": {
                "min": min(profiled_counts) if profiled_counts else None,
                "max": max(profiled_counts) if profiled_counts else None,
            },
        })
    return variants, variant_by_unit


def _representative_previews(
    units: list[SourceRecord],
    variant_by_unit: dict[str, str],
    ranked_column_keys: list[str],
    *,
    max_rows: int,
    max_columns: int,
) -> list[dict[str, Any]]:
    if max_rows <= 0:
        return []

    # Cover distinct schema variants before other members of one variant.
    units_by_variant: dict[str, list[SourceRecord]] = {}
    for unit in sorted(units, key=lambda item: item.file_path):
        variant_id = variant_by_unit.get(unit.file_path, "")
        units_by_variant.setdefault(variant_id, []).append(unit)
    variant_ids = sorted(
        units_by_variant,
        key=lambda value: int(value.rsplit("_", 1)[-1]) if "_" in value else 0,
    )
    ordered_units = [
        units_by_variant[variant_id][0] for variant_id in variant_ids
    ]
    for variant_id in variant_ids:
        ordered_units.extend(units_by_variant[variant_id][1:])
    previews: list[dict[str, Any]] = []
    row_index = 0
    while len(previews) < max_rows:
        found = False
        for unit in ordered_units:
            if row_index >= len(unit.preview_rows):
                continue
            found = True
            row = unit.preview_rows[row_index]
            row_by_key = {_column_key(name): (name, value) for name, value in row.items()}
            selected = [
                row_by_key[key]
                for key in ranked_column_keys
                if key in row_by_key
            ][:max_columns]
            if not selected:
                selected = list(row.items())[:max_columns]
            projected_row = {name: value for name, value in selected}
            previews.append({
                "source_path": unit.physical_path,
                "unit_id": unit.unit_id,
                "locator": dict(unit.locator),
                "schema_variant_id": variant_by_unit.get(unit.file_path),
                "profile_status": _profile_status(unit),
                "preview_index": row_index,
                "row": projected_row,
                "omitted_column_count": max(0, len(row) - len(projected_row)),
            })
            if len(previews) >= max_rows:
                break
        if not found:
            break
        row_index += 1
    return previews


def inspect_table_group(
    query: str,
    needs: Sequence[str],
    group: GroupManifest,
    catalog: SourceCatalog,
    *,
    raw_evidence_context: str | None = None,
    max_detailed_columns: int = 12,
    max_preview_rows: int = 3,
    max_preview_columns: int = 12,
    frequent_value_limit: int = 5,
    max_raw_table_units: int = 4,
    max_raw_scan_rows: int = 2000,
    max_raw_evidence_items: int = 12,
    max_raw_evidence_chars: int = 6000,
) -> dict[str, Any]:
    """Build deterministic table evidence from Source Cards and a small number of raw source rows."""

    if min(
        max_detailed_columns,
        max_preview_rows,
        max_preview_columns,
        frequent_value_limit,
        max_raw_table_units,
        max_raw_scan_rows,
        max_raw_evidence_items,
        max_raw_evidence_chars,
    ) < 0:
        raise ValueError("inspection limits must be non-negative")
    member_paths = {_physical_path(path) for path in group.file_list}
    catalog_paths = {source.physical_path for source in catalog.files}
    selected_units = sorted(
        (
            unit
            for unit in catalog.units
            if unit.physical_path in member_paths
        ),
        key=lambda unit: unit.file_path,
    )
    table_units = [unit for unit in selected_units if unit.kind == "table"]
    table_files = {unit.physical_path for unit in table_units}
    missing_member_count = len(member_paths - catalog_paths)

    # source_sets is the runtime provenance registry. Render a separate
    # compact representation for the LLM context.
    source_sets: list[dict[str, Any]] = []
    source_set_ids: dict[tuple[str, ...], str] = {}
    table_source_set_id = _register_source_set(
        table_units,
        source_sets,
        source_set_ids,
    )

    variants, variant_by_unit = _schema_variants(table_units)
    units_by_variant: dict[str, list[SourceRecord]] = {}
    for unit in table_units:
        variant_id = variant_by_unit[unit.file_path]
        units_by_variant.setdefault(variant_id, []).append(unit)
    for variant in variants:
        variant["source_set_id"] = _register_source_set(
            units_by_variant[variant["variant_id"]],
            source_sets,
            source_set_ids,
        )

    schemas_complete = (
        not missing_member_count
        and bool(table_units)
        and all(_schema_status(unit) == "complete" for unit in table_units)
    )
    if not table_units:
        homogeneity = "not_applicable"
    elif not schemas_complete:
        homogeneity = "undetermined"
    elif len(variants) == 1:
        homogeneity = "homogeneous"
    else:
        homogeneity = "heterogeneous"

    entries_by_column: dict[
        str, list[tuple[SourceRecord, SourceColumn]]
    ] = {}
    first_seen: dict[str, int] = {}
    for unit in table_units:
        for column in unit.columns:
            key = _column_key(column.name)
            if key not in first_seen:
                first_seen[key] = len(first_seen)
            entries_by_column.setdefault(key, []).append((unit, column))

    need_texts = [needs] if isinstance(needs, str) else list(needs)
    context = "\n".join([query, *need_texts])
    context_tokens = _tokens(context)
    relevance = {
        key: _column_relevance(
            _display_name([column for _unit, column in entries]),
            context,
            context_tokens,
        )
        for key, entries in entries_by_column.items()
    }
    ranked_keys = sorted(
        entries_by_column,
        key=lambda key: (-relevance[key], first_seen[key], key),
    )

    all_schema_complete = not missing_member_count and bool(table_units) and all(
        _schema_status(unit) == "complete" for unit in table_units
    )
    columns: list[dict[str, Any]] = []
    for rank, key in enumerate(ranked_keys, 1):
        entries = entries_by_column[key]
        source_columns = [column for _unit, column in entries]
        unit_paths = {unit.file_path for unit, _column in entries}
        file_paths = {unit.physical_path for unit, _column in entries}
        dtype_counts = Counter(column.dtype for column in source_columns)
        item: dict[str, Any] = {
            "rank": rank,
            "name": _display_name(source_columns),
            "observed_names": sorted({
                column.name for column in source_columns
            }, key=lambda name: (name.casefold(), name)),
            "relevance_score": relevance[key],
            "coverage": {
                "status": "complete" if all_schema_complete else "sampled",
                "n_files": len(file_paths),
                "n_table_units": len(unit_paths),
                "of_table_units": len(table_units),
            },
            "observed_dtypes": [
                {"dtype": dtype, "n_table_units": count}
                for dtype, count in sorted(
                    dtype_counts.items(),
                    key=lambda pair: (-pair[1], pair[0]),
                )
            ],
            "source_set_id": _register_source_set(
                [unit for unit, _column in entries],
                source_sets,
                source_set_ids,
            ),
            "detailed": rank <= max_detailed_columns,
        }
        if item["detailed"]:
            item["statistics"] = _aggregate_statistics(
                entries,
                frequent_value_limit=frequent_value_limit,
            )
        columns.append(item)

    raw_evidence = acquire_table_evidence(
        raw_evidence_context if raw_evidence_context is not None else context,
        table_units,
        catalog,
        variant_by_unit,
        max_selected_units=max_raw_table_units,
        max_scan_rows=max_raw_scan_rows,
        max_evidence_items=max_raw_evidence_items,
        max_evidence_chars=max_raw_evidence_chars,
    )

    return {
        "group_id": group.group_id,
        "method": "source_card_plus_lazy_raw_witness",
        "n_files": group.n_files,
        "catalog_file_count": len(member_paths & catalog_paths),
        "missing_member_count": missing_member_count,
        "n_table_files": len(table_files),
        "n_table_units": len(table_units),
        "n_non_table_units": len(selected_units) - len(table_units),
        "table_source_set_id": table_source_set_id,
        "source_sets": source_sets,
        "schema_status": "complete" if schemas_complete else "sampled",
        "observed_schema_variant_count": len(variants),
        "table_homogeneity": homogeneity,
        "schema_variants": variants,
        "columns": columns,
        "preview_rows": _representative_previews(
            table_units,
            variant_by_unit,
            ranked_keys,
            max_rows=max_preview_rows,
            max_columns=max_preview_columns,
        ),
        **raw_evidence,
    }
