"""Whitelist projection from internal profiler results to public Source Card JSON."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote
from typing import Any

from .core import _shorten


def _public_identifier(text: str, fallback: str) -> str:
    """Generate a readable, stable public ID without exposing the internal hash."""

    identifier = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE).strip("_").casefold()
    return _shorten(identifier, 80) or fallback


def _public_locator(locator: Any) -> dict[str, Any]:
    """Keep only fields that are safe to expose and sufficient to relocate the unit."""

    if not isinstance(locator, dict):
        return {}
    locator_type = str(locator.get("type") or "")
    fields_by_type = {
        "line_range": ("type", "start", "end"),
        "page_range": ("type", "start", "end"),
        "paragraph_range": ("type", "start", "end"),
        "excel_row_range": ("type", "sheet", "start", "end"),
        "delimited_text": (
            "type", "delimiter", "header_row", "record_layout",
        ),
        "delimited_section": (
            "type", "delimiter", "start", "end", "header_row",
        ),
        "excel_sheet": ("type", "sheet", "header_row"),
        "html_table": ("type", "table_index", "xpath"),
        "docx_table": ("type", "table_index"),
        "parquet_file": ("type",),
        "sqlite_relation": ("type", "relation", "object_type"),
        "scientific_reader": ("type", "reader"),
        "scientific_text_records": (
            "type", "delimiter", "comment_prefix", "header_row",
        ),
        "html_section": ("type", "start_xpath", "end_before_xpath"),
        "json_pointer": ("type", "pointer"),
    }
    fields = fields_by_type.get(locator_type)
    if fields is None:
        return {"type": locator_type} if locator_type else {}
    return {field: locator.get(field) for field in fields}


def _public_table_locator(unit: dict[str, Any]) -> dict[str, Any]:
    """Collect a unit's machine-executable parsing coordinates in its locator."""

    locator = _public_locator(unit.get("locator"))
    profile = unit.get("profile") if isinstance(unit.get("profile"), dict) else {}
    header_rows = profile.get("header_rows")
    if isinstance(header_rows, list) and header_rows:
        locator["header_rows"] = [
            int(value)
            for value in header_rows
            if isinstance(value, int) and not isinstance(value, bool)
        ]
    encoding = profile.get("text_encoding")
    if encoding:
        locator["encoding"] = str(encoding)
    return locator



def _public_unit_name(unit: dict[str, Any]) -> str:
    locator = unit.get("locator") if isinstance(unit.get("locator"), dict) else {}
    locator_type = locator.get("type")
    kind = str(unit.get("kind") or "opaque")
    if locator_type == "sqlite_relation":
        return locator["relation"]
    if locator_type == "excel_sheet":
        return _shorten(str(locator.get("sheet") or unit.get("name") or "main"), 256)
    if locator_type in {"html_table", "docx_table"}:
        return f"table_{locator.get('table_index', 1)}"
    if locator_type == "json_pointer" and kind == "table":
        pointer = str(locator.get("pointer") or "")
        return pointer.rsplit("/", 1)[-1] or "main"
    if locator_type == "delimited_section":
        return _shorten(str(unit.get("name") or "section"), 256)
    if kind == "table":
        return "main"
    return _shorten(str(unit.get("name") or "main"), 256)


def _public_unit_id(
    unit: dict[str, Any],
    source_path: str,
    index: int,
) -> str:
    locator = unit.get("locator") if isinstance(unit.get("locator"), dict) else {}
    locator_type = locator.get("type")
    kind = str(unit.get("kind") or "opaque")
    if locator_type == "sqlite_relation":
        return "sqlite:" + quote(locator["relation"], safe="")
    if locator_type == "excel_sheet":
        return f"sheet:{locator.get('sheet') or index}"
    if locator_type in {"html_table", "docx_table"}:
        return f"table:{locator.get('table_index', index)}"
    if locator_type == "json_pointer" and kind == "table":
        pointer = str(locator.get("pointer") or "").strip("/")
        return f"json:{pointer.replace('/', ':')}" if pointer else "main"
    if locator_type == "delimited_section":
        return f"section:{locator.get('start', index)}-{locator.get('end', index)}"
    if kind == "document":
        stem = Path(str(unit.get("name") or source_path)).stem
        return _public_identifier(stem, "document")
    if kind == "table":
        return "main"
    if kind in {"image", "audio", "video"}:
        return kind
    return "main"


def _public_table_profile(profile: Any) -> dict[str, Any]:
    raw = profile if isinstance(profile, dict) else {}
    columns: list[dict[str, Any]] = []
    for column in raw.get("columns", []):
        if not isinstance(column, dict):
            continue
        raw_stats = column.get("sample_stats")
        raw_stats = raw_stats if isinstance(raw_stats, dict) else {}
        sample_stats: dict[str, Any] = {
            "null_count": raw_stats.get("null_count", 0),
            "distinct_count": raw_stats.get("distinct_count", 0),
            "min": raw_stats.get("min"),
            "max": raw_stats.get("max"),
            "frequent_values": [
                {"value": item.get("value"), "count": item.get("count")}
                for item in raw_stats.get("frequent_values", [])
                if isinstance(item, dict)
            ],
        }
        raw_container = raw_stats.get("container")
        if isinstance(raw_container, dict):
            sample_stats["container"] = {
                "empty_count": raw_container.get("empty_count", 0),
                "length_min": raw_container.get("length_min"),
                "length_max": raw_container.get("length_max"),
                "length_frequent_values": [
                    {"value": item.get("value"), "count": item.get("count")}
                    for item in raw_container.get("length_frequent_values", [])
                    if isinstance(item, dict)
                ],
                "element_distinct_count": raw_container.get(
                    "element_distinct_count"
                ),
                "frequent_elements": [
                    {
                        "value": item.get("value"),
                        "container_count": item.get("container_count"),
                        "occurrence_count": item.get("occurrence_count"),
                    }
                    for item in raw_container.get("frequent_elements", [])
                    if isinstance(item, dict)
                ],
                "profiled_element_count": raw_container.get(
                    "profiled_element_count", 0
                ),
                "truncated_container_count": raw_container.get(
                    "truncated_container_count", 0
                ),
            }
        columns.append({
            "name": str(column.get("name") or ""),
            "dtype": str(column.get("dtype") or "UNKNOWN"),
            "sample_stats": sample_stats,
        })
    preview_rows = [
        dict(row)
        for row in raw.get("preview_rows", [])
        if isinstance(row, dict)
    ]
    result = {
        "row_count": raw.get("row_count"),
        "profiled_rows": raw.get("profiled_rows", 0),
        "column_count": raw.get("column_count", len(columns)),
        "profiled_columns": raw.get("profiled_columns", len(columns)),
        "columns": columns,
        "preview_rows": preview_rows,
    }
    ordering = [
        {
            key: item.get(key)
            for key in (
                "column", "column_index", "value_type", "direction",
                "min", "max", "scope", "record_layout",
            )
        }
        for item in raw.get("ordering", [])
        if isinstance(item, dict)
    ]
    if ordering:
        result["ordering"] = ordering
    return result


def _table_summary(
    unit: dict[str, Any],
    name: str,
    source_path: str,
) -> str:
    profile = unit.get("profile") if isinstance(unit.get("profile"), dict) else {}
    row_count = profile.get("row_count")
    profiled_rows = profile.get("profiled_rows", 0)
    label = Path(source_path).name if name == "main" else name
    size = (
        f"table; {profiled_rows} rows profiled"
        if row_count is None
        else f"{row_count} rows"
    )
    column_names = [
        str(column.get("name"))
        for column in profile.get("columns", [])[:8]
        if isinstance(column, dict) and column.get("name")
    ]
    suffix = f"; columns: {', '.join(column_names)}" if column_names else ""
    return _shorten(f"{label} ({size}){suffix}", 400)


def _table_parsing_hints(unit: dict[str, Any], format_name: str) -> list[str]:
    locator = unit.get("locator") if isinstance(unit.get("locator"), dict) else {}
    profile = unit.get("profile") if isinstance(unit.get("profile"), dict) else {}
    diagnostics = unit.get("diagnostics") if isinstance(unit.get("diagnostics"), list) else []
    by_code = {
        str(item.get("code")): str(item.get("message") or "")
        for item in diagnostics
        if isinstance(item, dict) and item.get("code")
    }
    codes = set(by_code)
    hints: list[str] = []
    header_row = locator.get("header_row")
    header_rows = profile.get("header_rows")
    if isinstance(header_rows, list) and len(header_rows) > 1:
        hints.append(f"Header spans physical rows {header_rows[0]}-{header_rows[-1]}.")
    elif isinstance(header_row, int) and header_row > 1:
        hints.append(f"Header is on physical row {header_row}.")
    elif header_row is None and (
        locator.get("type") in {
            "delimited_text", "delimited_section", "excel_sheet", "docx_table",
        }
        or "HEADER_ABSENT" in codes
    ):
        hints.append("No header was detected; generated column names are positional.")
    if "DELIMITED_MULTI_TABLE" in codes:
        hints.append(
            f"Logical table section on physical rows "
            f"{locator.get('start')}-{locator.get('end')}."
        )
    if "HEADER_AMBIGUOUS" in codes:
        hints.append("Header detection is uncertain; verify the candidate row before analysis.")
    if "TABLE_STRUCTURE_UNCERTAIN" in codes:
        hints.append("Table structure is unresolved; positional columns preserve the sampled raw rows.")
    if "RAGGED_ROWS" in codes:
        hints.append("Sampled rows have inconsistent widths.")
    if "FOOTER_CANDIDATE" in codes:
        hints.append("A trailing Source/Note marker was retained; verify the logical data boundary.")
    if "TABLE_PROFILE_TRUNCATED" in codes:
        hints.append(
            f"Only a bounded sample of {profile.get('profiled_rows', 0)} rows was profiled; "
            "the total row count is unknown."
        )
    if "ARRAY_PROFILE_SAMPLED" in codes:
        hints.append(f"Profiled {profile['profiled_rows']} of {profile['row_count']} array rows.")
    if {"DELIMITED_BYTE_LIMIT", "JSONL_BYTE_LIMIT"} & codes:
        hints.append("Only a bounded byte prefix of the source was inspected.")
    if {"COLUMN_PROFILE_TRUNCATED", "XLSX_COLUMN_LIMIT"} & codes:
        column_count = profile.get("column_count")
        profiled_columns = profile.get("profiled_columns", len(profile.get("columns", [])))
        if isinstance(column_count, int):
            hints.append(f"Only {profiled_columns} of {column_count} columns were profiled.")
        else:
            hints.append(f"Only the first {profiled_columns} columns were profiled; more columns exist.")
    if "XLSX_FORMULA_NOT_EVALUATED" in codes:
        hints.append(
            "Formula cells are shown as expressions and were not evaluated; cached values were ignored."
        )
    if "XLSX_LIMITED_SEMANTICS" in codes:
        hints.append(
            "Only built-in Excel date/time formats were decoded; custom display formats remain raw."
        )
    if "XLSX_SHARED_STRING_MISSING" in codes:
        hints.append("Some sampled Excel shared-string values could not be resolved.")
    if "JSONL_RECORD_ERRORS" in codes:
        count_match = re.match(r"(\d+)", by_code["JSONL_RECORD_ERRORS"])
        count_text = f"{count_match.group(1)} " if count_match else "Some "
        hints.append(f"{count_text}sampled JSONL lines were not JSON objects and were excluded.")

    missing_tokens = profile.get("suspected_missing_tokens")
    if isinstance(missing_tokens, dict) and missing_tokens:
        examples = [
            f"{column}: {', '.join(map(str, tokens))}"
            for column, tokens in list(missing_tokens.items())[:5]
            if isinstance(tokens, list)
        ]
        if examples:
            hints.append(
                "Possible missing-value tokens were preserved as text in numeric-like columns: "
                + "; ".join(examples)
                + "."
            )
    leading_zero_columns = profile.get("leading_zero_columns")
    if isinstance(leading_zero_columns, list) and leading_zero_columns:
        preview = ", ".join(map(str, leading_zero_columns[:8]))
        hints.append(f"Leading-zero numeric lexemes were preserved as text in: {preview}.")

    delimiter = locator.get("delimiter")
    expected = "\t" if format_name.startswith("tsv") else (
        "," if format_name.startswith("csv") else None
    )
    delimiter_names = {
        "\t": "tab", ",": "comma", ";": "semicolon", "|": "pipe",
        "whitespace": "whitespace",
    }
    if locator.get("type") == "scientific_reader":
        hints.append(
            f"Normalized with the format-aware {locator.get('reader')} reader."
        )
        if profile.get("netcdf_layout"):
            hints.append("NetCDF root variables and dimensions: " + "; ".join(profile["netcdf_layout"])
                         + ". Variables with fewer dimensions repeat across the remaining grid axes.")
    elif locator.get("type") == "scientific_text_records":
        hints.append("Lines beginning with # are metadata comments; data records are whitespace-delimited.")
    elif delimiter and delimiter != expected:
        hints.append(f"Parse as {delimiter_names.get(str(delimiter), str(delimiter))}-delimited text.")

    encoding = profile.get("text_encoding")
    if encoding and encoding != "utf-8":
        hints.append(f"Decode text as {encoding}.")
    return list(dict.fromkeys(hints))



def _public_array_collection_profile(profile: Any) -> dict[str, Any]:
    raw = profile if isinstance(profile, dict) else {}
    arrays = []
    for item in raw.get("arrays", []):
        if not isinstance(item, dict):
            continue
        shape = item.get("shape")
        arrays.append({
            "name": str(item.get("name") or ""),
            "shape": [
                int(size) for size in shape
                if isinstance(size, int) and not isinstance(size, bool)
            ] if isinstance(shape, list) else [],
            "dtype": str(item.get("dtype") or "UNKNOWN"),
        })
    return {
        "array_count": raw.get("array_count", len(arrays)),
        "arrays": arrays,
        "relational_mapping": str(
            raw.get("relational_mapping") or "unresolved"
        ),
    }


def _array_collection_summary(
    profile: dict[str, Any],
    name: str,
) -> str:
    descriptors = []
    for array in profile.get("arrays", [])[:8]:
        shape = array.get("shape") or []
        shape_text = "scalar" if not shape else "×".join(map(str, shape))
        descriptors.append(
            f"{array.get('name')}[{shape_text}] {array.get('dtype')}"
        )
    detail = f"; arrays: {', '.join(descriptors)}" if descriptors else ""
    return _shorten(
        f"{name}: {profile.get('array_count', 0)} arrays{detail}; "
        f"relational mapping {profile.get('relational_mapping', 'unresolved')}",
        400,
    )

def _public_document_profile(profile: Any) -> dict[str, Any]:
    raw = profile if isinstance(profile, dict) else {}
    title = str(raw.get("title") or "")
    preview = str(raw.get("preview") or "")
    outline: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for index, item in enumerate(raw.get("outline", []), start=1):
        if not isinstance(item, dict):
            continue
        item_title = str(item.get("title") or f"section {index}")
        base_id = _public_identifier(item_title, f"section_{index}")
        public_id = base_id
        suffix = 2
        while public_id in used_ids:
            public_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(public_id)
        public_item: dict[str, Any] = {
            "id": public_id,
            "title": item_title,
            "level": item.get("level", 1),
            "locator": _public_locator(item.get("locator")),
        }
        hint = str(item.get("hint") or "")
        if hint:
            public_item["hint"] = hint
        outline.append(public_item)
    return {
        "title": title,
        "preview": preview,
        "outline": outline,
        "referenced_paths": [str(path) for path in raw.get("referenced_paths", [])],
    }


def _document_summary(profile: dict[str, Any]) -> str:
    title = str(profile.get("title") or "Document")
    section_titles = [
        str(item.get("title"))
        for item in profile.get("outline", [])[:3]
        if isinstance(item, dict) and item.get("title") != title
    ]
    suffix = f"; sections: {', '.join(section_titles)}" if section_titles else ""
    return _shorten(f"{title}{suffix}", 400)


def _project_unit(
    unit: dict[str, Any],
    source_path: str,
    format_name: str,
    index: int,
) -> dict[str, Any]:
    kind = str(unit.get("kind") or "opaque")
    name = _public_unit_name(unit)
    diagnostic_codes = {
        str(item.get("code"))
        for item in unit.get("diagnostics", [])
        if isinstance(item, dict) and item.get("code")
    }
    if kind == "table":
        return {
            "id": _public_unit_id(unit, source_path, index),
            "kind": kind,
            "name": name,
            "locator": _public_table_locator(unit),
            "summary": _table_summary(unit, name, source_path),
            "parsing_hints": _table_parsing_hints(unit, format_name),
            "profile": _public_table_profile(unit.get("profile")),
        }
    if kind == "array_collection":
        profile = _public_array_collection_profile(unit.get("profile"))
        return {
            "id": _public_unit_id(unit, source_path, index),
            "kind": kind,
            "name": name,
            "locator": _public_locator(unit.get("locator")),
            "summary": _array_collection_summary(profile, name),
            "parsing_hints": [
                "Array shapes are structural metadata; no row alignment or "
                "cartesian-product relationship was inferred."
            ],
            "profile": profile,
        }
    if kind == "document":
        profile = _public_document_profile(unit.get("profile"))
        summary = _document_summary(profile)
        if "JSON_PARSE_ERROR" in diagnostic_codes:
            summary = f"{profile.get('title') or name}; JSON parsing failed, text preview only"
        elif "YAML_VALIDATION_ERROR" in diagnostic_codes:
            summary = f"{profile.get('title') or name}; YAML syntax could not be validated"
        elif "SCIENTIFIC_TEXT_VALIDATION_ERROR" in diagnostic_codes:
            summary = (
                f"{profile.get('title') or name}; self-described scientific table failed validation"
            )
        if {
            "TEXT_PROFILE_TRUNCATED", "OUTLINE_TRUNCATED", "JSON_SIZE_LIMIT",
            "SHEET_PROFILE_TRUNCATED",
        } & diagnostic_codes:
            summary = f"{summary}; bounded preview only"
        document = {
            "id": _public_unit_id(unit, source_path, index),
            "kind": kind,
            "name": name,
            "summary": _shorten(summary, 400),
            "profile": profile,
        }
        encoding = unit.get("profile", {}).get("text_encoding")
        if format_name in {"xml", "hdr"} and encoding and encoding.lower() != "utf-8":
            document["locator"] = {"type": "file", "encoding": encoding}
        return document

    failure_labels = {
        "XLSX_XML_PROFILE_ERROR": "XLSX parsing failed",
        "EXCEL_PROFILE_ERROR": "Excel parsing failed",
        "DELIMITED_READ_ERROR": "delimited text could not be read",
        "DELIMITED_PARSE_ERROR": "delimited text parsing failed",
        "JSONL_READ_ERROR": "JSONL could not be read",
        "PARQUET_PROFILE_ERROR": "Parquet metadata parsing failed",
        "PROFILE_ERROR": "profiling failed",
    }
    matched_failure = next(
        (failure_labels[code] for code in failure_labels if code in diagnostic_codes),
        None,
    )
    if matched_failure:
        summary = f"{name}: {matched_failure}"
    elif "FORMAT_UNSUPPORTED" in diagnostic_codes:
        summary = f"{name}: {format_name} source is not profiled"
    elif diagnostic_codes:
        summary = f"{name}: profiling unavailable"
    else:
        summary = f"{name}: {kind} source"
    return {
        "id": _public_unit_id(unit, source_path, index),
        "kind": kind,
        "name": name,
        "summary": summary,
        "parsing_hints": [],
        "profile": {},
    }


def _project_source_card(card: dict[str, Any]) -> dict[str, Any]:
    """Apply a strict whitelist projection; internal profiler fields are never written directly."""

    source_path = str(card.get("path") or "")
    format_name = str(card.get("format") or "binary")
    units: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for index, raw_unit in enumerate(card.get("units", []), start=1):
        if not isinstance(raw_unit, dict):
            continue
        unit = _project_unit(raw_unit, source_path, format_name, index)
        base_id = str(unit["id"])
        public_id = base_id
        suffix = 2
        while public_id in used_ids:
            public_id = f"{base_id}:{suffix}"
            suffix += 1
        unit["id"] = public_id
        used_ids.add(public_id)
        units.append(unit)
    return {
        "path": source_path,
        "format": format_name,
        "size_bytes": card.get("size_bytes"),
        "units": units,
    }

