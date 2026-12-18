"""Public entry point: load_one_source — drive a single file through the
deterministic load pipeline + sanity / repair / quality stages.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from .naming import make_table_name
from .sanity import (
    _split_sheet_ref,
    _drop_table_silent,
    _table_shape_looks_suspicious,
)
from .duckdb_load import _try_load_into_duckdb, try_create_lazy_delimited_view
from ...source_record import lookup_source_record, physical_path_for_record
from ...archive_members import member_source_path
from .header_repair import (
    _repair_bad_header,
    _try_zero_header_delimited,
    _try_zero_header_xlsx,
)
from .quality import (
    _describe_table,
    _strip_footer,
    _normalize_unicode_text,
    _analyze_data_quality,
)


def _resolve_excel_sheet_name(
    abs_path: str,
    requested_sheet: str | None,
) -> str | None:
    if requested_sheet is None:
        return None
    try:
        with pd.ExcelFile(abs_path) as workbook:
            sheet_names = workbook.sheet_names
    except Exception:
        return requested_sheet
    if requested_sheet in sheet_names:
        return requested_sheet
    matches = [
        sheet_name
        for sheet_name in sheet_names
        if sheet_name.strip() == requested_sheet.strip()
    ]
    return matches[0] if len(matches) == 1 else requested_sheet


def _lookup_scan_source_record(
    summary_map: dict,
    file_path: str,
    dataset_dir: str,
) -> object | None:
    """Resolve a Scan source while strictly supporting public unit IDs for single-sheet Excel files."""

    record = lookup_source_record(summary_map, file_path, dataset_dir)
    if record is not None:
        return record

    base, separator, fragment = str(file_path).partition("#")
    if not separator or not fragment.startswith("sheet:"):
        return None
    requested_sheet = fragment.removeprefix("sheet:")
    record = lookup_source_record(summary_map, base, dataset_dir)
    locator = getattr(record, "locator", None)
    if (
        requested_sheet
        and isinstance(locator, dict)
        and locator.get("type") == "excel_sheet"
        and str(locator.get("sheet") or "") == requested_sheet
    ):
        return record
    return None


def _should_use_lazy_delimited_view(src: object | None, locator: dict) -> bool:
    """Allow only large, structurally validated single-table delimited files onto the lazy path."""

    if src is None or locator.get("type") != "delimited_text":
        return False
    if locator.get("record_layout") != "one_record_per_line":
        return False
    if locator.get("header_row") != 1:
        return False
    start = locator.get("start")
    if locator.get("end") is not None or start not in (None, 1):
        return False
    hints = " ".join(getattr(src, "parsing_hints", ()) or ()).casefold()
    if any(marker in hints for marker in (
        "header detection is uncertain",
        "footer",
        "multiline",
        "section",
    )):
        return False
    min_bytes = int(os.environ.get(
        "RADAR_LAZY_SOURCE_MIN_BYTES", str(256 * 1024 * 1024),
    ))
    min_rows = int(os.environ.get("RADAR_LAZY_SOURCE_MIN_ROWS", "1000000"))
    size_bytes = int(getattr(src, "size_bytes", 0) or 0)
    row_count = int(getattr(src, "n_rows", 0) or 0)
    return size_bytes >= min_bytes or row_count >= min_rows


def _describe_lazy_source(table_name: str, conn) -> dict:
    """Strictly read a view's schema, head sample, and actual complete row count."""

    columns_info = [
        (row[0], row[1])
        for row in conn.execute(
            f'DESCRIBE SELECT * FROM "{table_name}"'
        ).fetchall()
    ]
    column_names = [column for column, _ in columns_info]
    rows = conn.execute(f'SELECT * FROM "{table_name}" LIMIT 3').fetchall()
    row_count = conn.execute(
        f'SELECT COUNT(*) FROM "{table_name}"'
    ).fetchall()[0][0]
    return {
        "columns_info": columns_info,
        "sample_rows": [dict(zip(column_names, row)) for row in rows],
        "row_count": row_count,
    }



def load_one_source(
    file_path: str,
    conn,
    summary_map: dict,
    dataset_dir: str,
    existing_tables: dict | None = None,
    *, table_name: str | None = None,
) -> dict | None:
    """Load a single file into DuckDB. Returns table info dict or None on failure.

    The returned dict has keys:
        table_name, path, columns_info, sample_rows, row_count,
        issues, load_method
    """
    requested_path = file_path
    logical_path = (
        file_path if os.path.isabs(file_path)
        else os.path.join(dataset_dir, file_path)
    )
    src = _lookup_scan_source_record(summary_map, file_path, dataset_dir)
    if getattr(src, "kind", None) == "source" and src.file_type == "zip":
        tables = [
            unit for unit in summary_map.values()
            if unit.physical_path == src.physical_path and unit.kind == "table"
            and "archive_member" in unit.locator
        ]
        if len(tables) > 1 or src.units_truncated:
            return None
        if tables:
            src = tables[0]
    locator = dict(src.locator) if src else {}
    column_names = tuple(column.name for column in src.columns) if src else ()
    if src is not None:
        file_path = physical_path_for_record(src, dataset_dir)
        if ("archive_member" not in locator and locator.get("type") == "excel_sheet"
                and locator.get("sheet") is not None):
            file_path = f"{file_path}#{locator['sheet']}"

    if os.path.isabs(file_path):
        abs_path = file_path
    else:
        abs_path = os.path.join(dataset_dir, file_path)
    abs_path_fs, sheet_ref = _split_sheet_ref(abs_path)
    if not os.path.exists(abs_path_fs):
        return None
    resolved_sheet = _resolve_excel_sheet_name(abs_path_fs, sheet_ref)
    if resolved_sheet != sheet_ref:
        abs_path = f"{abs_path_fs}#{resolved_sheet}"

    # Build table name (collision-safe). Use the fragment-qualified path so
    # distinct sheets of the same workbook get distinct table names.
    existing_names = set(existing_tables.keys()) if existing_tables else None
    table_name = table_name or make_table_name(logical_path, dataset_dir, existing_names)

    if "archive_member" in locator:
        if src.kind != "table":
            return None
        try:
            with member_source_path(Path(abs_path_fs), locator) as member:
                result = _load_resolved_source(
                    str(member), str(member), src, locator, column_names, table_name, requested_path, conn,
                )
        except (OSError, ValueError, KeyError, RuntimeError, BadZipFile):
            return None
        if result:
            result["path"] = abs_path_fs
            result["load_method"] = "zip:" + result["load_method"]
        return result
    return _load_resolved_source(
        abs_path, abs_path_fs, src, locator, column_names, table_name, requested_path, conn,
    )


def _load_resolved_source(
    abs_path, abs_path_fs, src, locator, column_names, table_name, requested_path, conn,
):
    hints = src.parsing_hints if src else []
    description = src.description if src else ""

    is_lazy = "archive_member" not in locator and _should_use_lazy_delimited_view(src, locator)
    load_method = ""
    lazy_info: dict | None = None
    if is_lazy:
        load_method = try_create_lazy_delimited_view(
            abs_path_fs, table_name, locator, conn,
        )
        if load_method:
            try:
                lazy_info = _describe_lazy_source(table_name, conn)
            except Exception:
                for relation in (table_name, f"__lazy_raw_{table_name}"):
                    try:
                        conn.execute(f'DROP VIEW IF EXISTS "{relation}"')
                    except Exception:
                        pass
                load_method = ""
    if not load_method:
        is_lazy = False
        load_method = _try_load_into_duckdb(
            abs_path, table_name, hints, conn,
            locator=locator, column_names=column_names,
        )
    if not load_method:
        return None

    if is_lazy and lazy_info is not None:
        return {
            "table_name": table_name,
            "path": abs_path,
            "logical_path": requested_path,
            "columns_info": lazy_info["columns_info"],
            "sample_rows": lazy_info["sample_rows"],
            "row_count": lazy_info["row_count"],
            "issues": [],
            "load_method": load_method,
            "data_quality": {},
            "description": description,
            "is_lazy": True,
        }

    try:
        info = _describe_table(table_name, conn)
        columns_info = info["columns_info"]
        sample_rows = info["sample_rows"]
        row_count = info["row_count"]
        issues: list[str] = []
        typed_relation = load_method in {
            "read_parquet", "sqlite_relation", "statistical_table", "feather_file", "xml_records",
        }

        zero_header_delimited = _try_zero_header_delimited(
            abs_path, table_name, columns_info, hints, locator, conn,
        )
        if zero_header_delimited:
            issues.append("zero_header_delimited")
            load_method = f"{load_method}+zero_header_delimited"
            refreshed = _describe_table(table_name, conn)
            columns_info = refreshed["columns_info"]
            sample_rows = refreshed["sample_rows"]
            row_count = refreshed["row_count"]

        n_default = sum(
            1 for c, _ in columns_info
            if re.match(r'^column\d+$', c, re.IGNORECASE)
            or c.startswith("Unnamed:")
        )
        bad_header = False
        if not zero_header_delimited:
            for col_name, _ in columns_info:
                if re.match(r'^\d[\d,.\s]*$', col_name) or '\n' in col_name:
                    bad_header = True
                    break
            if not bad_header and len(columns_info) > 1 and n_default >= len(columns_info) - 1:
                bad_header = True

        if bad_header and not typed_relation:
            columns_info, repaired, issue_tag = _repair_bad_header(
                abs_path, table_name, load_method, columns_info, n_default, conn,
            )
            issues.append(issue_tag)
            if repaired:
                refreshed = _describe_table(table_name, conn)
                columns_info = refreshed["columns_info"]
                sample_rows = refreshed["sample_rows"]
                row_count = refreshed["row_count"]
        elif (
            load_method.startswith("pd.read_excel")
            and len(columns_info) == 1
            and _try_zero_header_xlsx(abs_path, table_name, columns_info, conn)
        ):
            issues.append("zero_header_xlsx")
            refreshed = _describe_table(table_name, conn)
            columns_info = refreshed["columns_info"]
            sample_rows = refreshed["sample_rows"]
            row_count = refreshed["row_count"]

        if "zero_header_delimited" not in issues \
                and "multi_row_header" not in (load_method + " ".join(issues)) \
                and not str(load_method).startswith("llm_rescue") \
                and not typed_relation \
                and not str(load_method).startswith("zip:"):
            sus, sus_reason = _table_shape_looks_suspicious(table_name, conn)
            if sus and locator:
                issues.append(f"{sus_reason}; kept deterministic Source Card locator")
                sus = False
            if sus:
                issues.append(sus_reason)
                _drop_table_silent(table_name, conn)
                try:
                    from ..llm_rescue import llm_rescue_load
                    rescue_log = [
                        f"original load_method={load_method}",
                        sus_reason,
                    ]
                    rescue_method = llm_rescue_load(
                        abs_path, table_name, rescue_log, conn,
                    )
                except Exception:
                    rescue_method = ""
                if rescue_method:
                    load_method = f"{load_method}+{rescue_method}_shape_rescue"
                    refreshed = _describe_table(table_name, conn)
                    columns_info = refreshed["columns_info"]
                    sample_rows = refreshed["sample_rows"]
                    row_count = refreshed["row_count"]
                    issues.append("shape_rescued_by_llm")
                else:
                    # Rescue also failed -> re-run deterministic load to
                    # restore the dropped table; don't throw out data just
                    # because the shape looked suspicious.
                    _drop_table_silent(table_name, conn)
                    fallback_method = _try_load_into_duckdb(
                        abs_path, table_name, hints, conn,
                        locator=locator, column_names=column_names,
                    )
                    if fallback_method:
                        refreshed = _describe_table(table_name, conn)
                        columns_info = refreshed["columns_info"]
                        sample_rows = refreshed["sample_rows"]
                        row_count = refreshed["row_count"]
                        load_method = f"{load_method}+shape_rescue_failed_kept_original"
                    issues.append("shape_rescue_failed")

        if row_count == 0:
            issues.append("empty_table")

        file_ext = os.path.splitext(abs_path)[1].lower()
        if row_count > 3 and file_ext == ".csv":
            source_columns = tuple(getattr(src, "columns", ()))
            row_count, footer_issue = _strip_footer(
                table_name, row_count, conn, source_columns,
            )
            if footer_issue:
                issues.append(footer_issue)
                refreshed = _describe_table(table_name, conn)
                sample_rows = refreshed["sample_rows"]

        if not typed_relation:
            _normalize_unicode_text(conn, table_name, columns_info)
        refreshed = _describe_table(table_name, conn)
        sample_rows = refreshed["sample_rows"]

        data_quality = _analyze_data_quality(conn, table_name, columns_info, row_count)

        return {
            "table_name": table_name,
            "path": abs_path,
            "logical_path": requested_path,
            "columns_info": columns_info,
            "sample_rows": sample_rows,
            "row_count": row_count,
            "issues": issues,
            "load_method": load_method,
            "data_quality": data_quality,
            "description": description,
        }
    except Exception as e:
        return {
            "table_name": table_name,
            "path": abs_path,
            "columns_info": [],
            "sample_rows": [],
            "row_count": -1,
            "issues": [f"describe_error:{e}"],
            "load_method": load_method,
        }
