
from __future__ import annotations

import io
import mimetypes
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

from ...catalog.source_card_contract import (
    ProfileBudget,
    _AUDIO_FORMATS,
    _IMAGE_FORMATS,
)
from .core import (
    _HEADER_SAMPLE_ROWS,
    _cell_text,
    _column_names_look_suspicious,
    _diagnostic,
    _fit_column_names,
    _header_inference_evidence,
    _opaque_unit,
    _records_from_rows,
    _section_id,
    _select_excel_header_band,
    _select_header_row,
    _shorten,
    _table_unit,
    _trailing_footer_marker,
    _trim_trailing_empty_cells,
    _unique_column_names,
    _unit_id,
)
from .text import (
    _NUMBERED_HEADING_RE,
    _document_unit_from_text,
    _extract_referenced_paths,
    _read_bounded_text,
)


# Parse only built-in date/time formats explicitly defined by OOXML. Custom
# number formats may contain locale markers, escapes, and conditional branches;
# the cheap profiler does not guess their meaning.
_XLSX_DATE_FORMAT_IDS = frozenset({
    14, 15, 16, 17, 27, 28, 29, 30, 31, 36, 50, 51, 52, 53, 54, 55, 56, 57, 58,
})
_XLSX_TIME_FORMAT_IDS = frozenset({18, 19, 20, 21, 45, 46, 47})
_XLSX_DATETIME_FORMAT_IDS = frozenset({22})


def _sheet_is_document(sheet_name: str, rows: Sequence[Sequence[Any]]) -> bool:
    non_empty = [[_cell_text(value) for value in row if _cell_text(value)] for row in rows]
    non_empty = [row for row in non_empty if row]
    if not non_empty:
        return False
    max_width = max(len(row) for row in non_empty)
    long_cells = [value for row in non_empty for value in row if len(value) >= 80]
    name_hint = bool(re.search(
        r"readme|instruction|notes?|metadata|description|contents?|legend",
        sheet_name,
        re.I,
    ))
    if max_width == 1 and name_hint:
        return True
    dense_two_column_ratio = (
        sum(len(row) == 2 for row in non_empty) / len(non_empty)
        if non_empty else 0.0
    )
    if name_hint and max_width <= 2 and dense_two_column_ratio < 0.6:
        return True
    return max_width <= 2 and len(long_cells) >= max(1, len(non_empty) // 3)


def _excel_document_unit(
    path: Path,
    dataset_root: Path,
    sheet_name: str,
    rows: Sequence[Sequence[Any]],
    complete: bool,
    budget: ProfileBudget,
    row_numbers: Sequence[int] | None = None,
) -> dict[str, Any]:
    text_lines = [" | ".join(_cell_text(value) for value in row if _cell_text(value)) for row in rows]
    text_lines = [line for line in text_lines if line]
    text = "\n".join(text_lines)
    outline: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows[: budget.max_outline_items], start=1):
        physical_row = row_numbers[row_index - 1] if row_numbers else row_index
        values = [_cell_text(value) for value in row if _cell_text(value)]
        if not values:
            continue
        title = _shorten(values[0], 120)
        locator = {
            "type": "excel_row_range",
            "sheet": sheet_name,
            "start": physical_row,
            "end": physical_row,
        }
        item: dict[str, Any] = {
            "id": _section_id(locator, title),
            "level": 1,
            "title": title,
            "locator": locator,
        }
        if len(values) > 1:
            item["hint"] = _shorten(" | ".join(values[1:]), 180)
        outline.append(item)
    locator = {"type": "excel_sheet", "sheet": sheet_name}
    diagnostics: list[dict[str, str]] = []
    if not complete:
        diagnostics.append(_diagnostic(
            "SHEET_PROFILE_TRUNCATED",
            f"Only the first {len(rows)} worksheet rows were inspected",
        ))
    unit = {
        "id": _unit_id("document", locator),
        "kind": "document",
        "name": sheet_name,
        "locator": locator,
        "status": "partial" if diagnostics else "ok",
        "profile": {
            "title": sheet_name,
            "text_status": "native" if complete else "partial",
            "profiled_rows": len(rows),
            "outline": outline,
            "preview": _shorten(text, 400),
            "referenced_paths": _extract_referenced_paths(text, path, dataset_root),
        },
    }
    if diagnostics:
        unit["diagnostics"] = diagnostics
    return unit


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xlsx_column_index(reference: str, fallback: int) -> int:
    match = re.match(r"([A-Z]+)", reference.upper())
    if not match:
        return fallback
    value = 0
    for char in match.group(1):
        value = value * 26 + ord(char) - ord("A") + 1
    return value - 1


def _xlsx_sheet_entries(archive: Any) -> list[tuple[str, str]]:
    import posixpath
    import xml.etree.ElementTree as ET

    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {
        relation.attrib.get("Id", ""): relation.attrib.get("Target", "")
        for relation in relationships
        if _xml_local_name(relation.tag) == "Relationship"
    }
    result: list[tuple[str, str]] = []
    relationship_key = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    for sheet in workbook.iter():
        if _xml_local_name(sheet.tag) != "sheet":
            continue
        name = str(sheet.attrib.get("name") or f"sheet_{len(result) + 1}")
        target = targets.get(sheet.attrib.get(relationship_key, ""), "")
        if not target:
            continue
        normalized = target.lstrip("/")
        if not normalized.startswith("xl/"):
            normalized = posixpath.normpath(posixpath.join("xl", normalized))
        result.append((name, normalized))
    return result


def _xlsx_style_kinds_and_epoch(archive: Any) -> tuple[dict[int, str], bool]:
    import xml.etree.ElementTree as ET

    style_kinds: dict[int, str] = {}
    try:
        styles = ET.fromstring(archive.read("xl/styles.xml"))
        cell_xfs = next(
            element for element in styles.iter()
            if _xml_local_name(element.tag) == "cellXfs"
        )
        for index, style in enumerate(cell_xfs):
            num_fmt_id = int(style.attrib.get("numFmtId", "0"))
            if num_fmt_id in _XLSX_DATE_FORMAT_IDS:
                style_kinds[index] = "date"
            elif num_fmt_id in _XLSX_TIME_FORMAT_IDS:
                style_kinds[index] = "time"
            elif num_fmt_id in _XLSX_DATETIME_FORMAT_IDS:
                style_kinds[index] = "datetime"
    except (KeyError, StopIteration, ValueError, ET.ParseError):
        style_kinds = {}

    date_1904 = False
    try:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        properties = next(
            (
                element for element in workbook.iter()
                if _xml_local_name(element.tag) == "workbookPr"
            ),
            None,
        )
        if properties is not None:
            date_1904 = str(properties.attrib.get("date1904", "0")).casefold() in {
                "1", "true",
            }
    except (KeyError, ET.ParseError):
        pass
    return style_kinds, date_1904


def _xlsx_serial_value(value: int | float, kind: str, date_1904: bool) -> Any:
    # 1900-02-29 is Excel's compatibility-only fake date; preserve the raw
    # value for this case instead of fabricating a date.
    if not date_1904 and float(value) == 60:
        return value
    epoch = datetime(1904, 1, 1) if date_1904 else datetime(1899, 12, 30)
    try:
        converted = epoch + timedelta(days=float(value))
    except (OverflowError, ValueError):
        return value
    if kind == "date":
        return converted.date()
    if kind == "time":
        return converted.time().isoformat()
    return converted


def _xlsx_merged_ranges(
    archive: Any,
    member: str,
    max_bytes: int,
) -> list[tuple[int, int, int, int]]:
    """Read authoritative merge metadata only while worksheet XML remains within the cheap budget."""

    import xml.etree.ElementTree as ET

    try:
        if archive.getinfo(member).file_size > max_bytes:
            return []
        root = ET.fromstring(archive.read(member))
    except (KeyError, ET.ParseError):
        return []
    result: list[tuple[int, int, int, int]] = []
    for element in root.iter():
        if _xml_local_name(element.tag) != "mergeCell":
            continue
        reference = str(element.attrib.get("ref") or "")
        match = re.fullmatch(r"([A-Z]+)(\d+):([A-Z]+)(\d+)", reference, re.I)
        if not match:
            continue
        result.append((
            int(match.group(2)),
            _xlsx_column_index(match.group(1), 0),
            int(match.group(4)),
            _xlsx_column_index(match.group(3), 0),
        ))
    return result


def _xlsx_raw_cell(
    cell: Any,
    fallback_column: int,
    style_kinds: dict[int, str],
    date_1904: bool,
) -> tuple[int, Any]:
    reference = str(cell.attrib.get("r") or "")
    column_index = _xlsx_column_index(reference, fallback_column)
    cell_type = str(cell.attrib.get("t") or "")
    formula_node = next(
        (node for node in cell if _xml_local_name(node.tag) == "f"),
        None,
    )
    if formula_node is not None:
        expression = formula_node.text or "<shared formula>"
        return column_index, f"={expression}"
    if cell_type == "inlineStr":
        value = "".join(
            node.text or ""
            for node in cell.iter()
            if _xml_local_name(node.tag) == "t"
        )
        return column_index, value
    value_node = next(
        (node for node in cell if _xml_local_name(node.tag) == "v"),
        None,
    )
    raw_value = value_node.text if value_node is not None else None
    if raw_value is None:
        return column_index, None
    if cell_type == "s":
        try:
            return column_index, ("__shared_string__", int(raw_value))
        except ValueError:
            return column_index, raw_value
    if cell_type in {"str", "e"}:
        return column_index, raw_value
    if cell_type == "b":
        return column_index, raw_value == "1"
    parsed: Any
    if re.fullmatch(r"[+-]?\d+", raw_value):
        try:
            parsed = int(raw_value)
        except ValueError:
            parsed = raw_value
    else:
        try:
            parsed = float(raw_value)
        except ValueError:
            parsed = raw_value
    try:
        style_index = int(cell.attrib.get("s", "0"))
    except ValueError:
        style_index = 0
    if isinstance(parsed, (int, float)) and style_index in style_kinds:
        parsed = _xlsx_serial_value(parsed, style_kinds[style_index], date_1904)
    return column_index, parsed


def _xlsx_sample_sheet(
    archive: Any,
    member: str,
    max_rows: int,
    max_columns: int,
    style_kinds: dict[int, str],
    date_1904: bool,
) -> tuple[list[list[Any]], list[int], bool, set[int], bool]:
    import xml.etree.ElementTree as ET

    rows: list[list[Any]] = []
    row_numbers: list[int] = []
    shared_ids: set[int] = set()
    complete = True
    columns_truncated = False
    with archive.open(member) as handle:
        for _, element in ET.iterparse(handle, events=("end",)):
            if _xml_local_name(element.tag) != "row":
                continue
            cells: list[Any] = []
            for fallback_column, cell in enumerate(element):
                if _xml_local_name(cell.tag) != "c":
                    continue
                column_index, value = _xlsx_raw_cell(
                    cell, fallback_column, style_kinds, date_1904
                )
                if column_index >= max_columns:
                    columns_truncated = columns_truncated or bool(_cell_text(value))
                    continue
                if column_index >= len(cells):
                    cells.extend([None] * (column_index + 1 - len(cells)))
                cells[column_index] = value
                if isinstance(value, tuple) and value[:1] == ("__shared_string__",):
                    shared_ids.add(int(value[1]))
            if any(value is not None for value in cells):
                if len(rows) >= max_rows:
                    complete = False
                    element.clear()
                    break
                try:
                    row_number = int(element.attrib.get("r", len(row_numbers) + 1))
                except ValueError:
                    row_number = row_numbers[-1] + 1 if row_numbers else 1
                rows.append(cells)
                row_numbers.append(row_number)
            element.clear()
    return rows, row_numbers, complete, shared_ids, columns_truncated


def _xlsx_rich_text(element: Any) -> str:
    parts: list[str] = []
    for child in element:
        child_name = _xml_local_name(child.tag)
        if child_name == "t":
            parts.append(child.text or "")
        elif child_name == "r":
            parts.extend(
                node.text or ""
                for node in child
                if _xml_local_name(node.tag) == "t"
            )
    return "".join(parts)


def _xlsx_selected_shared_strings(archive: Any, wanted: set[int]) -> dict[int, str]:
    import xml.etree.ElementTree as ET

    if not wanted or "xl/sharedStrings.xml" not in archive.namelist():
        return {}
    result: dict[int, str] = {}
    current_index = 0
    with archive.open("xl/sharedStrings.xml") as handle:
        for _, element in ET.iterparse(handle, events=("end",)):
            if _xml_local_name(element.tag) != "si":
                continue
            if current_index in wanted:
                result[current_index] = _xlsx_rich_text(element)
            current_index += 1
            element.clear()
            if len(result) == len(wanted):
                break
    return result


def _resolve_xlsx_rows(
    rows: Sequence[Sequence[Any]],
    shared_strings: dict[int, str],
) -> tuple[list[list[Any]], int]:
    result: list[list[Any]] = []
    unresolved = 0
    for row in rows:
        resolved_row: list[Any] = []
        for value in row:
            if isinstance(value, tuple) and value[:1] == ("__shared_string__",):
                index = int(value[1])
                if index in shared_strings:
                    resolved_row.append(shared_strings[index])
                else:
                    unresolved += 1
                    resolved_row.append(f"<shared_string:{index}>")
            else:
                resolved_row.append(value)
        result.append(_trim_trailing_empty_cells(resolved_row))
    return result, unresolved


def _xlsx_header_names(
    rows: Sequence[Sequence[Any]],
    row_numbers: Sequence[int],
    header_band: Sequence[int],
    merged_ranges: Sequence[tuple[int, int, int, int]],
) -> list[str]:
    width = max((len(row) for row in rows), default=0)
    header_rows = [
        list(rows[index]) + [None] * (width - len(rows[index]))
        for index in header_band
    ]
    physical_to_band = {
        int(row_numbers[row_index]): band_index
        for band_index, row_index in enumerate(header_band)
        if row_index < len(row_numbers)
    }
    for start_row, start_col, end_row, end_col in merged_ranges:
        source_band = physical_to_band.get(start_row)
        if source_band is None or start_col >= width:
            continue
        source = header_rows[source_band][start_col]
        if not _cell_text(source):
            continue
        for physical_row, band_index in physical_to_band.items():
            if not start_row <= physical_row <= end_row:
                continue
            for column_index in range(start_col, min(end_col + 1, width)):
                if not _cell_text(header_rows[band_index][column_index]):
                    header_rows[band_index][column_index] = source

    combined: list[str] = []
    for column_index in range(width):
        parts: list[str] = []
        for row in header_rows:
            value = _cell_text(row[column_index])
            if value and value not in parts:
                parts.append(value)
        combined.append(" / ".join(parts))
    return _unique_column_names(combined)


def _nonempty_xlsx_columns(rows: Sequence[Sequence[Any]]) -> list[int]:
    width = max((len(row) for row in rows), default=0)
    return [
        index
        for index in range(width)
        if any(index < len(row) and _cell_text(row[index]) for row in rows)
    ]

def _profile_xlsx_xml(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            sheet_entries = _xlsx_sheet_entries(archive)
            style_kinds, date_1904 = _xlsx_style_kinds_and_epoch(archive)
            read_limit = budget.profile_rows + _HEADER_SAMPLE_ROWS + 1
            sampled: list[tuple[
                str,
                list[list[Any]],
                list[int],
                bool,
                bool,
                list[tuple[int, int, int, int]],
            ]] = []
            wanted_shared_ids: set[int] = set()
            omitted_sheets = max(0, len(sheet_entries) - budget.max_units)
            for sheet_name, member in sheet_entries[: budget.max_units]:
                rows, row_numbers, complete, shared_ids, columns_truncated = _xlsx_sample_sheet(
                    archive, member, read_limit, budget.max_columns, style_kinds, date_1904
                )
                merged_ranges = _xlsx_merged_ranges(
                    archive, member, budget.max_structured_bytes
                )
                sampled.append((
                    sheet_name, rows, row_numbers, complete, columns_truncated, merged_ranges,
                ))
                wanted_shared_ids.update(shared_ids)
            shared_strings = _xlsx_selected_shared_strings(archive, wanted_shared_ids)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        diagnostic = _diagnostic(
            "XLSX_XML_PROFILE_ERROR",
            f"XLSX XML fallback failed: {type(exc).__name__}",
            "error",
        )
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]

    units: list[dict[str, Any]] = []
    diagnostics: list[dict[str, str]] = []
    if omitted_sheets:
        diagnostics.append(_diagnostic(
            "UNITS_TRUNCATED",
            f"Omitted {omitted_sheets} worksheets beyond the limit of {budget.max_units}",
        ))
    for (
        sheet_name, raw_rows, row_numbers, complete, columns_truncated, merged_ranges,
    ) in sampled:
        rows, unresolved = _resolve_xlsx_rows(raw_rows, shared_strings)
        sheet_diagnostics: list[dict[str, str]] = [_diagnostic(
            "XLSX_LIMITED_SEMANTICS",
            "Only OOXML built-in date/time formats are decoded; custom display formats remain raw",
        )]
        formula_count = sum(
            isinstance(value, str) and value.startswith("=")
            for row in rows
            for value in row
        )
        if formula_count:
            sheet_diagnostics.append(_diagnostic(
                "XLSX_FORMULA_NOT_EVALUATED",
                f"{formula_count} sampled formulas were retained as expressions; cached values were ignored",
            ))
        if columns_truncated:
            sheet_diagnostics.append(_diagnostic(
                "XLSX_COLUMN_LIMIT",
                f"Only the first {budget.max_columns} worksheet columns were inspected",
            ))
        if unresolved:
            sheet_diagnostics.append(_diagnostic(
                "XLSX_SHARED_STRING_MISSING",
                f"{unresolved} sampled cells referenced unavailable shared strings",
            ))
        if _sheet_is_document(sheet_name, rows):
            unit = _excel_document_unit(
                path,
                dataset_root,
                sheet_name,
                rows[: budget.profile_rows],
                complete,
                budget,
                row_numbers[: budget.profile_rows],
            )
            if sheet_diagnostics:
                unit.setdefault("diagnostics", []).extend(sheet_diagnostics)
                unit["status"] = "partial"
            units.append(unit)
            diagnostics.extend(unit.get("diagnostics", []))
            continue

        header_band = _select_excel_header_band(rows, row_numbers)
        non_empty_index = next(
            (index for index, row in enumerate(rows) if any(_cell_text(value) for value in row)),
            0,
        )
        if not header_band:
            data_start = non_empty_index
            width = max((len(row) for row in rows[data_start:]), default=0)
            names = [f"column_{index}" for index in range(1, width + 1)]
            header_row = None
            header_rows: list[int] = []
        else:
            names = _xlsx_header_names(rows, row_numbers, header_band, merged_ranges)
            data_start = header_band[-1] + 1
            header_rows = [
                int(row_numbers[index])
                for index in header_band
                if index < len(row_numbers)
            ]
            header_row = header_rows[0] if header_rows else None
        names, ragged_rows = _fit_column_names(names, rows[data_start:])

        keep_columns = _nonempty_xlsx_columns(rows)
        rows = [
            [row[index] if index < len(row) else None for index in keep_columns]
            for row in rows
        ]
        names = [names[index] for index in keep_columns if index < len(names)]
        structure_uncertain = bool(header_band) and _column_names_look_suspicious(names)
        if structure_uncertain:
            header_band = ()
            header_rows = []
            header_row = None
            data_start = non_empty_index
            names = [f"column_{index}" for index in range(1, len(keep_columns) + 1)]
            ragged_rows = False

        all_records = _records_from_rows(names, rows[data_start:])
        overflow = len(all_records) > budget.profile_rows
        records = all_records[: budget.profile_rows]
        rows_complete = complete and not overflow
        footer_candidate = complete and _trailing_footer_marker(rows[data_start:])
        if len(header_rows) > 1:
            sheet_diagnostics.append(_diagnostic(
                "MULTI_ROW_HEADER",
                f"Header spans physical rows {header_rows[0]}-{header_rows[-1]}",
            ))
        if ragged_rows:
            sheet_diagnostics.append(_diagnostic(
                "RAGGED_ROWS",
                "Some sampled worksheet rows are wider than the inferred header",
            ))
        if not rows_complete:
            sheet_diagnostics.append(_diagnostic(
                "TABLE_PROFILE_TRUNCATED",
                f"Only the first {len(records)} worksheet data rows were profiled",
            ))
        if structure_uncertain:
            sheet_diagnostics.append(_diagnostic(
                "TABLE_STRUCTURE_UNCERTAIN",
                "The inferred worksheet schema looked suspicious; positional columns were retained",
            ))
        if footer_candidate:
            sheet_diagnostics.append(_diagnostic(
                "FOOTER_CANDIDATE",
                "A trailing Source/Note marker was retained; the logical data-row boundary is unresolved",
            ))
        header_index = header_band[0] if header_band else None
        header_evidence = (
            _header_inference_evidence(rows, header_index, row_numbers)
            if len(header_band) <= 1
            else None
        )
        if header_evidence is not None:
            sheet_diagnostics.append(_diagnostic(
                "HEADER_AMBIGUOUS",
                "The sample cannot reliably distinguish a worksheet header from its first data row",
            ))
        locator = {
            "type": "excel_sheet",
            "sheet": sheet_name,
            "header_row": header_row,
        }
        profile_extra: dict[str, Any] = {
            "value_encoding": "xlsx_values",
            "excel_style_decoding": "builtin_date_time_formats",
        }
        if header_rows:
            profile_extra["header_rows"] = header_rows
        if header_evidence is not None:
            profile_extra["header_inference"] = header_evidence
        units.append(_table_unit(
            name=sheet_name,
            locator=locator,
            rows=records,
            row_count=len(records) if rows_complete and not footer_candidate else None,
            budget=budget,
            column_names=names,
            status="partial" if sheet_diagnostics else "ok",
            diagnostics=sheet_diagnostics,
            profile_extra=profile_extra,
        ))
        diagnostics.extend(sheet_diagnostics)

    if not units:
        diagnostic = _diagnostic("EXCEL_EMPTY", "Workbook exposed no readable sheets", "error")
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]
    return units, diagnostics


def _profile_excel(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        return _profile_xlsx_xml(path, dataset_root, budget)
    try:
        import pandas as pd

        workbook = pd.ExcelFile(path)
    except Exception as exc:
        if path.suffix.lower() in {".xlsx", ".xlsm"}:
            return _profile_xlsx_xml(path, dataset_root, budget)
        diagnostic = _diagnostic(
            "EXCEL_PROFILE_ERROR",
            f"Excel workbook could not be opened: {type(exc).__name__}",
            "error",
        )
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]

    units: list[dict[str, Any]] = []
    card_diagnostics: list[dict[str, str]] = []
    read_limit = budget.profile_rows + _HEADER_SAMPLE_ROWS + 1
    omitted_sheets = max(0, len(workbook.sheet_names) - budget.max_units)
    if omitted_sheets:
        card_diagnostics.append(_diagnostic(
            "UNITS_TRUNCATED",
            f"Omitted {omitted_sheets} worksheets beyond the limit of {budget.max_units}",
        ))
    for sheet_name in workbook.sheet_names[: budget.max_units]:
        try:
            frame = pd.read_excel(
                workbook,
                sheet_name=sheet_name,
                header=None,
                nrows=read_limit,
                keep_default_na=False,
            )
            raw_rows = list(frame.itertuples(index=False, name=None))
        except Exception as exc:
            diagnostic = _diagnostic(
                "EXCEL_SHEET_ERROR",
                f"Sheet {sheet_name!r} could not be read: {type(exc).__name__}",
                "error",
            )
            card_diagnostics.append(diagnostic)
            locator = {"type": "excel_sheet", "sheet": str(sheet_name)}
            units.append({
                "id": _unit_id("opaque", locator),
                "kind": "opaque",
                "name": str(sheet_name),
                "locator": locator,
                "status": "error",
                "profile": {},
                "diagnostics": [diagnostic],
            })
            continue

        complete = len(raw_rows) < read_limit
        sheet = str(sheet_name)
        if _sheet_is_document(sheet, raw_rows):
            unit = _excel_document_unit(
                path, dataset_root, sheet, raw_rows[: budget.profile_rows], complete, budget
            )
            units.append(unit)
            card_diagnostics.extend(unit.get("diagnostics", []))
            continue

        header_index = _select_header_row(raw_rows)
        non_empty_index = next(
            (i for i, row in enumerate(raw_rows) if any(_cell_text(value) for value in row)),
            0,
        )
        if header_index is None:
            data_start = non_empty_index
            width = max((len(row) for row in raw_rows[data_start:]), default=0)
            names = [f"column_{index}" for index in range(1, width + 1)]
        else:
            names = _unique_column_names(raw_rows[header_index] if raw_rows else [])
            data_start = header_index + 1
        names, ragged_rows = _fit_column_names(names, raw_rows[data_start:])
        all_records = _records_from_rows(
            names, raw_rows[data_start:], empty_strings_are_null=True
        )
        overflow = len(all_records) > budget.profile_rows
        records = all_records[: budget.profile_rows]
        rows_complete = complete and not overflow
        locator = {
            "type": "excel_sheet",
            "sheet": sheet,
            "header_row": header_index + 1 if header_index is not None else None,
        }
        diagnostics: list[dict[str, str]] = []
        if ragged_rows:
            diagnostics.append(_diagnostic(
                "RAGGED_ROWS",
                "Some sampled worksheet rows are wider than the inferred header",
            ))
        if not rows_complete:
            diagnostics.append(_diagnostic(
                "TABLE_PROFILE_TRUNCATED",
                f"Only the first {len(records)} worksheet data rows were profiled",
            ))
        header_evidence = _header_inference_evidence(raw_rows, header_index)
        if header_evidence is not None:
            diagnostics.append(_diagnostic(
                "HEADER_AMBIGUOUS",
                "The sample cannot reliably distinguish a worksheet header from its first data row",
            ))
        profile_extra: dict[str, Any] = {
            "missing_value_policy": "empty_cells_as_null",
        }
        if header_evidence is not None:
            profile_extra["header_inference"] = header_evidence
        unit = _table_unit(
            name=sheet,
            locator=locator,
            rows=records,
            row_count=len(records) if rows_complete else None,
            budget=budget,
            column_names=names,
            status="partial" if diagnostics else "ok",
            diagnostics=diagnostics,
            profile_extra=profile_extra,
        )
        units.append(unit)
        card_diagnostics.extend(diagnostics)

    if not units:
        diagnostic = _diagnostic("EXCEL_EMPTY", "Workbook exposed no readable sheets", "error")
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]
    return units, card_diagnostics


def _profile_html(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    text, complete, text_encoding = _read_bounded_text(path, budget.max_text_bytes)
    try:
        from lxml import etree
        from lxml import html as lxml_html

        root = lxml_html.fromstring(text or "<html></html>")
    except Exception as exc:
        import html as html_stdlib

        safe_text = re.sub(
            r"<\s*(script|style|noscript|template)\b[^>]*>.*?<\s*/\s*\1\s*>",
            " ", text, flags=re.IGNORECASE | re.DOTALL,
        )
        safe_text = html_stdlib.unescape(re.sub(r"<[^>]+>", " ", safe_text))
        unit, _ = _document_unit_from_text(
            path,
            dataset_root,
            "html",
            budget,
            text=safe_text,
            complete=complete,
            text_encoding=text_encoding,
        )
        diagnostic = _diagnostic(
            "HTML_PARSE_ERROR",
            f"HTML structure could not be parsed; retained as visible text: {type(exc).__name__}",
        )
        unit.setdefault("diagnostics", []).append(diagnostic)
        unit["status"] = "partial"
        return [unit], [diagnostic]

    tree = root.getroottree()
    excluded_xpath = "ancestor::script or ancestor::style or ancestor::noscript or ancestor::template"
    heading_nodes = root.xpath(
        f"(//h1|//h2|//h3|//h4|//h5|//h6)[not({excluded_xpath})]"
    )
    table_nodes = root.xpath(f"//table[not({excluded_xpath})]")
    heading_info = [
        (heading, int(str(heading.tag)[1]), tree.getpath(heading))
        for heading in heading_nodes
    ]
    table_info = [
        (index, tree.getpath(node), etree.tostring(node, encoding="unicode", method="html"))
        for index, node in enumerate(table_nodes, start=1)
    ]

    outline: list[dict[str, Any]] = []
    for index, (heading, level, start_xpath) in enumerate(
        heading_info[: budget.max_outline_items]
    ):
        heading_title = _shorten(" ".join(heading.itertext()), 160)
        if not heading_title:
            continue
        end_before_xpath = None
        for _, next_level, next_xpath in heading_info[index + 1:]:
            if next_level <= level:
                end_before_xpath = next_xpath
                break
        locator = {
            "type": "html_section",
            "start_xpath": start_xpath,
            "end_before_xpath": end_before_xpath,
        }
        outline.append({
            "id": _section_id(locator, heading_title),
            "level": level,
            "title": heading_title,
            "locator": locator,
        })

    for node in root.xpath("//script|//style|//noscript|//template"):
        parent = node.getparent()
        if parent is not None:
            parent.remove(node)
    visible_text = " ".join(part.strip() for part in root.itertext() if part.strip())
    title_nodes = root.xpath("//title[1]/text() | //h1[1]//text()")
    title = _shorten(" ".join(title_nodes), 160) if title_nodes else path.stem
    document_locator = {"type": "xpath", "value": tree.getpath(root)}
    diagnostics: list[dict[str, str]] = []
    document_diagnostics: list[dict[str, str]] = []
    if text_encoding != "utf-8":
        document_diagnostics.append(_diagnostic(
            "TEXT_ENCODING_FALLBACK",
            f"HTML was decoded as {text_encoding}; verify the inferred encoding",
        ))
    if not complete:
        document_diagnostics.append(_diagnostic(
            "HTML_PROFILE_TRUNCATED",
            f"Only the first {budget.max_text_bytes} bytes were inspected",
        ))
    if len(heading_info) > budget.max_outline_items:
        document_diagnostics.append(_diagnostic(
            "OUTLINE_TRUNCATED",
            f"Only the first {budget.max_outline_items} headings were retained",
        ))
    table_capacity = max(0, budget.max_units - 1)
    omitted_tables = max(0, len(table_info) - table_capacity)
    if omitted_tables:
        document_diagnostics.append(_diagnostic(
            "UNITS_TRUNCATED",
            f"Omitted {omitted_tables} HTML tables beyond the unit limit",
        ))
    document_unit: dict[str, Any] = {
        "id": _unit_id("document", document_locator),
        "kind": "document",
        "name": path.name,
        "locator": document_locator,
        "status": "partial" if document_diagnostics else "ok",
        "profile": {
            "title": title,
            "text_status": "native" if complete else "partial",
            "outline": outline,
            "preview": _shorten(visible_text, 400),
            "referenced_paths": _extract_referenced_paths(visible_text, path, dataset_root),
            "text_encoding": text_encoding,
        },
    }
    if document_diagnostics:
        document_unit["diagnostics"] = document_diagnostics
        diagnostics.extend(document_diagnostics)
    units: list[dict[str, Any]] = [document_unit]

    try:
        import pandas as pd
    except ImportError:
        pd = None
    for table_index, xpath, table_html in table_info[:table_capacity]:
        locator = {"type": "html_table", "table_index": table_index, "xpath": xpath}
        try:
            if pd is None:
                raise ImportError("pandas is unavailable")
            frames = pd.read_html(io.StringIO(table_html), flavor="lxml")
            if not frames:
                raise ValueError("table has no parseable rows")
            frame = frames[0]
            default_columns = list(frame.columns) == list(range(len(frame.columns)))
            if hasattr(frame.columns, "levels"):
                frame.columns = [
                    " / ".join(str(part) for part in value if _cell_text(part))
                    if isinstance(value, tuple) else str(value)
                    for value in frame.columns
                ]
            table_diagnostics = list(document_diagnostics)
            if default_columns:
                frame.columns = [
                    f"column_{index}"
                    for index in range(1, len(frame.columns) + 1)
                ]
                diagnostic = _diagnostic(
                    "HEADER_ABSENT",
                    "HTML table exposed no column header; positional names were generated",
                )
                table_diagnostics.append(diagnostic)
                diagnostics.append(diagnostic)
            else:
                frame.columns = _unique_column_names(
                    [str(value) for value in frame.columns]
                )
            rows = [dict(row) for row in frame.head(budget.profile_rows).to_dict(orient="records")]
            units.append(_table_unit(
                name=f"table_{table_index}",
                locator=locator,
                rows=rows,
                row_count=len(frame) if complete else None,
                budget=budget,
                column_names=[str(value) for value in frame.columns],
                status="ok" if complete else "partial",
                diagnostics=table_diagnostics,
            ))
        except Exception as exc:
            diagnostic = _diagnostic(
                "HTML_TABLE_PROFILE_ERROR",
                f"Table {table_index} could not be profiled: {type(exc).__name__}",
            )
            diagnostics.append(diagnostic)
            units.append(_table_unit(
                name=f"table_{table_index}",
                locator=locator,
                rows=[],
                row_count=None,
                budget=budget,
                status="partial",
                diagnostics=[diagnostic],
            ))
    return units, diagnostics


def _flatten_pdf_outline(
    reader: Any, budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], bool]:
    result: list[tuple[int, str, int]] = []
    truncated = False

    def walk(items: Iterable[Any], level: int) -> None:
        nonlocal truncated
        for item in items:
            if len(result) >= budget.max_outline_items:
                truncated = True
                return
            if isinstance(item, list):
                walk(item, level + 1)
                if truncated:
                    return
                continue
            try:
                page = reader.get_destination_page_number(item) + 1
            except Exception:
                continue
            title = _shorten(str(getattr(item, "title", item)), 160)
            result.append((page, title, level))

    try:
        walk(reader.outline or [], 1)
    except Exception:
        return [], False

    outline: list[dict[str, Any]] = []
    page_count = len(reader.pages)
    for index, (page, title, level) in enumerate(result):
        page = max(1, min(page_count, page)) if page_count else 1
        end = page_count
        for next_page, _, next_level in result[index + 1:]:
            if next_level <= level and next_page >= page:
                end = max(page, min(page_count, next_page - 1))
                break
        locator = {"type": "page_range", "start": page, "end": end}
        outline.append({
            "id": _section_id(locator, title),
            "level": level,
            "title": title,
            "locator": locator,
        })
    return outline, truncated


def _profile_pdf(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        page_count = len(reader.pages)
        sampled_pages = sorted({1, (page_count + 1) // 2, page_count}) if page_count else []
        preview_parts: list[str] = []
        for page_number in sampled_pages:
            try:
                preview_parts.append(reader.pages[page_number - 1].extract_text() or "")
            except Exception:
                continue
        preview_text = "\n".join(preview_parts)
        metadata_title = ""
        try:
            metadata_title = str((reader.metadata or {}).get("/Title") or "")
        except Exception:
            pass
        locator = (
            {"type": "page_range", "start": 1, "end": page_count}
            if page_count else {"type": "pdf_document"}
        )
        diagnostics: list[dict[str, str]] = []
        if page_count and not preview_text.strip():
            diagnostics.append(_diagnostic(
                "PDF_TEXT_UNAVAILABLE_IN_SAMPLE",
                "No text layer was found in the sampled pages; OCR may be required",
            ))
        if not page_count:
            diagnostics.append(_diagnostic("PDF_EMPTY", "PDF contains no pages"))
        outline, outline_truncated = _flatten_pdf_outline(reader, budget)
        if outline_truncated:
            diagnostics.append(_diagnostic(
                "OUTLINE_TRUNCATED",
                f"Only the first {budget.max_outline_items} PDF outline entries were retained",
            ))
        unit = {
            "id": _unit_id("document", locator),
            "kind": "document",
            "name": path.name,
            "locator": locator,
            "status": "partial" if diagnostics else "ok",
            "profile": {
                "title": _shorten(metadata_title, 160) or path.stem,
                "text_status": (
                    "available_in_sample" if preview_text.strip() else "unavailable_in_sample"
                ),
                "page_count": page_count,
                "sampled_pages": sampled_pages,
                "outline": outline,
                "preview": _shorten(preview_text, 400),
                "referenced_paths": _extract_referenced_paths(preview_text, path, dataset_root),
            },
        }
        if diagnostics:
            unit["diagnostics"] = diagnostics
        return [unit], diagnostics
    except (ImportError, OSError, ValueError) as exc:
        diagnostic = _diagnostic(
            "PDF_PROFILE_ERROR",
            f"PDF metadata could not be read: {type(exc).__name__}",
            "error",
        )
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]


def _docx_heading_level(paragraph: Any) -> int | None:
    style_name = str(getattr(getattr(paragraph, "style", None), "name", ""))
    match = re.match(r"Heading\s+(\d+)", style_name, re.I)
    if match:
        return int(match.group(1))
    if _NUMBERED_HEADING_RE.match(paragraph.text or ""):
        return 1
    return None


def _profile_docx(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    try:
        from docx import Document

        document = Document(path)
    except (ImportError, OSError, ValueError) as exc:
        diagnostic = _diagnostic(
            "DOCX_PROFILE_ERROR",
            f"DOCX could not be opened: {type(exc).__name__}",
            "error",
        )
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]

    paragraphs = list(document.paragraphs)
    anchors: list[tuple[int, int, str]] = []
    for index, paragraph in enumerate(paragraphs, start=1):
        level = _docx_heading_level(paragraph)
        title = _shorten(paragraph.text or "", 160)
        if level is not None and title:
            anchors.append((index, level, title))
    outline: list[dict[str, Any]] = []
    for position, (start, level, title) in enumerate(anchors[: budget.max_outline_items]):
        end = len(paragraphs)
        for next_start, next_level, _ in anchors[position + 1:]:
            if next_level <= level:
                end = next_start - 1
                break
        locator = {"type": "paragraph_range", "start": start, "end": end}
        outline.append({
            "id": _section_id(locator, title),
            "level": level,
            "title": title,
            "locator": locator,
        })

    prose_parts: list[str] = []
    prose_chars = 0
    prose_truncated = False
    for paragraph in paragraphs:
        paragraph_text = paragraph.text or ""
        if not paragraph_text:
            continue
        if prose_chars + len(paragraph_text) + 1 > budget.max_text_bytes:
            prose_truncated = True
            break
        prose_parts.append(paragraph_text)
        prose_chars += len(paragraph_text) + 1
    prose = "\n".join(prose_parts)
    locator = {"type": "paragraph_range", "start": 1, "end": len(paragraphs)}
    document_diagnostics: list[dict[str, str]] = []
    if prose_truncated:
        document_diagnostics.append(_diagnostic(
            "DOCX_TEXT_PROFILE_TRUNCATED",
            f"Only the first {budget.max_text_bytes} characters were inspected",
        ))
    if len(anchors) > budget.max_outline_items:
        document_diagnostics.append(_diagnostic(
            "OUTLINE_TRUNCATED",
            f"Only the first {budget.max_outline_items} DOCX outline entries were retained",
        ))
    table_capacity = max(0, budget.max_units - 1)
    omitted_tables = max(0, len(document.tables) - table_capacity)
    if omitted_tables:
        document_diagnostics.append(_diagnostic(
            "UNITS_TRUNCATED",
            f"Omitted {omitted_tables} DOCX tables beyond the unit limit",
        ))
    document_unit: dict[str, Any] = {
        "id": _unit_id("document", locator),
        "kind": "document",
        "name": path.name,
        "locator": locator,
        "status": "partial" if document_diagnostics else "ok",
        "profile": {
            "title": _shorten(str(document.core_properties.title or ""), 160) or path.stem,
            "text_status": "partial" if prose_truncated else "native",
            "paragraph_count": len(paragraphs),
            "outline": outline,
            "preview": _shorten(prose, 400),
            "referenced_paths": _extract_referenced_paths(prose, path, dataset_root),
        },
    }
    if document_diagnostics:
        document_unit["diagnostics"] = document_diagnostics
    units: list[dict[str, Any]] = [document_unit]
    diagnostics = list(document_diagnostics)

    for table_index, table in enumerate(
        document.tables[:table_capacity], start=1
    ):
        table_rows = table.rows
        raw_rows = [
            [cell.text for cell in row.cells]
            for row in table_rows[: budget.profile_rows + _HEADER_SAMPLE_ROWS + 1]
        ]
        header_index = _select_header_row(raw_rows)
        if header_index is None:
            width = max((len(row) for row in raw_rows), default=0)
            names = [f"column_{index}" for index in range(1, width + 1)]
            data_start = 0
        else:
            names = _unique_column_names(raw_rows[header_index] if raw_rows else [])
            data_start = header_index + 1
        names, ragged_rows = _fit_column_names(names, raw_rows[data_start:])
        all_records = _records_from_rows(names, raw_rows[data_start:])
        table_diagnostics: list[dict[str, str]] = []
        if ragged_rows:
            table_diagnostics.append(_diagnostic(
                "RAGGED_ROWS",
                "Some DOCX table rows are wider than the inferred header",
            ))
        header_evidence = _header_inference_evidence(raw_rows, header_index)
        if header_evidence is not None:
            table_diagnostics.append(_diagnostic(
                "HEADER_AMBIGUOUS",
                "The sample cannot reliably distinguish a DOCX table header from its first data row",
            ))
        table_locator = {"type": "docx_table", "table_index": table_index}
        units.append(_table_unit(
            name=f"table_{table_index}",
            locator=table_locator,
            rows=all_records[: budget.profile_rows],
            row_count=max(0, len(table_rows) - data_start),
            budget=budget,
            column_names=names,
            status="partial" if table_diagnostics else "ok",
            diagnostics=table_diagnostics,
            profile_extra=(
                {"header_inference": header_evidence}
                if header_evidence is not None else None
            ),
        ))
        diagnostics.extend(table_diagnostics)
    return units, diagnostics



def _profile_media(
    path: Path,
    format_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    profile: dict[str, Any] = {"media_type": media_type}
    diagnostics: list[dict[str, str]] = []
    kind = "image" if format_name in _IMAGE_FORMATS else (
        "audio" if format_name in _AUDIO_FORMATS else "video"
    )
    if kind == "image" and format_name != "svg":
        try:
            from PIL import Image

            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                profile.update({
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "frames": int(getattr(image, "n_frames", 1)),
                })
        except ImportError:
            diagnostics.append(_diagnostic(
                "IMAGE_PARSER_UNAVAILABLE",
                "Pillow is unavailable; only extension-derived metadata was retained",
            ))
        except (OSError, ValueError) as exc:
            diagnostics.append(_diagnostic(
                "IMAGE_PARSE_ERROR",
                f"Image validation failed: {type(exc).__name__}",
                "error",
            ))
    elif kind == "audio" and format_name == "wav":
        try:
            import wave

            with wave.open(str(path), "rb") as audio:
                frames = audio.getnframes()
                rate = audio.getframerate()
                profile.update({
                    "duration_seconds": frames / rate if rate else None,
                    "sample_rate": rate,
                    "channels": audio.getnchannels(),
                })
        except (OSError, ValueError, wave.Error) as exc:
            diagnostics.append(_diagnostic(
                "AUDIO_PARSE_ERROR",
                f"WAV validation failed: {type(exc).__name__}",
                "error",
            ))
    else:
        diagnostics.append(_diagnostic(
            "MEDIA_METADATA_ONLY",
            "Only extension-derived media metadata was retained",
        ))
    status = "ok"
    if diagnostics:
        status = "error" if any(item["severity"] == "error" for item in diagnostics) else "partial"
    return [
        _opaque_unit(
            path,
            kind=kind,
            status=status,
            diagnostics=diagnostics,
            profile=profile,
        )
    ], diagnostics


