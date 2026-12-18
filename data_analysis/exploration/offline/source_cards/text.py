
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from ...catalog.source_card_contract import ProfileBudget, _format_name
from .core import (
    _HEADER_SAMPLE_ROWS,
    _cell_text,
    _column_names_look_suspicious,
    _dedupe_diagnostics,
    _delimited_table_sections,
    _diagnostic,
    _fit_column_names,
    _header_inference_evidence,
    _opaque_unit,
    _records_from_rows,
    _section_id,
    _select_header_row,
    _shorten,
    _table_unit,
    _trailing_footer_marker,
    _trim_trailing_empty_cells,
    _unique_column_names,
    _unit_id,
)


_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PATH_RE = re.compile(
    r"(?<![\w:/])(?:[\w.-]+/)*[\w.-]+\."
    r"(?:csv|tsv|xlsx?|jsonl?|ndjson|parquet|md|markdown|txt|text|yaml|yml|"
    r"sql|pdf|docx|html?|db|sqlite3?|npz|npy)\b",
    re.IGNORECASE,
)
_SQL_OBJECT_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(TABLE|VIEW)\s+"
    r"(?:IF\s+NOT\s+EXISTS\s+)?([\w.\"\x60\[\]-]+)",
    re.IGNORECASE,
)
_YAML_KEY_RE = re.compile(r"^([A-Za-z_][\w.-]*)\s*:\s*(.*)$")
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*((?:\d+\.)*\d+[.)]?)\s+(.{2,120})\s*$"
)

_ISO_TEMPORAL_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"
)


def _decode_text_bytes(raw: bytes, *, truncated: bool = False) -> tuple[str, str]:
    bom_encodings = (
        (b"\x00\x00\xfe\xff", "utf-32"),
        (b"\xff\xfe\x00\x00", "utf-32"),
        (b"\xfe\xff", "utf-16"),
        (b"\xff\xfe", "utf-16"),
    )
    for bom, encoding in bom_encodings:
        if not raw.startswith(bom):
            continue
        for trim in range(0, 4 if truncated else 1):
            candidate = raw if trim == 0 else raw[:-trim]
            try:
                return candidate.decode(encoding), encoding
            except UnicodeDecodeError:
                continue
        break

    for trim in range(0, 4 if truncated else 1):
        candidate = raw if trim == 0 else raw[:-trim]
        try:
            return candidate.decode("utf-8-sig"), "utf-8"
        except UnicodeDecodeError:
            continue
    try:
        return raw.decode("cp1252"), "windows-1252"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "iso-8859-1"



def _read_bounded_text(path: Path, max_bytes: int) -> tuple[str, bool, str]:
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    complete = len(raw) <= max_bytes
    raw = raw[:max_bytes]
    if not complete:
        last_newline = max(raw.rfind(b"\n"), raw.rfind(b"\r"))
        if last_newline >= 0:
            raw = raw[: last_newline + 1]
    decoded, encoding = _decode_text_bytes(raw, truncated=not complete)
    return decoded, complete, encoding


def _read_bounded_utf8_text(
    path: Path,
    max_bytes: int,
) -> tuple[str, bool, str] | None:
    """Return content only when the bounded sample is UTF-8 text."""

    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    complete = len(raw) <= max_bytes
    raw = raw[:max_bytes]
    if not complete:
        last_newline = max(raw.rfind(b"\n"), raw.rfind(b"\r"))
        if last_newline >= 0:
            raw = raw[: last_newline + 1]

    text: str | None = None
    for trim in range(0, 4 if not complete else 1):
        candidate = raw if trim == 0 else raw[:-trim]
        try:
            text = candidate.decode("utf-8-sig")
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return None

    allowed_controls = {"\t", "\n", "\r", "\f"}
    if any(
        ((ord(char) < 32 or 0x7F <= ord(char) <= 0x9F)
         and char not in allowed_controls)
        for char in text
    ):
        return None
    return text, complete, "utf-8"


def _extract_referenced_paths(
    text: str,
    source_path: Path,
    dataset_root: Path,
) -> list[str]:
    found: set[str] = set()
    root_resolved = dataset_root.resolve()
    for match in _PATH_RE.finditer(text):
        candidate = match.group(0).strip("'\"`()[]{}<>,;:")
        if not candidate or "://" in candidate or Path(candidate).is_absolute():
            continue
        options = [source_path.parent / candidate, dataset_root / candidate]
        for option in options:
            try:
                resolved = option.resolve()
                relative = resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                continue
            if resolved.is_file():
                found.add(relative.as_posix())
                break
    return sorted(found)[:50]


def _section_hint(lines: Sequence[str], start_index: int, end_index: int, limit: int = 180) -> str:
    for line in lines[start_index:end_index]:
        stripped = line.strip()
        if stripped and not stripped.startswith(("#", "<!--")):
            return _shorten(stripped, limit)
    return ""


def _markdown_outline(
    text: str,
    complete: bool,
    budget: ProfileBudget,
) -> tuple[str | None, list[dict[str, Any]], bool]:
    lines = text.splitlines()
    headings: list[tuple[int, int, str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    fence: tuple[str, int] | None = None

    for line_number, line in enumerate(lines, start=1):
        fence_match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence is None and fence_match:
            marker = fence_match.group(1)
            fence = (marker[0], len(marker))
            continue
        if fence is not None:
            if fence_match:
                marker = fence_match.group(1)
                suffix = fence_match.group(2)
                if marker[0] == fence[0] and len(marker) >= fence[1] and not suffix.strip():
                    fence = None
            continue
        match = _MARKDOWN_HEADING_RE.match(line)
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip().strip("#").strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        headings.append((line_number, level, title, [item[1] for item in stack]))

    truncated = len(headings) > budget.max_outline_items
    selected = headings[: budget.max_outline_items]
    outline: list[dict[str, Any]] = []
    for position, (start, level, title, heading_path) in enumerate(selected):
        end: int | None = len(lines) if complete else None
        observed_end = len(lines)
        for next_start, next_level, _, _ in headings[position + 1:]:
            if next_level <= level:
                end = next_start - 1
                observed_end = end
                break
        locator = {"type": "line_range", "start": start, "end": end}
        item: dict[str, Any] = {
            "id": _section_id(locator, title),
            "level": level,
            "title": title,
            "heading_path": heading_path,
            "locator": locator,
        }
        hint = _section_hint(lines, start, observed_end)
        if hint:
            item["hint"] = hint
        outline.append(item)

    title = next((entry[2] for entry in headings if entry[1] == 1), None)
    return title, outline, truncated


def _flat_outline(
    text: str,
    format_name: str,
    complete: bool,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], bool]:
    lines = text.splitlines()
    anchors: list[tuple[int, str]] = []
    for line_number, line in enumerate(lines, start=1):
        title = ""
        if format_name in {"yaml", "yml"}:
            match = _YAML_KEY_RE.match(line)
            if match:
                title = match.group(1)
        elif format_name == "sql":
            match = _SQL_OBJECT_RE.match(line)
            if match:
                title = f"{match.group(1).upper()} {match.group(2).strip()}"
        else:
            match = _NUMBERED_HEADING_RE.match(line)
            if match:
                title = f"{match.group(1)} {match.group(2).strip()}"
        if title:
            anchors.append((line_number, title))

    truncated = len(anchors) > budget.max_outline_items
    outline: list[dict[str, Any]] = []
    for index, (start, title) in enumerate(anchors[: budget.max_outline_items]):
        next_start = anchors[index + 1][0] if index + 1 < len(anchors) else None
        end = next_start - 1 if next_start is not None else (len(lines) if complete else None)
        observed_end = end if end is not None else len(lines)
        locator = {"type": "line_range", "start": start, "end": end}
        item: dict[str, Any] = {
            "id": _section_id(locator, title),
            "level": 1,
            "title": title,
            "locator": locator,
        }
        hint = _section_hint(lines, start, observed_end)
        if hint:
            item["hint"] = hint
        outline.append(item)
    return outline, truncated


def _document_unit_from_text(
    path: Path,
    dataset_root: Path,
    format_name: str,
    budget: ProfileBudget,
    *,
    text: str | None = None,
    complete: bool | None = None,
    text_encoding: str | None = None,
    locator: dict[str, Any] | None = None,
    name: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    if text is None or complete is None:
        text, complete, text_encoding = _read_bounded_text(path, budget.max_text_bytes)
    lines = text.splitlines()

    markdown_title, candidate_markdown_outline, markdown_truncated = _markdown_outline(
        text, complete, budget
    )
    detected_format: str | None = None
    yaml_validation_error: str | None = None
    parsed_yaml: Any = None
    if format_name in {"yaml", "yml"}:
        try:
            import yaml

            parsed_yaml = yaml.safe_load(text)
        except ImportError:
            yaml_validation_error = "PyYAML is unavailable; syntax was not validated"
        except Exception as exc:
            yaml_validation_error = f"YAML syntax validation failed: {type(exc).__name__}"
    use_markdown = format_name in {"md", "markdown"}
    if format_name in {"yaml", "yml"} and candidate_markdown_outline:
        use_markdown = not isinstance(parsed_yaml, (dict, list))
    if candidate_markdown_outline and use_markdown:
        outline = candidate_markdown_outline
        outline_truncated = markdown_truncated
        if format_name not in {"md", "markdown"}:
            detected_format = "markdown"
    else:
        outline, outline_truncated = _flat_outline(text, format_name, complete, budget)

    unit_diagnostics: list[dict[str, str]] = []
    if yaml_validation_error and detected_format != "markdown":
        unit_diagnostics.append(_diagnostic("YAML_VALIDATION_ERROR", yaml_validation_error))
    if text_encoding and text_encoding != "utf-8":
        unit_diagnostics.append(_diagnostic(
            "TEXT_ENCODING_FALLBACK",
            f"Text was decoded as {text_encoding}; verify the inferred encoding",
        ))
    if not complete:
        unit_diagnostics.append(_diagnostic(
            "TEXT_PROFILE_TRUNCATED",
            f"Only the first {budget.max_text_bytes} bytes were inspected",
        ))
    if outline_truncated:
        unit_diagnostics.append(_diagnostic(
            "OUTLINE_TRUNCATED",
            f"Only the first {budget.max_outline_items} outline entries were retained",
        ))

    unit_locator = locator or {
        "type": "line_range",
        "start": 1,
        "end": len(lines) if complete else None,
    }
    profile = {
        "title": (markdown_title if use_markdown else None) or path.stem,
        "text_status": "native" if complete else "partial",
        "line_count": len(lines) if complete else None,
        "profiled_lines": len(lines),
        "outline": outline,
        "preview": _shorten(text, 400),
        "referenced_paths": _extract_referenced_paths(text, path, dataset_root),
    }
    if text_encoding:
        profile["text_encoding"] = text_encoding
    unit = {
        "id": _unit_id("document", unit_locator),
        "kind": "document",
        "name": name or path.name,
        "locator": unit_locator,
        "status": "partial" if unit_diagnostics else "ok",
        "profile": profile,
    }
    if unit_diagnostics:
        unit["diagnostics"] = unit_diagnostics
    return unit, detected_format




def _read_bounded_delimited_text(
    path: Path,
    max_bytes: int,
) -> tuple[str, bool, str]:
    if path.name.lower().endswith(".gz"):
        import gzip

        handle = gzip.open(path, "rb")
    else:
        handle = path.open("rb")
    with handle:
        raw = handle.read(max_bytes + 1)
    complete = len(raw) <= max_bytes
    raw = raw[:max_bytes]
    if not complete:
        last_newline = max(raw.rfind(b"\n"), raw.rfind(b"\r"))
        raw = raw[: last_newline + 1] if last_newline >= 0 else b""
    decoded, encoding = _decode_text_bytes(raw, truncated=not complete)
    return decoded, complete, encoding


def _sniff_delimiter(text: str, format_name: str) -> str:
    fallback = "	" if format_name.startswith("tsv") else ","
    sample = text[:65_536]
    if not sample:
        return fallback
    try:
        return csv.Sniffer().sniff(sample, delimiters=",	;|").delimiter
    except csv.Error:
        return fallback


def _iso_temporal(value: Any) -> datetime | None:
    text = _cell_text(value)
    if not _ISO_TEMPORAL_RE.fullmatch(text):
        return None
    try:
        return datetime.fromisoformat(
            f"{text}T00:00:00" if len(text) == 10 else text.replace(" ", "T")
        )
    except ValueError:
        return None


def _full_delimited_scan(
    path: Path,
    *,
    delimiter: str,
    text_encoding: str,
    data_start: int,
    names: Sequence[str],
    sampled_rows: Sequence[Sequence[Any]],
) -> tuple[int | None, list[dict[str, Any]], str | None]:
    """Use one offline sequential scan to validate record layout and identify ordered time columns."""

    if path.name.lower().endswith(".gz") or text_encoding != "utf-8":
        return None, [], None
    candidates = [
        index
        for index in range(len(names))
        if (
            len(sampled := [
                row[index]
                for row in sampled_rows
                if index < len(row) and _cell_text(row[index])
            ]) >= 2
            and all(_iso_temporal(value) is not None for value in sampled)
        )
    ]

    states = {
        index: {
            "previous": None,
            "minimum": None,
            "maximum": None,
            "ascending": True,
            "descending": True,
            "valid": True,
        }
        for index in candidates
    }
    row_count = 0
    one_record_per_line = True
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            previous_line = 0
            for record_index, row in enumerate(reader):
                consumed_lines = reader.line_num - previous_line
                previous_line = reader.line_num
                if record_index < data_start:
                    continue
                row_count += 1
                one_record_per_line &= consumed_lines == 1
                for index, state in states.items():
                    value = _iso_temporal(row[index]) if index < len(row) else None
                    if value is None:
                        state["valid"] = False
                        continue
                    previous = state["previous"]
                    if previous is not None:
                        state["ascending"] &= value >= previous
                        state["descending"] &= value <= previous
                    state["previous"] = value
                    state["minimum"] = (
                        value if state["minimum"] is None
                        else min(state["minimum"], value)
                    )
                    state["maximum"] = (
                        value if state["maximum"] is None
                        else max(state["maximum"], value)
                    )
    except (OSError, UnicodeError, csv.Error):
        return None, [], None

    if not one_record_per_line:
        return row_count, [], "multiline_records"
    ordering: list[dict[str, Any]] = []
    for index, state in states.items():
        if not state["valid"] or state["minimum"] == state["maximum"]:
            continue
        if state["ascending"]:
            direction = "ascending"
        elif state["descending"]:
            direction = "descending"
        else:
            continue
        ordering.append({
            "column": names[index],
            "column_index": index,
            "value_type": "datetime",
            "direction": direction,
            "min": state["minimum"].isoformat(),
            "max": state["maximum"].isoformat(),
            "scope": "full_unit",
            "record_layout": "one_record_per_line",
        })
    return row_count, ordering, "one_record_per_line"


def _profile_delimited_section(
    path: Path,
    budget: ProfileBudget,
    *,
    delimiter: str,
    text_encoding: str,
    start: int,
    end: int,
    raw_rows: Sequence[Sequence[Any]],
    title: str,
    header_index: int | None,
    complete: bool,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Generate an independent unit for each non-empty section of a confirmed composite file."""

    raw_rows = [_trim_trailing_empty_cells(row) for row in raw_rows]
    if header_index is None:
        width = max((len(row) for row in raw_rows), default=0)
        names = [f"column_{index}" for index in range(1, width + 1)]
        data_start = 0
    else:
        names = _unique_column_names(raw_rows[header_index])
        data_start = header_index + 1
    names, ragged_rows = _fit_column_names(names, raw_rows[data_start:])
    all_records = _records_from_rows(
        names,
        raw_rows[data_start:],
        empty_strings_are_null=True,
    )
    overflow = len(all_records) > budget.profile_rows
    records = all_records[: budget.profile_rows]
    rows_complete = complete and not overflow
    footer_candidate = complete and _trailing_footer_marker(
        raw_rows[data_start:]
    )

    diagnostics = [_diagnostic(
        "DELIMITED_MULTI_TABLE",
        "The delimited file contains multiple independently headed table sections",
    )]
    if text_encoding != "utf-8":
        diagnostics.append(_diagnostic(
            "TEXT_ENCODING_FALLBACK",
            f"Delimited text was decoded as {text_encoding}; verify the inferred encoding",
        ))
    if ragged_rows:
        diagnostics.append(_diagnostic(
            "RAGGED_ROWS",
            "Some sampled rows are wider than the inferred header; placeholder columns were retained",
        ))
    if not rows_complete:
        diagnostics.append(_diagnostic(
            "TABLE_PROFILE_TRUNCATED",
            f"Only the first {len(records)} data rows were profiled",
        ))
    if footer_candidate:
        diagnostics.append(_diagnostic(
            "FOOTER_CANDIDATE",
            "A trailing Source/Note marker was retained; the logical data-row boundary is unresolved",
        ))

    locator = {
        "type": "delimited_section",
        "delimiter": delimiter,
        "start": start + 1,
        "end": end + 1,
        "header_row": (start + header_index + 1 if header_index is not None else None),
    }
    unit = _table_unit(
        name=title,
        locator=locator,
        rows=records,
        row_count=(len(records) if rows_complete and not footer_candidate else None),
        budget=budget,
        column_names=names,
        status="partial" if diagnostics else "ok",
        diagnostics=diagnostics,
        profile_extra={
            "text_encoding": text_encoding,
            "missing_value_policy": "empty_fields_as_null",
        },
    )
    return unit, diagnostics


def _profile_delimited(
    path: Path,
    budget: ProfileBudget,
    *,
    forced_delimiter: str | None = None,
    format_name: str | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
]:
    format_name = format_name or _format_name(path)
    try:
        text, byte_complete, text_encoding = _read_bounded_delimited_text(
            path, budget.max_structured_bytes
        )
    except (OSError, UnicodeError) as exc:
        diagnostic = _diagnostic(
            "DELIMITED_READ_ERROR",
            f"Delimited text could not be read: {type(exc).__name__}",
            "error",
        )
        return (
            [_opaque_unit(path, status="error", diagnostics=[diagnostic])],
            [diagnostic],
        )

    delimiter = forced_delimiter or _sniff_delimiter(text, format_name)
    max_records = budget.profile_rows + _HEADER_SAMPLE_ROWS + 1
    raw_rows: list[list[Any]] = []
    complete = byte_complete
    try:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        for row in reader:
            if len(raw_rows) >= max_records:
                complete = False
                break
            raw_rows.append(row)
    except (csv.Error, UnicodeError) as exc:
        diagnostic = _diagnostic(
            "DELIMITED_PARSE_ERROR",
            f"Delimited text could not be parsed: {type(exc).__name__}",
            "error",
        )
        return (
            [_opaque_unit(path, status="error", diagnostics=[diagnostic])],
            [diagnostic],
        )

    table_sections = _delimited_table_sections(
        raw_rows,
        complete=complete,
    )
    header_index = _select_header_row(raw_rows)
    non_empty_index = next((i for i, row in enumerate(raw_rows) if any(_cell_text(v) for v in row)), 0)
    if header_index is None:
        data_start = non_empty_index
        width = max((len(row) for row in raw_rows[data_start:]), default=0)
        names = [f"column_{index}" for index in range(1, width + 1)]
    else:
        names = _unique_column_names(raw_rows[header_index] if raw_rows else [])
        data_start = header_index + 1

    names, ragged_rows = _fit_column_names(names, raw_rows[data_start:])
    structure_uncertain = header_index is not None and _column_names_look_suspicious(names)
    if structure_uncertain:
        header_index = None
        data_start = non_empty_index
        width = max((len(row) for row in raw_rows[data_start:]), default=0)
        names = [f"column_{index}" for index in range(1, width + 1)]
        names, ragged_rows = _fit_column_names(names, raw_rows[data_start:])
    all_records = _records_from_rows(
        names, raw_rows[data_start:], empty_strings_are_null=True
    )
    overflow = len(all_records) > budget.profile_rows
    records = all_records[: budget.profile_rows]
    rows_complete = complete and not overflow
    footer_candidate = complete and _trailing_footer_marker(raw_rows[data_start:])
    row_count = len(records) if rows_complete and not footer_candidate else None
    ordering: list[dict[str, Any]] = []
    record_layout: str | None = None
    if not table_sections:
        full_row_count, ordering, record_layout = _full_delimited_scan(
            path,
            delimiter=delimiter,
            text_encoding=text_encoding,
            data_start=data_start,
            names=names,
            sampled_rows=raw_rows[data_start:],
        )
        if full_row_count is not None:
            row_count = full_row_count
    locator = {
        "type": "delimited_text",
        "delimiter": delimiter,
        "header_row": header_index + 1 if header_index is not None else None,
    }
    if record_layout is not None:
        locator["record_layout"] = record_layout
    diagnostics: list[dict[str, str]] = []
    if not byte_complete:
        diagnostics.append(_diagnostic(
            "DELIMITED_BYTE_LIMIT",
            f"Only the first {budget.max_structured_bytes} decompressed bytes were inspected",
        ))
    if text_encoding != "utf-8":
        diagnostics.append(_diagnostic(
            "TEXT_ENCODING_FALLBACK",
            f"Delimited text was decoded as {text_encoding}; verify the inferred encoding",
        ))
    if ragged_rows:
        diagnostics.append(_diagnostic(
            "RAGGED_ROWS",
            "Some sampled rows are wider than the inferred header; placeholder columns were retained",
        ))
    if not rows_complete:
        diagnostics.append(_diagnostic(
            "TABLE_PROFILE_TRUNCATED",
            f"Only the first {len(records)} data rows were profiled",
        ))
    if structure_uncertain:
        diagnostics.append(_diagnostic(
            "TABLE_STRUCTURE_UNCERTAIN",
            "The inferred schema looked suspicious; raw rows were retained with positional columns",
        ))
    if footer_candidate:
        diagnostics.append(_diagnostic(
            "FOOTER_CANDIDATE",
            "A trailing Source/Note marker was retained; the logical data-row boundary is unresolved",
        ))
    header_evidence = _header_inference_evidence(raw_rows, header_index)
    if header_evidence is not None:
        diagnostics.append(_diagnostic(
            "HEADER_AMBIGUOUS",
            "The sample cannot reliably distinguish a header from the first data row",
        ))

    profile_extra: dict[str, Any] = {
        "text_encoding": text_encoding,
        "missing_value_policy": "empty_fields_as_null",
    }
    if header_evidence is not None:
        profile_extra["header_inference"] = header_evidence
    if ordering:
        profile_extra["ordering"] = ordering
    unit = _table_unit(
        name=path.name,
        locator=locator,
        rows=records,
        row_count=row_count,
        budget=budget,
        column_names=names,
        status="partial" if diagnostics else "ok",
        diagnostics=diagnostics,
        profile_extra=profile_extra,
    )
    if not table_sections:
        return [unit], diagnostics

    section_units: list[dict[str, Any]] = []
    section_diagnostics: list[dict[str, str]] = []
    for start, end, rows, title, section_complete, section_header in table_sections:
        section_unit, unit_diagnostics = _profile_delimited_section(
            path,
            budget,
            delimiter=delimiter,
            text_encoding=text_encoding,
            start=start,
            end=end,
            raw_rows=rows,
            title=title,
            header_index=section_header,
            complete=section_complete,
        )
        section_units.append(section_unit)
        section_diagnostics.extend(unit_diagnostics)
    return (
        section_units,
        _dedupe_diagnostics([
            *section_diagnostics,
            *diagnostics,
        ]),
    )


def _looks_like_delimited_table(text: str) -> str | None:
    lines = [line for line in text.splitlines() if line.strip()][:20]
    if len(lines) < 3:
        return None
    for delimiter in ("\t",):
        try:
            rows = list(csv.reader(lines, delimiter=delimiter))
        except csv.Error:
            continue
        widths = [len(row) for row in rows if any(_cell_text(value) for value in row)]
        if not widths:
            continue
        common_width, count = Counter(widths).most_common(1)[0]
        if common_width >= 2 and count >= 3 and count / len(widths) >= 0.8:
            return delimiter
    return None


def _profile_self_described_scientific_text(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
    text: str,
    complete: bool,
    text_encoding: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]] | None:
    """Profile whitespace records only when comments declare all columns."""

    from data_analysis.operators.physical.scientific_readers import (
        _read_commented_whitespace_as_dataframe,
    )

    frame = _read_commented_whitespace_as_dataframe(str(path))
    if frame is None or frame.empty:
        return None

    records = frame.head(budget.profile_rows).to_dict(orient="records")
    table_diagnostics: list[dict[str, str]] = []
    if len(frame) > len(records):
        table_diagnostics.append(_diagnostic(
            "TABLE_PROFILE_TRUNCATED",
            f"Only the first {len(records)} self-described records were profiled",
        ))
    if text_encoding != "utf-8":
        table_diagnostics.append(_diagnostic(
            "TEXT_ENCODING_FALLBACK",
            f"Scientific text was decoded as {text_encoding}",
        ))

    lines = text.splitlines()
    metadata_text = "\n".join(
        line for line in lines if not line.strip() or line.lstrip().startswith("#")
    ).strip()
    document, _ = _document_unit_from_text(
        path,
        dataset_root,
        "txt",
        budget,
        text=metadata_text,
        complete=complete,
        text_encoding=text_encoding,
        name=f"{path.name} metadata",
    )
    table = _table_unit(
        name="records",
        locator={
            "type": "scientific_text_records",
            "delimiter": "whitespace",
            "comment_prefix": "#",
            "header_row": None,
        },
        rows=records,
        row_count=int(len(frame)),
        budget=budget,
        column_names=[str(column) for column in frame.columns],
        declared_types={
            str(column): str(dtype).upper()
            for column, dtype in frame.dtypes.items()
        },
        status="partial" if table_diagnostics else "ok",
        diagnostics=table_diagnostics,
        profile_extra={"text_encoding": text_encoding},
    )
    diagnostics = list(document.get("diagnostics", [])) + table_diagnostics
    return [document, table], diagnostics


def _profile_json(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], str | None]:
    if path.stat().st_size > budget.max_structured_bytes:
        text, complete, text_encoding = _read_bounded_text(path, budget.max_text_bytes)
        unit, detected = _document_unit_from_text(
            path,
            dataset_root,
            "json",
            budget,
            text=text,
            complete=complete,
            text_encoding=text_encoding,
        )
        diagnostic = _diagnostic(
            "JSON_SIZE_LIMIT",
            f"JSON exceeds the {budget.max_structured_bytes}-byte structured parsing budget",
        )
        unit.setdefault("diagnostics", []).append(diagnostic)
        unit["status"] = "partial"
        return [unit], [diagnostic], detected

    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        text, complete, text_encoding = _read_bounded_text(path, budget.max_text_bytes)
        unit, detected = _document_unit_from_text(
            path,
            dataset_root,
            "json",
            budget,
            text=text,
            complete=complete,
            text_encoding=text_encoding,
        )
        diagnostic = _diagnostic(
            "JSON_PARSE_ERROR",
            f"JSON parsing failed; retained as text: {type(exc).__name__}",
        )
        unit.setdefault("diagnostics", []).append(diagnostic)
        unit["status"] = "partial"
        return [unit], [diagnostic], detected

    units: list[dict[str, Any]] = []
    diagnostics: list[dict[str, str]] = []

    collections: list[tuple[str, list[dict[str, Any]]]] = []
    if isinstance(data, list) and (not data or all(isinstance(item, dict) for item in data)):
        collections.append(("", data))
    elif isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
                escaped = str(key).replace("~", "~0").replace("/", "~1")
                collections.append((f"/{escaped}", value))

    for pointer, records_data in collections:
        rows = records_data[: budget.profile_rows]
        row_count = len(records_data)
        locator = {"type": "json_pointer", "pointer": pointer}
        name = path.name if not pointer else pointer.rsplit("/", 1)[-1]
        units.append(_table_unit(
            name=name,
            locator=locator,
            rows=rows,
            row_count=row_count,
            budget=budget,
        ))

    if isinstance(data, dict):
        outline: list[dict[str, Any]] = []
        for key, value in list(data.items())[: budget.max_outline_items]:
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            locator = {"type": "json_pointer", "pointer": f"/{escaped}"}
            if isinstance(value, (list, dict)):
                hint = f"{type(value).__name__} with {len(value)} items"
            else:
                hint = _shorten(str(value), 180)
            outline.append({
                "id": _section_id(locator, str(key)),
                "level": 1,
                "title": str(key),
                "locator": locator,
                "hint": hint,
            })
        document_locator = {"type": "json_pointer", "pointer": ""}
        serialized = json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":"))
        profile = {
            "title": path.stem,
            "text_status": "structured",
            "outline": outline,
            "preview": _shorten(serialized, 400),
            "referenced_paths": _extract_referenced_paths(serialized, path, dataset_root),
        }
        units.insert(0, {
            "id": _unit_id("document", document_locator),
            "kind": "document",
            "name": path.name,
            "locator": document_locator,
            "status": "ok",
            "profile": profile,
        })

    if not units:
        locator = {"type": "json_pointer", "pointer": ""}
        preview = _shorten(json.dumps(data, ensure_ascii=False, default=str), 400)
        units.append({
            "id": _unit_id("document", locator),
            "kind": "document",
            "name": path.name,
            "locator": locator,
            "status": "ok",
            "profile": {
                "title": path.stem,
                "text_status": "structured",
                "outline": [],
                "preview": preview,
                "referenced_paths": _extract_referenced_paths(preview, path, dataset_root),
            },
        })
    return units, diagnostics, None


def _profile_jsonl(
    path: Path,
    dataset_root: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], str | None]:
    records: list[dict[str, Any]] = []
    parse_errors = 0
    complete = True
    byte_limited = False
    last_line = 0
    bytes_read = 0
    try:
        with path.open("rb") as handle:
            sampled_nonempty_lines = 0
            while True:
                remaining = budget.max_text_bytes - bytes_read
                if remaining <= 0:
                    complete = False
                    byte_limited = True
                    break
                raw_line = handle.readline(remaining + 1)
                if not raw_line:
                    break
                if len(raw_line) > remaining:
                    complete = False
                    byte_limited = True
                    break
                bytes_read += len(raw_line)
                last_line += 1
                try:
                    line = raw_line.decode("utf-8-sig")
                except UnicodeDecodeError:
                    parse_errors += 1
                    continue
                if not line.strip():
                    continue
                if sampled_nonempty_lines >= budget.profile_rows:
                    complete = False
                    break
                sampled_nonempty_lines += 1
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    parse_errors += 1
                    continue
                if isinstance(value, dict):
                    records.append(value)
                else:
                    parse_errors += 1
    except OSError as exc:
        diagnostic = _diagnostic(
            "JSONL_READ_ERROR",
            f"JSONL could not be read: {type(exc).__name__}",
            "error",
        )
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic], None

    diagnostics: list[dict[str, str]] = []
    if byte_limited:
        diagnostics.append(_diagnostic(
            "JSONL_BYTE_LIMIT",
            f"Only the first {budget.max_text_bytes} bytes were inspected",
        ))
    elif not complete:
        diagnostics.append(_diagnostic(
            "TABLE_PROFILE_TRUNCATED",
            f"Only the first {len(records)} JSONL records were profiled",
        ))
    if parse_errors:
        diagnostics.append(_diagnostic(
            "JSONL_RECORD_ERRORS",
            f"{parse_errors} sampled lines were not JSON objects",
        ))

    if records:
        locator = {
            "type": "line_range",
            "start": 1,
            "end": last_line if complete else None,
        }
        unit = _table_unit(
            name=path.name,
            locator=locator,
            rows=records,
            row_count=len(records) if complete and not parse_errors else None,
            budget=budget,
            status="partial" if diagnostics else "ok",
            diagnostics=diagnostics,
        )
        return [unit], diagnostics, None

    text, text_complete, text_encoding = _read_bounded_text(path, budget.max_text_bytes)
    unit, detected = _document_unit_from_text(
        path,
        dataset_root,
        "jsonl",
        budget,
        text=text,
        complete=text_complete,
        text_encoding=text_encoding,
    )
    if diagnostics:
        unit.setdefault("diagnostics", []).extend(diagnostics)
        unit["status"] = "partial"
    return [unit], diagnostics, detected


def _profile_parquet(
    path: Path,
    budget: ProfileBudget,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        metadata = parquet.metadata
        declared_types = {
            field.name: str(field.type)
            for field in parquet.schema_arrow
        }
        selected_columns = list(declared_types)[: budget.max_columns]
        first_batch = next(
            parquet.iter_batches(
                batch_size=budget.profile_rows,
                columns=selected_columns,
                use_threads=False,
            ),
            None,
        )
        if first_batch is not None:
            rows = pa.Table.from_batches([first_batch]).to_pylist()[: budget.profile_rows]
        else:
            rows = []
        locator = {"type": "parquet_file"}
        unit = _table_unit(
            name=path.name,
            locator=locator,
            rows=rows,
            row_count=metadata.num_rows,
            budget=budget,
            column_names=list(declared_types),
            declared_types=declared_types,
            profile_extra={"row_groups": metadata.num_row_groups},
        )
        return [unit], []
    except (ImportError, OSError, ValueError) as exc:
        diagnostic = _diagnostic(
            "PARQUET_PROFILE_ERROR",
            f"Parquet metadata could not be read: {type(exc).__name__}",
            "error",
        )
        return [_opaque_unit(path, status="error", diagnostics=[diagnostic])], [diagnostic]



