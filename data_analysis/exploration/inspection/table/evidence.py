
from __future__ import annotations

import csv
import gzip
import heapq
import json
import math
import mmap
import re
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence, TextIO

from ..document.retrieval import bm25_scores, tokenize
from ...offline.source_cards.office import (
    _resolve_xlsx_rows,
    _xlsx_sample_sheet,
    _xlsx_selected_shared_strings,
    _xlsx_sheet_entries,
    _xlsx_style_kinds_and_epoch,
)
from ....operators.physical.archive_members import member_source_path
from ....operators.physical.helpers import q
from ....operators.physical.sqlite_source import open_sqlite
from ...catalog.source_catalog import SourceCatalog, SourceRecord
from .dense_retrieval import dense_text_cell_row_scores


_DELIMITED_LOCATORS = frozenset({"delimited_text", "delimited_section"})
_HEADER_SPAN_RE = re.compile(r"Header spans physical rows (\d+)-(\d+)\.")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_ISO_DATE_INTERVAL_RE = re.compile(
    r"(?:(\bfrom\b|\bbetween\b)\s+|\u4ece\s*)?"
    r"(\d{4}-\d{2}-\d{2})\s*"
    r"(\bto\b|\bthrough\b|\buntil\b|\band\b|\u81f3|\u5230)\s*"
    r"(\d{4}-\d{2}-\d{2})",
    flags=re.IGNORECASE,
)
_ISO_TEMPORAL_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"
)
_MAX_XLSX_COLUMNS = 256


@dataclass
class _RawRow:
    item: dict[str, Any]
    cells: list[Any]
    order: int


@dataclass
class _ScannedUnit:
    source: SourceRecord
    unit_order: int
    header: dict[str, Any] | None
    rows: list[_RawRow]
    scanned_rows: int
    complete: bool
    ordered_lookup: dict[str, Any] | None = None
    streaming_lookup: dict[str, Any] | None = None
    columns_truncated: bool = False
    encoding: str | None = None


@dataclass
class _Candidate:
    item: dict[str, Any]
    unit_key: str
    order: int
    priority: int
    score: float = 0.0
    is_header: bool = False


class _RecordLines:
    """Retain only the source lines consumed by csv.reader for the current record."""

    def __init__(self, handle: TextIO):
        self._handle = handle
        self.line_number = 0
        self._record_lines: list[str] = []

    def __iter__(self) -> _RecordLines:
        return self

    def __next__(self) -> str:
        line = next(self._handle)
        self.line_number += 1
        self._record_lines.append(line)
        return line

    def take_record(self) -> tuple[int, int, str]:
        start = self.line_number - len(self._record_lines) + 1
        raw_text = "".join(self._record_lines)
        self._record_lines.clear()
        return start, self.line_number, raw_text


def _resolve_path(catalog: SourceCatalog, source: SourceRecord) -> Path:
    root = catalog.dataset_directory.resolve()
    raw_path = Path(source.physical_path)
    path = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"table path leaves dataset directory: {source.physical_path!r}"
        ) from error
    return path


def _is_supported(source: SourceRecord) -> bool:
    locator_type = str(source.locator.get("type") or "")
    if locator_type in _DELIMITED_LOCATORS or locator_type == "sqlite_relation":
        return True
    return (
        locator_type == "excel_sheet"
        and (
            source.file_type in {"xlsx", "xlsm"}
            or source.physical_path.lower().endswith((".xlsx", ".xlsm"))
        )
    )


def _explicit_date_interval(
    context: str,
) -> tuple[datetime, datetime] | None:
    """Parse an explicitly written closed date interval and return a half-open datetime interval."""

    for match in _ISO_DATE_INTERVAL_RE.finditer(context):
        prefix = (match.group(1) or "").casefold()
        connector = match.group(3).casefold()
        if connector == "and" and prefix != "between":
            continue
        try:
            start = datetime.fromisoformat(match.group(2))
            end = datetime.fromisoformat(match.group(4))
        except ValueError:
            continue
        if start <= end:
            return start, end + timedelta(days=1)
    return None


def _interval_cover_units(
    context: str,
    units: Sequence[SourceRecord],
    max_units: int,
) -> list[SourceRecord]:
    """Greedily cover the interval with the fewest units using complete Source Card time ranges."""

    interval = _explicit_date_interval(context)
    if interval is None or max_units <= 0:
        return []
    target_start, target_end = interval
    ranges_by_column: dict[
        str, list[tuple[SourceRecord, datetime, datetime]]
    ] = {}
    for unit in units:
        for item in unit.ordering:
            if (
                item.get("value_type") != "datetime"
                or item.get("scope") != "full_unit"
            ):
                continue
            minimum = _iso_datetime(item.get("min"))
            maximum = _iso_datetime(item.get("max"))
            column = str(item.get("column") or "").strip().casefold()
            if (
                not column
                or minimum is None
                or maximum is None
                or maximum <= minimum
            ):
                continue
            ranges_by_column.setdefault(column, []).append((
                unit, minimum, maximum
            ))

    covers: list[list[SourceRecord]] = []
    for ranges in ranges_by_column.values():
        cursor = target_start
        selected: list[SourceRecord] = []
        selected_paths: set[str] = set()
        while cursor < target_end and len(selected) < max_units:
            eligible = [
                item for item in ranges
                if item[0].file_path not in selected_paths
                and item[1] <= cursor < item[2]
            ]
            if not eligible:
                break
            farthest_end = max(item[2] for item in eligible)
            best = min(
                (item for item in eligible if item[2] == farthest_end),
                key=lambda item: item[0].file_path,
            )
            selected.append(best[0])
            selected_paths.add(best[0].file_path)
            cursor = farthest_end
        if cursor >= target_end:
            covers.append(selected)

    if not covers:
        return []
    return min(
        covers,
        key=lambda selected: (
            len(selected),
            tuple(unit.file_path for unit in selected),
        ),
    )


def _select_units(
    context: str,
    units: Sequence[SourceRecord],
    variant_by_unit: dict[str, str],
    max_units: int,
) -> list[SourceRecord]:
    if max_units <= 0:
        return []
    interval_units = _interval_cover_units(context, units, max_units)
    scores = bm25_scores(context, [unit.retrieval_text for unit in units])
    ranked = sorted(
        range(len(units)),
        key=lambda index: (-scores[index], units[index].file_path),
    )
    if interval_units:
        selected_units = list(interval_units)
        selected_paths = {unit.file_path for unit in selected_units}
        seen_variants = {
            variant_by_unit.get(unit.file_path, "")
            for unit in selected_units
        }
        for index in ranked:
            if len(selected_units) >= max_units:
                break
            unit = units[index]
            variant = variant_by_unit.get(unit.file_path, "")
            if unit.file_path in selected_paths or variant in seen_variants:
                continue
            selected_units.append(unit)
            selected_paths.add(unit.file_path)
            seen_variants.add(variant)
        return selected_units

    selected: list[int] = []
    seen_variants: set[str] = set()
    for index in ranked:
        variant = variant_by_unit.get(units[index].file_path, "")
        if variant not in seen_variants:
            selected.append(index)
            seen_variants.add(variant)
        if len(selected) >= max_units:
            break
    for index in ranked:
        if len(selected) >= max_units:
            break
        if index not in selected:
            selected.append(index)
    return [units[index] for index in selected]


def _open_delimited(path: Path, encoding: str) -> TextIO:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, mode="rt", encoding=encoding, newline="")
    return path.open(encoding=encoding, newline="")


def _row_lexical_scores(
    context: str,
    documents: Sequence[str],
) -> list[float]:
    scores = bm25_scores(context, documents)
    anchors = {
        match.casefold() for match in _ISO_DATE_RE.findall(context)
    }
    if not anchors:
        return scores
    bonus = max(scores, default=0.0) + 1.0
    return [
        score + bonus * sum(anchor in document.casefold() for anchor in anchors)
        for score, document in zip(scores, documents)
    ]


def _top_rows(
    context: str,
    rows: Sequence[_RawRow],
    limit: int,
) -> list[_RawRow]:
    unique = {row.order: row for row in rows}
    ordered = sorted(unique.values(), key=lambda row: row.order)
    if len(ordered) <= limit:
        return ordered
    scores = _row_lexical_scores(context, [
        " ".join(str(value) for value in row.cells if value is not None)
        for row in ordered
    ])

    def rank_key(index: int) -> tuple[int, int, float, int]:
        stream_rank = ordered[index].item.get("_stream_rank") or (0, 0)
        return (
            -int(stream_rank[0]),
            -int(stream_rank[1]),
            -scores[index],
            ordered[index].order,
        )

    ranked = sorted(
        range(len(ordered)),
        key=rank_key,
    )[:limit]
    return sorted(
        (ordered[index] for index in ranked),
        key=lambda row: row.order,
    )


def _scan_delimited_once(
    path: Path,
    source: SourceRecord,
    unit_order: int,
    max_scan_rows: int,
    encoding: str,
) -> _ScannedUnit:
    locator = source.locator
    delimiter = str(locator.get("delimiter") or ",")
    section_start = int(locator.get("start") or 1)
    raw_end = locator.get("end")
    section_end = int(raw_end) if raw_end is not None else None
    raw_header = locator.get("header_row")
    header_row = int(raw_header) if raw_header is not None else None

    header: dict[str, Any] | None = None
    rows: list[_RawRow] = []
    last_data_end: int | None = None
    exhausted = False

    with _open_delimited(path, encoding) as handle:
        tracking = _RecordLines(handle)
        reader = csv.reader(tracking, delimiter=delimiter)
        for record_order, cells in enumerate(reader):
            start, end, raw_text = tracking.take_record()
            if end < section_start:
                continue
            if section_end is not None and start > section_end:
                exhausted = True
                break
            if start < section_start:
                continue
            if header_row is not None and end < header_row:
                continue

            base = {
                "source_path": source.physical_path,
                "unit_id": source.unit_id,
                "locator": {"type": "line_range", "start": start, "end": end},
                "evidence_fidelity": "verbatim_text",
                "raw_text": raw_text,
            }
            if header_row is not None and start <= header_row <= end:
                header = {
                    **base,
                    "evidence_type": "header",
                    "selection_reasons": ["schema_witness"],
                }
                continue
            if len(rows) >= max_scan_rows:
                break

            rows.append(_RawRow(
                item={**base, "evidence_type": "row"},
                cells=list(cells),
                order=record_order,
            ))
            last_data_end = end
        else:
            exhausted = True

    known_complete = (
        source.n_rows is not None
        and len(rows) >= int(source.n_rows)
    )
    section_complete = (
        section_end is not None
        and last_data_end is not None
        and last_data_end >= section_end
    )
    return _ScannedUnit(
        source=source,
        unit_order=unit_order,
        header=header,
        rows=rows,
        scanned_rows=len(rows),
        complete=exhausted or known_complete or section_complete,
        encoding=encoding,
    )


def _stream_root(word: str) -> str:
    normalized = word.casefold()
    if len(normalized) > 5 and normalized.endswith("ing"):
        return normalized[:-3]
    if len(normalized) > 4 and normalized.endswith("ily"):
        return f"{normalized[:-3]}y"
    if len(normalized) > 4 and normalized.endswith("ly"):
        return normalized[:-2]
    return normalized


def _stream_query_plan(
    source: SourceRecord,
    context: str,
) -> tuple[
    re.Pattern[str] | None,
    list[tuple[int, str]],
    list[dict[str, Any]],
]:
    """Build a verifiable scan plan from original query terms and values observed in the Source Card."""

    query_roots = {
        _stream_root(word)
        for word in re.findall(r"[^\W_]+", context, flags=re.UNICODE)
    }
    terms = {
        term.casefold()
        for term in tokenize(context)
        if not term.isdigit()
    }
    terms.update(re.findall(
        r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])",
        context,
    ))

    bound_values: list[tuple[int, str]] = []
    diagnostics: list[dict[str, Any]] = []
    for column_index, column in enumerate(source.columns):
        seen: set[str] = set()
        for item in column.frequent_values:
            raw_value = item.get("value")
            if raw_value is None:
                continue
            value = str(raw_value).strip()
            value_roots = {
                _stream_root(word)
                for word in re.findall(
                    r"[^\W_]+", value, flags=re.UNICODE
                )
            }
            normalized = value.casefold()
            if (
                normalized in seen
                or not value_roots
                or not all(
                    len(root) >= 3 and root.isalpha()
                    for root in value_roots
                )
                or not value_roots <= query_roots
            ):
                continue
            seen.add(normalized)
            bound_values.append((column_index, normalized))
            diagnostics.append({
                "column": column.name,
                "value": value,
                "match_method": "observed_value_lexical_root",
            })

    if not terms:
        return None, bound_values, diagnostics
    alternatives = "|".join(
        re.escape(term)
        for term in sorted(terms, key=lambda item: (-len(item), item))
    )
    pattern = re.compile(
        rf"(?<![^\W_])(?:{alternatives})(?![^\W_])",
        flags=re.IGNORECASE,
    )
    return pattern, bound_values, diagnostics


def _mmap_seed_rows(
    path: Path,
    source: SourceRecord,
    context: str,
    encoding: str,
    limit: int,
    lexical_pattern: re.Pattern[str] | None,
    bound_values: list[tuple[int, str]],
    bindings: list[dict[str, Any]],
) -> tuple[list[_RawRow], dict[str, Any]] | None:
    """Locate individual records with query seeds, then verify each match against CSV cells."""

    record_layout = source.locator.get("record_layout")
    if record_layout is None and any(
        item.get("record_layout") == "one_record_per_line"
        for item in source.ordering
    ):
        record_layout = "one_record_per_line"

    if (
        path.name.lower().endswith(".gz")
        or source.locator.get("type") != "delimited_text"
        or record_layout != "one_record_per_line"
    ):
        return None

    raw_seeds = [str(item["value"]) for item in bindings]
    if bound_values:
        raw_seeds.extend(re.findall(r"\b(?:19|20)\d{2}\b", context))
    else:
        raw_seeds.extend(sorted(
            set(tokenize(context)),
            key=lambda item: (-len(item), item),
        ))
    seeds: list[str] = []
    seen_seeds: set[str] = set()
    for seed in raw_seeds:
        normalized = seed.casefold()
        if normalized and normalized not in seen_seeds:
            seen_seeds.add(normalized)
            seeds.append(seed)
    if not seeds:
        return None

    delimiter = str(source.locator.get("delimiter") or ",")
    codec = "utf-8" if encoding.lower().replace("_", "-") == "utf-8-sig" else encoding
    header_cells = [column.name.casefold() for column in source.columns]
    required_columns = len({index for index, _value in bound_values})
    heap: list[tuple[int, int, int, _RawRow]] = []
    seen_offsets: set[int] = set()
    examined_candidates = 0
    parse_failures = 0
    searched_seeds: list[str] = []
    started = time.perf_counter()

    try:
        with path.open("rb") as handle, mmap.mmap(
            handle.fileno(), 0, access=mmap.ACCESS_READ
        ) as mapped:
            for seed in seeds:
                accepted = 0
                searched_seeds.append(seed)
                variants = dict.fromkeys((
                    seed,
                    seed.casefold(),
                    seed.upper(),
                    seed.title(),
                ))
                for variant in variants:
                    try:
                        encoded = variant.encode(codec)
                    except (LookupError, UnicodeError):
                        continue
                    cursor = 0
                    while accepted < limit:
                        position = mapped.find(encoded, cursor)
                        if position < 0:
                            break
                        cursor = position + max(1, len(encoded))
                        start = mapped.rfind(b"\n", 0, position) + 1
                        stop = mapped.find(b"\n", position)
                        stop = len(mapped) if stop < 0 else stop + 1
                        if start in seen_offsets:
                            continue
                        seen_offsets.add(start)
                        examined_candidates += 1
                        try:
                            raw_text = bytes(mapped[start:stop]).decode(encoding)
                            cells = next(csv.reader(
                                [raw_text],
                                delimiter=delimiter,
                                strict=True,
                            ))
                        except (
                            UnicodeError,
                            csv.Error,
                            StopIteration,
                        ):
                            parse_failures += 1
                            continue
                        if (
                            header_cells
                            and [
                                str(value).strip().casefold()
                                for value in cells[:len(header_cells)]
                            ] == header_cells
                        ):
                            continue
                        matched_columns = [
                            column_index
                            for column_index, value in bound_values
                            if column_index < len(cells)
                            and str(cells[column_index]).strip().casefold()
                            == value
                        ]
                        if len(matched_columns) < required_columns:
                            continue
                        lexical_matches = 0
                        if lexical_pattern is not None:
                            lexical_matches = len({
                                _stream_root(match.group(0))
                                for match in lexical_pattern.finditer(raw_text)
                            })
                        if not matched_columns and not lexical_matches:
                            continue
                        accepted += 1
                        row = _RawRow(
                            item={
                                "source_path": source.physical_path,
                                "unit_id": source.unit_id,
                                "locator": {
                                    "type": "byte_range",
                                    "start": start,
                                    "end": stop,
                                },
                                "evidence_type": "row",
                                "evidence_fidelity": "verbatim_text",
                                "raw_text": raw_text,
                                "_stream_rank": (
                                    len(matched_columns),
                                    lexical_matches,
                                ),
                                "_stream_columns": matched_columns,
                            },
                            cells=list(cells),
                            order=start,
                        )
                        rank = (
                            len(matched_columns),
                            lexical_matches,
                            -start,
                        )
                        entry = (*rank, row)
                        if len(heap) < limit:
                            heapq.heappush(heap, entry)
                        elif rank > heap[0][:3]:
                            heapq.heapreplace(heap, entry)
                if not bound_values and heap:
                    break
    except (OSError, ValueError):
        return None

    if parse_failures and not heap:
        return None
    rows = sorted((entry[3] for entry in heap), key=lambda row: row.order)
    return rows, {
        "status": "used",
        "method": "query_dependent_stream",
        "engine": "mmap_seed",
        "scope": "full_selected_unit",
        "examined_candidates": examined_candidates,
        "returned_rows": len(rows),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "seed_values": searched_seeds,
        "bound_values": bindings,
    }


def _stream_unit_rows(
    path: Path,
    source: SourceRecord,
    context: str,
    encoding: str,
    limit: int,
) -> tuple[list[_RawRow], dict[str, Any]]:
    """Find a small number of source records matching the query in the selected unit."""

    lexical_pattern, bound_values, bindings = _stream_query_plan(
        source, context
    )
    if limit <= 0 or (lexical_pattern is None and not bound_values):
        return [], {
            "status": "not_applicable",
            "method": "query_dependent_stream",
            "scope": "full_selected_unit",
            "reason": "empty_query_or_limit",
        }

    mmap_result = _mmap_seed_rows(
        path,
        source,
        context,
        encoding,
        limit,
        lexical_pattern,
        bound_values,
        bindings,
    )
    if mmap_result is not None:
        return mmap_result

    locator = source.locator
    delimiter = str(locator.get("delimiter") or ",")
    section_start = int(locator.get("start") or 1)
    raw_end = locator.get("end")
    section_end = int(raw_end) if raw_end is not None else None
    raw_header = locator.get("header_row")
    header_row = int(raw_header) if raw_header is not None else None
    heap: list[tuple[int, int, int, _RawRow]] = []
    scanned_rows = 0
    started = time.perf_counter()

    try:
        with _open_delimited(path, encoding) as handle:
            tracking = _RecordLines(handle)
            reader = csv.reader(tracking, delimiter=delimiter)
            for record_order, cells in enumerate(reader):
                start, end, raw_text = tracking.take_record()
                if end < section_start:
                    continue
                if section_end is not None and start > section_end:
                    break
                if start < section_start:
                    continue
                if header_row is not None and end < header_row:
                    continue
                if header_row is not None and start <= header_row <= end:
                    continue

                scanned_rows += 1
                matched_columns = [
                    column_index
                    for column_index, value in bound_values
                    if column_index < len(cells)
                    and str(cells[column_index]).strip().casefold() == value
                ]
                verified_matches = len(matched_columns)
                lexical_matches = 0
                if lexical_pattern is not None:
                    lexical_matches = len({
                        _stream_root(match.group(0))
                        for match in lexical_pattern.finditer(raw_text)
                    })
                if not verified_matches and not lexical_matches:
                    continue

                row = _RawRow(
                    item={
                        "source_path": source.physical_path,
                        "unit_id": source.unit_id,
                        "locator": {
                            "type": "line_range",
                            "start": start,
                            "end": end,
                        },
                        "evidence_type": "row",
                        "evidence_fidelity": "verbatim_text",
                        "raw_text": raw_text,
                        "_stream_rank": (verified_matches, lexical_matches),
                        "_stream_columns": matched_columns,
                    },
                    cells=list(cells),
                    order=record_order,
                )
                rank = (verified_matches, lexical_matches, -record_order)
                entry = (*rank, row)
                if len(heap) < limit:
                    heapq.heappush(heap, entry)
                elif rank > heap[0][:3]:
                    heapq.heapreplace(heap, entry)
    except (OSError, UnicodeError, csv.Error, ValueError, re.error) as error:
        return [], {
            "status": "unavailable",
            "method": "query_dependent_stream",
            "scope": "full_selected_unit",
            "scanned_rows": scanned_rows,
            "error_type": type(error).__name__,
        }

    rows = sorted(
        (entry[3] for entry in heap),
        key=lambda row: row.order,
    )
    return rows, {
        "status": "used",
        "method": "query_dependent_stream",
        "engine": "csv_records",
        "scope": "full_selected_unit",
        "scanned_rows": scanned_rows,
        "returned_rows": len(rows),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "bound_values": bindings,
    }


def _iso_datetime(value: Any) -> datetime | None:
    text = str(value).strip()
    if not _ISO_TEMPORAL_RE.fullmatch(text):
        return None
    try:
        return datetime.fromisoformat(
            f"{text}T00:00:00" if len(text) == 10 else text.replace(" ", "T")
        )
    except ValueError:
        return None


def _ordered_date_plan(
    source: SourceRecord,
    context: str,
) -> tuple[dict[str, Any] | None, list[datetime]]:
    anchors = list(dict.fromkeys(
        datetime.fromisoformat(match.group(0))
        for match in _ISO_DATE_RE.finditer(context)
    ))
    best: dict[str, Any] | None = None
    best_anchors: list[datetime] = []
    for item in source.ordering:
        if (
            item.get("value_type") != "datetime"
            or item.get("scope") != "full_unit"
            or item.get("record_layout") != "one_record_per_line"
            or item.get("direction") not in {"ascending", "descending"}
        ):
            continue
        minimum = _iso_datetime(item.get("min"))
        maximum = _iso_datetime(item.get("max"))
        if minimum is None or maximum is None:
            continue
        eligible = [
            anchor for anchor in anchors
            if minimum <= anchor <= maximum
        ]
        if len(eligible) > len(best_anchors):
            best = item
            best_anchors = eligible
    return best, best_anchors


def _mapped_line(
    mapped: mmap.mmap,
    position: int,
) -> tuple[int, int, bytes] | None:
    if position < 0 or position >= len(mapped):
        return None
    start = mapped.rfind(b"\n", 0, position) + 1
    newline = mapped.find(b"\n", position)
    stop = len(mapped) if newline < 0 else newline + 1
    if start >= stop:
        return None
    return start, stop, bytes(mapped[start:stop])


def _ordered_row_at(
    mapped: mmap.mmap,
    *,
    target: datetime,
    column_index: int,
    direction: str,
    delimiter: str,
    encoding: str,
) -> tuple[int, int, str, list[str], datetime] | None:
    low = 0
    high = len(mapped)
    candidate: tuple[int, int, str, list[str], datetime] | None = None
    while low < high:
        line = _mapped_line(mapped, (low + high) // 2)
        if line is None:
            break
        start, stop, raw = line
        try:
            raw_text = raw.decode(encoding)
            cells = next(csv.reader([raw_text], delimiter=delimiter))
        except (UnicodeError, csv.Error, StopIteration):
            return None
        value = (
            _iso_datetime(cells[column_index])
            if column_index < len(cells) else None
        )
        if value is None:
            low = stop
            continue
        move_right = (
            value < target if direction == "ascending" else value > target
        )
        if move_right:
            low = stop
        else:
            candidate = (start, stop, raw_text, cells, value)
            high = start
    return candidate


def _seek_ordered_dates(
    path: Path,
    source: SourceRecord,
    context: str,
    max_rows: int,
    encoding: str,
) -> tuple[list[_RawRow], dict[str, Any] | None]:
    if (
        max_rows <= 0
        or path.name.lower().endswith(".gz")
        or source.locator.get("type") != "delimited_text"
    ):
        return [], None
    ordering, anchors = _ordered_date_plan(source, context)
    if ordering is None or not anchors:
        return [], None

    column_index = int(ordering["column_index"])
    delimiter = str(source.locator.get("delimiter") or ",")
    located: list[str] = []
    rows: list[_RawRow] = []
    seen_offsets: set[int] = set()
    try:
        with path.open("rb") as handle, mmap.mmap(
            handle.fileno(), 0, access=mmap.ACCESS_READ
        ) as mapped:
            for anchor in anchors:
                match = _ordered_row_at(
                    mapped,
                    target=anchor,
                    column_index=column_index,
                    direction=str(ordering["direction"]),
                    delimiter=delimiter,
                    encoding=encoding,
                )
                if match is None or match[4].date() != anchor.date():
                    continue
                start, stop, raw_text, cells, _value = match
                located.append(anchor.date().isoformat())
                if start in seen_offsets:
                    continue
                seen_offsets.add(start)
                rows.append(_RawRow(
                    item={
                        "source_path": source.physical_path,
                        "unit_id": source.unit_id,
                        "locator": {
                            "type": "byte_range",
                            "start": start,
                            "end": stop,
                        },
                        "evidence_type": "row",
                        "evidence_fidelity": "verbatim_text",
                        "raw_text": raw_text,
                        "_ordered_anchor": anchor.date().isoformat(),
                    },
                    cells=cells,
                    order=max_rows + len(rows),
                ))
    except (OSError, ValueError):
        return [], {
            "status": "unavailable",
            "column": ordering.get("column"),
            "eligible_dates": [anchor.date().isoformat() for anchor in anchors],
            "located_dates": [],
        }

    return rows, {
        "status": "used",
        "column": ordering.get("column"),
        "eligible_dates": [anchor.date().isoformat() for anchor in anchors],
        "located_dates": located,
    }


def _scan_delimited(
    path: Path,
    source: SourceRecord,
    unit_order: int,
    max_scan_rows: int,
    context: str,
) -> _ScannedUnit:
    try:
        scan = _scan_delimited_once(
            path,
            source,
            unit_order,
            max_scan_rows,
            "utf-8-sig",
        )
    except UnicodeDecodeError:
        scan = _scan_delimited_once(
            path,
            source,
            unit_order,
            max_scan_rows,
            "latin-1",
        )
    ordered_rows, lookup = _seek_ordered_dates(
        path,
        source,
        context,
        max_scan_rows,
        scan.encoding or "utf-8-sig",
    )
    if ordered_rows:
        scan.rows = _top_rows(
            context,
            [*scan.rows, *ordered_rows],
            max_scan_rows,
        )
    elif not scan.complete:
        streamed_rows, streaming_lookup = _stream_unit_rows(
            path,
            source,
            context,
            scan.encoding or "utf-8-sig",
            20,
        )
        if streamed_rows:
            scan.rows = _top_rows(
                context,
                [*scan.rows, *streamed_rows],
                max_scan_rows,
            )
        scan.streaming_lookup = streaming_lookup
    scan.ordered_lookup = lookup
    return scan


def _header_span(source: SourceRecord) -> tuple[int, int] | None:
    raw_start = source.locator.get("header_row")
    header_rows = source.locator.get("header_rows")
    if isinstance(header_rows, list):
        rows = [
            int(row) for row in header_rows
            if isinstance(row, int) and not isinstance(row, bool) and row > 0
        ]
        if rows:
            return min(rows), max(rows)
    if raw_start is None:
        return None
    start = int(raw_start)
    end = start
    for hint in source.parsing_hints:
        match = _HEADER_SPAN_RE.search(hint)
        if match and int(match.group(1)) == start:
            end = int(match.group(2))
            break
    return start, end


def _column_label(index: int) -> str:
    label = ""
    value = index + 1
    while value:
        value, remainder = divmod(value - 1, 26)
        label = chr(ord("A") + remainder) + label
    return label


def _json_value(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _decoded_rows(
    rows: Sequence[tuple[int, Sequence[Any]]],
) -> list[dict[str, Any]]:
    return [
        {
            "row": row_number,
            "cells": [
                {"column": _column_label(index), "value": _json_value(value)}
                for index, value in enumerate(values)
                if value is not None
            ],
        }
        for row_number, values in rows
    ]


def _scan_sqlite(path: Path, source: SourceRecord, unit_order: int, max_rows: int) -> _ScannedUnit:
    relation = source.locator["relation"]
    columns = [column.name for column in source.columns]
    with open_sqlite(path) as db:
        keys = [name for (name,) in db.execute(
            "SELECT name FROM pragma_table_xinfo(?) WHERE pk > 0 ORDER BY pk", (relation,)
        )]
        selection = ", ".join(map(q, columns))
        cursor = db.execute(f"SELECT {selection} FROM {q(relation)} LIMIT ?", (max_rows + 1,))
        records = cursor.fetchall()
    rows = []
    for ordinal, values in enumerate(records[:max_rows], 1):
        cells = {col: _json_value(v) for col, v in zip(columns, values)}
        locator = {**source.locator, "type": "sqlite_record", "observed_ordinal": ordinal}
        if keys and all(key in cells for key in keys):
            locator["primary_key"] = {key: cells[key] for key in keys}
        rows.append(_RawRow(
            item={"source_path": source.physical_path, "unit_id": source.unit_id,
                  "locator": locator, "evidence_type": "row",
                  "evidence_fidelity": "source_decoded_cells", "decoded_rows": [cells]},
            cells=list(cells.values()), order=ordinal,
        ))
    return _ScannedUnit(source, unit_order, None, rows, len(rows), len(records) <= max_rows,
                        columns_truncated=len(columns) < (source.column_count or 0))


def _scan_xlsx(
    path: Path,
    source: SourceRecord,
    unit_order: int,
    max_scan_rows: int,
) -> _ScannedUnit:
    sheet_name = str(source.locator.get("sheet") or "")
    header_span = _header_span(source)
    header_end = header_span[1] if header_span else 0
    max_rows = max(1, header_end + max_scan_rows + 1)
    with zipfile.ZipFile(path) as archive:
        sheets = dict(_xlsx_sheet_entries(archive))
        if sheet_name not in sheets:
            raise KeyError(f"worksheet not found: {sheet_name}")
        styles, date_1904 = _xlsx_style_kinds_and_epoch(archive)
        raw_rows, row_numbers, complete, shared_ids, columns_truncated = (
            _xlsx_sample_sheet(
                archive,
                sheets[sheet_name],
                max_rows,
                _MAX_XLSX_COLUMNS,
                styles,
                date_1904,
            )
        )
        shared_strings = _xlsx_selected_shared_strings(archive, shared_ids)
        resolved_rows, _unresolved = _resolve_xlsx_rows(raw_rows, shared_strings)

    numbered_rows = list(zip(row_numbers, resolved_rows))
    header: dict[str, Any] | None = None
    if header_span:
        header_rows = [
            (number, row)
            for number, row in numbered_rows
            if header_span[0] <= number <= header_span[1]
        ]
        if header_rows:
            header = {
                "source_path": source.physical_path,
                "unit_id": source.unit_id,
                "locator": {
                    "type": "excel_row_range",
                    "sheet": sheet_name,
                    "start": header_rows[0][0],
                    "end": header_rows[-1][0],
                },
                "evidence_type": "header",
                "evidence_fidelity": "source_decoded_cells",
                "selection_reasons": ["schema_witness"],
                "decoded_rows": _decoded_rows(header_rows),
            }

    data_rows = [
        (number, row)
        for number, row in numbered_rows
        if not header_span or number > header_span[1]
    ][:max_scan_rows]
    rows = [
        _RawRow(
            item={
                "source_path": source.physical_path,
                "unit_id": source.unit_id,
                "locator": {
                    "type": "excel_row_range",
                    "sheet": sheet_name,
                    "start": number,
                    "end": number,
                },
                "evidence_type": "row",
                "evidence_fidelity": "source_decoded_cells",
                "decoded_rows": _decoded_rows([(number, values)]),
            },
            cells=list(values),
            order=number,
        )
        for number, values in data_rows
    ]
    known_complete = source.n_rows is not None and len(rows) >= int(source.n_rows)
    return _ScannedUnit(
        source=source,
        unit_order=unit_order,
        header=header,
        rows=rows,
        scanned_rows=len(rows),
        complete=complete or known_complete,
        columns_truncated=columns_truncated,
    )


def _source_column_name(source: SourceRecord, index: int) -> str:
    if index < len(source.columns):
        return source.columns[index].name
    return _column_label(index)


def _cell_value_key(value: Any) -> str:
    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _lexical_cell_index(
    context: str,
    scan: _ScannedUnit,
    row_index: int,
) -> int | None:
    row = scan.rows[row_index]
    indices = [
        index
        for index, value in enumerate(row.cells)
        if value is not None and str(value).strip()
    ]
    scores = bm25_scores(context, [
        f"{_source_column_name(scan.source, index)}: {row.cells[index]}"
        for index in indices
    ])
    positive = [index for index, score in enumerate(scores) if score > 0.0]
    if not positive:
        return None
    return indices[max(positive, key=lambda index: (scores[index], -index))]


def _unit_candidates(
    scan: _ScannedUnit,
    context: str,
) -> tuple[list[_Candidate], dict[str, Any], list[dict[str, Any]]]:
    candidates: list[_Candidate] = []
    unit_key = scan.source.file_path
    base_order = scan.unit_order * 1_000_000
    if scan.header is not None:
        candidates.append(_Candidate(
            item=scan.header,
            unit_key=unit_key,
            order=base_order - 1,
            priority=2,
            is_header=True,
        ))
    if not scan.rows:
        return candidates, {
            "status": "not_applicable",
            "method": "bge_small_text_cells",
            "text_cells": 0,
        }, []

    documents = [
        " ".join(str(value) for value in row.cells if value is not None)
        for row in scan.rows
    ]
    lexical_scores = _row_lexical_scores(context, documents)
    has_ordered_witness = any(
        row.item.get("_ordered_anchor") for row in scan.rows
    )
    has_stream_witness = any(
        row.item.get("_stream_rank") for row in scan.rows
    )
    if has_ordered_witness or has_stream_witness:
        dense_scores = None
        dense_matches = None
        dense_diagnostic = {
            "status": "not_applicable",
            "method": "bge_small_text_cells",
            "text_cells": 0,
            "reason": (
                "verified_ordered_lookup"
                if has_ordered_witness
                else "verified_stream_lookup"
            ),
        }
    else:
        dense_scores, dense_matches, dense_diagnostic = (
            dense_text_cell_row_scores(
                context,
                [(column.name, column.dtype) for column in scan.source.columns],
                [row.cells for row in scan.rows],
            )
        )

    lexical_ranked = sorted(
        (index for index, score in enumerate(lexical_scores) if score > 0.0),
        key=lambda index: (-lexical_scores[index], scan.rows[index].order),
    )
    scores = lexical_scores
    dense_ranked: list[int] = []
    if dense_scores is not None:
        dense_ranked = sorted(
            (
                index
                for index, score in enumerate(dense_scores)
                if math.isfinite(score) and score > 0.0
            ),
            key=lambda index: (-dense_scores[index], scan.rows[index].order),
        )
        scores = [0.0] * len(scan.rows)
        for rank, index in enumerate(lexical_ranked[:20], 1):
            scores[index] += 1.0 / (60 + rank)
        for rank, index in enumerate(dense_ranked[:20], 1):
            scores[index] += 1.0 / (60 + rank)

    ranked_matches = sorted(
        (index for index, score in enumerate(scores) if score > 0.0),
        key=lambda index: (-scores[index], scan.rows[index].order),
    )
    ordered_matches = [
        index for index, row in enumerate(scan.rows)
        if row.item.get("_ordered_anchor")
    ]
    stream_ranked = sorted(
        (
            index for index, row in enumerate(scan.rows)
            if row.item.get("_stream_rank")
        ),
        key=lambda index: (
            -int(scan.rows[index].item["_stream_rank"][0]),
            -int(scan.rows[index].item["_stream_rank"][1]),
            scan.rows[index].order,
        ),
    )
    matched = ordered_matches or stream_ranked[:3] or ranked_matches[:3]
    lexical_matches = set(lexical_ranked[:20])
    semantic_matches = set(dense_ranked[:20])
    reasons_by_index: dict[int, list[str]] = {}
    for index in matched:
        reasons: list[str] = []
        if index in lexical_matches:
            reasons.append("query_match")
        if index in semantic_matches:
            reasons.append("semantic_match")
        if scan.rows[index].item.get("_ordered_anchor"):
            reasons.append("ordered_lookup")
        if scan.rows[index].item.get("_stream_columns"):
            reasons.append("verified_value_match")
        elif scan.rows[index].item.get("_stream_rank"):
            reasons.append("stream_match")
        reasons_by_index[index] = reasons

    if not matched:
        item = dict(scan.rows[0].item)
        item.pop("_stream_rank", None)
        item.pop("_stream_columns", None)
        item["selection_reasons"] = ["representative_row"]
        item["relevance_score"] = 0.0
        candidates.append(_Candidate(
            item=item,
            unit_key=unit_key,
            order=base_order + scan.rows[0].order,
            priority=1,
        ))
        return candidates, dense_diagnostic, []

    seed_groups: list[dict[str, Any]] = []
    seed_by_key: dict[tuple[int, str], int] = {}
    unanchored: list[int] = []
    for index in matched:
        dense_match = (
            dense_matches[index]
            if dense_matches is not None and index in semantic_matches
            else None
        )
        stream_columns = scan.rows[index].item.get("_stream_columns") or []
        if dense_match is not None:
            column_index = dense_match
        elif stream_columns:
            column_index = int(stream_columns[0])
        else:
            column_index = _lexical_cell_index(context, scan, index)
        if column_index is None or column_index >= len(scan.rows[index].cells):
            unanchored.append(index)
            continue

        value = scan.rows[index].cells[column_index]
        key = (column_index, _cell_value_key(value))
        group_index = seed_by_key.get(key)
        if group_index is None:
            seed_by_key[key] = len(seed_groups)
            seed_groups.append({
                "seed_index": index,
                "column_index": column_index,
                "value": value,
                "score": scores[index],
                "retrieved_seed_rows": 1,
                "expansion_id": (
                    f"unit_{scan.unit_order + 1}_seed_{len(seed_groups) + 1}"
                ),
            })
        else:
            seed_groups[group_index]["retrieved_seed_rows"] += 1

    def add_row(
        index: int,
        selection_reasons: list[str],
        score: float,
        expansion_id: str | None = None,
    ) -> None:
        item = dict(scan.rows[index].item)
        item.pop("_ordered_anchor", None)
        item.pop("_stream_rank", None)
        item.pop("_stream_columns", None)
        item["selection_reasons"] = selection_reasons
        item["relevance_score"] = round(score, 6)
        if expansion_id:
            item["expansion_ids"] = [expansion_id]
        candidates.append(_Candidate(
            item=item,
            unit_key=unit_key,
            order=base_order + scan.rows[index].order,
            priority=0,
            score=score,
        ))

    for group in seed_groups:
        index = group["seed_index"]
        add_row(
            index,
            [*reasons_by_index[index], "group_seed"],
            group["score"],
            group["expansion_id"],
        )
    for index in unanchored:
        add_row(index, reasons_by_index[index], scores[index])

    expansions: list[dict[str, Any]] = []
    for group in seed_groups:
        column_index = group["column_index"]
        value_key = _cell_value_key(group["value"])
        observed_matches = sum(
            column_index < len(row.cells)
            and _cell_value_key(row.cells[column_index]) == value_key
            for row in scan.rows
        )
        expansion_id = group["expansion_id"]
        retrieved = group["retrieved_seed_rows"]
        expansions.append({
            "expansion_id": expansion_id,
            "source_path": scan.source.physical_path,
            "unit_id": scan.source.unit_id,
            "column": _source_column_name(scan.source, column_index),
            "matched_value": _json_value(group["value"]),
            "match_method": "exact_cell_value",
            "retrieved_seed_rows": retrieved,
            "deduplicated_seed_rows": retrieved - 1,
            "observed_matched_rows": observed_matches,
            "scan_complete": scan.complete,
        })

    return candidates, dense_diagnostic, expansions


def _item_chars(item: dict[str, Any]) -> int:
    if "raw_text" in item:
        return len(str(item["raw_text"]))
    return len(json.dumps(
        item.get("decoded_rows") or [],
        ensure_ascii=False,
        default=str,
    ))


def _pack(
    candidates: Sequence[_Candidate],
    max_items: int,
    max_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    header_by_unit = {
        candidate.unit_key: index
        for index, candidate in enumerate(candidates)
        if candidate.is_header
    }
    ranked = sorted(
        range(len(candidates)),
        key=lambda index: (
            candidates[index].priority,
            -candidates[index].score,
            candidates[index].order,
        ),
    )
    selected: set[int] = set()
    used_chars = 0
    for index in ranked:
        additions: list[int] = []
        candidate = candidates[index]
        if not candidate.is_header:
            header_index = header_by_unit.get(candidate.unit_key)
            if header_index is not None and header_index not in selected:
                additions.append(header_index)
        if index not in selected:
            additions.append(index)
        additions = [item for item in additions if item not in selected]
        added_chars = sum(_item_chars(candidates[item].item) for item in additions)
        if len(selected) + len(additions) > max_items:
            continue
        if used_chars + added_chars > max_chars:
            continue
        selected.update(additions)
        used_chars += added_chars

    omitted = set(range(len(candidates))) - selected
    matching = {
        index
        for index, candidate in enumerate(candidates)
        if {
            "query_match",
            "semantic_match",
            "verified_value_match",
            "stream_match",
        }
        & set(candidate.item.get("selection_reasons", []))
    }
    ordered = sorted(selected, key=lambda index: candidates[index].order)
    return [candidates[index].item for index in ordered], {
        "status": "complete" if not omitted else (
            "empty" if not selected else "partial"
        ),
        "max_evidence_items": max_items,
        "max_evidence_chars": max_chars,
        "used_evidence_chars": used_chars,
        "candidate_items": len(candidates),
        "selected_items": len(selected),
        "omitted_items": len(omitted),
        "oversized_items": sum(
            _item_chars(candidates[index].item) > max_chars
            for index in omitted
        ),
        "matching_rows": len(matching),
        "omitted_matching_rows": len(matching - selected),
    }


def acquire_table_evidence(
    context: str,
    units: Sequence[SourceRecord],
    catalog: SourceCatalog,
    variant_by_unit: dict[str, str],
    *,
    max_selected_units: int = 4,
    max_scan_rows: int = 2000,
    max_evidence_items: int = 12,
    max_evidence_chars: int = 6000,
) -> dict[str, Any]:
    """Scan a small number of selected table units and return untruncated source witnesses."""

    if min(
        max_selected_units,
        max_scan_rows,
        max_evidence_items,
        max_evidence_chars,
    ) < 0:
        raise ValueError("table evidence limits must be non-negative")
    supported = [unit for unit in units if _is_supported(unit)]
    selected_units = _select_units(
        context,
        supported,
        variant_by_unit,
        max_selected_units,
    )
    scans: list[_ScannedUnit] = []
    failures: list[dict[str, Any]] = []
    for unit_order, source in enumerate(selected_units):
        try:
            with member_source_path(_resolve_path(catalog, source), source.locator) as path:
                if str(source.locator.get("type") or "") in _DELIMITED_LOCATORS:
                    scan = _scan_delimited(
                        path,
                        source,
                        unit_order,
                        max_scan_rows,
                        context,
                    )
                elif source.locator.get("type") == "sqlite_relation":
                    scan = _scan_sqlite(path, source, unit_order, max_scan_rows)
                else:
                    scan = _scan_xlsx(path, source, unit_order, max_scan_rows)
            scans.append(scan)
        except Exception as error:
            failures.append({
                "source_path": source.physical_path,
                "unit_id": source.unit_id,
                "locator": dict(source.locator),
                "error_type": type(error).__name__,
            })

    candidates: list[_Candidate] = []
    dense_diagnostics: list[dict[str, Any]] = []
    expansions: list[dict[str, Any]] = []
    for scan in scans:
        unit_candidates, diagnostic, unit_expansions = _unit_candidates(
            scan, context
        )
        candidates.extend(unit_candidates)
        expansions.extend(unit_expansions)
        dense_diagnostics.append({
            "source_path": scan.source.physical_path,
            "unit_id": scan.source.unit_id,
            **diagnostic,
        })
    evidence, packing = _pack(
        candidates,
        max_evidence_items,
        max_evidence_chars,
    )
    shown_by_expansion = Counter(
        expansion_id
        for item in evidence
        for expansion_id in item.get("expansion_ids", [])
    )
    for expansion in expansions:
        shown = shown_by_expansion[expansion["expansion_id"]]
        expansion["shown_rows"] = shown
        expansion["omitted_observed_rows"] = max(
            0, expansion["observed_matched_rows"] - shown
        )
    unsupported = [unit for unit in units if not _is_supported(unit)]
    streaming_used = sum(
        (scan.streaming_lookup or {}).get("status") == "used"
        for scan in scans
    )
    coverage = {
        "n_candidate_units": len(units),
        "n_supported_units": len(supported),
        "n_selected_units": len(selected_units),
        "n_inspected_units": len(scans),
        "n_failed_units": len(failures),
        "n_unsupported_units": len(unsupported),
        "n_omitted_supported_units": len(supported) - len(selected_units),
        "scanned_rows": sum(scan.scanned_rows for scan in scans),
        "candidate_rows": sum(len(scan.rows) for scan in scans),
        "full_unit_streaming_units": streaming_used,
        "ordered_date_targets": sum(
            len((scan.ordered_lookup or {}).get("eligible_dates", []))
            for scan in scans
        ),
        "located_ordered_date_targets": sum(
            len((scan.ordered_lookup or {}).get("located_dates", []))
            for scan in scans
        ),
        "units": [
            {
                "source_path": scan.source.physical_path,
                "unit_id": scan.source.unit_id,
                "locator": dict(scan.source.locator),
                "status": "complete" if scan.complete else "sampled",
                "scanned_rows": scan.scanned_rows,
                "candidate_rows": len(scan.rows),
                "ordered_lookup": scan.ordered_lookup,
                "streaming_lookup": scan.streaming_lookup,
                "known_total_rows": scan.source.n_rows,
                "columns_truncated": scan.columns_truncated,
                "encoding": scan.encoding,
            }
            for scan in scans
        ],
        "failures": failures,
        "unsupported": [
            {
                "source_path": unit.physical_path,
                "unit_id": unit.unit_id,
                "locator": dict(unit.locator),
            }
            for unit in unsupported
        ],
    }
    dense_ok = sum(
        diagnostic.get("status") == "ok"
        for diagnostic in dense_diagnostics
    )
    dense_unavailable = sum(
        diagnostic.get("status") == "unavailable"
        for diagnostic in dense_diagnostics
    )
    if dense_ok:
        dense_status = "partial" if dense_unavailable else "ok"
    elif dense_unavailable:
        dense_status = "unavailable"
    else:
        dense_status = "not_applicable"
    retrieval = {
        "lexical": "query_dependent_stream+bm25" if streaming_used else "bm25",
        "fusion": "rrf" if dense_ok else "bm25_only",
        "dense": {
            "status": dense_status,
            "n_used_units": dense_ok,
            "n_unavailable_units": dense_unavailable,
            "cache_hits": sum(
                diagnostic.get("cache") == "hit"
                for diagnostic in dense_diagnostics
            ),
            "cache_misses": sum(
                diagnostic.get("cache") in {"miss", "rebuild"}
                for diagnostic in dense_diagnostics
            ),
            "units": dense_diagnostics,
        },
    }

    complete = (
        len(scans) == len(units)
        and not failures
        and all(scan.complete and not scan.columns_truncated for scan in scans)
        and packing["status"] == "complete"
    )
    status = "complete" if complete else (
        "partial" if evidence else (
            "unavailable" if supported else "unsupported"
        )
    )
    return {
        "raw_inspection": {
            "status": status,
            "coverage": coverage,
            "packing": packing,
            "retrieval": retrieval,
            "expansions": expansions,
        },
        "raw_evidence": evidence,
    }
