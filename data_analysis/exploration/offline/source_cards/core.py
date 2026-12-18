
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

from ...catalog.source_card_contract import ProfileBudget, _canonical_json


_MAX_HEADER_ROW = 6
_HEADER_SAMPLE_ROWS = _MAX_HEADER_ROW + 2
_MAX_CONTAINER_PROFILE_ITEMS = 256
_MISSING_TEXT_TOKENS = frozenset({"na", "n/a", "null", "none", "nan", "missing"})


def _diagnostic(code: str, message: str, severity: str = "warning") -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def _dedupe_diagnostics(
    diagnostics: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for diagnostic in diagnostics:
        key = (
            diagnostic.get("code", ""),
            diagnostic.get("severity", ""),
            diagnostic.get("message", ""),
        )
        if key not in seen:
            result.append(diagnostic)
            seen.add(key)
    return result




def _unit_id(kind: str, locator: dict[str, Any]) -> str:
    digest = hashlib.sha256(_canonical_json(locator).encode("utf-8")).hexdigest()[:12]
    return f"{kind}:{digest}"


def _section_id(locator: dict[str, Any], title: str) -> str:
    payload = {"locator": locator, "title": title}
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:12]
    return f"section:{digest}"


def _shorten(text: str, limit: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 1)].rstrip() + "…"


def _python_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float, date, datetime)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    return value



def _is_missing(value: Any) -> bool:
    """Recognize only objects with explicit missing-value semantics; each format interprets string tokens itself."""

    value = _python_scalar(value)
    if value is None:
        return True
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    if isinstance(value, float):
        return not math.isfinite(value)
    try:
        marker = value != value
        return isinstance(marker, bool) and marker
    except Exception:
        return False


def _bounded_structure(value: Any, depth: int = 0, max_chars: int = 120) -> Any:
    if depth >= 2:
        try:
            length = len(value)
        except TypeError:
            length = None
        return f"<{type(value).__name__}:{length if length is not None else '?'}>"
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 10:
                result["__truncated__"] = f"{len(value) - 10} more keys"
                break
            result[_shorten(str(key), 80)] = _bounded_structure(
                item, depth + 1, max_chars
            )
        return result
    if isinstance(value, (list, tuple)):
        result = [
            _bounded_structure(item, depth + 1, max_chars)
            for item in value[:10]
        ]
        if len(value) > 10:
            result.append(f"<{len(value) - 10} more items>")
        return result
    return _safe_value(value, max_chars)


def _safe_value(value: Any, max_chars: int) -> Any:
    value = _python_scalar(value)
    if _is_missing(value):
        return None
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        return _shorten(value, max_chars)
    if isinstance(value, (list, tuple, dict)):
        try:
            compact = json.dumps(
                _bounded_structure(value, max_chars=max_chars),
                ensure_ascii=False,
                default=str,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            compact = str(value)
        return _shorten(compact, max_chars)
    return _shorten(str(value), max_chars)



def _preview_value(value: Any, max_chars: int) -> Any:
    """Preserve the structural LIST type while keeping the preview size bounded."""

    value = _python_scalar(value)
    if isinstance(value, (list, tuple)):
        return _bounded_structure(value, max_chars=max_chars)
    return _safe_value(value, max_chars)


def _json_ready(value: Any, max_chars: int = 1000) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item, max_chars) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item, max_chars) for item in value]
    return _safe_value(value, max_chars)


def _cell_text(value: Any) -> str:
    value = _python_scalar(value)
    if _is_missing(value):
        return ""
    return str(value).strip()


def _is_numeric_text(value: str) -> bool:
    text = value.strip().replace(",", "").replace("$", "").replace("%", "")
    if not text:
        return False
    try:
        float(text)
        return True
    except ValueError:
        return False


def _is_identifier_like(value: str) -> bool:
    text = value.strip()
    if not text or " " in text or len(text) > 48:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]*", text))


def _clean_row(row: Sequence[Any]) -> list[str]:
    values = [_cell_text(value) for value in row]
    while values and not values[-1]:
        values.pop()
    return values


def _trim_trailing_empty_cells(row: Sequence[Any]) -> list[Any]:
    """Styled empty cells must not expand a worksheet's semantic width."""
    values = list(row)
    while values and not _cell_text(values[-1]):
        values.pop()
    return values


def _unique_column_names(values: Sequence[Any]) -> list[str]:
    result: list[str] = []
    used: set[str] = set()
    for index, value in enumerate(values, start=1):
        base = _shorten(_cell_text(value), 256) or f"column_{index}"
        candidate = base
        suffix = 1
        while candidate.casefold() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        result.append(candidate)
        used.add(candidate.casefold())
    return result


def _select_header_row(rows: Sequence[Sequence[Any]]) -> int | None:
    """Select headers conservatively; when uncertain, prefer headerless parsing so the first data row is not consumed."""

    raw_sample = [_clean_row(row) for row in rows[:_HEADER_SAMPLE_ROWS]]
    positions = [index for index, row in enumerate(raw_sample) if any(row)]
    if not positions:
        return None
    sample = [raw_sample[index] for index in positions]

    max_width = max(len(row) for row in sample)
    first = sample[0]
    # CSV-exported unnamed index: the first header cell is empty, and the
    # first cell in subsequent rows is a numeric index.
    if (
        len(sample) >= 3
        and len(first) == max_width
        and not first[0]
        and all(first[1:])
        and all(_is_identifier_like(value) for value in first[1:])
        and all(
            len(row) == max_width and _is_numeric_text(row[0])
            for row in sample[1:4]
        )
    ):
        return positions[0]
    if max_width == 1:
        values = [row[0] for row in sample[:4] if row]
        if len(values) >= 3 and all(_is_numeric_text(value) for value in values):
            return None
        if len(values) >= 3 and all(_is_identifier_like(value) for value in values):
            known_headers = {
                "id", "sample_id", "name", "gene", "symbol", "value", "code", "key",
            }
            return positions[0] if values[0].casefold() in known_headers else None
        if len(values) >= 2 and not _is_numeric_text(values[0]) and all(
            _is_numeric_text(value) for value in values[1:]
        ):
            return positions[0]
        return None

    non_empty_rows = [row for row in sample[:4] if any(row)]
    if len(non_empty_rows) >= 3 and all(
        len(row) == max_width and all(value and _is_numeric_text(value) for value in row)
        for row in non_empty_rows
    ):
        return None

    known_headers = {
        "id", "name", "first", "last", "city", "country", "state", "date",
        "year", "value", "type", "code", "key", "description", "amount",
        "status", "category", "symbol", "gene", "merchant", "timestamp", "sample_id",
    }
    first_terms = {value.casefold() for value in first if value}
    if (
        len(non_empty_rows) >= 3
        and not (first_terms & known_headers)
        and all(len(row) == max_width for row in non_empty_rows)
        and all(_is_identifier_like(value) for row in non_empty_rows for value in row)
    ):
        return None

    def score(row: Sequence[str]) -> float:
        non_empty = [value for value in row if value]
        if not non_empty or all(_is_numeric_text(value) for value in non_empty):
            return 0.0
        if len(non_empty) < max(2, math.ceil(max_width * 0.7)):
            return 0.0
        return len(non_empty) / max_width

    base_score = score(sample[0])
    best_index = 0
    best_score = base_score
    for index in range(1, min(len(sample), _MAX_HEADER_ROW + 1)):
        candidate_score = score(sample[index])
        if candidate_score < 0.7:
            continue
        # Preamble descriptions or unit rows may span multiple columns; accept
        # them when they are clearly sparser than the candidate header.
        prior_is_preamble = all(
            sum(bool(value) for value in row) / max_width
            <= candidate_score - 0.2
            for row in sample[:index]
        )
        following = next((row for row in sample[index + 1:] if any(row)), None)
        following_is_dense = following is not None and (
            sum(bool(value) for value in following) / max_width >= 0.7
        )
        if prior_is_preamble and (following_is_dense or following is None):
            if candidate_score > best_score:
                best_index = index
                best_score = candidate_score

    if best_index > 0 and best_score - base_score >= 0.2:
        return positions[best_index]
    return positions[0]


def _select_excel_header_band(
    rows: Sequence[Sequence[Any]],
    row_numbers: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Recognize a two-row Excel header only with strong evidence; otherwise retain the single-row candidate."""

    cleaned = [_clean_row(row) for row in rows[:_HEADER_SAMPLE_ROWS]]
    positions = [index for index, row in enumerate(cleaned) if any(row)]
    if not positions:
        return ()
    width = max(len(cleaned[index]) for index in positions)
    if width >= 3:
        for upper_index, lower_index in zip(positions, positions[1:]):
            upper = cleaned[upper_index] + [""] * (width - len(cleaned[upper_index]))
            lower = cleaned[lower_index] + [""] * (width - len(cleaned[lower_index]))
            upper_count = sum(bool(value) for value in upper)
            lower_count = sum(bool(value) for value in lower)
            upper_density = upper_count / width
            lower_density = lower_count / width
            union_density = sum(bool(a or b) for a, b in zip(upper, lower)) / width

            upper_row = (
                int(row_numbers[upper_index])
                if row_numbers is not None and upper_index < len(row_numbers)
                else upper_index + 1
            )
            lower_row = (
                int(row_numbers[lower_index])
                if row_numbers is not None and lower_index < len(row_numbers)
                else lower_index + 1
            )
            if lower_row != upper_row + 1:
                continue
            if not (0.2 <= upper_density < 0.7 <= lower_density < 0.95):
                continue
            if union_density < 0.9:
                continue
            if not any(value and not _is_numeric_text(value) for value in upper):
                continue
            preceding = [cleaned[index] for index in positions if index < upper_index]
            if any(sum(bool(value) for value in row) / width >= 0.5 for row in preceding):
                continue
            following = next(
                (cleaned[index] for index in positions if index > lower_index),
                None,
            )
            if following is None or sum(bool(value) for value in following) / width < 0.7:
                continue
            return (upper_index, lower_index)

    selected = _select_header_row(rows)
    return (selected,) if selected is not None else ()


def _column_names_look_suspicious(names: Sequence[str]) -> bool:
    """Act as an acceptance gate: suspicious schemas fall back to positional evidence without automatic repair."""

    if len(names) < 3:
        return False
    placeholders = sum(
        bool(re.match(r"^column_?\d+(?:_\d+)?$", name, re.I))
        or name.startswith("Unnamed:")
        for name in names
    )
    # Duplicate headers are losslessly renamed to Tag/Tag_1; they indicate a
    # wide table rather than an invalid schema. One placeholder is usually an
    # unnamed index, while several placeholders make the structure suspect.
    return placeholders >= 2 and placeholders / len(names) >= 0.3


def _trailing_footer_marker(rows: Sequence[Sequence[Any]]) -> bool:
    """Report only explicit trailing Source/Note markers; do not guess or remove footers."""

    for row in reversed(rows[-10:]):
        values = [_cell_text(value) for value in row if _cell_text(value)]
        if not values:
            continue
        first = values[0].casefold()
        if re.match(r"^(?:source|sources|note|notes|footnote)\s*:", first):
            return True
    return False



def _header_inference_evidence(
    rows: Sequence[Sequence[Any]],
    header_index: int | None,
    row_numbers: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """Return low-confidence evidence only when the sample cannot distinguish a header from the first data row."""

    cleaned = [_clean_row(row) for row in rows[:_HEADER_SAMPLE_ROWS]]
    positions = [index for index, row in enumerate(cleaned) if any(row)]
    if not positions:
        return None
    candidate_index = header_index if header_index is not None else positions[0]
    if candidate_index >= len(cleaned):
        return None
    candidate = cleaned[candidate_index]
    following = [
        cleaned[index]
        for index in positions
        if index > candidate_index and any(cleaned[index])
    ][:4]
    if not candidate:
        return None

    known_headers = {
        "id", "name", "first", "last", "city", "country", "state", "date",
        "year", "value", "type", "code", "key", "description", "amount",
        "status", "category", "symbol", "gene", "merchant", "timestamp", "sample_id",
    }
    known_hits = sum(value.casefold() in known_headers for value in candidate if value)
    candidate_all_numeric = all(_is_numeric_text(value) for value in candidate if value)
    numeric_contrast = 0
    for column_index, value in enumerate(candidate):
        body_values = [
            row[column_index]
            for row in following
            if column_index < len(row) and row[column_index]
        ]
        if value and not _is_numeric_text(value) and body_values and all(
            _is_numeric_text(body) for body in body_values
        ):
            numeric_contrast += 1

    if header_index is None and candidate_all_numeric:
        ambiguous = False
    elif header_index is not None and (known_hits or numeric_contrast):
        ambiguous = False
    else:
        ambiguous = True
    if not ambiguous:
        return None

    physical_row = candidate_index + 1
    if row_numbers is not None and candidate_index < len(row_numbers):
        physical_row = int(row_numbers[candidate_index])
    return {
        "decision": "present" if header_index is not None else "absent",
        "confidence": "low",
        "candidate_row": physical_row,
        "candidate_values": [_safe_value(value, 120) for value in candidate],
    }


def _delimited_table_sections(
    rows: Sequence[Sequence[Any]],
    *,
    complete: bool,
) -> list[tuple[int, int, list[Sequence[Any]], str, bool, int | None]]:
    """Split composite delimited files and promote only sections with stable headers to table units."""

    blocks: list[tuple[int, int, list[Sequence[Any]], bool]] = []
    start: int | None = None
    for index, row in enumerate(rows):
        if any(_cell_text(value) for value in row):
            if start is None:
                start = index
            continue
        if start is not None:
            blocks.append((start, index - 1, list(rows[start:index]), True))
            start = None
    if start is not None:
        blocks.append((start, len(rows) - 1, list(rows[start:]), complete))

    strong_headers: dict[int, tuple[str, int]] = {}
    titled_count = 0
    for start, _end, block, _block_complete in blocks:
        cleaned = [_clean_row(row) for row in block]
        if len(cleaned) < 3:
            continue
        width = max((len(row) for row in cleaned), default=0)
        if width < 2:
            continue

        header_index: int | None = None
        for candidate in range(min(_MAX_HEADER_ROW + 1, len(cleaned) - 2)):
            header_values = [value for value in cleaned[candidate] if value]
            if len(header_values) < 2 or len(header_values) / width < 0.6:
                continue
            dense_body = [
                row for row in cleaned[candidate + 1:]
                if sum(bool(value) for value in row) / width >= 0.6
            ]
            if len(dense_body) < 2:
                continue
            if _header_inference_evidence(cleaned, candidate) is None:
                header_index = candidate
                break
        if header_index is None:
            continue

        header_values = [value for value in cleaned[header_index] if value]
        title = header_values[0]
        if header_index == 1:
            title_values = [value for value in cleaned[0] if value]
            if len(title_values) == 1 and not _is_numeric_text(title_values[0]):
                title = title_values[0]
                titled_count += 1
        strong_headers[start] = (title, header_index)

    # Require at least two independent title-header-data blocks before
    # classifying a file as a composite table.
    if titled_count < 2:
        return []

    sections: list[
        tuple[int, int, list[Sequence[Any]], str, bool, int | None]
    ] = []
    for start, end, block, block_complete in blocks:
        strong = strong_headers.get(start)
        if strong is None:
            continue

        title, header_index = strong
        sections.append((
            start, end, block, title, block_complete, header_index,
        ))
    return sections

def _infer_dtype(values: Sequence[Any]) -> str:
    present = [_python_scalar(value) for value in values if not _is_missing(value)]
    if not present:
        return "UNKNOWN"
    if all(isinstance(value, bool) for value in present):
        return "BOOLEAN"
    if all(isinstance(value, int) and not isinstance(value, bool) for value in present):
        return "INTEGER"
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in present):
        return "DOUBLE"
    if all(isinstance(value, (date, datetime)) for value in present):
        return "TIMESTAMP"
    if all(isinstance(value, dict) for value in present):
        return "STRUCT"
    if all(isinstance(value, (list, tuple)) for value in present):
        return "LIST"
    if all(isinstance(value, str) for value in present):
        stripped = [value.strip() for value in present]
        if all(re.fullmatch(r"[+-]?\d+", value) for value in stripped):
            if any(re.fullmatch(r"[+-]?0\d+", value) for value in stripped):
                return "VARCHAR"
            return "INTEGER"
        try:
            for value in stripped:
                float(value)
            return "DOUBLE"
        except (TypeError, ValueError, OverflowError):
            return "VARCHAR"
    return "MIXED"

def _container_profile(
    values: Sequence[Any], budget: ProfileBudget,
) -> dict[str, Any] | None:
    """Generate bounded, query-independent container evidence for a one-level LIST."""

    if not values or not all(isinstance(value, (list, tuple)) for value in values):
        return None

    containers = [list(value) for value in values]
    lengths = Counter(len(value) for value in containers)
    container_counts: Counter[str] = Counter()
    container_values: dict[str, Any] = {}
    element_occurrences: Counter[str] = Counter()
    element_containers: Counter[str] = Counter()
    element_values: dict[str, Any] = {}
    profiled_elements = 0
    truncated_containers = 0

    for container in containers:
        truncated = len(container) > _MAX_CONTAINER_PROFILE_ITEMS
        if truncated:
            truncated_containers += 1
        else:
            key = hashlib.sha256(
                json.dumps(
                    container,
                    ensure_ascii=False,
                    default=str,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            container_counts[key] += 1
            container_values.setdefault(
                key,
                _bounded_structure(container, max_chars=budget.max_value_chars),
            )

        seen_elements: set[str] = set()
        for element in container[:_MAX_CONTAINER_PROFILE_ITEMS]:
            key = hashlib.sha256(
                json.dumps(
                    element,
                    ensure_ascii=False,
                    default=str,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            element_values.setdefault(
                key, _preview_value(element, budget.max_value_chars)
            )
            element_occurrences[key] += 1
            seen_elements.add(key)
            profiled_elements += 1
        for key in seen_elements:
            element_containers[key] += 1

    frequent_containers = sorted(
        container_counts.items(), key=lambda item: (-item[1], item[0])
    )[: budget.frequent_values]
    frequent_elements = sorted(
        element_containers,
        key=lambda key: (-element_containers[key], -element_occurrences[key], key),
    )[: budget.frequent_values]
    frequent_lengths = sorted(
        lengths.items(), key=lambda item: (-item[1], item[0])
    )[: budget.frequent_values]

    return {
        "distinct_count": (
            len(container_counts) if truncated_containers == 0 else None
        ),
        "frequent_values": [
            {"value": container_values[key], "count": count}
            for key, count in frequent_containers
        ],
        "container": {
            "empty_count": lengths.get(0, 0),
            "length_min": min(lengths),
            "length_max": max(lengths),
            "length_frequent_values": [
                {"value": length, "count": count}
                for length, count in frequent_lengths
            ],
            "element_distinct_count": (
                len(element_values) if truncated_containers == 0 else None
            ),
            "frequent_elements": [
                {
                    "value": element_values[key],
                    "container_count": element_containers[key],
                    "occurrence_count": element_occurrences[key],
                }
                for key in frequent_elements
            ],
            "profiled_element_count": profiled_elements,
            "truncated_container_count": truncated_containers,
        },
    }



def _column_profile(
    name: str,
    values: Sequence[Any],
    budget: ProfileBudget,
    declared_dtype: str | None = None,
) -> dict[str, Any]:
    dtype = declared_dtype or _infer_dtype(values)
    null_count = sum(1 for value in values if _is_missing(value))
    present_values = [
        _python_scalar(value)
        for value in values
        if not _is_missing(value)
    ]
    scalar_values = [
        value
        for value in present_values
        if not isinstance(value, (dict, list, tuple, bytes))
    ]
    stats: dict[str, Any] = {"null_count": null_count, "distinct_count": 0}
    if scalar_values:
        canonical_to_value: dict[str, Any] = {}
        counts: Counter[str] = Counter()
        for value in scalar_values:
            safe = _safe_value(value, budget.max_value_chars)
            key = hashlib.sha256(
                json.dumps(value, ensure_ascii=False, default=str, sort_keys=True).encode("utf-8")
            ).hexdigest()
            canonical_to_value.setdefault(key, safe)
            counts[key] += 1
        stats["distinct_count"] = len(counts)
        frequent = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[
            : budget.frequent_values
        ]
        stats["frequent_values"] = [
            {"value": canonical_to_value[key], "count": count}
            for key, count in frequent
        ]

        normalized_dtype = dtype.upper()
        integer_dtype = (
            normalized_dtype in {"INTEGER", "BIGINT", "SMALLINT", "TINYINT"}
            or bool(re.fullmatch(r"U?INT(?:8|16|32|64)?", normalized_dtype))
        )
        decimal_dtype = normalized_dtype.startswith("DECIMAL")
        floating_dtype = (
            normalized_dtype in {"DOUBLE", "FLOAT", "REAL"}
            or bool(re.fullmatch(r"FLOAT(?:16|32|64)?", normalized_dtype))
        )
        if integer_dtype:
            try:
                integer_values: list[int] = []
                for value in scalar_values:
                    if isinstance(value, float) and not value.is_integer():
                        raise ValueError("non-integral value in integer column")
                    integer_values.append(int(value))
                stats["min"] = min(integer_values)
                stats["max"] = max(integer_values)
            except (TypeError, ValueError, OverflowError):
                pass
        elif decimal_dtype:
            try:
                decimal_values = [Decimal(str(value)) for value in scalar_values]
                if all(value.is_finite() for value in decimal_values):
                    stats["min"] = str(min(decimal_values))
                    stats["max"] = str(max(decimal_values))
                    stats["numeric_encoding"] = "decimal_string"
            except (InvalidOperation, TypeError, ValueError):
                pass
        elif floating_dtype:
            try:
                numeric_values = [float(value) for value in scalar_values]
                if numeric_values and all(math.isfinite(value) for value in numeric_values):
                    stats["min"] = min(numeric_values)
                    stats["max"] = max(numeric_values)
            except (TypeError, ValueError, OverflowError):
                pass
    elif (container := _container_profile(present_values, budget)) is not None:
        stats.update(container)
    elif present_values:
        stats["distinct_count"] = None

    return {"name": name, "dtype": dtype, "sample_stats": stats}


def _fit_column_names(
    names: Sequence[str], rows: Sequence[Sequence[Any]],
) -> tuple[list[str], bool]:
    result = list(names)
    original_width = len(result)
    max_width = max((len(row) for row in rows), default=original_width)
    used = {name.casefold() for name in result}
    for index in range(original_width + 1, max_width + 1):
        candidate = f"column_{index}"
        suffix = 1
        while candidate.casefold() in used:
            candidate = f"column_{index}_{suffix}"
            suffix += 1
        result.append(candidate)
        used.add(candidate.casefold())
    return result, max_width > original_width



def _records_from_rows(
    names: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    empty_strings_are_null: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for values in rows:
        if not any(_cell_text(value) for value in values):
            continue
        record: dict[str, Any] = {}
        for index, name in enumerate(names):
            value = values[index] if index < len(values) else None
            if empty_strings_are_null and isinstance(value, str) and value == "":
                value = None
            record[name] = value
        records.append(record)
    return records


def _table_lexical_evidence(
    rows: Sequence[dict[str, Any]],
    names: Sequence[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """Preserve lexemes and report leading-zero or missing tokens only with strong contextual support."""

    leading_zero_columns: list[str] = []
    missing_tokens: dict[str, list[str]] = {}
    for name in names:
        sampled_values = [
            _python_scalar(value)
            for row in rows
            if not _is_missing(value := row.get(name))
        ]
        texts = [
            value.strip()
            for value in sampled_values
            if isinstance(value, str) and value.strip()
        ]
        if any(re.fullmatch(r"[+-]?0\d+", value) for value in texts):
            leading_zero_columns.append(name)

        tokens = sorted({
            value
            for value in texts
            if value.casefold() in _MISSING_TEXT_TOKENS
        })
        if not tokens:
            continue
        token_keys = {token.casefold() for token in tokens}
        ordinary_values = [
            value
            for value in sampled_values
            if not (
                isinstance(value, str)
                and value.strip().casefold() in token_keys
            )
        ]
        numeric = sum(
            (
                isinstance(value, (int, float, Decimal))
                and not isinstance(value, bool)
            )
            or (isinstance(value, str) and _is_numeric_text(value))
            for value in ordinary_values
        )
        if len(ordinary_values) >= 3 and numeric / len(ordinary_values) >= 0.8:
            missing_tokens[name] = tokens
    return leading_zero_columns, missing_tokens


def _table_unit(
    *,
    name: str,
    locator: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    row_count: int | None,
    budget: ProfileBudget,
    column_names: Sequence[str] | None = None,
    declared_types: dict[str, str] | None = None,
    status: str = "ok",
    diagnostics: Sequence[dict[str, str]] = (),
    profile_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    all_names: list[str] = []
    for column in list(column_names or ()) + list((declared_types or {}).keys()):
        if column not in all_names:
            all_names.append(column)
    for row in rows:
        for column in row:
            if column not in all_names:
                all_names.append(column)

    names = all_names[: budget.max_columns]
    unit_diagnostics = list(diagnostics)
    if len(all_names) > len(names):
        unit_diagnostics.append(_diagnostic(
            "COLUMN_PROFILE_TRUNCATED",
            f"Profiled {len(names)} of {len(all_names)} columns",
        ))
    columns = [
        _column_profile(
            column,
            [row.get(column) for row in rows],
            budget,
            (declared_types or {}).get(column),
        )
        for column in names
    ]
    preview = [
        {
            key: _preview_value(row.get(key), budget.max_value_chars)
            for key in names
        }
        for row in rows[: budget.preview_rows]
    ]
    profile: dict[str, Any] = {
        "row_count": row_count,
        "profiled_rows": len(rows),
        "columns": columns,
        "preview_rows": preview,
    }
    leading_zero_columns, missing_tokens = _table_lexical_evidence(rows, names)
    if leading_zero_columns:
        profile["leading_zero_columns"] = leading_zero_columns
        unit_diagnostics.append(_diagnostic(
            "LEADING_ZERO_TEXT",
            "Leading-zero numeric lexemes were preserved as text",
        ))
    if missing_tokens:
        profile["suspected_missing_tokens"] = missing_tokens
        unit_diagnostics.append(_diagnostic(
            "MISSING_VALUE_TOKEN_CANDIDATE",
            "Text tokens appeared inside otherwise numeric-like sampled columns",
        ))
    if len(all_names) > len(names):
        profile["column_count"] = len(all_names)
        profile["profiled_columns"] = len(names)
    if profile_extra:
        profile.update(profile_extra)
    unit_status = status
    if unit_status == "ok" and unit_diagnostics:
        unit_status = "partial"
    unit = {
        "id": _unit_id("table", locator),
        "kind": "table",
        "name": _shorten(name, 256),
        "locator": locator,
        "status": unit_status,
        "profile": profile,
    }
    if unit_diagnostics:
        unit["diagnostics"] = unit_diagnostics
    return unit


def _opaque_unit(
    path: Path,
    *,
    kind: str = "opaque",
    status: str = "unsupported",
    diagnostics: Sequence[dict[str, str]] = (),
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    locator = {"type": "file"}
    unit = {
        "id": _unit_id(kind, locator),
        "kind": kind,
        "name": path.name,
        "locator": locator,
        "status": status,
        "profile": profile or {},
    }
    if diagnostics:
        unit["diagnostics"] = list(diagnostics)
    return unit



