
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .source_card_contract import (
    _DOCUMENT_FORMATS,
    _DOCX_FORMATS,
    _HTML_FORMATS,
    _PDF_FORMATS,
    source_card_cache_path,
)


_OUTLINE_DOCUMENT_FORMATS = (
    _DOCUMENT_FORMATS | _HTML_FORMATS | _PDF_FORMATS | _DOCX_FORMATS | {"pptx", "xml", "hdr"}
)


@dataclass
class SourceColumn:
    name: str
    dtype: str
    null_count: int | None
    n_unique: int | None
    top_values: list[str] = field(default_factory=list)
    frequent_values: list[dict[str, Any]] = field(default_factory=list)
    container: dict[str, Any] = field(default_factory=dict)
    min_val: Any | None = None
    max_val: Any | None = None


@dataclass
class SourceRecord:
    """A physical file or one of its units in the source catalog."""

    file_path: str
    file_name: str
    file_type: str
    size_bytes: int
    parent_dir: str
    physical_path: str
    unit_id: str
    kind: str
    locator: dict[str, Any] = field(default_factory=dict)
    profiled_rows: int = 0
    preview_rows: list[dict[str, Any]] = field(default_factory=list)
    column_count: int | None = None
    profiled_columns: int | None = None
    n_rows: int | None = None
    n_cols: int | None = None
    columns: list[SourceColumn] = field(default_factory=list)
    ordering: list[dict[str, Any]] = field(default_factory=list)
    description: str = ""
    parsing_hints: list[str] = field(default_factory=list)
    retrieval_text: str = ""
    document_sections: list[dict[str, Any]] = field(default_factory=list)
    referenced_paths: list[str] = field(default_factory=list)
    is_governing_source: bool = False
    units_truncated: bool = False


@dataclass
class SourceCatalog:
    dataset_directory: Path
    card_path: Path
    files: list[SourceRecord]
    units: list[SourceRecord]


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _columns(profile: dict) -> list[SourceColumn]:
    columns: list[SourceColumn] = []
    for raw in profile.get("columns") or []:
        stats = raw.get("sample_stats") or {}
        frequent = stats.get("frequent_values") or []
        columns.append(SourceColumn(
            name=_text(raw.get("name")),
            dtype=_text(raw.get("dtype")).upper(),
            null_count=_optional_int(stats.get("null_count")),
            n_unique=_optional_int(stats.get("distinct_count")),
            top_values=[
                _text(item.get("value"))
                for item in frequent
                if isinstance(item, dict) and item.get("value") is not None
            ],
            frequent_values=[
                {"value": item.get("value"), "count": _optional_int(item.get("count"))}
                for item in frequent
                if isinstance(item, dict)
            ],
            container=(
                dict(stats.get("container"))
                if isinstance(stats.get("container"), dict) else {}
            ),
            min_val=stats.get("min"),
            max_val=stats.get("max"),
        ))
    return columns


def _profile_text(profile: dict, *, include_outline_hints: bool = False) -> str:
    pieces = [_text(profile.get("title")), _text(profile.get("preview"))]
    pieces.extend(_text(path) for path in profile.get("referenced_paths") or [])
    for item in profile.get("outline") or []:
        if isinstance(item, dict):
            keys = ("title", "name", "path", "key")
            if include_outline_hints:
                keys = ("title", "hint", "name", "path", "key")
            pieces.extend(
                _text(item.get(key))
                for key in keys
            )
    for row in profile.get("preview_rows") or []:
        if isinstance(row, dict):
            pieces.extend(_text(value) for value in row.values())
        else:
            pieces.append(_text(row))
    for array in profile.get("arrays") or []:
        if not isinstance(array, dict):
            continue
        pieces.extend((
            _text(array.get("name")),
            _text(array.get("dtype")),
            "x".join(map(str, array.get("shape") or [])),
        ))
    pieces.append(_text(profile.get("relational_mapping")))
    return " ".join(piece for piece in pieces if piece)


def _document_sections(profile: dict) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    for item in profile.get("outline") or []:
        if not isinstance(item, dict):
            continue
        title = _text(item.get("title"))
        if not title:
            continue
        section: dict[str, Any] = {
            "title": title,
            "hint": _text(item.get("hint")),
        }
        if identifier := _text(item.get("id")):
            section["id"] = identifier
        if (level := _optional_int(item.get("level"))) is not None:
            section["level"] = level
        if isinstance(item.get("locator"), dict):
            section["locator"] = dict(item["locator"])
        sections.append(section)
    return sections


def _project_unit(card: dict, unit: dict, *, multi_unit: bool) -> SourceRecord:
    physical_path = _text(card.get("path"))
    unit_id = _text(unit.get("id")) or "main"
    unit_name = _text(unit.get("name")) or unit_id
    profile = unit.get("profile") or {}
    hints = [_text(item) for item in unit.get("parsing_hints") or []]
    summary = _text(unit.get("summary"))
    kind = _text(unit.get("kind"))
    if unit_id.startswith(("sqlite:", "member:")):
        multi_unit = True
    file_type = _text(unit.get("format") or card.get("format")).lower()
    has_document_outline = (
        kind == "document" and file_type in _OUTLINE_DOCUMENT_FORMATS
    )
    file_path = (
        f"{physical_path}#{unit_id}" if multi_unit else physical_path
    )
    return SourceRecord(
        file_path=file_path,
        file_name=(
            f"{os.path.basename(physical_path)}#{unit_name}"
            if multi_unit else os.path.basename(physical_path)
        ),
        file_type=file_type,
        size_bytes=int(card.get("size_bytes") or 0),
        parent_dir=os.path.dirname(physical_path),
        physical_path=physical_path,
        unit_id=unit_id,
        kind=kind,
        locator=(
            dict(unit.get("locator"))
            if isinstance(unit.get("locator"), dict) else {}
        ),
        profiled_rows=int(profile.get("profiled_rows") or 0),
        preview_rows=[
            dict(row)
            for row in profile.get("preview_rows") or []
            if isinstance(row, dict)
        ],
        column_count=_optional_int(profile.get("column_count")),
        profiled_columns=_optional_int(profile.get("profiled_columns")),
        n_rows=profile.get("row_count"),
        n_cols=_optional_int(profile.get("column_count")) or len(profile.get("columns") or []),
        columns=_columns(profile),
        ordering=[
            dict(item)
            for item in profile.get("ordering") or []
            if isinstance(item, dict)
        ],
        description=summary,
        parsing_hints=hints,
        retrieval_text=" ".join(filter(None, [
            unit_name,
            summary,
            *hints,
            _profile_text(profile, include_outline_hints=has_document_outline),
        ])),
        document_sections=(
            _document_sections(profile) if has_document_outline else []
        ),
        referenced_paths=[
            _text(path) for path in profile.get("referenced_paths") or []
            if _text(path)
        ],
        is_governing_source=bool(card.get("is_governing_source", False)),
    )


def _project_file(card: dict, units: list[SourceRecord]) -> SourceRecord:
    physical_path = _text(card.get("path"))
    descriptions = list(dict.fromkeys(
        unit.description for unit in units if unit.description
    ))
    hints = list(dict.fromkeys(
        hint for unit in units for hint in unit.parsing_hints
    ))
    columns = [column for unit in units for column in unit.columns]
    sections = [
        section for unit in units for section in unit.document_sections
    ]
    referenced_paths = list(dict.fromkeys(
        path for unit in units for path in unit.referenced_paths
    ))
    locator = {}
    if len(units) == 1 and units[0].kind == "document" and units[0].file_type in {"xml", "hdr"}:
        encoding = units[0].locator.get("encoding")
        if encoding and encoding.lower() != "utf-8":
            locator["encoding"] = encoding
    return SourceRecord(
        file_path=physical_path,
        file_name=os.path.basename(physical_path),
        file_type=_text(card.get("format")).lower(),
        size_bytes=int(card.get("size_bytes") or 0),
        parent_dir=os.path.dirname(physical_path),
        physical_path=physical_path,
        unit_id="",
        kind="source",
        locator=locator,
        units_truncated=bool(card.get("units_truncated")),
        n_rows=units[0].n_rows if len(units) == 1 else None,
        n_cols=len(columns),
        columns=columns,
        description=" ".join(descriptions),
        parsing_hints=hints,
        retrieval_text=" ".join(filter(None, [
            *(unit.retrieval_text for unit in units if unit.retrieval_text),
        ])),
        document_sections=sections,
        referenced_paths=referenced_paths,
        is_governing_source=any(
            unit.is_governing_source for unit in units
        ),
    )


def load_source_catalog(
    dataset_directory: str | Path,
    card_path: str | Path | None = None,
) -> SourceCatalog:
    """Load the current Source Card cache read-only without implicitly re-profiling."""

    root = Path(dataset_directory).expanduser().resolve()
    source_path = (
        Path(card_path).expanduser().resolve()
        if card_path else source_card_cache_path(root)
    )
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source Card cache does not exist: {source_path}. "
            "Run build_source_cards first."
        )

    files: list[SourceRecord] = []
    units: list[SourceRecord] = []
    seen_paths: set[str] = set()
    with source_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            card = json.loads(line)
            physical_path = _text(card.get("path"))
            if not physical_path or physical_path in seen_paths:
                raise ValueError(
                    f"Invalid or duplicate Source Card path at line {line_number}"
                )
            seen_paths.add(physical_path)
            raw_units = card.get("units") or []
            card_units = [
                _project_unit(card, unit, multi_unit=len(raw_units) > 1)
                for unit in raw_units
            ]
            files.append(_project_file(card, card_units))
            units.extend(card_units)

    files.sort(key=lambda source: source.file_path)
    units.sort(key=lambda source: source.file_path)
    return SourceCatalog(
        dataset_directory=root,
        card_path=source_path,
        files=files,
        units=units,
    )
