
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def _relative_unit_path(file_path: str, dataset_dir: str) -> str | None:
    base, separator, fragment = str(file_path).partition("#")
    path = Path(base)
    if not path.is_absolute():
        return str(file_path)
    try:
        relative = path.resolve().relative_to(Path(dataset_dir).resolve()).as_posix()
    except (OSError, ValueError):
        return None
    return f"{relative}#{fragment}" if separator else relative


def lookup_source_record(
    records: Mapping[str, Any] | None,
    file_path: str,
    dataset_dir: str,
) -> Any | None:
    """Accept either a relative or absolute unit path and return the corresponding SourceRecord."""

    if not records:
        return None
    candidates = [str(file_path)]
    relative = _relative_unit_path(str(file_path), dataset_dir)
    if relative and relative not in candidates:
        candidates.append(relative)
    for candidate in candidates:
        record = records.get(candidate)
        if record is not None:
            return record
    return None


def physical_path_for_record(record: Any, dataset_dir: str) -> str:
    """Resolve SourceRecord.physical_path to an absolute file path."""

    path = Path(str(record.physical_path))
    if not path.is_absolute():
        path = Path(dataset_dir) / path
    return str(path)

