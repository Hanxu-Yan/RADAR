
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

from ...operators.physical.scientific_readers import SCIENTIFIC_ARRAY_READERS, SCIENTIFIC_TEXT_SUFFIXES, is_sp3_path
from ...operators.physical.sqlite_source import SQLITE_SUFFIXES

# Used only for cache invalidation; not part of the public Source Card schema.
_CACHE_FORMAT_VERSION = "2026-08-11.1"

DEFAULT_EXCLUDED_DIRS = frozenset({
    ".cache",
    ".git",
    ".svn",
    "__pycache__",
    "system_scratch",
})

_DELIMITED_FORMATS = {"csv", "tsv", "csv.gz", "tsv.gz"}
_EXCEL_FORMATS = {"xlsx", "xls", "xlsm"}
_DOCUMENT_FORMATS = {
    "md", "markdown", "txt", "text", "log", "rst",
    "yaml", "yml", "sql", "py", "r",
}
_HTML_FORMATS = {"html", "htm"}
_JSON_FORMATS = {"json"}
_JSONL_FORMATS = {"jsonl", "ndjson"}
_PARQUET_FORMATS = {"parquet"}
_PDF_FORMATS = {"pdf"}
_DOCX_FORMATS = {"docx"}

_IMAGE_FORMATS = {
    "png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp", "svg",
}
_AUDIO_FORMATS = {"wav", "mp3", "flac", "m4a", "aac", "ogg", "opus"}
_VIDEO_FORMATS = {"mp4", "mov", "avi", "mkv", "webm", "mpeg", "mpg"}


def _format_name(path: Path) -> str:
    name = path.name.lower()
    if is_sp3_path(path):
        return "sp3"
    if name.endswith(".csv.gz"):
        return "csv.gz"
    if name.endswith(".tsv.gz"):
        return "tsv.gz"
    return path.suffix.lower().lstrip(".") or "binary"


def _relative_posix(path: Path, root: Path) -> str:
    return PurePosixPath(path.relative_to(root).as_posix()).as_posix()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True)
class ProfileBudget:
    """Bound offline profiling volume so a Source Card does not become a copy of the data."""

    profile_rows: int = 1000
    preview_rows: int = 3
    max_text_bytes: int = 1_000_000
    max_structured_bytes: int = 16_000_000
    max_outline_items: int = 100
    max_columns: int = 256
    max_units: int = 128
    max_value_chars: int = 160
    frequent_values: int = 5

    def __post_init__(self) -> None:
        for field_name in (
            "profile_rows",
            "preview_rows",
            "max_text_bytes",
            "max_structured_bytes",
            "max_outline_items",
            "max_columns",
            "max_units",
            "max_value_chars",
            "frequent_values",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")


def _iter_source_files(
    dataset_root: Path,
    excluded_dirs: set[str],
    excluded_file: Path | None,
) -> list[Path]:
    files: list[Path] = []
    excluded_resolved = excluded_file.resolve() if excluded_file is not None else None
    for current_root, dirs, names in os.walk(dataset_root, followlinks=False):
        dirs[:] = [
            name
            for name in sorted(dirs)
            if not name.startswith(".") and name not in excluded_dirs
        ]
        for name in sorted(names):
            if name.startswith(".") or re.fullmatch(r"source_cards?_[0-9a-f]+\.jsonl", name):
                continue
            path = Path(current_root) / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.casefold() == ".zip" and not zipfile.is_zipfile(path):
                continue
            if excluded_resolved is not None and path.resolve() == excluded_resolved:
                continue
            files.append(path)
    return files


def _cache_key(
    dataset_root: Path,
    files: Sequence[Path],
    budget: ProfileBudget,
    excluded_dirs: set[str],
) -> str:
    digest = hashlib.sha256()
    config = {
        "cache_format": _CACHE_FORMAT_VERSION,
        "budget": budget.__dict__,
        "excluded_dirs": sorted(excluded_dirs),
    }
    if any(path.suffix.lower() in SCIENTIFIC_TEXT_SUFFIXES for path in files):
        config["scientific_text_schema"] = 2
    if any(path.suffix.lower() in SCIENTIFIC_ARRAY_READERS for path in files):
        config["scientific_array_schema"] = 1
    if any(is_sp3_path(path) for path in files):
        config["sp3_schema"] = 2
    if any(path.suffix.lower() in SQLITE_SUFFIXES for path in files):
        config["sqlite_schema"] = 1
    if any(path.suffix.lower() == ".zip" for path in files):
        config["zip_member_schema"] = 3
    if any(path.suffix.lower() in {
        ".xlsm", ".pptx", ".xml", ".hdr", ".dta", ".sav", ".feather",
    } for path in files):
        config["additional_formats_schema"] = 2
    digest.update((_canonical_json(config) + "\0").encode("utf-8"))
    for path in files:
        relative = _relative_posix(path, dataset_root)
        try:
            stat = path.stat()
            snapshot = f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\0"
        except OSError:
            snapshot = f"{relative}\0error\0"
        digest.update(snapshot.encode("utf-8"))
    return digest.hexdigest()[:16]


def source_card_cache_path(
    dataset_directory: str | Path,
    *,
    budget: ProfileBudget | None = None,
    exclude_dirs: Iterable[str] = (),
) -> Path:
    """Return the default Source Card cache path for the current data snapshot."""

    root = Path(dataset_directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {root}")
    budget = budget or ProfileBudget()
    excluded = set(DEFAULT_EXCLUDED_DIRS) | {name for name in exclude_dirs if name}
    files = _iter_source_files(root, excluded, None)
    key = _cache_key(root, files, budget, excluded)
    return root / ".cache" / f"source_card_{key}.jsonl"


