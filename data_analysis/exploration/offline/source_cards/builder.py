
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

from ....terminal import source_progress
from ...catalog.source_card_contract import (
    DEFAULT_EXCLUDED_DIRS,
    ProfileBudget,
    _AUDIO_FORMATS,
    _DELIMITED_FORMATS,
    _DOCUMENT_FORMATS,
    _DOCX_FORMATS,
    _EXCEL_FORMATS,
    _HTML_FORMATS,
    _IMAGE_FORMATS,
    _JSONL_FORMATS,
    _JSON_FORMATS,
    _PARQUET_FORMATS,
    _PDF_FORMATS,
    _VIDEO_FORMATS,
    _cache_key,
    _canonical_json,
    _format_name,
    _iter_source_files,
    _relative_posix,
)
from .core import (
    _diagnostic,
    _json_ready,
    _opaque_unit,
    _shorten,
    _unit_id,
)
from .office import (
    _profile_docx,
    _profile_excel,
    _profile_html,
    _profile_media,
    _profile_pdf,
)
from .scientific import _profile_scientific_relation
from ....operators.physical.format_readers import STAT_FORMATS
from ....operators.physical.xml_source import is_xml_header
from .additional import profile_feather, profile_presentation, profile_statistics, profile_xml
from .archive import profile_zip
from .sqlite import profile_sqlite
from ....operators.physical.sqlite_source import is_sqlite_source
from .projection import _project_source_card
from .text import (
    _document_unit_from_text,
    _looks_like_delimited_table,
    _profile_delimited,
    _profile_json,
    _profile_jsonl,
    _profile_parquet,
    _profile_self_described_scientific_text,
    _read_bounded_text,
    _read_bounded_utf8_text,
)


def build_source_card(
    path: str | Path,
    dataset_root: str | Path,
    *,
    budget: ProfileBudget | None = None,
) -> dict[str, Any]:
    """Build a Source Card for one physical file."""

    budget = budget or ProfileBudget()
    root = Path(dataset_root).resolve()
    source_path = Path(path).resolve()
    relative_path = _relative_posix(source_path, root)
    stat = source_path.stat()
    format_name = _format_name(source_path)
    detected_format: str | None = None
    archive_units = None
    units_truncated = False

    try:
        scientific_profile = _profile_scientific_relation(
            source_path, budget, format_name,
        )
        if scientific_profile is not None:
            units, diagnostics = scientific_profile
        elif source_path.suffix.lower() in STAT_FORMATS:
            units = [profile_statistics(source_path, budget)]
        elif format_name == "feather":
            units = [profile_feather(source_path, budget)]
        elif format_name == "pptx":
            units = [profile_presentation(source_path, root, budget)]
        elif format_name == "xml" or is_xml_header(source_path):
            units = [profile_xml(source_path, root, budget)]
        elif is_sqlite_source(source_path):
            units, units_truncated = profile_sqlite(source_path, budget)
            diagnostics = []
        elif format_name == "zip":
            archive_units, units_truncated = profile_zip(source_path, budget, build_source_card)
            units, diagnostics = [_opaque_unit(source_path)], []
        elif format_name in _DELIMITED_FORMATS:
            units, diagnostics = _profile_delimited(
                source_path,
                budget,
                format_name=format_name,
            )
        elif format_name in _EXCEL_FORMATS:
            units, diagnostics = _profile_excel(source_path, root, budget)
        elif format_name in _JSON_FORMATS:
            units, diagnostics, detected_format = _profile_json(source_path, root, budget)
        elif format_name in _JSONL_FORMATS:
            units, diagnostics, detected_format = _profile_jsonl(source_path, root, budget)
        elif format_name in _PARQUET_FORMATS:
            units, diagnostics = _profile_parquet(source_path, budget)
        elif format_name in _HTML_FORMATS:
            units, diagnostics = _profile_html(source_path, root, budget)
        elif format_name in _PDF_FORMATS:
            units, diagnostics = _profile_pdf(source_path, root, budget)
        elif format_name in _DOCX_FORMATS:
            units, diagnostics = _profile_docx(source_path, root, budget)
        elif format_name in _DOCUMENT_FORMATS:
            if format_name in {"txt", "text", "log"}:
                sample, complete, text_encoding = _read_bounded_text(
                    source_path, budget.max_text_bytes
                )
                scientific_profile = _profile_self_described_scientific_text(
                    source_path,
                    root,
                    budget,
                    sample,
                    complete,
                    text_encoding,
                )
                if scientific_profile is not None:
                    units, diagnostics = scientific_profile
                elif (delimiter := _looks_like_delimited_table(sample)) is not None:
                    units, diagnostics = _profile_delimited(
                        source_path,
                        budget,
                        forced_delimiter=delimiter,
                        format_name=format_name,
                    )
                else:
                    unit, detected_format = _document_unit_from_text(
                        source_path,
                        root,
                        format_name,
                        budget,
                        text=sample,
                        complete=complete,
                        text_encoding=text_encoding,
                    )
                    units = [unit]
                    diagnostics = list(unit.get("diagnostics", []))
            else:
                unit, detected_format = _document_unit_from_text(
                    source_path, root, format_name, budget
                )
                units = [unit]
                diagnostics = list(unit.get("diagnostics", []))
        elif format_name in _IMAGE_FORMATS | _AUDIO_FORMATS | _VIDEO_FORMATS:
            units, diagnostics = _profile_media(source_path, format_name)
        else:
            utf8_text = _read_bounded_utf8_text(
                source_path, budget.max_text_bytes,
            )
            if utf8_text is not None:
                text, complete, text_encoding = utf8_text
                unit, detected_format = _document_unit_from_text(
                    source_path,
                    root,
                    format_name,
                    budget,
                    text=text,
                    complete=complete,
                    text_encoding=text_encoding,
                )
                units = [unit]
                diagnostics = list(unit.get("diagnostics", []))
            else:
                diagnostic = _diagnostic(
                    "FORMAT_UNSUPPORTED",
                    f"No Source Card profiler is registered for .{format_name}",
                )
                units = [_opaque_unit(source_path, diagnostics=[diagnostic])]
                diagnostics = [diagnostic]
    except Exception as exc:
        diagnostic = _diagnostic(
            "PROFILE_ERROR",
            f"Profiling failed without dropping the file: {type(exc).__name__}: {_shorten(str(exc), 200)}",
            "error",
        )
        units = [_opaque_unit(source_path, status="error", diagnostics=[diagnostic])]
        diagnostics = [diagnostic]

    if len(units) > budget.max_units:
        omitted = len(units) - budget.max_units
        units = units[: budget.max_units]
        diagnostics.append(_diagnostic(
            "UNITS_TRUNCATED",
            f"Omitted {omitted} units beyond the limit of {budget.max_units}",
        ))
    for unit in units:
        scoped_locator = {"path": relative_path, "locator": unit.get("locator", {})}
        unit["id"] = _unit_id(str(unit.get("kind", "unit")), scoped_locator)

    source_changed = False
    try:
        after_stat = source_path.stat()
        source_changed = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
        ) != (
            after_stat.st_dev,
            after_stat.st_ino,
            after_stat.st_size,
            after_stat.st_mtime_ns,
        )
    except OSError:
        source_changed = True
    if source_changed:
        diagnostics.append(_diagnostic(
            "SOURCE_CHANGED_DURING_PROFILE",
            "The file changed while it was being profiled; sampled facts are not reliable",
            "error",
        ))

    if source_changed:
        raise OSError("source changed while it was being profiled")

    card = {
        "path": relative_path,
        "format": format_name,
        "size_bytes": stat.st_size,
        "units": units,
    }
    public_card = _json_ready(_project_source_card(card))
    if archive_units:
        public_card["units"] = archive_units
    if units_truncated:
        public_card["units_truncated"] = True
        public_card["units"][-1].setdefault("parsing_hints", []).append(
            "Additional source units were omitted at the profiling limit."
        )
    return public_card


def build_source_cards(
    dataset_directory: str | Path,
    output_path: str | Path | None = None,
    *,
    budget: ProfileBudget | None = None,
    exclude_dirs: Iterable[str] = (),
    verbose: bool = False,
) -> Path:
    """Scan a directory, atomically write Source Card JSONL, and return the final path."""

    root = Path(dataset_directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {root}")
    budget = budget or ProfileBudget()
    explicit_output = Path(output_path).expanduser().resolve() if output_path else None
    excluded = set(DEFAULT_EXCLUDED_DIRS) | {name for name in exclude_dirs if name}
    files = _iter_source_files(root, excluded, explicit_output)
    key = _cache_key(root, files, budget, excluded)
    destination = explicit_output or root / ".cache" / f"source_card_{key}.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)

    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle, source_progress(len(files), verbose) as advance:
            temp_name = handle.name
            for path in files:
                try:
                    card = build_source_card(path, root, budget=budget)
                except (OSError, ValueError) as exc:
                    relative = path.relative_to(root).as_posix()
                    diagnostic = _diagnostic(
                        "SOURCE_CHANGED_DURING_BUILD",
                        f"File could not be profiled from the captured snapshot: {type(exc).__name__}",
                        "error",
                    )
                    try:
                        size_bytes = path.stat().st_size
                    except OSError:
                        size_bytes = None
                    card = _project_source_card({
                        "path": relative,
                        "format": _format_name(path),
                        "size_bytes": size_bytes,
                        "units": [_opaque_unit(
                            path,
                            status="error",
                            diagnostics=[diagnostic],
                        )],
                    })
                handle.write(_canonical_json(card))
                handle.write("\n")
                advance()
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    except Exception:
        if temp_name:
            try:
                Path(temp_name).unlink()
            except OSError:
                pass
        raise
    return destination


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one Source Card JSON object per physical file.",
    )
    parser.add_argument("dataset_directory", help="Dataset root directory")
    parser.add_argument("--output", help="Output JSONL path; defaults to dataset/.cache/")
    parser.add_argument("--profile-rows", type=int, default=1000)
    parser.add_argument("--preview-rows", type=int, default=3)
    parser.add_argument("--max-text-bytes", type=int, default=1_000_000)
    parser.add_argument("--max-structured-bytes", type=int, default=16_000_000)
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="Additional directory basename to ignore; repeatable",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    budget = ProfileBudget(
        profile_rows=args.profile_rows,
        preview_rows=args.preview_rows,
        max_text_bytes=args.max_text_bytes,
        max_structured_bytes=args.max_structured_bytes,
    )
    output = build_source_cards(
        args.dataset_directory,
        args.output,
        budget=budget,
        exclude_dirs=args.exclude_dir,
        verbose=args.verbose,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
