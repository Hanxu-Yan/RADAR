"""DuckDB table naming — collision-safe name derivation from file path."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

def addressed_table_name(path: str, dataset_dir: str) -> str | None:
    """Distinguish containers and their units even when sanitized labels coincide."""
    physical, _, unit = path.partition("#")
    if not unit.startswith(("sqlite:", "member:")) and Path(physical).suffix.lower() not in {".parquet", ".zip"}:
        return None
    relative = os.path.relpath(os.path.join(dataset_dir, physical), dataset_dir)
    digest = hashlib.sha256(f"{relative}#{unit}".encode()).hexdigest()[:12]
    label = re.sub(r"[^a-zA-Z0-9_]+", "_", f"{Path(physical).stem}_{unit}").strip("_")
    return f"t_{label[:42]}_{digest}"




def make_table_name(
    file_path: str, dataset_dir: str,
    existing_names: set[str] | None = None,
) -> str:
    """Generate a unique DuckDB table name from a file path.

    Uses parent_dir + stem to avoid collisions between files with the
    same basename in different directories.  Appends a short hash if
    the name still collides with *existing_names*.
    """
    # Include every logical-unit fragment in the name so multiple sections,
    # tables, or sheets in one physical file do not overwrite the same DuckDB
    # table.
    addressed = addressed_table_name(file_path, dataset_dir)
    if addressed:
        return addressed
    if "#" in file_path:
        fs_path, sheet = file_path.rsplit("#", 1)
    else:
        fs_path, sheet = file_path, None

    if dataset_dir and fs_path.startswith(dataset_dir):
        rel = os.path.relpath(fs_path, dataset_dir)
    elif os.path.isabs(fs_path):
        rel = fs_path
    else:
        rel = fs_path

    rel_no_ext = os.path.splitext(rel)[0]
    if sheet:
        rel_no_ext = f"{rel_no_ext}__{sheet}"

    name = re.sub(r'[^a-zA-Z0-9_]', '_', rel_no_ext).strip('_')
    name = re.sub(r'_+', '_', name)
    if not name or name[0].isdigit():
        name = 't_' + name

    # Truncate overly long names (DuckDB allows long names but prompts
    # get cluttered)
    if len(name) > 60:
        name = name[:56] + '_' + hashlib.md5(name.encode()).hexdigest()[:4]

    if existing_names is not None and name in existing_names:
        short_hash = hashlib.md5(file_path.encode()).hexdigest()[:4]
        name = f"{name}_{short_hash}"

    return name
