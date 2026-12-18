
from __future__ import annotations

from pathlib import Path
from typing import Any

from ....operators.physical.scientific_readers import SCIENTIFIC_ARRAY_READERS, SCIENTIFIC_TEXT_SUFFIXES
from ...catalog.source_card_contract import ProfileBudget
from .core import _diagnostic, _table_unit, _unit_id


def _npz_array_collection(
    path: Path,
    arrays: list[dict[str, object]],
    array_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Preserve array structure without fabricating relational tables from unknown array relationships."""

    diagnostics = [
        _diagnostic(
            "NPZ_RELATIONAL_MAPPING_UNRESOLVED",
            "Array shapes do not establish row alignment or cartesian-product semantics",
        )
    ]
    if array_count > len(arrays):
        diagnostics.append(_diagnostic(
            "NPZ_ARRAY_PROFILE_TRUNCATED",
            f"Profiled {len(arrays)} of {array_count} arrays",
        ))

    locator = {"type": "scientific_reader", "reader": "npz_numpy"}
    unit = {
        "id": _unit_id("array_collection", locator),
        "kind": "array_collection",
        "name": path.name,
        "locator": locator,
        "status": "partial",
        "profile": {
            "array_count": array_count,
            "arrays": arrays,
            "relational_mapping": "unresolved",
        },
        "diagnostics": diagnostics,
    }
    return [unit], diagnostics


def _profile_scientific_relation(
    path: Path,
    budget: ProfileBudget,
    format_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]] | None:
    """Reuse the physical reader to project scientific formats into bounded Source Card evidence."""

    suffix = f".{format_name}"
    if suffix not in SCIENTIFIC_ARRAY_READERS and suffix not in SCIENTIFIC_TEXT_SUFFIXES and format_name not in {
        "sp3", "npz", "cdf", "tle", "xpt",
    }:
        return None

    # Import lazily so ordinary data-lake profiling does not load optional
    # scientific-format dependencies.
    from data_analysis.operators.physical.scientific_readers import (
        _inspect_npz_arrays,
        _read_scientific_array,
        _read_scientific_table,
    )

    reader_name = ""
    frame = None
    source = str(path)
    if suffix in SCIENTIFIC_ARRAY_READERS:
        result = _read_scientific_array(source, max_rows=budget.profile_rows)
        if result is None:
            return None
        reader_name = SCIENTIFIC_ARRAY_READERS[suffix]
        frame, row_count = result
    else:
        scientific = _read_scientific_table(source)
        if scientific is not None:
            reader_name, frame = scientific
            row_count = len(frame)
    if frame is None and format_name == "npz":
        inspected = _inspect_npz_arrays(source, budget.max_columns)
        if inspected is not None:
            arrays, array_count = inspected
            if arrays:
                return _npz_array_collection(path, arrays, array_count)

    if frame is None:
        return None

    frame = frame.copy()
    frame.columns = [str(column) for column in frame.columns]
    sample = frame.head(budget.profile_rows)
    records = sample.to_dict(orient="records")
    diagnostics: list[dict[str, str]] = []
    if row_count > len(records):
        diagnostics.append(_diagnostic(
            "ARRAY_PROFILE_SAMPLED" if suffix in SCIENTIFIC_ARRAY_READERS else "TABLE_PROFILE_TRUNCATED",
            f"Only the first {len(records)} scientific records were profiled",
        ))
    unit = _table_unit(
        name="main",
        locator={"type": "scientific_reader", "reader": reader_name},
        rows=records,
        row_count=row_count,
        budget=budget,
        column_names=list(frame.columns),
        declared_types={
            str(column): str(dtype).upper()
            for column, dtype in frame.dtypes.items()
        },
        status="partial" if diagnostics else "ok",
        diagnostics=diagnostics,
        profile_extra=(
            {"netcdf_layout": frame.attrs["netcdf_layout"][:budget.max_columns]}
            if "netcdf_layout" in frame.attrs else None
        ),
    )
    return [unit], diagnostics
