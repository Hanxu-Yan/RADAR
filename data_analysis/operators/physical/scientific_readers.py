"""Deterministic scientific-format readers shared by physical operators.

These readers recover file structure only and never choose analytical
semantics from the query. Offline Source Card generation and online Scan share
the same implementation.
"""

from __future__ import annotations

import csv
import math
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd


SCIENTIFIC_TEXT_SUFFIXES = frozenset({
    ".dat", ".txt", ".text", ".asc", ".ascii", ".tbl", ".tsv", ".tab", ".data",
})
SCIENTIFIC_ARRAY_READERS = {".nc": "netcdf_root_grid", ".nc4": "netcdf_root_grid", ".npy": "numpy_array"}
_COMMENTED_COLUMN_RE = re.compile(
    r"^\s*#\s*Column\s+(\d+)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_TAGGED_HEADER_RE = re.compile(r"^\s*:([^:]+):\s*(.*?)\s*$")
_DAY_MONTH_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]{3})")
_MONTH_DAY_RE = re.compile(r"([A-Za-z]{3})\s+(\d{1,2})")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
# SI prefixes and symbols share one grammar across fields. The second branch
# covers conventional labels for time, angle, temperature and percent.
_SIMPLE_UNIT_RE = re.compile(
    r"(?:da|[qryzafpnumcdhkMGTPEZYRQµμ])?"
    r"(?:m|g|s|A|K|mol|cd|rad|sr|Hz|N|Pa|J|W|C|V|F|Ω|S|Wb|T|H|lm|lx|Bq|Gy|Sv|kat|L|eV)"
    r"|min|h|d|deg(?:ree)?s?|UTC|GPS|°[CF]?|%",
    re.IGNORECASE,
)
_UNIT_SYMBOL_TEXT = str.maketrans({
    "µ": "u", "μ": "u", "Ω": "ohm", "Ω": "ohm", "ω": "ohm", "°": "deg", "%": "percent",
})


def _snake_case(value: object, fallback: str = "column") -> str:
    """Convert file-provided labels to stable SQL identifiers."""

    text = str(value).strip().lower()
    text = text.replace("|", " ").replace("#", " number ")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text:
        text = fallback
    if text and text[0].isdigit():
        text = f"{fallback}_{text}"
    return text


def _unique_names(names: list[str]) -> list[str]:
    counts: Counter[str] = Counter()
    unique: list[str] = []
    for name in names:
        counts[name] += 1
        unique.append(name if counts[name] == 1 else f"{name}_{counts[name]}")
    return unique


def _definition_name(definition: str, index: int) -> str:
    """Derive a column name from an in-file definition without product knowledge."""

    text = re.sub(r"^\s*[A-Za-z]\d+(?:\.\d+)?\s+", "", definition).strip()
    main = re.split(r"\s{3,}|[(:]", text, maxsplit=1)[0].strip(" ,-=")
    name = _snake_case(main, f"column_{index}")
    unit_match = re.search(r"\(([^()]*)\)", text)
    if unit_match:
        unit_text = unit_match.group(1).strip()
        # A single letter embedded in a name, as in "f(x) index", is ambiguous.
        infix_letter = (
            len(unit_text) == 1
            and text[:unit_match.start()][-1:].isalnum()
            and text[unit_match.end():].lstrip()[:1].isalnum()
        )
        if re.search(r"[/^]", unit_text):
            label = unit_text  # Retain established identifiers for compound expressions.
        elif not infix_letter and _SIMPLE_UNIT_RE.fullmatch(unit_text):
            label = unit_text.translate(_UNIT_SYMBOL_TEXT)
        else:
            return name
        suffix = _snake_case(label, "")
        if suffix and name != suffix and not name.endswith(f"_{suffix}"):
            return f"{name}_{suffix}"
    return name


def _numbered_schema_from_text(text: str, expected_count: int) -> list[str] | None:
    """Extract a numbered field schema from a companion format description."""

    lines = text.splitlines()
    header_positions = [
        index for index, line in enumerate(lines)
        if re.search(r"\b(?:word|column|field)\b", line, re.IGNORECASE)
        and re.search(r"\b(?:format|meaning|description)\b", line, re.IGNORECASE)
    ]
    for header_index in header_positions:
        definitions: dict[int, str] = {}
        for line in lines[header_index + 1:]:
            match = re.match(
                r"^\s*(\d+)\s+[A-Za-z]\d+(?:\.\d+)?\s+(.+?)\s*$",
                line,
            )
            if not match:
                continue
            position = int(match.group(1))
            if position == 1 and definitions:
                break
            if not 1 <= position <= expected_count:
                continue
            definition = match.group(2).strip()
            for _ in range(2):
                numeric_prefix = re.match(
                    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s+", definition,
                )
                if not numeric_prefix:
                    break
                definition = definition[numeric_prefix.end():].lstrip()
            definitions[position] = definition
            if len(definitions) == expected_count:
                names = [
                    _definition_name(definitions[index], index)
                    for index in range(1, expected_count + 1)
                ]
                return _unique_names(names)
    return None


def _companion_schema(abs_path: str, expected_count: int) -> tuple[list[str], str] | None:
    """Find a nearby text document whose numbered schema matches the data width."""

    path = Path(abs_path)
    candidates: list[Path] = []
    try:
        for candidate in path.parent.iterdir():
            if candidate == path or not candidate.is_file():
                continue
            if candidate.suffix.lower() not in {".txt", ".text", ".md", ".readme"}:
                continue
            if candidate.stat().st_size > 2_000_000:
                continue
            candidates.append(candidate)
    except OSError:
        return None

    path_tokens = set(re.findall(r"[a-z0-9]+", path.stem.lower()))
    candidates.sort(
        key=lambda item: (
            -len(path_tokens & set(re.findall(r"[a-z0-9]+", item.stem.lower()))),
            item.name.lower(),
        )
    )
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        names = _numbered_schema_from_text(text, expected_count)
        if names is not None:
            return names, candidate.name
    return None


def _read_whitespace_with_companion_schema(abs_path: str) -> "pd.DataFrame | None":
    """Read a whitespace table only when a nearby document declares every column."""

    try:
        frame = pd.read_csv(abs_path, sep=r"\s+", header=None, engine="python")
    except Exception:
        return None
    if frame.empty or frame.shape[1] < 2:
        return None
    schema = _companion_schema(abs_path, int(frame.shape[1]))
    if schema is None:
        return None
    names, source = schema
    frame.columns = names
    frame.attrs["schema_source"] = source
    return frame


def _commented_field_labels(lines: list[str]) -> list[str] | None:
    definitions: dict[int, str] = {}
    for line in lines:
        match = _COMMENTED_COLUMN_RE.match(line)
        if match:
            position = int(match.group(1))
            if position in definitions and definitions[position] != match.group(2):
                return None
            definitions[position] = match.group(2)
    if len(definitions) < 2 or set(definitions) != set(range(1, len(definitions) + 1)):
        return None
    return [definitions[index] for index in range(1, len(definitions) + 1)]


def _read_commented_whitespace_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """Read a whitespace table whose comment header defines numbered columns."""

    try:
        with open(abs_path, "r", encoding="utf-8-sig", errors="replace") as stream:
            prefix = stream.read(512)
            if prefix.strip() and not prefix.lstrip().startswith("#"):
                return None
            head = prefix + stream.read(262_144 - len(prefix))
    except OSError:
        return None
    comments = []
    for first_row in head.splitlines():
        if first_row.lstrip().startswith("#"):
            comments.append(first_row)
        elif first_row.strip():
            break
    else:
        return None
    labels = _commented_field_labels(comments)
    if labels is None:
        return None
    names = [_definition_name(label, i) for i, label in enumerate(labels, 1)]
    try:
        fields = next(csv.reader([first_row], delimiter="\t"))
        tabular = "\t" in first_row and len(fields) == len(names)
        if not tabular:
            fields = first_row.split()
        if len(fields) != len(names):
            return None
        # Some exports repeat the field names (with or without units) below
        # the numbered comments. That row must not turn measurements into text.
        has_header = all(
            _definition_name(field, i) in (name, _definition_name(label.partition("(")[0], i))
            for i, (field, name, label) in enumerate(zip(fields, names, labels), 1)
        )
        frame = pd.read_csv(
            abs_path,
            sep="\t" if tabular else r"\s+",
            comment="#",
            header=0 if has_header else None,
            engine="c" if tabular else "python",
            encoding="utf-8-sig",
        )
    except Exception:
        return None
    if frame.empty or frame.shape[1] != len(names):
        return None
    frame.columns = _unique_names(names)

    if "date" in frame.columns and "time" in frame.columns:
        combined = pd.to_datetime(
            frame["date"].astype(str) + " " + frame["time"].astype(str),
            errors="coerce",
        )
        if float(combined.notna().mean()) >= 0.95:
            frame.insert(0, "datetime", combined)
            frame = frame.drop(columns=["date", "time"])
    return frame


def _looks_like_tagged_text(abs_path: str) -> bool:
    """Return whether the first non-empty line is a colon-tagged metadata field."""

    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as stream:
            head = stream.read(512)
    except OSError:
        return False
    for line in head.splitlines():
        if line.strip():
            return _TAGGED_HEADER_RE.match(line) is not None
    return False


def _parse_tagged_timestamp(lines: list[str]) -> tuple[pd.Timestamp, str] | None:
    for line in lines:
        match = _TAGGED_HEADER_RE.match(line)
        if not match:
            continue
        raw = re.sub(r"\b(?:UTC|GMT)\b", "", match.group(2), flags=re.IGNORECASE)
        raw = re.sub(r"\b(\d{2})(\d{2})\b", r"\1:\2", raw)
        try:
            timestamp = pd.to_datetime(raw, errors="raise")
        except Exception:
            continue
        return pd.Timestamp(timestamp), _snake_case(match.group(1), "timestamp")
    return None


def _day_month_timestamp(token: str, reference: pd.Timestamp) -> pd.Timestamp | None:
    match = _DAY_MONTH_RE.fullmatch(token.strip())
    if not match:
        return None
    try:
        candidate = pd.to_datetime(
            f"{match.group(1)} {match.group(2)} {reference.year}",
            format="%d %b %Y",
        )
    except Exception:
        return None
    month_delta = int(candidate.month) - int(reference.month)
    if month_delta < -6:
        candidate = candidate.replace(year=candidate.year + 1)
    elif month_delta > 6:
        candidate = candidate.replace(year=candidate.year - 1)
    return pd.Timestamp(candidate)


def _date_range(start: str, end: str, reference: pd.Timestamp) -> list[pd.Timestamp]:
    first = _day_month_timestamp(start, reference)
    last = _day_month_timestamp(end, reference)
    if first is None or last is None or last < first:
        return []
    return list(pd.date_range(first, last, freq="D"))


def _numeric_suffix(line: str) -> tuple[str, list[float]] | None:
    parts = line.split()
    if len(parts) < 2:
        return None
    if "/" in parts[-1]:
        value_tokens = parts[-1].split("/")
        label_parts = parts[:-1]
    else:
        split_at = len(parts)
        while split_at > 0 and _NUMBER_RE.fullmatch(parts[split_at - 1]):
            split_at -= 1
        value_tokens = parts[split_at:]
        label_parts = parts[:split_at]
    if not label_parts or not value_tokens:
        return None
    try:
        return " ".join(label_parts), [float(value) for value in value_tokens]
    except ValueError:
        return None


def _read_tagged_text_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """Normalize colon-tagged metadata plus dated scalar or vector records."""

    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return None
    timestamp_info = _parse_tagged_timestamp(lines)
    if timestamp_info is None:
        return None
    document_time, time_kind = timestamp_info
    rows: list[dict[str, object]] = []
    section = "records"
    target_dates: list[pd.Timestamp] = []

    def append_values(metric: str, dates: list[pd.Timestamp], values: list[float]) -> None:
        for target_date, value in zip(dates, values):
            rows.append({
                "document_time": document_time,
                "document_time_kind": time_kind,
                "section": _snake_case(section, "records"),
                "metric": _snake_case(metric, "value"),
                "target_date": target_date,
                "value": value,
            })

    inline_range = re.compile(
        r"^(?P<label>.+?)\s+(?P<start>\d{1,2}\s+[A-Za-z]{3})\s*-\s*"
        r"(?P<end>\d{1,2}\s+[A-Za-z]{3})\s+"
        r"(?P<values>\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)+)\s*$"
    )
    single_value = re.compile(
        r"^(?P<label>.+?)\s+(?P<date>\d{1,2}\s+[A-Za-z]{3})\s+"
        r"(?P<value>[+-]?\d+(?:\.\d+)?)\s*$"
    )
    section_range = re.compile(
        r"^(?P<label>.+?)\s+(?P<start>\d{1,2}\s+[A-Za-z]{3})\s*-\s*"
        r"(?P<end>\d{1,2}\s+[A-Za-z]{3})\s*$"
    )

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or _TAGGED_HEADER_RE.match(line):
            continue
        match = inline_range.match(line)
        if match:
            dates = _date_range(match.group("start"), match.group("end"), document_time)
            values = [float(value) for value in match.group("values").split("-")]
            append_values(match.group("label"), dates, values)
            continue
        month_days = _MONTH_DAY_RE.findall(line)
        if len(month_days) >= 2:
            parsed_dates = [
                _day_month_timestamp(f"{day} {month}", document_time)
                for month, day in month_days
            ]
            if all(value is not None for value in parsed_dates):
                target_dates = [value for value in parsed_dates if value is not None]
                continue
        match = single_value.match(line)
        if match:
            target = _day_month_timestamp(match.group("date"), document_time)
            if target is not None:
                append_values(match.group("label"), [target], [float(match.group("value"))])
            continue
        match = section_range.match(line)
        if match:
            section = match.group("label")
            target_dates = _date_range(
                match.group("start"), match.group("end"), document_time,
            )
            continue
        if target_dates:
            parsed = _numeric_suffix(line)
            if parsed is not None:
                metric, values = parsed
                append_values(metric, target_dates, values)
                continue
        section = line
        target_dates = []

    return pd.DataFrame(rows) if rows else None


def _read_scientific_table(abs_path: str) -> "tuple[str, pd.DataFrame] | None":
    """Select a reader from file standards or validated content signatures."""

    extension = ".sp3" if is_sp3_path(abs_path) else Path(abs_path).suffix.lower()
    if extension in SCIENTIFIC_ARRAY_READERS:
        result = _read_scientific_array(abs_path)
        return (SCIENTIFIC_ARRAY_READERS[extension], result[0]) if result is not None else None
    readers = {
        ".sp3": ("sp3_georinex", _read_sp3_as_dataframe),
        ".npz": ("npz_numpy", _read_npz_as_dataframe),
        ".cdf": ("cdf_cdflib", _read_cdf_as_dataframe),
        ".tle": ("tle_sgp4", _read_tle_as_dataframe),
        ".xpt": ("xpt_pyreadstat", _read_xpt_as_dataframe),
    }
    standard = readers.get(extension)
    if standard is not None:
        reader_name, reader = standard
        frame = reader(abs_path)
        return (reader_name, frame) if frame is not None and not frame.empty else None

    if extension == ".dat":
        frame = _read_whitespace_with_companion_schema(abs_path)
        if frame is not None and not frame.empty:
            return "whitespace_companion_schema", frame
    if extension in {".txt", ".text"}:
        if _looks_like_tagged_text(abs_path):
            frame = _read_tagged_text_as_dataframe(abs_path)
            if frame is not None and not frame.empty:
                return "tagged_text_records", frame
    if extension in SCIENTIFIC_TEXT_SUFFIXES:
        frame = _read_commented_whitespace_as_dataframe(abs_path)
        if frame is not None and not frame.empty:
            return "commented_column_text", frame
    return None


def _read_scientific_array(abs_path: str, max_rows: int | None = None) -> tuple[pd.DataFrame, int] | None:
    """Read a relational projection, sampling before materialization for Source Cards."""
    try:
        if Path(abs_path).suffix.lower() == ".npy":
            return _read_npy_records(abs_path, max_rows)
        return _read_netcdf_grid(abs_path, max_rows)
    except (ImportError, OSError, EOFError, TypeError, ValueError, OverflowError, RuntimeError):
        return None


def _read_npy_records(abs_path: str, max_rows: int | None) -> tuple[pd.DataFrame, int] | None:
    import numpy as np

    array = np.load(abs_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.ndarray):
        array.close()  # An NPZ archive with the wrong extension.
        return None
    fields = array.dtype.names
    dtypes = [array.dtype[name] for name in fields] if fields else [array.dtype]
    if any(dtype.kind not in "biufmMSU" or dtype.itemsize > 8 and dtype.kind == "f" for dtype in dtypes):
        return None
    names = list(fields or ("value",))
    if len({name.casefold() for name in names}) != len(names):
        return None
    count = array.size if max_rows is None else min(array.size, max_rows)
    records = array.flat[:count]
    columns = {}
    if array.ndim:
        used = {name.casefold() for name in names}
        for i, indices in enumerate(np.unravel_index(np.arange(count), array.shape)):
            axis = f"axis_{i}"
            while axis in used:
                axis = "_" + axis
            columns[axis] = indices
    for name, dtype in zip(names, dtypes):
        values = records[name] if fields else records
        columns[name] = values.astype(dtype.newbyteorder("="), copy=False)
    return pd.DataFrame(columns), array.size


def _read_netcdf_grid(abs_path: str, max_rows: int | None) -> tuple[pd.DataFrame, int] | None:
    import xarray as xr

    with xr.open_dataset(abs_path, engine="netcdf4") as ds:
        dimensions = tuple(ds.sizes)
        # A measured variable must establish the whole grid. Unrelated axes do
        # not become observations merely because they share a file.
        if not any(set(v.dims) == set(dimensions) for v in ds.variables.values()):
            return None
        if any(len(set(v.dims)) != v.ndim or v.dtype.kind not in "biufmMSUO" for v in ds.variables.values()):
            return None
        names = set(ds.variables) | set(dimensions)
        if len({str(name).casefold() for name in names}) != len(names):
            return None
        rows = math.prod(ds.sizes.values())
        if max_rows is not None and rows > max_rows:
            remaining = max_rows
            selection = {}
            for dim in reversed(dimensions):
                length = min(ds.sizes[dim], remaining)
                selection[dim] = slice(0, length)
                remaining //= length
            ds = ds.isel(selection)
        if dimensions:
            frame = ds.to_dataframe(dim_order=dimensions).reset_index()
        else:
            frame = pd.DataFrame({name: var.values.reshape(1) for name, var in ds.variables.items()})
        # SQL has no native representation for non-Gregorian calendars.
        import cftime
        for name in frame.select_dtypes(include="object"):
            values = frame[name].dropna()
            if len(values) and isinstance(values.iloc[0], cftime.datetime):
                frame[name] = frame[name].map(lambda value: value.isoformat(), na_action="ignore")
        frame.attrs["netcdf_layout"] = [
            f"{name}({', '.join(var.dims)})"
            + (f" [{var.attrs['units']}]" if var.attrs.get("units") else "")
            + (f" (calendar: {var.encoding['calendar']})" if var.encoding.get("calendar") else "")
            for name, var in ds.variables.items()
        ]
        return frame, rows


# SP3 has four numeric fields per position or velocity record. Some writers
# omit the padding between signed values; a sign inside an exponent is data.
_SP3_NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)"
_SP3_FIELDS = re.compile(
    r"[ \t]*" + r"(?:[ \t]+|(?=[+-]))".join([_SP3_NUMBER] * 4) + r"(?=\s|$)"
)


def is_sp3_path(path: str | Path) -> bool:
    return str(path).lower().removesuffix(".gz").endswith((".sp3", ".sp3a", ".sp3c", ".sp3d"))


def _sp3_values(line: str) -> tuple[float, ...]:
    match = _SP3_FIELDS.match(line, 4)
    if match:
        return tuple(map(float, match.groups()))
    # Fully occupied, unsigned fields can touch. Only fixed columns resolve them.
    clock = line[46:].split(maxsplit=1)
    if not clock:
        raise ValueError("Incomplete SP3 numeric record")
    return (float(line[4:18]), float(line[18:32]), float(line[32:46]), float(clock[0]))


def _read_sp3_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """Read the P/V observations for each satellite and epoch, in SP3 units."""
    try:
        from georinex.rio import opener
    except ImportError:
        return None

    observations: dict[str, dict[pd.Timestamp, dict[str, tuple[float, ...]]]] = {}
    epoch = None
    has_position = False
    try:
        with opener(Path(abs_path)) as stream:
            header = next((line for line in stream if line.strip()), "")
            if not re.match(r"^#[acd][PV]", header):
                return None
            for line in stream:
                if line.startswith("EOF"):
                    break
                if line.startswith("*"):
                    if epoch is not None and not has_position:
                        return None
                    year, month, day, hour, minute, seconds = line[1:].split()
                    epoch = pd.Timestamp(int(year), int(month), int(day)) + pd.Timedelta(
                        hours=int(hour), minutes=int(minute)
                    ) + pd.Timedelta(seconds + "s")
                    has_position = False
                elif line.startswith(("P", "V")):
                    satellite = line[1:4].strip()
                    if epoch is None or not satellite.isalnum():
                        return None
                    record = observations.setdefault(satellite, {}).setdefault(epoch, {})
                    kind = line[0]
                    if kind in record:
                        return None
                    record[kind] = _sp3_values(line)
                    if kind == "P":
                        has_position = True
    except (OSError, EOFError, ValueError, OverflowError):
        return None

    if not has_position:
        return None
    rows = []
    missing_velocity = (math.nan,) * 4
    for satellite, epochs in observations.items():
        for time, record in epochs.items():
            if "P" not in record:
                return None
            x, y, z, clock = record["P"]
            vx, vy, vz, dclock = record.get("V", missing_velocity)
            rows.append((time, satellite, x, y, z, vx, vy, vz, clock, dclock))
    return pd.DataFrame.from_records(rows, columns=[
        "time", "sv", "position_x_km", "position_y_km", "position_z_km",
        "velocity_x_dms", "velocity_y_dms", "velocity_z_dms", "clock_us", "dclock",
    ])


def _inspect_npz_arrays(
    abs_path: str,
    limit: int | None = None,
) -> "tuple[list[dict[str, object]], int] | None":
    """Read NPZ array names, shapes, and dtypes without inferring relationships between arrays."""

    try:
        import numpy as _np
    except ImportError:
        return None

    try:
        with _np.load(abs_path, allow_pickle=False) as archive:
            keys = list(getattr(archive, "files", []))
            arrays: list[dict[str, object]] = []
            for key in keys[:limit]:
                array = _np.asarray(archive[key])
                arrays.append({
                    "name": key,
                    "shape": [int(size) for size in array.shape],
                    "dtype": str(array.dtype),
                })
    except Exception:
        return None
    return arrays, len(keys)


def _read_npz_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """Project an NPZ archive only when its arrays establish one row axis."""

    try:
        import numpy as _np
    except ImportError:
        return None
    try:
        with _np.load(abs_path, allow_pickle=False) as archive:
            keys = list(getattr(archive, "files", []))
            arrays = {key: _np.asarray(archive[key]) for key in keys}
    except Exception:
        return None
    if not arrays:
        return None

    row_arrays = {key: array for key, array in arrays.items() if array.ndim >= 1}
    if not row_arrays:
        return None
    row_counts = {int(array.shape[0]) for array in row_arrays.values()}
    if len(row_counts) != 1:
        return None

    columns: dict[str, "_np.ndarray"] = {}
    for key, array in row_arrays.items():
        if array.ndim == 1:
            columns[key] = array
        elif array.ndim == 2 and array.shape[1] <= 4:
            for index in range(array.shape[1]):
                columns[f"{key}_{index}"] = array[:, index]
        else:
            return None
    try:
        return pd.DataFrame(columns)
    except Exception:
        return None


def _read_cdf_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """Project one CDF record group using declared dependencies and labels."""

    try:
        import cdflib
        import numpy as _np
    except ImportError:
        return None
    try:
        cdf = cdflib.CDF(abs_path)
        info = cdf.cdf_info()
    except Exception:
        return None

    variables = list(getattr(info, "zVariables", []) or [])
    if not variables:
        return None

    records: list[tuple[str, "_np.ndarray", dict[str, object], str]] = []
    for variable in variables:
        try:
            array = _np.asarray(cdf.varget(variable))
            attributes = dict(cdf.varattsget(variable) or {})
        except Exception:
            continue
        if array.ndim == 0:
            continue
        dependency = str(attributes.get("DEPEND_0") or "").strip()
        records.append((variable, array, attributes, dependency))
    if not records:
        return None

    dependency_counts = Counter(
        dependency for _, _, _, dependency in records if dependency
    )
    primary_dependency = (
        dependency_counts.most_common(1)[0][0] if dependency_counts else ""
    )
    if primary_dependency:
        dependency_record = next(
            (record for record in records if record[0] == primary_dependency),
            None,
        )
        if dependency_record is None:
            return None
        anchor_len = int(dependency_record[1].shape[0])
    else:
        length_counts = Counter(int(array.shape[0]) for _, array, _, _ in records)
        anchor_len = length_counts.most_common(1)[0][0]

    def component_labels(
        variable: str,
        attributes: dict[str, object],
        width: int,
    ) -> list[str]:
        pointer = attributes.get("LABL_PTR_1")
        if pointer:
            try:
                labels = _np.asarray(cdf.varget(str(pointer))).reshape(-1)
                if len(labels) == width:
                    return _unique_names([
                        _snake_case(
                            value.decode(errors="replace")
                            if isinstance(value, bytes) else value,
                            f"component_{index}",
                        )
                        for index, value in enumerate(labels)
                    ])
            except Exception:
                pass
        description = str(attributes.get("DESCRIPTION") or "")
        for group in re.findall(r"\(([^()]*)\)", description):
            labels = [
                item.strip() for item in re.split(r"[,/]", group)
                if item.strip()
            ]
            if len(labels) == width and all(
                re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,15}", item)
                for item in labels
            ):
                return _unique_names([
                    _snake_case(item, f"component_{index}")
                    for index, item in enumerate(labels)
                ])
        return [str(index) for index in range(width)]

    columns: dict[str, "_np.ndarray | list"] = {}
    for variable, array, attributes, dependency in records:
        if int(array.shape[0]) != anchor_len:
            continue
        if primary_dependency and variable != primary_dependency and dependency not in {
            "", primary_dependency,
        }:
            continue

        is_epoch = False
        try:
            data_type = cdf.varinq(variable).Data_Type
            if isinstance(data_type, int) and data_type in (31, 32, 33):
                is_epoch = True
            elif isinstance(data_type, str) and (
                "EPOCH" in data_type.upper() or "TT2000" in data_type.upper()
            ):
                is_epoch = True
        except Exception:
            pass

        if array.ndim == 1:
            if is_epoch:
                try:
                    columns[variable] = cdflib.cdfepoch.to_datetime(array)
                except Exception:
                    columns[variable] = array
            else:
                columns[variable] = array
        elif array.ndim == 2 and array.shape[1] <= 4:
            labels = component_labels(variable, attributes, int(array.shape[1]))
            for index, label in enumerate(labels):
                columns[f"{variable}_{label}"] = array[:, index]

    if not columns:
        return None
    try:
        return pd.DataFrame(columns)
    except Exception:
        return None


def _read_tle_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """TLE (Two-Line Element) -> DataFrame with semantic column names.

    Parses via skyfield.EarthSatellite (sgp4 underneath); all fields pulled
    from object attributes:
      - epoch_utc        sat.epoch.utc_datetime()
      - Angular          sat.model.{inclo,nodeo,argpo,mo} (sgp4 model is in
                         rad internally; converted via numpy.degrees to avoid
                         extra dependencies)
      - mean_motion      sat.model.no_kozai (rev/day)
      - Other ints/scalar sat.model.{satnum,revnum,bstar}
    Raw lines also retained for later propagation use. When None is returned,
    caller falls back to whitespace split.
    """
    try:
        from skyfield.api import EarthSatellite, load
    except ImportError:
        return None
    import numpy as _np

    try:
        with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    except OSError:
        return None

    pairs: list[tuple[str, str]] = []
    i = 0
    while i + 1 < len(lines):
        l1, l2 = lines[i], lines[i + 1]
        if l1.startswith("1 ") and l2.startswith("2 "):
            pairs.append((l1, l2))
            i += 2
        else:
            i += 1
    if not pairs:
        return None

    ts = load.timescale()
    rows: list[dict] = []
    for l1, l2 in pairs:
        try:
            sat = EarthSatellite(l1, l2, ts=ts)
            m = sat.model
            rows.append({
                "satnum": int(m.satnum),
                "epoch_utc": sat.epoch.utc_datetime(),
                "inclination_deg": float(_np.degrees(m.inclo)),
                "raan_deg": float(_np.degrees(m.nodeo)),
                "eccentricity": float(m.ecco),
                "arg_perigee_deg": float(_np.degrees(m.argpo)),
                "mean_anomaly_deg": float(_np.degrees(m.mo)),
                "mean_motion_revday": float(m.no_kozai) * 1440.0 / (2 * _np.pi),
                "bstar": float(m.bstar),
                "rev_num_at_epoch": int(m.revnum),
                "tle_line1": l1,
                "tle_line2": l2,
            })
        except Exception:
            continue

    if not rows:
        return None
    return pd.DataFrame(rows)


def _read_json_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """JSON -> DataFrame. Covers four common shapes:

      1. list-of-records   `[{"a":1,"b":2},{"a":3,"b":4}]`         -> DataFrame
      2. dict-of-scalars   `{"AK":"Alaska","AL":"Alabama",...}`    -> two cols [key,value]
      3. dict-of-lists     `{"col1":[..],"col2":[..]}`             -> DataFrame(d)
      4. dict-of-dicts     `{"row1":{"c1":..,"c2":..},...}`        -> orient='index'

    Other shapes (single scalar, irregular nesting) fall back to `pd.json_normalize`.
    """
    import json as _json
    encodings = ["utf-8", "latin-1", "cp1252"]
    data = None
    for enc in encodings:
        try:
            with open(abs_path, "r", encoding=enc) as f:
                data = _json.load(f)
            break
        except (UnicodeDecodeError, _json.JSONDecodeError):
            continue
        except OSError:
            return None
    if data is None:
        return None

    if isinstance(data, list):
        if not data:
            return pd.DataFrame()
        if all(isinstance(r, dict) for r in data):
            return pd.DataFrame(data)
        return pd.DataFrame({"value": data})

    if isinstance(data, dict):
        if not data:
            return pd.DataFrame()
        vals = list(data.values())
        if all(isinstance(v, (str, int, float, bool)) or v is None for v in vals):
            return pd.DataFrame(list(data.items()), columns=["key", "value"])
        if all(isinstance(v, list) for v in vals):
            try:
                return pd.DataFrame(data)
            except ValueError:
                return pd.json_normalize(data)
        if all(isinstance(v, dict) for v in vals):
            df = pd.DataFrame.from_dict(data, orient="index").reset_index()
            df = df.rename(columns={"index": "key"})
            return df
        return pd.json_normalize(data)

    return pd.DataFrame({"value": [data]})


def _read_xpt_as_dataframe(abs_path: str) -> "pd.DataFrame | None":
    """SAS XPORT (.xpt) binary -> DataFrame, via pyreadstat.

    Tries latin1 first because legacy transport files commonly contain bytes
    that are invalid UTF-8, then falls back to the library default.

    Preserves pyreadstat column labels in df.attrs['xpt_labels'] so the
    summary layer can expose file-declared semantics without renaming columns.

    Returns None on read failure or 0 rows.
    """
    try:
        import pyreadstat
    except ImportError:
        return None

    df, meta = None, None
    for enc in ("latin1", None):
        try:
            if enc is None:
                df, meta = pyreadstat.read_xport(abs_path)
            else:
                df, meta = pyreadstat.read_xport(abs_path, encoding=enc)
            break
        except Exception:
            df, meta = None, None
            continue

    if df is None or df.empty:
        return None
    if meta is not None and getattr(meta, "column_names_to_labels", None):
        try:
            df.attrs["xpt_labels"] = dict(meta.column_names_to_labels)
        except Exception:
            pass
    return df
