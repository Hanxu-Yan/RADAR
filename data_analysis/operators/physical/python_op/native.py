"""Run a Python cell in the query process without sandboxing.

Declared inputs are available through `tables` and as names when they do
not shadow helpers or builtins. The runtime records output streams, the
final expression, and files written by the cell. A new DataFrame or Series
named `output` can supply the result when the cell returns no value or file."""
from __future__ import annotations

import builtins
import csv as _csv
import glob as _glob
import keyword
import math as _math
import os as _os
import random as _random
import time as _time
import re
import ast as _ast
from collections import deque as _deque
from pathlib import Path

from ...logical import Python
from ...physical.answer.execute import try_extract_scalar
from ..helpers import q
from ....executor.state import ExecState, IntermResult, TableInfo



def _convert_value(val):
    """Convert messy string values to numeric: $, commas, M/K/B, % suffixes."""
    import pandas as _pd
    if _pd.isna(val):
        return None
    if isinstance(val, str):
        val = val.strip().replace(",", "")
        if val == "":
            return None
        if val.endswith("%"):
            try:
                return float(val[:-1]) / 100
            except ValueError:
                pass
        if val.startswith("$"):
            val = val[1:]
        m = re.match(r"^([\d.]+)([MKBmkb]?)$", val)
        if m:
            num, suffix = m.groups()
            try:
                num = float(num)
                if suffix.upper() == "M":
                    num *= 1_000_000
                elif suffix.upper() == "K":
                    num *= 1_000
                elif suffix.upper() == "B":
                    num *= 1_000_000_000
                return int(num) if num == int(num) else num
            except (ValueError, OverflowError):
                return val
        try:
            return float(val) if "." in val else int(val)
        except (ValueError, OverflowError):
            return val
    return val


def _read_clean_numeric_csv(path, encoding="utf-8"):
    """Load messy CSV: auto-detect header row, strip footer, clean numerics."""
    from io import StringIO
    import pandas as _pd
    encodings = [encoding, "utf-8", "latin-1", "cp1252"]
    lines = None
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc, errors="replace") as f:
                lines = [line.strip() for line in f if line.strip()]
            break
        except Exception:
            continue
    if not lines:
        raise ValueError(f"Could not read {path}")
    header_idx = None
    for i, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if sum(1 for p in parts if p) >= 2:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("No suitable header row found.")
    data_lines = []
    for line in lines[header_idx:]:
        parts = [p.strip() for p in line.split(",")]
        if sum(1 for p in parts if p) < 2:
            break
        data_lines.append(line)
    csv_text = "\n".join(data_lines)
    df = _pd.read_csv(StringIO(csv_text))
    for col in df.columns:
        df[col] = df[col].apply(_convert_value)
    return df


def _clean_column(series):
    return series.apply(_convert_value)


class PythonExecError(RuntimeError):
    def __init__(self, kind: str, brief: str, detail: str = "",
                 suggestion: str = ""):
        super().__init__(brief)
        self.kind = kind
        self.brief = brief
        self.detail = detail
        self.suggestion = suggestion




_SANITIZE_TABLE_RE = re.compile(r"[^A-Za-z0-9_]")


def _sanitize_table_name(name: str) -> str:
    return _SANITIZE_TABLE_RE.sub("", name or "")


def _load_declared_tables(op: Python, state: ExecState) -> dict:
    by_duckdb_name = {
        info.duckdb_name: info
        for info in state.loaded_tables.values()
        if info.duckdb_name
    }
    tables = {}
    for raw_name in op.inputs or ():
        name = str(raw_name)
        info = state.loaded_tables.get(name) or by_duckdb_name.get(name)
        if info is None:
            available = list(state.loaded_tables)[:12]
            suggestion = (
                "inputs must use aliases or table names shown in "
                f"## Loaded tables; available aliases: {available}"
            )
            for step in reversed(state.trajectory):
                if isinstance(step.op, Python) and step.op.output == name:
                    if step.success and step.result and not step.result.duckdb_name:
                        suggestion = (
                            f"Python step {step.step_idx} declared output {name!r} "
                            "but did not materialize a table. Run the producing cell "
                            "with the intended DataFrame or Series as its final expression."
                        )
                    break
            raise PythonExecError(
                "python_input_missing",
                f"input {name!r} is not a loaded table",
                suggestion=suggestion,
            )
        try:
            tables[name] = state.conn.execute(
                f"SELECT * FROM {q(info.duckdb_name)}"
            ).df()
        except Exception as error:
            raise PythonExecError(
                "python_input_missing",
                f"cannot load input {name!r}: "
                f"{type(error).__name__}: {error}",
            ) from error
    return tables


def _artifact_revision(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _snapshot_artifact_candidates(
    code: str, state: ExecState,
) -> dict[str, tuple[int, int, int] | None]:
    """Snapshot path literals from the code without traversing the entire dataset directory."""
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return {}

    snapshots = {}
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.Constant) or not isinstance(node.value, str):
            continue
        value = node.value.strip()
        if not value or "\n" in value or len(value) > 4096:
            continue
        try:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(state.dataset_dir) / path
            path = path.resolve()
        except (OSError, ValueError):
            continue
        snapshots[str(path)] = _artifact_revision(path)
    return snapshots


def _iter_path_values(value):
    if isinstance(value, (str, _os.PathLike)):
        path_value = _os.fspath(value)
        yield _os.fsdecode(path_value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_path_values(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_path_values(item)


_ARTIFACT_SAMPLE_HEAD_ROWS = 2
_ARTIFACT_SAMPLE_RANDOM_ROWS = 2
_ARTIFACT_SAMPLE_TAIL_ROWS = 2
_ARTIFACT_SAMPLE_SEED = 42
_ARTIFACT_SAMPLE_MAX_COLS = 24
_ARTIFACT_SAMPLE_MAX_VALUE_CHARS = 160


def _bounded_artifact_row(row: dict) -> dict:
    """Bound the width of large artifact sample rows while retaining the complete schema separately."""
    bounded = {}
    items = list(row.items())
    for name, value in items[:_ARTIFACT_SAMPLE_MAX_COLS]:
        text = str(value)
        bounded[name] = (
            text[:_ARTIFACT_SAMPLE_MAX_VALUE_CHARS] + " …"
            if len(text) > _ARTIFACT_SAMPLE_MAX_VALUE_CHARS
            else value
        )
    if len(items) > _ARTIFACT_SAMPLE_MAX_COLS:
        bounded["… omitted columns"] = len(items) - _ARTIFACT_SAMPLE_MAX_COLS
    return bounded


def _profile_csv_artifact(
    path: Path, *, delimiter: str, limit: int,
) -> dict:
    """Scan a CSV once in streaming mode: count exactly, retain small files fully, and sample large files within bounds."""
    with path.open(
        "r", encoding="utf-8-sig", errors="replace", newline=""
    ) as handle:
        reader = _csv.DictReader(handle, delimiter=delimiter)
        columns = list(reader.fieldnames or [])
        complete_rows = []
        complete_chars = len(str(columns))
        complete = True
        head = []
        tail = _deque(maxlen=_ARTIFACT_SAMPLE_TAIL_ROWS)
        reservoir = []
        rng = _random.Random(_ARTIFACT_SAMPLE_SEED)
        row_count = 0

        for row in reader:
            index = row_count
            row_count += 1
            indexed_row = (index, row)
            if len(head) < _ARTIFACT_SAMPLE_HEAD_ROWS:
                head.append(indexed_row)
            tail.append(indexed_row)

            if len(reservoir) < _ARTIFACT_SAMPLE_RANDOM_ROWS:
                reservoir.append(indexed_row)
            else:
                slot = rng.randrange(row_count)
                if slot < _ARTIFACT_SAMPLE_RANDOM_ROWS:
                    reservoir[slot] = indexed_row

            if complete:
                complete_chars += len(str(row))
                if complete_chars <= limit:
                    complete_rows.append(row)
                else:
                    complete = False
                    complete_rows.clear()

    if complete:
        return {
            "columns": columns,
            "row_count": row_count,
            "rows": complete_rows,
            "observation_mode": "complete",
            "observation_note": "",
        }

    by_index = {}
    for index, row in head + reservoir + list(tail):
        by_index.setdefault(index, row)
    sampled_rows = [
        _bounded_artifact_row(row)
        for _index, row in sorted(by_index.items())
    ]
    return {
        "columns": columns,
        "row_count": row_count,
        "rows": sampled_rows,
        "observation_mode": "sampled",
        "observation_note": (
            f"artifact_result_sampled: {row_count} rows exceed the "
            f"{limit}-character complete-observation limit; showing "
            f"{len(sampled_rows)} bounded sample rows "
            "(head + deterministic reservoir seed 42 + tail). "
            "This sample is partial and cannot prove a full-domain claim; "
            "validate exact constraints with full-data checks."
        ),
    }


def _observe_written_artifacts(
    value, state: ExecState, *,
    baseline_revisions: dict[str, tuple[int, int, int] | None] | None = None,
    written_since_ns: int | None = None,
) -> list[dict]:
    """Observe only files actually written by the current Python turn; ordinary path values are not artifacts."""
    requested = []
    seen = set()
    for item in _iter_path_values(value):
        if item in seen:
            continue
        seen.add(item)
        requested.append(item)
        if len(requested) == 128:
            break
    if not requested:
        return []

    from ..query import sql as _query_sql
    limit = _query_sql._QUERY_OBSERVATION_MAX_CHARS
    observations: list[dict] = []
    for item in requested:
        if not item or "\n" in item or len(item) > 4096:
            continue
        try:
            path = Path(item).expanduser()
            if not path.is_absolute():
                path = Path(state.dataset_dir) / path
            path = path.resolve()
            stat = path.stat()
        except (OSError, ValueError):
            continue
        if not path.is_file():
            continue
        revision = stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        path_key = str(path)
        if baseline_revisions is not None and path_key in baseline_revisions:
            if revision == baseline_revisions[path_key]:
                continue
        elif written_since_ns is not None:
            if max(stat.st_mtime_ns, stat.st_ctime_ns) < written_since_ns:
                continue
        elif stat.st_mtime_ns < int(state.started_at * 1_000_000_000):
            continue

        suffix = path.suffix.lower()
        observation: dict = {
            "path": str(path),
            "format": suffix.lstrip(".") or "file",
            "bytes": stat.st_size,
            "observation_mode": "metadata",
        }
        if suffix in {".csv", ".tsv"}:
            try:
                observation.update(_profile_csv_artifact(
                    path,
                    delimiter="\t" if suffix == ".tsv" else ",",
                    limit=limit,
                ))
            except Exception as exc:
                observation["profile_error"] = f"{type(exc).__name__}: {exc}"
        observations.append(observation)
    return observations


def _collect_written_artifacts(
    result, has_result: bool, ns: dict, initial_keys: set[str],
    state: ExecState, baseline_revisions: dict, written_since_ns: int,
) -> list[dict]:
    values = [result] if has_result else []
    values.extend(
        value for name, value in ns.items()
        if name not in initial_keys and not name.startswith("__")
    )
    values.extend(baseline_revisions)

    return _observe_written_artifacts(
        values,
        state,
        baseline_revisions=baseline_revisions,
        written_since_ns=written_since_ns,
    )


def _format_stream(name: str, value: str, total_chars: int) -> str:
    if not value:
        return ""
    if len(value) == total_chars:
        status = "complete"
    else:
        status = f"truncated; {len(value)}/{total_chars} chars shown"
    body = "\n".join(f"    {line}" for line in value.splitlines())
    return f"{name} ({status}):\n{body}"


def _format_execution_streams(outcome) -> str:
    blocks = [
        _format_stream("stdout", outcome.stdout, outcome.stdout_total_chars),
        _format_stream("stderr", outcome.stderr, outcome.stderr_total_chars),
    ]
    return "\n".join(block for block in blocks if block)


def _format_failure_detail(code: str, outcome, artifacts: list[dict]) -> str:
    blocks = []
    streams = _format_execution_streams(outcome)
    if streams:
        blocks.append(streams)
    if artifacts:
        lines = ["artifacts_written:"]
        for observation in artifacts:
            lines.append(
                f"    {observation.get('path', '')} "
                f"({observation.get('bytes', 0)} bytes)"
            )
        blocks.append("\n".join(lines))
    blocks.append(f"code tail: {code[-400:]}")
    return "\n".join(blocks)


def execute_python(op: Python, state: ExecState) -> IntermResult:
    import pandas as pd
    import numpy as np

    code = (op.code or "").strip()
    if not code:
        raise PythonExecError("python_empty", "Python.code is empty")

    out = _sanitize_table_name(op.output) or f"_py_{len(state.trajectory)}"
    tables = _load_declared_tables(op, state)

    def _list_dataset_files(pattern="**/*"):
        return sorted(_glob.glob(_os.path.join(state.dataset_dir, pattern), recursive=True))

    import duckdb as _duckdb  # noqa: E402  used by LLM ad-hoc SQL; module-level import is fine
    # Preimport common scientific libraries for generated Python code.
    try:
        import scipy as _scipy
        import scipy.signal as _scipy_signal  # noqa: F401
        import scipy.optimize as _scipy_optimize  # noqa: F401
        import scipy.stats as _scipy_stats  # noqa: F401
    except ImportError:
        _scipy = None
    try:
        import sklearn as _sklearn
    except ImportError:
        _sklearn = None
    # Expose optional scientific readers; unavailable libraries are set to None.
    try:
        import skyfield as _skyfield
        from skyfield import api as _skyfield_api  # noqa: F401
    except ImportError:
        _skyfield = None
    try:
        import cdflib as _cdflib
    except ImportError:
        _cdflib = None
    try:
        import georinex as _georinex
    except ImportError:
        _georinex = None
    try:
        import xarray as _xarray
    except ImportError:
        _xarray = None
    try:
        import netCDF4 as _netCDF4
    except ImportError:
        _netCDF4 = None
    try:
        import h5py as _h5py
    except ImportError:
        _h5py = None
    try:
        import statsmodels.api as _sm
    except ImportError:
        _sm = None
    ns: dict = {
        "pd": pd, "np": np, "math": _math, "re": re,
        "os": _os, "glob": _glob,
        "duckdb": _duckdb,
        "scipy": _scipy, "sklearn": _sklearn, "sm": _sm,
        "skyfield": _skyfield, "cdflib": _cdflib, "georinex": _georinex,
        "xarray": _xarray, "netCDF4": _netCDF4, "h5py": _h5py,
        "tables": tables,
        "DATASET_DIR": state.dataset_dir,
        "convert_value": _convert_value,
        "read_clean_numeric_csv": _read_clean_numeric_csv,
        "clean_column": _clean_column,
        "list_dataset_files": _list_dataset_files,
    }
    initial_keys = set(ns)
    for name, frame in tables.items():
        if (
            name.isidentifier() and not name.startswith("_")
            and not keyword.iskeyword(name) and not hasattr(builtins, name)
        ):
            ns.setdefault(name, frame)
    from .exec_runner import run_with_timeout
    artifact_baseline = _snapshot_artifact_candidates(code, state)
    written_since_ns = _time.time_ns()
    outcome = run_with_timeout(code, ns)
    result = outcome.value if outcome.has_value else None
    artifacts = _collect_written_artifacts(
        result,
        outcome.has_value,
        ns,
        initial_keys,
        state,
        artifact_baseline,
        written_since_ns,
    )
    if outcome.kind == "timeout":
        raise PythonExecError(
            "python_timeout",
            outcome.error_msg,
            detail=_format_failure_detail(code, outcome, artifacts),
            suggestion=(
                "Use a less expensive approach and reuse available results "
                "while preserving the task requirements."
            ),
        )
    if outcome.kind == "exec_failed":
        raise PythonExecError(
            "python_exec_failed",
            f"{outcome.error_type}: {outcome.error_msg}",
            detail=_format_failure_detail(code, outcome, artifacts),
        )

    if outcome.has_value and isinstance(result, np.generic):
        result = result.item()
    elif outcome.has_value and isinstance(result, np.ndarray):
        result = result.tolist()

    common_result = {
        "physical_kind": "python",
        "artifact_observations": artifacts,
        "stdout": outcome.stdout,
        "stderr": outcome.stderr,
        "stdout_total_chars": outcome.stdout_total_chars,
        "stderr_total_chars": outcome.stderr_total_chars,
        "value_observed": outcome.has_value,
    }

    # A cell ending with print or an assignment can still explicitly name its
    # result. An input that remains bound to its original frame is not a new output.
    if not outcome.has_value and not artifacts and op.output and op.output.isidentifier():
        named = ns.get(op.output)
        if isinstance(named, (pd.DataFrame, pd.Series)) and named is not tables.get(op.output):
            result = named
            out = op.output

    if isinstance(result, pd.Series):
        column_name = result.name if result.name is not None else "value"
        result = result.rename(column_name).to_frame()

    if isinstance(result, pd.DataFrame):
        tmp = f"__py_tmp_{len(state.trajectory)}"
        try:
            state.conn.register(tmp, result)
            state.conn.execute(
                f'CREATE OR REPLACE TABLE "{out}" AS SELECT * FROM {tmp}'
            )
        finally:
            try:
                state.conn.unregister(tmp)
            except Exception:
                pass
        rc = state.conn.execute(f'SELECT COUNT(*) FROM "{out}"').fetchone()[0]
        cols = [(r[0], r[1]) for r in
                state.conn.execute(f'DESCRIBE SELECT * FROM "{out}"').fetchall()]
        from ..query.sql import _capture_query_observation
        observation_rows, observation_mode, observation_note = (
            _capture_query_observation(
                state, out, cols, rc, producer="python"
            )
        )
        alias = f"python_{len(state.loaded_tables)}"
        state.add_table(alias, TableInfo(
            duckdb_name=out, source_path="(python)",
            columns=cols, sample_rows=observation_rows, row_count=rc,
            observation_mode=observation_mode,
            observation_note=observation_note,
        ))
        if observation_mode == "sampled":
            state.add_failure(
                kind="python_result_sampled",
                op_repr="Python",
                error_brief=observation_note,
                suggestion=(
                    "Return a narrower DataFrame using aggregation, filtering, "
                    "or row selection; do not infer values from a partial sample."
                ),
            )
        return IntermResult(
            duckdb_name=out,
            scalar=try_extract_scalar(state, out, rc, cols),
            columns=cols,
            row_count=rc,
            **common_result,
        )

    if outcome.has_value:
        if isinstance(result, _os.PathLike):
            result = _os.fspath(result)
        row_count = (
            len(result)
            if isinstance(result, (list, tuple, set, dict))
            else 1
        )
        return IntermResult(
            scalar=result,
            row_count=row_count,
            **common_result,
        )

    return IntermResult(
        row_count=len(artifacts),
        **common_result,
    )
