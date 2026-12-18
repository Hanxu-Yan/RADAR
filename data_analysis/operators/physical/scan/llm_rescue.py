"""Loader's LLM rescue specialist — when all deterministic steps fall through,
feed file_path + size + hex/ascii head preview + prior attempt error log to
the LLM and have it write Python code to read the file into a pandas
DataFrame. On success, register into DuckDB and return load_method string;
on failure, explicit fail.

Reuses operators/physical/rescue.run_rescue_loop tool-call loop; tool is
run_python, payload is code string, handler internally execs the code,
checks df, and registers to conn.

ENV:
  LOADER_LLM_RESCUE  "0" disables (default on). Also gated by OP_SPECIALIST.
"""

from __future__ import annotations

import contextlib
import io
import os
import traceback
from typing import Any

import pandas as pd

from ..rescue import SpecialistConfig, run_rescue_loop


_PREVIEW_BYTES = 2048

_ERROR_TRUNC = 200


def _build_preview(abs_path: str) -> str:
    """Read first _PREVIEW_BYTES bytes, produce hex_head + ascii_view views.
    hex_head shows binary magic bytes; ascii_view shows HTML/CSV."""
    try:
        with open(abs_path, "rb") as f:
            head = f.read(_PREVIEW_BYTES)
    except Exception as e:
        return f"<read failed: {type(e).__name__}: {e}>"

    if not head:
        return "<empty file>"

    ascii_view = "".join(
        ch if (32 <= ord(ch) < 127 or ch in "\t\n\r") else "·"
        for ch in head.decode("latin-1")
    )
    hex_head = " ".join(f"{b:02x}" for b in head[:64])

    return (
        f"hex_head (first 64 bytes): {hex_head}\n"
        f"ascii_preview ({len(head)} bytes shown):\n{ascii_view}"
    )


_SYSTEM_PROMPT = """You are a data-loading rescue specialist.

A pipeline tried multiple deterministic loaders on a local file and they all
failed. Your job: write a SHORT Python snippet that reads the file and assigns
the parsed table to a variable named `df` (a pandas DataFrame).

Tool protocol (strict):
- Each turn, emit exactly one `run_python` tool_call, OR a single line starting
  with `GIVEUP: <reason>` to quit.
- Your code MUST set `df` to a non-empty pandas.DataFrame. Other variables are
  discarded.
- The global `FILE_PATH` is already injected as the absolute path to the file.
- Do NOT download anything; the file is local.
- Pre-injected names (use directly, no `import` needed; if a name is `None`
  the lib was not installed and you should GIVEUP rather than work around it):
    pd, gpd, openpyxl, pyarrow, zipfile, json, gzip, io, csv, re, os, struct
- Common patterns:
    - shapefile in .zip → `gpd.read_file(FILE_PATH)` reads zipped shapefile
      directly; convert geometry to wkt string before assigning to `df`.
    - .xlsx with sheet ref `path.xlsx#SheetName` → split on `#`, then
      `pd.read_excel(real_path, sheet_name=sheet)`.
    - Inner-file zip → `with zipfile.ZipFile(FILE_PATH) as z: z.namelist()`
      then read the right inner file.
- If the file looks like an HTML error page, raw binary garbage, or otherwise
  unparseable, emit `GIVEUP:` instead of fabricating a table.
- Keep code under ~30 lines. No prints needed (the runner returns shape).
"""


def _build_user_prompt(
    abs_path: str, file_size: int, error_log: list[str],
) -> str:
    if error_log:
        recent = error_log[-6:]
        errors_block = "\n".join(
            f"  - {e[:_ERROR_TRUNC]}" for e in recent
        )
    else:
        errors_block = "  (none recorded)"

    return (
        f"FILE_PATH = {abs_path!r}\n"
        f"file_size_bytes = {file_size}\n"
        f"file_extension = {os.path.splitext(abs_path)[1]!r}\n"
        f"\nPrior loader attempts that failed (most recent last):\n"
        f"{errors_block}\n"
        f"\nFile head preview:\n{_build_preview(abs_path)}\n"
        f"\nWrite Python code that produces a non-empty pandas DataFrame "
        f"named `df`."
    )


def llm_rescue_load(
    abs_path: str,
    table_name: str,
    error_log: list[str],
    conn,
    cfg: SpecialistConfig | None = None,
) -> str:
    """LLM rescue load. On success: CREATE TABLE in conn and return 'llm_rescue'.
    On failure: return ''. Disabled if env LOADER_LLM_RESCUE=0."""
    if os.environ.get("LOADER_LLM_RESCUE", "1") in ("0", "false", "False"):
        return ""

    if cfg is None:
        cfg = SpecialistConfig.from_env()
    if not cfg.enabled:
        return ""

    try:
        file_size = os.path.getsize(abs_path)
    except OSError:
        return ""

    # Pre-inject common reader libs; fall back to None so LLM sees which is
    # unavailable rather than ImportError.
    import csv as _csv
    import gzip as _gzip
    import io as _io
    import json as _json
    import os as _os
    import re as _re
    import struct as _struct
    import zipfile as _zipfile
    try:
        import geopandas as _gpd  # type: ignore
    except ImportError:
        _gpd = None
    try:
        import openpyxl as _openpyxl  # type: ignore
    except ImportError:
        _openpyxl = None
    try:
        import pyarrow as _pyarrow  # type: ignore
    except ImportError:
        _pyarrow = None

    # The handler executes generated code with normal Python builtins.
    def handler(args: dict) -> tuple[str, bool]:
        code = args.get("code", "") if isinstance(args, dict) else ""
        if not code or not isinstance(code, str):
            return "missing `code` argument in tool_call", False

        g: dict[str, Any] = {
            "FILE_PATH": abs_path,
            "pd": pd,
            "gpd": _gpd, "openpyxl": _openpyxl, "pyarrow": _pyarrow,
            "zipfile": _zipfile, "json": _json, "gzip": _gzip,
            "io": _io, "csv": _csv, "re": _re, "os": _os, "struct": _struct,
        }
        stdout_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(code, g)
        except Exception:
            tb = traceback.format_exc(limit=4)
            # Keep tail, not head: traceback head is the exec frame, real info is at the tail.
            return f"Exception during exec:\n{tb[-800:]}", False

        df = g.get("df")
        if df is None:
            return "code finished but `df` is undefined", False
        if not isinstance(df, pd.DataFrame):
            return (
                f"`df` must be pandas.DataFrame, got {type(df).__name__}"
            ), False
        if df.empty or df.shape[1] == 0:
            return f"`df` is empty (shape={df.shape})", False

        try:
            tmp = f"__llm_rescue_{table_name}"
            conn.register(tmp, df)
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" '
                f'AS SELECT * FROM "{tmp}"'
            )
            conn.unregister(tmp)
        except Exception as e:
            return f"DuckDB register/CREATE failed: {type(e).__name__}: {e}", False

        first_cols = list(df.columns)[:6]
        return (
            f"OK: loaded {len(df)} rows × {len(df.columns)} cols, "
            f"first_cols={first_cols}"
        ), True

    tool_schema = {
        "name": "run_python",
        "description": (
            "Execute Python code that reads FILE_PATH and assigns a non-empty "
            "pandas.DataFrame to a variable named `df`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code; must set `df`.",
                },
            },
            "required": ["code"],
        },
    }

    result = run_rescue_loop(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=_build_user_prompt(abs_path, file_size, error_log),
        tool_name="run_python",
        tool_schema=tool_schema,
        tool_handler=handler,
        payload_key="code",
        cfg=cfg,
    )

    return "llm_rescue" if result.success else ""
