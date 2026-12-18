
from __future__ import annotations

import json
from typing import Any, Sequence

import pandas as pd


def normalize_frame_columns(
    frame: pd.DataFrame,
    column_names: Sequence[str],
) -> pd.DataFrame:
    """Prefer column names validated by the Source Card; otherwise flatten the pandas MultiIndex."""

    names = [str(name) for name in column_names]
    if names and len(names) == len(frame.columns):
        frame.columns = names
        return frame
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [
            " / ".join(
                str(part).strip()
                for part in column
                if str(part).strip()
                and not str(part).startswith("Unnamed:")
                and str(part).casefold() != "nan"
            ) or f"column_{index + 1}"
            for index, column in enumerate(frame.columns)
        ]
    return frame


def register_frame(frame: pd.DataFrame, table_name: str, conn) -> None:
    temp_name = f"__tmp_{table_name}"
    conn.register(temp_name, frame)
    try:
        conn.execute(
            f'CREATE OR REPLACE TABLE "{table_name}" '
            f'AS SELECT * FROM "{temp_name}"'
        )
    finally:
        conn.unregister(temp_name)


def excel_read_kwargs(locator: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    sheet = locator.get("sheet")
    if sheet is not None:
        kwargs["sheet_name"] = sheet
    header_rows = locator.get("header_rows")
    if isinstance(header_rows, list) and header_rows:
        kwargs["header"] = [
            int(row) - 1
            for row in header_rows
            if isinstance(row, int) and row > 0
        ]
    elif "header_row" in locator:
        header_row = locator.get("header_row")
        kwargs["header"] = (
            int(header_row) - 1
            if isinstance(header_row, int) and header_row > 0
            else None
        )
    return kwargs


def _json_pointer(value: Any, pointer: str) -> Any:
    if not pointer:
        return value
    current = value
    for raw_token in pointer.lstrip("/").split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise KeyError(token)
    return current


def try_load_locator_table(
    abs_path: str,
    table_name: str,
    locator: dict[str, Any],
    column_names: Sequence[str],
    conn,
) -> str:
    """Load a directly materializable unit when its locator is known; return an empty string when inapplicable or unsuccessful."""

    locator_type = str(locator.get("type") or "")
    try:
        if locator_type in {"delimited_text", "delimited_section"}:
            delimiter = str(locator.get("delimiter") or ",")
            encoding = str(locator.get("encoding") or "utf-8")
            header_row = locator.get("header_row")
            start = int(locator.get("start") or 1)
            end = locator.get("end")
            kwargs: dict[str, Any] = {
                "sep": delimiter,
                "encoding": encoding,
                "on_bad_lines": "skip",
            }
            if isinstance(header_row, int) and header_row > 0:
                kwargs.update(skiprows=header_row - 1, header=0)
                if isinstance(end, int):
                    kwargs["nrows"] = max(0, end - header_row)
            else:
                kwargs.update(skiprows=start - 1, header=None)
                if isinstance(end, int):
                    kwargs["nrows"] = max(0, end - start + 1)
                if column_names:
                    kwargs["names"] = [str(name) for name in column_names]
            frame = pd.read_csv(abs_path, **kwargs)
            frame = normalize_frame_columns(frame, column_names)
            register_frame(frame, table_name, conn)
            suffix = "section" if locator_type == "delimited_section" else "locator"
            return f"pd.read_csv({suffix})"

        if locator_type == "html_table":
            table_index = max(1, int(locator.get("table_index") or 1))
            tables = pd.read_html(abs_path)
            frame = normalize_frame_columns(tables[table_index - 1], column_names)
            register_frame(frame, table_name, conn)
            return f"pd.read_html(table={table_index})"

        if locator_type == "json_pointer":
            with open(abs_path, encoding=str(locator.get("encoding") or "utf-8")) as handle:
                value = _json_pointer(json.load(handle), str(locator.get("pointer") or ""))
            if isinstance(value, list):
                frame = pd.DataFrame(value)
            elif isinstance(value, dict):
                frame = pd.DataFrame([value])
            else:
                frame = pd.DataFrame({"value": [value]})
            frame = normalize_frame_columns(frame, column_names)
            register_frame(frame, table_name, conn)
            return "pd.read_json(pointer)"
    except Exception:
        return ""
    return ""

