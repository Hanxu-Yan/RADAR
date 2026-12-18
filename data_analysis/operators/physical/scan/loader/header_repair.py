"""Bad-header repair (CSV / Excel) + multi-row header melt + zero-header xlsx detection."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import re
import pandas as pd

from .sanity import _split_sheet_ref


_NUMERIC_CELL_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _is_numeric_cell(s: str) -> bool:
    return bool(_NUMERIC_CELL_RE.match(s.strip())) if s else False


def _try_multi_row_header_csv(
    abs_path: str, table_name: str, conn,
) -> tuple[list[tuple], bool, str]:
    """Detect "title row(s) + sparse super-header + dense col-name row" pattern
    (multi-location / multi-trial wide tables) and **melt the result to long
    format** before registering to DuckDB.

    Motivation: a wide schema (`<Location>_Tag/_Enterococcus`) is fine for
    single-file Scan, but with UnionScan across multiple files, multi-loc
    location-prefixed columns and single-loc plain `Tag/Enterococcus`
    columns under `UNION BY NAME` produce a sparse 23-column table, and
    `WHERE Enterococcus > 104` would miss all multi-loc data.

    Melted to long form, all files share schema:
        <id_cols>, Location, <measurement_cols>
    UNION BY NAME merges cleanly; one SQL covers all locations.

    Detection (signal triple, any miss -> pass):
      - super_row has >=1 non-empty label and all non-numeric
      - super_row sparse_ratio >= 0.3 (id-column prefix must be empty)
      - col_row dense_ratio >= 0.7 (>=70% cells non-empty and all non-numeric)

    Returns (col_info, repaired, issue_tag).
    """
    raw_rows: list[list[str]] = []
    try:
        with open(abs_path, "r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.reader(fh)
            for i, row in enumerate(reader):
                if i >= 8:
                    break
                raw_rows.append(row)
    except Exception:
        return [], False, ""
    if len(raw_rows) < 3:
        return [], False, ""

    best_pair: tuple[int, int] | None = None
    for col_idx in range(1, min(len(raw_rows), 7)):
        col_row = [c.strip() for c in raw_rows[col_idx]]
        if len(col_row) < 4:
            continue
        non_empty_cols = [c for c in col_row if c]
        if len(non_empty_cols) < 4:
            continue
        if len(non_empty_cols) / max(len(col_row), 1) < 0.7:
            continue
        if any(_is_numeric_cell(c) for c in non_empty_cols):
            continue
        super_idx = col_idx - 1
        super_row = [c.strip() for c in raw_rows[super_idx]]
        if len(super_row) < len(col_row):
            super_row = super_row + [""] * (len(col_row) - len(super_row))
        super_non_empty = [c for c in super_row if c]
        if len(super_non_empty) < 1:
            continue
        if any(_is_numeric_cell(c) for c in super_non_empty):
            continue
        sparse_ratio = (len(col_row) - len(super_non_empty)) / max(len(col_row), 1)
        if sparse_ratio < 0.3:
            continue
        best_pair = (super_idx, col_idx)
        break

    if best_pair is None:
        return [], False, ""

    super_idx, col_idx = best_pair
    skiprows = super_idx

    df: "pd.DataFrame | None" = None
    last_err = ""
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            df = pd.read_csv(
                abs_path, encoding=enc,
                skiprows=skiprows, header=[0, 1],
                on_bad_lines="skip", dtype=str,
            )
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            continue
    if df is None or df.empty or df.shape[1] == 0:
        return [], False, f"multi_row_header_read_failed: {last_err}"

    # Resolve level-0 (super) and level-1 (col-name) labels.  Empty super cells
    # arrive as 'Unnamed: N_level_0' from pandas MultiIndex parsing — treat as
    # blank so we can identify the "id columns" prefix unambiguously.
    upper_raw: list[str] = []
    for raw in df.columns.get_level_values(0):
        s = "" if (raw is None) else str(raw)
        if s.startswith("Unnamed:") or s.lower() == "nan" or not s.strip():
            upper_raw.append("")
        else:
            upper_raw.append(s.strip())
    lower = [str(x).strip() if x is not None else "" for x in df.columns.get_level_values(1)]

    pivot_start = next((i for i, u in enumerate(upper_raw) if u), None)
    if pivot_start is None or pivot_start == 0:
        # No id-cols prefix detected — fall back to flat naming so we don't
        # silently turn a normal table into a melt that loses semantics.
        return [], False, "multi_row_header_no_id_prefix"

    id_cols = lower[:pivot_start]
    val_super_raw = upper_raw[pivot_start:]
    val_lower = lower[pivot_start:]

    val_super: list[str] = []
    last_label = ""
    for u in val_super_raw:
        if u:
            last_label = u
        val_super.append(last_label)
    if not last_label:
        return [], False, "multi_row_header_super_all_empty_after_pivot"

    # Groups can have different measurements. Concatenation fills missing values with NaN.
    from collections import OrderedDict
    groups: "OrderedDict[str, list[tuple[int, str]]]" = OrderedDict()
    for offset, (loc, lname) in enumerate(zip(val_super, val_lower)):
        groups.setdefault(loc, []).append((pivot_start + offset, lname))

    long_blocks = []
    for loc, members in groups.items():
        block = df.iloc[:, :pivot_start].copy()
        block.columns = id_cols
        block["Location"] = loc
        for col_pos, lname in members:
            target = lname
            n = 2
            while target in block.columns:
                target = f"{lname}_{n}"
                n += 1
            block[target] = df.iloc[:, col_pos]
        long_blocks.append(block)
    long_df = pd.concat(long_blocks, ignore_index=True)

    long_df.columns = [str(c).strip() if c is not None else "" for c in long_df.columns]
    long_df = long_df.loc[:, [c for c in long_df.columns if c]]
    if long_df.empty or long_df.shape[1] == 0:
        return [], False, "multi_row_header_long_empty"

    tmp = f"__tmp_mrh_{table_name}"
    try:
        conn.register(tmp, long_df)
        conn.execute(
            f'CREATE OR REPLACE TABLE "{table_name}" '
            f'AS SELECT * FROM "{tmp}"'
        )
        conn.unregister(tmp)
    except Exception as e:
        try:
            conn.unregister(tmp)
        except Exception:
            pass
        return [], False, f"multi_row_header_register_failed: {type(e).__name__}: {e}"

    new_cols = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
    new_col_info = [(r[0], r[1]) for r in new_cols]
    return new_col_info, True, f"multi_row_header_long_skip{skiprows}"


def _repair_bad_header(
    abs_path: str, table_name: str, load_method: str,
    columns_info: list[tuple], n_default: int, conn,
) -> tuple[list[tuple], bool, str]:
    """Try to repair misdetected headers. Returns (new_columns_info, repaired, issue_tag)."""
    abs_path, sheet_ref = _split_sheet_ref(abs_path)
    safe_path = abs_path.replace("'", "''")

    if load_method.startswith("pd.read_excel"):
        # Scan all candidate offsets and pick the one with fewest Unnamed cols,
        # instead of first-passing — shallow offsets can yield partial matches.
        sheet_kwargs = {"sheet_name": sheet_ref} if sheet_ref is not None else {}
        best: tuple[int, list, int] | None = None  # (n_unnamed, col_info, header_n)
        for header_n in (1, 2, 3, 4, 5, 6):
            try:
                df_fix = pd.read_excel(abs_path, header=header_n, dtype=str, **sheet_kwargs)
                tmp_fix = f"__tmp_fix_{table_name}"
                conn.register(tmp_fix, df_fix)
                conn.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" '
                    f'AS SELECT * FROM "{tmp_fix}"'
                )
                conn.unregister(tmp_fix)
                new_cols = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
                new_col_info = [(r[0], r[1]) for r in new_cols]
                n_still = sum(
                    1 for c, _ in new_col_info
                    if re.match(r'^column\d+$', c, re.IGNORECASE)
                    or c.startswith("Unnamed:")
                )
                n_numeric = sum(
                    1 for c, _ in new_col_info
                    if re.match(r'^\d[\d,.\s]*$', c)
                )
                if n_numeric > 0:
                    continue
                if best is None or n_still < best[0]:
                    best = (n_still, new_col_info, header_n)
            except Exception:
                continue
        if best is not None and (best[0] < n_default or best[0] == 0):
            # Re-apply the winner (last CREATE may have been a worse offset)
            try:
                df_best = pd.read_excel(abs_path, header=best[2], dtype=str, **sheet_kwargs)
                tmp_fix = f"__tmp_fix_{table_name}"
                conn.register(tmp_fix, df_best)
                conn.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" '
                    f'AS SELECT * FROM "{tmp_fix}"'
                )
                conn.unregister(tmp_fix)
            except Exception:
                pass
            return best[1], True, f"header_fixed_xlsx_h{best[2]}"
    elif load_method == "pandas_fallback":
        for header_n in (1, 2, 3, 4, 5, 6):
            try:
                df_fix = None
                for enc in ("latin1", "utf-8", "cp1252"):
                    try:
                        df_fix = pd.read_csv(
                            abs_path, encoding=enc,
                            on_bad_lines="skip", header=header_n,
                        )
                        break
                    except Exception:
                        continue
                if df_fix is None:
                    continue
                tmp_fix = f"__tmp_fix_{table_name}"
                conn.register(tmp_fix, df_fix)
                conn.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" '
                    f'AS SELECT * FROM "{tmp_fix}"'
                )
                conn.unregister(tmp_fix)
                new_cols = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
                new_col_info = [(r[0], r[1]) for r in new_cols]
                n_still = sum(
                    1 for c, _ in new_col_info
                    if re.match(r'^column\d+$', c, re.IGNORECASE)
                    or c.startswith("Unnamed:")
                )
                n_numeric = sum(
                    1 for c, _ in new_col_info
                    if re.match(r'^\d[\d,.\s]*$', c)
                )
                if (n_still < n_default or n_still == 0) and n_numeric == 0:
                    return new_col_info, True, f"header_fixed_pandas_h{header_n}"
            except Exception:
                continue
    else:
        mrh_cols, mrh_ok, mrh_tag = _try_multi_row_header_csv(
            abs_path, table_name, conn,
        )
        if mrh_ok:
            return mrh_cols, True, mrh_tag

        _bak = f"__bak_{table_name}"
        try:
            conn.execute(f'CREATE OR REPLACE TABLE "{_bak}" AS SELECT * FROM "{table_name}"')
        except Exception:
            _bak = None
        # Try skip=1..6, pick the one with fewest placeholders; ties go to smaller skip (closer to original).
        best: tuple[int, list, int] | None = None  # (n_still, col_info, skip_n)
        for skip_n in (1, 2, 3, 4, 5, 6):
            try:
                conn.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" AS '
                    f"SELECT * FROM read_csv_auto('{safe_path}', skip={skip_n})"
                )
                new_cols = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
                new_col_info = [(r[0], r[1]) for r in new_cols]
                n_still = sum(
                    1 for c, _ in new_col_info
                    if re.match(r'^column\d+$', c, re.IGNORECASE)
                    or c.startswith("Unnamed:")
                )
                n_numeric = sum(
                    1 for c, _ in new_col_info
                    if re.match(r'^\d[\d,.\s]*$', c)
                )
                if n_numeric > 0:
                    continue
                if best is None or n_still < best[0]:
                    best = (n_still, new_col_info, skip_n)
            except Exception:
                continue
        if best is not None and (best[0] < n_default or best[0] == 0):
            try:
                conn.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" AS '
                    f"SELECT * FROM read_csv_auto('{safe_path}', skip={best[2]})"
                )
            except Exception:
                pass
            if _bak:
                try: conn.execute(f'DROP TABLE IF EXISTS "{_bak}"')
                except Exception: pass
            return best[1], True, f"header_fixed_skip{best[2]}"
        if _bak:
            try:
                conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{_bak}"')
                conn.execute(f'DROP TABLE IF EXISTS "{_bak}"')
            except Exception:
                pass

    return columns_info, False, "header_misdetect"



_COMMON_HEADER_WORDS = frozenset({
    "name", "id", "idx", "index", "value", "item", "type", "label", "code",
    "key", "age", "year", "month", "day", "date", "time", "score", "rank",
    "count", "size", "level", "class", "group", "category", "status", "row",
    "title", "description", "notes", "comment", "remark",
})


def _is_identifier_like(s: str) -> bool:
    """Looks like a DB identifier / code (gene name / product ID / taxonomy
    code, etc.). Used for "column-name shape vs data-value shape" comparison.
    Criteria:
      - length 1..20, pure alnum
      - has digit OR uppercase ratio >= 50% (excludes plain English words).
    """
    if not s or len(s) > 20 or not s.isalnum():
        return False
    has_digit = any(c.isdigit() for c in s)
    upper = sum(1 for c in s if c.isupper())
    letters = sum(1 for c in s if c.isalpha())
    if has_digit:
        return True
    return letters > 0 and upper / letters >= 0.5


def _try_zero_header_delimited(
    abs_path: str,
    table_name: str,
    columns_info: list,
    parsing_hints: list[str],
    locator: dict,
    conn,
) -> bool:
    """Recover with high confidence a first text record that was mistaken for a header."""
    file_ext = Path(abs_path).suffix.lower()
    if file_ext not in {".csv", ".tsv", ".txt", ""} or not columns_info:
        return False
    column_names = [str(column[0]).strip() for column in columns_info]
    uncertain = any(
        "header detection is uncertain" in str(hint).lower()
        for hint in parsing_hints
    )
    min_prose_words = 4
    prose_header = any(len(re.findall(r"\w+", name)) >= min_prose_words for name in column_names)
    if not (uncertain or prose_header):
        return False
    common_header_ratio = sum(
        name.lower() in _COMMON_HEADER_WORDS for name in column_names
    ) / len(column_names)
    if common_header_ratio >= 0.5:
        return False
    if not any(len(re.findall(r"\w+", name)) >= min_prose_words for name in column_names):
        return False

    encoding = str(locator.get("encoding") or "utf-8")
    configured_delimiter = locator.get("delimiter")
    delimiter = str(
        configured_delimiter or ("\t" if file_ext == ".tsv" else ",")
    )
    if not configured_delimiter:
        try:
            with open(
                abs_path, encoding=encoding, errors="replace", newline=""
            ) as stream:
                preview = stream.read(65536)
            delimiter = csv.Sniffer().sniff(preview, delimiters=",;\t|").delimiter
        except (OSError, csv.Error):
            pass
    if len(delimiter) != 1:
        return False
    try:
        sample = pd.read_csv(
            abs_path,
            sep=delimiter,
            encoding=encoding,
            header=None,
            nrows=32,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="skip",
        )
    except Exception:
        return False
    if len(sample) < 6 or sample.shape[1] != len(columns_info):
        return False

    def cell_shape(value: object) -> str:
        text = str(value).strip()
        if not text:
            return "empty"
        if _is_numeric_cell(text):
            return "numeric"
        if len(re.findall(r"\w+", text)) >= min_prose_words:
            return "prose"
        return "token"

    matches = 0
    for index in range(sample.shape[1]):
        first_shape = cell_shape(sample.iat[0, index])
        later_shapes = [cell_shape(value) for value in sample.iloc[1:, index]]
        majority = Counter(later_shapes).most_common(1)[0][0]
        if first_shape == majority:
            matches += 1
    if matches / sample.shape[1] < 0.7:
        return False

    safe_path = abs_path.replace("'", "''")
    safe_delimiter = delimiter.replace("'", "''")
    duckdb_encoding = (
        "latin-1"
        if encoding.lower().replace("_", "-") in {"latin1", "latin-1", "iso-8859-1"}
        else encoding
    ).replace("'", "''")
    temp_name = f"__zero_header_{table_name}"
    try:
        conn.execute(
            f'CREATE OR REPLACE TABLE "{temp_name}" AS '
            f"SELECT * FROM read_csv('{safe_path}', delim='{safe_delimiter}', "
            f"header=false, auto_detect=true, ignore_errors=true, "
            f"encoding='{duckdb_encoding}')"
        )
        loaded_columns = conn.execute(f'DESCRIBE SELECT * FROM "{temp_name}"').fetchall()
        if len(loaded_columns) != len(columns_info):
            raise ValueError("headerless reload changed column count")
        for index, (old_name, *_) in enumerate(loaded_columns, start=1):
            safe_old = str(old_name).replace('"', '""')
            conn.execute(
                f'ALTER TABLE "{temp_name}" RENAME COLUMN "{safe_old}" '
                f'TO "column_{index}"'
            )
        conn.execute(
            f'CREATE OR REPLACE TABLE "{table_name}" '
            f'AS SELECT * FROM "{temp_name}"'
        )
        conn.execute(f'DROP TABLE "{temp_name}"')
        return True
    except Exception:
        try:
            conn.execute(f'DROP TABLE IF EXISTS "{temp_name}"')
        except Exception:
            pass
        return False


def _try_zero_header_xlsx(
    abs_path: str, table_name: str, columns_info: list, conn
) -> bool:
    """In single-column xlsx, if the column-name shape matches data values,
    assume the first row was mis-eaten as header; re-read with header=None
    to restore the first row as data.

    Trigger (all required):
      1) Table has only 1 column;
      2) Column name is not Unnamed / no whitespace / not a common header
         word (name/age/...);
      3) Data >= 5 rows;
      4) Column-name shape fingerprint matches >= 70% of data values.
    """
    if len(columns_info) != 1:
        return False
    col_name = columns_info[0][0]
    if not col_name or col_name.startswith("Unnamed:"):
        return False
    if any(ch in col_name for ch in (" ", "\n", "\t")):
        return False
    if col_name.lower() in _COMMON_HEADER_WORDS:
        return False
    if not _is_identifier_like(col_name):
        return False

    abs_path_fs, sheet_ref = _split_sheet_ref(abs_path)
    sheet_kwargs = {"sheet_name": sheet_ref} if sheet_ref is not None else {}
    try:
        df = pd.read_excel(abs_path_fs, header=None, dtype=str, **sheet_kwargs)
    except Exception:
        return False
    if df.shape[1] != 1 or len(df) < 6:  # >=5 data rows + 1 header candidate
        return False

    values = [str(v).strip() for v in df.iloc[:, 0].dropna().tolist()]
    values = [v for v in values if v]
    if len(values) < 6:
        return False

    same = sum(1 for v in values[1:] if _is_identifier_like(v))
    if same / max(1, len(values) - 1) < 0.7:
        return False

    df.columns = ["value"]
    tmp = f"__zh_{table_name}"
    try:
        conn.register(tmp, df)
        conn.execute(
            f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{tmp}"'
        )
        conn.unregister(tmp)
        return True
    except Exception:
        try:
            conn.unregister(tmp)
        except Exception:
            pass
        return False
