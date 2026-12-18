"""Post-load sanity checks + low-level register/drop helpers + sheet-ref split."""

from __future__ import annotations

import re
import pandas as pd



def _load_html_as_table(file_path: str, table_name: str, conn) -> None:
    """Load HTML file via pandas read_html and register in DuckDB."""
    tables = pd.read_html(file_path)
    if not tables:
        raise ValueError(f"No tables found in {file_path}")
    df = max(tables, key=lambda t: t.shape[0] * t.shape[1])
    tmp_name = f"__tmp_{table_name}"
    conn.register(tmp_name, df)
    conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{tmp_name}"')
    conn.unregister(tmp_name)


def _load_pandas_fallback(file_path: str, table_name: str, conn) -> None:
    """Load file via pandas as last resort, register in DuckDB."""
    import pandas as pd
    df = None
    for enc in ("latin1", "utf-8", "cp1252"):
        try:
            df = pd.read_csv(file_path, encoding=enc, on_bad_lines="skip")
            break
        except Exception:
            continue
    if df is None:
        raise ValueError(f"All encodings failed for {file_path}")
    tmp_name = f"__tmp_{table_name}"
    conn.register(tmp_name, df)
    conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{tmp_name}"')
    conn.unregister(tmp_name)


_HTML_MARKERS = (
    "<!doctype", "<html", "<head", "<body", "<title",
    "<?xml", "mod_security", "not acceptable",
    "404 not found", "403 forbidden", "access denied",
)


def _looks_like_html_or_binary(text: str) -> bool:
    """Single-value detection: HTML/XML tag prefix, or high ASCII control char ratio."""
    if not text:
        return False
    s = text.strip().lower()
    if not s:
        return False
    for m in _HTML_MARKERS:
        if s.startswith(m) or m in s[:120]:
            return True
    head = text[:64]
    ctrl = sum(
        1 for ch in head
        if ord(ch) < 32 and ch not in "\t\n\r"
    )
    if head and ctrl / len(head) > 0.25:
        return True
    return False


def _table_shape_looks_suspicious(
    table_name: str, conn,
) -> tuple[bool, str]:
    """Check for misread headers even when the table loaded successfully.

    Signals:
      - Repeated stems (`X` + `X_1` coexisting, >= 1 group)
      - Default placeholder columns (column0/.../Unnamed:N) >= 30% ratio

    Either match -> caller drops table and falls through to next step / LLM rescue.
    Returns (suspicious, reason); reason fed to error_log as LLM rescue context.
    """
    try:
        rows = conn.execute(
            f"SELECT column_name FROM information_schema.columns "
            f"WHERE table_name = '{table_name}' ORDER BY ordinal_position"
        ).fetchall()
    except Exception:
        return False, ""
    cols = [r[0] for r in rows]
    if len(cols) < 3:
        # Too short to judge ratio; pass (single-col files shouldn't go via this suspicious path).
        return False, ""

    n_default = sum(
        1 for c in cols
        if re.match(r"^column\d+$", c, re.IGNORECASE)
        or c.startswith("Unnamed:")
    )
    default_ratio = n_default / len(cols)
    if default_ratio >= 0.30:
        return True, (
            f"shape_suspicious: {n_default}/{len(cols)} cols look like "
            f"default placeholders (column0/column1/Unnamed:N). likely "
            f"the title row was treated as header."
        )

    # Repeated stem: bare X and X_<digit> coexist
    suffix_re = re.compile(r"^(.+?)_(\d+)$")
    by_stem: dict[str, list[str]] = {}
    bare_stems: set[str] = set()
    for c in cols:
        m = suffix_re.match(c)
        if m:
            by_stem.setdefault(m.group(1), []).append(c)
        else:
            bare_stems.add(c)
            by_stem.setdefault(c, []).append(c)
    repeated_groups = []
    for stem, members in by_stem.items():
        if stem in bare_stems and any(m != stem for m in members):
            repeated_groups.append((stem, len(set(members))))
    if repeated_groups:
        preview = ", ".join(f"{s}×{n}" for s, n in repeated_groups[:3])
        return True, (
            f"shape_suspicious: repeated column stems detected ({preview}); "
            f"likely a multi-row header / multi-location wide table that "
            f"deterministic loaders flattened with auto-suffixes."
        )

    return False, ""


def _table_columns_look_corrupted(table_name: str, conn) -> bool:
    """Check if table's column names look like HTML/binary garbage. Returns
    True if column name or any first-row cell matches; caller should DROP
    table and fall through to next loader."""
    try:
        cols = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
    except Exception:
        return False
    for row in cols:
        if _looks_like_html_or_binary(str(row[0] or "")):
            return True
    # First-row fallback: some loaders pack HTML as 1-row 1-col data with clean column names.
    try:
        sample = conn.execute(
            f'SELECT * FROM "{table_name}" LIMIT 1'
        ).fetchone()
    except Exception:
        sample = None
    if sample:
        for cell in sample:
            if isinstance(cell, str) and _looks_like_html_or_binary(cell):
                return True
    return False


def _drop_table_silent(table_name: str, conn) -> None:
    try:
        conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    except Exception:
        pass


def _split_sheet_ref(path: str) -> tuple[str, str | None]:
    """Split a 'file.xlsx#SheetName' fragment path into (real_path, sheet)."""
    if "#" in path and (match := re.fullmatch(r"(.+?\.xls[xm]?)#([^/]*)", path, re.IGNORECASE)):
        return match[1], match[2]
    return path, None
