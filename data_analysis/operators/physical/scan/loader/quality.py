"""Footer stripping + table description + data-quality stats + unicode normalize."""

from __future__ import annotations

import re


# Internal spaces can separate distinct values and must survive numeric normalization.
_NUM_STRIP = re.compile(r"[\$,%]")
_NUM_RX = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")


def _cell_is_numeric(v: str) -> bool:
    return bool(_NUM_RX.match(_NUM_STRIP.sub("", str(v)).strip()))


# Probe determines the format and range of columns flagged as possible text dates.
_DATE_LIKE_RX = re.compile(
    r"^\s*(?:"
    r"[A-Z][a-z]{2,8}\.?\s+\d{1,2},?\s+\d{4}"   # August 31, 2024
    r"|\d{4}-\d{1,2}-\d{1,2}"                     # 2024-01-15
    r"|\d{1,2}/\d{1,2}/\d{2,4}"                   # 08/31/2024
    r")\s*$"
)


def _cell_is_date_like(v: str) -> bool:
    return bool(_DATE_LIKE_RX.match(str(v)))



_PROSE_STOPWORDS = frozenset({
    "the", "of", "in", "and", "are", "is", "was", "were", "based",
    "reported", "on", "to", "from", "by", "for", "this", "that",
    "these", "those", "with", "as", "an", "a", "which", "who",
    "whose", "between", "includes", "include", "refers", "shows",
})


def _looks_like_footer_prose(joined: str) -> bool:
    """True if text reads like a caption/note sentence rather than data.

    Domain-agnostic: uses English function-word frequency and digit scarcity
    to distinguish prose footnotes from tabular values.  Only used inside
    _strip_footer (trailing-row scan), so mid-table data is never at risk.
    """
    tokens = joined.split()
    if len(tokens) < 6:
        return False
    stop_hits = sum(1 for t in tokens if t in _PROSE_STOPWORDS)
    alpha = sum(1 for ch in joined if ch.isalpha())
    digits = sum(1 for ch in joined if ch.isdigit())
    return stop_hits >= 3 and alpha >= 3 * max(digits, 1)


def _strip_footer(
    table_name: str,
    row_count: int,
    conn,
    column_profiles: tuple[object, ...] = (),
) -> tuple[int, str]:
    """Remove explicit footers or contiguous trailing rows with clear breaks in both structure and column distribution."""
    try:
        described_columns = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
        col_count = len(described_columns)
        tail_rows = conn.execute(
            f'SELECT * FROM "{table_name}" ORDER BY rowid DESC LIMIT 10'
        ).fetchall()
        # Profile the table body from its prefix; for small tables, use the
        # maximum populated width so footnotes do not shrink the inferred body.
        body_limit = min(row_count, 100, max(8, row_count - 10))
        body_rows = conn.execute(
            f'SELECT * FROM "{table_name}" ORDER BY rowid LIMIT {body_limit}'
        ).fetchall()
        body_non_empty = [
            [str(v).strip() if v is not None else "" for v in row]
            for row in body_rows
            if any(v is not None and str(v).strip() for v in row)
        ]
        typical_body_fill = 0
        numeric_columns: set[int] = set()
        date_columns: set[int] = set()
        text_length_limits: dict[int, int] = {}
        for idx, described in enumerate(described_columns):
            profile = column_profiles[idx] if idx < len(column_profiles) else ""
            profile_dtype = getattr(profile, "dtype", profile)
            type_evidence = {str(described[1]).upper(), str(profile_dtype).upper()}
            profile_values = getattr(profile, "top_values", ()) or ()
            if profile_values and all(
                _cell_is_numeric(value) for value in profile_values
            ):
                numeric_columns.add(idx)
                continue
            if profile_values and all(
                _cell_is_date_like(value) for value in profile_values
            ):
                date_columns.add(idx)
                continue
            joined_types = " ".join(type_evidence)
            if any(
                token in joined_types
                for token in (
                    "INT", "DECIMAL", "NUMERIC", "REAL", "DOUBLE", "FLOAT",
                )
            ):
                numeric_columns.add(idx)
            elif "DATE" in joined_types or "TIME" in joined_types:
                date_columns.add(idx)
        if body_non_empty:
            fill_counts = sorted(sum(bool(v) for v in row) for row in body_non_empty)
            typical_body_fill = (
                fill_counts[len(fill_counts) // 2]
                if len(fill_counts) >= 8 else max(fill_counts)
            )
        if len(body_non_empty) >= 8:
            for idx in range(col_count):
                values = [row[idx] for row in body_non_empty if row[idx]]
                if len(values) < 8:
                    continue
                numeric_frac = sum(_cell_is_numeric(v) for v in values) / len(values)
                date_frac = sum(_cell_is_date_like(v) for v in values) / len(values)
                if numeric_frac >= 0.8:
                    numeric_columns.add(idx)
                elif date_frac >= 0.8:
                    date_columns.add(idx)
                else:
                    lengths = sorted(len(v) for v in values)
                    p95 = lengths[int(0.95 * (len(lengths) - 1))]
                    text_length_limits[idx] = max(80, p95 * 3)

        def row_signals(row):
            vals = [str(v) if v is not None else "" for v in row]
            non_empty = [v for v in vals if v.strip()]
            joined = " ".join(non_empty).lower()
            explicit = len(non_empty) <= 2 and any(
                re.match(r"^\s*(?:sources?|notes?)\s*:", value, re.IGNORECASE)
                or re.match(r"^\s*see appendix\b", value, re.IGNORECASE)
                for value in non_empty
            )
            blank = not non_empty
            structure_break = (
                typical_body_fill >= 2
                and len(non_empty) * 2 <= typical_body_fill
            )
            missing_typed_value = any(
                idx in numeric_columns | date_columns and not value.strip()
                for idx, value in enumerate(vals)
            )
            content_break = any(
                value.strip()
                and (
                    (idx in numeric_columns and not _cell_is_numeric(value))
                    or (idx in date_columns and not _cell_is_date_like(value))
                    or len(value.strip()) > text_length_limits.get(idx, 10**9)
                )
                for idx, value in enumerate(vals)
            )
            content_break = content_break or (
                missing_typed_value and _looks_like_footer_prose(joined)
            )
            removable = explicit or blank or (structure_break and content_break)
            candidate = (
                blank
                or (len(non_empty) <= 1 and col_count > 2)
                or (len(non_empty) <= 2 and len(joined.split()) >= 10)
                or _looks_like_footer_prose(joined)
            )
            return removable, candidate

        footer_count = 0
        for row in tail_rows:
            removable, _ = row_signals(row)
            if removable:
                footer_count += 1
            else:
                break
        if footer_count > 0:
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" AS '
                f'SELECT * FROM "{table_name}" LIMIT {row_count - footer_count}'
            )
            return row_count - footer_count, f"footer_stripped_{footer_count}"
        candidate_count = sum(row_signals(row)[1] for row in tail_rows)
        if candidate_count:
            return row_count, f"footer_candidates_{candidate_count}_kept"
    except Exception:
        pass
    return row_count, ""


def _describe_table(table_name: str, conn) -> dict:
    """Return columns_info, col_names, sample_rows, row_count for a loaded table."""
    cols_result = conn.execute(f'DESCRIBE SELECT * FROM "{table_name}"').fetchall()
    columns_info = [(row[0], row[1]) for row in cols_result]
    col_names = [c[0] for c in columns_info]
    sample_result = conn.execute(
        f'SELECT * FROM "{table_name}" LIMIT 3'
    ).fetchall()
    sample_rows = [dict(zip(col_names, row)) for row in sample_result]
    row_count = conn.execute(
        f'SELECT COUNT(*) FROM "{table_name}"'
    ).fetchone()[0]
    return {
        "columns_info": columns_info,
        "col_names": col_names,
        "sample_rows": sample_rows,
        "row_count": row_count,
    }


def _analyze_data_quality(conn, table_name: str, columns_info: list, row_count: int) -> dict:
    """Run post-load data quality checks. Returns quality metadata dict."""
    quality: dict = {}
    if row_count <= 1:
        return quality

    try:
        distinct_count = conn.execute(
            f'SELECT COUNT(*) FROM (SELECT DISTINCT * FROM "{table_name}")'
        ).fetchone()[0]
        if distinct_count < row_count:
            quality["distinct_count"] = distinct_count
    except Exception:
        pass

    null_cols = []
    for col_name, dtype in columns_info[:15]:
        try:
            null_count = conn.execute(
                f'SELECT COUNT(*) FROM "{table_name}" WHERE "{col_name}" IS NULL'
            ).fetchone()[0]
            if null_count > 0 and null_count / row_count > 0.1:
                null_cols.append((col_name, round(null_count / row_count * 100)))
        except Exception:
            pass
    if null_cols:
        quality["null_columns"] = null_cols

    total_rows_info = []
    varchar_cols = [
        (c, d) for c, d in columns_info
        if "CHAR" in d.upper() or "TEXT" in d.upper()
    ]
    for col_name, _dtype in varchar_cols[:5]:
        try:
            total_count = conn.execute(
                f'SELECT COUNT(*) FROM "{table_name}" '
                f"WHERE LOWER(CAST(\"{col_name}\" AS VARCHAR)) "
                f"IN ('total', 'all', 'overall', 'subtotal', 'grand total', "
                f"'all ages', 'all states')"
            ).fetchone()[0]
            if total_count > 0:
                total_rows_info.append((col_name, total_count))
        except Exception:
            pass
    if total_rows_info:
        quality["total_rows"] = total_rows_info

    max_distinct = 40 if row_count <= 100 else 20
    col_distinct: dict[str, list] = {}
    for col_name, _dtype in varchar_cols[:8]:
        try:
            n_distinct = conn.execute(
                f'SELECT COUNT(DISTINCT "{col_name}") FROM "{table_name}"'
            ).fetchone()[0]
            if n_distinct <= 1 or n_distinct > max_distinct:
                continue
            vals = conn.execute(
                f'SELECT "{col_name}" FROM "{table_name}" '
                f'WHERE "{col_name}" IS NOT NULL '
                f'GROUP BY "{col_name}" ORDER BY COUNT(*) DESC LIMIT 10'
            ).fetchall()
            col_distinct[col_name] = [v[0] for v in vals if v[0] is not None]
        except Exception:
            continue
    if col_distinct:
        quality["col_distinct"] = col_distinct

    num_as_text = []
    for col_name, _dtype in varchar_cols[:15]:
        try:
            vals = conn.execute(
                f'SELECT CAST("{col_name}" AS VARCHAR) FROM "{table_name}" '
                f'WHERE "{col_name}" IS NOT NULL '
                f'AND CAST("{col_name}" AS VARCHAR) != \'\' LIMIT 200'
            ).fetchall()
        except Exception:
            continue
        vals = [r[0] for r in vals]
        if len(vals) < 10:
            continue
        ok = [v for v in vals if _cell_is_numeric(v)]
        frac = len(ok) / len(vals)
        if frac >= 0.8:
            sentinels = sorted({v for v in vals if not _cell_is_numeric(v)})[:5]
            num_as_text.append((col_name, round(frac, 2), sentinels))
    if num_as_text:
        quality["numeric_as_text"] = num_as_text

    date_as_text = []
    for col_name, _dtype in varchar_cols[:15]:
        try:
            vals = conn.execute(
                f'SELECT CAST("{col_name}" AS VARCHAR) FROM "{table_name}" '
                f'WHERE "{col_name}" IS NOT NULL '
                f'AND CAST("{col_name}" AS VARCHAR) != \'\' LIMIT 60'
            ).fetchall()
        except Exception:
            continue
        vals = [r[0] for r in vals]
        if len(vals) < 8:
            continue
        if sum(1 for v in vals if _cell_is_date_like(v)) / len(vals) >= 0.7:
            date_as_text.append((col_name, vals[0]))
    if date_as_text:
        quality["date_as_text"] = date_as_text

    return quality


# RE2 patterns shared by the materialized table and the lazy CSV view.
_URL_PREFIX = r"[A-Za-z][A-Za-z0-9+.-]*://"
_URL = _URL_PREFIX + r"""[^\s\p{Z}\p{Cc}<>"\\]+"""
_QUOTED_STRING = r'''(?:"(?:[^"\\\p{Cc}]|\\.)*"|'(?:[^'\\\p{Cc}]|\\.)*')'''
_QUOTED_URL = rf'''(?:"{_URL}"|'{_URL_PREFIX}[^\s\p{{Z}}\p{{Cc}}<>"'\\]+')'''

# Each leaf must be a quoted URL. Keys and opening containers can precede it,
# and closing containers can follow it. json_valid below checks their nesting.
_URL_LEAF = rf'''(?:[\[{{]\s*|{_QUOTED_STRING}\s*:\s*)*{_QUOTED_URL}[\s\]}}]*'''
_URL_LEAVES = rf'''\s*{_URL_LEAF}(?:,\s*{_URL_LEAF})*\s*'''


def normalized_scan_text_sql(ident: str) -> str:
    """Preserve standalone URLs and URL-only structures during text normalization."""
    # Mask quoted strings so both JSON and single-quoted serialized data can
    # use the same JSON syntax check without rewriting the actual cell.
    structure = f"""regexp_replace({ident}, $${_QUOTED_STRING}$$, '""', 'g')"""
    return (
        f"CASE WHEN contains({ident}, '://') AND regexp_matches({ident}, '–|—|--|\u00a0') AND ("
        rf"regexp_full_match({ident}, $$[\s\p{{Z}}]*{_URL}[\s\p{{Z}}]*$$) OR ("
        rf"regexp_matches({ident}, '^\s*[\[{{]') AND "
        f"regexp_full_match({ident}, $${_URL_LEAVES}$$) AND json_valid({structure})"
        f")) THEN {ident} ELSE "
        f"replace(replace(replace(replace({ident}, '–', '-'), '—', '-'), "
        "'--', '-'), chr(160), ' ') END"
    )


def _normalize_unicode_text(conn, table_name: str, columns_info: list) -> None:
    """Normalize Unicode dashes and whitespace in VARCHAR columns.

    Replaces en-dash, em-dash, and double-hyphens with single hyphens,
    and non-breaking spaces with regular spaces, to prevent matching failures.
    """
    varchar_cols = [
        c for c, d in columns_info
        if "CHAR" in d.upper() or "TEXT" in d.upper()
    ]
    if not varchar_cols:
        return
    updates = []
    for col in varchar_cols[:15]:
        safe_col = f'"{col}"'
        updates.append(f"{safe_col} = {normalized_scan_text_sql(safe_col)}")
    if updates:
        try:
            conn.execute(
                f'UPDATE "{table_name}" SET {", ".join(updates)}'
            )
        except Exception:
            pass
