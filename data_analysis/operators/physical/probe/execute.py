"""Inspect column values, ranges, and null rates in a loaded DuckDB table.

Probe records a report for the agent and structured column statistics for
validation without creating a new table."""
from __future__ import annotations

import re

from ...logical import Probe
from ...physical.scan.execute import _value_pattern
from ....executor.state import ExecState, IntermResult


class ProbeError(RuntimeError):
    def __init__(self, kind: str, brief: str, suggestion: str = ""):
        super().__init__(brief)
        self.kind = kind
        self.brief = brief
        self.suggestion = suggestion


_NUMERIC_TYPES = {
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
    "FLOAT", "DOUBLE", "DECIMAL",
}


def _is_numeric(dtype: str) -> bool:
    up = (dtype or "").upper()
    return any(up.startswith(t) for t in _NUMERIC_TYPES)


def _is_varchar(dtype: str) -> bool:
    up = (dtype or "").upper()
    return "CHAR" in up or "TEXT" in up or up == "VARCHAR"


def _is_temporal(dtype: str) -> bool:
    """DuckDB temporal dtype match: TIMESTAMP / TIMESTAMP_NS / TIMESTAMP_MS /
    TIMESTAMP WITH TIME ZONE / DATE / TIME. Date strings stored as VARCHAR
    (e.g. '2024-01-15') do not count — they go through the _is_varchar
    pattern detection path.
    """
    up = (dtype or "").upper().strip()
    return (up.startswith("TIMESTAMP")
            or up == "DATE"
            or up.startswith("TIME"))


# Keep this marker in sync with UnionScan.src_col for per-source ranges.
_UNION_SRC_COL = "__src"
_PER_SRC_LIMIT = 12

_IDENTIFIER_NAME_RX = re.compile(
    r"(?:^|[_\s])(?:id|ids|uid|key|code|number|participant|customer|"
    r"passenger|booking|competition|station)(?:$|[_\s])|(?:id|code)$",
    re.IGNORECASE,
)
_KEY_MIN_DISTINCT = 20
_KEY_MAX_SOURCE_DISTINCT = 50_000
_KEY_MAX_TARGET_ROWS = 200_000
_KEY_MIN_COVERAGE = 0.90
_KEY_MIN_TARGET_UNIQUENESS = 0.80
_KEY_MIN_BEST_MARGIN = 0.20
_KEY_MAX_COMPARISONS = 24


_DATE_LIKE_RX = re.compile(
    r"^\s*(?:"
    r"[A-Z][a-z]{2,8}\.?\s+\d{1,2},?\s+\d{4}"   # August 31, 2024 / Aug 31 2024
    r"|\d{4}-\d{1,2}-\d{1,2}"                     # 2024-01-15
    r"|\d{1,2}/\d{1,2}/\d{2,4}"                   # 08/31/2024
    r")\s*$"
)
# STRPTIME candidate formats + ISO via TRY_CAST. Auto-selected by "parse
# success rate" — no hard-coded format assumption.
_DATE_PARSE_EXPRS = [
    ("ISO",       "TRY_CAST({c} AS DATE)"),
    ("%B %d, %Y", "TRY_STRPTIME({c}, '%B %d, %Y')"),
    ("%b %d, %Y", "TRY_STRPTIME({c}, '%b %d, %Y')"),
    ("%m/%d/%Y",  "TRY_STRPTIME({c}, '%m/%d/%Y')"),
    ("%d/%m/%Y",  "TRY_STRPTIME({c}, '%d/%m/%Y')"),
    ("%Y/%m/%d",  "TRY_STRPTIME({c}, '%Y/%m/%d')"),
]


def _looks_date_varchar(conn, tname: str, qname: str) -> bool:
    """Sample non-null values; treat as a date column only when >=70% match
    common date patterns (cheap pre-check that avoids running STRPTIME on
    every varchar column)."""
    try:
        rows = conn.execute(
            f'SELECT CAST({qname} AS VARCHAR) FROM "{tname}" '
            f'WHERE {qname} IS NOT NULL AND CAST({qname} AS VARCHAR) != \'\' '
            f'LIMIT 30'
        ).fetchall()
    except Exception:
        return False
    vals = [r[0] for r in rows if r[0] is not None]
    if len(vals) < 8:
        return False
    hit = sum(1 for v in vals if _DATE_LIKE_RX.match(str(v)))
    return hit / len(vals) >= 0.7


def _varchar_temporal_report(conn, tname: str, col_name: str, qname: str,
                             has_union_src: bool) -> dict | None:
    """date-pattern VARCHAR column: pick the best format by parse success
    rate → report min/max range (+per-src). Returns {lines, meta} or None
    (not a date / no format parses ≥80% — falls back to the plain varchar
    branch). Mirrors the DATE-dtype temporal branch, with one extra parse step."""
    if not _looks_date_varchar(conn, tname, qname):
        return None
    try:
        total = conn.execute(
            f'SELECT COUNT(*) FROM "{tname}" WHERE {qname} IS NOT NULL'
        ).fetchone()[0]
    except Exception:
        return None
    if not total:
        return None
    best = None  # (label, expr, parsed_n)
    for label, tmpl in _DATE_PARSE_EXPRS:
        expr = tmpl.format(c=qname)
        try:
            n = conn.execute(
                f'SELECT COUNT({expr}) FROM "{tname}" WHERE {qname} IS NOT NULL'
            ).fetchone()[0]
        except Exception:
            continue
        if best is None or n > best[2]:
            best = (label, expr, n)
    if best is None or best[2] / total < 0.8:
        return None
    label, expr, _ = best
    lines: list[str] = []
    meta: dict = {"parsed_as_date": True, "date_format": label}
    try:
        mn, mx = conn.execute(
            f'SELECT MIN({expr}), MAX({expr}) FROM "{tname}"'
        ).fetchone()
    except Exception:
        return None
    meta["min"], meta["max"] = mn, mx
    lines.append(f"    date range (VARCHAR, parsed {label}): min={mn} max={mx}")
    lines.append(
        f"    ⚠ stored as VARCHAR — wrap with {expr.format(c=qname)} "
        f"before any date filter/sort/EXTRACT(year)"
    )
    if has_union_src and col_name != _UNION_SRC_COL:
        try:
            src_rows = conn.execute(
                f'SELECT "{_UNION_SRC_COL}", MIN({expr}) mn, MAX({expr}) mx, '
                f'COUNT(*) rc FROM "{tname}" WHERE {qname} IS NOT NULL '
                f'GROUP BY "{_UNION_SRC_COL}" ORDER BY mn LIMIT {_PER_SRC_LIMIT + 1}'
            ).fetchall()
        except Exception:
            src_rows = []
        if src_rows:
            shown = src_rows[:_PER_SRC_LIMIT]
            meta["per_src_ranges"] = [
                {"src": r[0], "min": r[1], "max": r[2], "rc": r[3]} for r in shown
            ]
            lines.append(f"    per-{_UNION_SRC_COL} date range ({len(shown)}):")
            for r in shown:
                lines.append(f"      {r[0]!r}: [{r[1]}, {r[2]}] rc={r[3]}")
    return {"lines": lines, "meta": meta}


def _resolve_duckdb_name(state: ExecState, ref: str) -> str:
    """Resolve Probe.table to a real DuckDB table name. Accepts alias or
    duckdb_name."""
    if not ref:
        raise ProbeError("probe_no_table", "Probe.table is required")
    if ref in state.loaded_tables:
        return state.loaded_tables[ref].duckdb_name
    for info in state.loaded_tables.values():
        if info.duckdb_name == ref:
            return ref
    # Match the alias normalization in Scan when a caller supplies the full file stem.
    ref_canonical = ref.replace("-", "_").replace(".", "_")[:60]
    if ref_canonical != ref and ref_canonical in state.loaded_tables:
        return state.loaded_tables[ref_canonical].duckdb_name
    raise ProbeError(
        "probe_table_missing",
        f"table {ref!r} not in loaded_tables; run Scan/UnionScan first",
        suggestion=(
            "Probe.table must be an alias listed in `## Loaded tables` "
            "(left square-bracket key) or its duckdb_name"
        ),
    )



# These values select observations for review. Their meaning depends on the source.
_NODATA_SENTINELS = {
    -999, -9999, -99999, -999999, 9999, 99999, 999999,
    -32768, 32767, -32767, 65535, -888, -9.0e36, 9.96921e36,
}

# Short tokens worth surfacing in otherwise numeric columns.
_MISSING_TOKENS = {
    "m", "n", "na", "n/a", "n.a.", "nan", "null", "none", "-", "--", "—",
    "*", "**", ".", "?", "missing", "n/d", "nd", "x", "tr", "trace", "<na>",
}


def _looks_like_missing_token(tok: str) -> bool:
    return str(tok).strip().strip("\"'").lower() in _MISSING_TOKENS


def _detect_numeric_anomalies(mn, mx) -> tuple[list[str], list[dict]]:
    """Flag classic NoData fill values appearing as a numeric column's
    min/max. Zero query — reuses the min/max already computed."""
    hits = []
    for label, v in (("min", mn), ("max", mx)):
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        all_nines = (abs(fv) >= 9990 and float(int(fv)) == fv
                     and set(str(abs(int(fv)))) <= {"9"})
        if fv in _NODATA_SENTINELS or all_nines:
            hits.append((label, v))
    if not hits:
        return [], []
    joined = ", ".join(f"{l}={v}" for l, v in hits)
    return (
        [f"    Observed {joined}. Check the field's fill-value metadata before filtering."],
        [{"type": "nodata_sentinel", "values": [v for _, v in hits]}],
    )


def _detect_varchar_anomalies(conn, tname, qname, top_rows) -> tuple[list[str], list[dict]]:
    """Two cheap red-flags for a VARCHAR column:
      1. numeric contamination → missing-value sentinels (≤2 small aggregates;
         TRY_CAST catches rare tokens regardless of frequency, so a 0.3%-freq
         "M" that never reaches top_values is still found).
      2. composite-encoded values (entity + sub-field in one column) — reuses
         the already-fetched top_rows, zero extra query.
    """
    lines: list[str] = []
    anomalies: list[dict] = []

    num_expr = f"TRY_CAST(REPLACE(CAST({qname} AS VARCHAR), ',', '') AS DOUBLE)"
    try:
        num_ok, total = conn.execute(
            f'SELECT COUNT(*) FILTER (WHERE {num_expr} IS NOT NULL), COUNT(*) '
            f'FROM "{tname}" WHERE {qname} IS NOT NULL '
            f"AND CAST({qname} AS VARCHAR) <> ''"
        ).fetchone()
    except Exception:
        num_ok = total = None
    if total and num_ok is not None and total >= 8:
        frac = num_ok / total
        if 0.5 <= frac < 1.0:
            try:
                bad = conn.execute(
                    f'SELECT DISTINCT CAST({qname} AS VARCHAR) v '
                    f'FROM "{tname}" WHERE {qname} IS NOT NULL '
                    f"AND CAST({qname} AS VARCHAR) <> '' AND {num_expr} IS NULL "
                    f'LIMIT 8'
                ).fetchall()
                toks = [r[0] for r in bad if r[0] is not None]
            except Exception:
                toks = []
            if toks:
                missing_toks = [
                    str(t) for t in toks if _looks_like_missing_token(t)
                ]
                if missing_toks:
                    anomalies.append({
                        "type": "numeric_contamination",
                        "numeric_frac": round(frac, 3),
                        "non_numeric_tokens": missing_toks,
                    })
                    lines.append(
                        f"    {round(frac * 100)}% of non-empty values parse as numbers. "
                        f"Non-numeric examples include {', '.join(repr(t) for t in missing_toks[:6])}."
                    )

    vals = [str(r[0]) for r in (top_rows or []) if r[0] is not None]
    n = len(vals)
    if n >= 4:
        at_frac = sum(1 for v in vals if " @ " in v) / n
        paren_frac = sum(1 for v in vals if re.search(r"\([^)]{1,12}\)", v)) / n
        slash_frac = sum(1 for v in vals if " / " in v) / n
        sig = None
        if at_frac >= 0.4:
            sig = "' @ '"
        elif paren_frac >= 0.6:
            sig = "'(...)' parenthetical codes"
        elif slash_frac >= 0.5:
            sig = "' / '"
        if sig:
            anomalies.append({"type": "composite_encoded", "delimiter": sig})
            lines.append(
                f"    ⚠ ANOMALY: most values contain {sig} — this column may "
                f"encode MULTIPLE fields (e.g. entity + sub-location/code). "
                f"Split/normalize before GROUP BY / JOIN, or you'll over-count "
                f"or mis-match entities."
            )

    return lines, anomalies


def _q_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _normalized_key_expr(qname: str) -> str:
    """Normalize IDs while preserving non-integral values as text."""
    raw = f"TRIM(CAST({qname} AS VARCHAR))"
    return (
        f"CASE WHEN regexp_full_match({raw}, '[+-]?[0-9]+([.]0+)?') "
        f"THEN CAST(TRY_CAST({raw} AS DECIMAL(38, 0)) AS VARCHAR) "
        f"ELSE LOWER({raw}) END"
    )


def _key_overlap_candidate(
    state: ExecState,
    source_table: str,
    source_col: str,
    source_dtype: str,
    source_distinct: int | None,
) -> dict | None:
    """Return one unambiguous high-coverage cross-source key candidate."""
    if (
        not _IDENTIFIER_NAME_RX.search(source_col)
        or not (_is_numeric(source_dtype) or _is_varchar(source_dtype))
        or source_distinct is None
        or not (_KEY_MIN_DISTINCT <= source_distinct <= _KEY_MAX_SOURCE_DISTINCT)
    ):
        return None

    source_alias = next(
        (
            alias for alias, info in state.loaded_tables.items()
            if info.duckdb_name == source_table
        ),
        source_table,
    )
    src_qcol = _q_ident(source_col)
    src_norm = _normalized_key_expr(src_qcol)
    candidates: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for target_alias, info in state.loaded_tables.items():
        if info.duckdb_name == source_table:
            continue
        if not info.source_path or info.source_path.startswith("("):
            continue
        if not (_KEY_MIN_DISTINCT <= info.row_count <= _KEY_MAX_TARGET_ROWS):
            continue
        for target_col, target_dtype in info.columns:
            if len(seen) >= _KEY_MAX_COMPARISONS:
                break
            key = (info.duckdb_name, target_col)
            if key in seen or not _IDENTIFIER_NAME_RX.search(target_col):
                continue
            if not (_is_numeric(target_dtype) or _is_varchar(target_dtype)):
                continue
            seen.add(key)
            dst_qcol = _q_ident(target_col)
            dst_norm = _normalized_key_expr(dst_qcol)
            try:
                stats = state.conn.execute(
                    f"WITH src AS ("
                    f"  SELECT {src_norm} AS key FROM {_q_ident(source_table)} "
                    f"  WHERE {src_qcol} IS NOT NULL "
                    f"    AND TRIM(CAST({src_qcol} AS VARCHAR)) <> ''"
                    f"), dst AS ("
                    f"  SELECT {dst_norm} AS key FROM {_q_ident(info.duckdb_name)} "
                    f"  WHERE {dst_qcol} IS NOT NULL "
                    f"    AND TRIM(CAST({dst_qcol} AS VARCHAR)) <> ''"
                    f"), dst_keys AS (SELECT DISTINCT key FROM dst) "
                    f"SELECT "
                    f"  (SELECT COUNT(*) FROM src), "
                    f"  (SELECT COUNT(DISTINCT key) FROM src), "
                    f"  (SELECT COUNT(*) FROM dst), "
                    f"  (SELECT COUNT(DISTINCT key) FROM dst), "
                    f"  (SELECT COUNT(*) FROM src WHERE key IN "
                    f"     (SELECT key FROM dst_keys)), "
                    f"  (SELECT COUNT(DISTINCT key) FROM src WHERE key IN "
                    f"     (SELECT key FROM dst_keys))"
                ).fetchone()
            except Exception:
                continue
            (
                src_rows,
                src_distinct_n,
                dst_rows,
                dst_distinct_n,
                matched_rows,
                matched_distinct,
            ) = stats
            if not src_rows or not src_distinct_n or not dst_rows:
                continue
            target_uniqueness = dst_distinct_n / dst_rows
            row_coverage = matched_rows / src_rows
            distinct_coverage = matched_distinct / src_distinct_n
            if target_uniqueness < _KEY_MIN_TARGET_UNIQUENESS:
                continue
            candidates.append({
                "source_table": source_alias,
                "source_column": source_col,
                "target_table": target_alias,
                "target_column": target_col,
                "source_rows": src_rows,
                "source_distinct": src_distinct_n,
                "matched_rows": matched_rows,
                "matched_distinct": matched_distinct,
                "row_coverage": row_coverage,
                "distinct_coverage": distinct_coverage,
                "score": min(row_coverage, distinct_coverage),
            })

    if not candidates:
        return None
    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = candidates[0]
    if (
        best["row_coverage"] < _KEY_MIN_COVERAGE
        or best["distinct_coverage"] < _KEY_MIN_COVERAGE
    ):
        return None
    if (
        len(candidates) > 1
        and best["score"] - candidates[1]["score"] < _KEY_MIN_BEST_MARGIN
    ):
        return None
    best.pop("score", None)
    return best


def execute_probe(op: Probe, state: ExecState) -> IntermResult:
    tname = _resolve_duckdb_name(state, op.table)

    try:
        row_count = state.conn.execute(
            f'SELECT COUNT(*) FROM "{tname}"'
        ).fetchone()[0]
        cols = [(r[0], r[1]) for r in
                state.conn.execute(f'DESCRIBE SELECT * FROM "{tname}"').fetchall()]
    except Exception as e:
        raise ProbeError(
            "probe_describe_failed",
            f"cannot describe {tname!r}: {type(e).__name__}: {e}",
        )

    if op.columns:
        avail = {c[0] for c in cols}
        wanted = [c for c in op.columns if c in avail]
        missing = [c for c in op.columns if c not in avail]
        probe_cols = [c for c in cols if c[0] in wanted]
    else:
        probe_cols = cols[: op.max_columns]
        missing = []

    has_union_src = any(c[0] == _UNION_SRC_COL for c in cols)

    lines: list[str] = [f'Probe "{tname}" ({row_count} rows):']
    if missing:
        lines.append(f"  ⚠ columns not in schema: {missing} (skipped)")

    probe_meta: dict[str, dict] = {}

    for col_name, dtype in probe_cols:
        qname = f'"{col_name}"'
        col_meta: dict = {"dtype": dtype}

        null_pct = None
        if op.include_range and row_count > 0:
            try:
                null_count = state.conn.execute(
                    f'SELECT COUNT(*) FROM "{tname}" WHERE {qname} IS NULL'
                ).fetchone()[0]
                null_pct = round(100 * null_count / row_count, 1)
                col_meta["null_pct"] = null_pct
            except Exception:
                pass

        distinct_n = None
        try:
            distinct_n = state.conn.execute(
                f'SELECT COUNT(DISTINCT {qname}) FROM "{tname}"'
            ).fetchone()[0]
            col_meta["distinct_n"] = distinct_n
        except Exception:
            pass

        header_bits = [f'{col_name!r} {dtype}']
        if distinct_n is not None:
            header_bits.append(f"distinct={distinct_n}")
        if null_pct is not None and null_pct > 0:
            header_bits.append(f"null%={null_pct}")

        header = "  " + ", ".join(header_bits) + ":"
        entry_lines = [header]

        if _is_numeric(dtype) and op.include_range and row_count > 0:
            try:
                mn, mx = state.conn.execute(
                    f'SELECT MIN({qname}), MAX({qname}) FROM "{tname}"'
                ).fetchone()
                col_meta["min"] = mn
                col_meta["max"] = mx
                entry_lines.append(f"    range: min={mn} max={mx}")
                a_lines, a_meta = _detect_numeric_anomalies(mn, mx)
                if a_meta:
                    col_meta.setdefault("anomalies", []).extend(a_meta)
                    entry_lines.extend(a_lines)
            except Exception:
                pass

        if _is_temporal(dtype) and op.include_range and row_count > 0:
            try:
                mn, mx = state.conn.execute(
                    f'SELECT MIN({qname}), MAX({qname}) FROM "{tname}"'
                ).fetchone()
                col_meta["min"] = mn
                col_meta["max"] = mx
                entry_lines.append(f"    range: min={mn} max={mx}")
                try:
                    sample = state.conn.execute(
                        f'SELECT {qname} FROM "{tname}" '
                        f'WHERE {qname} IS NOT NULL LIMIT 1'
                    ).fetchone()
                    if sample and sample[0] is not None:
                        col_meta["sample"] = sample[0]
                        entry_lines.append(f"    sample: {sample[0]!r}")
                except Exception:
                    pass
                if has_union_src and col_name != _UNION_SRC_COL:
                    try:
                        src_rows = state.conn.execute(
                            f'SELECT "{_UNION_SRC_COL}", '
                            f'MIN({qname}) AS mn, MAX({qname}) AS mx, '
                            f'COUNT(*) AS rc '
                            f'FROM "{tname}" '
                            f'WHERE {qname} IS NOT NULL '
                            f'GROUP BY "{_UNION_SRC_COL}" '
                            f'ORDER BY mn '
                            f'LIMIT {_PER_SRC_LIMIT + 1}'
                        ).fetchall()
                    except Exception:
                        src_rows = []
                    if src_rows:
                        truncated = len(src_rows) > _PER_SRC_LIMIT
                        shown = src_rows[:_PER_SRC_LIMIT]
                        col_meta["per_src_ranges"] = [
                            {"src": r[0], "min": r[1], "max": r[2], "rc": r[3]}
                            for r in shown
                        ]
                        entry_lines.append(
                            f"    per-{_UNION_SRC_COL} range "
                            f"({len(shown)}{' of ' + str(len(src_rows)) if truncated else ''}):"
                        )
                        for r in shown:
                            entry_lines.append(
                                f"      {r[0]!r}: [{r[1]}, {r[2]}] rc={r[3]}"
                            )
                        if truncated:
                            entry_lines.append(
                                f"      … {len(src_rows) - _PER_SRC_LIMIT}+ more sources"
                            )
            except Exception:
                pass

        varchar_date = None
        if _is_varchar(dtype) and op.include_range and row_count > 0:
            varchar_date = _varchar_temporal_report(
                state.conn, tname, col_name, qname, has_union_src)
            if varchar_date:
                col_meta.update(varchar_date["meta"])
                entry_lines.extend(varchar_date["lines"])

        if (_is_varchar(dtype) or (distinct_n is not None and distinct_n <= op.max_values * 3)) \
                and not varchar_date:
            # Include every value of a small enum so the report can establish membership.
            SMALL_ENUM_FULL_LIMIT = 30
            limit = (
                distinct_n
                if (distinct_n is not None
                    and distinct_n <= SMALL_ENUM_FULL_LIMIT)
                else op.max_values
            )
            try:
                rows = state.conn.execute(
                    f'SELECT {qname}, COUNT(*) AS n FROM "{tname}" '
                    f'WHERE {qname} IS NOT NULL '
                    f'GROUP BY {qname} ORDER BY n DESC LIMIT {limit}'
                ).fetchall()
                if rows:
                    col_meta["top_values"] = [
                        {"value": r[0], "count": r[1]} for r in rows
                    ]
                    vals = ", ".join(
                        f"{str(r[0])[:40]!r}×{r[1]}" for r in rows
                    )
                    if distinct_n is not None and distinct_n > limit:
                        vals += f", … {distinct_n - limit} more"
                    entry_lines.append(f"    top_values: {vals}")
                    if _is_varchar(dtype):
                        pats: dict[str, int] = {}
                        for r in rows[:20]:
                            v = r[0]
                            if v is None:
                                continue
                            p = _value_pattern(str(v))
                            pats[p] = pats.get(p, 0) + int(r[1])
                        if pats:
                            non_text = {k: v for k, v in pats.items() if k != "text"}
                            if non_text:
                                top_pat = max(non_text, key=non_text.get)
                                col_meta["pattern"] = top_pat
                                entry_lines.append(
                                    f"    pattern: {top_pat} "
                                    f"(VARCHAR column carries non-string semantics; "
                                    f"strip/cast before arithmetic)"
                                )
                    if _is_varchar(dtype):
                        a_lines, a_meta = _detect_varchar_anomalies(
                            state.conn, tname, qname, rows)
                        if a_meta:
                            col_meta.setdefault("anomalies", []).extend(a_meta)
                            entry_lines.extend(a_lines)
            except Exception:
                pass

        key_candidate = _key_overlap_candidate(
            state, tname, col_name, dtype, distinct_n,
        )
        if key_candidate:
            col_meta["key_overlap_candidate"] = key_candidate
            entry_lines.append(
                "    possible key evidence: "
                f"{key_candidate['source_table']}.{col_name} ↔ "
                f"{key_candidate['target_table']}."
                f"{key_candidate['target_column']}; "
                f"row coverage {key_candidate['matched_rows']}/"
                f"{key_candidate['source_rows']} "
                f"({key_candidate['row_coverage'] * 100:.2f}%); "
                f"distinct coverage {key_candidate['matched_distinct']}/"
                f"{key_candidate['source_distinct']} "
                f"({key_candidate['distinct_coverage'] * 100:.2f}%)."
            )
            entry_lines.append(
                "    Value overlap does not establish semantic equivalence; "
                "verify field meaning before joining."
            )

        probe_meta[col_name] = col_meta
        lines.extend(entry_lines)

    report = "\n".join(lines)
    return IntermResult(
        scalar=report,
        row_count=1,
        physical_kind="probe",
        probe_meta=probe_meta,
    )
