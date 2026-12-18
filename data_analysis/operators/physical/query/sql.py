"""Execute DuckDB queries, inspect result tables, and track exported files.

Attach schema hints to binding failures and record diagnostic observations
for empty results and window functions."""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from ...logical import Query
from ...physical.answer.execute import try_extract_scalar
from ...physical.helpers import q
from ....executor.state import ExecState, IntermResult, TableInfo


class QuerySQLError(RuntimeError):
    """Query execution error.

    The upstream_schema / specialist_trace / specialist_giveup fields
    mirror StructuredFailure so the agent's next-turn prompt can see the
    real column list, the closest-column guess, and what the op-internal
    specialist tried.
    """
    def __init__(self, kind: str, brief: str, last_sql: str = "",
                 suggestion: str = "", upstream_schema: str = "",
                 specialist_trace: list[dict] | None = None,
                 specialist_giveup: bool = False):
        super().__init__(brief)
        self.kind = kind
        self.brief = brief
        self.last_sql = last_sql
        self.suggestion = suggestion
        self.upstream_schema = upstream_schema
        self.specialist_trace = specialist_trace or []
        self.specialist_giveup = specialist_giveup


_CREATE_RELATION_RE = re.compile(
    r'\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?(?:TABLE|VIEW)\s+'
    r'(?:IF\s+NOT\s+EXISTS\s+)?(?:"((?:[^"]|"")+)"|([\w$]+))',
    re.IGNORECASE,
)
# Matches a SQL head starting with `CREATE [TEMP|TEMPORARY]? TABLE` that
# has neither `OR REPLACE` nor `IF NOT EXISTS`. Used by `_wrap_and_run`
# to force-inject OR REPLACE so the agent doesn't hit `Table already
# exists` when re-emitting the same table name.
_ENSURE_OR_REPLACE_RE = re.compile(
    r'^(\s*)create((?:\s+(?:temp|temporary))?)\s+table\b(?!\s+if\s+not\s+exists\b)',
    re.IGNORECASE,
)
_READ_CSV_AUTO_RE = re.compile(r'read_csv_auto\s*\(', re.IGNORECASE)
_READ_CSV_ARGS_RE = re.compile(r"read_csv\(([^)]+)\)", re.IGNORECASE)
_SANITIZE_TABLE_RE = re.compile(r"[^A-Za-z0-9_]")


def _sanitize_table_name(name: str) -> str:
    if not name:
        return ""
    return _SANITIZE_TABLE_RE.sub("", name)


def _created_relation_name(sql: str) -> str:
    """Infer an unqualified target. A schema prefix alone is never an output name."""
    match = _CREATE_RELATION_RE.match(sql)
    if match is None or _strip_leading_sql_comments(sql[match.end():]).startswith("."):
        return ""
    quoted, bare = match.groups()
    return bare or quoted.replace('""', '"')


def query_output_name(op: Query, state: ExecState) -> str:
    return _sanitize_table_name(op.output) or f"_q_{len(state.trajectory)}"


def _strip_leading_sql_comments(sql: str) -> str:
    """Remove only consecutive line or block comments at the start of SQL, preserving comments in the query body."""
    pos = 0
    while True:
        while pos < len(sql) and sql[pos].isspace():
            pos += 1
        if sql.startswith("--", pos):
            newline = sql.find("\n", pos + 2)
            if newline < 0:
                return ""
            pos = newline + 1
            continue
        if sql.startswith("/*", pos):
            end = sql.find("*/", pos + 2)
            if end < 0:
                return sql[pos:]
            pos = end + 2
            continue
        return sql[pos:]

# The 32 KiB limit applies only to observation text sent to the agent prompt.
# Full intermediate tables remain intact in DuckDB. Oversized results expose
# an explicitly labeled bounded sample that cannot prove full-result properties.
_QUERY_OBSERVATION_MAX_CHARS = 32 * 1024
_QUERY_OBSERVATION_SAMPLE_HEAD_ROWS = 2
_QUERY_OBSERVATION_SAMPLE_RANDOM_ROWS = 2
_QUERY_OBSERVATION_SAMPLE_TAIL_ROWS = 2
_QUERY_OBSERVATION_SAMPLE_SEED = 42
_QUERY_OBSERVATION_SAMPLE_MAX_COLS = 24
_QUERY_OBSERVATION_SAMPLE_MAX_VALUE_CHARS = 160


def _bounded_observation_row(row: dict) -> dict:
    """Bound column count and value length in each sample row so very wide or long rows do not overwhelm the prompt."""
    bounded = {}
    items = list(row.items())
    for name, value in items[:_QUERY_OBSERVATION_SAMPLE_MAX_COLS]:
        text = str(value)
        bounded[name] = (
            text[:_QUERY_OBSERVATION_SAMPLE_MAX_VALUE_CHARS] + " …"
            if len(text) > _QUERY_OBSERVATION_SAMPLE_MAX_VALUE_CHARS
            else value
        )
    if len(items) > _QUERY_OBSERVATION_SAMPLE_MAX_COLS:
        bounded["… omitted columns"] = (
            len(items) - _QUERY_OBSERVATION_SAMPLE_MAX_COLS
        )
    return bounded


def _sample_query_rows(
    state: ExecState,
    table_name: str,
    names: list[str],
    row_count: int,
    fallback_rows: list[dict],
) -> list[dict]:
    """Return head, fixed-seed reservoir, and tail samples, deduplicated by content."""
    table = q(table_name)
    queries = [
        f"SELECT * FROM {table} "
        f"LIMIT {_QUERY_OBSERVATION_SAMPLE_HEAD_ROWS}",
        f"SELECT * FROM {table} USING SAMPLE reservoir("
        f"{_QUERY_OBSERVATION_SAMPLE_RANDOM_ROWS} ROWS) "
        f"REPEATABLE({_QUERY_OBSERVATION_SAMPLE_SEED})",
        f"SELECT * FROM {table} "
        f"LIMIT {_QUERY_OBSERVATION_SAMPLE_TAIL_ROWS} "
        f"OFFSET {max(0, row_count - _QUERY_OBSERVATION_SAMPLE_TAIL_ROWS)}",
    ]
    sampled = []
    seen = set()
    try:
        for sql in queries:
            for values in state.conn.execute(sql).fetchall():
                key = repr(values)
                if key in seen:
                    continue
                seen.add(key)
                sampled.append(
                    _bounded_observation_row(dict(zip(names, values)))
                )
    except Exception:
        return [
            _bounded_observation_row(row)
            for row in fallback_rows[
                :_QUERY_OBSERVATION_SAMPLE_HEAD_ROWS
                + _QUERY_OBSERVATION_SAMPLE_RANDOM_ROWS
                + _QUERY_OBSERVATION_SAMPLE_TAIL_ROWS
            ]
        ]
    return sampled


def _capture_query_observation(
    state: ExecState,
    table_name: str,
    columns: list[tuple[str, str]],
    row_count: int,
    producer: str = "query",
) -> tuple[list[dict], str, str]:
    """Return small results in full and large results as explicitly labeled, memory-bounded samples."""

    names = [name for name, _dtype in columns]
    used_chars = len(", ".join(f"{name!r}:{dtype}" for name, dtype in columns))
    rows: list[dict] = []
    cursor = state.conn.execute(f'SELECT * FROM "{table_name}"')
    while True:
        batch = cursor.fetchmany(64)
        if not batch:
            return rows, "complete", ""
        for values in batch:
            row = dict(zip(names, values))
            used_chars += len(f"  row: {row}\n")
            if used_chars > _QUERY_OBSERVATION_MAX_CHARS:
                result_kind = f"{producer}_result_sampled"
                narrow_with = "Query" if producer == "query" else "Python result"
                sampled_rows = _sample_query_rows(
                    state, table_name, names, row_count, rows
                )
                note = (
                    f"{result_kind}: {row_count} rows exceed the "
                    f"{_QUERY_OBSERVATION_MAX_CHARS}-character complete-observation "
                    f"limit; showing {len(sampled_rows)} bounded sample rows "
                    "(head + deterministic reservoir seed 42 + tail). "
                    "This sample is partial and cannot prove a full-domain claim. "
                    f"Validate exact claims with a narrower {narrow_with} using "
                    "aggregation, filtering, or LIMIT."
                )
                return sampled_rows, "sampled", note
            rows.append(row)


def _rewrite_backticks(sql: str) -> tuple[str, int]:
    """Convert backtick identifiers to double quotes and count replacements."""
    if "`" not in sql:
        return sql, 0
    out: list[str] = []
    i, n = 0, len(sql)
    in_squote = False
    in_dquote = False
    n_replaced = 0
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_squote:
            out.append(ch)
            if ch == "'" and nxt == "'":
                out.append(nxt); i += 2; continue
            if ch == "'":
                in_squote = False
            i += 1; continue
        if in_dquote:
            out.append(ch)
            if ch == '"' and nxt == '"':
                out.append(nxt); i += 2; continue
            if ch == '"':
                in_dquote = False
            i += 1; continue
        if ch == "'":
            in_squote = True
            out.append(ch); i += 1; continue
        if ch == '"':
            in_dquote = True
            out.append(ch); i += 1; continue
        if ch == "`":
            j = sql.find("`", i + 1)
            if j == -1:
                out.append(ch); i += 1; continue
            ident = sql[i + 1:j]
            # Inside DuckDB double quotes, `"` must be escaped as `""`
            out.append('"' + ident.replace('"', '""') + '"')
            n_replaced += 1
            i = j + 1
            continue
        out.append(ch); i += 1
    return "".join(out), n_replaced


def _contains_unquoted_semicolon(sql: str) -> bool:
    """Detect whether the SQL contains a `;` outside string literals
    (a multi-statement signal).

    Mini state machine: tracks `'` and `"` quotes, `\\` escapes, `--`
    line comments and `/* */` block comments; returns True on a `;`
    seen in the no-quote / no-comment state.

    Used in the SELECT/WITH branch of `_wrap_and_run` to reject
    multi-statement SQL early — DuckDB cannot wrap
    `CREATE TABLE x AS (SELECT ...; SELECT ...)`.
    """
    i, n = 0, len(sql)
    in_squote = False
    in_dquote = False
    in_line_comment = False
    in_block_comment = False
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_squote:
            # In SQL strings `''` is an escaped `'` and does not close
            if ch == "'" and nxt == "'":
                i += 2
                continue
            if ch == "'":
                in_squote = False
            i += 1
            continue
        if in_dquote:
            if ch == '"' and nxt == '"':
                i += 2
                continue
            if ch == '"':
                in_dquote = False
            i += 1
            continue
        if ch == "'":
            in_squote = True
        elif ch == '"':
            in_dquote = True
        elif ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        elif ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        elif ch == ";":
            return True
        i += 1
    return False



# Matches the common DuckDB BinderException wordings:
#   `Referenced column "Year" not found ...`
#   `column "Year" does not exist ...`
#   `column Year not found in FROM clause`
_MISSING_COL_RE = re.compile(
    r'(?:referenced\s+)?column\s+"?([A-Za-z0-9_\- $%/.()]+?)"?\s+'
    r'(?:not\s+found|does\s+not\s+exist)',
    re.IGNORECASE,
)


def _all_known_columns(state: ExecState) -> list[tuple[str, str]]:
    """(column_name, table_alias) for every loaded table's DESCRIBE."""
    out: list[tuple[str, str]] = []
    for alias, info in state.loaded_tables.items():
        for c in info.columns:
            out.append((c[0], alias))
    return out


def _fuzzy_col_hint(err_brief: str, state: ExecState) -> tuple[str, str]:
    """Try to extract a missing column name from a BinderException-like
    error and find close matches across all loaded tables.

    Returns (suggestion, upstream_schema). Empty strings mean no signal.
    """
    m = _MISSING_COL_RE.search(err_brief)
    if not m:
        return "", ""
    wanted = m.group(1).strip()
    all_cols = _all_known_columns(state)
    if not all_cols:
        return "", ""
    names = [c for c, _ in all_cols]
    close = difflib.get_close_matches(wanted, names, n=3, cutoff=0.5)
    if not close:
        low = wanted.strip().lower()
        close = [c for c in names if c.strip().lower() == low][:3]
    if close:
        owners: list[str] = []
        for c in close:
            for cc, alias in all_cols:
                if cc == c and alias not in owners:
                    owners.append(alias)
                    break
        sug = f'did you mean {close[0]!r}?'
        if len(close) > 1:
            sug += f" (or {', '.join(repr(c) for c in close[1:])})"
        if owners:
            sug += f" — in {owners[0]}"
        upstream = "; ".join(
            f'{alias}: [{", ".join(c[0] for c in info.columns[:12])}]'
            for alias, info in list(state.loaded_tables.items())[:3]
        )
        return sug, upstream
    upstream = "; ".join(
        f'{alias}: [{", ".join(c[0] for c in info.columns[:12])}]'
        for alias, info in list(state.loaded_tables.items())[:3]
    )
    return "", upstream




def _norm_sql_ident(s: str) -> str:
    s = (s or "").strip()
    for ch in '"`':
        s = s.strip(ch)
    if "." in s:
        s = s.rsplit(".", 1)[-1]
        for ch in '"`':
            s = s.strip(ch)
    return s.lower()


def _parse_sql_for_diagnosis(sql: str):
    try:
        import sqlglot
        return sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return None



def _diagnosis_tables(ast, op: Query, state: ExecState) -> tuple[dict, dict, dict]:
    """Return (alias->table_ref, table_ref->columns, table_ref->types).

    table_ref is the name DuckDB can DESCRIBE directly. CTE names are ignored
    automatically because DESCRIBE fails outside the original query.
    """
    alias_to_table: dict[str, str] = {}
    schemas: dict[str, list[tuple[str, str]]] = {}
    type_by_table: dict[str, dict[str, str]] = {}

    def add_table_ref(ref: str, aliases: list[str]) -> None:
        if not ref or ref in schemas:
            return
        try:
            cols = [(r[0], r[1]) for r in state.conn.execute(
                f"DESCRIBE SELECT * FROM {q(ref)}"
            ).fetchall()]
        except Exception:
            return
        if not cols:
            return
        schemas[ref] = cols
        type_by_table[ref] = {_norm_sql_ident(c): t for c, t in cols}
        for a in aliases + [ref]:
            if a:
                alias_to_table[_norm_sql_ident(a)] = ref

    if ast is not None:
        try:
            import sqlglot.expressions as exp
            for t in ast.find_all(exp.Table):
                name = getattr(t, "name", "") or ""
                alias = getattr(t, "alias_or_name", "") or ""
                add_table_ref(name, [alias])
        except Exception:
            pass

    # Explicit dependencies are a diagnostic fallback when SQL parsing fails
    # or the query uses a view.
    for ref in list(op.inputs or ())[:4]:
        add_table_ref(ref, [ref])

    return alias_to_table, schemas, type_by_table


def _actual_col_name(schemas: dict, table_ref: str, col_name: str) -> str:
    want = _norm_sql_ident(col_name)
    for c, _ in schemas.get(table_ref, []):
        if _norm_sql_ident(c) == want:
            return c
    return col_name


def _resolve_column_ref(col, alias_to_table: dict, schemas: dict) -> tuple[str, str] | None:
    table_token = getattr(col, "table", "") or ""
    col_name = getattr(col, "name", "") or ""
    if not col_name:
        return None
    if table_token:
        table_ref = alias_to_table.get(_norm_sql_ident(table_token))
        if table_ref:
            return table_ref, _actual_col_name(schemas, table_ref, col_name)
        return None

    # Unqualified column: only resolve when unique across known inputs.
    hits: list[tuple[str, str]] = []
    want = _norm_sql_ident(col_name)
    for table_ref, cols in schemas.items():
        for c, _ in cols:
            if _norm_sql_ident(c) == want:
                hits.append((table_ref, c))
                break
    if len(hits) == 1:
        return hits[0]
    return None


class _FilterLiteral(NamedTuple):
    value: str
    sql: str
    is_string: bool
    is_number: bool


def _literal_value(node) -> _FilterLiteral | None:
    try:
        import sqlglot.expressions as exp
    except Exception:
        return None
    inner = node.this if isinstance(node, (exp.Cast, exp.Neg)) else node
    if not isinstance(inner, exp.Literal):
        return None
    value = str(inner.this)
    if isinstance(node, exp.Neg):
        value = "-" + value
    return _FilterLiteral(value, node.sql(dialect="duckdb", comments=False), node.is_string, node.is_number)


def _collect_filter_predicates(ast, alias_to_table: dict, schemas: dict) -> list[dict]:
    if ast is None:
        return []
    try:
        import sqlglot.expressions as exp
    except Exception:
        return []

    out: list[dict] = []
    cmp_map = (
        (exp.EQ, "="), (exp.GT, ">"), (exp.GTE, ">="),
        (exp.LT, "<"), (exp.LTE, "<="),
    )
    inverse = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "=": "="}
    for cls, op_text in cmp_map:
        for node in ast.find_all(cls):
            left, right = node.this, node.expression
            lit = _literal_value(right)
            if isinstance(left, exp.Column) and lit is not None:
                resolved = _resolve_column_ref(left, alias_to_table, schemas)
                if resolved:
                    out.append({
                        "kind": "eq" if op_text == "=" else "cmp",
                        "table": resolved[0], "column": resolved[1],
                        "op": op_text, "values": [lit],
                    })
                continue
            lit = _literal_value(left)
            if isinstance(right, exp.Column) and lit is not None:
                resolved = _resolve_column_ref(right, alias_to_table, schemas)
                if resolved:
                    out.append({
                        "kind": "eq" if op_text == "=" else "cmp",
                        "table": resolved[0], "column": resolved[1],
                        "op": inverse[op_text], "values": [lit],
                    })

    for inn in ast.find_all(exp.In):
        col = inn.this
        if not isinstance(col, exp.Column):
            continue
        resolved = _resolve_column_ref(col, alias_to_table, schemas)
        if not resolved:
            continue
        vals = []
        for it in (inn.expressions or []):
            lit = _literal_value(it)
            if lit is not None:
                vals.append(lit)
        if vals:
            out.append({
                "kind": "in", "table": resolved[0], "column": resolved[1],
                "op": "IN", "values": vals,
            })

    for between in ast.find_all(exp.Between):
        col = between.this
        if not isinstance(col, exp.Column):
            continue
        low = _literal_value(between.args.get("low"))
        high = _literal_value(between.args.get("high"))
        resolved = _resolve_column_ref(col, alias_to_table, schemas)
        if resolved and low is not None and high is not None:
            out.append({
                "kind": "between", "table": resolved[0], "column": resolved[1],
                "op": "BETWEEN", "values": [low, high],
            })
    return out


def _collect_join_pairs(ast, alias_to_table: dict, schemas: dict) -> list[tuple[str, str, str, str]]:
    if ast is None:
        return []
    try:
        import sqlglot.expressions as exp
    except Exception:
        return []
    pairs: list[tuple[str, str, str, str]] = []
    for join in ast.find_all(exp.Join):
        on_clause = join.args.get("on")
        if on_clause is None:
            continue
        for eq in on_clause.find_all(exp.EQ):
            left, right = eq.this, eq.expression
            if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
                continue
            l_res = _resolve_column_ref(left, alias_to_table, schemas)
            r_res = _resolve_column_ref(right, alias_to_table, schemas)
            if l_res and r_res and l_res != r_res:
                pairs.append((l_res[0], l_res[1], r_res[0], r_res[1]))
    return pairs


_NUMERIC_TYPE_RE = re.compile(
    r"^(?:U?TINYINT|U?SMALLINT|U?INTEGER|U?BIGINT|HUGEINT|FLOAT|DOUBLE|DECIMAL)",
    re.IGNORECASE,
)


def _as_float(v) -> float | None:
    try:
        return float(str(v).replace(",", ""))
    except Exception:
        return None


def _column_snapshot(state: ExecState, table_ref: str, col_name: str,
                     distinct_limit: int = 50) -> dict:
    qcol = q(col_name)
    out: dict = {"values": [], "distinct_n": None, "min": None, "max": None}
    try:
        out["distinct_n"] = int(state.conn.execute(
            f"SELECT COUNT(DISTINCT {qcol}) FROM {q(table_ref)}"
        ).fetchone()[0])
    except Exception:
        pass
    try:
        rows = state.conn.execute(
            f"SELECT DISTINCT {qcol} FROM {q(table_ref)} "
            f"WHERE {qcol} IS NOT NULL LIMIT {distinct_limit}"
        ).fetchall()
        out["values"] = [r[0] for r in rows if r and r[0] is not None]
    except Exception:
        pass
    try:
        mn, mx = state.conn.execute(
            f"SELECT MIN({qcol}), MAX({qcol}) FROM {q(table_ref)} "
            f"WHERE {qcol} IS NOT NULL"
        ).fetchone()
        out["min"], out["max"] = mn, mx
    except Exception:
        pass
    return out


def _format_values(vals: list, limit: int = 8) -> str:
    parts = []
    for v in vals[:limit]:
        s = str(v)
        parts.append(repr(s[:35] + " ..." if len(s) > 35 else s))
    if len(vals) > limit:
        parts.append(f"+{len(vals) - limit} more")
    return ", ".join(parts)


def _missing_filter_literals(
    state: ExecState, table: str, column: str, literals: list[_FilterLiteral], values: list,
) -> list[str]:
    # A missing text representation is only a candidate. DuckDB decides equality
    # using the actual column, its collation, and the literal's type and casts.
    observed = {str(value) for value in values}
    candidates = dict.fromkeys(lit.sql for lit in literals if lit.value not in observed)
    if not candidates:
        return []
    checks = ", ".join(
        f"count(*) FILTER (WHERE {q(column)} = {lit})" for lit in candidates
    )
    try:
        counts = state.conn.execute(f"SELECT {checks} FROM {q(table)}").fetchall()[0]
    except Exception:
        # A comparison that cannot be evaluated independently proves no absence.
        return []
    return [lit for lit, count in zip(candidates, counts) if count == 0]


def _predicate_diagnosis_lines(
    state: ExecState, predicates: list[dict], type_by_table: dict,
) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    suggestions: list[str] = []
    seen: set[tuple] = set()
    for pred in predicates[:8]:
        key = (pred["kind"], pred["table"], pred["column"], pred["op"],
               tuple(lit.sql for lit in pred["values"]))
        if key in seen:
            continue
        seen.add(key)
        table_ref = pred["table"]
        col = pred["column"]
        dtype = type_by_table.get(table_ref, {}).get(_norm_sql_ident(col), "?")
        snap = _column_snapshot(state, table_ref, col)
        vals = snap.get("values") or []
        distinct_n = snap.get("distinct_n")
        lit_vals = [lit.value for lit in pred["values"]]
        lit_s = ", ".join(lit.sql for lit in pred["values"][:4])

        reason = ""
        exact_enum = isinstance(distinct_n, int) and distinct_n <= 50
        if pred["kind"] in ("eq", "in") and exact_enum:
            missing = _missing_filter_literals(state, table_ref, col, pred["values"], vals)
            if missing:
                reason = f"literal(s) [{', '.join(missing)}] not present"
                if pred["kind"] == "in":
                    reason += " when tested individually with ="
                suggestions.append(
                    f"Use exact {table_ref}.{col} values from the diagnostic, "
                    "or Probe that column before retrying."
                )

        mn, mx = snap.get("min"), snap.get("max")
        min_f, max_f = _as_float(mn), _as_float(mx)
        num_dtype = bool(_NUMERIC_TYPE_RE.match(dtype or ""))
        if num_dtype and min_f is not None and max_f is not None:
            lit_f = [_as_float(v) for v in lit_vals]
            if pred["kind"] == "between" and all(v is not None for v in lit_f[:2]):
                lo, hi = lit_f[:2]
                if hi < min_f or lo > max_f:
                    reason = f"range [{lo:g}, {hi:g}] outside [{min_f:g}, {max_f:g}]"
                    suggestions.append(
                        f"Adjust {table_ref}.{col} range; current filter is outside table min/max."
                    )
            elif pred["kind"] == "cmp" and lit_f and lit_f[0] is not None:
                v = lit_f[0]
                op_txt = pred["op"]
                if ((op_txt in (">", ">=") and v > max_f)
                        or (op_txt in ("<", "<=") and v < min_f)):
                    reason = f"predicate {op_txt} {v:g} is outside [{min_f:g}, {max_f:g}]"
                    suggestions.append(
                        f"Relax or correct the {table_ref}.{col} threshold; it is outside min/max."
                    )

        type_hint = ""
        any_string_lit = any(lit.is_string for lit in pred["values"])
        any_numeric_lit = any(lit.is_number for lit in pred["values"])
        if "CHAR" in (dtype or "").upper() and any_numeric_lit:
            type_hint = "column is text; compare exact strings or parse/cast intentionally"
        elif num_dtype and any_string_lit:
            type_hint = "column is numeric but literal is quoted"

        pieces = [f"{table_ref}.{col} {pred['op']} {lit_s}; dtype={dtype}"]
        if mn is not None or mx is not None:
            pieces.append(f"min={mn!r} max={mx!r}")
        if vals:
            prefix = "values" if exact_enum else "sample values"
            pieces.append(f"{prefix}=[{_format_values(vals)}]")
        if reason:
            pieces.append(f"DIAGNOSIS: {reason}")
        if type_hint:
            pieces.append(type_hint)
        lines.append(" | ".join(pieces))
    return lines, suggestions


def _join_key_diagnosis_lines(
    state: ExecState, pairs: list[tuple[str, str, str, str]],
) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    suggestions: list[str] = []
    seen: set[tuple[str, str, str, str]] = set()
    for l_tbl, l_col, r_tbl, r_col in pairs[:4]:
        key = (l_tbl, l_col, r_tbl, r_col)
        if key in seen:
            continue
        seen.add(key)
        lq, rq = q(l_col), q(r_col)
        shared = []
        try:
            shared = [
                r[0] for r in state.conn.execute(
                    f"SELECT CAST({lq} AS VARCHAR) v FROM {q(l_tbl)} "
                    f"WHERE {lq} IS NOT NULL "
                    f"INTERSECT "
                    f"SELECT CAST({rq} AS VARCHAR) v FROM {q(r_tbl)} "
                    f"WHERE {rq} IS NOT NULL LIMIT 6"
                ).fetchall()
            ]
        except Exception:
            pass
        l_vals = _column_snapshot(state, l_tbl, l_col, distinct_limit=8).get("values") or []
        r_vals = _column_snapshot(state, r_tbl, r_col, distinct_limit=8).get("values") or []
        if shared:
            lines.append(
                f"JOIN key {l_tbl}.{l_col} <-> {r_tbl}.{r_col}; "
                f"shared sample=[{_format_values(shared, 6)}]"
            )
        else:
            lines.append(
                f"JOIN key {l_tbl}.{l_col} <-> {r_tbl}.{r_col}; "
                f"DIAGNOSIS: no shared values. left=[{_format_values(l_vals, 5)}] "
                f"right=[{_format_values(r_vals, 5)}]"
            )
            suggestions.append(
                f"Probe {l_tbl}.{l_col} and {r_tbl}.{r_col}; this JOIN key has no overlap."
            )
    return lines, suggestions


def _probe_empty_filter(op: Query, state: ExecState, wrapped_sql: str) -> None:
    """Query returned 0 rows and the SQL has WHERE or JOIN — push a
    warning carrying targeted upstream diagnostics so the agent can compare
    its WHERE values / JOIN keys against the real data on the next turn.

    Does not raise — the trajectory step is still success because an empty
    result may be a valid diagnostic. The observation is recorded in state and
    returned to the Agent as non-blocking execution feedback.
    """
    has_where = bool(re.search(r'\bWHERE\b', wrapped_sql, re.IGNORECASE))
    has_join = bool(re.search(r'\bJOIN\b', wrapped_sql, re.IGNORECASE))
    if not (has_where or has_join):
        return

    ast = _parse_sql_for_diagnosis(op.sql or wrapped_sql)
    alias_to_table, schemas, type_by_table = _diagnosis_tables(ast, op, state)
    inputs = list(schemas.keys())
    if not inputs:
        return
    predicates = _collect_filter_predicates(ast, alias_to_table, schemas)
    join_pairs = _collect_join_pairs(ast, alias_to_table, schemas)

    lines: list[str] = []
    suggestion_parts: list[str] = []
    pred_lines, pred_suggestions = _predicate_diagnosis_lines(
        state, predicates, type_by_table,
    )
    join_lines, join_suggestions = _join_key_diagnosis_lines(state, join_pairs)
    lines.extend(pred_lines)
    lines.extend(join_lines)
    suggestion_parts.extend(pred_suggestions)
    suggestion_parts.extend(join_suggestions)

    # Sample input values when predicate and join diagnostics are unavailable.
    fallback_lines: list[str] = []
    for tbl in inputs[:3]:
        try:
            cols = state.conn.execute(f'DESCRIBE SELECT * FROM {q(tbl)}').fetchall()
        except Exception:
            continue
        if not cols:
            continue
        per_table_lines: list[str] = []
        for col_row in cols[:2]:
            col_name = col_row[0]
            try:
                rows = state.conn.execute(
                    f'SELECT DISTINCT {q(col_name)} FROM {q(tbl)} LIMIT 10'
                ).fetchall()
            except Exception:
                continue
            vals = [repr(r[0])[:40] for r in rows if r[0] is not None]
            if vals:
                per_table_lines.append(f'{col_name!r}: {", ".join(vals)}')
        if per_table_lines:
            fallback_lines.append(f"-- {tbl} --\n  " + "\n  ".join(per_table_lines))
    if not lines:
        lines = fallback_lines
    if not lines:
        return

    suggestion_parts.extend([
        "An empty result may be valid for a diagnostic or existence check.",
        "If it was unexpected, compare WHERE/JOIN values against the diagnostics before relying on it.",
    ])
    if has_join and len(inputs) >= 2:
        suggestion_parts.append(
            "JOIN returned 0 rows often means the join key values don't "
            "actually match across tables. Emit "
            f"Probe(table='{inputs[1]}', columns=['<your_join_key_col>']) "
            "to verify the other side's actual key values, "
            "then adjust your ON / WHERE."
        )

    state.add_failure(
        kind="query_empty_result",
        op_repr=f"Query({(op.sql or '')[:60]!r})",
        error_brief="Query executed successfully and returned 0 rows.",
        last_sql=wrapped_sql[:400],
        upstream_schema="\n".join(lines),
        suggestion=" ".join(suggestion_parts),
    )


_LAG_LEAD_RE = re.compile(r'\b(LAG|LEAD)\s*\(', re.IGNORECASE)


def _check_lag_lead_null(op: Query, state: ExecState, wrapped_sql: str,
                         out_table: str) -> None:
    """SQL uses LAG/LEAD and the result sample contains NULL — a
    pre-filter inside the CTE most likely dropped the boundary row.
    Push a warning.
    """
    if not _LAG_LEAD_RE.search(wrapped_sql):
        return
    try:
        rows = state.conn.execute(
            f'SELECT * FROM {q(out_table)} LIMIT 5'
        ).fetchall()
    except Exception:
        return
    has_null = any(v is None for row in rows for v in row)
    if not has_null:
        return
    state.add_failure(
        kind="lag_lead_null_warning",
        op_repr=f"Query({(op.sql or '')[:60]!r})",
        error_brief=(
            "LAG/LEAD returned NULL — if you pre-filtered date range inside "
            "the CTE, the boundary row is excluded. Move WHERE to an OUTER "
            "query so the window sees all rows."
        ),
        last_sql=wrapped_sql[:400],
    )


def _retry_sql_with_latin1(sql: str) -> str | None:
    """If the SQL uses `read_csv_auto(...)` or `read_csv(...)` without
    an encoding argument, rewrite it to a latin1 + ignore_errors retry
    form; otherwise return None to signal there is no retry shape."""
    mutated = sql
    if _READ_CSV_AUTO_RE.search(mutated):
        mutated = _READ_CSV_AUTO_RE.sub("read_csv(", mutated)
    if "encoding" in mutated.lower():
        return mutated if mutated != sql else None
    if not _READ_CSV_ARGS_RE.search(mutated):
        return None
    mutated = _READ_CSV_ARGS_RE.sub(
        r"read_csv(\1, encoding='latin-1', ignore_errors=true)",
        mutated,
    )
    return mutated if mutated != sql else None


# Blacklist: when DuckDB cannot find any reasonable fuzzy match it
# sometimes suggests sqlite_master / sqlite_temp_master / test_all_types
# or semantically unrelated functions; substituting those would corrupt
# the SQL.
_DYM_BLACKLIST = frozenset({
    "sqlite_master", "sqlite_temp_master", "test_all_types",
    "list_aggregate", "list_reverse_sort", "least", "ln", "chr",
})

_DYM_TABLE_RE = re.compile(
    r'[Tt]able with name\s+([A-Za-z_][\w.]*?)\s+does not exist'
    r'.*?[Dd]id you mean\s+["\']([A-Za-z_][\w.]*)["\']',
    re.DOTALL,
)
_DYM_FUNC_RE = re.compile(
    r'[Ff]unction with name\s+([A-Za-z_]\w*)\s+does not exist'
    r'.*?[Dd]id you mean\s+["\']([A-Za-z_]\w*)["\']',
    re.DOTALL,
)


def _retry_with_did_you_mean(
    sql: str, err_msg: str, state: ExecState,
) -> tuple[str, str] | None:
    """Extract `Did you mean "Y"?` from a DuckDB error and substitute
    X → Y once in the SQL. Returns (new_sql, new_out_name). Skips if Y
    is in the blacklist or identical to X.

    Returns None when there is no rescuable shape; caller falls back to
    the original error path.
    """
    new_sql = sql
    new_out: str | None = None
    matched = False
    m = _DYM_TABLE_RE.search(err_msg)
    if m:
        bad, good = m.group(1), m.group(2)
        if good and good not in _DYM_BLACKLIST and good != bad:
            sub_re = re.compile(rf'(?<!\w){re.escape(bad)}(?!\w)')
            cand = sub_re.sub(good, new_sql)
            if cand != new_sql:
                new_sql = cand
                matched = True
                # `bad` is the upstream FROM table; `out` is the CTAS
                # target and almost never equals `bad`. Conservatively
                # leave `out` alone.
    m = _DYM_FUNC_RE.search(err_msg)
    if m:
        bad, good = m.group(1), m.group(2)
        if good and good not in _DYM_BLACKLIST and good != bad:
            # Function names are followed by `(`; use a lookahead to
            # avoid rewriting plain identifiers.
            sub_re = re.compile(rf'(?<!\w){re.escape(bad)}(?=\s*\()')
            cand = sub_re.sub(good, new_sql)
            if cand != new_sql:
                new_sql = cand
                matched = True

    if not matched:
        return None
    return new_sql, _created_relation_name(new_sql)


def _wrap_and_run(
    sql: str, out: str, state: ExecState,
) -> tuple[str, str, QuerySQLError | None]:
    """Do the "CREATE TABLE AS" wrapping + exec + latin1 retry.

    Factored out so specialist rescue can share the same wrapping
    semantics (SELECT/WITH auto-wrapped into CTAS).
    Returns (wrapped_sql, actual_out_name, err). err=None means success.
    """
    sql = _strip_leading_sql_comments(sql).rstrip().rstrip(";").rstrip()
    sql, _ = _rewrite_backticks(sql)
    head = sql.lstrip().lower()
    is_select = re.match(r"(?:select|with)(?![\w$])", head) is not None
    # A multistatement query cannot be wrapped in a single CREATE TABLE AS.
    if is_select and _contains_unquoted_semicolon(sql):
        return "", out, QuerySQLError(
            "query_multi_statement_in_select",
            "Query.sql starts with SELECT/WITH but contains multiple statements "
            "(`;` outside string literals). DuckDB cannot wrap multi-statement "
            "SELECT into `CREATE TABLE AS (...)`.",
            last_sql=sql[:400],
            suggestion=(
                "Split into separate Query ops, or combine into ONE statement "
                "using FILTER / CASE / CTE — e.g. "
                "`SELECT SUM(x) FILTER (WHERE <cond_a>) AS a, "
                "SUM(x) FILTER (WHERE <cond_b>) AS b FROM t`."
            ),
        )
    if is_select:
        wrapped = f'CREATE OR REPLACE TABLE "{out}" AS ({sql})'
    elif head.startswith("create"):
        sql = _ENSURE_OR_REPLACE_RE.sub(
            lambda mm: f'{mm.group(1)}CREATE OR REPLACE{mm.group(2)} TABLE',
            sql, count=1,
        )
        wrapped = sql
        out = _created_relation_name(sql) or out
    else:
        return "", out, QuerySQLError(
            "query_not_select",
            "Use SELECT, WITH, CREATE TABLE or COPY ... TO in Query.sql.",
            last_sql=sql[:400],
            suggestion="wrap your logic in `SELECT ... FROM <table>`",
        )
    try:
        state.conn.execute(wrapped)
        return wrapped, out, None
    except Exception as e:
        err_low = str(e).lower()
        if "utf-8" in err_low or "invalid unicode" in err_low or "codec" in err_low:
            retried = _retry_sql_with_latin1(wrapped)
            if retried is not None:
                try:
                    state.conn.execute(retried)
                    return retried, out, None
                except Exception as e2:
                    brief = (f"{type(e).__name__}→latin1 retry failed: "
                             f"{type(e2).__name__}: {str(e2)[:250]}")
                    sug, upstream = _fuzzy_col_hint(brief, state)
                    return "", out, QuerySQLError(
                        "query_exec_failed", brief,
                        last_sql=retried[:400],
                        suggestion=sug, upstream_schema=upstream,
                    )
        retried = _retry_with_did_you_mean(wrapped, str(e), state)
        if retried is not None:
            new_sql, new_out = retried
            try:
                state.conn.execute(new_sql)
                return new_sql, new_out or out, None
            except Exception:
                pass
        brief = f"{type(e).__name__}: {str(e)[:300]}"
        sug, upstream = _fuzzy_col_hint(brief, state)
        return "", out, QuerySQLError(
            "query_exec_failed", brief,
            last_sql=wrapped[:400] if wrapped else sql[:400],
            suggestion=sug, upstream_schema=upstream,
        )


def _copy_destination(sql: str):
    """Locate the outer TO without interpreting the SELECT inside COPY."""
    from sqlglot import Dialect
    from sqlglot.tokens import TokenType

    tokens = Dialect.get_or_raise("duckdb").tokenize(sql)
    depth = 0
    for token, following in zip(tokens, tokens[1:]):
        if token.token_type == TokenType.L_PAREN:
            depth += 1
        elif token.token_type == TokenType.R_PAREN:
            depth -= 1
        elif depth == 0 and token.token_type == TokenType.VAR and token.text.upper() == "TO":
            if following.token_type in (TokenType.STRING, TokenType.IDENTIFIER, TokenType.HEREDOC_STRING):
                return following
            break
    raise ValueError("Use COPY table (or a SELECT in parentheses) TO 'local-file'.")


def _export_file(sql: str, state: ExecState) -> IntermResult:
    import duckdb
    import sqlglot
    from sqlglot import exp

    try:
        statements = state.conn.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.COPY:
            raise ValueError("Run one COPY ... TO statement per Query.")
        dest = _copy_destination(sql)
        if "://" in dest.text:
            raise ValueError("COPY TO needs a quoted local filename.")
        target = Path(dest.text).expanduser()
        target = target.parent.resolve() / target.name
        if target.exists() and not target.is_file():
            raise ValueError(f"Expected a regular output file: {target}")
        suffix = sql[dest.end + 1:]
        copy = sqlglot.parse("COPY t TO 'out'" + suffix, read="duckdb")[0]
        options = {p.name.upper(): p.expression for p in copy.args.get("params") or []}
        if options.keys() & {"PARTITION_BY", "FILENAME_PATTERN", "FILE_EXTENSION", "APPEND"}:
            raise ValueError("Query export supports one output file per COPY.")

        # Keep the original filename for DuckDB format inference. Only the
        # destination literal changes, so DuckDB evaluates the original query.
        with TemporaryDirectory(dir=target.parent) as folder:
            staged = Path(folder) / target.name
            literal = exp.Literal.string(str(staged)).sql(dialect="duckdb")
            executed = sql[:dest.start] + literal + suffix
            cursor = state.conn.execute(executed)
            count = cursor.fetchone()[0] if cursor.description[0][0] == "Count" else -1
            if not staged.is_file():
                raise ValueError("COPY did not produce a single output file.")
            stat = staged.stat()
            staged.replace(target)
    except (duckdb.Error, sqlglot.errors.SqlglotError, OSError, ValueError) as error:
        raise QuerySQLError("query_export_failed", str(error), last_sql=sql) from error

    # Previous queries may have read the target or a glob containing it.
    state.query_reuse_start = len(state.trajectory) + 1
    artifact = {"path": str(target), "bytes": stat.st_size, "row_count": count}
    if target.suffix.lower() == ".csv":
        artifact["format"] = "csv"
        # Let the CSV validator use the writer's dialect for this exact file revision.
        aliases = {"DELIM": "delim", "DELIMITER": "delim", "SEP": "delim",
                   "SEPARATOR": "delim", "QUOTE": "quote", "ESCAPE": "escape"}
        dialect = {aliases[k]: v.name for k, v in options.items() if k in aliases and v is not None}
        if dialect and dialect != {"delim": ","}:
            artifact.update(csv_dialect=dialect, file_revision=[stat.st_ino, stat.st_mtime_ns])
    return IntermResult(
        physical_kind="query_export", executed_sql=executed, row_count=count,
        artifact_observations=[artifact],
    )


def execute_query(op: Query, state: ExecState) -> IntermResult:
    sql = (op.sql or "").strip()
    if not sql:
        raise QuerySQLError("query_empty", "Query.sql is empty")
    if re.match(r"copy\b", _strip_leading_sql_comments(sql), re.IGNORECASE):
        return _export_file(sql, state)

    out = query_output_name(op, state)
    wrapped, out, err = _wrap_and_run(sql, out, state)
    rescued = False
    rescue_trace: list[dict] = []
    if err is not None:
        from .sql_specialist import rescue_query_sql
        spec, repaired_sql = rescue_query_sql(op, state, err.brief)
        if spec is not None:
            rescue_trace = list(spec.trace)
        if spec is not None and spec.success and repaired_sql:
            # The rescue loop's run_sql runs directly on state.conn, so
            # the repaired SQL never went through CTAS wrap and is not
            # landed under "_q_<step>". Replay the official wrap here.
            repaired_sql_norm = repaired_sql.strip()
            rehead = repaired_sql_norm.lstrip().lower()
            if rehead.startswith("create"):
                out = _created_relation_name(repaired_sql_norm) or out
                new_wrapped = repaired_sql_norm
            else:
                new_wrapped = f'CREATE OR REPLACE TABLE "{out}" AS ({repaired_sql_norm})'
            try:
                state.conn.execute(new_wrapped)
                wrapped = new_wrapped
                rescued = True
            except Exception:
                err.specialist_trace = spec.trace
                err.specialist_giveup = spec.giveup
                raise err
        else:
            err.specialist_trace = spec.trace if spec else []
            err.specialist_giveup = bool(spec and spec.giveup)
            raise err

    rc = state.conn.execute(f"SELECT COUNT(*) FROM {q(out)}").fetchone()[0]
    cols = [(r[0], r[1]) for r in
            state.conn.execute(f"DESCRIBE SELECT * FROM {q(out)}").fetchall()]
    observation_rows, observation_mode, observation_note = (
        _capture_query_observation(state, out, cols, rc)
    )
    alias = f"query_{len(state.loaded_tables)}"
    state.add_table(alias, TableInfo(
        duckdb_name=out, source_path="(query)",
        columns=cols, sample_rows=observation_rows, row_count=rc,
        observation_mode=observation_mode,
        observation_note=observation_note,
    ))
    # A named/CREATE result is an intended intermediate: its full table is
    # safely materialized in DuckDB even when it is too large for the prompt.
    # Only an unnamed SELECT is an inspection whose sampled observation must
    # ask the agent for an exact narrower check on the next turn.
    is_materialization = bool(_sanitize_table_name(op.output)) or sql.lower().startswith("create")
    if observation_mode == "sampled" and not is_materialization:
        state.add_failure(
            kind="query_result_sampled",
            op_repr="Query",
            error_brief=observation_note,
            suggestion=(
                "Run a narrower Query with aggregation, filtering, or LIMIT; "
                "do not infer values from a partial sample."
            ),
        )

    if rc == 0:
        _probe_empty_filter(op, state, wrapped)
    _check_lag_lead_null(op, state, wrapped, out)

    return IntermResult(
        duckdb_name=out,
        scalar=try_extract_scalar(state, out, rc, cols),
        columns=cols, row_count=rc,
        physical_kind=("query_rescued" if rescued else "query"),
        specialist_trace=rescue_trace,
        executed_sql=wrapped,
    )
