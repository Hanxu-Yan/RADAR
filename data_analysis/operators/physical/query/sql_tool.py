"""SQL tool — execute DuckDB SQL with auto-retry on encoding failures."""

from __future__ import annotations

import re


def _warn_lag_lead_filter(sql: str, result_text: str) -> str:
    """Append a warning if LAG/LEAD is used in a CTE with WHERE filtering.
    This pattern causes NULL at boundaries, leading to wrong results."""
    upper = sql.upper()
    if not ('LAG(' in upper or 'LEAD(' in upper):
        return result_text
    if 'NULL' in result_text or result_text.count('None') >= 1:
        return (result_text +
                "\n\n⚠ WARNING: LAG/LEAD returned NULL for some rows. "
                "If you used a WHERE filter inside the CTE, this may exclude "
                "the baseline row needed for the first comparison. "
                "Move the WHERE to an OUTER query instead.")
    return result_text


def _decode_json_escapes_in_sql(sql: str) -> str:
    """Sometimes the LLM emits SQL inside a JSON string without
    unescaping it, sending literal ``\\n`` / ``\\t`` / ``\\r`` to
    DuckDB; the parser then chokes on the first backslash.

    Heuristic: only rewrite when the entire SQL has no real newline
    (single-line) yet contains a ``\\n`` literal. SQL with real
    newlines is left alone to preserve legitimate string literals like
    ``LIKE '%\\n%'``.
    """
    if "\n" in sql or "\r" in sql:
        return sql
    if "\\n" not in sql and "\\t" not in sql and "\\r" not in sql:
        return sql
    return sql.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")


def run_sql_tool(sql: str, conn) -> str:
    """Execute SQL on pre-configured DuckDB connection, return formatted result.
    Auto-retries with encoding='latin-1' on UTF-8 failures."""
    if not sql or not sql.strip():
        return "SQL Error: empty SQL query. Please provide a valid SQL statement."
    sql = _decode_json_escapes_in_sql(sql)
    try:
        result = conn.execute(sql)
        if not result.description:
            return "Query executed successfully (no result set)."
        columns = [desc[0] for desc in result.description]
        rows = result.fetchall()
        if len(rows) == 0:
            return "Query returned 0 rows."
        if len(rows) == 1 and len(columns) == 1:
            val = rows[0][0]
            return str(val) if val is not None else "NULL"
        lines = ["\t".join(str(c) for c in columns)]
        for row in rows[:50]:
            lines.append("\t".join(str(v) for v in row))
        if len(rows) > 50:
            lines.append(f"... ({len(rows)} total rows, showing first 50)")
        return _warn_lag_lead_filter(sql, "\n".join(lines))
    except Exception as e:
        err = str(e)
        if "not utf-8 encoded" in err.lower() or "invalid unicode" in err.lower():
            try:
                fixed_sql = re.sub(
                    r"read_csv_auto\(",
                    "read_csv(",
                    sql,
                )
                if "encoding" not in fixed_sql.lower():
                    fixed_sql = re.sub(
                        r"read_csv\(([^)]+)\)",
                        r"read_csv(\1, encoding='latin-1', ignore_errors=true)",
                        fixed_sql,
                    )
                result = conn.execute(fixed_sql)
                if not result.description:
                    return "Query executed successfully (no result set)."
                columns = [desc[0] for desc in result.description]
                rows = result.fetchall()
                if len(rows) == 0:
                    return "Query returned 0 rows."
                if len(rows) == 1 and len(columns) == 1:
                    val = rows[0][0]
                    return str(val) if val is not None else "NULL"
                lines = ["\t".join(str(c) for c in columns)]
                for row in rows[:50]:
                    lines.append("\t".join(str(v) for v in row))
                if len(rows) > 50:
                    lines.append(f"... ({len(rows)} total rows, showing first 50)")
                return "\n".join(lines)
            except Exception as e2:
                return f"SQL Error (retry with latin1 also failed): {e2}"
        return f"SQL Error: {e}"
