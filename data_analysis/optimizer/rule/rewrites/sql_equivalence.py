"""SQL canonicalization and equivalence helpers for optimizer rules."""
from __future__ import annotations

import re
from collections.abc import Iterator

from data_analysis.executor.state import ExecState, TrajectoryStep
from data_analysis.operators.physical.query.sql import _strip_leading_sql_comments

_SAMPLE_KEYWORD_RE = re.compile(r"\b(?:sample|tablesample)\b", re.IGNORECASE)


def _may_sample_rows(sql: str) -> bool:
    """Recognize DuckDB sampling clauses without treating quoted text as sampling."""
    if not _SAMPLE_KEYWORD_RE.search(sql or ""):
        return False
    try:
        import sqlglot
        return sqlglot.parse_one(sql, read="duckdb").find(sqlglot.exp.TableSample) is not None
    except Exception:
        # If parsing fails, the result cannot establish full input coverage.
        return True


def _prior_query_steps(state: ExecState, sql: str) -> Iterator[TrajectoryStep]:
    """Read queries can reuse results produced since the last table replacement."""
    if _strip_leading_sql_comments(sql).lower().startswith(("create", "copy")):
        return  # Table and file writes must execute even for repeated SQL.
    for step in reversed(state.trajectory[state.query_reuse_start:]):
        if step.op_kind == "Query":
            yield step


_CREATE_WRAP_RE = re.compile(
    r'^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW)\s+\w+\s+AS\s*\(?\s*',
    re.IGNORECASE,
)


def _strip_create_wrapper(sql: str) -> str:
    """Strip a CREATE [OR REPLACE] TABLE/VIEW x AS (...) wrapper and a
    trailing `;`.

    Observed: LLMs often write 'SELECT a FROM t' one turn and
    'CREATE OR REPLACE TABLE x AS SELECT a FROM t' the next. The two
    SQLs aren't strictly AST-equivalent (Create vs Select root), but
    they're semantically the same data. After stripping the wrapper
    both become SELECTs and sqlglot can recognize the equivalence.

    Important guard: only strip the trailing `)` AFTER the CREATE
    prefix has matched, otherwise a legitimate trailing `)` such as
    `WHERE (a.fraud > 50)` gets chopped off, breaking the SQL.
    """
    if not sql:
        return sql
    new_s, n = _CREATE_WRAP_RE.subn('', sql, count=1)
    if n > 0:
        # Only strip the outer `)` (paired with the leading `AS (`)
        # when the CREATE prefix was stripped.
        new_s = re.sub(r'\)\s*;?\s*$', '', new_s)
    return new_s.rstrip(';').rstrip()


def _sql_ast_equal(sql1: str, sql2: str) -> bool:
    """Whether two SQLs are AST-canonical equivalent after normalize.

    Normalize chain:
      1. _strip_create_wrapper — strip CREATE [OR REPLACE] TABLE x AS (...)
      2. sqlglot parse_one — parse the SQL into an AST
      3. Normalize case and quotes on simple ASCII identifier nodes only
      4. Compare canonical SQL, preserving string literal contents

    Requires sqlglot to parse both sides; parse failure → False.
    """
    if not sql1 or not sql2:
        return False
    try:
        import sqlglot
        s1 = _strip_create_wrapper(sql1)
        s2 = _strip_create_wrapper(sql2)
        a = sqlglot.parse_one(s1, read="duckdb")
        b = sqlglot.parse_one(s2, read="duckdb")
        for tree in (a, b):
            for identifier in tree.find_all(sqlglot.exp.Identifier):
                if re.fullmatch(r"[A-Za-z_]\w*", identifier.this, flags=re.ASCII):
                    identifier.set("this", identifier.this.lower())
                    identifier.set("quoted", False)
        return a.sql(dialect="duckdb") == b.sql(dialect="duckdb")
    except Exception:
        return False
