"""Use execution errors and schema evidence to repair SQL within a Query step.

Test each candidate with the SQL tool. Return the repaired SQL on success
and retain the repair trace if the specialist exhausts its budget."""
from __future__ import annotations


from ...logical import Query
from ..rescue import SpecialistConfig, SpecialistResult, run_rescue_loop
from .sql_tool import run_sql_tool


_SYSTEM_PROMPT = """\
You are a SQL repair specialist. The main agent emitted DuckDB SQL that
FAILED to execute. Repair the execution bug while preserving its intent.

**This is repair, not replanning.**
- Keep exactly the same leaf data sources as the original SQL. Do NOT add,
  remove, or replace a table, file path, glob, or table-reading function.
  If an original source is missing or appears wrong, GIVEUP so the main agent
  can discover and select a new source explicitly.
- The tool enforces this boundary before execution. If it returns
  SOURCE_GUARD_REJECTED, repair against the original sources or GIVEUP.
- Preserve SELECT columns, WHERE filters, GROUP BY keys, JOIN conditions, and
  aggregation meaning. Do not simplify the computation merely to make it run.
- Use the original rationale only to understand intent, never to choose a new
  source or solve the overall question yourself.
- Only fix execution defects such as quoting, column names, encoding, dirty
  numeric casts, or unsupported DuckDB syntax.

Rules:
- Each repair attempt MUST emit exactly ONE `run_sql` tool_call containing the
  corrected SQL, with no surrounding prose. GIVEUP is the only exception.
- The reference schema helps with quoting and columns; it is not permission to
  switch to another listed table.
- Preserve column names and whitespace exactly as shown in the schema.
  Use double quotes for names containing spaces or symbols.
- The runtime provides the `clean_num(col)` macro in DuckDB for dirty numeric strings.
- For encoding errors, changing `read_csv_auto` to `read_csv` with the SAME
  path plus `encoding='latin-1', ignore_errors=true` is allowed.

If the source is missing, the intent is uncertain, or a valid same-source
repair is impossible, emit exactly:
  GIVEUP: <one-sentence reason>
"""


_SQL_TOOL_SCHEMA = {
    "name": "run_sql",
    "description": "Execute one DuckDB SQL statement and return its output.",
    "parameters": {
        "type": "object",
        "properties": {"sql": {"type": "string"}},
        "required": ["sql"],
    },
}



_METADATA_SCHEMAS = {"information_schema", "pg_catalog"}
_METADATA_RELATIONS = {
    "sqlite_master",
    "duckdb_columns",
    "duckdb_constraints",
    "duckdb_databases",
    "duckdb_extensions",
    "duckdb_functions",
    "duckdb_indexes",
    "duckdb_keywords",
    "duckdb_schemas",
    "duckdb_sequences",
    "duckdb_settings",
    "duckdb_tables",
    "duckdb_types",
    "duckdb_views",
}


def _is_metadata_probe(sql: str) -> bool:
    """Return whether the SQL top-level purpose is database introspection."""
    if not (sql or "").strip():
        return False
    try:
        import sqlglot
        import sqlglot.expressions as exp

        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        # Fail open: do not reject a DuckDB construct merely because the
        # optional AST parser cannot represent it.
        return False

    if isinstance(tree, (exp.Show, exp.Describe, exp.Pragma)):
        return True
    if isinstance(tree, exp.Command):
        command = str(tree.this or "").strip().upper()
        if command in {"SHOW", "DESCRIBE", "DESC", "PRAGMA", "EXPLAIN"}:
            return True

    for table in tree.find_all(exp.Table):
        schema = str(table.db or "").strip(chr(34)).casefold()
        source = table.this
        if isinstance(source, exp.Anonymous):
            name = str(source.name or "").strip(chr(34)).casefold()
        else:
            name = str(table.name or "").strip(chr(34)).casefold()
        if schema in _METADATA_SCHEMAS:
            return True
        if name in _METADATA_RELATIONS or name.startswith("pragma_"):
            return True
    return False


def _is_success_output(text: str) -> bool:
    """Decide whether run_sql_tool's output indicates success."""
    if not text:
        return False
    t = text.strip()
    if t.startswith("SQL Error"):
        return False
    return True


def _source_signature(sql: str) -> tuple[frozenset[str] | None, str]:
    """Extract leaf data sources from SQL; fail when parsing is unreliable so the guard rejects the candidate."""
    try:
        import sqlglot
        import sqlglot.expressions as exp

        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:160]}"

    cte_names = {
        str(cte.alias_or_name or "").casefold()
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }
    sources: set[str] = set()
    file_families = {
        "read_csv": "csv",
        "read_csv_auto": "csv",
        "csv_scan": "csv",
        "read_parquet": "parquet",
        "parquet_scan": "parquet",
        "read_json": "json",
        "read_json_auto": "json",
        "glob": "glob",
    }

    for table in tree.find_all(exp.Table):
        relation = table.this
        if isinstance(relation, exp.Func):
            if isinstance(relation, exp.Anonymous):
                function_name = str(relation.name or "").casefold()
                arguments = list(relation.expressions)
            else:
                function_name = relation.sql_name().casefold()
                first = relation.args.get("this")
                arguments = [first] if isinstance(first, exp.Expression) else []
                if not arguments:
                    arguments = list(relation.expressions)

            family = file_families.get(function_name)
            first_arg = arguments[0] if arguments else None
            paths = []
            if isinstance(first_arg, exp.Literal) and first_arg.is_string:
                paths = [str(first_arg.this)]
            elif isinstance(first_arg, exp.Expression):
                paths = [
                    str(literal.this)
                    for literal in first_arg.find_all(exp.Literal)
                    if literal.is_string
                ]
            if family and paths:
                sources.update(f"file:{family}:{path}" for path in paths)
            else:
                # Unknown table functions must also match exactly; a repair
                # cannot switch data sources.
                sources.add(
                    "table_function:"
                    + relation.sql(dialect="duckdb", pretty=False).casefold()
                )
            continue

        name = str(table.name or "")
        if not name:
            continue
        if not table.catalog and not table.db and name.casefold() in cte_names:
            continue
        parts = [
            str(part).strip('"').casefold()
            for part in (table.catalog, table.db, name)
            if part
        ]
        sources.add("table:" + ".".join(parts))

    return frozenset(sources), ""


def _source_guard_feedback(original_sql: str, candidate_sql: str) -> str:
    """Return an empty string for identical sources; otherwise explain why the candidate SQL will not be executed."""
    original, original_error = _source_signature(original_sql)
    candidate, candidate_error = _source_signature(candidate_sql)
    if original is None or candidate is None:
        detail = original_error if original is None else candidate_error
        return (
            "SOURCE_GUARD_REJECTED: could not verify leaf data sources "
            f"({detail}). No SQL was executed. GIVEUP so the main agent can "
            "repair or re-plan explicitly."
        )
    if original != candidate:
        return (
            "SOURCE_GUARD_REJECTED: changing data sources is replanning, not "
            f"SQL repair. original_sources={sorted(original)}; "
            f"candidate_sources={sorted(candidate)}. No SQL was executed. "
            "Use exactly the original sources or GIVEUP."
        )
    return ""


def _render_schema(state) -> str:
    """Dump loaded tables + columns + source samples for the specialist."""
    lines = []
    for alias, info in state.loaded_tables.items():
        sp = info.source_path or ""
        tag = "source" if sp and not sp.startswith("(") else "query"
        col_str = ", ".join(f'"{c[0]}" {c[1]}' for c in (info.columns or [])[:24])
        lines.append(
            f'[{tag}] "{info.duckdb_name}" ({info.row_count} rows): {col_str}'
        )
        if tag == "source":
            for row in (info.sample_rows or [])[:1]:
                compact = ", ".join(
                    f"{k}={str(v)[:40]!r}" for k, v in list(row.items())[:8]
                )
                lines.append(f"  sample: {compact}")
    return "\n".join(lines) or "(no tables)"


def rescue_query_sql(
    op: Query, state, original_err_brief: str,
    cfg: SpecialistConfig | None = None,
) -> tuple[SpecialistResult | None, str]:
    """Try to repair a failed Query.sql.

    Returns:
        (result, repaired_sql) where
          - result is None if specialist disabled / API unavailable
          - result.success=True means `repaired_sql` ran in the rescue loop;
            caller should use it to re-execute officially.
          - result.success=False means rescue gave up or budget exhausted;
            caller raises the original error with trace attached.
    """
    if cfg is None:
        cfg = SpecialistConfig.from_env()
    if not cfg.enabled:
        return None, ""

    original_is_metadata_probe = _is_metadata_probe(op.sql)

    def _sql_handler(args: dict) -> tuple[str, bool]:
        candidate = args.get("sql", "") if isinstance(args, dict) else ""
        if not candidate:
            return "SQL Error: empty sql", False
        candidate_is_diagnostic = (
            not original_is_metadata_probe and _is_metadata_probe(candidate)
        )
        if not candidate_is_diagnostic:
            guard_feedback = _source_guard_feedback(op.sql, candidate)
            if guard_feedback:
                return guard_feedback, False

        output = run_sql_tool(candidate, state.conn)
        ran_successfully = _is_success_output(output)
        if ran_successfully and candidate_is_diagnostic:
            return (
                output
                + "\n\nDIAGNOSTIC ONLY: this metadata result is not a repaired "
                  "answer query. Use it to emit the corrected original analysis "
                  "SQL on the next turn; do not repeat another metadata probe.",
                False,
            )
        return output, ran_successfully

    # Pipe through the main agent's rationale so the specialist sees
    # the intent before repairing. Without it, the specialist tends to
    # rewrite GROUP BY / WHERE / JOIN into something that runs but
    # computes a semantically different result, misleading the main agent.
    main_rationale = getattr(state, "_current_op_rationale", "") or ""
    rationale_block = ""
    if main_rationale.strip():
        rationale_block = (
            f"## Original rationale (main agent's intent — preserve this)\n"
            f"{main_rationale.strip()[:500]}\n\n"
        )
    user = (
        f"{rationale_block}"
        f"## Original SQL (FAILED)\n{op.sql}\n\n"
        f"## Error\n{original_err_brief[:600]}\n\n"
        f"## Reference schema currently in DuckDB\n{_render_schema(state)}\n"
    )
    result = run_rescue_loop(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user,
        tool_name="run_sql",
        tool_schema=_SQL_TOOL_SCHEMA,
        tool_handler=_sql_handler,
        payload_key="sql",
        cfg=cfg,
    )
    state.total_tokens += result.tokens["in"] + result.tokens["out"]
    state.total_input_tokens += result.tokens["in"]
    state.total_output_tokens += result.tokens["out"]
    state.total_cached_input_tokens = (
        getattr(state, "total_cached_input_tokens", 0)
        + result.tokens.get("cached_input", 0)
    )
    return result, (result.final_payload if result.success else "")
