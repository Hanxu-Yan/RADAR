"""Data-grounding verifier rules."""
from __future__ import annotations

from data_analysis.operators.logical import Query
from data_analysis.optimizer.rule.base import (
    Phase,
    Rule,
    RuleAction,
    RuleContext,
    RulePass,
    RuleReject,
)

# distinct_n above this threshold means top_values is a top-N sample,
# not a complete enum; the literal could be in the tail.
_DISTINCT_VALUE_COVERAGE_FULL_ENUM_THRESHOLD = 30


def _normalize_col_name(s: str) -> str:
    """Strip quotes / table prefix / casing. Probe uses the original
    col_name; SQL may reference 'col' / `"col"` / 't.col', all need to map
    back."""
    if not s:
        return ""
    s = s.strip()
    for ch in '"\'`':
        s = s.strip(ch)
    if "." in s:
        s = s.rsplit(".", 1)[-1]
        for ch in '"\'`':
            s = s.strip(ch)
    return s.casefold()


def _normalize_table_name(s: str) -> str:
    """Normalize a logical/DuckDB table identifier for evidence binding."""
    if not s:
        return ""
    return s.strip().strip("\"'\x60").casefold()


def _resolve_table_identity(state, ref: str) -> str:
    """Resolve an alias or DuckDB name to one canonical loaded-table alias."""
    wanted = _normalize_table_name(ref)
    if not wanted:
        return ""
    for alias, info in (getattr(state, "loaded_tables", None) or {}).items():
        canonical = _normalize_table_name(alias)
        duckdb_name = _normalize_table_name(
            getattr(info, "duckdb_name", "") or ""
        )
        if wanted in {canonical, duckdb_name}:
            return canonical
    return ""


def _collect_probe_meta_index(state) -> dict:
    """Index Probe evidence by its resolved source table and column."""
    out: dict = {}
    for st in state.trajectory:
        if st.op_kind != "Probe" or not st.success or st.result is None:
            continue
        table = _resolve_table_identity(
            state, getattr(getattr(st, "op", None), "table", "") or ""
        )
        if not table:
            continue
        pm = getattr(st.result, "probe_meta", None) or {}
        for col, meta in pm.items():
            out[(table, _normalize_col_name(col))] = meta
    return out


def _single_query_table(ast, state) -> str:
    """Return the one source table that can be bound soundly, else abstain."""
    try:
        import sqlglot.expressions as exp
    except Exception:
        return ""

    for cls_name in ("With", "Subquery", "Join", "Union", "Unnest", "Lateral"):
        cls = getattr(exp, cls_name, None)
        if cls is not None and ast.find(cls) is not None:
            return ""
    tables = list(ast.find_all(exp.Table))
    if len(tables) != 1:
        return ""
    return _resolve_table_identity(state, tables[0].name)


def _is_required_filter(node, exp) -> bool:
    """Whether a predicate is a mandatory positive WHERE conjunct."""
    blocking_types = tuple(
        cls
        for name in ("Not", "Or", "Case", "If")
        if (cls := getattr(exp, name, None)) is not None
    )
    parent = getattr(node, "parent", None)
    while parent is not None:
        if isinstance(parent, blocking_types):
            return False
        if isinstance(parent, exp.Where):
            return True
        if isinstance(parent, exp.Select):
            return False
        parent = getattr(parent, "parent", None)
    return False


def _is_text_dtype(dtype) -> bool:
    normalized = str(dtype or "").upper()
    return any(token in normalized for token in ("CHAR", "TEXT", "STRING"))


def _walk_eq_pairs(ast):
    """Yield (col_name, literal_str, literal_is_string) tuples from the
    SQL AST for direct equality (exp.Column = exp.Literal) and IN lists
    (col IN (...)).

    Only mandatory positive WHERE conjuncts are returned. OR / NOT / CASE,
    expressions outside WHERE, and other complex cases are skipped.
    """
    try:
        import sqlglot.expressions as exp
    except Exception:
        return

    for eq in ast.find_all(exp.EQ):
        if not _is_required_filter(eq, exp):
            continue
        left, right = eq.this, eq.expression
        col, lit = None, None
        if isinstance(left, exp.Column) and isinstance(right, exp.Literal):
            col, lit = left, right
        elif isinstance(right, exp.Column) and isinstance(left, exp.Literal):
            col, lit = right, left
        if col is None or lit is None:
            continue
        col_name = _normalize_col_name(col.name)
        lit_str = str(lit.this) if lit.this is not None else ""
        is_string = bool(lit.is_string)
        if col_name and lit_str:
            yield (col_name, lit_str, is_string)

    for inn in ast.find_all(exp.In):
        if not _is_required_filter(inn, exp):
            continue
        col_node = inn.this
        if not isinstance(col_node, exp.Column):
            continue
        col_name = _normalize_col_name(col_node.name)
        if not col_name:
            continue
        for it in (inn.expressions or []):
            if isinstance(it, exp.Literal):
                lit_str = str(it.this) if it.this is not None else ""
                is_string = bool(it.is_string)
                if lit_str:
                    yield (col_name, lit_str, is_string)


class DistinctValueCoverageMiss(Rule):
    """Reject Query when WHERE col=literal but Probe shows literal not in
    that col's distinct top_values (small enum only).

    Literal-coverage guard over Probe distinct values.
    """

    name = "distinct_value_coverage_miss"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Query):
            return False
        sql = (getattr(op, "sql", "") or "").strip()
        if not sql:
            return False
        return True

    def apply(self, ctx: RuleContext) -> RuleAction:
        if not self.match(ctx):
            return RulePass()
        op = ctx.candidate_op
        sql = op.sql

        try:
            import sqlglot
            ast = sqlglot.parse_one(sql, read="duckdb")
        except Exception:
            return RulePass()
        if ast is None:
            return RulePass()

        # Only bind direct predicates over one resolvable source table. Complex
        # relational scopes lack enough provenance for a sound hard rejection.
        table = _single_query_table(ast, ctx.state)
        if not table:
            return RulePass()

        probe_idx = _collect_probe_meta_index(ctx.state)
        if not probe_idx:
            return RulePass()

        for (col, lit, is_string) in _walk_eq_pairs(ast):
            if not is_string:
                continue
            meta = probe_idx.get((table, col))
            if not meta:
                continue
            distinct_n = meta.get("distinct_n")
            top_vals = meta.get("top_values") or []
            if (
                distinct_n is None
                or distinct_n > _DISTINCT_VALUE_COVERAGE_FULL_ENUM_THRESHOLD
            ):
                continue
            if not _is_text_dtype(meta.get("dtype")):
                continue
            values = [
                v.get("value") for v in top_vals
                if isinstance(v, dict) and v.get("value") is not None
            ]
            if not values or len(values) != distinct_n:
                continue  # serialized/partial Probe evidence is not complete
            observed = {str(value) for value in values}
            if len(observed) != distinct_n:
                continue
            if str(lit) in observed:
                continue
            sample = sorted(list(observed))[:6]
            sample_str = ", ".join(repr(s) for s in sample)
            return RuleReject(
                kind="rule_violation",
                brief=f"distinct_value_coverage_miss:{col}",
                suggestion=(
                    f"WHERE {table}.{col}={lit!r} but Probe shows the complete "
                    f"{table}.{col} distinct values: [{sample_str}]; "
                    f"{lit!r} not present. Use one "
                    f"of those exact strings."
                ),
            )
        return RulePass()

