"""Check SQL column references against loaded table schemas and query aliases."""
from __future__ import annotations

from data_analysis.operators.logical import Query
from data_analysis.optimizer.rule.base import (
    Phase, Rule, RuleAction, RuleContext, RulePass, RuleReject,
)

# These constructs can introduce columns absent from the loaded schemas.
_UNRESOLVABLE_TOKENS = (
    "read_csv", "read_parquet", "read_json", "glob(",
    "unnest(", "generate_series", "values(", "range(", "pivot",
)


def _norm(s: str) -> str:
    """Normalize a column name: strip quotes / strip table prefix / lowercase."""
    if not s:
        return ""
    s = s.strip()
    for ch in '"\'`':
        s = s.strip(ch)
    if "." in s:
        s = s.rsplit(".", 1)[-1]
        for ch in '"\'`':
            s = s.strip(ch)
    return s.lower()


class ColumnNotInSchema(Rule):
    """Skip the check if a referenced table has no known columns."""

    name = "column_not_in_schema"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Query):
            return False
        if not (getattr(op, "sql", "") or "").strip():
            return False
        return True

    def apply(self, ctx: RuleContext) -> RuleAction:
        if not self.match(ctx):
            return RulePass()
        op = ctx.candidate_op
        sql = op.sql

        low = sql.lower()
        if any(tok in low for tok in _UNRESOLVABLE_TOKENS):
            return RulePass()

        try:
            import sqlglot
            import sqlglot.expressions as exp
            ast = sqlglot.parse_one(sql, read="duckdb")
        except Exception:
            return RulePass()
        if ast is None:
            return RulePass()

        for cls_name in ("With", "Subquery", "Unnest", "Lateral", "Pivot"):
            cls = getattr(exp, cls_name, None)
            if cls is not None and ast.find(cls) is not None:
                return RulePass()

        loaded_lc = {_norm(k): info for k, info in ctx.state.loaded_tables.items()}

        # Every base table in FROM/JOIN must resolve to a known, non-empty schema
        from_tables = []
        for tbl in ast.find_all(exp.Table):
            name = _norm(tbl.name)
            info = loaded_lc.get(name)
            if info is None:
                return RulePass()
            if not (getattr(info, "columns", None) or []):
                return RulePass()
            from_tables.append((name, info))
        if not from_tables:
            return RulePass()

        available = set()
        base_columns = set()
        for _name, info in from_tables:
            for col, _typ in info.columns:
                normalized = _norm(col)
                available.add(normalized)
                base_columns.add(normalized)
        for alias in ast.find_all(exp.Alias):
            a = alias.args.get("alias")
            if a is not None:
                available.add(_norm(getattr(a, "name", "") or str(a)))
        for tbl in ast.find_all(exp.Table):
            if tbl.alias:
                available.add(_norm(tbl.alias))

        missing, seen = [], set()
        for c in ast.find_all(exp.Column):
            name = _norm(c.name)
            if not name or name == "*" or name in available or name in seen:
                continue
            # DuckDB physical tables may expose a hidden rowid that is absent
            # from the materialized business schema. Runtime binding remains
            # authoritative for relations (such as some views) without it.
            if name == "rowid":
                continue
            # sqlglot represents struct access `s.a` / `t.s.a` as a Column
            # whose table qualifier is the top-level column `s`. The field `a`
            # is not expected to appear in the top-level materialized schema.
            qualifier = _norm(getattr(c, "table", "") or "")
            if qualifier and qualifier in base_columns:
                continue
            missing.append(name)
            seen.add(name)
        if not missing:
            return RulePass()

        avail_sample = sorted(available)[:12]
        tnames = [t for t, _ in from_tables]
        return RuleReject(
            kind="rule_violation",
            brief=f"column_not_in_schema:{','.join(missing[:4])}",
            suggestion=(
                f"SQL references column(s) {missing!r} not present in any input "
                f"table schema {tnames!r}. Columns actually available: {avail_sample}. "
                f"Use an exact column name from the loaded schema (case-insensitive), "
                f"or Probe/Scan the right table first."
            ),
        )
