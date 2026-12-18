"""Relational-safety verifier rules."""
from __future__ import annotations

from data_analysis.operators.logical import Query
from data_analysis.optimizer.rule.base import (
    Phase, Rule, RuleAction, RuleContext, RulePass, RuleReject,
)

def _is_implicit_unconditional_join(join) -> bool:
    """Whether *join* omits a condition without an explicit join method."""
    on_clause = join.args.get("on")
    using_clause = join.args.get("using")
    if on_clause is not None or (using_clause and len(using_clause) > 0):
        return False
    kind = (join.kind or "").upper()
    method = (join.method or "").upper()
    return kind != "CROSS" and method not in {"NATURAL", "POSITIONAL"}


def _literal_limit(query) -> int | None:
    """Return a non-negative literal LIMIT, otherwise None."""
    limit = query.args.get("limit")
    value = getattr(limit, "expression", None)
    try:
        parsed = int(getattr(value, "this", value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _has_top_level_aggregate(query, exp) -> bool:
    """Whether a global aggregate collapses this SELECT to at most one row."""
    for aggregate in query.find_all(exp.AggFunc):
        parent = aggregate.parent
        collapses_query = True
        while parent is not None and parent is not query:
            if isinstance(parent, (exp.Select, exp.Window)):
                collapses_query = False
                break
            parent = parent.parent
        if parent is query and collapses_query:
            return True
    return False


def _loaded_table_shapes(state) -> dict[str, bool | None]:
    """Map visible table names to whether they can contain multiple rows."""
    shapes: dict[str, bool | None] = {}
    for alias, info in (getattr(state, "loaded_tables", None) or {}).items():
        rc = getattr(info, "row_count", -1)
        shape = None if rc is None or rc < 0 else rc > 1
        shapes[str(alias).strip('"').lower()] = shape
        physical = str(
            getattr(info, "duckdb_name", "") or ""
        ).strip('"').lower()
        if physical:
            shapes[physical] = shape
    return shapes


def _relation_can_be_multirow(
    relation, ctes, loaded_shapes, exp, resolving=None,
):
    """Return True (multi-row capable), False (at most one), or None."""
    resolving = set() if resolving is None else resolving
    if isinstance(relation, exp.Subquery):
        return _query_can_be_multirow(
            relation.this, ctes, loaded_shapes, exp, resolving,
        )
    if isinstance(relation, exp.Values):
        return len(relation.expressions) > 1
    if not isinstance(relation, exp.Table):
        return None

    name = str(relation.name or "").strip('"').lower()
    if name in ctes:
        if name in resolving:  # recursive CTE: do not guess
            return None
        return _query_can_be_multirow(
            ctes[name], ctes, loaded_shapes, exp, resolving | {name},
        )
    return loaded_shapes.get(name)


def _combine_row_shapes(left, right):
    """Conservative row shape after adding another join input."""
    if left is True or right is True:
        return True
    if left is False and right is False:
        return False
    return None


def _query_can_be_multirow(
    query, ctes, loaded_shapes, exp, resolving=None,
):
    """Classify a query only where its row shape is statically evident."""
    if isinstance(query, exp.Subquery):
        query = query.this
    limit = _literal_limit(query)
    if limit is not None and limit <= 1:
        return False
    if isinstance(query, exp.SetOperation):
        return True
    if not isinstance(query, exp.Select):
        return None
    if query.args.get("group") is not None:
        return True
    if _has_top_level_aggregate(query, exp):
        return False

    from_clause = query.args.get("from_")
    if from_clause is None or from_clause.this is None:
        return False
    shape = _relation_can_be_multirow(
        from_clause.this, ctes, loaded_shapes, exp, resolving,
    )
    for join in query.args.get("joins") or []:
        right = _relation_can_be_multirow(
            join.this, ctes, loaded_shapes, exp, resolving,
        )
        shape = _combine_row_shapes(shape, right)
    return shape


def _walk_risky_unconditional_joins(ast, state):
    """Yield implicit joins whose two inputs are both multi-row capable.

    Unknown cardinality abstains. A provably singleton side is a normal
    scalar broadcast and therefore safe.
    """
    try:
        import sqlglot.expressions as exp
    except Exception:
        return

    ctes = {
        str(cte.alias_or_name).strip('"').lower(): cte.this
        for cte in ast.find_all(exp.CTE)
        if cte.alias_or_name
    }
    loaded_shapes = _loaded_table_shapes(state)
    for query in ast.find_all(exp.Select):
        from_clause = query.args.get("from_")
        if from_clause is None or from_clause.this is None:
            continue
        left = _relation_can_be_multirow(
            from_clause.this, ctes, loaded_shapes, exp,
        )
        for join in query.args.get("joins") or []:
            right = _relation_can_be_multirow(
                join.this, ctes, loaded_shapes, exp,
            )
            if (
                _is_implicit_unconditional_join(join)
                and query.args.get("where") is None
                and left is True
                and right is True
            ):
                yield join
            left = _combine_row_shapes(left, right)


class JoinWithoutCondition(Rule):
    """Reject implicit cartesian joins only when both sides can be multi-row."""

    name = "join_without_condition"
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
        try:
            import sqlglot
            ast = sqlglot.parse_one(op.sql, read="duckdb")
        except Exception:
            return RulePass()
        if ast is None:
            return RulePass()

        offending = list(_walk_risky_unconditional_joins(ast, ctx.state))
        if not offending:
            return RulePass()

        j = offending[0]
        try:
            tname = (
                j.this.alias_or_name
                if hasattr(j.this, "alias_or_name")
                else str(j.this)[:30]
            )
        except Exception:
            tname = "?"
        return RuleReject(
            kind="rule_violation",
            brief="join_without_condition",
            suggestion=(
                f"JOIN on {tname!r} has no ON/USING and both inputs can "
                f"contain multiple rows, so rows may multiply NxM. Add "
                f"'ON a.key = b.key', or use 'CROSS JOIN' if intentional."
            ),
        )


# Partition-wide aggregates are valid without a window ordering.


def _walk_serial_window_no_order(ast):
    """Yield Window nodes whose function is serial
    (LAG/LEAD/ROW_NUMBER/...) AND has no ORDER BY in OVER()."""
    try:
        import sqlglot.expressions as exp
    except Exception:
        return

    serial_classes = []
    for cls_name in (
        "Lag", "Lead", "RowNumber", "Rank", "DenseRank",
        "PercentRank", "Ntile", "CumeDist",
        "NthValue", "FirstValue", "LastValue",
    ):
        cls = getattr(exp, cls_name, None)
        if cls is not None:
            serial_classes.append(cls)
    serial_tuple = tuple(serial_classes)
    if not serial_tuple:
        return  # defensive: sqlglot version is missing these classes

    for win in ast.find_all(exp.Window):
        fn = win.this
        if not isinstance(fn, serial_tuple):
            continue
        order = win.args.get("order")
        if order is None or (hasattr(order, "expressions") and not order.expressions):
            yield (fn.__class__.__name__.upper(), win)


class WindowFunctionMissingOrderBy(Rule):
    """Require ORDER BY for order-sensitive window functions."""

    name = "window_missing_order_by"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Query):
            return False
        sql = (getattr(op, "sql", "") or "").strip()
        if not sql:
            return False
        for f in ctx.state.failures:
            if (f.kind == "rule_violation"
                    and "window_missing_order_by" in (f.error_brief or "")):
                return False
        return True

    def apply(self, ctx: RuleContext) -> RuleAction:
        if not self.match(ctx):
            return RulePass()
        op = ctx.candidate_op
        try:
            import sqlglot
            ast = sqlglot.parse_one(op.sql, read="duckdb")
        except Exception:
            return RulePass()
        if ast is None:
            return RulePass()

        offending = list(_walk_serial_window_no_order(ast))
        if not offending:
            return RulePass()
        fn_name, _win = offending[0]
        return RuleReject(
            kind="rule_violation",
            brief=f"window_missing_order_by:{fn_name}",
            suggestion=(
                f"{fn_name}() OVER() has no ORDER BY — output order is "
                f"undefined, results not reproducible. Add 'ORDER BY <key>' "
                f"inside OVER(), e.g. OVER(PARTITION BY g ORDER BY year)."
            ),
        )

