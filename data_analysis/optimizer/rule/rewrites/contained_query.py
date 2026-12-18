"""Contained-query rewrite over materialized trajectory results."""
from __future__ import annotations

import re
from dataclasses import replace

from data_analysis.operators.logical import Query
from data_analysis.optimizer.rule.base import (
    Phase, Rule, RuleAction, RuleContext, RulePass, RuleRewriteOp,
)
from .sql_equivalence import _may_sample_rows, _prior_query_steps, _strip_create_wrapper

_FROM_REF_RE = re.compile(
    r'\bFROM\s+('
    r'"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_]\w*(?:\.\w+)?|\d\w*(?:\.\w+)?)',
    re.IGNORECASE,
)
_SELECT_STAR_RE = re.compile(r'^\s*SELECT\s+\*\s+FROM\b', re.IGNORECASE | re.DOTALL)
_WHERE_RE = re.compile(
    r'\bWHERE\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|\bOFFSET\b|$)',
    re.IGNORECASE | re.DOTALL,
)
_UNSUPPORTED_PRIOR_RE = re.compile(
    r'\b(JOIN|GROUP\s+BY|DISTINCT|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|WITH|OVER\s*\()\b',
    re.IGNORECASE,
)
_UNSUPPORTED_NEW_RE = re.compile(
    r'\b(JOIN|DISTINCT|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|WITH|OVER\s*\()\b',
    re.IGNORECASE,
)
_BETWEEN_RE = re.compile(r'\bBETWEEN\b', re.IGNORECASE)


def _quote_ident(name: str) -> str:
    return '"' + (name or '').replace('"', '""') + '"'


def _normalize_table_ref(ref: str) -> str:
    ref = (ref or '').strip()
    if len(ref) >= 2 and ref[0] == '"' and ref[-1] == '"':
        return ref[1:-1].replace('""', '"').lower()
    if len(ref) >= 2 and ref[0] == '`' and ref[-1] == '`':
        return ref[1:-1].lower()
    if len(ref) >= 2 and ref[0] == '[' and ref[-1] == ']':
        return ref[1:-1].lower()
    return ref.lower()


def _single_from_ref(sql: str) -> tuple[str, tuple[int, int]] | None:
    matches = list(_FROM_REF_RE.finditer(sql or ''))
    if len(matches) != 1:
        return None
    match = matches[0]
    if re.match(r'\s*\(', (sql or '')[match.end(1):]):
        return None
    return _normalize_table_ref(match.group(1)), match.span(1)


def _where_clause(sql: str) -> str:
    m = _WHERE_RE.search(sql or '')
    return ' '.join(m.group(1).split()).strip(' ;') if m else ''


def _strip_outer_parens(expr: str) -> str:
    expr = expr.strip()
    while expr.startswith('(') and expr.endswith(')'):
        depth = 0
        balanced_outer = True
        in_single = False
        in_double = False
        for i, ch in enumerate(expr):
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif not in_single and not in_double:
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0 and i != len(expr) - 1:
                        balanced_outer = False
                        break
        if not balanced_outer or depth != 0:
            break
        expr = expr[1:-1].strip()
    return expr


def _split_top_level_and(where: str) -> list[str] | None:
    if not where:
        return []
    if _BETWEEN_RE.search(where):
        return None
    parts: list[str] = []
    start = 0
    depth = 0
    in_single = False
    in_double = False
    i = 0
    text = where
    while i < len(text):
        ch = text[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single and not in_double:
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth = max(0, depth - 1)
            elif depth == 0 and text[i:i + 3].lower() == 'and':
                before = text[i - 1] if i > 0 else ' '
                after = text[i + 3] if i + 3 < len(text) else ' '
                if not (before.isalnum() or before == '_') and not (after.isalnum() or after == '_'):
                    parts.append(text[start:i].strip())
                    start = i + 3
                    i += 3
                    continue
        i += 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _normalize_predicate(pred: str) -> str:
    pred = _strip_outer_parens(pred)
    pred = re.sub(r'\s+', ' ', pred).strip().rstrip(';')
    return pred.lower()


def _conjuncts(sql: str) -> set[str] | None:
    parts = _split_top_level_and(_where_clause(sql))
    if parts is None:
        return None
    return {_normalize_predicate(part) for part in parts}


def _eligible_prior_sql(sql: str) -> bool:
    body = _strip_create_wrapper(sql or '')
    if _UNSUPPORTED_PRIOR_RE.search(body):
        return False
    if not _SELECT_STAR_RE.search(body) or _may_sample_rows(body):
        return False
    return _single_from_ref(body) is not None and _conjuncts(body) is not None


def _eligible_new_sql(sql: str) -> bool:
    body = _strip_create_wrapper(sql or '')
    if _UNSUPPORTED_NEW_RE.search(body):
        return False
    return _single_from_ref(body) is not None and _conjuncts(body) is not None


def _contained_rewrite_sql(prior_sql: str, prior_table: str, new_sql: str) -> tuple[str, dict] | None:
    prior_body = _strip_create_wrapper(prior_sql or '')
    new_body = _strip_create_wrapper(new_sql or '')
    if not (_eligible_prior_sql(prior_body) and _eligible_new_sql(new_body)):
        return None

    prior_from = _single_from_ref(prior_body)
    new_from = _single_from_ref(new_body)
    if prior_from is None or new_from is None:
        return None
    prior_base, _prior_span = prior_from
    new_base, new_span = new_from
    if prior_base != new_base:
        return None
    if new_base == _normalize_table_ref(prior_table):
        return None

    prior_preds = _conjuncts(prior_body)
    new_preds = _conjuncts(new_body)
    if prior_preds is None or new_preds is None:
        return None
    if not prior_preds.issubset(new_preds):
        return None

    rewritten = new_body[:new_span[0]] + _quote_ident(prior_table) + new_body[new_span[1]:]
    return rewritten, {
        'base_table': prior_base,
        'prior_predicate_count': len(prior_preds),
        'new_predicate_count': len(new_preds),
    }


class ContainedQueryRewrite(Rule):
    """Rewrite a narrower Query to a prior materialized rowset.

    Supported pattern:
      prior: SELECT * FROM T WHERE P
      new:   SELECT exprs FROM T WHERE P AND Q
      rewrite: SELECT exprs FROM prior_result WHERE P AND Q

    This is a restricted materialized-view rewrite. It deliberately uses only
    syntactic conjunct containment and falls back to RulePass for joins, CTEs,
    DISTINCT, LIMIT, windows, and non-star prior projections.
    """

    name = 'contained_query_rewrite'
    phase = Phase.POST_EMIT

    def _find_prior(self, state, q_new_sql: str):
        for st in _prior_query_steps(state, q_new_sql):
            if not st.success or st.result is None:
                continue
            prior_table = getattr(st.result, 'duckdb_name', '') or ''
            if not prior_table:
                continue
            prior_sql = getattr(st.op, 'sql', '') or ''
            rewrite = _contained_rewrite_sql(prior_sql, prior_table, q_new_sql)
            # SQL repair can add sampling even if the original request read all rows.
            if rewrite is not None and not _may_sample_rows(getattr(st.result, 'executed_sql', '')):
                return st, rewrite
        return None

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Query):
            return False
        return self._find_prior(ctx.state, op.sql) is not None

    def apply(self, ctx: RuleContext) -> RuleAction:
        op = ctx.candidate_op
        assert isinstance(op, Query)
        found = self._find_prior(ctx.state, op.sql)
        if found is None:
            return RulePass()
        prior, (rewritten_sql, meta) = found
        prior_table = getattr(prior.result, 'duckdb_name', '') or ''
        rewritten_op = replace(op, sql=rewritten_sql)
        return RuleRewriteOp(
            rewritten_op=rewritten_op,
            rewrite_record={
                'rule': self.name,
                'action': (
                    f"rewrote Query over {meta['base_table']!r} to prior "
                    f"materialized result {prior_table!r} from step {prior.step_idx}"
                ),
                'reason': (
                    'syntactic conjunct containment: prior SELECT * rowset '
                    'covers the candidate Query input domain'
                ),
                'prior_step': prior.step_idx,
                'prior_table': prior_table,
                'base_table': meta['base_table'],
                'prior_predicate_count': meta['prior_predicate_count'],
                'new_predicate_count': meta['new_predicate_count'],
            },
        )
