"""Hint rules — PRE_EMIT soft suggestions appended after the system prompt.

Analogous to DuckDB's soft heuristic passes (filter_pushdown advice
route): they don't change the plan, only suggest. Each rule's apply
returns a RuleHint, and the engine collects them during PRE_EMIT into one
prompt addendum. No text is produced when the condition isn't met, saving
tokens.

The SQL cheatsheet was moved out of the main prompt into
`SqlCheatsheetHint`, injected only after the agent enters the Query stage
(has emitted Query or hit a Query failure). This keeps the cognitive
bandwidth of the initial Discover/Scan decisions free of SQL trivia.
"""
from __future__ import annotations

import re

from .base import Phase, Rule, RuleAction, RuleContext, RuleHint


_FAILURE_HANDLING_HINT = """\
## Failures present — handle them

The previous step produced a structured error in `Recent failures`.
- Read the error_brief / suggestion carefully.
- Change something MATERIAL in your next op (column name, file, predicate,
  formula, op kind) — do NOT re-emit the same op with same args.
- After 2 failures on the same op kind, switch strategy: try a different file,
  re-emit Discover with refined query, or simplify the chain.
"""


class FailureHandlingHint(Rule):
    """Append recovery guidance only for active errors, not empty-result warnings.

    Empty Query results are returned immediately as non-blocking execution
    observations and may be valid diagnostic outcomes.
    """

    name = "failure_handling_hint"
    phase = Phase.PRE_EMIT

    def match(self, ctx: RuleContext) -> bool:
        return any(
            failure.kind != "query_empty_result"
            for failure in ctx.state.active_failures()
        )

    def apply(self, ctx: RuleContext) -> RuleAction:
        return RuleHint(text=_FAILURE_HANDLING_HINT)



_SQL_CHEATSHEET_HINT = """\
## DuckDB SQL quick reference

- **Column names use DOUBLE QUOTES**; text values use SINGLE QUOTES.
  Never pass a string literal where a column reference is required; check every
  `clean_num(...)` / `REPLACE(...)` call.
- Never backticks.
- `clean_num(x)` strips dollar signs and commas and returns DOUBLE. Suffixes
  `K`, `M`, `B`, and `%` scale by 1e3, 1e6, 1e9, and 0.01 respectively.
  Numbers without a suffix keep their scale.
- Use `/` for ratios. With integer operands, `5 / 2` gives 2.5 and `5 // 2` gives 2.
- If `read_csv_auto(...)` fails on UTF-8, fallback:
  `read_csv('/path', encoding='latin-1', ignore_errors=true)` (executor
  auto-retries once; you rarely need this).
- Use SELECT, WITH or CREATE TABLE for table results. SELECT/WITH lands under
  `output` (or an automatic name).
- A 1-row × 1-col result auto-becomes the candidate scalar for Answer.
"""


_REDISCOVER_HINT_TEMPLATE = """\
## Source may be wrong — consider re-Discovering

{evidence}

If the right columns aren't in any loaded table, try:
  `Discover(query="<different keywords>", excluded={excluded_list})`

Use different keywords from earlier Discover calls (synonyms, column names
the question mentions but aren't loaded).  If the data genuinely isn't in
this lake, emit `Answer(result_type="<matching>", result=null)` instead of
looping.
"""


class ReDiscoverHint(Rule):
    """Soft-suggests switching source when there's hard evidence the agent
    is stuck re-writing SQL on the same source.

    Triggers:
      Trigger A (consecutive query failures): in the last 3 steps, ≥ 2
        Queries are hard failures — success=False OR rc=0 OR rc=-1.
        rc=0 alone counts (no WHERE-required gate), since a JOIN returning
        0 rows is also a hard failure (key mismatch). scalar=None doesn't
        count as failure on its own (list/table questions have no scalar
        and are judged via rc).
      Trigger B (consecutive empty_result evidence): in the last 3
        failures, query_empty_result ≥ 2 (physical layer already probed
        the distincts and none matched).

    Suppressed when: the last step is Discover / the last Query produced a
    non-zero scalar / the last Query returned a non-empty table (normal
    progress for list/table questions).

    """

    name = "rediscover_hint"
    phase = Phase.PRE_EMIT

    def match(self, ctx: RuleContext) -> bool:
        s = ctx.state
        if not s.trajectory:
            return False
        if s.trajectory[-1].op_kind == "Discover":
            return False
        last = s.trajectory[-1]
        if (last.success and last.result is not None
                and last.result.scalar is not None
                and last.result.scalar not in (0, 0.0, False, None, "", [])):
            return False
        # Suppress 3: last step is Query/Python with a non-empty table
        # (list/table questions: scalar is None but row_count > 0 is real
        # progress, not stalling).
        if (last.op_kind in ("Query", "Python") and last.success
                and last.result is not None and last.result.row_count > 0):
            return False

        last3 = s.trajectory[-3:]
        hard_fail = 0
        for st in last3:
            if st.op_kind != "Query":
                continue
            if not st.success:
                hard_fail += 1
                continue
            if st.result is not None and st.result.row_count <= 0:
                hard_fail += 1
        if hard_fail >= 2:
            return True

        recent_f = s.active_failures()[-3:]
        n_empty = sum(1 for f in recent_f if f.kind == "query_empty_result")
        if n_empty >= 2:
            return True

        return False

    def apply(self, ctx: RuleContext) -> RuleAction:
        s = ctx.state
        evidence_bits: list[str] = []
        last3_q = [st for st in s.trajectory[-3:] if st.op_kind == "Query"]
        if last3_q:
            rows = [
                (st.result.row_count if st.result else "?") for st in last3_q
            ]
            successes = [st.success for st in last3_q]
            evidence_bits.append(
                f"Last Queries: rows={rows}, success={successes}."
            )
        recent_err_briefs: list[str] = []
        for f in s.active_failures()[-3:]:
            if f.kind == "query_empty_result":
                recent_err_briefs.append(f.error_brief[:90])
        if recent_err_briefs:
            evidence_bits.append("Recent empty-result warnings:")
            for b in recent_err_briefs:
                evidence_bits.append(f"  - {b}")

        tried: list[str] = []
        seen: set[str] = set()
        for st in s.trajectory:
            if st.op_kind == "Scan":
                f = getattr(st.op, "file", "")
                if f and f not in seen:
                    tried.append(f); seen.add(f)
            elif st.op_kind == "UnionScan":
                for f in getattr(st.op, "files", []):
                    if f and f not in seen:
                        tried.append(f); seen.add(f)
        excluded_repr = repr(tried[:10]) if tried else "[]"

        text = _REDISCOVER_HINT_TEMPLATE.format(
            evidence="\n".join(evidence_bits) if evidence_bits
                     else "Multiple Query failures on current tables.",
            excluded_list=excluded_repr,
        )
        return RuleHint(text=text)


_BOOLEAN_QUESTION_HINT = """\
## Requested yes/no or true/false decision

Use the observed evidence to decide the comparison or condition in the question.
If it establishes the decision, answer in the requested format.
"""

# Match an explicit answer instruction. Binary values can also be input labels
# or fields inside a larger deliverable.
_BINARY_ANSWER_DIRECTIVE = re.compile(
    r"(?:^|[.!?:;(\n])\s*(?:please\s+)?(?:(?:the|your)\s+)?(?:final\s+)?"
    r"(?:answer|respond|reply|return)\s+(?:(?:must|should|be|with|just|only|either)\s+)*"
    r"(?:yes\s*(?:/|\bor\b)\s*no|true\s*(?:/|\bor\b)\s*false)\b"
    r"(?=\s*(?:[.!?)]|$))", re.IGNORECASE,
)
_STRUCTURED_OUTPUT = re.compile(
    r"\b(?:file|table|list|array|object|json|csv|column|for each|per row)\b", re.IGNORECASE,
)
_ANSWER_MARKUP = str.maketrans("", "", "'\"‘’“”*`")


def requests_binary_answer(state) -> bool:
    question = (state.question or "").translate(_ANSWER_MARKUP)
    output = state.analysis_intent.get("output") or ""
    return bool(_BINARY_ANSWER_DIRECTIVE.search(question) and not _STRUCTURED_OUTPUT.search(output))


class BooleanQuestionHint(Rule):
    """Remind the agent to turn intermediate evidence into a requested decision."""

    name = "boolean_question_hint"
    phase = Phase.PRE_EMIT

    def match(self, ctx: RuleContext) -> bool:
        s = ctx.state
        if not requests_binary_answer(s):
            return False
        for st in s.trajectory:
            if (st.success and st.result is not None
                    and isinstance(st.result.scalar, bool)):
                return False
        has_compute = any(
            st.op_kind in ("Query", "Python") and st.success
            for st in s.trajectory
        )
        return has_compute

    def apply(self, ctx: RuleContext) -> RuleAction:
        return RuleHint(text=_BOOLEAN_QUESTION_HINT)


_PROBE_ON_FAILURE_HINT_TEMPLATE = """\
## !!! Probe before retrying — you've never inspected the data !!!

You have {n_fail} SQL/Python failures so far, but your trajectory contains
ZERO successful Probe steps.  Trying to fix SQL without seeing actual column
names / values is the most common cause of cascading failures.

Your next op MUST be a Probe (or Discover if no relevant table is loaded):
  · `Probe(table="{tab_hint}")`                — list distinct values across all string columns
  · `Probe(table="{tab_hint}", columns=["<colname>"])` — focus on a suspicious column
  · `Discover(query="<keywords>")`             — if the right file isn't loaded yet

Loaded tables: [{tables_brief}]

Probe is FREE (no commit, no intermediate table); after Probe you'll see
the real distinct values / nulls, then re-emit Query with the right column.
"""


class ProbeOnFailureChainHint(Rule):
    """Sustained SQL/Python failures with zero Probe
    triggers a strong "Probe first" hint.

    Precondition (PRE_EMIT, RuleHint):
      - state.failures contains ≥ 2 query/python-class failures
      - state.trajectory has 0 successful Probe ops
      - at least one loaded table (else Probe is meaningless; the agent
        should switch to Discover instead).

    Action: PRE_EMIT injects a hint that lists already-loaded tables as
    Probe candidates.

    vs ReDiscoverHint:
      - ReDiscoverHint suggests SWITCHING FILES when Queries return 0
        rows repeatedly (semantics: data may be elsewhere).
      - ProbeOnFailureChainHint suggests INSPECTING COLUMN VALUES when
        SQL execution keeps failing (semantics: data is here, you wrote
        the wrong column/type).
      Orthogonal — can fire together (rule engine concatenates both
      hints in PRE_EMIT).
    """

    name = "probe_on_failure_chain_hint"
    phase = Phase.PRE_EMIT

    _COMPUTE_FAIL_KINDS = (
        "query_exec_failed", "query_failed", "query_empty_result",
        "python_exec_failed", "both_impls_failed",
    )

    def _has_successful_probe(self, state) -> bool:
        return any(
            st.op_kind == "Probe" and st.success
            for st in state.trajectory
        )

    def _count_compute_failures(self, state) -> int:
        return sum(
            1 for f in state.active_failures()
            if (f.kind or "") in self._COMPUTE_FAIL_KINDS
        )

    def match(self, ctx: RuleContext) -> bool:
        s = ctx.state
        if self._has_successful_probe(s):
            return False
        if not s.loaded_tables:
            return False
        return self._count_compute_failures(s) >= 2

    @staticmethod
    def _is_source_table(info) -> bool:
        # Mirror state.render_loaded_tables's _is_source: Scan/UnionScan
        # tables carry source_path; Query/Python intermediates leave it empty.
        sp = getattr(info, "source_path", "") or ""
        return bool(sp) and not sp.startswith("(")

    def apply(self, ctx: RuleContext) -> RuleAction:
        s = ctx.state
        n_fail = self._count_compute_failures(s)
        # Probe the source when possible because intermediate queries may have renamed or cast columns.
        items = list(s.loaded_tables.items())
        sources = [(a, i) for a, i in items if self._is_source_table(i)]
        intermediates = [(a, i) for a, i in items if not self._is_source_table(i)]
        if sources:
            tab_hint = sources[-1][0]
            ordered = [a for a, _ in sources] + [a for a, _ in intermediates]
        else:
            tab_hint = items[-1][0] if items else "<table>"
            ordered = [a for a, _ in items]
        tables_brief = ", ".join(f'"{t}"' for t in ordered[:5])
        if len(ordered) > 5:
            tables_brief += f", +{len(ordered) - 5} more"
        return RuleHint(text=_PROBE_ON_FAILURE_HINT_TEMPLATE.format(
            n_fail=n_fail, tab_hint=tab_hint, tables_brief=tables_brief,
        ))


class SqlCheatsheetHint(Rule):
    """DuckDB SQL cheatsheet — conditionally injected. Only appended when
    the trajectory has a Query step or a Query-related failure. Match:
      (a) any Query step exists, or
      (b) recent failures mention Query / query_exec_failed / schema error.
    """

    name = "sql_cheatsheet_hint"
    phase = Phase.PRE_EMIT

    def match(self, ctx: RuleContext) -> bool:
        s = ctx.state
        for st in s.trajectory:
            if st.op_kind in ("Query", "Python"):
                return True
        for f in s.active_failures()[-3:]:
            kind = (f.kind or "").lower()
            brief = (f.error_brief or "").lower()
            if ("query" in kind or "sql" in kind or "binder" in brief
                    or "catalog" in brief):
                return True
        return False

    def apply(self, ctx: RuleContext) -> RuleAction:
        return RuleHint(text=_SQL_CHEATSHEET_HINT)


# Keep observations visible after the original Probe report scrolls out of context.

_PROBE_ANOMALY_HINT_TEMPLATE = """\
## ⚠ UNRESOLVED DATA ANOMALIES — handle before computing / answering

Probe flagged columns whose raw values will silently corrupt a naive
SQL/Python computation:
{items}
Before your final compute, make your query EXPLICITLY handle these
(filter out sentinels / TRY_CAST then drop NULL / split the composite column).
Do NOT cast or aggregate the raw column as-is.
"""


class ProbeAnomalyHint(Rule):
    """PRE_EMIT: surface Probe-detected anomalies as a persistent reminder
    until Answer. Pure structural read of probe_meta[col]['anomalies'];
    zero-LLM, no token cost when no anomaly was flagged."""

    name = "probe_anomaly_hint"
    phase = Phase.PRE_EMIT

    def _collect(self, ctx: RuleContext) -> list[tuple[str, dict]]:
        seen: dict[tuple[str, str], tuple[str, dict]] = {}
        for st in ctx.state.trajectory:
            if st.op_kind != "Probe" or st.result is None:
                continue
            meta = getattr(st.result, "probe_meta", None) or {}
            for col, cm in meta.items():
                for a in (cm.get("anomalies") or []):
                    seen[(col, a.get("type", "?"))] = (col, a)
        return list(seen.values())

    def match(self, ctx: RuleContext) -> bool:
        return bool(self._collect(ctx))

    def apply(self, ctx: RuleContext) -> RuleAction:
        items = []
        observations = self._collect(ctx)[:6]
        for col, a in observations:
            t = a.get("type")
            if t == "numeric_contamination":
                toks = ", ".join(
                    repr(str(x)) for x in (a.get("non_numeric_tokens") or [])[:5])
                items.append(f"  - `{col}` contains non-numeric values such as {toks}.")
            elif t == "nodata_sentinel":
                vs = ", ".join(dict.fromkeys(str(x) for x in (a.get("values") or [])))
                items.append(f"  - Observed range endpoints in `{col}` include {vs}.")
            elif t == "composite_encoded":
                items.append(
                    f"  - `{col}`: encodes multiple fields ({a.get('delimiter')}) "
                    f"→ split before GROUP BY / JOIN.")
        template = _PROBE_ANOMALY_HINT_TEMPLATE
        if any(
            a.get("type") in {"numeric_contamination", "nodata_sentinel"}
            for _, a in observations
        ):
            template = (
                "## Observed column values\n{items}\n"
                "Check field definitions and task instructions before treating a value as missing."
            )
        return RuleHint(text=template.format(items="\n".join(items)))
