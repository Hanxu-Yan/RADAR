"""Source-progress verifier rules."""
from __future__ import annotations

from data_analysis.operators.logical import Discover
from data_analysis.optimizer.rule.base import Phase, Rule, RuleAction, RuleContext, RuleReject

DISCOVER_LOOP_WITHOUT_SCAN_THRESHOLD = 5


def _count_consecutive_trailing_discover(state) -> int:
    """Walk trajectory backward and count consecutive trailing Discover
    ops. Probe does not break the run and does not count; any other op
    (Scan/UnionScan/Query/Python/Answer) breaks the run.

    The candidate Discover is NOT included — caller adds 1.
    """
    n = 0
    for st in reversed(state.trajectory):
        op = st.op_kind
        if op == "Discover":
            n += 1
            continue
        if op == "Probe":
            continue  # doesn't break, doesn't count
        break
    return n


class DiscoverLoopWithoutScan(Rule):
    """Reject Discover when trajectory has ≥ N-1 immediately-preceding
    Discover ops without Scan / UnionScan / Query / Python /
    Answer breaking the run.

    Pattern: long consecutive-Discover runs with no committed source.
    """

    name = "discover_loop_without_scan"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, Discover):
            return False
        for f in ctx.state.failures:
            if (f.kind == "rule_violation"
                    and "discover_loop_without_scan" in (f.error_brief or "")):
                return False
        prior = _count_consecutive_trailing_discover(ctx.state)
        # Candidate counts as 1; fire when prior + 1 ≥ threshold.
        return prior + 1 >= DISCOVER_LOOP_WITHOUT_SCAN_THRESHOLD

    def apply(self, ctx: RuleContext) -> RuleAction:
        s = ctx.state
        prior = _count_consecutive_trailing_discover(s)
        total = prior + 1
        seen_files: list[str] = []
        seen: set[str] = set()
        for st in s.trajectory:
            if st.op_kind != "Discover" or not st.success or st.result is None:
                continue
            for p in getattr(st.result, "discover_files", None) or []:
                if p and p not in seen:
                    seen.add(p)
                    seen_files.append(p)
                    if len(seen_files) >= 5:
                        break
            if len(seen_files) >= 5:
                break
        files_hint = (
            ", ".join(repr(p) for p in seen_files[:3])
            if seen_files else "<see prior Discover results>"
        )
        return RuleReject(
            kind="rule_violation",
            brief=f"discover_loop_without_scan:run_{total}",
            suggestion=(
                f"You've emitted {total} consecutive Discover ops without "
                f"Scanning any file. More keyword variations won't help if "
                f"the data is genuinely absent. Two safe next moves:\n"
                f"  1. Pick one of the files already found and emit "
                f"`Scan(file=<path>)` (candidates: {files_hint}) — then Probe "
                f"to verify it has the columns you need.\n"
                f"  2. If you've inspected the data lake and the requested "
                f"data is truly missing, emit "
                f"`Answer(result_type='<matching>', result=None)` to commit an "
                f"explicit null and stop the loop."
            ),
        )
