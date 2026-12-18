"""Select UnionScan partitions using dates in the question and source metadata."""
from __future__ import annotations

import logging
import re
from dataclasses import replace
from datetime import date
from pathlib import Path

from data_analysis.operators.logical import UnionScan
from data_analysis.optimizer.rule.base import (
    Phase, Rule, RuleAction, RuleContext, RuleRewriteOp,
)

# Suppress repeated warnings about DuckDB regular expression flags.
logging.getLogger("sqlglot").setLevel(logging.ERROR)



_YEAR_TOKEN_RE = re.compile(r"(?<!\d)((?:19|20)\d{2}|2100)(?!\d)")
_YEAR_RANGE_RES = (
    re.compile(
        r"\bbetween\s+((?:19|20)\d{2}|2100)\s+and\s+"
        r"((?:19|20)\d{2}|2100)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\d)((?:19|20)\d{2}|2100)\s*"
        r"(?:-|~|to|through|until|\u2013|\u2014|\u5230|\u81f3)\s*"
        r"((?:19|20)\d{2}|2100)(?!\d)",
        re.IGNORECASE,
    ),
)
_MAX_YEAR_WINDOW = 101


def _years_from_question(question: str) -> set[int]:
    """Collect years mentioned in the question and expand recognized ranges."""
    years: set[int] = set()
    text = question or ""
    for rx in _YEAR_RANGE_RES:
        for a, b in rx.findall(text):
            lo, hi = int(a), int(b)
            if lo > hi:
                lo, hi = hi, lo
            if hi - lo < _MAX_YEAR_WINDOW:
                years.update(range(lo, hi + 1))
    years.update(int(y) for y in _YEAR_TOKEN_RE.findall(text))
    return {y for y in years if 1900 <= y <= 2100}



_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_NAME_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY_RE = r"(\d{1,2})(?:st|nd|rd|th)?"
_ISO_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2}|2100)[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_ISO_DATE_RANGE_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2}|2100)[-/](\d{1,2})[-/](\d{1,2})\s*"
    r"(?:-|~|to|through|until|\u2013|\u2014|\u5230|\u81f3)\s*"
    r"((?:19|20)\d{2}|2100)[-/](\d{1,2})[-/](\d{1,2})(?!\d)",
    re.IGNORECASE,
)
_MONTH_DAY_RANGE_RE = re.compile(
    rf"\b({_MONTH_NAME_RE})\.?\s+{_DAY_RE}\s*"
    rf"(?:-|~|to|through|until|\u2013|\u2014|\u5230|\u81f3)\s*"
    rf"{_DAY_RE}\s*,?\s*((?:19|20)\d{{2}}|2100)\b",
    re.IGNORECASE,
)
_PATH_DATE8_RE = re.compile(r"(?<!\d)((?:19|20)\d{2}|2100)(\d{2})(\d{2})(?:T\d{6})?(?!\d)")
_TRAILING_PARTITION_ORDINAL_RE = re.compile(r"(?<!\d)(\d+)(?=[._-]*$)")


def _mkdate(y: int | str, m: int | str, d: int | str) -> date | None:
    try:
        return date(int(y), int(m), int(d))
    except ValueError:
        return None


def _date_intervals_from_question(question: str) -> list[tuple[date, date]]:
    text = question or ""
    intervals: list[tuple[date, date]] = []
    for y1, m1, d1, y2, m2, d2 in _ISO_DATE_RANGE_RE.findall(text):
        start = _mkdate(y1, m1, d1)
        end = _mkdate(y2, m2, d2)
        if start and end:
            if end < start:
                start, end = end, start
            intervals.append((start, end))

    for month, d1, d2, y in _MONTH_DAY_RANGE_RE.findall(text):
        m = _MONTHS[month.rstrip(".").lower()]
        start = _mkdate(y, m, d1)
        end = _mkdate(y, m, d2)
        if start and end:
            if end < start:
                start, end = end, start
            intervals.append((start, end))

    for y, m, d in _ISO_DATE_RE.findall(text):
        single = _mkdate(y, m, d)
        if single:
            intervals.append((single, single))

    if intervals:
        return _merge_date_intervals(intervals)

    return [(date(y, 1, 1), date(y, 12, 31)) for y in sorted(_years_from_question(text))]


def _merge_date_intervals(intervals: list[tuple[date, date]]) -> list[tuple[date, date]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[date, date]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _overlaps(a: tuple[date, date], b: tuple[date, date]) -> bool:
    return a[1] >= b[0] and b[1] >= a[0]


def _format_date_intervals(intervals: list[tuple[date, date]]) -> str:
    if not intervals:
        return ""
    parts = []
    for start, end in intervals[:3]:
        parts.append(str(start) if start == end else f"{start}..{end}")
    if len(intervals) > 3:
        parts.append(f"+{len(intervals) - 3} more")
    return ", ".join(parts)


def _date_interval_partition_key(path: str) -> tuple[date, date, str] | None:
    norm = _path_key(path)
    parsed_path = Path(norm)
    name = parsed_path.name
    matches = list(_PATH_DATE8_RE.finditer(name))
    if len(matches) != 2:
        return None
    first, second = matches
    start = _mkdate(first.group(1), first.group(2), first.group(3))
    end = _mkdate(second.group(1), second.group(2), second.group(3))
    if start is None or end is None:
        return None
    if end < start:
        start, end = end, start

    prefix = name[:first.start()]
    ordinal = _TRAILING_PARTITION_ORDINAL_RE.search(prefix)
    if ordinal is not None:
        prefix = (
            prefix[:ordinal.start(1)]
            + "{part}"
            + prefix[ordinal.end(1):]
        )
    family_name = (
        prefix
        + "{start}"
        + name[first.end():second.start()]
        + "{end}"
        + name[second.end():]
    )
    parent = str(parsed_path.parent).replace("\\", "/")
    family = family_name if parent in ("", ".") else f"{parent}/{family_name}"
    return start, end, family


def _verified_date_interval_partition_plan(op: UnionScan, state) -> dict | None:
    wanted = _date_intervals_from_question(getattr(state, "question", "") or "")
    if not wanted:
        return None

    expanded = _expand_union_files_for_pruning(op, state)
    if len(expanded) < 2:
        return None

    entries = _source_entries_by_path(state)
    parsed: list[tuple[str, tuple[date, date], str]] = []
    for path in expanded:
        if not any(key in entries for key in _candidate_path_keys(path, state)):
            return None
        member = _date_interval_partition_key(path)
        if member is None:
            return None
        start, end, family = member
        parsed.append((path, (start, end), family))

    families = {family for _, _, family in parsed}
    if len(families) != 1:
        return None

    kept = [
        path for path, interval, _ in parsed
        if any(_overlaps(interval, q_interval) for q_interval in wanted)
    ]
    if not kept or len(kept) == len(expanded):
        return None

    return {
        "kind": "date_interval",
        "expanded": expanded,
        "kept": kept,
        "date_intervals": wanted,
        "constraint": _format_date_intervals(wanted),
        "family": next(iter(families)),
        "reason": (
            "predicate pushdown via path-encoded date-interval partitions "
            "with one consistent family pattern"
        ),
    }


def _path_key(path: str) -> str:
    out = str(path or "").replace("\\", "/")
    while out.startswith("./"):
        out = out[2:]
    return out


def _candidate_path_keys(path: str, state) -> list[str]:
    keys = [_path_key(path)]
    dataset_dir = getattr(state, "dataset_dir", "") or ""
    if dataset_dir and Path(path).is_absolute():
        try:
            rel = Path(path).resolve().relative_to(Path(dataset_dir).resolve())
            keys.append(_path_key(str(rel)))
        except Exception:
            pass
    return keys


def _source_entries_by_path(state) -> dict[str, dict]:
    src_index = getattr(state, "_source_index", None) or {}
    sources = src_index.get("sources", []) or []
    out: dict[str, dict] = {}
    for entry in sources:
        if not isinstance(entry, dict):
            continue
        p = entry.get("path", "") or ""
        if p:
            out[_path_key(p)] = entry
    return out


def _single_year_partition_key(path: str) -> tuple[int, str] | None:
    """Return the year and family pattern for filenames with one year token."""
    name = Path(path).name
    matches = list(_YEAR_TOKEN_RE.finditer(name))
    if len(matches) != 1:
        return None
    m = matches[0]
    year = int(m.group(1))
    pattern_name = f"{name[:m.start()]}{{yyyy}}{name[m.end():]}"
    parent = str(Path(path).parent).replace("\\", "/")
    family = pattern_name if parent in ("", ".") else f"{parent}/{pattern_name}"
    return year, family


def _entry_verifies_singleton_year(entry: dict, year: int) -> bool:
    """Check for an indexed range whose endpoints both equal the filename year."""
    for rng in entry.get("year_ranges", []) or []:
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            continue
        try:
            lo, hi = float(rng[0]), float(rng[1])
        except (TypeError, ValueError):
            continue
        if lo == year and hi == year:
            return True
    return False


def _expand_union_files_for_pruning(op: UnionScan, state) -> list[str]:
    try:
        from data_analysis.operators.physical.scan.execute import _expand_glob_files
        return _expand_glob_files(op.files, state)
    except Exception:
        return list(op.files or ())


def _verified_year_partition_plan(op: UnionScan, state) -> dict | None:
    wanted_years = _years_from_question(getattr(state, "question", "") or "")
    if not wanted_years:
        return None

    expanded = _expand_union_files_for_pruning(op, state)
    if len(expanded) < 2:
        return None

    entries = _source_entries_by_path(state)
    verified: list[tuple[str, int, str]] = []
    for path in expanded:
        entry = None
        for key in _candidate_path_keys(path, state):
            entry = entries.get(key)
            if entry is not None:
                break
        if entry is None:
            return None
        member = _single_year_partition_key(path)
        if member is None:
            return None
        year, family = member
        if not _entry_verifies_singleton_year(entry, year):
            return None
        verified.append((path, year, family))

    families = {family for _, _, family in verified}
    if len(families) != 1:
        return None

    kept = [path for path, year, _ in verified if year in wanted_years]
    if not kept or len(kept) == len(expanded):
        return None

    wanted = sorted(wanted_years)
    return {
        "kind": "year",
        "expanded": expanded,
        "kept": kept,
        "wanted_years": wanted,
        "constraint": f"{wanted[0]}..{wanted[-1]}",
        "family": next(iter(families)),
        "reason": (
            "predicate pushdown via verified filename-year partitions "
            "and singleton source_index.year_ranges"
        ),
    }


def _verified_partition_plan(op: UnionScan, state) -> dict | None:
    return (
        _verified_date_interval_partition_plan(op, state)
        or _verified_year_partition_plan(op, state)
    )


class PartitionPruneUnionScan(Rule):
    """Filter UnionScan inputs using dates extracted from the question."""

    name = "partition_prune_union_scan"
    phase = Phase.POST_EMIT

    def match(self, ctx: RuleContext) -> bool:
        op = ctx.candidate_op
        if not isinstance(op, UnionScan):
            return False
        return _verified_partition_plan(op, ctx.state) is not None

    def apply(self, ctx: RuleContext) -> RuleAction:
        op = ctx.candidate_op
        assert isinstance(op, UnionScan)
        plan = _verified_partition_plan(op, ctx.state)
        assert plan is not None
        rewritten = replace(op, files=tuple(plan["kept"]))
        return RuleRewriteOp(
            rewritten_op=rewritten,
            rewrite_record={
                "rule": self.name,
                "action": (
                    f"UnionScan partitions {len(plan['expanded'])} -> "
                    f"{len(plan['kept'])} for explicit "
                    f"{plan['kind']} constraint {plan['constraint']}"
                ),
                "reason": plan["reason"],
                "family": plan["family"],
                "original_file_count": len(plan["expanded"]),
                "kept_file_count": len(plan["kept"]),
                "pruned_file_count": len(plan["expanded"]) - len(plan["kept"]),
                "partition_kind": plan["kind"],
                "constraint": plan["constraint"],
            },
        )
