"""Filter filenames using constraints extracted from the query.

A match must satisfy all applicable constraints. These include a year
interval (date_range), an identifier pattern (id_pattern), a state code
(state), a file extension (ext), and a parent directory (parent_dir)."""
from __future__ import annotations

import re

from .._physical_kind import PHYSICAL_STRUCTURED_FILENAME_FILTER

_YEAR_TOKEN_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_YYYYMMDD_RE = re.compile(r"(?<!\d)(\d{4})\d{4}(?!\d)")
_DATE_DASHED_RE = re.compile(r"(?<!\d)(\d{4})[-/.]\d{1,2}[-/.]\d{1,2}(?!\d)")


def _years_in_path(path: str) -> list[int]:
    """Extract years from standalone year tokens and dates in a path."""
    out: list[int] = []
    seen: set[int] = set()
    for matcher in (_YYYYMMDD_RE, _DATE_DASHED_RE, _YEAR_TOKEN_RE):
        for m in matcher.findall(path):
            y = int(m) if isinstance(m, str) else int(m[0]) if m else 0
            if 1900 <= y <= 2100 and y not in seen:
                out.append(y)
                seen.add(y)
    return out


def _entry_matches(entry: dict, constraints: dict) -> bool:
    """Whether a single source entry meets all constraints.

    entry: source_index['sources'][i], with path / file_name / file_type / parent_dir
    constraints: see module docstring
    """
    path = entry.get("path", "") or ""
    file_name = entry.get("file_name", "") or ""
    file_type = (entry.get("file_type", "") or "").lower()
    parent_dir = entry.get("parent_dir", "") or ""

    dr = constraints.get("date_range")
    if dr is not None:
        try:
            lo, hi = int(dr[0]), int(dr[1])
        except (TypeError, ValueError, IndexError):
            return False
        years = _years_in_path(path) or _years_in_path(file_name)
        if not years or not any(lo <= y <= hi for y in years):
            return False

    idp = constraints.get("id_pattern")
    if idp:
        try:
            if not re.search(idp, file_name):
                return False
        except re.error:
            return False

    state = constraints.get("state")
    if state and state.lower() not in file_name.lower():
        return False

    ext = constraints.get("ext")
    if ext:
        norm = ext.lstrip(".").lower()
        if file_type and norm != file_type.lstrip(".").lower():
            if not path.lower().endswith("." + norm):
                return False

    pdir = constraints.get("parent_dir")
    if pdir and pdir.lower() not in parent_dir.lower():
        return False

    return True



_YEAR_IN_QUERY_RE = re.compile(r"\b((?:19|20)\d{2})\b")
# "between 2018 and 2020" / "from 2018 to 2020" / "2018-2020" / "2018 - 2020"
_YEAR_RANGE_RE = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:-|–|—|to|through|until|and)\s*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_EXT_TOKEN_RE = re.compile(
    r"(?:\.|^|\s)([a-z]{2,6})(?:\s+(?:file|format|data|extension)|s?\b|$)",
    re.IGNORECASE,
)
_KNOWN_DATA_EXTS = {
    "csv", "tsv", "parquet", "json", "jsonl", "xml", "html", "xlsx", "xls",
    "sp3", "rnx", "hdr", "cdf", "fits", "h5", "nc", "npz", "tle",
    "nwk", "fa", "fasta", "fastq", "gff", "bed", "sam", "bam",
    "txt", "log", "md", "tar", "gz", "zip", "pkl",
}
# At least 2 letters + at least 1 digit mixed, length >= 3.
_ID_PATTERN_RE = re.compile(r"\b([a-zA-Z]{2,}[_-]?\d+(?:[_-]\d+)?)\b")
# Generic text prefixes (top-10 / chapter-2 / figure-3 / section-4)
# blacklist to avoid false id_pattern extraction.
_ID_PATTERN_STOPPREFIXES = {
    "top", "tops", "fig", "figs", "figure", "figures", "table", "tables",
    "item", "items", "section", "sections", "chapter", "chapters",
    "vol", "volume", "issue", "no", "num", "number", "page", "pages",
    "row", "rows", "col", "cols", "column", "columns",
    "step", "steps", "rank", "ranks", "tier", "tiers",
    "h", "p", "q",
}

# Broad filters fall back to BM25 because they do little to narrow the search.
_SELECTIVITY_MAX = 0.5


def _extract_constraints_from_query(query: str) -> dict:
    """Extract structured constraints from NL query.

    Covers date range / id pattern / extension. Returns {} if nothing
    extracted (caller should fall back to BM25; doesn't raise).
    """
    out: dict = {}
    if not query:
        return out

    rm = _YEAR_RANGE_RE.search(query)
    if rm:
        lo, hi = int(rm.group(1)), int(rm.group(2))
        out["date_range"] = [min(lo, hi), max(lo, hi)]
    else:
        years = [int(m) for m in _YEAR_IN_QUERY_RE.findall(query)]
        if years:
            out["date_range"] = [min(years), max(years)]

    found_exts = set()
    for m in _EXT_TOKEN_RE.finditer(query):
        t = m.group(1).lower()
        if t in _KNOWN_DATA_EXTS:
            found_exts.add(t)
    # Only assign if there's exactly one (multi-ext would AND to 0 hits)
    if len(found_exts) == 1:
        out["ext"] = found_exts.pop()

    cand_ids: list[str] = []
    for m in _ID_PATTERN_RE.finditer(query):
        tok = m.group(1)
        if tok.isdigit():
            continue
        if tok.lower() in _KNOWN_DATA_EXTS:
            continue
        if not (any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok)):
            continue
        prefix = re.match(r"^([a-zA-Z]+)", tok).group(1).lower()
        if prefix in _ID_PATTERN_STOPPREFIXES:
            continue
        cand_ids.append(tok)
    # Single id extracted; multi-id skipped (AND would yield 0 hits)
    if len(cand_ids) == 1:
        out["id_pattern"] = re.escape(cand_ids[0])

    return out


def run_with_query(
    query: str,
    sources: list[dict],
    top_k: int,
    rejected: set[str],
) -> tuple[str, str]:
    """Main path: NL query -> auto-extract constraints -> filter sources (cost-model unified interface).

    Returns:
      (text, physical_kind); 0 hits / 0 constraint -> text="", caller falls back.
    """
    constraints = _extract_constraints_from_query(query or "")
    if not constraints:
        return "", PHYSICAL_STRUCTURED_FILENAME_FILTER
    return run(constraints, sources, top_k, rejected)


def run(
    constraints: dict,
    sources: list[dict],
    top_k: int,
    rejected: set[str],
) -> tuple[str, str]:
    """Run structured filter over the full source set.

    Returns:
      (text, physical_kind) — text in the same render format as bm25_rrf;
      physical_kind for trace instrumentation. 0 hits -> text="",
      caller decides fallback.
    """
    if not constraints or not sources:
        return "", PHYSICAL_STRUCTURED_FILENAME_FILTER

    matched: list[int] = []
    for i, entry in enumerate(sources):
        if entry.get("path") in rejected:
            continue
        if _entry_matches(entry, constraints):
            matched.append(i)

    if not matched:
        return "", PHYSICAL_STRUCTURED_FILENAME_FILTER

    eligible = sum(1 for s in sources if s.get("path") not in rejected)
    if eligible and len(matched) / eligible > _SELECTIVITY_MAX:
        return "", PHYSICAL_STRUCTURED_FILENAME_FILTER

    # Render: same format as _path_pattern_listing — first max(top_k, 10)
    # with full metadata, rest path-only. Caller _parse_discover_paths
    # regexes the "Path:" prefix.
    full_cap = max(top_k, 10)
    all_cap = 200
    results = matched[:all_cap]
    total = len(matched)
    truncated = total > all_cap

    constraint_summary = ", ".join(f"{k}={v}" for k, v in constraints.items())
    lines = [
        f"Found {len(results)} matching paths "
        f"(of {total} total{' — TRUNCATED, refine constraints' if truncated else ''}) "
        f"via structured_filename_filter [{constraint_summary}]:"
    ]
    for i, idx in enumerate(results, 1):
        entry = sources[idx]
        if i <= full_cap:
            cols_str = ", ".join((entry.get("columns") or [])[:10])
            if len(entry.get("columns") or []) > 10:
                cols_str += f", ... (+{len(entry['columns']) - 10} more)"
            lines.append(
                f"\n{i}. [{entry.get('file_name', '')}]"
                f"\n   Path: {entry['path']}"
                f"\n   Type: {entry.get('file_type', '')} | "
                f"Rows: {entry.get('n_rows', '?')} | Cols: {entry.get('n_cols', '?')}"
                f"\n   Columns: {cols_str}"
            )
            if entry.get("description"):
                lines.append(f"   Desc: {entry['description'][:120]}")
        else:
            lines.append(f"   Path: {entry['path']}")

    return "\n".join(lines), PHYSICAL_STRUCTURED_FILENAME_FILTER
