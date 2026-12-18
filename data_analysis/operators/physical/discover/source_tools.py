"""Index source metadata and rank candidates with BM25 and reciprocal rank fusion."""

from __future__ import annotations

import fnmatch
import math
import re
from collections import Counter
from typing import Any



_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "from", "were", "was", "what",
    "which", "when", "where", "does", "there", "exist", "have", "has",
    "had", "into", "than", "then", "them", "they", "their", "this",
    "those", "these", "least", "most", "more", "less", "over", "under",
    "between", "how", "many", "much", "each", "every", "about", "some",
    "any", "all", "not", "are", "can", "will", "should", "would",
})


_DATE_STAMP_RE = re.compile(r'(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)')

_MONTH_NAMES_FULL = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}
_MONTH_NAMES_ABBR = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    # "may" full name == abbr; lives in the full-name dict above
}
_MONTH_LOOKUP = {**_MONTH_NAMES_FULL, **_MONTH_NAMES_ABBR}
_MONTH_PATTERN = "|".join(sorted(_MONTH_LOOKUP.keys(), key=len, reverse=True))

# YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD
_DATE_DASHED_RE = re.compile(
    r'(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)'
)
# Month name, day and year, with an optional ordinal suffix.
_DATE_NL_DAY_RE = re.compile(
    rf'(?<!\w)({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})(?!\d)',
    re.IGNORECASE,
)
_DATE_NL_MONTH_RE = re.compile(
    rf'(?<!\w)({_MONTH_PATTERN})\s+(\d{{4}})(?!\d)',
    re.IGNORECASE,
)


def _tokenize_terms(text: str) -> list[str]:
    """Return a normalized token sequence while preserving term frequency.

    YYYYMMDD also expands to YYYY / YYYYMM / YYYYMMDD so a query for "2020"
    can match filenames such as `..._20200115_...`. Without this expansion,
    BM25 would compare `'2020' != '20200115'`; the date information would
    remain locked inside the digit string, and files from different years
    would tie under RRF.

    Dashed and natural-language dates (`2020-01-15`, `January 15 2020`,
    `January 2020`) also expand into `YYYYMMDD` and `YYYYMM` numeric
    tokens for cross-format matches against `_YYYYMMDD_` filename segments.
    Natural language to numeric conversion only adds subtokens and preserves
    the original text.
    """
    text = text.lower()

    def _nl_day_sub(m: "re.Match") -> str:
        mo = _MONTH_LOOKUP.get(m.group(1).lower())
        if mo is None:
            return m.group(0)
        day = int(m.group(2))
        year = m.group(3)
        return f"{m.group(0)} {year}{mo:02d} {year}{mo:02d}{day:02d}"

    def _nl_month_sub(m: "re.Match") -> str:
        mo = _MONTH_LOOKUP.get(m.group(1).lower())
        if mo is None:
            return m.group(0)
        year = m.group(2)
        return f"{m.group(0)} {year}{mo:02d}"

    def _dashed_sub(m: "re.Match") -> str:
        year, mo, day = m.group(1), int(m.group(2)), int(m.group(3))
        return f"{m.group(0)} {year}{mo:02d} {year}{mo:02d}{day:02d}"

    text = _DATE_NL_DAY_RE.sub(_nl_day_sub, text)
    text = _DATE_NL_MONTH_RE.sub(_nl_month_sub, text)
    text = _DATE_DASHED_RE.sub(_dashed_sub, text)
    text = _DATE_STAMP_RE.sub(r'\1 \1\2 \1\2\3', text)
    tokens = re.findall(r'[a-zA-Z0-9]+', text)
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _tokenize(text: str) -> set[str]:
    return set(_tokenize_terms(text))



_YEAR_RANGE_LO = 1900
_YEAR_RANGE_HI = 2100


def _extract_year_ranges(source_summary: Any) -> list[tuple[int, int]]:
    """Return numeric column ranges contained in [1900, 2100]."""
    out: list[tuple[int, int]] = []
    for c in (source_summary.columns or []):
        if c.dtype not in ("INTEGER", "BIGINT", "SMALLINT", "DOUBLE"):
            continue
        try:
            lo = float(c.min_val)
            hi = float(c.max_val)
        except (TypeError, ValueError):
            continue
        if _YEAR_RANGE_LO <= lo <= hi <= _YEAR_RANGE_HI and lo.is_integer() and hi.is_integer():
            out.append((int(lo), int(hi)))
    return out


def _query_year_tokens(query_tokens: set[str]) -> set[int]:
    """Pick out 4-digit year tokens from a tokenized query (post-tokenize)."""
    out: set[int] = set()
    for t in query_tokens:
        if len(t) == 4 and t.isdigit():
            y = int(t)
            if _YEAR_RANGE_LO <= y <= _YEAR_RANGE_HI:
                out.add(y)
    return out



def _build_field_idf(bags: list[set[str]]) -> dict[str, float]:
    """Compute BM25 IDF for a list of token bags (one per source)."""
    N = len(bags)
    if N == 0:
        return {}
    df: Counter[str] = Counter()
    for bag in bags:
        for token in bag:
            df[token] += 1
    idf: dict[str, float] = {}
    for token, freq in df.items():
        idf[token] = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)
    return idf


def build_source_index(summaries: list) -> dict:
    """Build a fielded BM25 index from source records.

    Returns:
      {
        "sources": list of per-source dicts,
        "fields": {
            "path_name":    {"bags": [...], "idf": {...}},
            "columns":      {"bags": [...], "idf": {...}},
            "description":  {"bags": [...], "idf": {...}},
        }
      }

    Each field maintains its own token bags and IDF so that scoring per field
    is independent and can be merged via RRF.

    """
    sources: list[dict] = []
    path_name_bags: list[set[str]] = []
    columns_bags: list[set[str]] = []
    description_bags: list[set[str]] = []

    for s in summaries:
        description = getattr(s, "retrieval_text", "") or s.description or ""
        col_names = [c.name for c in (s.columns or [])]
        top_vals: list[str] = []
        for c in (s.columns or []):
            if c.top_values:
                top_vals.extend(c.top_values[:5])

        sources.append({
            "path": s.file_path,
            "physical_path": getattr(s, "physical_path", s.file_path),
            "unit_id": getattr(s, "unit_id", ""),
            "kind": getattr(s, "kind", ""),
            "locator": dict(getattr(s, "locator", {}) or {}),
            "parsing_hints": list(getattr(s, "parsing_hints", []) or []),
            "file_name": s.file_name,
            "file_type": s.file_type,
            "description": description,
            "columns": col_names,
            "top_values": top_vals[:15],
            "n_rows": s.n_rows,
            "n_cols": s.n_cols,
            "parent_dir": s.parent_dir,
            "year_ranges": _extract_year_ranges(s),
        })

        path_name_bags.append(_tokenize(f"{s.parent_dir} {s.file_name}"))
        columns_bags.append(_tokenize(" ".join(col_names + top_vals[:6])))
        description_bags.append(_tokenize(description))

    return {
        "sources": sources,
        "fields": {
            "path_name": {
                "bags": path_name_bags,
                "idf": _build_field_idf(path_name_bags),
            },
            "columns": {
                "bags": columns_bags,
                "idf": _build_field_idf(columns_bags),
            },
            "description": {
                "bags": description_bags,
                "idf": _build_field_idf(description_bags),
            },
        },
    }



_RRF_K = 60


def _score_field(
    query_tokens: set[str],
    bags: list[set[str]],
    idf: dict[str, float],
    pool_size: int,
) -> list[tuple[int, float]]:
    """Score sources against one field. Return top pool_size (index, score) pairs."""
    scored: list[tuple[float, int]] = []
    for idx, bag in enumerate(bags):
        overlap = query_tokens & bag
        if overlap:
            score = sum(idf.get(t, 0.0) for t in overlap)
            scored.append((score, idx))
    scored.sort(reverse=True)
    return [(idx, score) for score, idx in scored[:pool_size]]


def _strip_path_token(token: str) -> str:
    return token.strip(" \t\r\n,;:()\"'")


def _is_trailing_question_punctuation(token: str) -> bool:
    """A lone final '?' is usually English punctuation, not a glob."""
    return token.endswith("?") and token.count("?") == 1


def _looks_like_path_pattern(query: str) -> bool:
    """Detect whether the query is a path glob / literal rather than an NL keyword string.

    Purpose: for listing-style requests (list all SP3 files under a dir),
    pure BM25 can't handle glob. When classified as path-pattern, go
    through the fnmatch fast-path; on miss, fall back to BM25 (no side
    effect).

    Criterion (either):
      1. Contains glob metachars * / [.
      2. Contains ? inside a file/path-shaped token. A trailing sentence
         question mark is ignored.
      3. At least one token contains / and is >= 4 chars (avoid extremely
         short abbreviation false positives).
    """
    if not query:
        return False
    if any(c in query for c in "*["):
        return True
    for raw_tok in query.split():
        tok = _strip_path_token(raw_tok)
        if "/" in tok and len(tok) >= 4:
            return True
        if "?" in tok and not _is_trailing_question_punctuation(tok):
            if "/" in tok or "." in tok:
                return True
    return False


def _normalize_path_pattern(pattern: str) -> str:
    # fnmatch's `*` already crosses `/`, so collapsing `**` preserves the
    # intended shell-style recursive match well enough for data-lake paths.
    return (pattern.replace("/**/", "/").replace("/**", "/")
            .replace("**/", "/").replace("**", "*"))


def _recursive_path_pattern_variants(pattern: str) -> list[str]:
    """Expand ``**/`` as zero directories or one-or-more directories."""
    marker = "**/"
    position = pattern.find(marker)
    if position < 0:
        return [pattern]
    prefix = pattern[:position]
    suffix = pattern[position + len(marker):]
    return [
        *_recursive_path_pattern_variants(prefix + suffix),
        *_recursive_path_pattern_variants(prefix + "*/" + suffix),
    ]


def _squash_spaces(text: str) -> str:
    """Remove whitespace when comparing path spellings."""
    return re.sub(r"\s+", "", text or "")


def _path_pattern_candidates(query: str) -> list[str]:
    """Try the whole query before individual patterns to preserve spaces in paths."""
    raw = _strip_path_token(query)
    candidates: list[str] = []
    if raw and ("/" in raw or any(c in raw for c in "*[")):
        candidates.append(raw)

    for piece in query.split():
        tok = _strip_path_token(piece)
        if not tok:
            continue
        has_glob = "*" in tok or "[" in tok
        has_question_glob = "?" in tok and not _is_trailing_question_punctuation(tok)
        has_path = "/" in tok and len(tok) >= 4
        if not (has_glob or has_question_glob or has_path):
            continue
        # If the full query is a spaced path, skip broad directory-prefix
        # fragments like ".../State"; keep filename/glob-shaped fragments.
        if "/" in raw and "/" in tok and not (has_glob or has_question_glob):
            if "." not in tok.rsplit("/", 1)[-1]:
                continue
        candidates.append(tok)

    out: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        for raw_variant in (cand, _squash_spaces(cand)):
            for variant in _recursive_path_pattern_variants(raw_variant):
                normalized = _normalize_path_pattern(variant.strip())
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    out.append(normalized)
    return out


def _path_matches_pattern(path: str, pattern: str) -> bool:
    pat = "*" + pattern.strip("*") + "*"
    if fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(path.lower(), pat.lower()):
        return True
    return fnmatch.fnmatch(_squash_spaces(path).lower(), _squash_spaces(pat).lower())


def _path_pattern_listing(
    query: str,
    sources: list,
    top_k: int,
    rejected: set[str],
) -> str:
    """For each path/glob pattern in query, fnmatch over the union of sources['path'].

    Unlike the BM25 path, path-pattern listing is essentially `ls` — the
    user has already specified the pattern precisely, so the return
    should be as exhaustive as possible (otherwise the agent must
    repeatedly raise top_k and re-Discover).
    Design:
      - hits <= FULL_METADATA_CAP (10) -> each entry with full metadata (rows/cols/desc)
      - FULL_METADATA_CAP < hits <= ALL_PATHS_CAP (200) -> first N with
        metadata, rest as path-only line (saves tokens; agent grabs full
        path list for UnionScan)
      - hits > ALL_PATHS_CAP -> truncated to ALL_PATHS_CAP with "refine" hint

    Returns "" -> 0 hits; run_search_sources_with_kind falls back to BM25.
    """
    patterns = _path_pattern_candidates(query)
    if not patterns:
        return ""

    # A partial glob can match anywhere in the stored path.
    matched: dict[int, list[str]] = {}
    for idx, entry in enumerate(sources):
        path = entry.get("path", "") or ""
        for pattern in patterns:
            if _path_matches_pattern(path, pattern):
                matched.setdefault(idx, []).append(pattern)
                break

    candidates = [idx for idx in matched if sources[idx].get("path") not in rejected]
    if not candidates:
        return ""

    total = len(candidates)
    full_metadata_cap = max(top_k, 10)
    all_paths_cap = 200

    results = candidates[:all_paths_cap]
    truncated = total > all_paths_cap

    lines = [
        f"Found {len(results)} matching paths "
        f"(of {total} total{' — TRUNCATED, refine pattern' if truncated else ''}) "
        f"via path-pattern listing:"
    ]
    for i, idx in enumerate(results, 1):
        entry = sources[idx]
        if i <= full_metadata_cap:
            cols_str = ", ".join(entry["columns"][:10])
            if len(entry["columns"]) > 10:
                cols_str += f", ... (+{len(entry['columns']) - 10} more)"
            lines.append(
                f"\n{i}. [{entry['file_name']}]"
                f"\n   Path: {entry['path']}"
                f"\n   Type: {entry['file_type']} | Rows: {entry['n_rows']} | Cols: {entry['n_cols']}"
                f"\n   Columns: {cols_str}"
                f"\n   Matched pattern: {', '.join(matched[idx][:3])}"
            )
            if entry.get("description"):
                lines.append(f"   Desc: {entry['description'][:120]}")
        else:
            # The Discover parser expects each path on a line beginning with "Path:".
            lines.append(f"   Path: {entry['path']}")
    return "\n".join(lines)


def run_search_sources_with_kind(
    query: str,
    source_index: dict,
    top_k: int = 8,
    rejected: set[str] | None = None,
) -> tuple[str, str]:
    """Return rendered text together with the selected physical implementation.

    Lets trace.physical_kind distinguish whether the path was
    path_glob_fastpath or bm25_rrf.

    physical_kind in { "path_glob_fastpath", "bm25_rrf" } — does not
    cover dispatcher-level alt impls (those are selected upstream and
    don't reach here).
    """
    from ._physical_kind import PHYSICAL_BM25_RRF, PHYSICAL_PATH_GLOB_FASTPATH

    sources = source_index.get("sources", [])
    fields = source_index.get("fields", {})
    rejected = rejected or set()

    if not sources:
        return "No sources available in the data lake.", PHYSICAL_BM25_RRF
    if not query or not query.strip():
        return "Please provide a search query describing what data you need.", PHYSICAL_BM25_RRF

    if _looks_like_path_pattern(query):
        listing = _path_pattern_listing(query, sources, top_k, rejected)
        if listing:
            return listing, PHYSICAL_PATH_GLOB_FASTPATH

    text = _run_bm25_rrf_impl(query, sources, fields, top_k, rejected)
    return text, PHYSICAL_BM25_RRF



def _run_bm25_rrf_impl(
    query: str,
    sources: list,
    fields: dict,
    top_k: int,
    rejected: set[str],
) -> str:
    """3-field BM25 + RRF + year-filter body. Called by
    run_search_sources_with_kind after confirming non-path-pattern
    (init checks / path fast-path already handled upstream)."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return "Could not parse any search terms from the query."

    # Rank a deeper unit pool before collapsing workbook sheets and other
    # logical units to one physical file.
    pool_size = top_k * 9

    field_rankings: dict[str, list[tuple[int, float]]] = {}
    for fname, fdata in fields.items():
        field_rankings[fname] = _score_field(
            query_tokens, fdata["bags"], fdata["idf"], pool_size,
        )

    rrf_scores: dict[int, float] = {}
    fields_hit: dict[int, list[str]] = {}
    matched_tokens: dict[int, set[str]] = {}

    for fname, ranking in field_rankings.items():
        bags = fields[fname]["bags"]
        for rank, (idx, _score) in enumerate(ranking, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (_RRF_K + rank)
            fields_hit.setdefault(idx, []).append(fname)
            overlap = query_tokens & bags[idx]
            matched_tokens.setdefault(idx, set()).update(overlap)

    if not rrf_scores:
        return f"No sources matched the query '{query}'. Try different keywords (column names, topics, file names)."

    q_years = _query_year_tokens(query_tokens)
    if q_years:
        kept_after_year: dict[int, float] = {}
        for idx, score in rrf_scores.items():
            ranges = sources[idx].get("year_ranges") or []
            if not ranges:
                kept_after_year[idx] = score
                continue
            if any(lo <= y <= hi for (lo, hi) in ranges for y in q_years):
                kept_after_year[idx] = score
        if kept_after_year:
            rrf_scores = kept_after_year

    candidates = sorted(
        rrf_scores.keys(),
        key=lambda idx: (len(fields_hit.get(idx, [])), rrf_scores[idx]),
        reverse=True,
    )
    rejected_physical = {
        str(path).split("#", 1)[0] for path in rejected
    }
    unique_candidates: list[int] = []
    seen_physical: set[str] = set()
    for idx in candidates:
        entry = sources[idx]
        physical_path = str(
            entry.get("physical_path") or entry["path"]
        ).split("#", 1)[0]
        if (
            physical_path in rejected_physical
            or physical_path in seen_physical
        ):
            continue
        seen_physical.add(physical_path)
        unique_candidates.append(idx)

    results = unique_candidates[:top_k]
    total_matched = len(unique_candidates)

    lines = [f"Found {min(total_matched, top_k)} matching sources (of {total_matched} total):"]
    for i, idx in enumerate(results, 1):
        entry = sources[idx]
        physical_path = str(
            entry.get("physical_path") or entry["path"]
        ).split("#", 1)[0]
        fhit = fields_hit.get(idx, [])
        matched = matched_tokens.get(idx, set())

        cols_str = ", ".join(entry["columns"][:10])
        if len(entry["columns"]) > 10:
            cols_str += f", ... (+{len(entry['columns']) - 10} more)"
        matched_str = ", ".join(sorted(matched)[:8])

        lines.append(
            f"\n{i}. [{entry['file_name']}]"
            f"\n   Path: {physical_path}"
            f"\n   Matched fields: {', '.join(fhit)}"
            f"\n   Type: {entry['file_type']} | Rows: {entry['n_rows']} | Cols: {entry['n_cols']}"
            f"\n   Columns: {cols_str}"
        )
        if entry["description"]:
            lines.append(f"   Desc: {entry['description'][:120]}")
        if entry["top_values"]:
            lines.append(f"   Sample values: {', '.join(str(v) for v in entry['top_values'][:8])}")
        lines.append(f"   Matched terms: {matched_str}")

    return "\n".join(lines)
