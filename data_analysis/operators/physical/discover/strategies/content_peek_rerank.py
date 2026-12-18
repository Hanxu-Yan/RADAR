"""Rerank BM25 candidates using file previews and source metadata.

Expand the candidate pool with matching partitions before ranking. Fall back
to BM25 if the model cannot produce a usable ranking."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from ..source_tools import _RRF_K, _score_field, _tokenize
from .._physical_kind import (
    PHYSICAL_BM25_RRF,
    PHYSICAL_CONTENT_PEEK_RERANK,
)

_PEEK_POOL = int(os.environ.get("RADAR_DISCOVER_PEEK_POOL", "30"))

# Expand a BM25 hit with sibling files of the same type and similar schema.
# Require schema Jaccard similarity >= threshold to identify a partition.
_PEEK_POOL_AFTER_EXPAND = int(os.environ.get("RADAR_DISCOVER_PEEK_POOL_EXPAND", "60"))
_PEEK_PARTITION_MIN = int(os.environ.get("RADAR_DISCOVER_PEEK_PARTITION_MIN", "4"))
_PEEK_PARTITION_JACCARD = float(os.environ.get("RADAR_DISCOVER_PEEK_PARTITION_JACCARD", "0.7"))

_PEEK_DESC_CHARS = 160
_PEEK_COLS_CAP = 10
_PEEK_TOPVALS_CAP = 5
_PEEK_TIMEOUT = 240
_PEEK_MAX_TOKENS = 8192

_PEEK_HEAD_LINES = int(os.environ.get("RADAR_DISCOVER_PEEK_HEAD_LINES", "5"))
_PEEK_HEAD_MAX_CHARS = int(os.environ.get("RADAR_DISCOVER_PEEK_HEAD_CHARS", "600"))
# Restrict file previews to the original BM25 hits to bound the reranking prompt.
_PEEK_HEAD_TOP_N = int(os.environ.get("RADAR_DISCOVER_PEEK_HEAD_TOP_N", "15"))
_PEEK_HEAD_TEXT_EXTS = {
    "csv", "tsv", "txt", "json", "jsonl", "xml", "html", "log", "md",
    "sp3", "rnx", "hdr", "nwk", "fa", "fasta", "fastq",
    "gff", "gff3", "bed", "sam", "tle",
}


_RERANK_SYSTEM = """\
You are a file-ranking assistant for a data-analysis agent. Given a natural-language
query and a list of N candidate files (each with path, columns, description,
sample values), rank the indices by RELEVANCE to the query.

Rules:
- Output ONLY a single JSON object: {"top_k_indices": [<0-based int>, <int>, ...]}
- Return AT MOST top_k indices, ordered most-relevant first.
- Indices MUST be 0-based and within [0, N-1].
- Skip clearly irrelevant files (you may return fewer than top_k).
- Stay within top_k — do NOT pad. Never invent a slot for a "maybe useful"
  denominator/lookup file just to be safe.
- BUT: if the query asks for a ratio / proportion / percentage / fraction
  / share / "out of" / "per X", AND the candidate pool already contains a
  file that plausibly holds the DENOMINATOR (overall totals, baseline counts,
  population-level metrics), do NOT skip it just because its filename or
  columns don't lexically match the numerator's filter terms — keep it
  inside the top_k. Same handling for cross-file joins (fact ↔ dim/lookup).
- No preamble, no markdown fence, no explanation.
"""


@dataclass
class _PeekLLMConfig:
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "_PeekLLMConfig":
        from .....runtime_settings import resolve_agent_endpoint, resolve_model
        key, base_url = resolve_agent_endpoint()
        return cls(
            api_key=key,
            base_url=base_url,
            model=resolve_model(os.environ.get(
                "DISCOVER_RERANK_MODEL",
                os.environ.get(
                    "AGENT_MODEL",
                    os.environ.get("EXPLORE_MODEL", "deepseek-v4-flash"),
                ),
            )),
        )


def _client(cfg: _PeekLLMConfig):
    from .....runtime_settings import get_openai_client
    return get_openai_client(cfg.api_key, cfg.base_url)


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_rerank_json(raw: str) -> list[int] | None:
    """Extract top_k_indices list from LLM output; return None on failure."""
    if not raw:
        return None
    raw = raw.strip()
    obj = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = _JSON_OBJ_RE.search(raw)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    if not isinstance(obj, dict):
        return None
    arr = obj.get("top_k_indices")
    if not isinstance(arr, list):
        return None
    out: list[int] = []
    for x in arr:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out or None


def _bm25_pool(
    query: str,
    source_index: dict,
    pool_size: int,
    rejected: set[str],
) -> list[int]:
    """Reuse BM25 score + RRF merge to run top-N coarse filter; returns source index list (rejected removed)."""
    sources = source_index.get("sources", [])
    fields = source_index.get("fields", {})
    if not sources or not fields:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    field_rankings: dict[str, list[tuple[int, float]]] = {}
    for fname, fdata in fields.items():
        field_rankings[fname] = _score_field(
            query_tokens, fdata["bags"], fdata["idf"], pool_size,
        )

    rrf_scores: dict[int, float] = {}
    for ranking in field_rankings.values():
        for rank, (idx, _score) in enumerate(ranking, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (_RRF_K + rank)

    candidates = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
    return [i for i in candidates if sources[i]["path"] not in rejected][:pool_size]


def _expand_with_siblings(
    bm25_pool: list[int],
    source_index: dict,
    max_total: int,
    rejected: set[str],
) -> list[int]:
    """Pool enrichment — pull the BM25 hit's fan-out partition siblings into the pool.

    Two-layer partition signal:
      1. Same parent_dir + same file_type file count >= _PEEK_PARTITION_MIN.
      2. Sibling's columns Jaccard vs BM25 hit's >= _PEEK_PARTITION_JACCARD
         (rejects misjudged generic CSV dirs; real partitions have
         internal schema consistency).
      - Binary / no-schema files (sp3/cdf etc, columns=[]) skip schema
        check and rely on dir+type alone.

    Keeps BM25 order first, siblings after (LLM sees BM25 hits first);
    total pool capped at _PEEK_POOL_AFTER_EXPAND.
    """
    sources = source_index.get("sources", [])
    if not sources or not bm25_pool:
        return bm25_pool

    # Index: (parent_dir, file_type) -> list[source_idx]
    group_map: dict[tuple[str, str], list[int]] = {}
    for i, s in enumerate(sources):
        if s.get("path") in rejected:
            continue
        key = (s.get("parent_dir") or "", s.get("file_type") or "")
        group_map.setdefault(key, []).append(i)

    expanded: list[int] = list(bm25_pool)
    seen: set[int] = set(bm25_pool)
    for i in bm25_pool:
        if len(expanded) >= max_total:
            break
        s = sources[i]
        key = (s.get("parent_dir") or "", s.get("file_type") or "")
        sibs = group_map.get(key, [])
        if len(sibs) < _PEEK_PARTITION_MIN:
            continue
        ref_cols = set(s.get("columns") or [])
        for sib in sibs:
            if sib in seen:
                continue
            sib_cols = set(sources[sib].get("columns") or [])
            # Gate 2: schema Jaccard (compared only if both have schema; binary defaults to pass)
            if ref_cols or sib_cols:
                union = ref_cols | sib_cols
                if union and len(ref_cols & sib_cols) / len(union) < _PEEK_PARTITION_JACCARD:
                    continue
            expanded.append(sib)
            seen.add(sib)
            if len(expanded) >= max_total:
                break
    return expanded


def _head_peek(rel_path: str, file_type: str, dataset_dir: str | None) -> str:
    """Read real content of the first few lines (for text types); binary / failure returns "".

    Args:
        rel_path:   source entry's path field (relative to dataset_dir)
        file_type:  extension w/o dot; see _PEEK_HEAD_TEXT_EXTS
        dataset_dir: used to build abs_path; None -> skip peek

    Returns:
        Head text (capped at _PEEK_HEAD_MAX_CHARS / _PEEK_HEAD_LINES);
        "" for binary / read failure / missing dataset_dir / empty file.
    """
    if not dataset_dir or not rel_path:
        return ""
    if (file_type or "").lower() not in _PEEK_HEAD_TEXT_EXTS:
        return ""
    abs_path = os.path.join(dataset_dir, rel_path)
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            lines: list[str] = []
            total = 0
            for i, line in enumerate(f):
                if i >= _PEEK_HEAD_LINES:
                    break
                line = line.rstrip("\n").rstrip("\r")
                if total + len(line) >= _PEEK_HEAD_MAX_CHARS:
                    lines.append(line[: max(0, _PEEK_HEAD_MAX_CHARS - total)] + "...")
                    break
                lines.append(line)
                total += len(line) + 1
            return "\n".join(lines)
    except (OSError, UnicodeError):
        return ""


def _render_candidate(
    idx: int, entry: dict,
    dataset_dir: str | None = None,
    enable_head: bool = True,
) -> str:
    """Compress one source entry into a compact description for LLM rerank.

    Args:
      enable_head: When False, skip head peek (for sibling-pulled candidates, saves prompt tokens).
    """
    cols = (entry.get("columns") or [])[:_PEEK_COLS_CAP]
    cols_str = ", ".join(cols)
    if len(entry.get("columns") or []) > _PEEK_COLS_CAP:
        cols_str += f" (+{len(entry['columns']) - _PEEK_COLS_CAP})"

    top_vals = (entry.get("top_values") or [])[:_PEEK_TOPVALS_CAP]
    vals_str = ", ".join(str(v) for v in top_vals) if top_vals else ""

    desc = (entry.get("description") or "").strip()
    if len(desc) > _PEEK_DESC_CHARS:
        desc = desc[:_PEEK_DESC_CHARS] + "..."

    parts = [
        f"[{idx}] path={entry.get('path', '')}",
        f"  type={entry.get('file_type', '')} rows={entry.get('n_rows', '?')}",
    ]
    if cols_str:
        parts.append(f"  cols={cols_str}")
    if vals_str:
        parts.append(f"  values={vals_str}")
    if desc:
        parts.append(f"  desc={desc}")

    if enable_head:
        head = _head_peek(
            entry.get("physical_path") or entry.get("path", ""), entry.get("file_type", ""), dataset_dir,
        )
        if head:
            indented = "\n".join("    " + ln for ln in head.split("\n"))
            parts.append(f"  HEAD (first {_PEEK_HEAD_LINES} lines):\n{indented}")
    return "\n".join(parts)


def _render_results(
    ordered_idx: list[int],
    sources: list[dict],
    top_k: int,
    query: str,
) -> str:
    """Render selected entries in the same format as _path_pattern_listing so _parse_discover_paths can pick them up."""
    chosen = ordered_idx[:top_k]
    if not chosen:
        return ""
    lines = [
        f"Found {len(chosen)} matching sources via content_peek_rerank "
        f"(BM25 pool={_PEEK_POOL} → LLM rerank → top {len(chosen)}):"
    ]
    for i, idx in enumerate(chosen, 1):
        entry = sources[idx]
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
        if entry.get("top_values"):
            lines.append(
                f"   Sample values: {', '.join(str(v) for v in entry['top_values'][:8])}"
            )
    return "\n".join(lines)


def run(
    query: str,
    source_index: dict,
    top_k: int,
    rejected: set[str],
    dataset_dir: str | None = None,
) -> tuple[str, str]:
    """Run BM25 top-N pool + 1 LLM rerank on NL query.

    Args:
      dataset_dir: data lake root, used to build abs_path for head peek.
        Use only metadata when the directory is unavailable.

    Returns:
      (text, physical_kind)
      - Success: (rendered top_k metadata, "content_peek_rerank")
      - LLM failure / empty pool: fallback to BM25 top_k,
        physical_kind = "bm25_rrf" (so caller knows it took the fallback path).
    """
    sources = source_index.get("sources", [])
    if not sources:
        return "No sources available in the data lake.", PHYSICAL_BM25_RRF

    bm25_hits = _bm25_pool(query, source_index, _PEEK_POOL, rejected)
    if not bm25_hits:
        return (
            f"No sources matched the query '{query}'. "
            f"Try different keywords (column names, topics, file names).",
            PHYSICAL_BM25_RRF,
        )

    pool = _expand_with_siblings(
        bm25_hits, source_index, _PEEK_POOL_AFTER_EXPAND, rejected,
    )
    bm25_set = set(bm25_hits)

    if len(pool) <= top_k:
        return _render_results(pool, sources, top_k, query), PHYSICAL_BM25_RRF

    candidates_blob = "\n\n".join(
        _render_candidate(
            local_i, sources[idx],
            dataset_dir=dataset_dir,
            enable_head=(idx in bm25_set and local_i < _PEEK_HEAD_TOP_N),
        )
        for local_i, idx in enumerate(pool)
    )
    user_msg = (
        f"Query: {query}\n\n"
        f"Candidate files (N={len(pool)}, return AT MOST top {top_k}):\n\n"
        f"{candidates_blob}\n\n"
        f"Return JSON: {{\"top_k_indices\": [<0-based local index>, ...]}}"
    )

    cfg = _PeekLLMConfig.from_env()
    client = _client(cfg)
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=cfg.model, temperature=0.0,
            messages=[
                {"role": "system", "content": _RERANK_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=_PEEK_MAX_TOKENS, timeout=_PEEK_TIMEOUT,
        )
    except Exception:
        return _render_results(pool, sources, top_k, query), PHYSICAL_BM25_RRF

    raw = (resp.choices[0].message.content or "").strip()
    local_order = _parse_rerank_json(raw)
    if not local_order:
        return _render_results(pool, sources, top_k, query), PHYSICAL_BM25_RRF

    n_pool = len(pool)
    mapped: list[int] = []
    seen: set[int] = set()
    for li in local_order:
        if 0 <= li < n_pool and li not in seen:
            mapped.append(pool[li])
            seen.add(li)
        if len(mapped) >= top_k:
            break

    if not mapped:
        return _render_results(pool, sources, top_k, query), PHYSICAL_BM25_RRF

    _ = time.time() - t0
    return _render_results(mapped, sources, top_k, query), PHYSICAL_CONTENT_PEEK_RERANK
