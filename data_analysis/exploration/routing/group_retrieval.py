
from __future__ import annotations

import math
from collections import Counter, defaultdict

from ...operators.physical.discover.source_tools import (
    _extract_year_ranges,
    _query_year_tokens,
    _tokenize,
    _tokenize_terms,
)


DEFAULT_RRF_K = 60
DEFAULT_POOL_SIZE = 50


BM25_K1 = 1.2
BM25_B = 0.75


def _build_bm25_field(texts: list[str]) -> dict:
    term_frequencies = [Counter(_tokenize_terms(text)) for text in texts]
    lengths = [sum(frequencies.values()) for frequencies in term_frequencies]
    document_count = len(term_frequencies)
    document_frequency: Counter[str] = Counter()
    for frequencies in term_frequencies:
        document_frequency.update(frequencies.keys())
    idf = {
        term: math.log(
            1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)
        )
        for term, frequency in document_frequency.items()
    }
    return {
        "term_frequencies": term_frequencies,
        "lengths": lengths,
        "avg_length": sum(lengths) / document_count if document_count else 0.0,
        "idf": idf,
    }


def _score_bm25_field(
    query_tokens: set[str],
    field: dict,
    pool_size: int,
) -> list[tuple[int, float]]:
    avg_length = field["avg_length"] or 1.0
    scored: list[tuple[int, float]] = []
    for index, frequencies in enumerate(field["term_frequencies"]):
        length = field["lengths"][index]
        norm = BM25_K1 * (1.0 - BM25_B + BM25_B * length / avg_length)
        score = sum(
            field["idf"].get(term, 0.0)
            * frequency * (BM25_K1 + 1.0) / (frequency + norm)
            for term in query_tokens
            if (frequency := frequencies.get(term, 0))
        )
        if score:
            scored.append((index, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))[:pool_size]


def _record_field_texts(source) -> tuple[dict[str, str], list[str], list[str]]:
    column_names = [column.name for column in source.columns or []]
    top_values = [
        str(value)
        for column in source.columns or []
        for value in (column.top_values or [])[:5]
    ]
    description = source.retrieval_text or source.description
    return {
        "path_name": f"{source.parent_dir} {source.file_name}",
        "columns": " ".join(column_names + top_values[:6]),
        "description": description,
    }, column_names, top_values


def build_record_index(records) -> dict:
    sources: list[dict] = []
    field_texts = {"path_name": [], "columns": [], "description": []}
    for source in records:
        texts, column_names, top_values = _record_field_texts(source)
        sources.append({
            "path": source.file_path,
            "file_name": source.file_name,
            "file_type": source.file_type,
            "description": texts["description"],
            "columns": column_names,
            "top_values": top_values[:15],
            "n_rows": source.n_rows,
            "n_cols": source.n_cols,
            "parent_dir": source.parent_dir,
            "year_ranges": _extract_year_ranges(source),
        })
        for name, text in texts.items():
            field_texts[name].append(text)
    return {
        "sources": sources,
        "fields": {
            name: _build_bm25_field(texts)
            for name, texts in field_texts.items()
        },
    }


def build_group_index(groups, sources_for_groups) -> dict:
    """Aggregate manifest and Source Card records into a group index."""
    source_lookup = {source.file_path: source for source in sources_for_groups}
    sources: list[dict] = []
    field_texts = {
        "path_name": [],
        "columns": [],
        "description": [],
    }

    for group in groups:
        members = [
            source_lookup[path]
            for path in group.file_list
            if path in source_lookup
        ]
        member_texts: list[dict[str, str]] = []
        year_ranges: list[tuple[int, int]] = []
        for member in members:
            texts, _, _ = _record_field_texts(member)
            member_texts.append(texts)
            year_ranges.extend(_extract_year_ranges(member))

        sources.append({
            "group_id": group.group_id,
            "label": group.label,
            "summary": group.summary,
            "n_files": group.n_files,
            "file_list": list(group.file_list),
            "top_columns": list(group.top_columns),
            "year_ranges": year_ranges,
        })
        for name in field_texts:
            field_texts[name].append(" ".join(text[name] for text in member_texts))

    return {
        "sources": sources,
        "fields": {
            name: _build_bm25_field(texts)
            for name, texts in field_texts.items()
        },
    }


def _filter_year_mismatches(query_tokens: set[str], ranking: list, sources: list) -> list:
    """Reuse the existing file-retrieval semantics for year-range filtering."""
    query_years = _query_year_tokens(query_tokens)
    if not query_years:
        return ranking
    kept = []
    for idx, score in ranking:
        ranges = sources[idx].get("year_ranges") or []
        if not ranges or any(
            lower <= year <= upper
            for lower, upper in ranges
            for year in query_years
        ):
            kept.append((idx, score))
    return kept or ranking


def _group_field_ranking(
    query: str,
    group_index: dict,
    field_name: str,
    pool_size: int,
) -> list[dict]:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []
    field = group_index["fields"][field_name]
    ranking = _score_bm25_field(query_tokens, field, pool_size)
    ranking = _filter_year_mismatches(
        query_tokens, ranking, group_index["sources"],
    )
    return [
        {
            "group_id": group_index["sources"][idx]["group_id"],
            "member_path": None,
        }
        for idx, _score in ranking[:pool_size]
    ]


def _file_field_ranking_lifted(
    query: str,
    file_index: dict,
    path_to_group: dict[str, str],
    field_name: str,
    pool_size: int,
) -> list[dict]:
    """Retrieve file cards and lift each result to its parent group using the highest-ranked member."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []
    field = file_index["fields"][field_name]
    ranking = _score_bm25_field(query_tokens, field, len(file_index["sources"]))
    ranking = _filter_year_mismatches(
        query_tokens, ranking, file_index["sources"],
    )

    lifted: list[dict] = []
    seen_groups: set[str] = set()
    for idx, _score in ranking:
        path = file_index["sources"][idx]["path"]
        group_id = path_to_group.get(path)
        if not group_id or group_id in seen_groups:
            continue
        seen_groups.add(group_id)
        lifted.append({
            "group_id": group_id,
            "member_path": path,
        })
        if len(lifted) >= pool_size:
            break
    return lifted


def build_atomic_rankings(
    query: str,
    needs: list[str],
    group_index: dict,
    file_index: dict,
    path_to_group: dict[str, str],
    pool_size: int = DEFAULT_POOL_SIZE,
) -> list[dict]:
    """Build atomic rankings for query/need by group/file by field."""
    views: list[tuple[str, str]] = [("query", query)]
    seen_texts = {" ".join(query.lower().split())}
    for index, text in enumerate(needs):
        normalized = " ".join(text.lower().split())
        if not normalized or normalized in seen_texts:
            continue
        seen_texts.add(normalized)
        views.append((f"need_{index}", f"{query}\n{text}"))

    rankings: list[dict] = []
    for view_name, view_text in views:
        for field_name in ("path_name", "columns", "description"):
            group_ranking = _group_field_ranking(
                view_text, group_index, field_name, pool_size,
            )
            if group_ranking:
                rankings.append({
                    "view": view_name,
                    "query": view_text,
                    "channel": "group",
                    "field": field_name,
                    "ranking": group_ranking,
                })

            file_ranking = _file_field_ranking_lifted(
                view_text,
                file_index,
                path_to_group,
                field_name,
                pool_size,
            )
            if file_ranking:
                rankings.append({
                    "view": view_name,
                    "query": view_text,
                    "channel": "file_lift",
                    "field": field_name,
                    "ranking": file_ranking,
                })
    return rankings


def rrf_fuse(rankings: list[dict], rrf_k: int = DEFAULT_RRF_K) -> list[dict]:
    """Fuse arbitrary atomic rankings into one group-candidate ranking."""
    scores: dict[str, float] = defaultdict(float)
    provenance: dict[str, list[dict]] = defaultdict(list)

    for ranking_info in rankings:
        for rank, item in enumerate(ranking_info["ranking"], 1):
            group_id = item["group_id"]
            scores[group_id] += 1.0 / (rrf_k + rank)
            provenance[group_id].append({
                "view": ranking_info["view"],
                "channel": ranking_info["channel"],
                "field": ranking_info["field"],
                "rank": rank,
                "member_path": item.get("member_path"),
            })

    ordered = sorted(scores, key=lambda group_id: (-scores[group_id], group_id))
    candidates: list[dict] = []
    for rank, group_id in enumerate(ordered, 1):
        hits = sorted(
            provenance[group_id],
            key=lambda hit: (
                hit["rank"], hit["view"], hit["channel"], hit["field"],
            ),
        )
        matched_members = list(dict.fromkeys(
            hit["member_path"]
            for hit in hits
            if hit.get("member_path")
        ))
        candidates.append({
            "rank": rank,
            "group_id": group_id,
            "rrf_score": scores[group_id],
            "n_rank_hits": len(hits),
            "matched_members": matched_members[:5],
            "provenance": hits,
        })
    return candidates


def fuse_by_view(rankings: list[dict], rrf_k: int) -> dict[str, list[dict]]:
    """Apply RRF only within one query/need view so distinct needs do not accumulate into each other."""
    rankings_by_view: dict[str, list[dict]] = defaultdict(list)
    for ranking in rankings:
        rankings_by_view[ranking["view"]].append(ranking)
    return {
        view: rrf_fuse(view_rankings, rrf_k=rrf_k)
        for view, view_rankings in rankings_by_view.items()
    }


def coverage_preserving_union(per_view: dict[str, list[dict]]) -> list[dict]:
    """Round-robin candidates from each need and use the full-query ranking to fill coverage."""
    view_order = [view for view in per_view if view != "query"]
    if "query" in per_view:
        view_order.append("query")
    if not view_order:
        return []

    candidates: list[dict] = []
    candidate_by_group: dict[str, dict] = {}
    max_depth = max(len(per_view[view]) for view in view_order)
    for depth in range(max_depth):
        for view in view_order:
            ranking = per_view[view]
            if depth >= len(ranking):
                continue
            source = ranking[depth]
            group_id = source["group_id"]
            selected_by = {
                "view": view,
                "view_rank": depth + 1,
                "view_rrf_score": source["rrf_score"],
            }
            existing = candidate_by_group.get(group_id)
            if existing is not None:
                existing["selected_by"].append(selected_by)
                existing["matched_members"] = list(dict.fromkeys([
                    *existing["matched_members"],
                    *source["matched_members"],
                ]))[:5]
                existing["provenance"].extend(source["provenance"])
                existing["n_rank_hits"] += source["n_rank_hits"]
                continue

            candidate = {
                "rank": len(candidates) + 1,
                "group_id": group_id,
                "selection_depth": depth + 1,
                "selected_by": [selected_by],
                "n_rank_hits": source["n_rank_hits"],
                "matched_members": list(source["matched_members"]),
                "provenance": list(source["provenance"]),
            }
            candidate_by_group[group_id] = candidate
            candidates.append(candidate)
    return candidates




def _coverage_fuse(rankings: list[dict], rrf_k: int) -> list[dict]:
    return coverage_preserving_union(fuse_by_view(rankings, rrf_k))


def retrieve_group_candidates(
    query: str,
    needs: list[str],
    groups,
    catalog,
    *,
    pool_size: int = DEFAULT_POOL_SIZE,
    rrf_k: int = DEFAULT_RRF_K,
) -> dict:
    """Run local retrieval and return the production fusion views."""
    physical_to_group = {
        path: group.group_id
        for group in groups
        for path in group.file_list
    }
    path_to_group = {
        unit.file_path: physical_to_group[unit.physical_path]
        for unit in catalog.units
        if unit.physical_path in physical_to_group
    }
    group_index = build_group_index(groups, catalog.files)
    file_index = build_record_index(catalog.units)
    rankings = build_atomic_rankings(
        query,
        needs,
        group_index,
        file_index,
        path_to_group,
        pool_size=pool_size,
    )
    group_rankings = [item for item in rankings if item["channel"] == "group"]
    file_rankings = [
        item for item in rankings if item["channel"] == "file_lift"
    ]
    return {
        "n_groups": len(groups),
        "n_files": len(catalog.files),
        "n_atomic_rankings": len(rankings),
        "variants": {
            "coverage_union": _coverage_fuse(rankings, rrf_k),
            "group_only": _coverage_fuse(group_rankings, rrf_k),
            "file_lift_only": _coverage_fuse(file_rankings, rrf_k),
        },
    }
