
from __future__ import annotations

import json
import os
import re
import time

from ...config import LLMConfig
from ...operators.physical.discover.source_tools import _tokenize
from ...utils import robust_json_loads
from .._chat import TokenTally, explore_chat
from .group_retrieval import (
    DEFAULT_POOL_SIZE,
    _build_bm25_field,
    _score_bm25_field,
    retrieve_group_candidates,
)


DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_K_POOL = 20
DEFAULT_INITIAL_SELECTION_LIMIT = 4
DEFAULT_B_CAPS = (2, 4, 6, 8)

_SELECTOR_SYSTEM = """You select source groups needed to answer a data-analysis query.

1. Use the complete query as context. Treat each need as information that
   requires source evidence; do not resolve a need by assumption.
2. A group represents all of its listed member files. Select the group once when
   any part of that family is needed.
3. Select a minimal sufficient set. Together, the selected groups should provide
   evidence for all needs. A group satisfies a need only when its evidence
   supports that need; do not infer a missing rule or definition from related
   columns or values. Do not omit a required group merely to reduce the count,
   and do not add a group based only on topical similarity. Do not fill the
   maximum. Order selected IDs from most essential to least essential.
4. Use only IDs present in candidate_groups, and copy each group_id exactly.

Return exactly one JSON object:
{"group_ids": ["group_id_1", "group_id_2"]}
"""

def _compact(text: str, limit: int) -> str:
    normalized = " ".join((text or "").split())
    return normalized if len(normalized) <= limit else normalized[:limit - 3] + "..."


def _explicitly_named_group_ids(query: str, groups) -> list[str]:
    """Return groups containing real files explicitly named in full by the query."""

    selected: list[str] = []
    for group in groups:
        for path in group.file_list:
            basename = os.path.basename(path.split("#", 1)[0])
            if not basename:
                continue
            # Identifier characters cannot border the filename; otherwise
            # result.csv could incorrectly match cleaned_result.csv.
            pattern = rf"(?<!\w){re.escape(basename)}(?!\w)"
            if re.search(pattern, query, flags=re.IGNORECASE):
                selected.append(group.group_id)
                break
    return selected


def _matched_document_sections(
    members,
    query: str,
    needs: list[str],
    limit: int = 2,
    max_sections: int = 6,
) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    for member in members:
        for section in getattr(member, "document_sections", []):
            title = str(section.get("title") or "").strip()
            if not title:
                continue
            sections.append({
                "file": member.physical_path,
                "title": title,
                "hint": str(section.get("hint") or "").strip(),
            })

    if not sections:
        return []
    texts = [
        f"{section['title']} {section['hint']}"
        for section in sections
    ]
    field = _build_bm25_field(texts)
    matched: list[dict[str, str]] = []
    seen_sections: set[int] = set()
    seen_views: set[str] = set()
    for view in [query, *needs]:
        normalized = " ".join((view or "").lower().split())
        if not normalized or normalized in seen_views:
            continue
        seen_views.add(normalized)
        for index, _score in _score_bm25_field(
            _tokenize(view),
            field,
            limit,
        ):
            if index in seen_sections:
                continue
            seen_sections.add(index)
            matched.append({
                "file": sections[index]["file"],
                "title": sections[index]["title"],
                "hint": _compact(sections[index]["hint"], 240),
            })
            if len(matched) >= max_sections:
                return matched
    return matched


def build_candidate_cards(
    groups,
    catalog,
    candidate_ids: list[str],
    matched_members_by_group: dict[str, list[str]] | None = None,
    query: str = "",
    needs: list[str] | None = None,
) -> list[dict]:
    group_by_id = {group.group_id: group for group in groups}
    file_by_path = {source.file_path: source for source in catalog.files}
    source_by_path = {
        source.file_path: source
        for source in [*catalog.files, *catalog.units]
    }
    matched_members_by_group = matched_members_by_group or {}
    needs = needs or []
    candidate_set = set(candidate_ids)
    path_to_group = {
        path: group.group_id
        for group in groups
        for path in group.file_list
    }
    referenced_by: dict[str, list[str]] = {}
    for source in catalog.files:
        for target in getattr(source, "referenced_paths", []):
            referenced_by.setdefault(target, []).append(source.file_path)
    cards: list[dict] = []
    for rank, group_id in enumerate(candidate_ids, 1):
        group = group_by_id.get(group_id)
        if group is None:
            continue
        group_paths = set(group.file_list)
        matched_members = []
        seen_matched = set()
        for path in matched_members_by_group.get(group_id, []):
            source = source_by_path.get(path)
            if source is None or source.physical_path not in group_paths:
                continue
            if source.file_path in seen_matched:
                continue
            matched_members.append(source)
            seen_matched.add(source.file_path)
        matched_physical_paths = {
            source.physical_path for source in matched_members
        }
        members = matched_members + [
            file_by_path[path]
            for path in group.file_list
            if path in file_by_path and path not in matched_physical_paths
        ]
        ordered_files = list(dict.fromkeys([
            *(source.physical_path for source in matched_members),
            *group.file_list,
        ]))
        files = ordered_files[:8]
        hidden = len(ordered_files) - len(files)
        if hidden > 0:
            files.append(f"... {hidden} more")
        evidence = [
            _compact(member.retrieval_text or member.description, 500)
            for member in members[:2]
            if member.retrieval_text or member.description
        ]
        physical_members = [
            file_by_path[path]
            for path in group.file_list
            if path in file_by_path
        ]
        link_keys: list[tuple[str, str]] = []
        for member in physical_members:
            for target in getattr(member, "referenced_paths", []):
                target_group = path_to_group.get(target)
                if target_group in candidate_set and target_group != group_id:
                    link_keys.append(("references", target_group))
            for source_path in referenced_by.get(member.file_path, []):
                source_group = path_to_group.get(source_path)
                if source_group in candidate_set and source_group != group_id:
                    link_keys.append(("referenced_by", source_group))
        source_links = [
            {"relation": relation, "group_id": related_group}
            for relation, related_group in dict.fromkeys(link_keys)
        ]
        cards.append({
            "rank": rank,
            "group_id": group.group_id,
            "n_files": group.n_files,
            "files": files,
            "summary": _compact(group.summary, 500),
            "columns": group.top_columns[:10],
            "value_hints": group.value_hints,
            "matched_sections": _matched_document_sections(
                physical_members,
                query,
                needs,
            ),
            "source_links": source_links,
            "source_evidence": evidence,
        })
    return cards


def _selector_input(task: dict, selection_limit: int) -> str:
    payload = {
        "query": task["query"],
        "needs": task["needs"],
        "maximum_groups": selection_limit,
        "candidate_groups": task["candidate_cards"],
    }
    return json.dumps(payload, ensure_ascii=False)


def _normalize_selection(
    raw: str,
    valid_ids: list[str],
    limit: int,
) -> tuple[list[str], list[str]]:
    parsed = robust_json_loads(raw)
    values = parsed.get("group_ids") if isinstance(parsed, dict) else None
    if not isinstance(values, list):
        raise ValueError("group_ids must be a JSON list")

    valid = set(valid_ids)
    selected: list[str] = []
    invalid: list[str] = []
    for value in values:
        group_id = str(value).strip()
        if not group_id or group_id in selected:
            continue
        if group_id not in valid:
            invalid.append(group_id)
            continue
        selected.append(group_id)
        if len(selected) >= limit:
            break
    return selected, invalid


def _select_one(
    task: dict,
    cfg: LLMConfig,
    selection_limit: int,
    max_retries: int,
    *,
    system_prompt: str = _SELECTOR_SYSTEM,
) -> dict:
    valid_ids = [card["group_id"] for card in task["candidate_cards"]]
    last_error: Exception | None = None
    tally = TokenTally()
    for attempt in range(max_retries + 1):
        try:
            response = explore_chat(
                cfg.make_client(),
                usage_tally=tally,
                trace_stage="explore.group_selection",
                model=cfg.model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": _selector_input(task, selection_limit),
                    },
                ],
            )
            raw = response.choices[0].message.content or "{}"
            selected, invalid = _normalize_selection(
                raw, valid_ids, selection_limit,
            )
            if invalid:
                raise ValueError(f"selector returned invalid group IDs: {invalid}")
            if not selected:
                if attempt == max_retries and valid_ids:
                    selected = valid_ids[:1]
                else:
                    raise ValueError("selector returned no source groups")
            return {
                "task_id": task["task_id"],
                "domain": task["domain"],
                "candidate_group_ids": valid_ids,
                "selected_group_ids": selected,
                "invalid_group_ids": invalid,
                "token_usage": tally.to_dict(),
                "raw_content": raw,
            }
        except Exception as error:
            last_error = error
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(str(last_error)) from last_error



def select_source_groups(
    query: str,
    needs: list[str],
    groups,
    catalog,
    cfg: LLMConfig,
    *,
    retrieval_pool_size: int = DEFAULT_POOL_SIZE,
    candidate_limit: int = DEFAULT_K_POOL,
    selection_limit: int = DEFAULT_INITIAL_SELECTION_LIMIT,
    max_retries: int = 2,
    selector_hint: str = "",
    include_matched_documents: bool = False,
) -> dict:
    """Keep small complete candidate sets directly; use the selector to focus larger sets."""

    retrieval = retrieve_group_candidates(
        query,
        needs,
        groups,
        catalog,
        pool_size=retrieval_pool_size,
    )
    candidate_rows = retrieval["variants"]["group_only"][:candidate_limit]
    candidate_ids = [candidate["group_id"] for candidate in candidate_rows]
    explicit_ids = _explicitly_named_group_ids(query, groups)
    # An explicit filename is direct provenance and must remain a candidate
    # even when semantic retrieval misses it.
    candidate_ids = list(dict.fromkeys([*candidate_ids, *explicit_ids]))
    all_group_ids = {group.group_id for group in groups}
    candidate_complete = (
        bool(candidate_ids)
        and len(candidate_ids) == len(groups)
        and set(candidate_ids) == all_group_ids
    )
    candidate_cards = []
    if candidate_complete and len(groups) <= selection_limit:
        selection = {
            "selected_group_ids": candidate_ids,
            "token_usage": TokenTally().to_dict(),
            "raw_content": "",
        }
    else:
        matched_members_by_group = {
            candidate["group_id"]: candidate.get("matched_members") or []
            for candidate in retrieval["variants"]["file_lift_only"]
        }
        candidate_cards = build_candidate_cards(
            groups,
            catalog,
            candidate_ids,
            matched_members_by_group,
            query,
            needs,
        )
        selection = _select_one(
            {
                "task_id": "",
                "domain": "",
                "query": query,
                "needs": needs,
                "candidate_cards": candidate_cards,
            },
            cfg,
            selection_limit,
            max_retries,
            system_prompt=_SELECTOR_SYSTEM + selector_hint,
        )
    selected_group_ids = list(selection["selected_group_ids"])
    if include_matched_documents:
        for card in candidate_cards:
            if len(selected_group_ids) >= selection_limit:
                break
            group_id = card["group_id"]
            if card.get("matched_sections") and group_id not in selected_group_ids:
                selected_group_ids.append(group_id)
    return {
        "candidate_group_ids": candidate_ids,
        "selected_group_ids": selected_group_ids,
        "token_usage": selection["token_usage"],
        "raw_content": selection["raw_content"],
        "n_atomic_rankings": retrieval["n_atomic_rankings"],
    }
