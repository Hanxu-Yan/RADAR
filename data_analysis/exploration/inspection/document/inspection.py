
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Any, Sequence

from ....schema import GroupManifest
from ....operators.physical.archive_members import member_source_path
from ...offline.source_cards.additional import presentation_lines
from .evidence import pack_document_evidence
from .retrieval import bm25_scores, rank_texts
from .structure import (
    DocumentBlock,
    parse_markdown_blocks,
    parse_structured_blocks,
    read_line_range,
)
from ...catalog.source_catalog import SourceCatalog, SourceRecord


_STRUCTURED_FORMATS = frozenset({"json", "yaml", "yml"})
_NON_LINE_DOCUMENT_FORMATS = frozenset(
    {"html", "htm", "pdf", "docx", "xlsx", "xls"}
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")
_BASELINE_VIEW_DEPTH = 3
_MIN_STRUCTURED_ITEMS = 4


@dataclass
class _SectionCandidate:
    source: SourceRecord
    section: dict[str, Any]
    locator: dict[str, Any]
    score: float = 0.0


_BlockKey = tuple[str, int, int, int | None, int | None, str | None]


@dataclass
class _BlockCandidate:
    source: SourceRecord
    section: dict[str, Any]
    block: DocumentBlock
    previous_key: _BlockKey | None
    score: float = 0.0


def _physical_path(path: str) -> str:
    return path.split("#", 1)[0]


def _need_texts(needs: Sequence[str] | str) -> list[str]:
    return [needs] if isinstance(needs, str) else list(needs)



def _context(query: str, needs: Sequence[str] | str) -> str:
    return "\n".join([query, *_need_texts(needs)])


def _resolve_source_path(catalog: SourceCatalog, source: SourceRecord) -> Path:
    root = catalog.dataset_directory.resolve()
    candidate = Path(_physical_path(source.physical_path) if "archive_member" in source.locator else source.physical_path)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (root / candidate).resolve()
    )
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"document path leaves dataset directory: {source.physical_path!r}"
        ) from error
    return resolved


def _document_sources(
    group: GroupManifest,
    catalog: SourceCatalog,
) -> tuple[list[SourceRecord], int]:
    member_paths = {_physical_path(path) for path in group.file_list}
    catalog_paths = {source.physical_path for source in catalog.files}
    document_unit_paths = {
        unit.physical_path
        for unit in catalog.units
        if unit.kind == "document"
    }
    sources = [
        source
        for source in catalog.files
        if (
            source.physical_path in member_paths
            and source.physical_path in document_unit_paths
            and source.file_type != "zip"
        )
    ]
    # Each archived document has its own line coordinates and evidence identity.
    sources.extend(
        replace(unit, physical_path=unit.file_path)
        for unit in catalog.units
        if unit.physical_path in member_paths and unit.kind == "document"
        and "archive_member" in unit.locator
    )
    return sources, len(member_paths - catalog_paths)


def _section_candidates(sources: Sequence[SourceRecord]) -> list[_SectionCandidate]:
    candidates: list[_SectionCandidate] = []
    seen: set[tuple[str, str, int, int | None]] = set()
    for source in sources:
        ordered: list[tuple[int, int | None, dict[str, Any]]] = []
        for section in source.document_sections:
            locator = section.get("locator")
            if not isinstance(locator, dict) or locator.get("type") != "line_range":
                continue
            try:
                start = int(locator["start"])
                raw_end = locator.get("end")
                end = int(raw_end) if raw_end is not None else None
            except (KeyError, TypeError, ValueError):
                continue
            ordered.append((start, end, section))

        if not ordered:
            ordered.append((1, None, {
                "id": "raw_document",
                "title": source.file_name,
                "hint": source.description,
            }))

        ordered.sort(key=lambda item: (
            item[0],
            item[1] if item[1] is not None else float("inf"),
            str(item[2].get("title") or ""),
        ))
        for position, (start, end, section) in enumerate(ordered):
            next_start = (
                ordered[position + 1][0]
                if position + 1 < len(ordered) else None
            )
            atomic_end = end
            if next_start is not None:
                before_next_heading = next_start - 1
                atomic_end = (
                    min(end, before_next_heading)
                    if end is not None else before_next_heading
                )
            if atomic_end is not None and atomic_end < start:
                continue
            key = (
                source.physical_path,
                str(section.get("id") or section.get("title") or ""),
                start,
                atomic_end,
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(_SectionCandidate(
                source=source,
                section=section,
                locator={
                    "type": "line_range",
                    "start": start,
                    "end": atomic_end,
                },
            ))
    return candidates


def _rank_sections(
    context: str,
    candidates: Sequence[_SectionCandidate],
    max_sections: int,
) -> list[_SectionCandidate]:
    texts = [
        f"{candidate.section.get('title', '')}\n"
        f"{candidate.section.get('hint', '')}"
        for candidate in candidates
    ]
    selected: list[_SectionCandidate] = []
    for index, score in rank_texts(context, texts)[:max_sections]:
        candidate = candidates[index]
        candidate.score = score
        selected.append(candidate)
    return selected


def _block_key(source: SourceRecord, block: DocumentBlock) -> _BlockKey:
    return (
        source.physical_path,
        block.start_line,
        block.end_line,
        block.start_column,
        block.end_column,
        block.node_path,
    )


def _block_locator(block: DocumentBlock) -> dict[str, Any]:
    locator: dict[str, Any] = {
        "type": "line_range",
        "start": block.start_line,
        "end": block.end_line,
    }
    optional_fields = {
        "start_column": block.start_column,
        "end_column": block.end_column,
        "start_offset": block.start_offset,
        "end_offset": block.end_offset,
    }
    locator.update({
        key: value
        for key, value in optional_fields.items()
        if value is not None
    })
    return locator


def _section_for_block(
    sections: Sequence[_SectionCandidate],
    block: DocumentBlock,
) -> _SectionCandidate:
    containing = [
        section
        for section in sections
        if (
            int(section.locator["start"]) <= block.start_line
            and (
                section.locator.get("end") is None
                or block.end_line <= int(section.locator["end"])
            )
        )
    ]
    if not containing:
        return sections[0]
    return min(
        containing,
        key=lambda section: (
            (
                int(section.locator["end"]) - int(section.locator["start"])
                if section.locator.get("end") is not None
                else float("inf")
            ),
            int(section.locator["start"]),
        ),
    )


def _read_blocks(
    catalog: SourceCatalog,
    sections: Sequence[_SectionCandidate],
) -> list[_BlockCandidate]:
    candidates: list[_BlockCandidate] = []
    seen: set[_BlockKey] = set()
    sections_by_path: dict[str, list[_SectionCandidate]] = {}
    for section in sections:
        sections_by_path.setdefault(
            section.source.physical_path,
            [],
        ).append(section)

    def append_blocks(
        source: SourceRecord,
        source_sections: Sequence[_SectionCandidate],
        blocks: Sequence[DocumentBlock],
    ) -> None:
        previous: DocumentBlock | None = None
        for block in blocks:
            key = _block_key(source, block)
            previous_key = (
                _block_key(source, previous)
                if previous is not None else None
            )
            if key not in seen:
                seen.add(key)
                section = _section_for_block(source_sections, block)
                candidates.append(_BlockCandidate(
                    source=source,
                    section=section.section,
                    block=block,
                    previous_key=previous_key,
                ))
            previous = block

    for source_sections in sections_by_path.values():
        source = source_sections[0].source
        with member_source_path(_resolve_source_path(catalog, source), source.locator) as path:
            if source.file_type == "pptx":
                blocks = parse_markdown_blocks(list(enumerate(presentation_lines(path), 1)))
                append_blocks(source, source_sections, [
                    block for block in blocks if any(
                        section.locator["start"] <= block.start_line
                        and (section.locator.get("end") is None or block.end_line <= section.locator["end"])
                        for section in source_sections
                    )
                ])
                continue
            if source.file_type in _STRUCTURED_FORMATS:
                text = path.read_text(encoding="utf-8-sig")
                try:
                    blocks = parse_structured_blocks(text, source.file_type)
                except ValueError:
                    numbered_lines = list(enumerate(text.splitlines(), 1))
                    blocks = parse_markdown_blocks(numbered_lines)
                append_blocks(source, source_sections, blocks)
                continue

            for section in source_sections:
                numbered_lines = read_line_range(
                    path, section.locator, encoding=source.locator.get("encoding", "utf-8-sig"),
                )
                blocks = parse_markdown_blocks(numbered_lines)
                append_blocks(source, [section], blocks)
    return candidates


def _rank_blocks(
    context: str,
    candidates: list[_BlockCandidate],
    max_evidence_blocks: int,
) -> list[int]:
    texts = [
        "\n".join([
            candidate.block.node_path or "",
            *candidate.block.heading_path,
            candidate.block.text,
        ])
        for candidate in candidates
    ]
    scores = bm25_scores(context, texts)
    for candidate, score in zip(candidates, scores):
        candidate.score = score
    return [
        index
        for index, score in sorted(
            enumerate(scores),
            key=lambda item: (-item[1], item[0]),
        )
        if score > 0.0
    ][:max_evidence_blocks]


def _block_ranking_text(candidate: _BlockCandidate) -> str:
    return "\n".join([
        str(candidate.section.get("title") or ""),
        candidate.block.node_path or "",
        *candidate.block.heading_path,
        candidate.block.text,
    ])


def _list_item_texts(candidate: _BlockCandidate) -> list[str]:
    lines = candidate.block.text.splitlines()
    starts = [
        index for index, line in enumerate(lines)
        if _LIST_ITEM_RE.match(line)
    ]
    if candidate.block.kind != "list" or not starts or starts[0] != 0:
        return [_block_ranking_text(candidate)]

    prefix = "\n".join([
        str(candidate.section.get("title") or ""),
        candidate.block.node_path or "",
        *candidate.block.heading_path,
    ])
    stops = [*starts[1:], len(lines)]
    return [
        "\n".join([prefix, *lines[start:stop]])
        for start, stop in zip(starts, stops)
    ]


def _view_block_ranking(
    view: str,
    candidates: Sequence[_BlockCandidate],
) -> list[int]:
    unit_texts: list[str] = []
    owners: list[int] = []
    for index, candidate in enumerate(candidates):
        texts = _list_item_texts(candidate)
        unit_texts.extend(texts)
        owners.extend([index] * len(texts))

    parent_scores = [0.0] * len(candidates)
    for owner, score in zip(owners, bm25_scores(view, unit_texts)):
        parent_scores[owner] = max(parent_scores[owner], score)
    return [
        index
        for index, score in sorted(
            enumerate(parent_scores),
            key=lambda item: (-item[1], item[0]),
        )
        if score > 0.0
    ]


def _structured_item_count(candidate: _BlockCandidate) -> int:
    lines = candidate.block.text.splitlines()
    if candidate.block.kind == "list":
        return sum(1 for line in lines if _LIST_ITEM_RE.match(line))
    if candidate.block.kind == "table":
        return max(0, len([line for line in lines if line.strip()]) - 2)
    return 0


def _evidence_block_keys(
    evidence: Sequence[dict[str, Any]],
) -> set[_BlockKey]:
    keys: set[_BlockKey] = set()
    for item in evidence:
        locator = item.get("locator") or {}
        try:
            keys.add((
                str(item.get("source_path") or ""),
                int(locator["start"]),
                int(locator["end"]),
                (
                    int(locator["start_column"])
                    if locator.get("start_column") is not None else None
                ),
                (
                    int(locator["end_column"])
                    if locator.get("end_column") is not None else None
                ),
                (
                    str(item["node_path"])
                    if item.get("node_path") is not None else None
                ),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return keys


def _coverage_compaction_seeds(
    query: str,
    needs: Sequence[str] | str,
    candidates: Sequence[_BlockCandidate],
    baseline_seeds: Sequence[int],
    baseline_evidence: Sequence[dict[str, Any]],
    max_evidence_blocks: int,
) -> tuple[list[int], set[int], dict[str, int]]:
    if max_evidence_blocks <= 0:
        return [], set(), {
            "novel_structured_rescues": 0,
            "protected_view_blocks": 0,
        }

    rankings = [
        _view_block_ranking(view, candidates)
        for view in [query, *_need_texts(needs)]
    ]
    base_limit = max(0, max_evidence_blocks - 2)
    seeds = list(baseline_seeds[:base_limit])
    rescue_depth = max(1, max_evidence_blocks // 2)
    rescue_ranks: dict[int, int] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking[:rescue_depth], 1):
            if (
                index not in seeds
                and _structured_item_count(candidates[index])
                >= _MIN_STRUCTURED_ITEMS
            ):
                rescue_ranks[index] = min(
                    rescue_ranks.get(index, rank),
                    rank,
                )
    for index, rank in sorted(
        rescue_ranks.items(),
        key=lambda item: (item[1], item[0]),
    ):
        seeds.insert(min(rank - 1, len(seeds)), index)

    baseline_keys = _evidence_block_keys(baseline_evidence)
    protected: list[int] = []
    for ranking in rankings:
        if ranking and ranking[0] not in protected:
            protected.append(ranking[0])
        for index in ranking[:_BASELINE_VIEW_DEPTH]:
            candidate = candidates[index]
            if (
                _block_key(candidate.source, candidate.block) in baseline_keys
                and index not in protected
            ):
                protected.append(index)
    for index in protected:
        if index not in seeds:
            seeds.append(index)

    baseline_set = set(baseline_seeds)
    return seeds, set(protected), {
        "novel_structured_rescues": sum(
            index not in baseline_set for index in rescue_ranks
        ),
        "protected_view_blocks": len(protected),
    }


def _best_explicit_reference(
    query: str,
    needs: Sequence[str] | str,
    candidates: Sequence[_BlockCandidate],
    structural_reasons: dict[int, str],
    protected: set[int],
) -> int | None:
    explicit = [
        index
        for index, reason in structural_reasons.items()
        if reason == "explicit_reference" and index not in protected
    ]
    if not explicit:
        return None

    texts = [_block_ranking_text(candidates[index]) for index in explicit]
    densities = [0.0] * len(explicit)
    strongest_scores = [0.0] * len(explicit)
    for view in [query, *_need_texts(needs)]:
        scores = bm25_scores(view, texts)
        for position, (index, score) in enumerate(zip(explicit, scores)):
            density = score / max(1, len(candidates[index].block.text))
            if density > densities[position]:
                densities[position] = density
                strongest_scores[position] = score
    if not densities or max(densities) <= 0.0:
        return None
    position = max(
        range(len(explicit)),
        key=lambda index: (
            densities[index],
            strongest_scores[index],
            -index,
        ),
    )
    return explicit[position]



_SECTION_NUMBER_RE = re.compile(r"^\s*\d+(?:\.\d+)*[.)]?\s*")
_INLINE_CODE_RE = re.compile(r"\x60([^\x60\n]+)\x60")


def _reference_key(text: str) -> str:
    return " ".join(
        re.findall(r"[^\W_]+", str(text).casefold(), flags=re.UNICODE)
    )


def _referenced_section_starts(
    candidates: Sequence[_BlockCandidate],
    seed_indices: Sequence[int],
) -> set[int]:
    first_by_section: dict[tuple[str, str], int] = {}
    references: list[tuple[str, str, set[str], int]] = []
    for index, candidate in enumerate(candidates):
        section_id = str(
            candidate.section.get("id") or candidate.section.get("title") or ""
        )
        section_key = (candidate.source.physical_path, section_id)
        if section_key in first_by_section:
            continue
        first_by_section[section_key] = index
        title = str(candidate.section.get("title") or "")
        names = {
            _reference_key(title),
            _reference_key(_SECTION_NUMBER_RE.sub("", title)),
        }
        references.append((
            candidate.source.physical_path,
            section_id,
            {name for name in names if name},
            index,
        ))

    selected: set[int] = set()
    for seed_index in seed_indices:
        seed = candidates[seed_index]
        seed_section_id = str(
            seed.section.get("id") or seed.section.get("title") or ""
        )
        inline_references = {
            _reference_key(value)
            for value in _INLINE_CODE_RE.findall(seed.block.text)
        }
        normalized_text = _reference_key(seed.block.text)
        mentions_section = "section" in normalized_text.split()
        for source_path, section_id, names, first_index in references:
            if (
                source_path != seed.source.physical_path
                or section_id == seed_section_id
            ):
                continue
            if (
                mentions_section
                and (
                    bool(names & inline_references)
                    or any(name in normalized_text for name in names)
                )
            ):
                selected.add(first_index)
    return selected


def _structural_selection(
    candidates: Sequence[_BlockCandidate],
    seed_indices: Sequence[int],
) -> tuple[set[int], dict[int, int], dict[int, str]]:
    selected = set(seed_indices)
    structural_reasons: dict[int, str] = {}
    for index in _referenced_section_starts(candidates, seed_indices):
        selected.add(index)
        structural_reasons[index] = "explicit_reference"
    seed_ranks = {
        candidate_index: rank
        for rank, candidate_index in enumerate(seed_indices, 1)
    }
    index_by_key = {
        _block_key(candidate.source, candidate.block): index
        for index, candidate in enumerate(candidates)
    }

    for index in seed_indices:
        candidate = candidates[index]
        if candidate.block.kind not in {"list", "table"}:
            continue

        if candidate.previous_key in index_by_key:
            previous_index = index_by_key[candidate.previous_key]
            previous = candidates[previous_index]
            if (
                previous.block.kind == "paragraph"
                and previous.block.heading_path == candidate.block.heading_path
                and candidate.block.start_line - previous.block.end_line <= 2
            ):
                selected.add(previous_index)
                structural_reasons.setdefault(
                    previous_index,
                    "preceding_context",
                )

        if index + 2 >= len(candidates):
            continue
        label = candidates[index + 1]
        following = candidates[index + 2]
        if (
            label.source.physical_path == candidate.source.physical_path
            and following.source.physical_path == candidate.source.physical_path
            and label.block.kind == "paragraph"
            and following.block.kind in {"list", "table"}
            and label.block.heading_path == candidate.block.heading_path
            and following.block.heading_path == candidate.block.heading_path
            and label.block.start_line - candidate.block.end_line <= 2
            and following.block.start_line - label.block.end_line <= 2
            and len(label.block.text.strip()) <= 120
            and label.block.text.strip().endswith(":")
        ):
            selected.update({index + 1, index + 2})
            structural_reasons.setdefault(index + 1, "adjacent_label")
            structural_reasons.setdefault(index + 2, "adjacent_content")
    return selected, seed_ranks, structural_reasons


def _section_output(
    selected: Sequence[_SectionCandidate],
) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "source_path": candidate.source.physical_path,
            "section_id": str(candidate.section.get("id") or ""),
            "title": str(candidate.section.get("title") or ""),
            "level": candidate.section.get("level"),
            "locator": dict(candidate.locator),
            "relevance_score": round(candidate.score, 6),
        }
        for rank, candidate in enumerate(selected, 1)
    ]


def _evidence_output(
    candidates: Sequence[_BlockCandidate],
    selected_indices: set[int],
    seed_ranks: dict[int, int],
    structural_reasons: dict[int, str],
    priority_ranks: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    priorities = priority_ranks or {}
    ordered = sorted(
        selected_indices,
        key=lambda index: (
            candidates[index].source.physical_path,
            candidates[index].block.start_line,
            candidates[index].block.start_column or 0,
            candidates[index].block.end_line,
            candidates[index].block.end_column or 0,
        ),
    )
    return [
        {
            "source_path": candidate.source.physical_path,
            "section_id": str(candidate.section.get("id") or ""),
            "section_title": str(candidate.section.get("title") or ""),
            "heading_path": list(candidate.block.heading_path),
            "node_path": candidate.block.node_path,
            "block_type": candidate.block.kind,
            "locator": _block_locator(candidate.block),
            "raw_text": candidate.block.text,
            "selection": (
                "retrieval_seed"
                if index in seed_ranks or index in priorities
                else "structural_context"
            ),
            "structural_reason": structural_reasons.get(index),
            "retrieval_rank": priorities.get(index, seed_ranks.get(index)),
            "relevance_score": round(candidate.score, 6),
        }
        for index in ordered
        for candidate in [candidates[index]]
    ]


def inspect_document_group(
    query: str,
    needs: Sequence[str] | str,
    group: GroupManifest,
    catalog: SourceCatalog,
    *,
    max_sections: int = 5,
    max_evidence_blocks: int = 10,
    max_evidence_chars: int = 6000,
    max_evidence_units: int = 16,
) -> dict[str, Any]:
    """Build an evidence pack with source line numbers from the selected group."""

    if (
        max_sections < 0
        or max_evidence_blocks < 0
        or max_evidence_chars < 0
        or max_evidence_units < 0
    ):
        raise ValueError("inspection limits must be non-negative")

    document_sources, missing_member_count = _document_sources(
        group,
        catalog,
    )
    supported_sources = [
        source
        for source in document_sources
        if source.file_type not in _NON_LINE_DOCUMENT_FORMATS
    ]
    context = _context(query, needs)
    candidates = _section_candidates(supported_sources)
    selected_sections = _rank_sections(context, candidates, max_sections)

    if not candidates:
        return {
            "group_id": group.group_id,
            "method": "full_document_block_bm25",
            "status": "no_section_match",
            "n_files": group.n_files,
            "missing_member_count": missing_member_count,
            "n_document_files": len(document_sources),
            "n_supported_document_files": len(supported_sources),
            "n_candidate_sections": len(candidates),
            "selected_sections": [],
            "locator": {
                "requested_mode": "bm25",
                "used_mode": "none",
                "n_input_blocks": 0,
                "fallback_reason": "no_candidate_blocks",
            },
            "evidence": [],
        }

    # max_sections limits diagnostics only; raw block retrieval covers the
    # entire selected document.
    block_candidates = _read_blocks(catalog, candidates)
    method = "full_document_block_bm25"
    locator_diagnostic: dict[str, Any] = {
        "requested_mode": "bm25",
        "used_mode": "bm25",
        "n_input_blocks": len(block_candidates),
        "fallback_reason": None,
    }
    baseline_seeds = _rank_blocks(
        context,
        block_candidates,
        max_evidence_blocks,
    )
    baseline_selected, baseline_ranks, baseline_reasons = (
        _structural_selection(block_candidates, baseline_seeds)
    )
    baseline_candidates = _evidence_output(
        block_candidates,
        baseline_selected,
        baseline_ranks,
        baseline_reasons,
    )
    baseline_evidence, baseline_packing = pack_document_evidence(
        context,
        baseline_candidates,
        max_raw_chars=max_evidence_chars,
        max_units=max_evidence_units,
    )
    compact_seeds, protected, compact_diagnostic = (
        _coverage_compaction_seeds(
            query,
            needs,
            block_candidates,
            baseline_seeds,
            baseline_evidence,
            max_evidence_blocks,
        )
    )
    use_baseline = (
        baseline_packing["status"] != "partial"
        and compact_diagnostic["novel_structured_rescues"] == 0
    )
    compact_diagnostic.update({
        "used": not use_baseline,
        "baseline_status": baseline_packing["status"],
        "baseline_used_raw_chars": baseline_packing["used_raw_chars"],
    })
    locator_diagnostic["coverage_compaction"] = compact_diagnostic
    if use_baseline:
        candidate_evidence = baseline_candidates
        evidence = baseline_evidence
        packing = baseline_packing
    else:
        method = "full_document_block_bm25_coverage"
        selected_indices, seed_ranks, structural_reasons = (
            _structural_selection(block_candidates, compact_seeds)
        )
        priority_ranks = {index: -2 for index in protected}
        explicit_reference = _best_explicit_reference(
            query,
            needs,
            block_candidates,
            structural_reasons,
            protected,
        )
        if explicit_reference is not None:
            priority_ranks[explicit_reference] = -1
        candidate_evidence = _evidence_output(
            block_candidates,
            selected_indices,
            seed_ranks,
            structural_reasons,
            priority_ranks,
        )
        compact_units = min(
            max_evidence_units,
            max(
                max(0, max_evidence_blocks - 1),
                len(protected) + 1,
            ),
        )
        evidence, packing = pack_document_evidence(
            context,
            candidate_evidence,
            max_raw_chars=max_evidence_chars,
            max_units=compact_units,
            retain_retrieval_seeds=True,
        )
    return {
        "group_id": group.group_id,
        "method": method,
        "status": (
            "ok"
            if candidate_evidence else (
                "no_evidence_match" if selected_sections else "no_section_match"
            )
        ),
        "n_files": group.n_files,
        "missing_member_count": missing_member_count,
        "n_document_files": len(document_sources),
        "n_supported_document_files": len(supported_sources),
        "n_candidate_sections": len(candidates),
        "selected_sections": _section_output(selected_sections),
        "locator": locator_diagnostic,
        "packing": packing,
        "evidence": evidence,
    }
