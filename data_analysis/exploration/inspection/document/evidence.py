
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from .retrieval import bm25_scores


_LIST_ITEM_RE = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")


@dataclass(frozen=True)
class _AtomicEvidence:
    item: dict[str, Any]
    order: int
    table_key: tuple[str, int, int] | None = None
    is_table_header: bool = False


def _line_unit(
    item: dict[str, Any],
    lines: Sequence[str],
    start_offset: int,
    stop_offset: int,
    block_type: str,
) -> dict[str, Any]:
    unit = dict(item)
    source_start = int(item["locator"]["start"])
    unit["locator"] = {
        "type": "line_range",
        "start": source_start + start_offset,
        "end": source_start + stop_offset - 1,
    }
    unit["block_type"] = block_type
    unit["raw_text"] = "\n".join(lines[start_offset:stop_offset])
    return unit


def _split_list(item: dict[str, Any]) -> list[dict[str, Any]]:
    lines = str(item.get("raw_text") or "").splitlines()
    starts = [
        index for index, line in enumerate(lines)
        if _LIST_ITEM_RE.match(line)
    ]
    if not starts or starts[0] != 0:
        return [dict(item)]
    stops = [*starts[1:], len(lines)]
    return [
        _line_unit(item, lines, start, stop, "list_item")
        for start, stop in zip(starts, stops)
    ]


def _atomize(
    evidence: Sequence[dict[str, Any]],
    *,
    max_raw_chars: int,
) -> list[_AtomicEvidence]:
    atomic: list[_AtomicEvidence] = []
    order = 0
    for item in evidence:
        block_type = item.get("block_type")
        raw_text = str(item.get("raw_text") or "")
        if block_type == "list" and len(raw_text) > max_raw_chars:
            for unit in _split_list(item):
                atomic.append(_AtomicEvidence(item=unit, order=order))
                order += 1
            continue

        lines = raw_text.splitlines()
        if (
            block_type == "table"
            and len(raw_text) > max_raw_chars
            and len(lines) >= 3
        ):
            locator = item.get("locator") or {}
            table_key = (
                str(item.get("source_path") or ""),
                int(locator["start"]),
                int(locator["end"]),
            )
            header = _line_unit(item, lines, 0, 2, "table_header")
            atomic.append(_AtomicEvidence(
                item=header,
                order=order,
                table_key=table_key,
                is_table_header=True,
            ))
            order += 1
            for row_offset in range(2, len(lines)):
                row = _line_unit(
                    item,
                    lines,
                    row_offset,
                    row_offset + 1,
                    "table_row",
                )
                atomic.append(_AtomicEvidence(
                    item=row,
                    order=order,
                    table_key=table_key,
                ))
                order += 1
            continue

        atomic.append(_AtomicEvidence(item=dict(item), order=order))
        order += 1
    return atomic


def _ranking_text(candidate: _AtomicEvidence) -> str:
    item = candidate.item
    return "\n".join([
        str(item.get("section_title") or ""),
        str(item.get("node_path") or ""),
        *(str(part) for part in item.get("heading_path") or []),
        str(item.get("raw_text") or ""),
    ])


def pack_document_evidence(
    context: str,
    evidence: Sequence[dict[str, Any]],
    *,
    max_raw_chars: int = 6000,
    max_units: int = 16,
    retain_retrieval_seeds: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select complete source-text units within a hard limit and report any omitted relevant evidence."""

    if max_raw_chars < 0 or max_units < 0:
        raise ValueError("document evidence limits must be non-negative")

    candidates = _atomize(
        evidence,
        max_raw_chars=max_raw_chars,
    )
    scores = bm25_scores(
        context,
        [_ranking_text(candidate) for candidate in candidates],
    )
    structural = {
        index
        for index, candidate in enumerate(candidates)
        if candidate.item.get("structural_reason")
    }
    retrieval_seeds = {
        index
        for index, candidate in enumerate(candidates)
        if (
            retain_retrieval_seeds
            and candidate.item.get("selection") == "retrieval_seed"
        )
    }
    matched = {
        index for index, score in enumerate(scores)
        if score > 0.0
    } | structural | retrieval_seeds
    if retain_retrieval_seeds:
        ranked = sorted(
            matched,
            key=lambda index: (
                0 if index in retrieval_seeds else 1,
                int(candidates[index].item.get("retrieval_rank") or 10**9),
                0 if scores[index] > 0.0 else 1,
                -scores[index],
                candidates[index].order,
            ),
        )
    else:
        ranked = sorted(
            matched,
            key=lambda index: (
                0 if scores[index] > 0.0 else 1,
                -scores[index],
                candidates[index].order,
            ),
        )
    header_by_table = {
        candidate.table_key: index
        for index, candidate in enumerate(candidates)
        if candidate.is_table_header
    }

    selected: set[int] = set()
    used_raw_chars = 0
    for index in ranked:
        if index in selected:
            continue
        candidate = candidates[index]
        additions: list[int] = []
        if candidate.table_key is not None and not candidate.is_table_header:
            header_index = header_by_table[candidate.table_key]
            if header_index not in selected:
                additions.append(header_index)
        additions.append(index)
        additions = [item for item in additions if item not in selected]
        added_chars = sum(
            len(str(candidates[item].item.get("raw_text") or ""))
            for item in additions
        )
        if (
            len(selected) + len(additions) > max_units
            or used_raw_chars + added_chars > max_raw_chars
        ):
            continue
        selected.update(additions)
        used_raw_chars += added_chars

    omitted = matched - selected
    oversized = {
        index for index in omitted
        if len(str(candidates[index].item.get("raw_text") or ""))
        > max_raw_chars
    }
    ordered_selected = sorted(
        selected,
        key=lambda index: candidates[index].order,
    )
    packed: list[dict[str, Any]] = []
    for index in ordered_selected:
        item = dict(candidates[index].item)
        item["relevance_score"] = round(scores[index], 6)
        packed.append(item)

    status = "no_match" if not matched else (
        "partial" if omitted else "complete"
    )
    return packed, {
        "status": status,
        "max_raw_chars": max_raw_chars,
        "max_units": max_units,
        "used_raw_chars": used_raw_chars,
        "source_blocks": len(evidence),
        "candidate_units": len(candidates),
        "matched_units": len(matched),
        "selected_units": len(selected),
        "omitted_units": len(omitted),
        "oversized_units": len(oversized),
    }
