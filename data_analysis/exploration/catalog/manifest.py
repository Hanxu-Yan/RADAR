"""Group manifest — exploration Layer 1.

Build query-independent source families from per-source profiles. Group
membership is based on observable structural evidence (shared workbook,
normalized path template, or compatible schema under the same directory),
not on a maximum file count.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from typing import Any, Callable

from ...schema import GroupManifest


_VARIABLE_NUMBER_RE = re.compile(r"\d{2,}")
_REPEATED_COLUMN_RE = re.compile(r"^(.+)_\d+$")


def build_group_manifests(source_records: Any) -> list[GroupManifest]:
    """Group sources into stable structural families.

    Stronger relationships take precedence: sheets from one workbook, then
    files sharing a normalized path template, then tabular siblings with the
    same core columns. Sources without enough structural support remain
    singleton groups. Every source belongs to exactly one manifest.
    """
    sources = list(source_records)
    remaining = set(range(len(sources)))
    families: list[tuple[tuple, str, list[Any]]] = []

    _consume_families(
        sources, remaining, families,
        key_fn=_workbook_family, min_size=2,
    )
    _consume_families(
        sources, remaining, families,
        key_fn=_path_template_family, min_size=2,
    )
    _consume_families(
        sources, remaining, families,
        key_fn=_schema_family, min_size=3,
    )

    for index in sorted(remaining):
        source = sources[index]
        key = ("source", source.file_path.casefold())
        families.append((key, source.file_path, [source]))

    manifests = _build_manifests_with_unique_ids(families)
    if sum(group.n_files for group in manifests) != len(sources):
        raise ValueError("Every source must belong to exactly one manifest")
    return manifests

def _consume_families(
    sources: list[Any],
    remaining: set[int],
    families: list[tuple[tuple, str, list[Any]]],
    *,
    key_fn: Callable[[Any], tuple[tuple, str] | None],
    min_size: int,
) -> None:
    buckets: dict[tuple, tuple[str, list[int]]] = {}
    for index in sorted(remaining):
        result = key_fn(sources[index])
        if result is None:
            continue
        key, label = result
        if key not in buckets:
            buckets[key] = (label, [])
        buckets[key][1].append(index)

    for key, (label, indices) in sorted(
        buckets.items(), key=lambda item: repr(item[0])
    ):
        if len(indices) < min_size:
            continue
        members = [sources[index] for index in indices]
        families.append((key, label, members))
        remaining.difference_update(indices)


def _workbook_family(source: Any) -> tuple[tuple, str] | None:
    physical_path, fragment = _split_source_path(source.file_path)
    if not fragment or not physical_path.lower().endswith((".xls", ".xlsx", ".xlsm")):
        return None
    return ("workbook", physical_path.casefold()), physical_path


def _path_template_family(source: Any) -> tuple[tuple, str] | None:
    physical_path, _ = _split_source_path(source.file_path)
    template = _normalize_path_template(physical_path)
    if template == physical_path.replace("\\", "/").casefold():
        return None
    source_type = source.file_type.casefold()
    return ("path_template", source_type, template), template


def _schema_family(source: Any) -> tuple[tuple, str] | None:
    physical_path, _ = _split_source_path(source.file_path)
    parent = os.path.dirname(physical_path).replace("\\", "/").strip("/")
    parent_key = parent or "(root)"
    schema = _family_column_signature(source)
    if not schema:
        return None
    source_type = source.file_type.casefold()
    key = ("schema", parent_key.casefold(), source_type, schema)
    return key, f"{parent or 'root'}/{source_type}"


def _split_source_path(path: str) -> tuple[str, str]:
    physical_path, separator, fragment = path.partition("#")
    return physical_path, fragment if separator else ""


def _normalize_path_template(path: str) -> str:
    normalized = path.replace("\\", "/").casefold()
    parent, filename = os.path.split(normalized)
    stem, extension = os.path.splitext(filename)
    parent = _VARIABLE_NUMBER_RE.sub("{n}", parent)
    stem = _VARIABLE_NUMBER_RE.sub("{n}", stem)
    return f"{parent}/{stem}{extension}".strip("/")


def _column_signature(source: Any) -> tuple[str, ...]:
    names = [
        str(column.name).strip().casefold()
        for column in (source.columns or [])
    ]
    return tuple(sorted(name for name in names if name))


def _family_column_signature(source: Any) -> tuple[str, ...]:
    """Collapse only numbered extensions of an observed base column.

    ``tag, tag_1, tag_2`` describes one repeated field and normalizes to
    ``tag``. A genuinely numbered schema such as ``col_00, col_01`` stays
    unchanged because no unsuffixed ``col`` column exists.
    """
    exact = _column_signature(source)
    exact_set = set(exact)
    family_names: set[str] = set()
    for name in exact:
        match = _REPEATED_COLUMN_RE.match(name)
        base = match.group(1) if match else ""
        family_names.add(base if base in exact_set else name)
    return tuple(sorted(family_names))


def _build_manifests_with_unique_ids(
    families: list[tuple[tuple, str, list[Any]]],
) -> list[GroupManifest]:
    base_ids = [_slugify(label) for _, label, _ in families]
    counts = Counter(base_ids)
    manifests: list[GroupManifest] = []

    for (key, _, members), base_id in zip(families, base_ids):
        group_id = base_id
        if counts[base_id] > 1:
            digest = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:8]
            group_id = f"{base_id}_{digest}"
        manifests.append(_build_one(group_id, members))

    manifests.sort(key=lambda group: group.group_id)
    group_ids = [group.group_id for group in manifests]
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Group manifest IDs must be unique")
    return manifests


def _slugify(text: str) -> str:
    text = text.replace(os.sep, "/").strip("/")
    text = re.sub(r"[^a-zA-Z0-9/]+", "_", text)
    return text.strip("_").lower() or "unknown"


def _build_one(group_id: str, members: list[Any]) -> GroupManifest:
    col_counter: Counter = Counter()
    for s in members:
        for c in (s.columns or []):
            col_counter[c.name] += 1
    top_columns = [name for name, _ in col_counter.most_common(10)]

    # Pick the most informative member for the group summary: schema-rich
    # files (many columns, non-zero rows) beat sidecar spec/readme files
    # that happen to be grouped into the same source_group directory.
    def _info_score(s: Any) -> tuple[int, int, int]:
        return (
            len(s.columns or []),
            s.n_rows or 0,
            1 if (s.description and len(s.description) > 10) else 0,
        )

    best_member = max(members, key=_info_score) if members else None
    best_desc = (best_member.description if best_member
                 and best_member.description
                 and len(best_member.description) > 10 else "")
    summary = _observed_group_summary(members, best_desc)

    label = group_id.replace("_", " ").replace("/", " > ").title()

    # Extract value hints: for low-cardinality VARCHAR columns, capture top values
    # so the discovery LLM can match queries against actual data values.
    value_hints: dict[str, list[str]] = {}
    for s in members:
        for c in (s.columns or []):
            if (c.dtype == "VARCHAR" and c.n_unique is not None
                    and c.n_unique <= 20
                    and c.top_values and c.name not in value_hints):
                value_hints[c.name] = c.top_values[:5]

    return GroupManifest(
        group_id=group_id,
        label=label,
        summary=summary,
        n_files=len(members),
        top_columns=top_columns,
        file_list=[s.file_path for s in members],
        value_hints=value_hints,
    )


def _observed_group_summary(
    members: list[Any],
    best_desc: str,
) -> str:
    if len(members) == 1:
        return best_desc or f"1 {members[0].file_type} source"

    physical_paths = [
        _split_source_path(source.file_path)[0] for source in members
    ]
    fragments = [
        _split_source_path(source.file_path)[1] for source in members
    ]
    if len(set(physical_paths)) == 1 and all(fragments):
        lead = (
            f"{len(members)} sheets from workbook "
            f"{os.path.basename(physical_paths[0])}"
        )
    else:
        templates = {
            _normalize_path_template(path) for path in physical_paths
        }
        if len(templates) == 1 and any(
            "{n}" in template for template in templates
        ):
            pattern = os.path.basename(next(iter(templates)))
            lead = f"{len(members)} sources matching filename pattern {pattern}"
        else:
            schemas = {_column_signature(source) for source in members}
            family_schemas = {
                _family_column_signature(source) for source in members
            }
            non_empty_schemas = {schema for schema in schemas if schema}
            types = sorted({source.file_type for source in members})
            type_text = "/".join(types)
            if len(non_empty_schemas) == 1 and len(schemas) == 1:
                lead = (
                    f"{len(members)} {type_text} sources "
                    "with the same columns"
                )
            elif len(family_schemas) == 1 and next(iter(family_schemas)):
                lead = (
                    f"{len(members)} {type_text} sources with the same core "
                    "columns and repeated measurement fields"
                )
            else:
                lead = f"{len(members)} {type_text} source entries"

    return f"{lead}. Example: {best_desc}" if best_desc else lead

