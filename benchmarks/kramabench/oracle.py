"""Optional ground-truth source ablation implemented entirely in the adapter."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
import fnmatch
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

from data_analysis import RADAR as Runtime
from data_analysis.config import LLMConfig
from data_analysis.schema import GroupManifest
from data_analysis.exploration._chat import TokenTally
from data_analysis.exploration.catalog.source_catalog import SourceCatalog
from data_analysis.exploration.inspection.evidence_inspection import inspect_selected_groups
from data_analysis.exploration.routing.need_decomposition import decompose_query
from data_analysis.exploration.runtime import _attribute_group_needs, _execution_units
from .adapter import RADAR


def _oracle_source_entries(
    source_index: dict | None,
    subset_files: list[str],
) -> list[dict]:
    """Return source-index entries for resolved Oracle units."""
    entries = {
        str(entry.get("path") or ""): entry
        for entry in (source_index or {}).get("sources", [])
        if entry.get("path")
    }
    missing = [path for path in subset_files if path not in entries]
    if missing:
        raise RuntimeError(
            "Oracle source unit is absent from the source index: " + "; ".join(missing)
        )
    return [entries[path] for path in subset_files]


def _copy_oracle_subset(
    source: Path,
    workspace: Path,
    source_index: dict | None,
    subset_files: list[str],
) -> None:
    """Copy the physical files for Oracle units into an isolated workspace."""
    workspace.mkdir(parents=True)
    copied: set[Path] = set()
    for entry in _oracle_source_entries(source_index, subset_files):
        raw_path = str(entry.get("physical_path") or entry["path"])
        physical_path = Path(raw_path)
        candidate = (
            physical_path.resolve()
            if physical_path.is_absolute()
            else (source / physical_path).resolve()
        )
        try:
            relative = candidate.relative_to(source)
        except ValueError as error:
            raise RuntimeError(
                f"Oracle ground-truth path is outside the dataset: {raw_path}"
            ) from error
        if not candidate.is_file():
            raise RuntimeError(f"Oracle ground-truth file does not exist: {raw_path}")
        if candidate in copied:
            continue
        copied.add(candidate)
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, destination)


def _scope_source_index(
    source_index: dict | None,
    subset_files: list[str],
) -> dict:
    """Scope the Discover index to Oracle units while preserving IDF."""
    full_index = source_index or {}
    sources = list(full_index.get("sources") or [])
    allowed = set(subset_files)
    selected = [
        index for index, entry in enumerate(sources)
        if str(entry.get("path") or "") in allowed
    ]
    selected_paths = {
        str(sources[index].get("path") or "") for index in selected
    }
    missing = [path for path in subset_files if path not in selected_paths]
    if missing:
        raise RuntimeError(
            "Oracle source unit is absent from the source index: " + "; ".join(missing)
        )

    scoped = dict(full_index)
    scoped["sources"] = [sources[index] for index in selected]
    scoped_fields: dict = {}
    for field_name, raw_field in (full_index.get("fields") or {}).items():
        field = dict(raw_field)
        bags = raw_field.get("bags")
        if isinstance(bags, list) and len(bags) == len(sources):
            field["bags"] = [bags[index] for index in selected]
        scoped_fields[field_name] = field
    scoped["fields"] = scoped_fields
    return scoped


_ORACLE_PATTERN_ALIASES = {
    "omni2_low_res/omni2.txt": "omni2_low_res/omni2.text",
    (
        "swarm/pod/sw_oper_sp3acom_2__201909??t????_"
        "201909??t????_0201/*.sp3"
    ): (
        "swarm/POD/SW_OPER_SP3ACOM_2__201909??T??????_"
        "201909??T??????_0201/*.sp3"
    ),
}


def _resolve_oracle_sources(
    source_index: dict[str, Any],
    subset_files: Sequence[str],
) -> list[str]:
    """Resolve benchmark ground-truth paths to exact source-index unit paths."""
    sources = source_index.get("sources") or []
    entries: list[tuple[str, str]] = []
    for source in sources:
        unit_path = str(source.get("path") or "")
        physical_path = str(source.get("physical_path") or unit_path)
        if unit_path:
            entries.append((unit_path, physical_path))

    resolved: list[str] = []
    missing: list[str] = []
    for raw_source in subset_files:
        raw = str(raw_source).strip()
        pattern = _ORACLE_PATTERN_ALIASES.get(raw.casefold(), raw)
        raw_folded = pattern.casefold()
        has_glob = any(char in pattern for char in "*?[")
        matches: list[str] = []

        for unit_path, physical_path in entries:
            unit_folded = unit_path.casefold()
            physical_folded = physical_path.casefold()
            if has_glob:
                matched = (
                    fnmatch.fnmatchcase(unit_folded, raw_folded)
                    or fnmatch.fnmatchcase(unit_folded, "*/" + raw_folded)
                    or fnmatch.fnmatchcase(physical_folded, raw_folded)
                    or fnmatch.fnmatchcase(
                        physical_folded, "*/" + raw_folded
                    )
                )
            else:
                matched = (
                    unit_folded == raw_folded
                    or physical_folded == raw_folded
                    or unit_folded.endswith("/" + raw_folded)
                    or physical_folded.endswith("/" + raw_folded)
                )
            if matched:
                matches.append(unit_path)

        if not matches:
            missing.append(raw)
            continue
        resolved.extend(matches)

    if missing:
        raise RuntimeError(
            "Cannot resolve Oracle ground-truth paths; refusing ordinary retrieval: "
            + "; ".join(missing)
        )
    return list(dict.fromkeys(resolved))



def _physical_path(path: str) -> str:
    return path.split("#", 1)[0]


def _oracle_group_ids(
    oracle_sources: Sequence[str],
    groups: Sequence[GroupManifest],
) -> list[str]:
    group_by_path: dict[str, str] = {}
    for group in groups:
        for path in group.file_list:
            physical_path = _physical_path(path)
            if physical_path in group_by_path:
                raise ValueError(
                    f"source belongs to multiple groups: {physical_path}"
                )
            group_by_path[physical_path] = group.group_id

    selected: list[str] = []
    missing: list[str] = []
    for source in oracle_sources:
        group_id = group_by_path.get(_physical_path(source))
        if group_id is None:
            missing.append(source)
        elif group_id not in selected:
            selected.append(group_id)
    if missing:
        raise ValueError(f"oracle sources are absent from manifests: {missing}")
    return selected


def _oracle_inspection_scope(
    oracle_sources: Sequence[str],
    groups: Sequence[GroupManifest],
    catalog: SourceCatalog,
) -> tuple[list[GroupManifest], SourceCatalog]:
    """Restrict oracle inspection strictly to explicit ground-truth units."""

    sources = list(dict.fromkeys(oracle_sources))
    unit_by_path = {unit.file_path: unit for unit in catalog.units}
    missing = [source for source in sources if source not in unit_by_path]
    if missing:
        raise ValueError(f"oracle sources are absent from catalog units: {missing}")

    source_set = set(sources)
    scoped_units = [
        unit for unit in catalog.units if unit.file_path in source_set
    ]
    physical_paths = {unit.physical_path for unit in scoped_units}
    scoped_catalog = replace(
        catalog,
        files=[
            source
            for source in catalog.files
            if source.physical_path in physical_paths
        ],
        units=scoped_units,
    )

    scoped_groups: list[GroupManifest] = []
    for group in groups:
        member_physical_paths = {
            _physical_path(path) for path in group.file_list
        }
        scoped_paths = [
            source
            for source in sources
            if _physical_path(source) in member_physical_paths
        ]
        if scoped_paths:
            scoped_groups.append(replace(
                group,
                n_files=len({_physical_path(path) for path in scoped_paths}),
                file_list=scoped_paths,
            ))
    return scoped_groups, scoped_catalog


def explore_oracle(
    query: str,
    catalog: SourceCatalog,
    groups: Sequence[GroupManifest],
    cfg: LLMConfig,
    *,
    oracle_sources: Sequence[str],
) -> dict[str, Any]:
    """Inspect exact benchmark GT units without invoking source selection."""
    if not oracle_sources:
        raise ValueError("oracle sources must not be empty")

    started = time.time()
    layer_timing: dict[str, float] = {}

    layer_started = time.time()
    decomposition_tokens = TokenTally()
    analysis_intent = decompose_query(
        query,
        cfg,
        usage_tally=decomposition_tokens,
    )
    needs = list(analysis_intent["needs"])
    layer_timing["l15_decompose"] = round(time.time() - layer_started, 3)

    layer_started = time.time()
    selected_group_ids = _oracle_group_ids(oracle_sources, groups)
    layer_timing["l2_select"] = round(time.time() - layer_started, 3)

    inspection_groups, inspection_catalog = _oracle_inspection_scope(
        oracle_sources,
        groups,
        catalog,
    )

    layer_started = time.time()
    group_need_ids, table_seed_contexts = _attribute_group_needs(
        query,
        needs,
        selected_group_ids,
        inspection_groups,
        inspection_catalog,
    )
    layer_timing["l2_attribute"] = round(time.time() - layer_started, 3)

    layer_started = time.time()
    evidence = inspect_selected_groups(
        query,
        needs,
        selected_group_ids,
        inspection_groups,
        inspection_catalog,
        table_seed_context_by_group=table_seed_contexts,
    )
    evidence["execution_sources"] = list(dict.fromkeys(oracle_sources))
    evidence["execution_units"] = _execution_units(
        evidence["execution_sources"], catalog,
    )
    layer_timing["l3_inspect"] = round(time.time() - layer_started, 3)

    return {
        "mode": "oracle",
        "latency_seconds": round(time.time() - started, 3),
        "layer_timing": layer_timing,
        "n_groups": len(groups),
        "n_candidate_groups": 0,
        "n_selected_groups": len(evidence["selected_group_ids"]),
        "n_execution_sources": len(evidence["execution_sources"]),
        "n_execution_units": len(evidence["execution_units"]),
        "analysis_intent": analysis_intent,
        "needs": needs,
        "candidate_group_ids": [],
        "group_need_ids": group_need_ids,
        **evidence,
        "token_usage": decomposition_tokens.to_dict(),
    }


class _OracleRuntime(Runtime):
    def _stage_dataset(self, source, workspace):
        _copy_oracle_subset(source, workspace, self.source_index, self._selected_sources)

    def _create_state(self, question, workspace, cfg):
        state = super()._create_state(question, workspace, cfg)
        state._source_index = _scope_source_index(self.source_index, self._selected_sources)
        state.discovered_files = list(self._selected_sources)
        return state

    def _explore(self, question, catalog, cfg):
        return explore_oracle(
            question, catalog, self.groups, cfg,
            oracle_sources=self._selected_sources,
        )


class RADAROracle(RADAR):
    _runtime_class = _OracleRuntime

    def serve_query(self, query, query_id="", subset_files=None, benchmark=None):
        if not subset_files:
            raise RuntimeError(
                "RADAROracle requires benchmark data_sources; refusing ordinary retrieval"
            )
        if self.agent.source_index is None:
            raise RuntimeError("RADAROracle source index is not initialized")
        runtime = copy(self.agent)
        runtime._selected_sources = _resolve_oracle_sources(runtime.source_index, subset_files)
        return self._response(self._run(query, query_id, runtime=runtime))
