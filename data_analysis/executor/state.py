"""Execution state, observations, and failures for a single analysis."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def _is_quotable_identifier(name: str) -> bool:
    """Check whether a name can be double-quoted without escaping."""
    if not name:
        return False
    return not any(c in name for c in '"\x00\r\n')



@dataclass
class TableInfo:
    """Description of a table already loaded into DuckDB (visible to agent)."""
    duckdb_name: str
    source_path: str = ""
    columns: list[tuple[str, str]] = field(default_factory=list)  # [(col, type), ...]
    sample_rows: list[dict] = field(default_factory=list)
    row_count: int = -1
    src_files: list[str] = field(default_factory=list)
    # "sample" previews a source table. Query and Python results use
    # "complete", "sampled", or "unavailable" to describe coverage.
    observation_mode: str = "sample"
    observation_note: str = ""

    def short_repr(self, max_cols: int = 24, max_sample: int = 2,
                   max_val_chars: int = 60) -> str:
        # Keep every column name visible even when types and row samples are truncated.
        complete_observation = self.observation_mode == "complete"
        column_limit = len(self.columns) if complete_observation else max_cols
        typed_cols = self.columns[:column_limit]
        col_str = ", ".join(f"{c[0]!r}:{c[1]}" for c in typed_cols)
        extra_names = [c[0] for c in self.columns[column_limit:]]
        if extra_names:
            col_str += f", + {len(extra_names)} more cols: " + ", ".join(extra_names)
        dq = getattr(self, "loader_data_quality", None) or {}
        head_extra = ""
        distinct = dq.get("distinct_count") if isinstance(dq, dict) else None
        if distinct is not None and self.row_count and distinct < self.row_count:
            head_extra = f", {distinct} distinct"
        lines = [f'{self.duckdb_name} ({self.row_count} rows{head_extra}): {col_str}']
        if complete_observation:
            lines.append(
                f"  observation: complete "
                f"({len(self.sample_rows)}/{self.row_count} rows shown)"
            )
            for row in self.sample_rows:
                lines.append(f"  row: {row}")
        elif self.observation_mode == "sampled":
            lines.append(
                f"  observation: sampled "
                f"({len(self.sample_rows)}/{self.row_count} rows shown)"
            )
            for row in self.sample_rows:
                trimmed = {
                    k: (s[:max_val_chars] + " …" if len(s := str(v)) > max_val_chars else s)
                    for k, v in list(row.items())[:max_cols]
                }
                lines.append(f"  sampled row: {trimmed}")
            lines.append(
                "  ⚠ " + (self.observation_note or "partial sample; not full-domain proof")
            )
        elif self.observation_mode == "unavailable":
            lines.append(
                "  ⚠ " + (
                    self.observation_note
                    or "query_result_too_large_to_observe; no rows shown"
                )
            )
        else:
            for row in self.sample_rows[:max_sample]:
                trimmed = {
                    k: (s[:max_val_chars] + " …" if len(s := str(v)) > max_val_chars else s)
                    for k, v in list(row.items())[:max_cols]
                }
                lines.append(f"  sample: {trimmed}")
        issues = getattr(self, "loader_issues", None) or []
        for it in issues[:3]:
            if it == "empty_table":
                lines.append("  ⚠ table is empty")
            elif isinstance(it, str):
                lines.append(f"  ⚠ {it}")
        if isinstance(dq, dict):
            null_cols = dq.get("null_columns") or []
            if null_cols:
                bits = [f'"{c}" {pct}% NULL' for c, pct in null_cols[:3]]
                lines.append(f"  ⚠ high nulls: {', '.join(bits)}")
            total_rows = dq.get("total_rows") or []
            if total_rows:
                bits = [f'"{c}" has {n} total/summary rows' for c, n in total_rows[:2]]
                lines.append(f"  ⚠ {'; '.join(bits)}  (filter these out before SUM)")
            num_as_text = dq.get("numeric_as_text") or []
            for cname, frac, sentinels in num_as_text[:4]:
                tail = (f"; non-numeric sentinels: {sentinels}"
                        if sentinels else "")
                lines.append(
                    f'  ⚠ "{cname}" is VARCHAR but ~{int(frac * 100)}% numeric '
                    f"— use TRY_CAST(strip $,% first), not CAST{tail}"
                )
            date_as_text = dq.get("date_as_text") or []
            for cname, sample in date_as_text[:3]:
                lines.append(
                    f'  ⚠ "{cname}" is date stored as VARCHAR (e.g. {sample!r}) '
                    f"— TRY_STRPTIME/TRY_CAST before date filter/sort/EXTRACT"
                )
            # Mark clipped enum values so they cannot be mistaken for complete SQL literals.
            col_distinct = dq.get("col_distinct") or {}
            for cname, vals in list(col_distinct.items())[:4]:
                parts = []
                for v in vals[:10]:
                    s = str(v)
                    trimmed = (s[:35] + " …") if len(s) > 35 else s
                    parts.append(f"{trimmed!r}")
                vals_s = ", ".join(parts)
                lines.append(f'  values "{cname}": {vals_s}')
        return "\n".join(lines)


def _format_source_hint(info: "TableInfo") -> str:
    """Append ' <- path' after `[alias]` when rendering a source table, so the
    agent can map an original file path (its "business name") to the loaded
    alias ("system name").

    Priority:
      1. `src_files` non-empty (UnionScan/glob with the full list) -> list form
      2. fallback `source_path` (single-file Scan) -> render as single file
         without splitting. (A filename like
         `"report, summary.csv"` contains `", "`; a naive split would turn it
         into "2 files: ... +1 more" and mislead the agent about file distribution.)

    - Single file: ` <- {path}`
    - Multi-file (src_files): ` <- {n} files: {first} +{n-1} more`.
      Explicit `+N more` is less ambiguous than `, ...`, so the agent does not
      mistake the union for just `first`.
    - Intermediate / no source_path: returns '' (caller falls back to original).

    Why `<-` (rendered as the unicode arrow): cannot be parsed as JSON op-args
    syntax; the prompt already uses unicode markers (⚠, etc.); visually it
    separates source-name from the trailing duckdb metadata more clearly than
    two paren groups `(from ...) (N rows)`.
    """
    sp = (info.source_path or "").strip()
    if not sp or sp.startswith("("):
        return ""
    src_files = list(getattr(info, "src_files", None) or [])
    if src_files:
        if len(src_files) == 1:
            return f" ← {src_files[0]}"
        return f" ← {len(src_files)} files: {src_files[0]} +{len(src_files) - 1} more"
    # Single-file Scan: source_path is the file path, do not split.
    return f" ← {sp}"


@dataclass
class ScanSource:
    """The loaded source can serve several column selections without reparsing."""
    alias: str
    loader_info: dict
    signature: tuple
    relation_oid: int | None
    first_projection: tuple[str, ...] = ()
    last_scan: tuple[tuple[str, ...], int] | None = None


@dataclass
class IntermResult:
    """Intermediate result produced by one operator execution."""
    duckdb_name: str = ""
    scalar: Any = None
    columns: list[tuple[str, str]] = field(default_factory=list)
    row_count: int = -1
    physical_kind: str = ""
    specialist_trace: list[dict] = field(default_factory=list)
    # Full SQL successfully executed by DuckDB; it may differ from op.sql.
    executed_sql: str = ""
    # Runtime-generated file observations for files written by this operation;
    # these are not LLM declarations.
    artifact_observations: list[dict] = field(default_factory=list)
    # Raw environment feedback from the Python cell; total_chars records
    # whether the output was truncated.
    stdout: str = ""
    stderr: str = ""
    stdout_total_chars: int = 0
    stderr_total_chars: int = 0
    value_observed: bool = False
    bash_exit_code: int | None = None
    bash_output: str = ""
    bash_output_total_chars: int = 0
    bash_output_path: str = ""
    # dict form: {col_name: {distinct_n, null_pct, top_values, min, max, pattern, dtype}}.
    probe_meta: dict = field(default_factory=dict)
    discover_files: list[str] = field(default_factory=list)
    # Path/glob enumeration metadata. Semantic retrieval leaves total=-1.
    discover_total_matches: int = -1
    discover_enumeration_complete: bool = False
    discover_reused: bool = False
    result_type: str = field(default="", repr=False)



@dataclass
class StructuredFailure:
    """Failure details and repair attempts available to the next agent turn."""
    kind: str
    step_idx: int
    op_repr: str = ""
    error_brief: str = ""
    error_detail: str = ""
    suggestion: str = ""
    last_sql: str = ""
    specialist_trace: list[dict] = field(default_factory=list)
    upstream_schema: str = ""       # Upstream column list specialist saw at start
    specialist_giveup: bool = False

    def to_prompt_block(self) -> str:
        tag = self.kind.upper()
        if self.specialist_giveup:
            tag += "/GIVEUP"
        line = f"[step {self.step_idx}] {tag}"
        if self.op_repr:
            line += f"  {self.op_repr}"
        out = [line]
        if self.error_brief:
            out.append(f"  └─ {self.error_brief[:300]}")
        if self.error_detail:
            out.append("     execution observation:")
            out.extend(
                f"       {line}"
                for line in self.error_detail.splitlines()
            )
        if self.upstream_schema:
            out.append(f"     upstream saw: {self.upstream_schema[:250]}")
        if self.specialist_trace:
            for t in self.specialist_trace[-2:]:
                turn = t.get("turn", "?")
                phase = t.get("phase")
                if phase == "api_error":
                    out.append(f"     ✗ t{turn} api_error: {str(t.get('error',''))[:160]}")
                elif phase == "giveup":
                    out.append(f"     ✗ t{turn} GIVEUP: {str(t.get('reason',''))[:160]}")
                elif phase == "no_tool_call":
                    out.append(f"     ✗ t{turn} no_tool_call: {str(t.get('content',''))[:160]}")
                else:
                    ok = t.get("ok")
                    mark = "✓" if ok else "✗"
                    tool = t.get("tool", "?")
                    payload = str(t.get("payload") or "")[:150]
                    result = str(t.get("result") or "")[:150]
                    out.append(f"     {mark} t{turn} {tool}({payload}) → {result}")
        if self.last_sql:
            out.append(f"     last_sql: {self.last_sql[:200]}")
        if self.suggestion:
            out.append(f"     hint: {self.suggestion[:200]}")
        return "\n".join(out)



@dataclass
class ExplainHint:
    step_idx: int
    op_kind: str
    applied_rewrites: list[dict] = field(default_factory=list)



@dataclass
class TrajectoryStep:
    step_idx: int
    op: Any                         # LogicalOp subclass instance (with fields)
    op_kind: str
    success: bool
    result: IntermResult | None = None
    physical_kind: str = ""
    duration_ms: float = 0.0
    rationale: str = ""
    specialist_trace: list[dict] = field(default_factory=list)

    def short_repr(self) -> str:
        head = f"step {self.step_idx}  {self.op_kind}"
        if self.op_kind == "Bash" and self.result is not None:
            command = str(getattr(self.op, "command", "") or "")
            command_label = "  command:"
            if len(command) > 6000:
                command_label = f"  command (truncated; 6000/{len(command)} chars shown):"
                command = command[:6000]
            lines = [head, command_label, command]
            lines.append(
                "  tool_result" + (" (error):" if not self.success else ":")
            )
            lines.append(self.result.bash_output)
            return "\n".join(lines)
        if self.success and self.result:
            if self.op_kind == "Probe" and isinstance(self.result.scalar, str):
                head += "\n" + self.result.scalar
            elif self.result.artifact_observations:
                lines = [head]
                for obs in self.result.artifact_observations:
                    lines.append(
                        f"  artifact_written: {obs.get('path', '')} "
                        f"({obs.get('bytes', 0)} bytes, format={obs.get('format', 'file')})"
                    )
                    if "columns" in obs:
                        rows = obs.get("rows") or []
                        lines.append(f"  columns: {obs['columns']}")
                        if obs.get("observation_mode") == "complete":
                            lines.append(
                                f"  observation: complete "
                                f"({len(rows)}/{obs.get('row_count', -1)} rows shown)"
                            )
                            lines.extend(f"  row: {row}" for row in rows)
                        elif obs.get("observation_mode") == "sampled":
                            lines.append(
                                f"  observation: sampled "
                                f"({len(rows)}/{obs.get('row_count', -1)} rows shown)"
                            )
                            for row in rows:
                                trimmed = {
                                    k: (s[:60] + " …" if len(s := str(v)) > 60 else s)
                                    for k, v in list(row.items())[:24]
                                }
                                lines.append(f"  sampled row: {trimmed}")
                            if obs.get("observation_note"):
                                lines.append(f"  ⚠ {obs['observation_note']}")
                        elif obs.get("observation_note"):
                            lines.append(f"  ⚠ {obs['observation_note']}")
                    elif obs.get("row_count", -1) >= 0:
                        lines.append(f"  rows written: {obs['row_count']}")
                    if obs.get("profile_error"):
                        lines.append(f"  ⚠ artifact profile failed: {obs['profile_error']}")
                head = "\n".join(lines)
            elif (
                self.op_kind == "Python" and self.result.value_observed
                and not self.result.duckdb_name
            ):
                value = str(self.result.scalar)
                if len(value) <= 32 * 1024:
                    head += f" → result (complete)={value}"
                else:
                    head += (
                        " → python_result_too_large_to_observe; "
                        "no partial value shown"
                    )
            elif self.result.scalar is not None:
                _s = str(self.result.scalar)
                head += f" → scalar={(_s[:60] + ' …') if len(_s) > 60 else _s}"
            elif self.result.duckdb_name:
                head += f" → {self.result.duckdb_name} ({self.result.row_count} rows)"
            if self.op_kind == "Python":
                if (
                    self.result.artifact_observations
                    and self.result.value_observed
                    and not self.result.duckdb_name
                ):
                    value = str(self.result.scalar)
                    if len(value) <= 32 * 1024:
                        head += f"\n  result (complete)={value}"
                    else:
                        head += (
                            "\n  python_result_too_large_to_observe; "
                            "no partial value shown"
                        )
                stream_lines = []
                for name, value, total_chars in (
                    ("stdout", self.result.stdout, self.result.stdout_total_chars),
                    ("stderr", self.result.stderr, self.result.stderr_total_chars),
                ):
                    if not value:
                        continue
                    if len(value) == total_chars:
                        status = "complete"
                    else:
                        status = (
                            f"truncated; {len(value)}/{total_chars} chars shown"
                        )
                    stream_lines.append(f"  {name} ({status}):")
                    stream_lines.extend(
                        f"    {line}" for line in value.splitlines()
                    )
                if stream_lines:
                    head += "\n" + "\n".join(stream_lines)
                elif (
                    not self.result.value_observed
                    and not self.result.artifact_observations
                    and not self.result.duckdb_name
                ):
                    head += (
                        " → execution completed; no observable output"
                    )
        elif not self.success:
            head += " → FAILED"
        return head




def _explain_inline_lines(hint: "ExplainHint") -> list[str]:
    """Render optimizer rewrites as inline trajectory rows.

    Motivation: the standalone EXPLAIN section is mostly redundant with the
    Trajectory / Recent failures sections (step/op/status repeated). The
    genuinely useful piece is the `applied_rewrites` annotation. Inlining
    these next to each trajectory step gives higher information density —
    the LLM can see at each step whether it was rewritten / cache-hit.

    Returns a list of formatted lines (each prefixed with `  └ `). Empty list
    means no annotations.
    """
    out: list[str] = []
    for r in (hint.applied_rewrites or []):
        rid = r.get("rule", "?")
        act = r.get("action", "") or r.get("reason", "")
        out.append(f"  └ [REWRITE-{rid}] {act}")
    return out


def _discover_new_count(
    step: "TrajectoryStep",
    prior_steps: "list[TrajectoryStep]",
) -> int | None:
    """Count new Discover paths. Zero means no new paths were found.

    Return None when the step has no recorded path list.
    """
    if step.op_kind != "Discover" or step.result is None:
        return None
    files = getattr(step.result, "discover_files", None)
    if files is None:
        return None
    seen: set[str] = set()
    for prior in prior_steps:
        if prior.op_kind != "Discover" or prior.result is None:
            continue
        seen.update(getattr(prior.result, "discover_files", []) or [])
    return sum(1 for f in files if f not in seen)


def _discover_result_tail(
    step: "TrajectoryStep",
    prior_steps: "list[TrajectoryStep]",
) -> str:
    """Render Discover progress, with scoped completeness for path listings."""
    new_n = _discover_new_count(step, prior_steps)
    if new_n is None:
        return ""

    result = step.result
    total = getattr(result, "discover_total_matches", -1) if result else -1
    if total < 0:
        return f"  → {new_n} new"

    if getattr(result, "discover_reused", False):
        return (
            f"  → same path pattern already enumerated: "
            f"{total} matched; {new_n} new; refine the pattern to view "
            f"a different subset"
        )
    if getattr(result, "discover_enumeration_complete", False):
        return (
            f"  → path enumeration complete for this pattern: "
            f"{total} matched; {new_n} new; file contents not inspected"
        )
    return (
        f"  → path enumeration truncated: {total} matched; "
        f"{len(result.discover_files)} returned; refine the pattern"
    )


def _op_args_tail(s: "TrajectoryStep") -> str:
    """Render op-specific args tail for full-detail trajectory rows (L0).

    Lives outside the class because render_trajectory is the only consumer,
    and keeping it free-standing avoids the awkward routing through
    self.trajectory.
    """
    op = s.op
    kind = s.op_kind
    try:
        if kind == "Discover":
            return f"  query={getattr(op, 'query', '')[:60]!r}"
        if kind == "Scan":
            return f"  file={getattr(op, 'file', '')[-40:]}"
        if kind == "UnionScan":
            files = list(getattr(op, 'files', []))
            return f"  files=[{len(files)}: {files[0][-30:] if files else ''}, ...]"
        if kind == "Query":
            sql = (
                getattr(s.result, "executed_sql", "")
                if s.result is not None else ""
            ) or getattr(op, 'sql', '') or ''
            body = "\n".join(f"    {line}" for line in sql.splitlines())
            return f"\n  executed_sql (complete):\n{body}"
        if kind == "Python":
            code = getattr(op, 'code', '') or ''
            body = "\n".join(f"    {line}" for line in code.splitlines())
            return f"\n  executed_code (complete):\n{body}"
        if kind == "Answer":
            return (f"  result_type={op.result_type!r}, "
                    f"result={op.result!r}")
    except Exception:
        pass
    return ""


@dataclass
class Need:
    """Sub-need extracted from the question; Discover/Inspect use it to assess coverage."""
    text: str
    required_fields: list[str] = field(default_factory=list)



@dataclass
class ExecBudget:
    # One step represents one executed main-loop op.
    max_steps: int = 25
    max_total_tokens: int = 0           # 0 = unlimited tokens; max_steps still applies
    max_latency_sec: float = 1200.0



@dataclass
class ExecState:
    """State shared by the agent and operators throughout one query."""
    question: str
    dataset_dir: str = "."
    data_lake_id: str = "default"
    source_dir: str | None = field(default=None, kw_only=True, repr=False)

    conn: Any = None                                          # DuckDB connection

    needs: list[Need] = field(default_factory=list)
    analysis_intent: dict = field(default_factory=dict)
    explore_evidence: dict = field(default_factory=dict)
    discovered_files: list[str] = field(default_factory=list)
    explore_trace: dict = field(default_factory=dict)

    loaded_tables: dict[str, TableInfo] = field(default_factory=dict)  # alias -> info
    scan_sources: dict[str, ScanSource] = field(default_factory=dict, init=False, repr=False)
    intermediates: dict[int, IntermResult] = field(default_factory=dict)  # step_idx -> result

    trajectory: list[TrajectoryStep] = field(default_factory=list)
    query_reuse_start: int = field(default=0, init=False, repr=False)
    # Keep the complete failure audit history in failures. Prompts and hints
    # read only the unresolved suffix so old errors do not masquerade as the
    # previous step's error forever.
    failures: list[StructuredFailure] = field(default_factory=list)
    _active_failure_from: int = field(default=0, init=False, repr=False)
    explain_hints: list[ExplainHint] = field(default_factory=list)
    # Pending rewrite vouchers: rules append on POST_EMIT reject; the next
    # _append_explain_hint call drains them into the new hint's applied_rewrites.
    # Each dict: {"rule": "r4", "action": "...", "reason": "..."}.
    pending_rewrites: list[dict] = field(default_factory=list)
    # RADAR_TRACE_LLM_IO controls per-turn response and tool-call records.
    agent_llm_calls: list[dict] = field(default_factory=list)
    last_answer: Any = None
    finished_reason: str = ""

    budget: ExecBudget = field(default_factory=ExecBudget)
    started_at: float = field(default_factory=time.time)
    total_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    # Cached input tokens reported by model providers across query stages.
    total_cached_input_tokens: int = 0


    def append_step(self, op: Any, op_kind: str, success: bool,
                    result: IntermResult | None = None,
                    physical_kind: str = "", duration_ms: float = 0.0,
                    rationale: str = "",
                    specialist_trace: list[dict] | None = None) -> int:
        idx = len(self.trajectory)
        if specialist_trace is not None:
            spec_trace = list(specialist_trace)
        else:
            spec_trace = list(result.specialist_trace) if result is not None else []
        self.trajectory.append(TrajectoryStep(
            step_idx=idx, op=op, op_kind=op_kind,
            success=success, result=result, physical_kind=physical_kind,
            duration_ms=duration_ms,
            rationale=rationale, specialist_trace=spec_trace,
        ))
        if success:
            # An empty Query result is a same-step warning: execution succeeded
            # but the semantics still need attention. Keep it while moving
            # earlier failures back into audit history. Other successful ops
            # end the active failure state like a normal tool transcript.
            same_step_warnings = [
                i for i in range(self._active_failure_from, len(self.failures))
                if self.failures[i].step_idx == idx
                and self.failures[i].kind == "query_empty_result"
            ]
            self._active_failure_from = (
                same_step_warnings[0]
                if same_step_warnings else len(self.failures)
            )
        if success and result is not None:
            self.intermediates[idx] = result
        return idx

    def add_failure(self, kind: str, op_repr: str, error_brief: str,
                    error_detail: str = "", suggestion: str = "",
                    step_idx: int | None = None,
                    last_sql: str = "",
                    specialist_trace: list[dict] | None = None,
                    upstream_schema: str = "",
                    specialist_giveup: bool = False) -> None:
        self.failures.append(StructuredFailure(
            kind=kind,
            step_idx=step_idx if step_idx is not None else len(self.trajectory),
            op_repr=op_repr,
            error_brief=error_brief,
            error_detail=error_detail,
            suggestion=suggestion,
            last_sql=last_sql,
            specialist_trace=specialist_trace or [],
            upstream_schema=upstream_schema,
            specialist_giveup=specialist_giveup,
        ))

    def active_failures(self) -> list[StructuredFailure]:
        """Failures not yet superseded by a later successful operation.

        `failures` remains append-only for trace/debug parity with coding-agent
        transcripts. Prompt-time recovery advice consumes only this active
        suffix, so resolved errors are historical context rather than current
        instructions.
        """
        return self.failures[self._active_failure_from:]

    def add_table(self, alias: str, info: TableInfo, *, wrote_relation: bool = True) -> None:
        # An old result or one of its inputs can now refer to different rows.
        # Exclude the writer as well: it may have read the relation it replaced.
        written = {alias.lower()}
        if wrote_relation:
            written.add(info.duckdb_name.lower())
        if any(
            key.lower() in written or table.duckdb_name.lower() in written
            for key, table in self.loaded_tables.items()
        ):
            self.query_reuse_start = len(self.trajectory) + 1
        self.loaded_tables[alias] = info
        # Register the displayed alias as a view so SQL can use either table name.
        try:
            duckdb_name = (info.duckdb_name or "").strip()
            if (alias and duckdb_name and alias != duckdb_name
                    and self.conn is not None
                    and _is_quotable_identifier(alias)):
                self.conn.execute(
                    f'CREATE OR REPLACE VIEW "{alias}" AS '
                    f'SELECT * FROM "{duckdb_name}"'
                )
        except Exception:
            # Queries can still reference the table by its DuckDB name.
            pass

    def tokens_left(self) -> int:
        if self.budget.max_total_tokens <= 0:
            return 10**9
        return max(0, self.budget.max_total_tokens - self.total_tokens)

    def time_left(self) -> float:
        return max(0.0, self.budget.max_latency_sec - (time.time() - self.started_at))

    def render_loaded_tables(self) -> str:
        """Render source and intermediate tables with their observations.

          Source tables (produced by Scan/UnionScan):
              ALWAYS full short_repr — sample + loader issues + data_quality
              warnings. The agent needs real column values/dtypes to write SQL.
          Intermediate tables (produced by Query/Python):
              ALWAYS retain the complete runtime observation. This mirrors a
              tool transcript: later turns can audit every earlier result.
        """
        if not self.loaded_tables:
            return "(no tables loaded yet)"

        def _is_source(info: TableInfo) -> bool:
            sp = info.source_path or ""
            return bool(sp) and not sp.startswith("(")

        sources, intermediates = [], []
        for alias, info in self.loaded_tables.items():
            (sources if _is_source(info) else intermediates).append((alias, info))

        lines: list[str] = []

        if sources:
            lines.append(f"-- Source tables ({len(sources)}, all with sample):")
            for alias, info in sources:
                src_hint = _format_source_hint(info)
                lines.append(f"[{alias}]{src_hint} {info.short_repr()}")

        if intermediates:
            lines.append(f"\n-- Intermediate tables ({len(intermediates)}):")
            for alias, info in intermediates:
                lines.append(f"[{alias}] {info.short_repr()}")
        return "\n\n".join(lines)

    def render_trajectory(
        self, keep_full: int = 3, keep_medium: int = 5,
    ) -> str:
        """Render every Query/Python program in full and compact other ops.

          Query/Python at every age       : full executed program + observed result
          L0 (latest keep_full other ops) : head + op args tail + inline EXPLAIN
          L1 (next keep_medium steps)     : head only + short Discover query + inline EXPLAIN
          L2 (all older other ops)        : minimal head (keeps -> table / scalar / FAILED;
                                            Discover keeps short query + new count)

        Query/Python history is intentionally append-only, matching a coding
        agent transcript. Applied rewrites are inlined per step. Discover at
        every tier carries `-> N new` so the LLM sees search saturation.
        """
        if not self.trajectory:
            return "(no steps yet)"

        steps = self.trajectory
        window = steps

        n_win = len(window)
        full_start = max(0, n_win - keep_full)
        medium_start = max(0, n_win - keep_full - keep_medium)

        explain_by_idx = {h.step_idx: h for h in self.explain_hints}

        def _discover_extra(s: "TrajectoryStep", abs_idx: int) -> str:
            """Discover-only: returns `query='...' -> N new` suffix so the LLM
            sees what it has searched / whether the search is exhausted.
            abs_idx = step's global position in self.trajectory, used for
            incremental new-file count."""
            if s.op_kind != "Discover":
                return ""
            q = (getattr(s.op, "query", "") or "").strip()
            tail = f"  query={q[:40]!r}" if q else ""
            return tail + _discover_result_tail(s, self.trajectory[:abs_idx])

        def _l2_head(s: "TrajectoryStep") -> str:
            """L2 head: maximally compressed but keeps produced alias / scalar /
            FAILED so the LLM can relate it back to the Loaded tables section."""
            head = f"step {s.step_idx}  {s.op_kind}"
            if not s.success:
                return head + " ✗"
            if s.result is None:
                return head
            if s.op_kind == "Probe":
                return head
            if s.result.duckdb_name:
                return f"{head} → {s.result.duckdb_name[-24:]}"
            if s.result.scalar is not None:
                sc = str(s.result.scalar)[:30]
                return f"{head} → scalar={sc}"
            return head

        lines = []
        for i, s in enumerate(window):
            abs_idx = i
            if s.op_kind in ("Query", "Python"):
                lines.append(s.short_repr() + _op_args_tail(s))
                h = explain_by_idx.get(s.step_idx)
                if h is not None:
                    lines.extend(_explain_inline_lines(h))
                continue
            if i < medium_start:
                if s.op_kind == "Discover":
                    lines.append(f"step {s.step_idx}  Discover{_discover_extra(s, abs_idx)}")
                else:
                    lines.append(_l2_head(s))
            elif i < full_start:
                if s.op_kind == "Discover":
                    lines.append(f"step {s.step_idx}  Discover{_discover_extra(s, abs_idx)}")
                else:
                    lines.append(s.short_repr())
                h = explain_by_idx.get(s.step_idx)
                if h is not None:
                    lines.extend(_explain_inline_lines(h))
            else:
                base = s.short_repr() + _op_args_tail(s)
                if s.op_kind == "Discover":
                    base += _discover_result_tail(s, self.trajectory[:abs_idx])
                lines.append(base)
                h = explain_by_idx.get(s.step_idx)
                if h is not None:
                    lines.extend(_explain_inline_lines(h))
        return "\n".join(lines)

    def render_recent_failures(self, max_n: int = 2) -> str:
        """Render the most recent active failures plus a collapsed summary.

        Long traces tend to accumulate 4-5 entries in Recent failures, each
        with last_sql / specialist_trace ~ 600 chars; rendering all of them
        re-reads ~3K user-side tokens per turn. The LLM really needs the
        latest 1-2 in full (just-happened brief / column-name errors) plus
        a kind-count rollup for older ones (so it knows whether the same
        error class repeats).

        Render format:
          ... 3 earlier failures: query_exec_failed ×2, type_error ×1
          [step 4] QUERY_EXEC_FAILED  Query(...)
            └─ ...
          [step 5] QUERY_EXEC_FAILED  Query(...)
            └─ ...
        """
        failures = self.active_failures()
        if not failures:
            return "(none)"
        if len(failures) <= max_n:
            return "\n".join(f.to_prompt_block() for f in failures)
        older = failures[:-max_n]
        recent = failures[-max_n:]
        # Count by kind (stable order: first-seen listed first).
        seen: list[str] = []
        counts: dict[str, int] = {}
        for f in older:
            k = f.kind or "unknown"
            if k not in counts:
                seen.append(k)
            counts[k] = counts.get(k, 0) + 1
        bits = ", ".join(f"{k} ×{counts[k]}" for k in seen)
        head = f"... {len(older)} earlier failures: {bits}"
        return "\n".join([head] + [f.to_prompt_block() for f in recent])

    def loaded_source_paths(self) -> set[str]:
        """Set of all original file paths already Scanned / UnionScanned into loaded_tables.

        Used by the render layer to dedup — Discovered files do not need to
        repeat already-loaded files (Loaded tables already has the schema).

        Priority:
          1. `src_files` non-empty (UnionScan/glob's full list) -> direct union.
          2. fallback single-file Scan: `source_path` is the file path —
             added as a single entry, NOT split (filenames may legitimately
             contain `", "` which a naive split would shred, leaving the
             dedup set missing the real path).
          3. Paths starting with '(' (e.g. '(query)') are intermediate tables,
             not original files.

        Fully symmetric with `_format_source_hint` so the render and dedup
        layers agree on what "already loaded" means for any TableInfo.
        """
        out: set[str] = set()
        for info in self.loaded_tables.values():
            src_files = getattr(info, "src_files", None) or []
            if src_files:
                out.update(sf for sf in src_files if sf)
                continue
            sp = getattr(info, "source_path", "") or ""
            if sp and not sp.startswith("("):
                out.add(sp)
        return out

    def render_explore_evidence(self) -> str:
        if not self.explore_evidence:
            return ""
        from .explore_evidence import render_explore_evidence
        return render_explore_evidence(self.explore_evidence)
