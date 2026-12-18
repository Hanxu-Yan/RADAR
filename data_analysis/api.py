"""Public dataset preparation and question-answering API."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import re
import shutil
import tempfile
from time import monotonic
import traceback
from typing import Any, Sequence
from uuid import uuid4

from ._streams import diagnostic_stderr
from .config import LLMConfig
from .executor.context import make_default_conn
from .executor.state import ExecBudget, ExecState, Need
from .exploration.catalog.manifest import build_group_manifests
from .exploration.catalog.source_catalog import SourceCatalog, load_source_catalog
from .exploration.runtime import explore
from .exploration.source_card import build_source_cards, source_card_cache_path
from .llm_trace import llm_trace_session, llm_trace_stage
from .operators.physical.discover import build_source_index
from .optimizer.rule import RULE_LAYERS, default_engine
from .planning.agent import AgentConfig, run_agent
from .reporting import atomic_json_dump, build_trace
from .runtime_settings import ModelSettings, model_settings
from .terminal import cached_source_map, phase, query_summary


@dataclass
class AnalysisResult:
    """Answer, durable output paths, resource usage, and execution evidence.

    ``result_type`` describes the final answer after question-directed formatting.
    """

    answer: Any = None
    query_id: str = ""
    result_type: str = ""
    finished_reason: str = ""
    error: str | None = None
    artifacts: list[Path] = field(default_factory=list)
    token_usage: dict[str, int] = field(default_factory=dict)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)
    trace_path: Path | None = None
    workspace: Path | None = None


class RADAR:
    """Prepare a local data directory once and answer independent questions.

    Explicit model settings apply to exploration, the main agent, and operator
    specialists. Omitted settings follow the existing environment configuration.
    Each query stages a fresh copy of the inputs. This is file lifecycle
    management, not a security sandbox.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_steps: int | None = None,
        max_latency_sec: float | None = None,
        max_total_tokens: int = 0,
        output_dir: str | os.PathLike | None = None,
        disabled_rule_layers: Sequence[str] | None = None,
        verbose: bool = False,
    ) -> None:
        self._model_settings = ModelSettings(api_key, base_url, model)
        self.max_steps = int(
            max_steps if max_steps is not None else os.environ.get("AGENT_MAX_STEPS", "25")
        )
        self.max_latency_sec = float(
            max_latency_sec if max_latency_sec is not None
            else os.environ.get("AGENT_MAX_LATENCY_SEC", "1200")
        )
        self.max_total_tokens = int(max_total_tokens)
        if self.max_steps < 1 or self.max_latency_sec <= 0 or self.max_total_tokens < 0:
            raise ValueError("Steps and latency must be positive; token limit must be nonnegative")
        layers = (
            disabled_rule_layers if disabled_rule_layers is not None
            else os.environ.get("RULE_ABLATE", "").split(",")
        )
        self._disabled_layers = tuple(layer.strip() for layer in layers if layer.strip())
        unknown = set(self._disabled_layers) - set(RULE_LAYERS)
        if unknown:
            raise ValueError(f"Unknown rule layers: {sorted(unknown)}")
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else None
        self.verbose = verbose
        self.dataset_directory: str | None = None
        self.catalog: SourceCatalog | None = None
        self.groups = []
        self.source_index: dict | None = None
        self.source_records: dict = {}

    def process_dataset(self, dataset_directory: str | os.PathLike) -> None:
        """Build reusable source metadata; replace the previously prepared dataset."""
        source = Path(dataset_directory).expanduser().resolve(strict=True)
        if not source.is_dir():
            raise NotADirectoryError(source)
        if self.output_dir is not None and self.output_dir.is_relative_to(source):
            raise ValueError("output_dir must be outside the input data directory")
        card_path = source_card_cache_path(str(source))
        cached = card_path.is_file()
        if not cached:
            card_path = build_source_cards(str(source), verbose=self.verbose)
        catalog = load_source_catalog(str(source), card_path)
        groups = build_group_manifests(catalog.files)
        source_index = build_source_index(catalog.units)
        source_records = {
            record.file_path: record for record in [*catalog.files, *catalog.units]
        }
        self.dataset_directory = str(source)
        self.catalog = catalog
        self.groups = groups
        self.source_index = source_index
        self.source_records = source_records
        if cached and self.verbose:
            cached_source_map(len(catalog.files))

    def query(
        self,
        question: str,
        *,
        query_id: str | None = None,
        workspace_dir: str | os.PathLike | None = None,
    ) -> AnalysisResult:
        """Run the complete analysis pipeline and return a structured result.

        By default the temporary workspace is removed after committed artifacts
        are copied to durable storage. With ``workspace_dir``, the caller owns
        the staged directory and its cleanup; the path must not already exist.
        This supports applications that post-process generated files.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if self.dataset_directory is None or self.catalog is None:
            raise RuntimeError("Call process_dataset() before query()")
        source = Path(self.dataset_directory).resolve(strict=True)
        query_id = str(query_id or uuid4().hex)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", query_id).strip("._")[:100] or "query"
        run_name = f"{safe_id}-{uuid4().hex[:12]}"
        started = monotonic()

        with model_settings(self._model_settings), llm_trace_session(query_id=query_id):
            cfg = replace(AgentConfig.from_env(), max_steps=self.max_steps)
            if workspace_dir is not None:
                workspace = Path(workspace_dir).expanduser().resolve()
                if workspace.is_relative_to(source) or source.is_relative_to(workspace):
                    raise ValueError("workspace_dir must not overlap the input data directory")
                if workspace.exists():
                    raise FileExistsError(workspace)
                self._stage_dataset(source, workspace)
                result = self._query_in_workspace(question, query_id, source, workspace, cfg)
                result.workspace = workspace
            else:
                with tempfile.TemporaryDirectory(prefix="radar-") as temporary:
                    workspace = Path(temporary) / "workspace"
                    self._stage_dataset(source, workspace)
                    result = self._query_in_workspace(question, query_id, source, workspace, cfg)
                    self._preserve_artifacts(result, workspace, run_name)

        if self.output_dir is not None:
            trace_path = self.output_dir / run_name / "trace.json"
            try:
                atomic_json_dump(trace_path, result.trace, ensure_ascii=False, indent=2)
                result.trace_path = trace_path
            except Exception:
                if self.verbose:
                    traceback.print_exc(file=diagnostic_stderr())
        if self.verbose:
            query_summary(result, monotonic() - started)
        return result

    def _stage_dataset(self, source: Path, workspace: Path) -> None:
        shutil.copytree(source, workspace, ignore=shutil.ignore_patterns(".cache"))

    def _create_state(self, question: str, workspace: Path, cfg: AgentConfig) -> ExecState:
        state = ExecState(
            question=question,
            dataset_dir=str(workspace),
            source_dir=self.dataset_directory,
            budget=ExecBudget(
                max_steps=cfg.max_steps,
                max_total_tokens=self.max_total_tokens,
                max_latency_sec=self.max_latency_sec,
            ),
        )
        state._source_records = self.source_records
        state._source_index = self.source_index
        return state

    def _explore(self, question: str, catalog: SourceCatalog, cfg: LLMConfig) -> dict:
        return explore(question, catalog, self.groups, cfg)

    def _query_in_workspace(
        self, question: str, query_id: str, source: Path, workspace: Path, cfg: AgentConfig,
    ) -> AnalysisResult:
        staged_question = question.replace(str(source), str(workspace))
        state = self._create_state(staged_question, workspace, cfg)
        conn = make_default_conn()
        state.conn = conn
        fatal = None
        stage = "explore"
        try:
            catalog = replace(self.catalog, dataset_directory=workspace)
            with llm_trace_stage("explore"), phase("Exploration", self.verbose):
                trace = self._explore(staged_question, catalog, LLMConfig.from_env())
            state.analysis_intent = dict(trace.get("analysis_intent") or {})
            state.needs = [Need(text=str(need)) for need in (trace.get("needs") or [])]
            state.explore_evidence = {
                "table_evidence": trace.get("table_evidence") or [],
                "document_evidence": trace.get("document_evidence") or [],
                "execution_sources": trace.get("execution_sources") or [],
                "execution_units": list(trace.get("execution_units") or trace.get("execution_sources") or []),
            }
            usage = trace.get("token_usage") or {}
            state.total_tokens += int(usage.get("total", 0) or 0)
            state.total_input_tokens += int(usage.get("input", 0) or 0)
            state.total_output_tokens += int(usage.get("output", 0) or 0)
            state.total_cached_input_tokens += int(usage.get("cached_input", 0) or 0)
            state.explore_trace = trace
            stage = "main_loop"
            with llm_trace_stage("main_loop"), phase(
                "Execution", self.verbose, steps=lambda: len(state.trajectory),
            ):
                run_agent(state, cfg=cfg, engine=default_engine(self._disabled_layers))
        except Exception as error:
            fatal = f"{stage}: {type(error).__name__}: {error}"
            state.finished_reason = f"{stage}_failed"
            state.add_failure(state.finished_reason, f"({stage})", fatal)
            if stage == "explore":
                state.explore_trace = {"failed": True, "error": fatal}
        finally:
            try:
                conn.close()
            except Exception:
                if self.verbose:
                    traceback.print_exc(file=diagnostic_stderr())

        result_type = next((
            getattr(step.result, "result_type", "") or getattr(step.op, "result_type", "")
            for step in reversed(state.trajectory)
            if step.op_kind == "Answer" and step.success
        ), "")
        if fatal is None and not result_type:
            reason = state.finished_reason or "no_answer"
            fatal = f"Query ended without a committed answer ({reason})"
            failures = state.active_failures()
            if failures:
                fatal += f": {failures[-1].kind}: {failures[-1].error_brief}"
        report = build_trace(query_id, state, fatal)
        artifacts = []
        if result_type == "artifact":
            values = [state.last_answer] if isinstance(state.last_answer, str) else state.last_answer or []
            artifacts = [
                (Path(value) if Path(value).is_absolute() else workspace / value).resolve()
                for value in values
            ]
        return AnalysisResult(
            answer=state.last_answer,
            query_id=query_id,
            result_type=result_type,
            finished_reason=state.finished_reason,
            error=fatal,
            artifacts=artifacts,
            token_usage=report["token_usage"],
            trajectory=report["trajectory"],
            trace=report,
        )

    def _preserve_artifacts(self, result: AnalysisResult, workspace: Path, run_name: str) -> None:
        if not result.artifacts:
            return
        destination = (
            self.output_dir / run_name / "artifacts" if self.output_dir is not None
            else Path(tempfile.mkdtemp(prefix="radar-results-"))
        )
        exported = []
        for source in result.artifacts:
            if not source.is_relative_to(workspace.resolve()):
                raise ValueError(f"Committed artifact is outside the workspace: {source}")
            target = destination / source.relative_to(workspace)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            exported.append(target.resolve())
        result.artifacts = exported
        result.answer = (
            str(exported[0]) if isinstance(result.answer, str)
            else [str(path) for path in exported]
        )
        result.trace["last_answer"] = result.answer
