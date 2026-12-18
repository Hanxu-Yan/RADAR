"""Response and trace formatting for external evaluation runners."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
import traceback

from data_analysis import AnalysisResult, RADAR as Runtime
from data_analysis._streams import diagnostic_stderr
from data_analysis.reporting import atomic_json_dump


class BenchmarkAdapter:
    benchmark = ""
    _runtime_class = Runtime

    def __init__(self, verbose=False, output_dir=None, **kwargs):
        self.name = type(self).__name__
        self.verbose = verbose
        self.output_dir = Path(output_dir).resolve() if output_dir is not None else None
        self.dataset_directory = None
        self.agent = self._runtime_class(verbose=verbose, **kwargs)

    def process_dataset(self, dataset_directory):
        self.agent.process_dataset(dataset_directory)
        self.dataset_directory = self.agent.dataset_directory

    def _run(self, query, query_id, *, runtime=None):
        try:
            return (runtime or self.agent).query(query, query_id=query_id)
        except Exception as error:
            if self.verbose:
                traceback.print_exc(file=diagnostic_stderr())
            return AnalysisResult(
                query_id=query_id,
                error=f"{type(error).__name__}: {error}",
                finished_reason="error",
            )

    def _save_result(self, result):
        if self.output_dir is None:
            return
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", result.query_id).strip("._") or "query"
        domain = safe_id.split("-", 1)[0] if "-" in safe_id else "_misc"
        payload = deepcopy(result.trace)
        payload.update(
            benchmark=self.benchmark,
            query_id=result.query_id,
            last_answer=result.answer,
            fatal=result.error,
        )
        payload.setdefault("llm_trace", {"schema_version": 1, "calls": []})["benchmark"] = self.benchmark
        try:
            atomic_json_dump(
                self.output_dir / "trajectories" / domain / f"{safe_id}.json",
                payload, ensure_ascii=False, indent=2,
            )
        except Exception:
            if self.verbose:
                traceback.print_exc(file=diagnostic_stderr())

    def _response(self, result):
        self._save_result(result)
        # Send one line per completed task to the parent running the progress bar.
        if prefix := os.getenv("_RADAR_TASK_PREFIX"):
            diagnostic_stderr().write(f"{prefix}{result.query_id}\n")
        usage = result.token_usage
        return {
            "explanation": {
                "answer": f"Error: {result.error}" if result.error else result.answer,
                "id": result.query_id,
            },
            "pipeline_code": f"# Error: {result.error}" if result.error else "\n".join([
                f"# RADAR trajectory ({len(result.trajectory)} steps, finished={result.finished_reason})",
                *(
                    f"# {step['step']}: {step['op']} success={step['success']}"
                    for step in result.trajectory[:30]
                ),
            ]),
            "token_usage": usage.get("total", 0),
            "token_usage_input": usage.get("input", 0),
            "token_usage_output": usage.get("output", 0),
            "token_usage_cached_input": usage.get("cached_input", 0),
        }

    def serve_query(self, query, query_id="", subset_files=None, benchmark=None):
        # Only Oracle Input uses the supplied source list.
        return self._response(self._run(query, query_id))
