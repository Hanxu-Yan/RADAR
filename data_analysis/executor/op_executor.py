"""execute_typed_op — pure per-step dispatcher for the main loop.

Action space (8 ops):
    Scan / UnionScan / Discover                 side-effect
    Probe                                      table inspection
    Query(sql, inputs, output)                  compute (DuckDB SQL)
    Python(code, inputs, output)                compute (in-process Python)
    Bash(command)                               shell (dataset cwd)
    Answer                                      terminate

This module is a thin dispatch layer. Each op corresponds to a module-level
`execute_<op>(op, state) -> IntermResult` under `operators/physical/<op>/`.
Physical impls raise subclass errors (QuerySQLError / PythonExecError /
ScanError / ...) which are uniformly wrapped as OpExecError and pushed
into state.failures.
"""
from __future__ import annotations

from ..operators.logical import (
    Answer, Bash, Discover, LogicalOp, Probe, Python, Query, Scan,
    UnionScan,
)
from ..operators.physical import (
    execute_answer, execute_bash, execute_discover, execute_probe,
    execute_python, execute_query, execute_scan, execute_union_scan,
    BashExecError, ProbeError, PythonExecError, QuerySQLError,
)
from ..operators.physical.answer.execute import AnswerError
from ..operators.physical.scan.execute import ScanError
from .context import dataset_cwd
from .state import ExecState, IntermResult


class OpExecError(RuntimeError):
    """Caught by main loop and pushed into state.failures (does not abort query).

    Carried fields (all optional, prompt skips rendering when empty):
      last_sql:          SQL / code snippet that triggered the error
      specialist_trace:  per-turn Query specialist tool-call summary
      upstream_schema:   upstream column list as seen by specialist (ditto)
      specialist_giveup: specialist actively gave up (strong switch-route signal, ditto)
      suggestion:        fix hint
    """
    def __init__(self, kind: str, op_repr: str, brief: str, detail: str = "",
                 last_sql: str = "",
                 specialist_trace: list[dict] | None = None,
                 upstream_schema: str = "",
                 specialist_giveup: bool = False,
                 suggestion: str = "",
                 result: IntermResult | None = None,
                 record_failure: bool = True):
        super().__init__(brief)
        self.kind = kind
        self.op_repr = op_repr
        self.brief = brief
        self.detail = detail
        self.last_sql = last_sql
        self.specialist_trace = specialist_trace or []
        self.upstream_schema = upstream_schema
        self.specialist_giveup = specialist_giveup
        self.suggestion = suggestion
        self.result = result
        self.record_failure = record_failure



def execute_typed_op(op: LogicalOp, state: ExecState) -> IntermResult:
    """Dispatch a single typed op to its physical implementation.

    Returns IntermResult; raises OpExecError on failure.  Physical impls raise
    their own error types which we normalize here.
    """
    op_kind = type(op).__name__

    try:
        if isinstance(op, Scan):
            return execute_scan(op, state)
        if isinstance(op, UnionScan):
            return execute_union_scan(op, state)
        if isinstance(op, Discover):
            return execute_discover(op, state)
        if isinstance(op, Probe):
            return execute_probe(op, state)
        if isinstance(op, Query):
            # Resolve relative SQL paths in the dataset directory, including during specialist retries.
            with dataset_cwd(state.dataset_dir):
                return execute_query(op, state)
        if isinstance(op, Python):
            with dataset_cwd(state.dataset_dir):
                return execute_python(op, state)
        if isinstance(op, Bash):
            return execute_bash(op, state)
        if isinstance(op, Answer):
            return execute_answer(op, state)
    except QuerySQLError as e:
        raise OpExecError(
            kind=e.kind, op_repr=f"Query({(op.sql or '')[:60]!r})",
            brief=e.brief, last_sql=e.last_sql, suggestion=e.suggestion,
            upstream_schema=getattr(e, "upstream_schema", "") or "",
            specialist_trace=getattr(e, "specialist_trace", None),
            specialist_giveup=bool(getattr(e, "specialist_giveup", False)),
        )
    except PythonExecError as e:
        raise OpExecError(
            kind=e.kind, op_repr=f"Python({(op.code or '')[:60]!r})",
            brief=e.brief, detail=e.detail, suggestion=e.suggestion,
        )
    except BashExecError as e:
        raise OpExecError(
            kind=e.kind,
            op_repr=f"Bash({(op.command or '')[:60]!r})",
            brief=e.brief,
            detail=e.detail,
            result=e.result,
            record_failure=False,
        )
    except AnswerError as e:
        raise OpExecError(
            kind=e.kind, op_repr="Answer", brief=e.brief,
            suggestion=e.suggestion or (
                "Compute the result in SQL/Python/Bash first, then emit Answer "
                "with an explicit result."
            ),
        )
    except ProbeError as e:
        raise OpExecError(
            kind=e.kind, op_repr="Probe", brief=e.brief,
            suggestion=e.suggestion,
        )
    except ScanError as e:
        raise OpExecError(
            kind=e.kind, op_repr=op_kind, brief=e.brief, suggestion=e.suggestion,
        )
    except OpExecError:
        raise
    except Exception as e:
        raise OpExecError(
            kind=f"{op_kind.lower()}_failed",
            op_repr=op_kind,
            brief=f"{type(e).__name__}: {str(e)[:300]}",
        )

    raise OpExecError("unknown_op", op_kind, f"no executor for {op_kind!r}")
