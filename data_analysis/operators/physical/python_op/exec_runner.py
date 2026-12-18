"""Execute Python cells in process and capture their output.

On platforms with SIGALRM, the main thread can interrupt a cell at a Python
signal checkpoint. Native calls may delay delivery. OP_PYTHON_TIMEOUT_SECONDS
sets the limit (60 seconds by default). OP_PYTHON_USE_TIMEOUT=0 disables it."""
from __future__ import annotations

import ast
import contextlib
import io
import os
import signal
import threading
from dataclasses import dataclass, field
from typing import Any

from ...._streams import CellStderr

_STREAM_MAX_CHARS = 32 * 1024
_CELL_RESULT_NAME = "__radar_python_cell_result__"


def _is_timeout_enabled() -> bool:
    return os.environ.get(
        "OP_PYTHON_USE_TIMEOUT", "1"
    ) not in ("0", "false", "False")


def _timeout_seconds() -> float:
    try:
        return float(os.environ.get("OP_PYTHON_TIMEOUT_SECONDS", "60"))
    except ValueError:
        return 60.0


@dataclass
class ExecOutcome:
    """Actual execution result of one notebook-style Python cell."""
    kind: str
    value: Any = None
    has_value: bool = False
    stdout: str = ""
    stderr: str = ""
    stdout_total_chars: int = 0
    stderr_total_chars: int = 0
    error_type: str = ""
    error_msg: str = ""
    extra: dict = field(default_factory=dict)


class _PythonOpTimeout(BaseException):
    """Bypass ordinary exception handlers; convert to an observation in _execute_cell."""


def _clip_stream(value: str) -> tuple[str, int]:
    total = len(value)
    return value[:_STREAM_MAX_CHARS], total


def _outcome(kind: str, stdout: str, stderr: str, **kwargs) -> ExecOutcome:
    shown_stdout, stdout_total = _clip_stream(stdout)
    shown_stderr, stderr_total = _clip_stream(stderr)
    return ExecOutcome(
        kind=kind,
        stdout=shown_stdout,
        stderr=shown_stderr,
        stdout_total_chars=stdout_total,
        stderr_total_chars=stderr_total,
        **kwargs,
    )


def _run_cell(code: str, ns: dict) -> tuple[bool, Any]:
    """Execute one cell, using its final expression as the result under notebook semantics."""
    tree = ast.parse(code, filename="<Python-op>", mode="exec")
    has_expression = bool(tree.body and isinstance(tree.body[-1], ast.Expr))
    if has_expression:
        last = tree.body[-1]
        replacement = ast.Assign(
            targets=[
                ast.Name(id=_CELL_RESULT_NAME, ctx=ast.Store()),
            ],
            value=last.value,
        )
        tree.body[-1] = ast.copy_location(replacement, last)
        ast.fix_missing_locations(tree)

    ns.pop(_CELL_RESULT_NAME, None)
    exec(compile(tree, "<Python-op>", "exec"), ns)
    if not has_expression:
        return False, None

    value = ns.pop(_CELL_RESULT_NAME, None)
    return value is not None, value


def _execute_cell(code: str, ns: dict) -> ExecOutcome:
    stdout_buffer = io.StringIO()
    stderr_buffer = CellStderr()
    try:
        with (
            contextlib.redirect_stdout(stdout_buffer),
            contextlib.redirect_stderr(stderr_buffer),
        ):
            has_value, value = _run_cell(code, ns)
    except _PythonOpTimeout as exc:
        return _outcome(
            "timeout",
            stdout_buffer.getvalue(),
            stderr_buffer.getvalue(),
            error_type="Timeout",
            error_msg=str(exc) + " — exec interrupted",
        )
    except Exception as exc:
        return _outcome(
            "exec_failed",
            stdout_buffer.getvalue(),
            stderr_buffer.getvalue(),
            error_type=type(exc).__name__,
            error_msg=str(exc)[:400],
        )
    return _outcome(
        "ok",
        stdout_buffer.getvalue(),
        stderr_buffer.getvalue(),
        value=value,
        has_value=has_value,
    )


def _exec_no_timeout(code: str, ns: dict) -> ExecOutcome:
    """Use the same cell and observation semantics when timeout protection is disabled."""
    return _execute_cell(code, ns)


def run_with_timeout(
    code: str, ns: dict, timeout: float | None = None,
) -> ExecOutcome:
    """Execute a notebook-style Python cell under SIGALRM timeout protection."""
    if timeout is None:
        timeout = _timeout_seconds()

    if not _is_timeout_enabled():
        return _exec_no_timeout(code, ns)
    if not hasattr(signal, "SIGALRM"):
        return _exec_no_timeout(code, ns)
    if threading.current_thread() is not threading.main_thread():
        return _exec_no_timeout(code, ns)

    def _handler(signum, frame):
        raise _PythonOpTimeout(f"exec exceeded {timeout:.1f}s")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        outcome = _execute_cell(code, ns)
        if outcome.kind == "timeout":
            outcome.extra["timeout_seconds"] = timeout
        return outcome
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
