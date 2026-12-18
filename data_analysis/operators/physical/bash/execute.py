from __future__ import annotations

import os
from pathlib import Path
import re
import signal
import shlex
import subprocess

from ...logical import Bash
from ....executor.state import ExecState, IntermResult


_OUTPUT_MAX_CHARS = 64 * 1024
_TIMEOUT_MAX_SECONDS = 600.0
_WORKDIR_ONLY_MESSAGE = "Bash can only operate inside the current working directory."
_SHELL_SEPARATOR_RE = re.compile(r"(?:\n|&&|\|\||[;|])")


class BashExecError(RuntimeError):
    def __init__(
        self,
        kind: str,
        brief: str,
        detail: str,
        result: IntermResult,
    ):
        super().__init__(brief)
        self.kind = kind
        self.brief = brief
        self.detail = detail
        self.result = result


def _timeout_seconds() -> float:
    raw = os.environ.get(
        "OP_BASH_TIMEOUT_SECONDS",
        os.environ.get("OP_PYTHON_TIMEOUT_SECONDS", "600"),
    )
    try:
        value = float(raw)
    except ValueError:
        return _TIMEOUT_MAX_SECONDS
    if value <= 0:
        return _TIMEOUT_MAX_SECONDS
    return min(value, _TIMEOUT_MAX_SECONDS)


def _join_streams(*streams: str) -> str:
    return "\n".join(stream.rstrip("\n") for stream in streams if stream)


def _tool_output(exit_code: int, stdout: str, stderr: str) -> str:
    if exit_code != 0:
        body = _join_streams(stderr, stdout)
        return f"Exit code {exit_code}" + (f"\n{body}" if body else "")
    body = _join_streams(stdout, stderr)
    return body or "(Bash completed with no output)"


def _clip_output(value: str) -> tuple[str, int]:
    total = len(value)
    if total <= _OUTPUT_MAX_CHARS:
        return value, total
    marker = (
        f"\n\n[output truncated; {_OUTPUT_MAX_CHARS}/{total} chars shown]"
    )
    keep = _OUTPUT_MAX_CHARS - len(marker)
    return value[:keep] + marker, total


def _clip_stream(value: str) -> tuple[str, int]:
    total = len(value)
    return value[:_OUTPUT_MAX_CHARS], total


def _path_is_outside_allowed_roots(raw: str, dataset_dir: str) -> bool:
    dataset_root = Path(dataset_dir or ".").resolve()
    value = raw.replace("${DATASET_DIR}", str(dataset_root))
    value = value.replace("$DATASET_DIR", str(dataset_root))
    value = os.path.expandvars(os.path.expanduser(value))
    path = Path(value)
    if not path.is_absolute() and not value.startswith(".."):
        return False
    resolved = path.resolve() if path.is_absolute() else (dataset_root / path).resolve()
    return not (
        resolved.is_relative_to(dataset_root)
        or resolved.is_relative_to(Path("/tmp"))
    )


def _recursive_scan_roots(tokens: list[str]) -> list[str]:
    """Extract path arguments from common recursive scan commands solely to prevent obvious full-filesystem scans."""
    if not tokens:
        return []
    program = Path(tokens[0]).name
    args = tokens[1:]
    positional = [arg for arg in args if not arg.startswith("-")]

    if program == "find":
        roots: list[str] = []
        for arg in args:
            if arg.startswith("-"):
                if roots:
                    break
                continue
            roots.append(arg)
        return roots
    if program == "du":
        return positional
    if program == "grep" and any(
        arg in {"-r", "-R", "--recursive"}
        or (arg.startswith("-") and "R" in arg[1:])
        for arg in args
    ):
        return positional[1:]
    if program == "rg":
        return positional if "--files" in args else positional[1:]
    return []


def _has_outside_recursive_scan(command: str, dataset_dir: str) -> bool:
    for segment in _SHELL_SEPARATOR_RE.split(command):
        try:
            tokens = shlex.split(segment, comments=True)
        except ValueError:
            continue
        if any(
            _path_is_outside_allowed_roots(root, dataset_dir)
            for root in _recursive_scan_roots(tokens)
        ):
            return True
    return False


def _result(
    exit_code: int,
    stdout: str,
    stderr: str,
) -> IntermResult:
    full_output = _tool_output(exit_code, stdout, stderr)
    output, output_total = _clip_output(full_output)
    shown_stdout, stdout_total = _clip_stream(stdout)
    shown_stderr, stderr_total = _clip_stream(stderr)
    result = IntermResult(
        physical_kind="bash",
        row_count=0,
        stdout=shown_stdout,
        stderr=shown_stderr,
        stdout_total_chars=stdout_total,
        stderr_total_chars=stderr_total,
        bash_exit_code=exit_code,
        bash_output=output,
        bash_output_total_chars=output_total,
    )
    # Preserve the full transcript separately from the bounded observation.
    result._tool_full_output = full_output
    return result


def execute_bash(op: Bash, state: ExecState) -> IntermResult:
    command = (op.command or "").rstrip()
    if not command:
        empty = _result(2, "", "Bash.command is empty")
        raise BashExecError(
            "bash_empty",
            "Bash.command is empty",
            empty.bash_output,
            empty,
        )

    if _has_outside_recursive_scan(command, state.dataset_dir):
        rejected = _result(126, "", _WORKDIR_ONLY_MESSAGE)
        raise BashExecError(
            "bash_path_outside_dataset",
            _WORKDIR_ONLY_MESSAGE,
            _WORKDIR_ONLY_MESSAGE,
            rejected,
        )

    try:
        process = subprocess.Popen(
            ["/bin/bash", "-c", command],
            cwd=state.dataset_dir or None,
            env={**os.environ, "DATASET_DIR": state.dataset_dir},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except OSError as error:
        failed = _result(127, "", f"{type(error).__name__}: {error}")
        raise BashExecError(
            "bash_start_failed",
            failed.bash_output.splitlines()[0],
            failed.bash_output,
            failed,
        ) from error

    timeout = _timeout_seconds()
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        timeout_text = f"Command timed out after {timeout:g} seconds"
        stderr = _join_streams(timeout_text, stderr)
        failed = _result(124, stdout, stderr)
        raise BashExecError(
            "bash_timeout",
            timeout_text,
            failed.bash_output,
            failed,
        )

    result = _result(process.returncode, stdout, stderr)
    if process.returncode != 0:
        raise BashExecError(
            "bash_nonzero_exit",
            result.bash_output.splitlines()[0],
            result.bash_output,
            result,
        )
    return result
