"""Keep RADAR diagnostics separate from Python cell output."""
from __future__ import annotations

import io
import sys
from typing import TextIO


class CellStderr(io.StringIO):
    """Remember the caller's stream while redirect_stderr affects all threads."""

    def __init__(self) -> None:
        super().__init__()
        self.diagnostics = diagnostic_stderr()


def diagnostic_stderr() -> TextIO:
    stream = sys.stderr
    return stream.diagnostics if isinstance(stream, CellStderr) else stream
