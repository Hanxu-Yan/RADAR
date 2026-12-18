"""Compatibility import for the optional KramaBench adapter."""
from pathlib import Path
import sys

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from benchmarks.kramabench.oracle import RADAROracle

__all__ = ["RADAROracle"]
