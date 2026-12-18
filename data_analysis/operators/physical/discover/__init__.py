"""Build the source index and retrieve candidates for Discover."""
from .source_tools import build_source_index
from .bm25_rrf import execute_discover

__all__ = ["execute_discover", "build_source_index"]
