"""Scan / UnionScan logical ops -- file IO leaf operators."""
from .scan import Scan
from .union_scan import UnionScan

__all__ = ["Scan", "UnionScan"]
