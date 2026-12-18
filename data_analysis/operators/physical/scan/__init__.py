"""Load individual sources and combine partitions with Scan and UnionScan."""
from .execute import execute_scan, execute_union_scan

__all__ = ["execute_scan", "execute_union_scan"]
