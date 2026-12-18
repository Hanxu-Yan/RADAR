"""Logical operator algebra.

Each op lives in its own subdirectory so physical variants can be added
sideways under `physical/<op>/`.

Agent action space (8 ops):
    scan/        Scan(file), UnionScan(files)  -- bytes -> DuckDB table (0 LLM call)
    discover/    Discover(query)                -- BM25+RRF retrieval (pre-load)
    probe/       Probe(table, columns)          -- pure exploration of value distribution
    query/       Query(sql, inputs, output)     -- compute via DuckDB SQL
    python_op/   Python(code, inputs, output)   -- compute via in-process Python
    bash/        Bash(command)                  -- raw shell access in dataset cwd
    answer/      Answer(result_type, result)                  -- terminator

"""
from .base import LogicalOp, ColumnRef
from .scan import Scan, UnionScan
from .discover import Discover
from .probe import Probe
from .query import Query
from .python_op import Python
from .bash import Bash
from .answer import Answer, ResultType, VALID_RESULT_TYPES

__all__ = [
    "LogicalOp",
    "ColumnRef",
    "Scan", "UnionScan",
    "Discover",
    "Probe",
    "Query",
    "Python",
    "Bash",
    "Answer", "ResultType", "VALID_RESULT_TYPES",
]
