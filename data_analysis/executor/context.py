"""Shared execution context utilities."""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
import weakref

_DATASET_CWD_LOCK = threading.RLock()


@contextlib.contextmanager
def dataset_cwd(dataset_dir: str | None):
    """Temporarily chdir into dataset_dir so LLM-emitted relative paths in
    Python ops and DuckDB globs resolve to the correct location.

    The Scan loader already joins dataset_dir with each file, but Python ops
    run against the process working directory; DuckDB read_csv_auto and
    read_parquet do the same. The LLM commonly emits dataset-relative paths
    such as `pd.read_csv('tables/input.csv')`; the wrong working directory
    would make every such access fail.

    `os.chdir` changes process-wide state. Applications can run queries concurrently
    across multiple threads, so the entire chdir/execute/restore sequence must
    be serialized. The RLock also permits nested calls on the same thread.

    Query and Python both use this context at the dispatch layer in
    op_executor.py, giving SQL-specialist rescue and ordinary Python execution
    identical path semantics.
    """
    if not dataset_dir or not os.path.isdir(dataset_dir):
        yield
        return
    with _DATASET_CWD_LOCK:
        prev = os.getcwd()
        try:
            os.chdir(dataset_dir)
            yield
        finally:
            try:
                os.chdir(prev)
            except OSError:
                # Fall back to root if the original directory was removed, so
                # later operators do not inherit an invalid working directory.
                os.chdir("/")


_CLEAN_NUM_SQL = (
    "CREATE OR REPLACE MACRO clean_num(x) AS ("
    "TRY_CAST(REGEXP_REPLACE(TRIM(x::VARCHAR), '[\\$,MmKkBb%]', '', 'g') AS DOUBLE) "
    "* CASE "
    "WHEN regexp_matches(TRIM(x::VARCHAR), '[Mm]$') THEN 1000000.0 "
    "WHEN regexp_matches(TRIM(x::VARCHAR), '[Bb]$') THEN 1000000000.0 "
    "WHEN regexp_matches(TRIM(x::VARCHAR), '[Kk]$') THEN 1000.0 "
    "WHEN regexp_matches(TRIM(x::VARCHAR), '%$') THEN 0.01 "
    "ELSE 1.0 "
    "END)"
)


def make_default_conn():
    """Open a per-query DuckDB connection and register helper macros."""
    import duckdb

    conn = duckdb.connect(":memory:")
    spill_dir = tempfile.mkdtemp(prefix="radar-duckdb-spill-")
    try:
        threads = max(1, int(os.environ.get("RADAR_DUCKDB_THREADS", "4")))
        memory_limit = os.environ.get("RADAR_DUCKDB_MEMORY_LIMIT", "1GB")
        safe_memory_limit = memory_limit.replace("'", "''")
        safe_spill_dir = spill_dir.replace("'", "''")
        conn.execute(f"SET threads={threads}")
        conn.execute(f"SET memory_limit='{safe_memory_limit}'")
        conn.execute(f"SET temp_directory='{safe_spill_dir}'")
    except Exception:
        conn.close()
        shutil.rmtree(spill_dir, ignore_errors=True)
        raise
    # Preserve database storage semantics; spill only intermediate pages that
    # exceed the buffer into a separate temporary directory.
    weakref.finalize(conn, shutil.rmtree, spill_dir, True)
    conn.execute(_CLEAN_NUM_SQL)
    return conn
