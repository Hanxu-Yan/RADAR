"""Read named SQLite relations using the standard library, without a DuckDB extension."""

from __future__ import annotations

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from .helpers import q


SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db", ".db3", ".sq"}
SQLITE_HEADER = b"SQLite format 3\x00"


def is_sqlite_source(path: Path) -> bool:
    if path.suffix.lower() not in SQLITE_SUFFIXES:
        return False
    with path.open("rb") as handle:
        return handle.read(len(SQLITE_HEADER)) == SQLITE_HEADER


@contextmanager
def open_sqlite(path: Path):
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, check_same_thread=False)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        yield db


def sqlite_relations(db):
    return db.execute(
        "SELECT name, type FROM sqlite_schema WHERE type IN ('table','view') "
        "AND name NOT GLOB 'sqlite_*' ORDER BY name"
    )


def _null_column_type(declaration, pa):
    typename = declaration.upper()
    if "INT" in typename:
        return pa.int64()
    if any(marker in typename for marker in ("CHAR", "CLOB", "TEXT")):
        return pa.string()
    if any(marker in typename for marker in ("REAL", "FLOA", "DOUB")):
        return pa.float64()
    return pa.binary() if "BLOB" in typename else pa.null()


def _storage_array(values, dtype, storage_types, pa):
    if not pa.types.is_union(dtype):
        return pa.array(values, type=dtype)
    # Nulls use a null child in the first arm. Every non-null value retains
    # its SQLite storage class, including integers above double precision.
    indices = {storage_types[field.name][0]: index for index, field in enumerate(dtype)}
    tags = [indices[type(value)] if value is not None else 0 for value in values]
    children = [
        pa.array([v if tag == index else None for tag, v in zip(tags, values)], type=field.type)
        for index, field in enumerate(dtype)
    ]
    return pa.UnionArray.from_sparse(
        pa.array(tags, type=pa.int8()), children, field_names=[field.name for field in dtype],
    )


def load_sqlite_relation(path: Path, name: str | None, table_name: str, conn) -> bool:
    import pyarrow as pa

    storage_types = {
        "integer": (int, pa.int64()), "real": (float, pa.float64()),
        "text": (str, pa.string()), "blob": (bytes, pa.binary()),
    }
    with open_sqlite(path) as db:
        relations = dict(sqlite_relations(db))
        if name is None and len(relations) == 1:
            name = next(iter(relations))
        if name not in relations:
            return False
        relation = q(name)
        rows = db.execute(f"SELECT * FROM {relation}")
        names = [column[0] for column in rows.description]
        declarations = dict(db.execute("SELECT name, type FROM pragma_table_xinfo(?)", (name,)))
        # SQLite permits mixed storage classes in a column. Inspect them in the
        # same read transaction and preserve mixed values in a DuckDB UNION.
        aggregates = ", ".join(f"group_concat(DISTINCT typeof({q(col)}))" for col in names)
        storage = db.execute(f"SELECT {aggregates} FROM {relation}").fetchone()
        types = []
        for col, observed in zip(names, storage):
            classes = sorted(set((observed or "").split(",")) & storage_types.keys())
            fields = [pa.field(k, storage_types[k][1]) for k in classes]
            if len(fields) > 1:
                types.append(pa.sparse_union(fields))
            elif fields:
                types.append(fields[0].type)
            else:
                types.append(_null_column_type(declarations.get(col) or "", pa))
        schema = pa.schema(list(zip(names, types)))

        def batches():
            while batch := rows.fetchmany(8192):
                arrays = [
                    _storage_array(values, dtype, storage_types, pa)
                    for values, dtype in zip(zip(*batch), types)
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=schema)

        reader = pa.RecordBatchReader.from_batches(schema, batches())
        temp_name = "__sqlite_" + table_name
        if hasattr(conn, "complete"):
            conn.complete()
        conn.register(temp_name, reader)
        try:
            conn.execute(f"CREATE OR REPLACE TABLE {q(table_name)} AS SELECT * FROM {q(temp_name)}").fetchall()
        finally:
            conn.unregister(temp_name)
        return True
