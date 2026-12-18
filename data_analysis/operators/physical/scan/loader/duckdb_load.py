"""Core DuckDB load orchestrator + zip container loader."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import pandas as pd

from .quality import normalized_scan_text_sql
from .sanity import (
    _split_sheet_ref,
    _load_html_as_table,
    _load_pandas_fallback,
    _table_columns_look_corrupted,
    _drop_table_silent,
)
from .unit_load import (
    excel_read_kwargs,
    normalize_frame_columns,
    register_frame,
    try_load_locator_table,
)
from ...scientific_readers import (
    SCIENTIFIC_ARRAY_READERS,
    _read_json_as_dataframe,
    _read_scientific_table,
)
from ...format_readers import STAT_FORMATS, read_feather, read_statistics
from ...xml_source import is_xml_header, xml_records, xml_root
from ...sqlite_source import is_sqlite_source, load_sqlite_relation


_LOGGER = logging.getLogger(__name__)


# Note .shp requires sibling .shx/.dbf, so extract the whole zip to tmpdir rather than single-file extract.
_ZIP_INNER_PRIORITY = (
    ".gpkg", ".shp", ".geojson", ".kml",
    ".csv", ".tsv", ".xlsx", ".xls", ".xlsm",
    ".json", ".jsonl", ".ndjson", ".parquet",
)


def _quote_identifier(value: str) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def try_create_lazy_delimited_view(
    abs_path: str,
    table_name: str,
    locator: dict,
    conn,
) -> str:
    """Create a strictly parsed lazy view for a large, structurally validated delimited file."""

    raw_name = f"__lazy_raw_{table_name}"
    table_ident = _quote_identifier(table_name)
    raw_ident = _quote_identifier(raw_name)
    delimiter = str(locator.get("delimiter") or ",")
    encoding = str(locator.get("encoding") or "utf-8")
    source_sql = (
        f"read_csv({_quote_literal(abs_path)}, "
        f"delim={_quote_literal(delimiter)}, header=true, auto_detect=true, "
        f"sample_size=-1, encoding={_quote_literal(encoding)})"
    )
    try:
        conn.execute(
            f"CREATE OR REPLACE VIEW {raw_ident} AS SELECT * FROM {source_sql}"
        )
        columns_info = [
            (row[0], row[1])
            for row in conn.execute(
                f"DESCRIBE SELECT * FROM {raw_ident}"
            ).fetchall()
        ]
        if not columns_info:
            raise ValueError("lazy source has no columns")

        # Infer over the full file once and freeze the resulting types in a
        # view, so later queries do not repeat sample_size=-1 for the same CSV.
        columns_sql = ", ".join(
            f"{_quote_literal(column)}: {_quote_literal(dtype)}"
            for column, dtype in columns_info
        )
        typed_source_sql = (
            f"read_csv({_quote_literal(abs_path)}, "
            f"delim={_quote_literal(delimiter)}, header=true, "
            f"columns={{{columns_sql}}}, encoding={_quote_literal(encoding)})"
        )
        conn.execute(
            f"CREATE OR REPLACE VIEW {raw_ident} AS "
            f"SELECT * FROM {typed_source_sql}"
        )

        # Preserve the text-normalization semantics of the materialized path,
        # but apply them lazily while reading.
        projections: list[str] = []
        normalized = 0
        for column, dtype in columns_info:
            ident = _quote_identifier(column)
            if normalized < 15 and (
                "CHAR" in str(dtype).upper() or "TEXT" in str(dtype).upper()
            ):
                projections.append(f"{normalized_scan_text_sql(ident)} AS {ident}")
                normalized += 1
            else:
                projections.append(ident)
        conn.execute(
            f"CREATE OR REPLACE VIEW {table_ident} AS "
            f"SELECT {', '.join(projections)} FROM {raw_ident}"
        )
        return "duckdb_lazy_delimited_view"
    except Exception as error:
        _LOGGER.warning(
            "lazy delimited view failed for %s: %s: %s",
            abs_path, type(error).__name__, error,
        )
        for identifier in (table_ident, raw_ident):
            try:
                conn.execute(f"DROP VIEW IF EXISTS {identifier}")
            except Exception:
                pass
        return ""


def _try_load_zip(
    abs_path: str, table_name: str, hints: list[str], conn,
) -> str:
    """zip container loader. Valid zip is extracted to tmpdir, highest-priority
    inner file is recursively passed to _try_load_into_duckdb. Returns
    load_method ('zip:<inner_method>') or '' on failure.

    HTML error pages disguised as .zip (e.g. CDN intercept written to disk)
    fail zipfile.is_zipfile and explicit-fail here without entering the extract path."""
    import shutil
    import tempfile
    import zipfile

    if not zipfile.is_zipfile(abs_path):
        return ""

    try:
        with zipfile.ZipFile(abs_path) as zf:
            members = [
                m for m in zf.namelist()
                if not m.endswith("/")
                and not m.startswith("__MACOSX/")
            ]
    except Exception:
        return ""

    chosen: str | None = None
    for ext in _ZIP_INNER_PRIORITY:
        for m in members:
            if m.lower().endswith(ext):
                chosen = m
                break
        if chosen:
            break
    if chosen is None:
        return ""

    tmpdir = tempfile.mkdtemp(prefix="radar-zip-loader-")
    try:
        with zipfile.ZipFile(abs_path) as zf:
            zf.extractall(tmpdir)
        inner_abs = os.path.join(tmpdir, chosen)
        if not os.path.exists(inner_abs):
            return ""
        inner_method = _try_load_into_duckdb(
            inner_abs, table_name, hints, conn,
        )
        if not inner_method:
            return ""
        return f"zip:{inner_method}"
    except Exception:
        return ""
    finally:
        # CREATE TABLE AS SELECT has materialized into DuckDB; safe to delete tmpdir
        shutil.rmtree(tmpdir, ignore_errors=True)


def _try_load_into_duckdb(
    abs_path: str, table_name: str, hints: list[str], conn,
    *,
    locator: dict | None = None,
    column_names: tuple[str, ...] = (),
) -> str:
    """Attempt to load a single file into DuckDB. Returns load_method or "" on failure."""
    locator = locator or {}
    abs_path, sheet_ref = _split_sheet_ref(abs_path)
    if sheet_ref is None and locator.get("type") == "excel_sheet":
        locator_sheet = locator.get("sheet")
        if locator_sheet is not None:
            sheet_ref = str(locator_sheet)
    file_ext = os.path.splitext(abs_path)[1].lower()
    if locator.get("type") == "sqlite_relation" or is_sqlite_source(Path(abs_path)):
        try:
            loaded = load_sqlite_relation(Path(abs_path), locator.get("relation"), table_name, conn)
            return "sqlite_relation" if loaded else ""
        except Exception as exc:
            _LOGGER.warning("SQLite load failed for %s: %s", abs_path, exc)
            return ""
    if file_ext in STAT_FORMATS | {".feather", ".xml"} or is_xml_header(Path(abs_path)):
        try:
            if file_ext in STAT_FORMATS:
                frame, _ = read_statistics(abs_path)
                method = "statistical_table"
            elif file_ext == ".feather":
                frame = read_feather(abs_path)
                method = "feather_file"
            else:
                records = xml_records(xml_root(abs_path))
                if records is None:
                    return ""
                frame = pd.DataFrame(records)
                method = "xml_records"
            register_frame(frame, table_name, conn)
            return method
        except Exception as exc:
            _LOGGER.warning("Cannot read %s: %s", abs_path, exc)
            return ""
    if file_ext == ".pptx":
        return ""
    if file_ext == ".parquet" or locator.get("type") == "parquet_file":
        try:
            conn.execute(
                f"CREATE OR REPLACE TABLE {_quote_identifier(table_name)} AS "
                "SELECT * FROM read_parquet(?, hive_partitioning=false)",
                [abs_path],
            ).fetchall()
            return "read_parquet"
        except Exception as exc:
            _LOGGER.warning("Parquet load failed for %s: %s", abs_path, exc)
            return ""
    locator_method = try_load_locator_table(
        abs_path, table_name, locator, column_names, conn,
    )
    if locator_method:
        return locator_method
    if locator.get("type") in {"delimited_section", "html_table", "json_pointer"}:
        return ""
    safe_path = abs_path.replace("'", "''")
    hints_lower = " ".join(hints).lower()
    error_log: list[str] = []

    # Prefer standards-based or content-validated readers before generic inference.
    scientific = _read_scientific_table(abs_path)
    if scientific is not None:
        reader_name, frame = scientific
        try:
            # DuckDB 2 requires the previous Scan's result to be closed before
            # registering a new DataFrame on the same connection.
            if file_ext in SCIENTIFIC_ARRAY_READERS and hasattr(conn, "complete"):
                conn.complete()
            register_frame(frame, table_name, conn)
            return f"{reader_name}_parser"
        except Exception:
            pass

    if file_ext in SCIENTIFIC_ARRAY_READERS:
        return ""

    if file_ext in (".html", ".htm"):
        try:
            _load_html_as_table(abs_path, table_name, conn)
            return "pd.read_html"
        except Exception:
            pass
    elif "latin" in hints_lower or "encoding" in hints_lower or "utf" in hints_lower:
        try:
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" AS '
                f"SELECT * FROM read_csv('{safe_path}', encoding='latin-1', "
                f"ignore_errors=true, auto_detect=true)"
            )
            return "read_csv(latin1)"
        except Exception:
            pass

    if file_ext in (".xlsx", ".xls", ".xlsm"):
        # Default pass first; if DuckDB cast fails (preamble rows mess up dtype
        # inference), retry with dtype=str so everything lands as VARCHAR and
        # _repair_bad_header can rescan with the correct header row.
        sheet_kwargs = excel_read_kwargs(locator)
        if sheet_ref is not None:
            sheet_kwargs["sheet_name"] = sheet_ref
        excel_errors: list[str] = []
        for attempt_kwargs in ({}, {"dtype": str}):
            try:
                df = pd.read_excel(abs_path, **sheet_kwargs, **attempt_kwargs)
                df = normalize_frame_columns(df, column_names)
                register_frame(df, table_name, conn)
                return "pd.read_excel(str)" if attempt_kwargs else "pd.read_excel"
            except Exception as error:
                excel_errors.append(
                    f"{type(error).__name__}: {error}"
                )
                continue
        _LOGGER.warning(
            "XLSX load failed: path=%s sheet=%r; %s",
            abs_path,
            sheet_kwargs.get("sheet_name"),
            " | ".join(excel_errors),
        )
        return ""

    # Variable-width whitespace requires a regex separator.
    if file_ext in (".dat", ".lst", ".tle"):
        try:
            df = pd.read_csv(
                abs_path, sep=r'\s+', header=None, engine='python',
            )
            if df.shape[1] < 2:
                raise ValueError("single-column whitespace parse — likely not tabular")
            df.columns = [f"col_{i:02d}" for i in range(len(df.columns))]
            tmp = f"__tmp_{table_name}"
            conn.register(tmp, df)
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" '
                f'AS SELECT * FROM "{tmp}"'
            )
            conn.unregister(tmp)
            return "pd.read_csv(ws)"
        except Exception:
            pass
        return ""

    if file_ext == ".jsonl" or file_ext == ".ndjson":
        try:
            df = pd.read_json(abs_path, lines=True)
            if df.empty:
                raise ValueError("empty jsonl")
            tmp = f"__tmp_{table_name}"
            conn.register(tmp, df)
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" '
                f'AS SELECT * FROM "{tmp}"'
            )
            conn.unregister(tmp)
            return "pd.read_json(lines)"
        except Exception:
            pass
        return ""

    if file_ext == ".json":
        try:
            df = _read_json_as_dataframe(abs_path)
            if df is None or df.empty:
                raise ValueError("empty / unrecognized json shape")
            tmp = f"__tmp_{table_name}"
            conn.register(tmp, df)
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" '
                f'AS SELECT * FROM "{tmp}"'
            )
            conn.unregister(tmp)
            return "pd.read_json"
        except Exception:
            pass
        return ""

    if file_ext in (".gpkg", ".shp", ".geojson", ".kml"):
        try:
            import geopandas as gpd  # type: ignore
            gdf = gpd.read_file(abs_path)
            # Keep geometry column, but DuckDB doesn't recognize geometry dtype -> convert to wkt
            if "geometry" in gdf.columns:
                gdf = gdf.copy()
                gdf["geometry"] = gdf["geometry"].astype(str)
            df = pd.DataFrame(gdf)
            tmp = f"__tmp_{table_name}"
            conn.register(tmp, df)
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" '
                f'AS SELECT * FROM "{tmp}"'
            )
            conn.unregister(tmp)
            return "geopandas.read_file"
        except ImportError:
            pass
        except Exception as e:
            error_log.append(f"geopandas.read_file: {type(e).__name__}: {e}")
        return ""

    if file_ext == ".zip":
        method = _try_load_zip(abs_path, table_name, hints, conn)
        if method:
            return method
        error_log.append("zip: not a valid archive or no parseable inner file")

    if file_ext in (".csv", ".tsv", ".txt", ""):
        try:
            with open(abs_path, "r", encoding="utf-8", errors="ignore") as _fh:
                _head = _fh.readline().rstrip("\n")
            if _head.count("\t") >= 2:
                conn.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" AS '
                    f"SELECT * FROM read_csv('{safe_path}', delim='\\t', "
                    f"header=true, auto_detect=true, ignore_errors=true)"
                )
                if not _table_columns_look_corrupted(table_name, conn):
                    return "read_csv(tsv)"
                _drop_table_silent(table_name, conn)
        except Exception as e:
            error_log.append(f"tsv_early: {type(e).__name__}: {e}")

    # Header repair handles unusual table shapes after this corruption check.
    try:
        conn.execute(
            f'CREATE OR REPLACE TABLE "{table_name}" AS '
            f"SELECT * FROM read_csv_auto('{safe_path}')"
        )
        if not _table_columns_look_corrupted(table_name, conn):
            return "read_csv_auto"
        _drop_table_silent(table_name, conn)
        error_log.append(
            "read_csv_auto: produced HTML/binary-shaped table, dropped"
        )
    except Exception as e:
        error_log.append(f"read_csv_auto: {type(e).__name__}: {e}")

    try:
        _load_pandas_fallback(abs_path, table_name, conn)
        if not _table_columns_look_corrupted(table_name, conn):
            return "pandas_fallback"
        _drop_table_silent(table_name, conn)
        error_log.append(
            "pandas_fallback: produced HTML/binary-shaped table, dropped"
        )
    except Exception as e:
        error_log.append(f"pandas_fallback: {type(e).__name__}: {e}")

    try:
        from ..llm_rescue import llm_rescue_load
        method = llm_rescue_load(
            abs_path, table_name, error_log, conn,
        )
        if method:
            return method
    except Exception:
        pass

    return ""
