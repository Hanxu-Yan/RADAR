"""Deterministic CSV / XLSX / HTML / JSON / JSONL / DAT / LST loader — the
underlying single-file loading primitive for Scan / UnionScan.

Dirty-data robust: preamble skipping, encoding auto-detection (utf-8 /
latin-1 / cp1252), footer truncation, bad-header repair, empty-table
detection, data_quality stats (distinct_count / null_columns / total_rows).
"""
from .main import load_one_source
from .naming import make_table_name
from .sanity import (
    _load_html_as_table,
    _load_pandas_fallback,
    _looks_like_html_or_binary,
    _table_shape_looks_suspicious,
    _table_columns_look_corrupted,
    _drop_table_silent,
    _split_sheet_ref,
)
from ...scientific_readers import (
    _read_cdf_as_dataframe,
    _read_json_as_dataframe,
    _read_npz_as_dataframe,
    _read_scientific_table,
    _read_sp3_as_dataframe,
    _read_tle_as_dataframe,
)

from .duckdb_load import _try_load_zip, _try_load_into_duckdb
from .header_repair import (
    _is_numeric_cell,
    _try_multi_row_header_csv,
    _repair_bad_header,
    _is_identifier_like,
    _try_zero_header_delimited,
    _try_zero_header_xlsx,
)
from .quality import (
    _looks_like_footer_prose,
    _strip_footer,
    _describe_table,
    _analyze_data_quality,
    _normalize_unicode_text,
)
