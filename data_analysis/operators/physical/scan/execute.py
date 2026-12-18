"""Execute Scan and UnionScan and register the resulting tables in query state."""
from __future__ import annotations

import os
import re
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase

from ...logical import Scan, UnionScan
from ...physical.helpers import q, mangle_table
from .loader import load_one_source
from .loader.naming import addressed_table_name, make_table_name
from .loader.quality import _analyze_data_quality
from ..sqlite_source import SQLITE_SUFFIXES
from ..source_record import lookup_source_record, physical_path_for_record
from ....executor.state import ExecState, IntermResult, ScanSource, TableInfo


# DuckDB folds ASCII letters only when binding identifiers.
_IDENTIFIER_CASE = str.maketrans(ascii_uppercase, ascii_lowercase)


def _projection_sql(conn, table: str, columns: tuple[str, ...], *, issues: list[str] | None = None) -> str:
    schema = conn.execute(f"DESCRIBE SELECT * FROM {q(table)}").fetchall()
    available = {name.translate(_IDENTIFIER_CASE): q(name) for name, *_ in schema}
    parts = []
    for column in columns:
        source = available.get(column.translate(_IDENTIFIER_CASE), "NULL")
        parts.append(f"{source} AS {q(column)}")
    if issues is not None:
        missing = [col for col in columns if col.translate(_IDENTIFIER_CASE) not in available]
        if missing:
            names = [row[0] for row in schema]
            issues.insert(0, f"Missing source columns {missing!r} returned as NULL. "
                             f"Available source columns: {names[:24]!r}"
                             + (" (first 24)" if len(names) > 24 else ""))
    return ", ".join(parts)


class ScanError(RuntimeError):
    """Structured Scan load failure carrying a format-agnostic suggestion.

    Gives load failures the same feedback quality the agent already gets on
    compute failures (QuerySQLError / PythonExecError): the actionable hint
    lives in `suggestion`, a separate field that escapes the 300-char `brief`
    truncation in the op_executor catch-all.
    """
    def __init__(self, kind: str, brief: str, suggestion: str = ""):
        super().__init__(brief)
        self.kind = kind
        self.brief = brief
        self.suggestion = suggestion


def _register(state: ExecState, alias: str, duckdb_name: str, source_path: str,
              info: dict, rc: int) -> IntermResult:
    """Fill loader-discovered info into TableInfo and return IntermResult."""
    cols = [(c[0], c[1]) for c in info.get("columns_info", [])]
    if not cols:
        try:
            cols = [(r[0], r[1]) for r in
                    state.conn.execute(f'DESCRIBE SELECT * FROM "{duckdb_name}"').fetchall()]
        except Exception:
            cols = []
    sample = info.get("sample_rows", []) or []
    ti = TableInfo(
        duckdb_name=duckdb_name, source_path=source_path,
        columns=cols, sample_rows=sample, row_count=rc,
    )
    setattr(ti, "loader_issues", info.get("issues", []))
    setattr(ti, "loader_data_quality", info.get("data_quality", {}))
    setattr(ti, "loader_load_method", info.get("load_method", ""))
    state.add_table(alias, ti)
    return IntermResult(
        duckdb_name=duckdb_name, columns=cols, row_count=rc,
        physical_kind="tabular_loader",
    )


def _file_version(path: Path) -> tuple | None:
    # Some supported formats keep part of the data outside the main file.
    paths = [path]
    try:
        if path.suffix.lower() in SQLITE_SUFFIXES | {".gpkg"}:
            wal = path.with_name(path.name + "-wal")
            if wal.is_file():
                paths.append(wal)
        elif path.suffix.lower() == ".shp":
            paths.extend(sorted(f for f in path.parent.iterdir()
                                if f.stem == path.stem and f.suffix.lower() in {".shx", ".dbf", ".cpg", ".prj"}))
        version = []
        for part in paths:
            st = part.stat()
            version.append((part.name, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        return tuple(version)
    except OSError:
        return None


def _relation_oid(conn, name: str, lazy: bool) -> int | None:
    # CREATE OR REPLACE by a Query, Python or UnionScan invalidates the cache too.
    kind = "view" if lazy else "table"
    rows = conn.execute(
        f"SELECT {kind}_oid FROM duckdb_{kind}s() WHERE {kind}_name = ? "
        "AND database_name = current_database() AND schema_name = current_schema()", [name],
    ).fetchall()
    return rows[0][0] if rows else None


def execute_scan(op: Scan, state: ExecState) -> IntermResult:
    path = os.path.abspath(os.path.join(state.dataset_dir, op.file))
    records = getattr(state, "_source_records", {})
    record = lookup_source_record(records, path, state.dataset_dir)
    physical = Path(physical_path_for_record(record, state.dataset_dir) if record else path)
    if "#" in path and not record and not physical.is_file():
        physical = Path(path.partition("#")[0])
    version = _file_version(physical)
    signature = (version, op.skip, op.encoding)
    source = state.scan_sources.get(path)
    if source:
        alias = source.alias
        base = source.loader_info["table_name"]
    else:
        alias = addressed_table_name(path, state.dataset_dir) or _alias_from_file(op.file)
        base = make_table_name(path, state.dataset_dir)
        occupied = {n.translate(_IDENTIFIER_CASE) for item in state.scan_sources.values()
                    for n in (item.alias, item.loader_info["table_name"])}
        occupied.update(n.translate(_IDENTIFIER_CASE) for key, table in state.loaded_tables.items()
                        for n in (key, table.duckdb_name))
        if base.translate(_IDENTIFIER_CASE) in occupied:
            base = mangle_table("scan_file", path)
        if alias.translate(_IDENTIFIER_CASE) in occupied:
            alias = base

    columns = tuple(op.columns or ())
    duckdb_name = base
    if columns:
        first = source.first_projection if source and source.first_projection else columns
        seed = f"{alias}|proj" if columns == first else repr((alias, columns))
        duckdb_name = mangle_table("scan_proj", seed)
    # DuckDB aliases are case-insensitive, including names of lazy source views.
    result_alias = duckdb_name if alias.translate(_IDENTIFIER_CASE) == base.translate(_IDENTIFIER_CASE) else alias
    lazy = bool(source and source.loader_info.get("is_lazy"))
    reusable = (source is not None and version is not None and source.signature == signature
                and source.relation_oid is not None
                and source.relation_oid == _relation_oid(state.conn, base, lazy))
    previous = state.loaded_tables.get(result_alias)
    if (reusable and previous and previous.duckdb_name == duckdb_name
            and source.last_scan == (columns, _relation_oid(state.conn, duckdb_name, lazy))):
        info = state.loaded_tables.pop(result_alias)
        state.loaded_tables[result_alias] = info
        first_step = _find_first_load_step(state, info.duckdb_name)
        since = f" since step {first_step}" if first_step is not None else ""
        state.pending_rewrites.append({
            "rule": "redundant_scan",
            "action": (
                f"table {info.duckdb_name!r} already loaded{since}; "
            ),
            "reason": "scan no-op (file already in loaded_tables)",
        })
        return IntermResult(
            duckdb_name=info.duckdb_name, columns=info.columns,
            row_count=info.row_count, physical_kind="redundant_scan",
        )
    if reusable:
        info = source.loader_info
    else:
        info = load_one_source(path, state.conn, summary_map=records, dataset_dir=state.dataset_dir,
                               table_name=base)
    if info is None or info.get("row_count", -1) < 0:
        physical = Path(op.file.partition("#")[0])
        if physical.is_relative_to(state.dataset_dir):
            physical = physical.relative_to(state.dataset_dir)
        units = [
            record.file_path for record in getattr(state, "_source_records", {}).values()
            if record.physical_path == str(physical) and record.kind == "table"
            and record.unit_id.startswith(("member:", "sqlite:"))
        ]
        if units:
            raise ScanError(
                "scan_load_failed",
                brief=f"Could not scan {op.file}. Available table units: " + ", ".join(units[:5]),
                suggestion="Pass an exact table unit path to Scan.",
            )
        raise ScanError(
            "scan_load_failed",
            brief=f"loader could not load: {path}",
            suggestion=(
                "Scan only ingests formats it recognizes deterministically. "
                "If this file's format isn't one of them, read it with a "
                "Python op instead — it can import any installed library on "
                "demand and return a DataFrame, which lands as a table. If the "
                "path/file is wrong, Discover/Scan a different source covering "
                "the same data."
            ),
        )

    if not reusable:
        if source:
            state.query_reuse_start = len(state.trajectory) + 1
            # A prior full scan or lazy projection can now have a stale preview.
            for key, table in list(state.loaded_tables.items()):
                if os.path.abspath(os.path.join(state.dataset_dir, table.source_path)) == path:
                    del state.loaded_tables[key]
        source = ScanSource(alias, info, signature, _relation_oid(state.conn, base, bool(info.get("is_lazy"))),
                            source.first_projection if source else ())
        state.scan_sources[path] = source

    rc = info["row_count"]
    if columns:
        if not source.first_projection:
            source.first_projection = columns
        issues = list(info.get("issues", ()))
        projection = _projection_sql(state.conn, base, columns, issues=issues)
        kind = "VIEW" if info.get("is_lazy") else "TABLE"
        state.conn.execute(f"CREATE OR REPLACE {kind} {q(duckdb_name)} AS SELECT {projection} FROM {q(base)}")
        cursor = state.conn.execute(f"SELECT * FROM {q(duckdb_name)} LIMIT 3")
        schema = [(col[0], str(col[1])) for col in cursor.description]
        names = [name for name, _ in schema]
        samples = [dict(zip(names, row)) for row in cursor.fetchall()]
        quality = {} if info.get("is_lazy") else _analyze_data_quality(state.conn, duckdb_name, schema, rc)
        info = dict(info, columns_info=schema, sample_rows=samples, issues=issues, data_quality=quality)

    result = _register(state, result_alias, duckdb_name, op.file, info, rc)
    oid = _relation_oid(state.conn, duckdb_name, bool(info.get("is_lazy"))) if columns else source.relation_oid
    source.last_scan = (columns, oid) if oid is not None else None
    return result


def _ci_glob_variant(pattern: str) -> str | None:
    """Convert a glob pattern to a case-insensitive variant: each letter c →
    a [cC] character class.

    Lets '*.SP3' match '.sp3' on disk (and vice versa) — glob/fnmatch is
    case-sensitive on Linux, and the extension-case drift common in
    scientific data (SP3/sp3, CDF/cdf) would yield 0 hits.
    Returns None when the pattern already contains a character class [...]
    (no conversion, to avoid breaking the existing class); the caller then
    skips the CI rescue.
    """
    if "[" in pattern or "]" in pattern:
        return None
    return "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else c
                   for c in pattern)


def _expand_glob_files(files: tuple[str, ...], state: ExecState) -> list[str]:
    """Expand glob patterns in `files` against source_index first, then
    file system. Plain paths pass through unchanged.

    Accept glob patterns directly for batch loading files with compatible schemas.

    Resolution order per token:
      1. plain path (no `*?[`) → pass through
      2. glob pattern → try source_index path-pattern listing first
         (consistent with Discover fast-path)
      3. fallback: `glob.glob(..., recursive=True)` against dataset_dir
    """
    import fnmatch
    import glob as _g
    from pathlib import Path as _P

    out: list[str] = []
    seen: set[str] = set()
    src_index = getattr(state, "_source_index", None)
    sources = src_index.get("sources", []) if src_index else []

    def _push(p: str) -> None:
        if p and p not in seen:
            seen.add(p)
            out.append(p)

    for tok in files:
        if not tok or not any(c in tok for c in "*?["):
            _push(tok)
            continue
        norm = (tok.replace("/**/", "/").replace("/**", "/")
                   .replace("**/", "/").replace("**", "*"))
        pat = "*" + norm.strip("*") + "*"
        sidx_hits: list[str] = []
        for entry in sources:
            p = entry.get("path", "") or ""
            if fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p.lower(), pat.lower()):
                sidx_hits.append(p)
        if sidx_hits:
            # A dual-classified text source may be indexed both as the bare
            # physical file and as its tabular ``#main`` unit. Loading both
            # unions the same rows twice. Prefer the explicit table unit;
            # distinct fragments such as Excel sheets remain untouched.
            main_physical_paths = {
                p.rsplit("#", 1)[0]
                for p in sidx_hits
                if "#" in p and p.rsplit("#", 1)[1].lower() == "main"
            }
            for p in sidx_hits:
                if p in main_physical_paths:
                    continue
                _push(p)
            continue
        anchor = tok if _P(tok).is_absolute() else str(_P(state.dataset_dir) / tok)
        fs_hits = _g.glob(anchor, recursive=True)
        if not fs_hits:
            ci = _ci_glob_variant(anchor)
            if ci is not None:
                fs_hits = _g.glob(ci, recursive=True)
        for fs_hit in fs_hits:
            try:
                rel = str(_P(fs_hit).relative_to(_P(state.dataset_dir)))
            except ValueError:
                rel = fs_hit
            _push(rel)
    return out


def execute_union_scan(op: UnionScan, state: ExecState) -> IntermResult:
    """Multi-file UnionScan: load each file, then `UNION ALL BY NAME`.

    Aligns with auto-union semantics:
      - `src_col` stores the file **basename stem** (no extension, no
        directory), matching auto-union's `source_file` column. Agent does
        not need to SPLIT_PART out the state name.

    Schema-compat guard: before union, sample each file and check value
    patterns of common columns. If same-named columns have completely
    disjoint patterns across files -> fail-fast, steering the agent to
    Scan+JOIN instead. Otherwise a hard union would silently corrupt SQL
    on same-named-different-semantic columns.

    Glob expansion: any item in `op.files` containing `*?[` goes through
    _expand_glob_files, aligning with shell `cat dir/*.csv` ergonomics.
    """
    expanded_files = _expand_glob_files(op.files, state)
    per_file: list[tuple[str, str]] = []   # (orig_file_path_or_name, duckdb_table)
    any_lazy = False
    total_row_count = 0
    for f in expanded_files:
        path = f if Path(f).is_absolute() else str(Path(state.dataset_dir) / f)
        info = load_one_source(
            path, state.conn, summary_map=getattr(state, "_source_records", {}), dataset_dir=state.dataset_dir,
            existing_tables={},
        )
        if info is None or info.get("row_count", -1) < 0:
            continue
        base = info["table_name"]
        is_lazy = bool(info.get("is_lazy"))
        tagged = mangle_table("scan_src", f"{f}|{base}")
        relation_kind = "VIEW" if is_lazy else "TABLE"
        # src_col value uses basename stem (no extension), not full path
        src_stem = _alias_from_file(f) if "#" in f else Path(f).stem
        if f.partition("#")[2].startswith(("member:", "sqlite:")):
            src_stem = f
        src_label = src_stem.replace("'", "''")
        state.conn.execute(
            f"CREATE OR REPLACE {relation_kind} {q(tagged)} AS "
            f"SELECT *, '{src_label}' AS {q(op.src_col)} FROM {q(base)}"
        )
        per_file.append((f, tagged))
        any_lazy = any_lazy or is_lazy
        total_row_count += int(info["row_count"])
    if not per_file:
        raise RuntimeError(
            f"PyUnionScan: no file loaded from {op.files} "
            f"(expanded: {expanded_files[:3]}{'…' if len(expanded_files)>3 else ''})"
        )

    if len(per_file) >= 2:
        incompat = _check_union_compat(per_file, state.conn, op.src_col)
        if incompat:
            details = "\n  - " + "\n  - ".join(incompat)
            raise RuntimeError(
                f"UnionScan refused: same-named column(s) carry different "
                f"value patterns across files (would silently corrupt SQL on "
                f"the merged table).{details}\n"
                f"How to resolve — judge whether the columns SHARE semantic "
                f"or DIFFER in semantic, then pick one:\n"
                f"  (A) SAME semantic, different formatting (e.g. plain int "
                f"vs thousands-comma '1,234', currency '$5.00', percent '4%', "
                f"unit-suffix '10K'): use Python op — `pd.read_csv` each file, "
                f"clean via `df[col].astype(str).str.replace(r'[\\$,%]','',"
                f"regex=True).astype(float)`, then `pd.concat`.\n"
                f"  (B) DIFFERENT semantic (e.g. price in currency vs quantity "
                f"as count, or text categories vs numeric measurements): use "
                f"separate Scan + Query JOIN on a shared key."
            )

    union_sql = " UNION ALL BY NAME ".join(f"SELECT * FROM {q(t)}" for _, t in per_file)
    table = mangle_table("scan_union", "|".join(f for f, _ in per_file))
    union_relation_kind = "VIEW" if any_lazy else "TABLE"
    state.conn.execute(
        f"CREATE OR REPLACE {union_relation_kind} {q(table)} AS {union_sql}"
    )

    if op.columns:
        projection = _projection_sql(state.conn, table, (*op.columns, op.src_col))
        proj = mangle_table("scan_union_proj", table + "|proj")
        state.conn.execute(
            f"CREATE OR REPLACE {union_relation_kind} {q(proj)} AS "
            f"SELECT {projection} FROM {q(table)}"
        )
        table = proj

    alias = f"union_{len(state.loaded_tables)}"
    rc = (
        total_row_count
        if any_lazy
        else state.conn.execute(f"SELECT COUNT(*) FROM {q(table)}").fetchone()[0]
    )
    has_glob_spec = any(
        ("*" in f) or ("?" in f) or ("[" in f) for f in (op.files or ())
    )
    source_path_value = (
        ", ".join(op.files) if has_glob_spec else ", ".join(expanded_files)
    )
    ir = _register(
        state, alias, table, source_path_value,
        info={"columns_info": [], "sample_rows": [], "is_lazy": any_lazy}, rc=rc,
    )
    # Deduplication needs the expanded paths even when the displayed source is a glob.
    setattr(state.loaded_tables[alias], "src_files", list(expanded_files))
    return ir


def _alias_from_file(file: str) -> str:
    # Include the fragment so sheets of the same workbook have distinct aliases.
    if "#" in file:
        base_part, sheet = file.split("#", 1)
        stem = Path(base_part).stem
        sheet_token = re.sub(r"[^a-zA-Z0-9]+", "_", sheet).strip("_")[:20]
        alias = f"{stem}__{sheet_token}"
    else:
        alias = Path(file).stem
    return alias.replace("-", "_").replace(".", "_")[:60] or "scan"


def _find_first_load_step(state: ExecState, duckdb_name: str) -> int | None:
    """First Scan/UnionScan step idx in trajectory that produced duckdb_name; None if absent."""
    for s in state.trajectory:
        if s.op_kind not in ("Scan", "UnionScan"):
            continue
        if s.success and s.result and s.result.duckdb_name == duckdb_name:
            return s.step_idx
    return None


_PATTERN_RX = [
    ("currency",      re.compile(r"^\s*[$€£¥]")),
    ("percent",       re.compile(r"%\s*$")),
    ("date_iso",      re.compile(r"^\s*\d{4}-\d{2}-\d{2}")),
    ("date_slash",    re.compile(r"^\s*\d{1,2}/\d{1,2}/\d{2,4}")),
    ("unit_suffix",   re.compile(r"^\s*-?[\d.,]+\s*[KMBkmb]\s*$")),
    ("scientific",    re.compile(r"^\s*-?\d+(\.\d+)?[eE][-+]?\d+\s*$")),
    ("int_thousands", re.compile(r"^\s*-?\d{1,3}(,\d{3})+\s*$")),
    ("float_dot",     re.compile(r"^\s*-?\d+\.\d+\s*$")),
    ("int_plain",     re.compile(r"^\s*-?\d+\s*$")),
]

# Numeric family: these labels all denote ordinary numbers. DuckDB may widen
# a mixed column to VARCHAR during UNION, but it preserves the original value;
# downstream SQL can remove thousands separators before casting. Formatting
# differences therefore are not evidence of different column semantics.
# Currency, percent, unit suffixes and dates remain outside this family.
_NUMERIC_FAMILY: frozenset[str] = frozenset({
    "int_plain", "int_thousands", "float_dot", "scientific",
})


def _value_pattern(s: str) -> str:
    """Single cell string -> pattern label. 'text' if no match."""
    for label, rx in _PATTERN_RX:
        if rx.search(s):
            return label
    return "text"


def _fold_pattern_family(pats: set[str]) -> set[str]:
    """Fold numeric sub-family into a single 'numeric' label; other labels untouched.
    Used to normalize before union-compat disjoint check, avoiding int_plain /
    float_dot being mistaken as different semantics.
    """
    if not pats:
        return pats
    folded = {p for p in pats if p not in _NUMERIC_FAMILY}
    if pats & _NUMERIC_FAMILY:
        folded.add("numeric")
    return folded


def _column_patterns(conn, table: str, col: str, n: int = 8) -> set[str]:
    """Sample first n non-null non-empty strings of a column, return pattern set."""
    try:
        rows = conn.execute(
            f'SELECT CAST({q(col)} AS VARCHAR) FROM {q(table)} '
            f'WHERE {q(col)} IS NOT NULL '
            f'AND CAST({q(col)} AS VARCHAR) != \'\' LIMIT {n}'
        ).fetchall()
    except Exception:
        return set()
    return {_value_pattern(r[0]) for r in rows if r[0] is not None}


def _check_union_compat(
    per_file: list[tuple[str, str]], conn, src_col: str,
) -> list[str]:
    """Sample each table in per_file, return issue list for incompat same-named columns.

    Criterion: same column has **completely disjoint** pattern sets across
    files (and neither side is just 'text') -> treated as same-name-different-
    semantic; union would corrupt SQL.

    Skip cases:
      - Only common column is src_col (union scan tag), not a conflict;
      - Either side's pattern is empty (all NULL/empty), undecidable, pass;
      - Either side has only 'text' label, pass (free text is naturally diverse).
    """
    file_cols: dict[str, list[str]] = {}
    for path, tbl in per_file:
        try:
            cols = [r[0] for r in conn.execute(f'DESCRIBE SELECT * FROM {q(tbl)}').fetchall()
                    if r[0] != src_col]
        except Exception:
            cols = []
        file_cols[path] = cols

    paths = list(file_cols.keys())
    if len(paths) < 2:
        return []
    common = set(file_cols[paths[0]])
    for p in paths[1:]:
        common &= set(file_cols[p])
    if not common:
        return []

    issues: list[str] = []
    for col in sorted(common):
        per_pat = {}        # path -> raw pattern set (used in error message)
        per_pat_fold = {}   # path -> folded pattern set (used for disjoint check)
        for path, tbl in per_file:
            raw = _column_patterns(conn, tbl, col)
            per_pat[path] = raw
            per_pat_fold[path] = _fold_pattern_family(raw)
        # Pairwise disjoint check (folded sets, to avoid int_plain<->float_dot false-positive)
        items = list(per_pat_fold.items())
        for i in range(len(items)):
            pa, sa = items[i]
            if not sa or sa == {"text"}:
                continue
            for j in range(i + 1, len(items)):
                pb, sb = items[j]
                if not sb or sb == {"text"}:
                    continue
                if sa & sb:
                    continue
                issues.append(
                    f"column {col!r}: "
                    f"{Path(pa).name} has values like {sorted(per_pat[pa])}, "
                    f"{Path(pb).name} has values like {sorted(per_pat[pb])}"
                )
                break
    return issues

