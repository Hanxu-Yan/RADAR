"""Physical commit for an explicit Answer result."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import math
import re

from ...logical import Answer
from ....executor.state import ExecState, IntermResult
from ..source_record import lookup_source_record
from .normalize import coerce_answer_to_question_format


class AnswerError(RuntimeError):
    def __init__(self, kind: str, brief: str, suggestion: str = ""):
        super().__init__(brief)
        self.kind = kind
        self.brief = brief
        self.suggestion = suggestion


_COLUMN_TOKEN_ALIASES = {
    "avg": "average",
    "no": "count",
    "num": "count",
    "number": "count",
}
_GENERIC_TEMPLATE_TOKENS = {
    "average", "count", "date", "id", "name", "number", "rank",
    "ranking", "result", "total", "type", "value", "year",
}


def _word_tokens(value: str) -> set[str]:
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(value))
    tokens: set[str] = set()
    for raw in re.findall(r"[a-z0-9]+", value.casefold()):
        token = _COLUMN_TOKEN_ALIASES.get(raw, raw)
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        tokens.add(token)
    return tokens


def _exported_csv_rows(path: Path, dialect: dict):
    """Read a DuckDB export using its explicit separator, quote and escape options."""
    import duckdb

    options = ", ".join(f"{key}=?" for key in dialect)
    try:
        with duckdb.connect() as conn:
            rows = conn.execute(
                f"FROM read_csv(?, header=false, all_varchar=true, {options})",
                [str(path), *dialect.values()],
            )
            while batch := rows.fetchmany(2048):
                for row in batch:
                    yield [field or "" for field in row]
    except duckdb.Error as error:
        raise AnswerError("artifact_csv_invalid", f"Could not read CSV export {path}: {error}") from error


def _read_csv_shape(
    path: Path, *, validate_rows: bool = True, dialect: dict | None = None,
) -> tuple[list[str], bool]:
    """Return the header and whether the CSV contains any data records."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                reader = _exported_csv_rows(path, dialect) if dialect else csv.reader(handle, strict=True)
                header = [str(column) for column in next(reader, [])]
                if not header:
                    raise AnswerError(
                        "artifact_csv_empty",
                        f"CSV artifact has no header: {path}",
                        suggestion="Write a parseable CSV with a non-empty header.",
                    )
                if not validate_rows:
                    return header, any(reader)

                normalized = [column.strip() for column in header]
                duplicates = [
                    name for name, count in Counter(normalized).items()
                    if count > 1
                ]
                if duplicates:
                    shown = ", ".join(repr(name) for name in duplicates[:8])
                    raise AnswerError(
                        "artifact_csv_header_invalid",
                        f"CSV artifact has duplicate column name(s): {shown}",
                        suggestion="Write each output column exactly once.",
                    )

                unnamed_positions = [
                    index for index, column in enumerate(normalized)
                    if not column or re.fullmatch(
                        r"Unnamed:\s*\d+", column, flags=re.IGNORECASE,
                    )
                ]
                sequential_unnamed = {
                    index: True for index in unnamed_positions
                }
                row_count = 0
                for row_number, row in enumerate(reader, start=2):
                    if len(row) != len(header):
                        raise AnswerError(
                            "artifact_csv_invalid",
                            f"CSV artifact row {row_number} has {len(row)} "
                            f"field(s), but the header has {len(header)}: {path}",
                            suggestion=(
                                "Rewrite the CSV so every data row has exactly "
                                "the same number of fields as the header."
                            ),
                        )
                    for index in unnamed_positions:
                        if row[index].strip() != str(row_count):
                            sequential_unnamed[index] = False
                    row_count += 1

                accidental_indexes = [
                    header[index]
                    for index, sequential in sequential_unnamed.items()
                    if sequential and row_count > 0
                ]
                if accidental_indexes:
                    shown = ", ".join(
                        repr(name) for name in accidental_indexes
                    )
                    raise AnswerError(
                        "artifact_csv_implicit_index",
                        f"CSV artifact contains an implicit sequential index "
                        f"column: {shown}",
                        suggestion=(
                            "Rewrite the CSV without the accidental dataframe index."
                        ),
                    )
                return header, row_count > 0
        except UnicodeDecodeError as error:
            last_error = error
        except csv.Error as error:
            raise AnswerError(
                "artifact_csv_invalid",
                f"CSV artifact is not parseable: {path}: {error}",
                suggestion=(
                    "Rewrite the file with a valid CSV dialect, header, "
                    "and consistent rows."
                ),
            ) from error
    raise AnswerError(
        "artifact_csv_invalid",
        f"CSV artifact could not be decoded: {path}: {last_error}",
        suggestion="Rewrite the file as UTF-8 CSV.",
    )


def _template_columns(path: Path, state: ExecState) -> list[str]:
    records = getattr(state, "_source_records", None)
    record = lookup_source_record(records, str(path), state.dataset_dir)
    filename = path.name.casefold()
    mentions_output = re.search(
        rf"(?<![\w.-]){re.escape(filename)}(?![\w.-])",
        state.question.casefold(),
    )
    if (
        record is None
        or getattr(record, "n_rows", None) != 0
        or mentions_output is None
    ):
        return []
    return [
        str(column.name)
        for column in (getattr(record, "columns", None) or [])
        if str(getattr(column, "name", "")).strip()
    ]


def _template_matches_question(columns: list[str], question: str) -> bool:
    """Exclude mismatched templates from the gate; at least one domain column must be grounded in the question."""
    if not columns or any('"' in column or "\n" in column for column in columns):
        return False
    template_tokens = set().union(*(_word_tokens(column) for column in columns))
    signal_tokens = template_tokens - _GENERIC_TEMPLATE_TOKENS
    if not signal_tokens:
        return False
    return bool(signal_tokens & _word_tokens(question))


def _extra_columns_after_preserving_template(
    expected_columns: list[str],
    actual_columns: list[str],
) -> list[str]:
    remaining = Counter(
        frozenset(_word_tokens(column)) for column in expected_columns
    )
    extra_columns: list[str] = []
    for column in actual_columns:
        signature = frozenset(_word_tokens(column))
        if remaining[signature] > 0:
            remaining[signature] -= 1
        else:
            extra_columns.append(column)
    if any(remaining.values()):
        return []
    return extra_columns


def _validate_template_columns(
    path: Path,
    state: ExecState,
    actual_columns: list[str],
) -> None:
    expected_columns = _template_columns(path, state)
    if not _template_matches_question(expected_columns, state.question):
        return
    if len(actual_columns) == len(expected_columns):
        return

    if len(actual_columns) > len(expected_columns):
        extra_columns = _extra_columns_after_preserving_template(
            expected_columns, actual_columns,
        )
        if not extra_columns:
            return
        shown = ", ".join(repr(column) for column in extra_columns[:8])
        if len(extra_columns) > 8:
            shown += f", +{len(extra_columns) - 8} more"
        raise AnswerError(
            "artifact_schema_mismatch",
            "CSV artifact preserves every original output-template column but "
            f"also includes {len(extra_columns)} extra column(s): {shown}",
            suggestion=(
                "Remove helper or derived columns that are not present in the explicit "
                "output template, then emit Answer again."
            ),
        )

    shown = ", ".join(repr(column) for column in expected_columns[:8])
    if len(expected_columns) > 8:
        shown += f", +{len(expected_columns) - 8} more"
    raise AnswerError(
        "artifact_schema_mismatch",
        f"CSV artifact has {len(actual_columns)} value columns, but the original "
        f"output template requires {len(expected_columns)}: {shown}",
        suggestion=(
            "Rewrite the artifact with every required value column from the original "
            "template. Equivalent header wording is allowed."
        ),
    )



def _validate_artifact_contract(path: Path, state: ExecState) -> None:
    if path.suffix.casefold() != ".csv":
        return
    stat = path.stat()
    dialect = next((
        obs["csv_dialect"] for step in reversed(state.trajectory) if step.result
        for obs in step.result.artifact_observations
        if obs.get("path") == str(path) and obs.get("bytes") == stat.st_size
        and obs.get("file_revision") == [stat.st_ino, stat.st_mtime_ns]
    ), None)
    actual_columns, has_data = _read_csv_shape(path, dialect=dialect)
    if not has_data and state.source_dir:
        _check_empty_template_output(path, state, actual_columns)
    _validate_template_columns(path, state, actual_columns)


def _check_empty_template_output(path: Path, state: ExecState, columns: list[str]) -> None:
    """Catch a lone numeric data row submitted in place of a template header."""
    question = state.question.casefold()
    filename = re.escape(path.name.casefold())
    if not re.search(r"\btemplates?\b", question):
        return
    if not re.search(rf"(?<![\w.-]){filename}(?![\w-]|\.[\w-])", question):
        return
    if re.search(r"\b(?:headerless|(?:without|no) (?:a |the )?(?:column )?headers?)\b", question):
        return
    try:
        for column in columns:
            float(column)
        relative_path = path.relative_to(Path(state.dataset_dir).resolve())
    except ValueError:
        return
    source = Path(state.source_dir).resolve()
    original = (source / relative_path).resolve()
    if not original.is_relative_to(source) or not original.is_file():
        return
    try:
        expected, had_data = _read_csv_shape(original, validate_rows=False)
    except (AnswerError, OSError):
        return
    if not had_data and len(columns) == len(expected) and columns != expected:
        raise AnswerError(
            "artifact_csv_missing_header",
            f"The CSV contains only a numeric record and has lost its template header {expected!r}.",
            suggestion="Restore the template header and put the computed values on a data row below it.",
        )


def _commit_artifact(op: Answer, state: ExecState) -> IntermResult:
    raw = op.result
    if isinstance(raw, str):
        requested = [raw]
        single = True
    elif isinstance(raw, list) and raw and all(isinstance(path, str) for path in raw):
        requested = raw
        single = False
    else:
        raise AnswerError(
            "artifact_result_invalid",
            "Answer(result_type='artifact') requires a file path or a "
            "non-empty list of file paths in result.",
        )

    resolved: list[Path] = []
    for item in requested:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = Path(state.dataset_dir) / path
        resolved.append(path.resolve())

    committed: list[str] = []
    run_started_ns = int(state.started_at * 1_000_000_000)
    for path in resolved:
        if not path.is_file():
            raise AnswerError(
                "artifact_missing",
                f"Artifact file does not exist: {path}",
                suggestion="Write the exact requested file with Python, then emit Answer again.",
            )
        if path.stat().st_mtime_ns < run_started_ns:
            raise AnswerError(
                "artifact_not_written",
                f"Artifact was not written during this run: {path}",
                suggestion=(
                    "The path is a pre-existing input/template. Write the "
                    "completed result with Python, then emit Answer again."
                ),
            )
        if path.stat().st_size == 0:
            raise AnswerError(
                "artifact_empty",
                f"Artifact file is empty: {path}",
                suggestion="Write the requested result content, then emit Answer again.",
            )
        _validate_artifact_contract(path, state)
        committed.append(str(path))

    result = committed[0] if single else committed
    return IntermResult(
        scalar=result,
        result_type=op.result_type,
        row_count=len(committed),
        physical_kind="answer_artifact",
    )


def execute_answer(op: Answer, state: ExecState) -> IntermResult:
    """Commit exactly the result carried by Answer; never infer one."""
    if op.result_type == "artifact":
        return _commit_artifact(op, state)

    if op.result_type in ("number", "string", "boolean"):
        if op.result is not None:
            valid = (
                op.result_type == "number"
                and isinstance(op.result, (int, float))
                and not isinstance(op.result, bool)
                and math.isfinite(float(op.result))
            ) or (
                op.result_type == "string" and isinstance(op.result, str)
            ) or (
                op.result_type == "boolean" and isinstance(op.result, bool)
            )
            if not valid:
                raise AnswerError(
                    "answer_result_type_mismatch",
                    f"result_type={op.result_type!r} does not match "
                    f"result={type(op.result).__name__}.",
                )
        result, result_type = coerce_answer_to_question_format(
            op.result, state.question, op.result_type,
        )
        return IntermResult(
            scalar=result,
            result_type=result_type,
            row_count=0 if result is None else 1,
            physical_kind="answer_result",
        )

    if op.result_type == "list":
        if not isinstance(op.result, list):
            raise AnswerError(
                "answer_result_type_mismatch",
                "result_type='list' requires result to be a JSON list.",
            )
        return IntermResult(
            scalar=op.result,
            result_type=op.result_type,
            row_count=len(op.result),
            physical_kind="answer_result",
        )

    if op.result_type == "json":
        if not isinstance(op.result, dict):
            raise AnswerError(
                "answer_result_type_mismatch",
                "result_type='json' requires result to be a JSON object.",
            )
        return IntermResult(
            scalar=op.result,
            result_type=op.result_type,
            row_count=1,
            physical_kind="answer_result",
        )

    if op.result_type == "table":
        if not isinstance(op.result, list) or not all(
            isinstance(row, dict) for row in op.result
        ):
            raise AnswerError(
                "answer_result_type_mismatch",
                "result_type='table' requires result to be a JSON list of row objects.",
            )
        return IntermResult(
            scalar=op.result,
            result_type=op.result_type,
            row_count=len(op.result),
            physical_kind="answer_result",
        )

    raise AnswerError(
        "unknown_result_type",
        f"Unknown result_type={op.result_type!r}",
    )


def try_extract_scalar(
    state: ExecState,
    table: str,
    row_count: int,
    columns: list[tuple[str, str]],
):
    """Extract the scalar observation of a 1x1 intermediate table."""
    if row_count != 1 or len(columns) != 1:
        return None
    pick = columns[0][0]
    try:
        rows = state.conn.execute(f'SELECT "{pick}" FROM "{table}" LIMIT 1').fetchall()
        return rows[0][0] if rows else None
    except Exception:
        return None
