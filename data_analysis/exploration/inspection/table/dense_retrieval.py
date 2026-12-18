
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence


_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_CACHE_VERSION = "2026-08-05.1"
_TEXT_DTYPES = frozenset({"VARCHAR", "MIXED"})
_MAX_TEXT_CELLS = 3_000
_MODEL: Any | None = None


def _cache_root() -> Path:
    return Path(__file__).resolve().parents[2] / ".cache" / "table_dense"


def _cache_key(documents: Sequence[str]) -> str:
    payload = json.dumps(
        [_CACHE_VERSION, _MODEL_NAME, *documents],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _get_model(cache_root: Path) -> Any:
    global _MODEL
    if _MODEL is None:
        from fastembed import TextEmbedding

        _MODEL = TextEmbedding(
            model_name=_MODEL_NAME,
            cache_dir=str(cache_root / "models"),
            threads=4,
            cuda=False,
            local_files_only=False,
        )
    return _MODEL


def _save_vectors(path: Path, vectors: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".npy",
            delete=False,
        ) as handle:
            temporary = handle.name
        np.save(temporary, vectors.astype(np.float16))
        os.replace(temporary, path)
    except Exception:
        if temporary:
            try:
                Path(temporary).unlink()
            except OSError:
                pass
        raise


def dense_text_cell_row_scores(
    context: str,
    columns: Sequence[tuple[str, str]],
    rows: Sequence[Sequence[Any]],
    *,
    cache_root: Path | None = None,
) -> tuple[
    list[float] | None,
    list[int | None] | None,
    dict[str, Any],
]:
    """Retrieve unique text cells and return row scores with the best-matching column."""

    text_columns = {
        index
        for index, (_name, dtype) in enumerate(columns)
        if str(dtype).upper() in _TEXT_DTYPES
    }
    cell_locations: dict[str, list[tuple[int, int]]] = {}
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            if column_index not in text_columns or not isinstance(value, str):
                continue
            text = value.strip()
            if not text:
                continue
            name = columns[column_index][0] or str(column_index)
            cell_locations.setdefault(
                f"{name}: {text}", []
            ).append((row_index, column_index))

    documents = list(cell_locations)
    if not documents:
        return None, None, {
            "status": "not_applicable",
            "method": "bge_small_text_cells",
            "text_cells": 0,
        }
    if len(documents) > _MAX_TEXT_CELLS:
        return None, None, {
            "status": "not_applicable",
            "method": "bge_small_text_cells",
            "text_cells": len(documents),
            "reason": "text_cell_limit",
            "max_text_cells": _MAX_TEXT_CELLS,
        }

    root = cache_root or _cache_root()
    vector_path = root / "vectors" / f"{_cache_key(documents)}.npy"
    cache_existed = vector_path.is_file()
    cache_status = "miss"
    started = perf_counter()
    try:
        import numpy as np

        model = _get_model(root)
        vectors = None
        if cache_existed:
            try:
                loaded = np.load(vector_path, allow_pickle=False)
                if loaded.ndim == 2 and loaded.shape[0] == len(documents):
                    vectors = loaded.astype(np.float32)
                    cache_status = "hit"
            except (OSError, ValueError):
                pass
        if vectors is None:
            cache_status = "rebuild" if cache_existed else "miss"
            vectors = np.asarray(
                list(model.passage_embed(documents, batch_size=256)),
                dtype=np.float32,
            )
            _save_vectors(vector_path, vectors)
        encoded_seconds = perf_counter() - started

        query_started = perf_counter()
        query_vector = np.asarray(list(model.query_embed(context))[0], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != query_vector.shape[0]:
            raise ValueError("dense table cache dimension mismatch")
        cell_scores = vectors @ query_vector
        row_scores = [-math.inf] * len(rows)
        row_matches: list[int | None] = [None] * len(rows)
        for cell_index, document in enumerate(documents):
            score = float(cell_scores[cell_index])
            for row_index, column_index in cell_locations[document]:
                if score > row_scores[row_index]:
                    row_scores[row_index] = score
                    row_matches[row_index] = column_index

        query_seconds = perf_counter() - query_started
    except Exception as error:
        return None, None, {
            "status": "unavailable",
            "method": "bge_small_text_cells",
            "model": _MODEL_NAME,
            "text_cells": len(documents),
            "error_type": type(error).__name__,
        }

    return row_scores, row_matches, {
        "status": "ok",
        "method": "bge_small_text_cells",
        "model": _MODEL_NAME,
        "text_cells": len(documents),
        "cache": cache_status,
        "embedding_seconds": round(encoded_seconds, 6),
        "query_seconds": round(query_seconds, 6),
    }
