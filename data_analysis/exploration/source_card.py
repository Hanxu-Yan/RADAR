"""Generate lightweight, replayable Source Card JSONL for a data directory.

Design constraints:

* Each line represents one physical file; sheets, HTML tables, and document
  sections are stored in ``units``.
* Offline processing stores only inexpensive structural evidence, not full
  text or pre-generated fixed chunks.
* Every statistic is explicitly limited to the ``profiled_rows`` sample;
  use ``null`` when the total row count is unknown.
* Locators use 1-based inclusive coordinates, except RFC 6901 JSON Pointers.
* A single-file parse failure degrades honestly to an opaque unit without
  aborting the directory.

Command-line example:

    python -m data_analysis.exploration.source_card data/example/input
"""

from __future__ import annotations

from .offline.source_cards.builder import build_source_card, build_source_cards, main
from .offline.source_cards.core import (
    _column_names_look_suspicious,
    _select_header_row,
)
from .catalog.source_card_contract import ProfileBudget, source_card_cache_path


__all__ = [
    "ProfileBudget",
    "build_source_card",
    "build_source_cards",
    "source_card_cache_path",
]


if __name__ == "__main__":
    raise SystemExit(main())
