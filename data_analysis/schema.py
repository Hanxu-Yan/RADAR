
from __future__ import annotations

from dataclasses import dataclass, field



@dataclass
class GroupManifest:
    """One entry per source-group.  ~1 line per group in the LLM prompt."""
    group_id: str
    label: str
    summary: str
    n_files: int
    top_columns: list[str]
    file_list: list[str]   # bare file paths for file-level shortlist
    value_hints: dict[str, list[str]] = field(default_factory=dict)  # col -> top values

