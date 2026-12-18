
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.*?)\s*$")
_FENCE_RE = re.compile(r"^\s*([\x60~]{3,})")
_LIST_RE = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")


@dataclass(frozen=True)
class DocumentBlock:
    """Source-text block whose line and column ranges are 1-based and closed, while character offsets are half-open."""

    kind: str
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]
    text: str
    node_path: str | None = None
    start_column: int | None = None
    end_column: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None


def read_line_range(
    path: Path,
    locator: dict[str, Any],
    *,
    encoding: str = "utf-8-sig",
) -> list[tuple[int, str]]:
    """Read source lines using the Source Card's closed-interval locator."""

    if locator.get("type") != "line_range":
        raise ValueError(f"unsupported document locator: {locator!r}")
    try:
        start = int(locator["start"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid line-range start: {locator!r}") from error
    if start < 1:
        raise ValueError(f"line-range start must be positive: {locator!r}")

    raw_end = locator.get("end")
    try:
        end = int(raw_end) if raw_end is not None else None
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid line-range end: {locator!r}") from error
    if end is not None and end < start:
        raise ValueError(f"line-range end precedes start: {locator!r}")

    selected: list[tuple[int, str]] = []
    with path.open(encoding=encoding) as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number < start:
                continue
            if end is not None and line_number > end:
                break
            selected.append((line_number, line.rstrip("\r\n")))
    if not selected and (start != 1 or end is not None):
        raise ValueError(f"line range starts past end of file: {locator!r}")
    return selected


def _heading(line: str) -> tuple[int, str] | None:
    match = _HEADING_RE.match(line)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip().strip("#").strip()


def _fence_marker(line: str) -> tuple[str, int] | None:
    match = _FENCE_RE.match(line)
    if not match:
        return None
    marker = match.group(1)
    if len(set(marker)) != 1:
        return None
    return marker[0], len(marker)


def _is_fence_close(line: str, marker: tuple[str, int]) -> bool:
    stripped = line.strip()
    return (
        stripped
        and set(stripped) == {marker[0]}
        and len(stripped) >= marker[1]
    )


def _is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return (
        len(cells) >= 2
        and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)
    )


def _is_table_start(
    lines: Sequence[tuple[int, str]],
    index: int,
) -> bool:
    return (
        index + 1 < len(lines)
        and "|" in lines[index][1]
        and _is_table_separator(lines[index + 1][1])
    )


def parse_markdown_blocks(
    lines: Sequence[tuple[int, str]],
) -> list[DocumentBlock]:
    """Split source lines into paragraphs, lists, tables, and code blocks."""

    blocks: list[DocumentBlock] = []
    heading_stack: list[tuple[int, str]] = []
    index = 0

    def append_block(kind: str, start: int, stop: int) -> None:
        block_lines = lines[start:stop]
        blocks.append(DocumentBlock(
            kind=kind,
            start_line=block_lines[0][0],
            end_line=block_lines[-1][0],
            heading_path=tuple(title for _level, title in heading_stack),
            text="\n".join(line for _number, line in block_lines),
        ))

    while index < len(lines):
        line = lines[index][1]
        if not line.strip():
            index += 1
            continue

        if (heading := _heading(line)) is not None:
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            index += 1
            continue

        if (marker := _fence_marker(line)) is not None:
            stop = index + 1
            while stop < len(lines):
                if _is_fence_close(lines[stop][1], marker):
                    stop += 1
                    break
                stop += 1
            append_block("code", index, stop)
            index = stop
            continue

        if _is_table_start(lines, index):
            stop = index + 2
            while (
                stop < len(lines)
                and lines[stop][1].strip()
                and "|" in lines[stop][1]
            ):
                stop += 1
            append_block("table", index, stop)
            index = stop
            continue

        if _LIST_RE.match(line):
            stop = index + 1
            while stop < len(lines):
                candidate = lines[stop][1]
                if not candidate.strip():
                    break
                if (
                    _heading(candidate) is not None
                    or _fence_marker(candidate) is not None
                    or _is_table_start(lines, stop)
                ):
                    break
                if _LIST_RE.match(candidate) or candidate[:1].isspace():
                    stop += 1
                    continue
                break
            append_block("list", index, stop)
            index = stop
            continue

        stop = index + 1
        while stop < len(lines):
            candidate = lines[stop][1]
            if not candidate.strip():
                break
            if (
                _heading(candidate) is not None
                or _fence_marker(candidate) is not None
                or _LIST_RE.match(candidate)
                or _is_table_start(lines, stop)
            ):
                break
            stop += 1
        append_block("paragraph", index, stop)
        index = stop

    return blocks


_PATH_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _mapping_path(parent: str, key: str) -> str:
    if _PATH_KEY_RE.fullmatch(key):
        return f"{parent}.{key}"
    return f"{parent}[{json.dumps(key, ensure_ascii=False)}]"


def _sequence_path(parent: str, index: int) -> str:
    return f"{parent}[{index}]"


def parse_structured_blocks(
    text: str,
    format_name: str,
    *,
    max_block_chars: int = 2000,
) -> list[DocumentBlock]:
    """Split source text by JSON/YAML tree path, preferring the largest bounded subtrees."""

    if max_block_chars <= 0:
        raise ValueError("max_block_chars must be positive")
    normalized_format = format_name.casefold()
    if normalized_format not in {"json", "yaml", "yml"}:
        raise ValueError(f"unsupported structured document format: {format_name!r}")
    block_format = "yaml" if normalized_format in {"yaml", "yml"} else "json"

    # Validate JSON strictly before a permissive YAML parser can silently
    # accept invalid JSON.
    if normalized_format == "json":
        json.loads(text)

    import yaml
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    try:
        roots = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    except yaml.YAMLError as error:
        raise ValueError("structured document parsing failed") from error
    roots = [root for root in roots if root is not None]
    blocks: list[DocumentBlock] = []

    def append_node(node: Any, path: str, start_mark=None, end_mark=None) -> None:
        start = start_mark or node.start_mark
        end = end_mark or node.end_mark
        start_offset = start.index
        end_offset = end.index
        while end_offset > start_offset and text[end_offset - 1].isspace():
            end_offset -= 1
        raw_text = text[start_offset:end_offset]
        last_newline = text.rfind("\n", 0, end_offset)
        blocks.append(DocumentBlock(
            kind=f"{block_format}_node",
            start_line=start.line + 1,
            end_line=text.count("\n", 0, end_offset) + 1,
            heading_path=(),
            text=raw_text,
            node_path=path,
            start_column=start.column + 1,
            end_column=end_offset - (last_newline + 1),
            start_offset=start_offset,
            end_offset=end_offset,
        ))

    def split_node(
        node: Any,
        path: str,
        *,
        start_mark=None,
        end_mark=None,
        force_descend: bool = False,
    ) -> None:
        start = start_mark or node.start_mark
        end = end_mark or node.end_mark
        span_chars = end.index - start.index
        is_container = isinstance(node, (MappingNode, SequenceNode))
        if not force_descend and (span_chars <= max_block_chars or not is_container):
            append_node(node, path, start, end)
            return

        before = len(blocks)
        if isinstance(node, MappingNode):
            for key_node, value_node in node.value:
                split_node(
                    value_node,
                    _mapping_path(path, str(key_node.value)),
                    start_mark=key_node.start_mark,
                    end_mark=value_node.end_mark,
                )
        elif isinstance(node, SequenceNode):
            for index, item_node in enumerate(node.value):
                split_node(item_node, _sequence_path(path, index))
        elif isinstance(node, ScalarNode):
            append_node(node, path, start, end)

        # Empty mappings and sequences still need a searchable, locatable block.
        if len(blocks) == before:
            append_node(node, path, start, end)

    multiple_documents = len(roots) > 1
    for index, root in enumerate(roots):
        root_path = f"$doc[{index}]" if multiple_documents else "$"
        split_node(root, root_path, force_descend=True)
    return blocks

