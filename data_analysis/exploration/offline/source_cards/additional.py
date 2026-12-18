"""Source cards for statistical tables, Feather, XML and slide inputs."""

import codecs

from ....operators.physical.format_readers import read_feather, read_statistics
from ....operators.physical.xml_source import xml_records, xml_root
from .core import _shorten, _table_unit
from .text import _document_unit_from_text


def profile_statistics(path, budget):
    frame, meta = read_statistics(path, budget.profile_rows + 1)
    count = len(frame) if len(frame) <= budget.profile_rows else None
    frame = frame.head(budget.profile_rows)
    return _table_unit(
        name=path.name, locator={"type": "statistical_table"}, rows=frame.to_dict("records"),
        column_names=list(frame.columns), declared_types=meta.readstat_variable_types,
        row_count=count, budget=budget,
    )


def profile_feather(path, budget):
    table = read_feather(path, budget.profile_rows + 1)
    return _table_unit(
        name=path.name, locator={"type": "feather_file"},
        rows=table.slice(0, budget.profile_rows).to_pylist(), column_names=table.column_names,
        declared_types={field.name: str(field.type) for field in table.schema},
        row_count=table.num_rows if table.num_rows <= budget.profile_rows else None, budget=budget,
    )


def profile_xml(path, directory, budget):
    if path.stat().st_size <= budget.max_structured_bytes:
        root = xml_root(path)
        rows = xml_records(root)
        if rows is not None:
            names = list(dict.fromkeys(key for row in rows for key in row))
            return _table_unit(
                name=root[0].tag, locator={"type": "xml_records"}, column_names=names,
                declared_types=dict.fromkeys(names, "VARCHAR"), rows=rows[:budget.profile_rows],
                row_count=len(rows), budget=budget,
            )
        encoding = root.getroottree().docinfo.encoding or "utf-8"
        with path.open("rb") as handle:
            raw = handle.read(budget.max_text_bytes + 1)
        complete = len(raw) <= budget.max_text_bytes
        decoder = codecs.getincrementaldecoder(encoding)()
        text = decoder.decode(raw[:budget.max_text_bytes], final=complete).removeprefix("\ufeff")
        unit, _ = _document_unit_from_text(path, directory, "xml", budget, text=text,
                                           complete=complete, text_encoding=encoding.lower())
        profile = unit["profile"]
        profile["title"] = root.tag
        # A section starts on the actual source line of an XML field.
        outline = []
        previous_line = 0
        for node in root.iter():
            if len(node) and not node.attrib:
                continue
            if node.sourceline == previous_line:
                continue
            if len(outline) == budget.max_outline_items:
                break
            previous_line = node.sourceline
            field_path = "/".join([*(a.tag for a in reversed(list(node.iterancestors()))), node.tag])
            values = [*(f"{key}={value}" for key, value in node.attrib.items()), node.text or ""]
            outline.append({
                "title": field_path, "level": 1,
                "hint": _shorten(" ".join(values).strip(), budget.max_value_chars),
                "locator": {"type": "line_range", "start": node.sourceline, "end": None},
            })
        profile["outline"] = outline
        return unit
    return _document_unit_from_text(path, directory, "xml", budget)[0]


def _slide_text(shapes):
    for shape in shapes:
        if hasattr(shape, "shapes"):
            yield from _slide_text(shape.shapes)
        elif shape.has_text_frame and shape.text.strip():
            yield shape.text.strip()
        elif shape.has_table:
            for row in shape.table.rows:
                yield " | ".join(cell.text for cell in row.cells)


def presentation_lines(path):
    from pptx import Presentation

    presentation = Presentation(path)
    for number, slide in enumerate(presentation.slides, 1):
        title = slide.shapes.title
        heading = title.text.strip() if title is not None else ""
        yield f"# Slide {number} {heading}".rstrip()
        for text in _slide_text(slide.shapes):
            yield from text.splitlines()
        yield ""


def profile_presentation(path, directory, budget):
    lines = []
    size = 0
    complete = True
    for line in presentation_lines(path):
        size += len(line.encode()) + 1
        if size > budget.max_text_bytes:
            complete = False
            break
        lines.append(line)
    return _document_unit_from_text(path, directory, "md", budget, text="\n".join(lines),
                                    complete=complete, text_encoding="utf-8")[0]
