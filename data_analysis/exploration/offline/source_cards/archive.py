"""Profile first-level ZIP members with the same readers used for standalone files."""
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

from ....operators.physical.archive_members import ZIP_BYTE_LIMIT, extract_member, zip_members


def profile_zip(path, budget, build_card):
    units = []
    inspected_bytes = 0
    truncated = False
    with ZipFile(path) as archive:
        for info, occurrence in zip_members(archive):
            if len(units) == budget.max_units:
                truncated = True
                break
            name = info.filename
            remaining = budget.max_units - len(units)
            try:
                if inspected_bytes + info.file_size > ZIP_BYTE_LIMIT:
                    raise ValueError("Archive profiling byte limit reached")
                if name.lower().endswith(".zip"):
                    raise ValueError("Nested ZIP listed without expanding it")
                inspected_bytes += info.file_size
                with extract_member(archive, info) as member:
                    child = build_card(member, member.parent, budget=replace(budget, max_units=remaining))
            except Exception as exc:
                child = {"format": Path(name).suffix.lower().lstrip("."), "units": [{
                    "id": "main", "name": name, "kind": "opaque", "profile": {},
                    "summary": str(exc), "parsing_hints": [],
                }]}
            prefix = "member:" + quote(name, safe="/")
            if occurrence:
                prefix += f":copy:{occurrence + 1}"
            for unit in child["units"]:
                locator = dict(unit.get("locator") or {"type": "file"})
                locator.update(archive_member=name, archive_occurrence=occurrence)
                units.append({
                    **unit, "id": f"{prefix}:{unit['id']}",
                    "name": f"{name} / {unit['name']}", "format": child["format"],
                    "summary": f"{name} / {unit['summary']}", "locator": locator,
                })
            truncated |= bool(child.get("units_truncated"))
    return units, truncated
