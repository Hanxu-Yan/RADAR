"""Resolve an archive member without treating its stored name as a filesystem path."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile


# Bound temporary disk use, including highly compressed members.
ZIP_BYTE_LIMIT = 1024 ** 3


def zip_members(archive):
    occurrences = Counter()
    for info in archive.infolist():
        parts = PurePosixPath(info.filename).parts
        if info.is_dir() or not parts or "__MACOSX" in parts or any(p.startswith(".") for p in parts):
            continue
        occurrence = occurrences[info.filename]
        occurrences[info.filename] += 1
        yield info, occurrence


@contextmanager
def extract_member(archive, info):
    if info.file_size > ZIP_BYTE_LIMIT:
        raise ValueError("ZIP member exceeds the extraction limit")
    with TemporaryDirectory(prefix="radar-member-") as tmp:
        # Keep the basename for format detection. Never extract to the stored path.
        path = Path(tmp) / PurePosixPath(info.filename).name
        with archive.open(info) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        yield path


@contextmanager
def member_source_path(path, locator):
    """Yield the physical source or the selected member for the duration of a read."""
    if "archive_member" not in locator:
        yield path
        return
    with ZipFile(path) as archive:
        for info, occurrence in zip_members(archive):
            if (info.filename, occurrence) == (locator["archive_member"], locator["archive_occurrence"]):
                with extract_member(archive, info) as member:
                    yield member
                return
    raise KeyError(f"Archived source no longer present: {locator['archive_member']}")
