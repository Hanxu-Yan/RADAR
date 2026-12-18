"""Readers shared by file profiling and physical Scan."""
from pathlib import Path

STAT_FORMATS = {".sav", ".dta"}


def read_statistics(path, limit=0):
    import pyreadstat

    reader = pyreadstat.read_sav if Path(path).suffix.lower() == ".sav" else pyreadstat.read_dta
    return reader(path, row_limit=limit)


def read_feather(path, limit=None):
    import pyarrow as pa
    import pyarrow.feather as feather

    if limit is not None:
        with pa.memory_map(str(path)) as source:
            if source.read(6) == b"ARROW1":
                source.seek(0)
                reader = pa.ipc.open_file(source)
                batches = []
                remaining = limit
                for index in range(reader.num_record_batches):
                    batch = reader.get_batch(index).slice(0, remaining)
                    batches.append(batch)
                    remaining -= batch.num_rows
                    if not remaining:
                        break
                return pa.Table.from_batches(batches, schema=reader.schema)
    table = feather.read_table(path, memory_map=True)
    return table if limit is None else table.slice(0, limit)
