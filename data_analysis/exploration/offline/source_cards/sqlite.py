"""Bounded SQLite table and view profiles."""
from pathlib import Path
import sqlite3

from ....operators.physical.helpers import q
from ....operators.physical.sqlite_source import open_sqlite, sqlite_relations
from ...catalog.source_card_contract import ProfileBudget
from .core import _diagnostic, _opaque_unit, _table_unit


def profile_sqlite(path: Path, budget: ProfileBudget):
    units = []
    truncated = False
    with open_sqlite(path) as db:
        for name, kind in sqlite_relations(db):
            if len(units) >= budget.max_units:
                truncated = True
                break
            locator = {"type": "sqlite_relation", "relation": name, "object_type": kind}
            try:
                cursor = db.execute(f"SELECT * FROM {q(name)} LIMIT ?", (budget.profile_rows + 1,))
                names = [column[0] for column in cursor.description]
                records = cursor.fetchall()
                complete = len(records) <= budget.profile_rows
                diagnostics = [] if complete else [_diagnostic(
                    "TABLE_PROFILE_TRUNCATED", "Only the first rows of the SQLite relation were inspected"
                )]
                declarations = dict(db.execute("SELECT name, type FROM pragma_table_xinfo(?)", (name,)))
                unit = _table_unit(
                    name=name, locator=locator, column_names=names, declared_types=declarations,
                    rows=[dict(zip(names, row)) for row in records[:budget.profile_rows]],
                    row_count=len(records) if complete else None, budget=budget, diagnostics=diagnostics,
                )
            except sqlite3.DatabaseError as exc:
                unit = _opaque_unit(path, diagnostics=[_diagnostic("SQLITE_RELATION_ERROR", str(exc))])
                unit.update(name=name, locator=locator)
            units.append(unit)
    return units or [_opaque_unit(path)], truncated
