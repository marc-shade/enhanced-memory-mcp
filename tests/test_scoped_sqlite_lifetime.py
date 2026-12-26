"""Check the request-scoped SQLite owners used in the enhanced-memory daemon."""

from contextlib import closing
import sqlite3
import sys
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE))
from safla_orchestrator import SAFLAOrchestrator
from visibility import _connect as visibility_connection


@pytest.mark.parametrize("component", ["safla", "visibility"])
def test_transaction_and_descriptor_lifetime(tmp_path, component):
    db = tmp_path / "memory.db"
    if component == "safla":
        connect = SAFLAOrchestrator(db)._connect
    else:

        def connect():
            return visibility_connection(str(db))

    with connect() as committed:
        committed.execute("CREATE TABLE lifecycle (n INTEGER)")
        committed.execute("INSERT INTO lifecycle VALUES (?)", (1,))
    with pytest.raises(LookupError):
        with connect() as rolled_back:
            rolled_back.execute("INSERT INTO lifecycle VALUES (?)", (2,))
            raise LookupError("abort transaction")

    for used in (committed, rolled_back):
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            used.execute("SELECT 1")
    with closing(sqlite3.connect(db)) as reader:
        assert reader.execute("SELECT n FROM lifecycle").fetchall() == [(1,)]
