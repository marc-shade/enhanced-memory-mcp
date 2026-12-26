"""Superseded rows lose their vector point on the eviction pass.

The indexer never indexes a superseded entity, but a memory that was indexed
and then marked superseded kept its point: on 2026-11-12, after six file
memories were marked `superseded_by`, the live collection still held their
points (recall hid them only because it filters in SQL).

Stand-in collection (`retrieve`, `delete`) and a throwaway SQLite file, same
shape as tests/test_vector_evict_excluded.py.

Run: python -m pytest -q tests/test_vector_evict_superseded.py

Gaps / not covered: no real Qdrant is contacted; expired `valid_until` rows are
not evicted (they are filtered at query time only).
"""

import sqlite3
import sys
import types

import pytest

import vector_write_indexer as vwi


class _Point:
    def __init__(self, pid):
        self.id = pid


@pytest.fixture
def world(tmp_path, monkeypatch):
    db = tmp_path / "memory.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, tier TEXT, vector_indexed_at TEXT,"
        " superseded_by INTEGER);"
        "INSERT INTO entities VALUES"
        " (1, 'reference', '2026-11-01', NULL),"  # current memory
        " (2, 'reference', '2026-11-01', 1),"  # superseded by 1, point still present
        " (3, 'archive', NULL, NULL),"  # excluded tier, as before
        " (4, 'working', NULL, 1);"  # superseded, never had a point
    )
    conn.commit()
    conn.close()
    state = {"points": {1, 2, 3}}

    class FakeClient:
        def __init__(self, url=None):
            pass

        def retrieve(self, collection, ids, with_payload=True, with_vectors=False):
            return [_Point(i) for i in ids if i in state["points"]]

        def delete(self, collection_name, points_selector):
            state["points"] -= set(points_selector)

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=FakeClient))
    monkeypatch.setattr(vwi, "DB", str(db))
    monkeypatch.setattr(vwi, "_last_evict", None)
    state["db"] = db
    return state


def test_a_superseded_memory_loses_its_point_and_the_successor_keeps_its_own(world):
    assert vwi.evict_excluded() == 2
    assert world["points"] == {1}
    flags = dict(sqlite3.connect(world["db"]).execute("SELECT id, vector_indexed_at FROM entities"))
    assert flags[2] is None and flags[1] == "2026-11-01"


def test_a_second_pass_finds_nothing_left_to_evict(world):
    vwi.evict_excluded()
    assert vwi.evict_excluded() == 0 and world["points"] == {1}
