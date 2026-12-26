"""A row retired with `archived_at` is not indexed, not queued, and loses its point.

The forgetting step, the quarantine tool and the file reconcile retire a row by
setting `archived_at`, and may leave its tier alone. Recall hides such a row in
SQL, but the indexer keyed on tier only: on 2026-11-12 the live collection held
113 points for archived rows in the core / reference / long_term tiers.

Stand-in collection and a throwaway SQLite file, same shape as
tests/test_vector_evict_superseded.py.

Gaps / not covered: no real Qdrant and no real embedder is contacted; the
upsert path of `index_entities` is not exercised here, only what it would be
given (`_entity_text`) and what the sweep would queue (`pending_ids`).
"""

import sqlite3
import sys
import types

import pytest

import vector_write_indexer as vwi

SCHEMA = (
    "CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, entity_type TEXT, tier TEXT,"
    " vector_indexed_at TEXT, superseded_by INTEGER{extra});"
    "CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT,"
    " created_at TEXT DEFAULT CURRENT_TIMESTAMP);"
)


class _Point:
    def __init__(self, pid):
        self.id = pid


def _world(tmp_path, monkeypatch, with_column=True):
    db = tmp_path / "memory.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.format(extra=", archived_at TEXT" if with_column else ""))
    rows = [
        (1, "live-indexed", "reference", "2099-01-01", None),
        (2, "archived-indexed", "reference", "2099-01-01", "2026-11-01"),
        (3, "archived-never-indexed", "core", None, "2026-11-01"),
        (4, "live-never-indexed", "working", None, None),
    ]
    for rid, name, tier, indexed, archived in rows:
        conn.execute(
            "INSERT INTO entities (id, name, entity_type, tier, vector_indexed_at) VALUES (?,?,?,?,?)",
            (rid, name, "note", tier, indexed),
        )
        if with_column and archived:
            conn.execute("UPDATE entities SET archived_at=? WHERE id=?", (archived, rid))
        conn.execute(
            "INSERT INTO observations (entity_id, content, created_at) VALUES (?, ?, '2026-01-01')",
            (rid, f"a fact about {name} long enough to embed"),
        )
    conn.commit()
    conn.close()
    state = {"points": {1, 2}, "db": db}

    class FakeClient:
        def __init__(self, url=None):
            pass

        def retrieve(self, collection, ids, with_payload=True, with_vectors=False):
            return [_Point(i) for i in ids if i in state["points"]]

        def delete(self, collection_name, points_selector):
            state["points"] -= set(points_selector)

        def count(self, collection):
            return types.SimpleNamespace(count=len(state["points"]))

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=FakeClient))
    monkeypatch.setattr(vwi, "DB", str(db))
    monkeypatch.setattr(vwi, "_last_evict", None)
    return state


@pytest.fixture
def world(tmp_path, monkeypatch):
    return _world(tmp_path, monkeypatch)


def test_an_archived_row_loses_its_point_and_a_live_row_keeps_its_own(world):
    assert vwi.evict_excluded() == 1
    assert world["points"] == {1}
    flags = dict(sqlite3.connect(world["db"]).execute("SELECT id, vector_indexed_at FROM entities"))
    assert flags[2] is None and flags[1] == "2099-01-01"


def test_the_sweep_never_queues_an_archived_row(world):
    assert vwi.pending_ids() == [4]


def test_an_archived_row_is_never_handed_to_the_embedder(world):
    conn = vwi._connect()
    try:
        assert vwi._entity_text(conn, 2) is None and vwi._entity_text(conn, 3) is None
        assert vwi._entity_text(conn, 1)[1] == "live-indexed"
    finally:
        conn.close()


def test_coverage_counts_only_rows_the_indexer_would_index(world):
    cov = vwi.coverage()
    assert (cov["eligible_entities"], cov["indexed_entities"]) == (2, 1)
    assert cov["coverage_pct"] == 50.0


def test_a_store_older_than_the_column_still_works(tmp_path, monkeypatch):
    state = _world(tmp_path, monkeypatch, with_column=False)
    assert vwi.pending_ids() == [3, 4]
    assert vwi.evict_excluded() == 0 and state["points"] == {1, 2}
    assert vwi.coverage()["eligible_entities"] == 4
