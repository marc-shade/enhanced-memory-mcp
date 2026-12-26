"""Archive and quarantine rows are evicted from the recall collection on a schedule.

On 2026-11-11 the gate `recall_index_stale` found 224 points in the recall
collection for rows SQLite marks archive or quarantine. Two causes:

- nothing scheduled ever called `evict_excluded`; and
- it selected rows by `vector_indexed_at IS NOT NULL`, while 194 of the 224 were
  archive rows whose flag was already NULL.

`evict_excluded` now asks the collection which excluded-tier ids it holds, and
the sweeper calls it at most once per `EVICT_INTERVAL_SECONDS`.

The collection here is an in-memory stand-in for the two client calls used
(`retrieve`, `delete`); the database is a throwaway SQLite file.

Gaps / not covered: no real Qdrant is contacted, so the client's actual argument
handling is not exercised; the sweeper thread itself is not started; the live
database and daemon are not touched.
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
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, tier TEXT, vector_indexed_at TEXT);"
        "INSERT INTO entities VALUES"
        " (1, 'reference', '2026-11-01'),"
        " (2, 'archive', NULL),"  # the 2026-11-11 case: point exists, flag already NULL
        " (3, 'quarantine', '2026-11-01'),"
        " (4, 'archive', NULL),"  # excluded tier, but no point in the collection
        " (5, NULL, '2026-11-01'),"
        " (6, 'archive', '2026-11-01');"
    )
    conn.commit()
    conn.close()

    state = {"points": {1, 2, 3, 5, 6}, "lookups": [], "fail": False}

    class FakeClient:
        def __init__(self, url=None):
            pass

        def retrieve(self, collection, ids, with_payload=True, with_vectors=False):
            if state["fail"]:
                raise RuntimeError("qdrant down")
            state["lookups"].append(list(ids))
            return [_Point(i) for i in ids if i in state["points"]]

        def delete(self, collection_name, points_selector):
            state["points"] -= set(points_selector)

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=FakeClient))
    monkeypatch.setattr(vwi, "DB", str(db))
    monkeypatch.setattr(vwi, "_last_evict", None)
    state["db"] = db
    return state


def _flags(db):
    return dict(sqlite3.connect(db).execute("SELECT id, vector_indexed_at FROM entities").fetchall())


def test_points_for_archive_and_quarantine_rows_are_removed_whatever_the_flag_says(world):
    assert vwi.evict_excluded() == 3
    assert world["points"] == {1, 5}
    flags = _flags(world["db"])
    assert flags[2] is None and flags[3] is None and flags[6] is None
    assert flags[1] == "2026-11-01" and flags[5] == "2026-11-01"


def test_every_excluded_id_is_looked_up_across_batches(world, monkeypatch):
    monkeypatch.setattr(vwi, "_EVICT_LOOKUP_BATCH", 2)
    assert vwi.evict_excluded() == 3
    assert world["lookups"] == [[2, 3], [4, 6]]
    assert world["points"] == {1, 5}


def test_nothing_to_evict_returns_zero_and_deletes_nothing(world):
    world["points"] = {1, 5}
    assert vwi.evict_excluded() == 0
    assert world["points"] == {1, 5}
    assert _flags(world["db"])[3] == "2026-11-01"


def test_eviction_runs_once_per_interval(world):
    assert vwi._evict_if_due(now=1000.0) == 3
    world["points"] |= {2}
    assert vwi._evict_if_due(now=1000.0 + vwi.EVICT_INTERVAL_SECONDS - 1) == 0
    assert 2 in world["points"]
    assert vwi._evict_if_due(now=1000.0 + vwi.EVICT_INTERVAL_SECONDS) == 1
    assert 2 not in world["points"]


def test_a_failed_eviction_reports_zero_and_is_retried_when_next_due(world):
    world["fail"] = True
    assert vwi._evict_if_due(now=0.0) == 0
    assert world["points"] == {1, 2, 3, 5, 6}
    world["fail"] = False
    assert vwi._evict_if_due(now=float(vwi.EVICT_INTERVAL_SECONDS)) == 3


def test_a_failed_eviction_raises_to_a_direct_caller(world):
    world["fail"] = True
    with pytest.raises(RuntimeError, match="qdrant down"):
        vwi.evict_excluded()


def test_the_sweep_reports_the_eviction_count(world, monkeypatch):
    monkeypatch.setattr(vwi, "pending_ids", lambda limit=0: [])
    monkeypatch.setattr(vwi, "demote_stale_working", lambda: 0)
    assert vwi.sweep()["evicted"] == 3
    assert vwi.sweep()["evicted"] == 0
