"""Tests for semantic_recall Qdrant caching, fail-closed suppression, client recovery, and concurrent hybrid_search."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import embedding_providers as ep  # noqa: E402
import hybrid_recall_tools as hrt  # noqa: E402
import ops.retrieval_log as rl  # noqa: E402
import qdrant_client  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402


def _make_entities_db(path: Path) -> None:
    con = sqlite3.connect(str(path))
    con.execute(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working',
            archived_at TEXT,
            superseded_by INTEGER
        )
        """
    )
    con.executemany(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (1, "live_alpha", "project", "working", None, None),
            (2, "live_beta", "project", "working", None, None),
            (10, "archived_old", "project", "working", "2026-01-01", None),
        ],
    )
    con.commit()
    con.close()


def test_semantic_recall_caches_qdrant_scroll_and_client_and_respects_ttl_zero(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "cache.db"
    _make_entities_db(db_path)
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    counts = {"inits": 0, "scrolls": 0, "queries": 0}
    points = [
        SimpleNamespace(id=1, score=0.92, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.81, payload={"name": "live_beta", "entity_type": "project"}),
        SimpleNamespace(id=10, score=0.95, payload={"name": "archived_old", "entity_type": "project"}),
    ]

    class FakeQdrant:
        def __init__(self, url: str):
            counts["inits"] += 1
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            counts["scrolls"] += 1
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            counts["queries"] += 1
            blocked: set[int] = set()
            if query_filter and query_filter.must_not:
                for cond in query_filter.must_not:
                    blocked.update(cond.has_id)
            kept = [p for p in points if p.id not in blocked]
            kept.sort(key=lambda p: -p.score)
            return SimpleNamespace(points=kept[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrant)
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")

    for _ in range(3):
        out = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "alpha query", limit=2)))
        assert [r["name"] for r in out["results"]] == ["live_alpha", "live_beta"]

    assert counts["inits"] == 1
    assert counts["scrolls"] == 1
    assert counts["queries"] == 3

    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "0")
    asyncio.run(svt.semantic_recall_json(db_path, "alpha query", limit=2))
    assert counts["scrolls"] == 2
    svt._clear_qdrant_caches()


def test_semantic_recall_fail_closed_refreshes_cache_when_new_point_retired_mid_ttl(
    tmp_path: Path, monkeypatch
) -> None:
    """If a point is indexed AND retired inside the 60s cache TTL, post-filter blocks it, refreshes cache, and refills top-k."""
    db_path = tmp_path / "stale_cache.db"
    _make_entities_db(db_path)
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    counts = {"scrolls": 0, "queries": 0}
    points = [
        SimpleNamespace(id=1, score=0.88, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.80, payload={"name": "live_beta", "entity_type": "project"}),
    ]

    class FakeQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            counts["scrolls"] += 1
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            counts["queries"] += 1
            blocked: set[int] = set()
            if query_filter and query_filter.must_not:
                for cond in query_filter.must_not:
                    blocked.update(cond.has_id)
            kept = [p for p in points if p.id not in blocked]
            kept.sort(key=lambda p: -p.score)
            return SimpleNamespace(points=kept[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrant)
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")

    out1 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out1["results"]] == ["live_alpha", "live_beta"]
    assert counts["scrolls"] == 1

    points.append(
        SimpleNamespace(id=99, score=0.99, payload={"name": "brand_new_superseded", "entity_type": "project"})
    )
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (99, 'brand_new_superseded', 'project', 'working', NULL, 1)"
    )
    con.commit()
    con.close()

    out2 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out2["results"]] == ["live_alpha", "live_beta"]
    assert counts["scrolls"] == 2
    assert counts["queries"] == 3

    out3 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out3["results"]] == ["live_alpha", "live_beta"]
    assert counts["scrolls"] == 2
    assert counts["queries"] == 4
    svt._clear_qdrant_caches()


def test_failed_suppression_read_fails_closed_and_hybrid_degrades_to_lexical(
    tmp_path: Path, monkeypatch
) -> None:
    """Blocker 1: a failed SQLite suppression lookup must error (never leak retired Qdrant points) so hybrid returns lexical-only."""
    missing_db = tmp_path / "missing_or_locked.db"
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    points = [
        SimpleNamespace(id=10, score=0.99, payload={"name": "archived_old", "entity_type": "project"}),
        SimpleNamespace(id=1, score=0.80, payload={"name": "live_alpha", "entity_type": "project"}),
    ]

    class FakeQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            return SimpleNamespace(points=points[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrant)

    # Direct dense call must fail closed and return zero results.
    dense_out = json.loads(asyncio.run(svt.semantic_recall_json(missing_db, "q", limit=2)))
    assert dense_out["results"] == []
    assert "error" in dense_out and dense_out["error"]

    # Hybrid search must degrade cleanly to lexical-only without leaking archived_old.
    async def lex_ok(q: str, pool: int):
        return ["live_alpha"], None, {"live_alpha": {"entity_type": "project"}}

    async def dense_fn(q: str, n: int, v, s):
        return await svt.semantic_recall_json(missing_db, q, n, v, s)

    hybrid_out = asyncio.run(
        hrt.hybrid_search("q", 2, lex_ok, hrt.make_dense_path(dense_fn))
    )
    assert hybrid_out["mode"] == "lexical-only"
    assert "degraded" in hybrid_out
    assert [r["name"] for r in hybrid_out["results"]] == ["live_alpha"]
    svt._clear_qdrant_caches()


def test_mid_flight_quarantine_during_embedding_is_dropped_and_refilled(
    tmp_path: Path, monkeypatch
) -> None:
    """Blocker 2: an entity quarantined after initial SQLite read and before query_points returns must never leak and top-k must refill."""
    db_path = tmp_path / "midflight.db"
    _make_entities_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (3, 'live_gamma', 'project', 'working', NULL, NULL)"
    )
    con.commit()
    con.close()

    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    points = [
        SimpleNamespace(id=1, score=0.95, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.85, payload={"name": "live_beta", "entity_type": "project"}),
        SimpleNamespace(id=3, score=0.75, payload={"name": "live_gamma", "entity_type": "project"}),
    ]
    quarantined = {"done": False}

    class FakeQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            # Another session quarantines entity 1 after the initial SQLite read
            # has already completed, just before query_points returns.
            if not quarantined["done"]:
                quarantined["done"] = True
                c = sqlite3.connect(str(db_path))
                c.execute("UPDATE entities SET tier = 'quarantine' WHERE id = 1")
                c.commit()
                c.close()
            blocked: set[int] = set()
            if query_filter and query_filter.must_not:
                for cond in query_filter.must_not:
                    blocked.update(cond.has_id)
            kept = [p for p in points if p.id not in blocked]
            kept.sort(key=lambda p: -p.score)
            return SimpleNamespace(points=kept[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrant)

    out = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out["results"]] == ["live_beta", "live_gamma"]
    svt._clear_qdrant_caches()


def test_archive_tier_with_null_archived_at_is_excluded(
    tmp_path: Path, monkeypatch
) -> None:
    """Should 6: entities with tier='archive' and archived_at IS NULL must be excluded regardless of include_superseded."""
    db_path = tmp_path / "archive_tier.db"
    _make_entities_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (20, 'archive_tier_only', 'project', 'archive', NULL, NULL)"
    )
    con.commit()
    con.close()

    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    points = [
        SimpleNamespace(id=20, score=0.99, payload={"name": "archive_tier_only", "entity_type": "project"}),
        SimpleNamespace(id=1, score=0.88, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.80, payload={"name": "live_beta", "entity_type": "project"}),
    ]

    class FakeQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            blocked: set[int] = set()
            if query_filter and query_filter.must_not:
                for cond in query_filter.must_not:
                    blocked.update(cond.has_id)
            kept = [p for p in points if p.id not in blocked]
            kept.sort(key=lambda p: -p.score)
            return SimpleNamespace(points=kept[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrant)

    for include_superseded in (False, True):
        out = json.loads(
            asyncio.run(
                svt.semantic_recall_json(
                    db_path, "q", limit=2, include_superseded=include_superseded
                )
            )
        )
        assert [r["name"] for r in out["results"]] == ["live_alpha", "live_beta"]
    svt._clear_qdrant_caches()


def test_unknown_and_invalid_scope_fail_before_calling_embedder(
    tmp_path: Path, monkeypatch
) -> None:
    """Should 7: scoped requests must validate scope before embedding so scope errors and known_scopes survive embedder outages."""
    db_path = tmp_path / "scopes.db"
    _make_entities_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE memory_scope (entity_name TEXT, scope TEXT)")
    con.executemany(
        "INSERT INTO memory_scope (entity_name, scope) VALUES (?, ?)",
        [("live_alpha", "harness"), ("live_beta", "research")],
    )
    con.commit()
    con.close()

    svt._clear_qdrant_caches()
    embed_calls = {"n": 0}

    def failing_embed(texts, model):
        embed_calls["n"] += 1
        raise RuntimeError("embedder unavailable")

    monkeypatch.setattr(ep, "embed_with_fallback", failing_embed)

    unknown = json.loads(
        asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2, scope="missing_scope"))
    )
    assert embed_calls["n"] == 0
    assert unknown["error"] == "unknown scope 'missing_scope'"
    assert unknown["known_scopes"] == ["harness", "research"]
    assert unknown["results"] == []

    invalid = json.loads(
        asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2, scope="bad scope!"))
    )
    assert embed_calls["n"] == 0
    assert "invalid scope" in invalid["error"]
    assert invalid["results"] == []


def test_qdrant_client_replacement_evicts_closes_and_retries_once(
    tmp_path: Path, monkeypatch
) -> None:
    """Should 4: on transport/server replacement error, evict and close the dead client and snapshots, then retry once with a fresh client."""
    db_path = tmp_path / "replace.db"
    _make_entities_db(db_path)
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    state = {"generation": 0, "closed": [], "replaced": False}
    points_v1 = [
        SimpleNamespace(id=1, score=0.90, payload={"name": "live_alpha", "entity_type": "project"}),
    ]
    points_v2 = [
        SimpleNamespace(id=10, score=0.99, payload={"name": "archived_old", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.85, payload={"name": "live_beta", "entity_type": "project"}),
    ]

    class FakeQdrant:
        def __init__(self, url: str):
            state["generation"] += 1
            self.gen = state["generation"]
            self.url = url

        def close(self):
            state["closed"].append(self.gen)

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            if self.gen == 1 and state["replaced"]:
                raise ConnectionError("old server closed")
            pts = points_v1 if self.gen == 1 else points_v2
            return [SimpleNamespace(id=p.id) for p in pts], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            if self.gen == 1 and state["replaced"]:
                raise ConnectionError("server replaced at same url")
            pts = points_v1 if self.gen == 1 else points_v2
            blocked: set[int] = set()
            if query_filter and query_filter.must_not:
                for cond in query_filter.must_not:
                    blocked.update(cond.has_id)
            kept = [p for p in pts if p.id not in blocked]
            kept.sort(key=lambda p: -p.score)
            return SimpleNamespace(points=kept[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeQdrant)
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")

    out1 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out1["results"]] == ["live_alpha"]
    assert state["generation"] == 1

    # Simulate Qdrant server replacement at the same URL.
    state["replaced"] = True
    out2 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out2["results"]] == ["live_beta"]
    assert state["generation"] == 2
    assert 1 in state["closed"]
    svt._clear_qdrant_caches()


def test_indexed_ids_cache_coalesces_concurrent_misses(monkeypatch) -> None:
    """Should 5a: simultaneous cold cache misses coalesce into a single Qdrant scroll."""
    svt._clear_qdrant_caches()
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE", "100")

    scroll_started = threading.Event()
    release_scroll = threading.Event()
    scroll_count = {"n": 0}

    class CoalesceQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            scroll_count["n"] += 1
            scroll_started.set()
            assert release_scroll.wait(timeout=2.0)
            return [SimpleNamespace(id=1), SimpleNamespace(id=2)], None

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(svt._get_indexed_ids, CoalesceQdrant, "http://127.0.0.1:6333", "col_a")
            for _ in range(4)
        ]
        assert scroll_started.wait(timeout=2.0)
        release_scroll.set()
        results = [f.result(timeout=2.0) for f in futs]

    assert scroll_count["n"] == 1
    assert all(r == frozenset({1, 2}) for r in results)
    svt._clear_qdrant_caches()


def test_indexed_ids_cache_blocks_stale_scan_from_overwriting_newer_forced_refresh(
    monkeypatch,
) -> None:
    """Should 5b: an older slow scan finishing after a newer force_refresh must not overwrite the cache."""
    svt._clear_qdrant_caches()
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE", "100")

    slow_entered = threading.Event()
    release_slow = threading.Event()
    call_idx = {"n": 0}
    call_lock = threading.Lock()

    class RaceQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            with call_lock:
                call_idx["n"] += 1
                my_idx = call_idx["n"]
            if my_idx == 1:
                slow_entered.set()
                assert release_slow.wait(timeout=2.0)
                return [SimpleNamespace(id=1), SimpleNamespace(id=2)], None
            return [SimpleNamespace(id=1), SimpleNamespace(id=2), SimpleNamespace(id=99)], None

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_slow = ex.submit(svt._get_indexed_ids, RaceQdrant, "http://127.0.0.1:6333", "col_b")
        assert slow_entered.wait(timeout=2.0)
        fresh = svt._get_indexed_ids(
            RaceQdrant, "http://127.0.0.1:6333", "col_b", force_refresh=True
        )
        assert fresh == frozenset({1, 2, 99})
        release_slow.set()
        f_slow.result(timeout=2.0)

    cached = svt._get_indexed_ids(RaceQdrant, "http://127.0.0.1:6333", "col_b")
    assert cached == frozenset({1, 2, 99})
    svt._clear_qdrant_caches()


def test_indexed_ids_cache_bounds_memory_on_large_collection(monkeypatch) -> None:
    """Should 5c: stop scrolling early and return None when collection exceeds MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE."""
    svt._clear_qdrant_caches()
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE", "5")
    pages_read = {"n": 0}

    class LargeQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            pages_read["n"] += 1
            start = 1 if offset is None else int(offset)
            batch = [SimpleNamespace(id=i) for i in range(start, start + 4)]
            next_off = start + 4 if start + 4 <= 20 else None
            return batch, next_off

    bounded = svt._get_indexed_ids(LargeQdrant, "http://127.0.0.1:6333", "col_large")
    assert bounded is None
    assert pages_read["n"] == 2
    svt._clear_qdrant_caches()


def test_over_cap_suppression_refills_live_hits_ranked_below_initial_limit(
    tmp_path: Path, monkeypatch
) -> None:
    """Should 8: when suppressed count exceeds SUPPRESS_CAP (4000), progressive widening refills live hits below initial limit."""
    db_path = tmp_path / "overcap.db"
    _make_entities_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.executemany(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (?, ?, 'project', 'archive', '2026-01-01', NULL)",
        [(i, f"dead_{i}") for i in range(100, 4105)],
    )
    con.commit()
    con.close()

    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    # 12 retired points ranked above the 2 live points (limit=2).
    points = [
        SimpleNamespace(
            id=100 + idx,
            score=0.99 - idx * 0.005,
            payload={"name": f"dead_{100 + idx}", "entity_type": "project"},
        )
        for idx in range(12)
    ] + [
        SimpleNamespace(id=1, score=0.85, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.80, payload={"name": "live_beta", "entity_type": "project"}),
    ]
    seen_limits: list[int] = []

    class OverCapQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            raise RuntimeError("scroll unavailable")

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            seen_limits.append(limit)
            assert query_filter is None or not query_filter.must_not
            return SimpleNamespace(points=points[:limit])

    monkeypatch.setattr(qdrant_client, "QdrantClient", OverCapQdrant)

    out = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out["results"]] == ["live_alpha", "live_beta"]
    assert len(seen_limits) >= 2 and seen_limits[-1] > seen_limits[0]
    svt._clear_qdrant_caches()


def test_hybrid_search_runs_lexical_and_dense_concurrently() -> None:
    """Nit 9: prove true overlap with an asyncio.Event rendezvous instead of a wall-clock margin."""

    async def scenario():
        lex_entered = asyncio.Event()
        den_entered = asyncio.Event()
        order: list[str] = []

        async def slow_lex(q: str, pool: int):
            order.append("lex_start")
            lex_entered.set()
            await asyncio.wait_for(den_entered.wait(), timeout=2.0)
            order.append("lex_end")
            return ["shared", "lex_only"], None, {"shared": {"entity_type": "project"}}

        async def slow_den(q: str, pool: int):
            order.append("den_start")
            den_entered.set()
            await asyncio.wait_for(lex_entered.wait(), timeout=2.0)
            order.append("den_end")
            return ["den_only", "shared"], None, {"shared": {"entity_type": "project", "score": 0.9}}

        res = await hrt.hybrid_search("overlap test", 3, slow_lex, slow_den)
        return res, order

    res, order = asyncio.run(scenario())
    assert res["mode"] == "hybrid"
    assert [r["name"] for r in res["results"]][0] == "shared"
    assert set(order[:2]) == {"lex_start", "den_start"}


def test_hybrid_search_isolates_raising_paths_and_malformed_responses() -> None:
    """Should 3: exceptions escaping either path or adapter response parsing degrade cleanly without losing the healthy leg, while preserving cancellation."""

    async def scenario():
        async def raising_lex(q: str, pool: int):
            raise RuntimeError("lexical crashed")

        async def delayed_den(q: str, pool: int):
            await asyncio.sleep(0.01)
            return ["den_hit"], None, {"den_hit": {"entity_type": "project", "score": 0.9}}

        r1 = await hrt.hybrid_search("q", 3, raising_lex, delayed_den)
        assert r1["mode"] == "dense-only"
        assert "lexical crashed" in r1["degraded"]
        assert [x["name"] for x in r1["results"]] == ["den_hit"]

        async def delayed_lex(q: str, pool: int):
            await asyncio.sleep(0.01)
            return ["lex_hit"], None, {"lex_hit": {"entity_type": "project"}}

        async def raising_den(q: str, pool: int):
            raise ValueError("dense crashed")

        r2 = await hrt.hybrid_search("q", 3, delayed_lex, raising_den)
        assert r2["mode"] == "lexical-only"
        assert "dense crashed" in r2["degraded"]
        assert [x["name"] for x in r2["results"]] == ["lex_hit"]

        # Adapter response processing: results=None must not escape and lose the healthy leg.
        async def null_results_lex(q, n, v, s):
            return {"success": True, "results": None}

        r3 = await hrt.hybrid_search(
            "q", 3, hrt.make_lexical_path(null_results_lex), delayed_den
        )
        assert r3["mode"] == "dense-only"
        assert [x["name"] for x in r3["results"]] == ["den_hit"]

        async def null_results_den(q, n, v, s):
            return json.dumps({"results": None})

        r4 = await hrt.hybrid_search(
            "q", 3, delayed_lex, hrt.make_dense_path(null_results_den)
        )
        assert r4["mode"] == "lexical-only"
        assert [x["name"] for x in r4["results"]] == ["lex_hit"]

        # Caller cancellation must still propagate as CancelledError.
        started = asyncio.Event()

        async def blocking_leg(q: str, pool: int):
            started.set()
            await asyncio.sleep(10)
            return [], None, {}

        task = asyncio.create_task(hrt.hybrid_search("q", 3, blocking_leg, blocking_leg))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
