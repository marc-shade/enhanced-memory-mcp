"""Tests for semantic_recall Qdrant scroll caching, fail-closed post-filtering, and concurrent hybrid_search."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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

    # Client constructed once and scroll ran once across 3 calls.
    assert counts["inits"] == 1
    assert counts["scrolls"] == 1
    assert counts["queries"] == 3

    # Setting TTL=0 disables caching cleanly (every query re-scrolls).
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

    # Query 1 warms the indexed-ID cache with {1, 2}.
    out1 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out1["results"]] == ["live_alpha", "live_beta"]
    assert counts["scrolls"] == 1

    # Now point 99 is newly indexed in Qdrant with highest score AND immediately superseded in SQLite.
    points.append(
        SimpleNamespace(id=99, score=0.99, payload={"name": "brand_new_superseded", "entity_type": "project"})
    )
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (99, 'brand_new_superseded', 'project', 'working', NULL, 1)"
    )
    con.commit()
    con.close()

    # Query 2 MUST NOT leak point 99, MUST refresh the cache, and MUST return full limit=2 live results!
    out2 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out2["results"]] == ["live_alpha", "live_beta"]
    assert counts["scrolls"] == 2
    assert counts["queries"] == 3  # 1 from query 1 + 1 stale hit + 1 refreshed re-query

    # Query 3 uses the newly refreshed cache (zero extra scrolls, zero leaks).
    out3 = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in out3["results"]] == ["live_alpha", "live_beta"]
    assert counts["scrolls"] == 2
    assert counts["queries"] == 4
    svt._clear_qdrant_caches()


def test_hybrid_search_runs_lexical_and_dense_concurrently() -> None:
    """Two 45ms independent async legs must overlap via asyncio.gather (< 80ms wall time, not >= 90ms)."""
    order: list[str] = []

    async def slow_lex(q: str, pool: int):
        order.append("lex_start")
        await asyncio.sleep(0.045)
        order.append("lex_end")
        return ["shared", "lex_only"], None, {"shared": {"entity_type": "project"}}

    async def slow_den(q: str, pool: int):
        order.append("den_start")
        await asyncio.sleep(0.045)
        order.append("den_end")
        return ["den_only", "shared"], None, {"shared": {"entity_type": "project", "score": 0.9}}

    t0 = time.perf_counter()
    res = asyncio.run(hrt.hybrid_search("overlap test", 3, slow_lex, slow_den))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res["mode"] == "hybrid"
    assert [r["name"] for r in res["results"]][0] == "shared"
    # Both legs started before either finished!
    assert order[:2] == ["lex_start", "den_start"]
    assert elapsed_ms < 80.0, f"Expected concurrent overlap (<80ms), took {elapsed_ms:.1f}ms"
