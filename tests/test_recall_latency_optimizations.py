"""Tests for semantic_recall Qdrant caching, fail-closed suppression, client recovery, and concurrent hybrid_search."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import embedding_providers as ep  # noqa: E402
import hybrid_recall_tools as hrt  # noqa: E402
import memory_db_service as mds  # noqa: E402
import ops.retrieval_log as rl  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402

try:
    import qdrant_client as _real_qdrant_client  # noqa: E402
except ModuleNotFoundError:
    _real_qdrant_client = None


def _patch_qdrant_client(monkeypatch: pytest.MonkeyPatch, client_cls: type) -> None:
    """Bind `qdrant_client.QdrantClient` whether or not optional `qdrant-client` is installed."""
    if _real_qdrant_client is not None:
        monkeypatch.setattr(_real_qdrant_client, "QdrantClient", client_cls)
        return

    models_mod = ModuleType("qdrant_client.models")

    class HasIdCondition:
        def __init__(self, *, has_id):
            self.has_id = list(has_id)

    class Filter:
        def __init__(self, *, must=None, must_not=None):
            self.must = must
            self.must_not = must_not

    models_mod.HasIdCondition = HasIdCondition  # type: ignore[attr-defined]
    models_mod.Filter = Filter  # type: ignore[attr-defined]

    qc_mod = ModuleType("qdrant_client")
    qc_mod.QdrantClient = client_cls  # type: ignore[attr-defined]
    qc_mod.models = models_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qdrant_client", qc_mod)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", models_mod)


class _MiniApp:
    """Minimal FastMCP stand-in that captures registered @app.tool() functions."""

    def __init__(self) -> None:
        self.tools: dict[str, object] = {}

    def tool(self):
        def _deco(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _deco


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

    _patch_qdrant_client(monkeypatch, FakeQdrant)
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

    _patch_qdrant_client(monkeypatch, FakeQdrant)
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
    """A failed initial suppression lookup on a valid DB must error without querying Qdrant so hybrid returns lexical-only."""
    db_path = tmp_path / "valid_locked_sup.db"
    _make_entities_db(db_path)
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    def _fail_suppression(path, include_superseded):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(svt, "_load_suppression_set", _fail_suppression)

    qdrant_counts = {"scrolls": 0, "queries": 0}
    points = [
        SimpleNamespace(id=10, score=0.99, payload={"name": "archived_old", "entity_type": "project"}),
        SimpleNamespace(id=1, score=0.80, payload={"name": "live_alpha", "entity_type": "project"}),
    ]

    class FakeQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            qdrant_counts["scrolls"] += 1
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            qdrant_counts["queries"] += 1
            return SimpleNamespace(points=points[:limit])

    _patch_qdrant_client(monkeypatch, FakeQdrant)

    # Direct dense call must fail closed BEFORE touching Qdrant.
    dense_out = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert dense_out["results"] == []
    assert "error" in dense_out and "database is locked" in dense_out["error"]
    assert qdrant_counts == {"scrolls": 0, "queries": 0}

    # Hybrid search must degrade cleanly to lexical-only without querying Qdrant or leaking archived_old.
    async def lex_ok(q: str, pool: int):
        return ["live_alpha"], None, {"live_alpha": {"entity_type": "project"}}

    async def dense_fn(q: str, n: int, v, s):
        return await svt.semantic_recall_json(db_path, q, n, v, s)

    hybrid_out = asyncio.run(
        hrt.hybrid_search("q", 2, lex_ok, hrt.make_dense_path(dense_fn), db_path=db_path)
    )
    assert hybrid_out["mode"] == "lexical-only"
    assert "degraded" in hybrid_out
    assert [r["name"] for r in hybrid_out["results"]] == ["live_alpha"]
    assert qdrant_counts == {"scrolls": 0, "queries": 0}
    svt._clear_qdrant_caches()


def test_mid_flight_quarantine_during_embedding_is_dropped_and_refilled(
    tmp_path: Path, monkeypatch
) -> None:
    """Blocker 1: if lexical returns an entity before another session quarantines it mid-flight,
    NEITHER dense, hybrid_recall, NOR fused semantic_recall may restore it, and all refill top-k."""
    db_path = tmp_path / "midflight.db"
    _make_entities_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.executemany(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at, superseded_by) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (3, "live_gamma", "project", "working", None, None),
            (4, "superseded_delta", "project", "working", None, 2),
        ],
    )
    con.commit()
    con.close()

    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "0")

    points = [
        SimpleNamespace(id=1, score=0.95, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.85, payload={"name": "live_beta", "entity_type": "project"}),
        SimpleNamespace(id=3, score=0.75, payload={"name": "live_gamma", "entity_type": "project"}),
        SimpleNamespace(id=4, score=0.70, payload={"name": "superseded_delta", "entity_type": "project"}),
    ]

    def _run_midflight_scenario(target_id: int):
        # Reset entity to working before each sub-scenario so lexical legitimately returns it first.
        c = sqlite3.connect(str(db_path))
        c.execute("UPDATE entities SET tier = 'working', archived_at = NULL WHERE id = ?", (target_id,))
        c.commit()
        c.close()
        svt._clear_qdrant_caches()

        lex_returned = threading.Event()
        quarantined = {"done": False}

        def slow_embed(texts, model):
            # Wait until lexical search has already returned live_alpha, then quarantine it mid-flight!
            lex_returned.wait(timeout=2.0)
            if not quarantined["done"]:
                quarantined["done"] = True
                cc = sqlite3.connect(str(db_path))
                cc.execute("UPDATE entities SET tier = 'quarantine' WHERE id = ?", (target_id,))
                cc.commit()
                cc.close()
            return SimpleNamespace(vectors=[[0.1, 0.2]], backend="local")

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

        monkeypatch.setattr(ep, "embed_with_fallback", slow_embed)
        _patch_qdrant_client(monkeypatch, FakeQdrant)

        async def lex_search_nodes(query, limit, viewer=None, scope=None, match=None):
            # Lexical ran BEFORE quarantine and legitimately returned live_alpha at rank 1.
            # Returning live_alpha exclusively on the lexical leg ensures it ties dense rank 1
            # and wins the RRF tie-break unless the post-fusion SQLite visibility check drops it!
            lex_returned.set()
            return {
                "success": True,
                "results": [
                    {"name": "live_alpha", "entityType": "project", "tier": "working"},
                ],
            }

        return lex_returned, lex_search_nodes

    # 1. Direct dense recall drops mid-flight quarantined entity and refills.
    lex_ev, _ = _run_midflight_scenario(1)
    lex_ev.set()
    dense_out = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in dense_out["results"]] == ["live_beta", "live_gamma"]

    # 2. Public hybrid_recall tool drops mid-flight quarantined entity even though lexical returned it first!
    _, lex_fn = _run_midflight_scenario(1)
    app = _MiniApp()
    hrt.register_hybrid_recall_tools(app, db_path, lex_fn)
    hybrid_out = asyncio.run(app.tools["hybrid_recall"]("q", limit=2))
    assert hybrid_out["mode"] == "hybrid"
    assert [r["name"] for r in hybrid_out["results"]] == ["live_beta", "live_gamma"]

    # 3. hybrid_search preserves include_superseded=True while still dropping quarantined entries.
    _, lex_fn_sup = _run_midflight_scenario(1)

    async def lex_with_sup(query, pool):
        await lex_fn_sup(query, pool)
        return (
            ["live_alpha", "superseded_delta", "live_beta"],
            None,
            {
                "live_alpha": {"entity_type": "project"},
                "superseded_delta": {"entity_type": "project"},
                "live_beta": {"entity_type": "project"},
            },
        )

    async def dense_sup(q, n, v, s):
        return await svt.semantic_recall_json(db_path, q, n, v, s, include_superseded=True)

    hybrid_sup = asyncio.run(
        hrt.hybrid_search(
            "q",
            2,
            lex_with_sup,
            hrt.make_dense_path(dense_sup),
            db_path=db_path,
            include_superseded=True,
        )
    )
    assert "live_alpha" not in [r["name"] for r in hybrid_sup["results"]]
    assert "superseded_delta" in [r["name"] for r in hybrid_sup["results"]]

    # 4. Public semantic_recall tool (fused_recall_json) drops mid-flight quarantined entity
    #    for BOTH include_superseded=False and include_superseded=True, and refills top-k!
    for inc_sup in (False, True):
        _, lex_fn_fused = _run_midflight_scenario(1)
        app2 = _MiniApp()
        svt.register_semantic_vector_tools(app2, db_path, search_nodes_fn=lex_fn_fused)
        fused_out = json.loads(
            asyncio.run(app2.tools["semantic_recall"]("q", limit=2, include_superseded=inc_sup))
        )
        names = [r["name"] for r in fused_out["results"]]
        assert "live_alpha" not in names
        assert names == ["live_beta", "live_gamma"]

    svt._clear_qdrant_caches()


def test_archive_tier_with_null_archived_at_is_excluded(
    tmp_path: Path, monkeypatch
) -> None:
    """Blocker 2: tier='archive' with archived_at IS NULL must be excluded across search_nodes
    (exact, FTS, LIKE before LIMIT), dense recall, hybrid_recall, and semantic_recall
    (including lexical-only fallback)."""
    db_path = tmp_path / "archive_tier.db"
    svc = mds.MemoryDatabase(db_path)
    created = svc.create_entities(
        [
            {
                "name": "archive_tier_only",
                "entityType": "project",
                "observations": ["sharedtok archived payload"],
            },
            {
                "name": "live_alpha",
                "entityType": "project",
                "observations": ["sharedtok live alpha payload"],
            },
            {
                "name": "live_beta",
                "entityType": "project",
                "observations": ["sharedtok live beta payload"],
            },
        ]
    )
    id_by_name = {r["name"]: r["id"] for r in created["results"]}
    con = sqlite3.connect(str(db_path))
    con.execute(
        "UPDATE entities SET tier = 'archive', archived_at = NULL WHERE id = ?",
        (id_by_name["archive_tier_only"],),
    )
    con.commit()
    con.close()

    # 1. Direct lexical search_nodes: exact-name, FTS (with limit=1 before LIMIT!), and LIKE
    #    must all exclude archive_tier_only.
    exact_res = svc.search_nodes("archive_tier_only", limit=5)
    assert exact_res["success"] is True
    assert [r["name"] for r in exact_res["results"]] == []

    like_res = svc.search_nodes("archive_tier", limit=5)
    assert like_res["success"] is True
    assert [r["name"] for r in like_res["results"]] == []

    fts_res = svc.search_nodes("sharedtok", limit=1)
    assert fts_res["success"] is True
    assert len(fts_res["results"]) == 1
    assert fts_res["results"][0]["name"] in {"live_alpha", "live_beta"}

    # 2. Dense recall + public hybrid_recall + public semantic_recall (both hybrid and lexical-only).
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "0")

    points = [
        SimpleNamespace(
            id=id_by_name["archive_tier_only"],
            score=0.99,
            payload={"name": "archive_tier_only", "entity_type": "project"},
        ),
        SimpleNamespace(
            id=id_by_name["live_alpha"],
            score=0.88,
            payload={"name": "live_alpha", "entity_type": "project"},
        ),
        SimpleNamespace(
            id=id_by_name["live_beta"],
            score=0.80,
            payload={"name": "live_beta", "entity_type": "project"},
        ),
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

    _patch_qdrant_client(monkeypatch, FakeQdrant)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    async def async_search_nodes(query, limit=10, viewer_agent=None, scope=None, match=None):
        return svc.search_nodes(query, limit=limit, viewer_agent=viewer_agent, scope=scope, match=match)

    app = _MiniApp()
    hrt.register_hybrid_recall_tools(app, db_path, async_search_nodes)
    svt.register_semantic_vector_tools(app, db_path, search_nodes_fn=async_search_nodes)

    for include_superseded in (False, True):
        dense_out = json.loads(
            asyncio.run(
                svt.semantic_recall_json(
                    db_path, "archive_tier_only", limit=2, include_superseded=include_superseded
                )
            )
        )
        assert [r["name"] for r in dense_out["results"]] == ["live_alpha", "live_beta"]

        sem_out = json.loads(
            asyncio.run(
                app.tools["semantic_recall"](
                    "archive_tier_only", limit=2, include_superseded=include_superseded
                )
            )
        )
        assert sem_out["mode"] == "hybrid"
        assert "archive_tier_only" not in [r["name"] for r in sem_out["results"]]
        assert [r["name"] for r in sem_out["results"]] == ["live_alpha", "live_beta"]

    hyb_out = asyncio.run(app.tools["hybrid_recall"]("archive_tier_only", limit=2))
    assert hyb_out["mode"] == "hybrid"
    assert "archive_tier_only" not in [r["name"] for r in hyb_out["results"]]
    assert [r["name"] for r in hyb_out["results"]] == ["live_alpha", "live_beta"]

    # 3. Lexical-only fallback (embedder unavailable): exact-name query must still return empty,
    #    never archive_tier_only!
    def _embed_down(texts, model):
        raise RuntimeError("embedder down")

    monkeypatch.setattr(ep, "embed_with_fallback", _embed_down)
    hyb_lex = asyncio.run(app.tools["hybrid_recall"]("archive_tier_only", limit=2))
    assert hyb_lex["mode"] == "lexical-only"
    assert hyb_lex["results"] == []

    sem_lex = json.loads(asyncio.run(app.tools["semantic_recall"]("archive_tier_only", limit=2)))
    assert sem_lex["mode"] == "lexical-only"
    assert sem_lex["results"] == []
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

    _patch_qdrant_client(monkeypatch, FakeQdrant)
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

    _patch_qdrant_client(monkeypatch, OverCapQdrant)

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


def test_failed_scroll_retry_caches_result_and_late_retired_failure_keeps_new_cache(
    monkeypatch,
) -> None:
    """Should 3: a failed first scroll whose retry succeeds caches the replacement result (next call is a cache hit),
    and a delayed failure from an already-retired client must not wipe the replacement client's fresh cache."""
    svt._clear_qdrant_caches()
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE", "100")

    state = {"gen": 0, "scrolls": 0}
    first_scroll_entered = threading.Event()
    release_first_scroll = threading.Event()

    class RetryScrollQdrant:
        def __init__(self, url: str):
            state["gen"] += 1
            self.gen = state["gen"]
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            state["scrolls"] += 1
            if self.gen == 1:
                first_scroll_entered.set()
                assert release_first_scroll.wait(timeout=2.0)
                raise ConnectionError("gen 1 dead")
            return [SimpleNamespace(id=1), SimpleNamespace(id=2)], None

    # Part A: two concurrent misses coalesce; attempt 0 fails on gen 1, retry succeeds on gen 2,
    # both callers receive the IDs, and the next call hits cache with zero extra scrolls.
    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(
            svt._get_indexed_ids, RetryScrollQdrant, "http://127.0.0.1:6333", "col_retry"
        )
        assert first_scroll_entered.wait(timeout=2.0)
        f2 = ex.submit(
            svt._get_indexed_ids, RetryScrollQdrant, "http://127.0.0.1:6333", "col_retry"
        )
        release_first_scroll.set()
        r1 = f1.result(timeout=2.0)
        r2 = f2.result(timeout=2.0)

    assert r1 == frozenset({1, 2})
    assert r2 == frozenset({1, 2})
    assert state["gen"] == 2
    assert state["scrolls"] == 2  # 1 failed + 1 retry

    # Subsequent lookup MUST be a cache hit (no third scroll!).
    r3 = svt._get_indexed_ids(RetryScrollQdrant, "http://127.0.0.1:6333", "col_retry")
    assert r3 == frozenset({1, 2})
    assert state["scrolls"] == 2

    # Part B: a delayed eviction call from an already-retired client entry MUST NOT
    # evict the replacement client or wipe its fresh indexed-ID cache.
    stale_entry = svt._ClientEntry(client=object(), active_uses=0, retired=True)
    evicted = svt._evict_qdrant_client(
        RetryScrollQdrant, "http://127.0.0.1:6333", expected_entry=stale_entry
    )
    assert evicted is False
    r4 = svt._get_indexed_ids(RetryScrollQdrant, "http://127.0.0.1:6333", "col_retry")
    assert r4 == frozenset({1, 2})
    assert state["gen"] == 2
    assert state["scrolls"] == 2
    svt._clear_qdrant_caches()


def test_eviction_defers_closing_retired_client_until_overlapping_borrower_finishes(
    tmp_path: Path, monkeypatch
) -> None:
    """Should 4: when two requests share a client and one fails, closing the retired client
    is deferred until the overlapping healthy borrower releases its lease."""
    db_path = tmp_path / "overlap_lease.db"
    _make_entities_db(db_path)
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    state = {"gen": 0, "closed": [], "b_saw_closed": False, "gen1_queries": 0}
    lock = threading.Lock()
    b_in_query = threading.Event()
    release_b = threading.Event()

    points = [
        SimpleNamespace(id=1, score=0.90, payload={"name": "live_alpha", "entity_type": "project"}),
    ]

    class LeaseQdrant:
        def __init__(self, url: str):
            with lock:
                state["gen"] += 1
                self.gen = state["gen"]
            self.url = url
            self.is_closed = False

        def close(self):
            self.is_closed = True
            with lock:
                state["closed"].append(self.gen)

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            return [SimpleNamespace(id=p.id) for p in points], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            if self.gen == 1:
                with lock:
                    state["gen1_queries"] += 1
                    my_call = state["gen1_queries"]
                if my_call == 1:
                    # Healthy request B holds a lease on client gen 1 while waiting.
                    b_in_query.set()
                    assert release_b.wait(timeout=3.0)
                    if self.is_closed:
                        state["b_saw_closed"] = True
                    return SimpleNamespace(points=points[:limit])
                # Request A fails on client gen 1 and triggers eviction + retry on gen 2.
                raise ConnectionError("request A transient failure")
            return SimpleNamespace(points=points[:limit])

    _patch_qdrant_client(monkeypatch, LeaseQdrant)
    monkeypatch.setenv("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "60")

    def _run_recall(label: str):
        return json.loads(asyncio.run(svt.semantic_recall_json(db_path, label, limit=1)))

    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_b = ex.submit(_run_recall, "req_b")
        assert b_in_query.wait(timeout=2.0)

        # Request A fails on gen 1, retires gen 1, creates gen 2, and succeeds on gen 2.
        res_a = _run_recall("req_a")
        assert [r["name"] for r in res_a["results"]] == ["live_alpha"]
        assert state["gen"] == 2
        # Client gen 1 MUST NOT be closed yet because Request B is still using it!
        assert state["closed"] == []

        release_b.set()
        res_b = fut_b.result(timeout=2.0)

    assert [r["name"] for r in res_b["results"]] == ["live_alpha"]
    assert state["b_saw_closed"] is False
    # Now that Request B released its lease, retired client gen 1 is closed exactly once.
    assert state["closed"] == [1]
    svt._clear_qdrant_caches()


def test_cancelling_semantic_recall_stops_worker_after_blocked_qdrant_call(
    tmp_path: Path, monkeypatch
) -> None:
    """Should 5: cancelling semantic_recall_json while blocked inside Qdrant sets a per-request
    cancellation signal so releasing the blocked call performs zero further Qdrant or SQLite work."""
    db_path = tmp_path / "cancel_worker.db"
    _make_entities_db(db_path)
    svt._clear_qdrant_caches()
    monkeypatch.setattr(rl, "log_retrieval", lambda *a, **kw: None)
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    # Part A: cancel while blocked inside query_points; releasing must not run live SQLite check,
    # cache refresh scroll, or any refill round.
    counts = {"scrolls": 0, "queries": 0, "live_checks": 0}
    query_entered = threading.Event()
    release_query = threading.Event()

    orig_live = svt._load_live_among_ids

    def _counting_live(*args, **kwargs):
        counts["live_checks"] += 1
        return orig_live(*args, **kwargs)

    monkeypatch.setattr(svt, "_load_live_among_ids", _counting_live)

    points = [
        SimpleNamespace(id=10, score=0.99, payload={"name": "archived_old", "entity_type": "project"}),
        SimpleNamespace(id=1, score=0.80, payload={"name": "live_alpha", "entity_type": "project"}),
    ]

    class BlockingQueryQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            counts["scrolls"] += 1
            return [SimpleNamespace(id=1)], None  # omits id=10 so normally live_check + refresh would trigger

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            counts["queries"] += 1
            query_entered.set()
            assert release_query.wait(timeout=3.0)
            return SimpleNamespace(points=points[:limit])

    _patch_qdrant_client(monkeypatch, BlockingQueryQdrant)

    async def _scenario_query_cancel():
        task = asyncio.create_task(svt.semantic_recall_json(db_path, "q", limit=2))
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(None, query_entered.wait, 2.0)
        assert ok
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release_query.set()
        await asyncio.sleep(0.1)

    asyncio.run(_scenario_query_cancel())
    assert counts["queries"] == 1
    assert counts["scrolls"] == 1
    assert counts["live_checks"] == 0

    # Part B: cancel while blocked on page 1 of a multi-page scroll; releasing must not fetch page 2
    # or invoke query_points.
    svt._clear_qdrant_caches()
    page_counts = {"scrolls": 0, "queries": 0}
    scroll_entered = threading.Event()
    release_scroll = threading.Event()

    class BlockingScrollQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            page_counts["scrolls"] += 1
            if offset is None:
                scroll_entered.set()
                assert release_scroll.wait(timeout=3.0)
                return [SimpleNamespace(id=1)], 2
            return [SimpleNamespace(id=2)], None

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            page_counts["queries"] += 1
            return SimpleNamespace(points=points[:limit])

    _patch_qdrant_client(monkeypatch, BlockingScrollQdrant)

    async def _scenario_scroll_cancel():
        task = asyncio.create_task(svt.semantic_recall_json(db_path, "q", limit=2))
        loop = asyncio.get_running_loop()
        ok = await loop.run_in_executor(None, scroll_entered.wait, 2.0)
        assert ok
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release_scroll.set()
        await asyncio.sleep(0.1)

    asyncio.run(_scenario_scroll_cancel())
    assert page_counts["scrolls"] == 1
    assert page_counts["queries"] == 0
    svt._clear_qdrant_caches()


def test_refill_limit_reached_explicitly_reports_truncation(
    tmp_path: Path, monkeypatch
) -> None:
    """Nit: when progressive post-filtering hits the refill work limit before filling limit
    on a non-exhausted collection, explicitly report truncated=True and truncation_reason."""
    db_path = tmp_path / "trunc.db"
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
    monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "0")
    monkeypatch.setattr(
        ep,
        "embed_with_fallback",
        lambda texts, model: SimpleNamespace(vectors=[[0.1, 0.2]], backend="local"),
    )

    points = [
        SimpleNamespace(
            id=100 + idx,
            score=0.99 - idx * 0.002,
            payload={"name": f"dead_{100 + idx}", "entity_type": "project"},
        )
        for idx in range(60)
    ] + [
        SimpleNamespace(id=1, score=0.80, payload={"name": "live_alpha", "entity_type": "project"}),
        SimpleNamespace(id=2, score=0.75, payload={"name": "live_beta", "entity_type": "project"}),
    ]

    class TruncQdrant:
        def __init__(self, url: str):
            self.url = url

        def scroll(self, *, collection_name, limit, with_payload=False, with_vectors=False, offset=None):
            raise RuntimeError("scroll unavailable")

        def query_points(self, collection_name, *, query, limit, query_filter=None):
            return SimpleNamespace(points=points[:limit])

    _patch_qdrant_client(monkeypatch, TruncQdrant)
    monkeypatch.setenv("MEMORY_QDRANT_MAX_REFILL_LIMIT", "4")

    dense_trunc = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert dense_trunc["results"] == []
    assert dense_trunc["truncated"] is True
    assert dense_trunc["truncation_reason"] == "refill_limit_reached"

    async def empty_lex(q, n, v=None, s=None, match=None):
        return {"success": True, "results": []}

    fused_trunc = json.loads(
        asyncio.run(svt.fused_recall_json(db_path, "q", limit=2, search_nodes_fn=empty_lex))
    )
    assert fused_trunc["truncated"] is True
    assert fused_trunc["truncation_reason"] == "refill_limit_reached"

    # Raising the work limit past the hidden prefix finds both live hits with no truncation flag.
    monkeypatch.setenv("MEMORY_QDRANT_MAX_REFILL_LIMIT", "80")
    dense_ok = json.loads(asyncio.run(svt.semantic_recall_json(db_path, "q", limit=2)))
    assert [r["name"] for r in dense_ok["results"]] == ["live_alpha", "live_beta"]
    assert "truncated" not in dense_ok
    svt._clear_qdrant_caches()
