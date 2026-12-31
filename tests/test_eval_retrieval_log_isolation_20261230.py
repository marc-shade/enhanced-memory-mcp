"""Tests for eval retrieval_log telemetry isolation (2026-12-30).

Verifies that offline and blind evaluation runs (which logged 117,151 unknown-session
rows into live retrieval_log during a single 2026-12-30 eval run) can opt out cleanly
via `record_telemetry=False` across every retrieval path while preserving identical
ranked results and leaving live default telemetry (`record_telemetry=True`) unchanged:

1. `MemoryDatabase.search_nodes` and `MemoryDBService._dispatch("search_nodes", ...)`
2. `MemoryClient.search_nodes` and `MemoryClient.search_nodes_sync` wire params
3. `server.search_nodes` MCP tool
4. `semantic_recall_json`, `fused_recall_json`, and `semantic_recall` MCP tool
   (including skipping `record_substrate_outcome` when `record_telemetry=False`)
5. `hybrid_recall` MCP tool and `make_lexical_path` (including legacy doubles
   that omit `record_telemetry`)
6. `evals/memory_recall/recall_eval/systems.py` `ServerSystem` (`lexical`, `dense`,
   `fused`) defaulting `record_telemetry=False` and leaving 0 rows in `retrieval_log`
   when wired to the real registered tools on a throwaway database.

Gaps / not covered: does not open a real Qdrant server or Ollama endpoint; dense
embedding and Qdrant point lookup are stubbed in-process while SQLite `retrieval_log`,
`MemoryDatabase`, `MemoryDBService._dispatch`, and registered FastMCP tools run real code.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evals" / "memory_recall"
for p in (ROOT, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import hybrid_recall_tools as hrt  # noqa: E402
import memory_db_service as mds  # noqa: E402
import ops.retrieval_log as rl  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402
import server  # noqa: E402
from memory_client import MemoryClient  # noqa: E402
from recall_eval.systems import ServerSystem  # noqa: E402


def _seed_db(tmp_path: Path) -> tuple[Path, mds.MemoryDatabase, int]:
    db_path = tmp_path / "eval_isolation.db"
    db = mds.MemoryDatabase(db_path)
    rl.init_schema(str(db_path))
    created = db.create_entities(
        [
            {
                "name": "hydra-experiment-rule",
                "entityType": "feedback",
                "observations": [
                    "Always manage ML experiment configs with Hydra snapshots and check z3 proofs."
                ],
            },
            {
                "name": "apple-container-rule",
                "entityType": "feedback",
                "observations": [
                    "Use Apple Container on mac-studio and podman on Linux nodes."
                ],
            },
        ]
    )
    eid = created["results"][0]["id"]
    return db_path, db, eid


def _log_rows(db_path: Path) -> list[tuple]:
    con = sqlite3.connect(str(db_path))
    try:
        tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "retrieval_log" not in tables:
            return []
        return con.execute(
            "SELECT session_id, session_id_source, source, entity_id, query FROM retrieval_log ORDER BY id"
        ).fetchall()
    finally:
        con.close()


def _install_fake_dense(monkeypatch, entity_id: int, entity_name: str) -> None:
    import contextlib

    class _Outcome:
        vectors = [[0.1, 0.2, 0.3]]
        backend = "local-test"

    class _Hit:
        def __init__(self):
            self.id = entity_id
            self.score = 0.88
            self.payload = {"name": entity_name, "entity_type": "feedback"}

    class _Resp:
        points = [_Hit()]

    class _Client:
        def __init__(self, *args, **kwargs):
            self.args = args

        def query_points(self, *args, **kwargs):
            return _Resp()

        def close(self):
            self.args = ()

    @contextlib.contextmanager
    def _fake_borrow(*_args, **_kwargs):
        yield SimpleNamespace(client=_Client())

    monkeypatch.setitem(
        sys.modules,
        "embedding_providers",
        SimpleNamespace(embed_with_fallback=lambda texts, model=None: _Outcome()),
    )
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        SimpleNamespace(QdrantClient=_Client),
    )
    monkeypatch.setattr(svt, "_borrow_qdrant_client", _fake_borrow)
    monkeypatch.setattr(svt, "_get_indexed_ids", lambda *a, **k: set())


def test_search_nodes_and_dispatch_respect_record_telemetry(tmp_path: Path) -> None:
    db_path, db, eid = _seed_db(tmp_path)

    # 1. Opt-out writes 0 retrieval_log rows and returns identical hits.
    eval_res = db.search_nodes("Hydra snapshots", limit=5, record_telemetry=False)
    assert eval_res["success"] is True
    assert [r["id"] for r in eval_res["results"]] == [eid]
    assert _log_rows(db_path) == []

    # 2. Wire dispatch opt-out writes 0 retrieval_log rows.
    svc = mds.MemoryDBServer(socket_path=str(tmp_path / "unused.sock"), db_path=db_path)
    disp_eval = svc._dispatch(
        "search_nodes", {"query": "Hydra snapshots", "limit": 5, "record_telemetry": False}
    )
    assert disp_eval["success"] is True
    assert [r["id"] for r in disp_eval["results"]] == [eid]
    assert _log_rows(db_path) == []

    # 3. Default (record_telemetry omitted / True) still logs normally.
    live_res = svc._dispatch(
        "search_nodes",
        {
            "query": "Hydra snapshots",
            "limit": 5,
            "session_id": "chat-live-1",
            "session_id_source": "chat",
        },
    )
    assert live_res["success"] is True
    assert [r["id"] for r in live_res["results"]] == [eid]
    rows = _log_rows(db_path)
    assert len(rows) == 1
    assert rows[0][:4] == ("chat-live-1", "chat", "search_nodes", eid)


def test_memory_client_forwards_record_telemetry_only_when_false(tmp_path: Path) -> None:
    client = MemoryClient(str(tmp_path / "unused-test-eval.sock"))
    seen_async: list[tuple[str, dict]] = []
    seen_sync: list[tuple[str, dict]] = []

    async def fake_async(method, params):
        seen_async.append((method, dict(params)))
        return {"success": True, "results": []}

    def fake_sync(method, params):
        seen_sync.append((method, dict(params)))
        return {"success": True, "results": []}

    client._send_request = fake_async  # type: ignore[method-assign]
    client._send_request_sync = fake_sync  # type: ignore[method-assign]

    asyncio.run(client.search_nodes("q1"))
    asyncio.run(client.search_nodes("q2", record_telemetry=False))
    client.search_nodes_sync("q3")
    client.search_nodes_sync("q4", record_telemetry=False)

    assert "record_telemetry" not in seen_async[0][1]
    assert seen_async[1][1]["record_telemetry"] is False
    assert "record_telemetry" not in seen_sync[0][1]
    assert seen_sync[1][1]["record_telemetry"] is False


def test_session_kwargs_for_handles_record_telemetry_and_legacy_doubles() -> None:
    def modern(q, limit, v=None, s=None, session_id=None, session_id_source=None, record_telemetry=True):
        return (q, limit, v, s, session_id, session_id_source, record_telemetry)

    def legacy(q, limit, v=None, s=None):
        return (q, limit, v, s)

    assert rl.session_kwargs_for(modern, None, None) == {}
    assert rl.session_kwargs_for(modern, None, None, record_telemetry=False) == {
        "record_telemetry": False
    }
    assert rl.session_kwargs_for(modern, "s1", "chat", record_telemetry=False) == {
        "session_id": "s1",
        "session_id_source": "chat",
        "record_telemetry": False,
    }
    assert rl.session_kwargs_for(legacy, "s1", "chat", record_telemetry=False) == {}


def test_semantic_fused_and_hybrid_tools_skip_telemetry_and_substrate_when_false(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, db, eid = _seed_db(tmp_path)
    _install_fake_dense(monkeypatch, eid, "hydra-experiment-rule")

    substrate_calls: list[str] = []
    import neural_controller.live_serving as ls

    monkeypatch.setattr(
        ls, "record_substrate_outcome", lambda q, *a, **k: substrate_calls.append(q)
    )

    async def lex_fn(
        query,
        limit=10,
        viewer_agent=None,
        scope=None,
        match="all",
        session_id=None,
        session_id_source=None,
        record_telemetry=True,
    ):
        return db.search_nodes(
            query,
            limit,
            viewer_agent,
            scope,
            match=match or "all",
            session_id=session_id,
            session_id_source=session_id_source,
            record_telemetry=record_telemetry,
        )

    registered: dict[str, object] = {}

    class _App:
        def tool(self):
            def _dec(fn):
                registered[fn.__name__] = fn
                return fn

            return _dec

    svt.register_semantic_vector_tools(_App(), db_path, search_nodes_fn=lex_fn)
    hrt.register_hybrid_recall_tools(_App(), db_path, search_nodes_fn=lex_fn)

    # 1. Opt-out across semantic_recall_json, semantic_recall, and hybrid_recall writes 0 rows.
    raw_dense = asyncio.run(
        svt.semantic_recall_json(db_path, "Hydra snapshots", limit=5, record_telemetry=False)
    )
    assert json.loads(raw_dense)["results"][0]["name"] == "hydra-experiment-rule"
    assert _log_rows(db_path) == []

    raw_sem = asyncio.run(
        registered["semantic_recall"]("Hydra snapshots", limit=5, record_telemetry=False)
    )
    sem_obj = json.loads(raw_sem)
    assert sem_obj["mode"] == "hybrid"
    assert sem_obj["results"][0]["name"] == "hydra-experiment-rule"
    assert _log_rows(db_path) == []
    assert substrate_calls == []

    hyb_obj = asyncio.run(
        registered["hybrid_recall"]("Hydra snapshots", limit=5, record_telemetry=False)
    )
    assert hyb_obj["mode"] == "hybrid"
    assert hyb_obj["results"][0]["name"] == "hydra-experiment-rule"
    assert _log_rows(db_path) == []

    # 2. Default record_telemetry=True still logs both search_nodes and semantic_recall rows.
    hyb_live = asyncio.run(registered["hybrid_recall"]("Hydra snapshots", limit=5))
    assert hyb_live["mode"] == "hybrid"
    sources = {r[2] for r in _log_rows(db_path)}
    assert {"search_nodes", "semantic_recall"} <= sources


def test_eval_server_system_isolates_live_retrieval_log_across_all_modes(
    tmp_path: Path, monkeypatch
) -> None:
    db_path, db, eid = _seed_db(tmp_path)
    _install_fake_dense(monkeypatch, eid, "hydra-experiment-rule")

    async def lex_fn(
        query,
        limit=10,
        viewer_agent=None,
        scope=None,
        match="all",
        session_id=None,
        session_id_source=None,
        record_telemetry=True,
    ):
        return db.search_nodes(
            query,
            limit,
            viewer_agent,
            scope,
            match=match or "all",
            session_id=session_id,
            session_id_source=session_id_source,
            record_telemetry=record_telemetry,
        )

    monkeypatch.setattr(server, "memory_client", SimpleNamespace(search_nodes=lex_fn))
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)

    registered: dict[str, object] = {}

    class _App:
        def tool(self):
            def _dec(fn):
                registered[fn.__name__] = fn
                return fn

            return _dec

    svt.register_semantic_vector_tools(_App(), db_path, search_nodes_fn=lex_fn)
    hrt.register_hybrid_recall_tools(_App(), db_path, search_nodes_fn=lex_fn)
    registered["search_nodes"] = server.search_nodes.fn

    seen_args: list[tuple[str, dict]] = []

    async def call_tool(tool: str, args: dict):
        seen_args.append((tool, dict(args)))
        return await registered[tool](**args)

    for kind in ("lexical", "dense", "fused"):
        ret = asyncio.run(ServerSystem(kind, call_tool).retrieve("Hydra snapshots", 5))
        assert ret.ids == ("hydra-experiment-rule",)
        assert ret.top_score > 0.5

    assert seen_args
    assert all(args.get("record_telemetry") is False for _, args in seen_args)
    assert _log_rows(db_path) == []
