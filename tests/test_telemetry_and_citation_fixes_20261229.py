"""Tests for retrieval_log session attribution, recall_gate citation closure,
non-assistant transcript streaming, and rolling-window scorecard alerts (2026-12-29).

Gaps / not covered: live daemon restart or live FastMCP HTTP transport (FastMCP
Context and MemoryDBServer dispatch are exercised in-process).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hybrid_recall_tools as hrt  # noqa: E402
import memory_client as mc_mod  # noqa: E402
import memory_db_service as mdb  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402
from ops import citation_feedback as cf  # noqa: E402
from ops import memory_observability_report as mor  # noqa: E402
from ops import retrieval_log as rl  # noqa: E402


def _make_minimal_db(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working',
            compressed_data BLOB,
            original_size INTEGER DEFAULT 0,
            compressed_size INTEGER DEFAULT 0,
            compression_ratio REAL DEFAULT 1.0,
            checksum TEXT,
            access_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            archived_at TIMESTAMP,
            superseded_by INTEGER
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('reference-kestrel-pin', 'auto_memory/reference', 'reference')"
    )
    eid = int(conn.execute("SELECT id FROM entities WHERE name='reference-kestrel-pin'").fetchone()[0])
    conn.execute(
        "INSERT INTO observations (entity_id, content) VALUES (?, 'Kestrel pin uses port 19442 and checksum alpha99.')",
        (eid,),
    )
    conn.commit()
    conn.close()
    rl.init_schema(str(db_path))
    return eid


def test_resolve_session_id_precedence_and_sentinel_rejection(monkeypatch) -> None:
    for var in ("CLAUDE_SESSION_ID", "CODEX_THREAD_ID", "MCP_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)

    assert rl.resolve_session_id(None) == "unknown"
    assert rl.resolve_session_id("unknown") == "unknown"
    assert rl.resolve_session_id("   ") == "unknown"
    assert rl.resolve_session_id("bad session with spaces") == "unknown"

    monkeypatch.setenv("CODEX_THREAD_ID", "codex-thread-42")
    assert rl.resolve_session_id(None) == "codex-thread-42"

    monkeypatch.setenv("CLAUDE_SESSION_ID", "claude-sess-99")
    assert rl.resolve_session_id(None) == "claude-sess-99"
    assert rl.resolve_session_id("explicit-sess-7") == "explicit-sess-7"

    # FastMCP Context.session_id takes precedence over env vars when active.
    import types

    fake_ctx = types.SimpleNamespace(session_id="fastmcp-ctx-123")
    fake_deps = types.SimpleNamespace(get_context=lambda: fake_ctx)
    fake_server = types.SimpleNamespace(dependencies=fake_deps)
    fake_pkg = types.SimpleNamespace(server=fake_server)
    monkeypatch.setitem(sys.modules, "fastmcp", fake_pkg)
    monkeypatch.setitem(sys.modules, "fastmcp.server", fake_server)
    monkeypatch.setitem(sys.modules, "fastmcp.server.dependencies", fake_deps)
    assert rl.resolve_session_id(None) == "fastmcp-ctx-123"
    assert rl.resolve_session_id("explicit-overrides-ctx") == "explicit-overrides-ctx"


def test_memory_db_service_and_client_propagate_session_id_into_retrieval_log(
    tmp_path: Path, monkeypatch
) -> None:
    for var in ("CLAUDE_SESSION_ID", "CODEX_THREAD_ID", "MCP_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    db_path = tmp_path / "memory.db"
    eid = _make_minimal_db(db_path)

    svc = mdb.MemoryDBServer(str(tmp_path / "mem.sock"), db_path)
    res = svc._dispatch(
        "search_nodes",
        {"query": "reference-kestrel-pin", "limit": 5, "session_id": "sess-rpc-88"},
    )
    assert res["success"] is True
    assert len(res["results"]) == 1

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT session_id, entity_id, source, cited FROM retrieval_log"
    ).fetchall()
    conn.close()
    assert rows == [("sess-rpc-88", eid, "search_nodes", 0)]

    # MemoryClient forwards session_id when provided and omits it when None.
    captured: list[tuple[str, dict]] = []
    client = mc_mod.MemoryClient(socket_path=str(tmp_path / "unused.sock"))

    async def _fake_send(method, params=None):
        captured.append((method, dict(params or {})))
        return {"success": True, "results": []}

    monkeypatch.setattr(client, "_send_request", _fake_send)
    asyncio.run(client.search_nodes("q1", 5, session_id="sess-client-1"))
    asyncio.run(client.search_nodes("q2", 5))
    assert captured[0][1]["session_id"] == "sess-client-1"
    assert "session_id" not in captured[1][1]


def test_make_lexical_path_forwards_session_id_only_when_supported() -> None:
    seen_modern: list[str | None] = []
    seen_legacy: list[tuple] = []

    async def modern_fn(query, limit, viewer_agent=None, scope=None, match=None, session_id=None):
        seen_modern.append(session_id)
        return {"success": True, "results": [{"name": "a", "entityType": "note"}]}

    async def legacy_fn(query, limit, viewer_agent=None, scope=None):
        seen_legacy.append((query, limit, viewer_agent, scope))
        return {"success": True, "results": [{"name": "b", "entityType": "note"}]}

    p1 = hrt.make_lexical_path(modern_fn, session_id="sess-lex-5")
    p2 = hrt.make_lexical_path(legacy_fn, session_id="sess-lex-5")
    names1, err1, _ = asyncio.run(p1("hello", 5))
    names2, err2, _ = asyncio.run(p2("hello", 5))
    assert err1 is None and names1 == ["a"]
    assert err2 is None and names2 == ["b"]
    assert seen_modern == ["sess-lex-5"]
    assert seen_legacy == [("hello", 5, None, None)]


def test_citation_feedback_streams_past_huge_non_assistant_lines_and_closes_retrieval_log(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "memory.db"
    eid = _make_minimal_db(db_path)

    # Build a transcript with >100 KB of non-assistant user tool output BEFORE the
    # post-injection assistant turn, and pass max_bytes=2000 (which used to truncate it!).
    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    tpath = tdir / "sess-long-1.jsonl"
    big_blob = "X" * 30_000
    lines = [
        json.dumps({"timestamp": "2026-12-29T10:00:00Z", "type": "user", "content": big_blob}),
        json.dumps({"timestamp": "2026-12-29T10:01:00Z", "type": "user", "content": big_blob}),
        json.dumps({"timestamp": "2026-12-29T10:02:00Z", "type": "user", "content": big_blob}),
        json.dumps(
            {
                "timestamp": "2026-12-29T10:05:00Z",
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Verified reference-kestrel-pin on port 19442."}],
                },
            }
        ),
    ]
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert tpath.stat().st_size > 90_000

    turns, truncated = cf._assistant_turns_from_jsonl(tpath, max_bytes=2000)
    assert truncated is False
    assert len(turns) == 1
    assert "reference-kestrel-pin" in turns[0][1]

    # Cut-off trailing non-assistant JSON line without newline must STILL flag truncated=True.
    t_cut = tdir / "sess-cut.jsonl"
    t_cut.write_text(
        json.dumps({"timestamp": "2026-12-29T10:05:00Z", "role": "assistant", "content": "Unrelated."})
        + '\n{"type":"user","content":"truncated without newline',
        encoding="utf-8",
    )
    _, cut_trunc = cf._assistant_turns_from_jsonl(t_cut)
    assert cut_trunc is True

    # End-to-end evaluate_ledger(apply=True) must insert an idempotent recall_gate row in
    # retrieval_log with cited=1 and never duplicate it on replay.
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "ts": "2026-12-29T10:03:00Z",
                "decision": "inject",
                "session_id": "sess-long-1",
                "name": "reference-kestrel-pin",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    r1 = cf.evaluate_ledger(db_path=db_path, ledger_path=ledger, transcript_roots=(tdir,), apply=True)
    r2 = cf.evaluate_ledger(db_path=db_path, ledger_path=ledger, transcript_roots=(tdir,), apply=True)
    assert r1["evaluated"] == 1 and r1["cited"] == 1
    assert r1["gate_rows_inserted"] == 1 and r1["retrieval_log_updated"] == 1
    assert r2["gate_rows_inserted"] == 0 and r2["retrieval_log_updated"] == 0

    conn = sqlite3.connect(db_path)
    log_rows = conn.execute(
        "SELECT session_id, entity_id, source, cited FROM retrieval_log WHERE session_id='sess-long-1'"
    ).fetchall()
    conn.close()
    assert log_rows == [("sess-long-1", eid, "recall_gate", 1)]


def test_observability_report_recent_windows_separate_history_from_live_health(
    tmp_path: Path,
) -> None:
    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(days=45)).isoformat()
    recent_ts = (now - timedelta(hours=2)).isoformat()

    # 1. recall_shadow: 50 old 60s timeout errors + 20 recent fast ok events -> no alert!
    rs_log = tmp_path / "recall_shadow.jsonl"
    rs_lines = [
        json.dumps({"ts": old_ts, "status": "error", "latency_ms": 60500}) for _ in range(50)
    ] + [
        json.dumps({"ts": recent_ts, "status": "ok", "latency_ms": 900}) for _ in range(20)
    ]
    rs_log.write_text("\n".join(rs_lines) + "\n", encoding="utf-8")

    # 2. retrieval_log: 250 old unknown rows (96.2% lifetime) + 10 recent real-session rows -> no alert!
    db_path = tmp_path / "memory.db"
    eid = _make_minimal_db(db_path)
    conn = sqlite3.connect(db_path)
    for _ in range(250):
        conn.execute(
            "INSERT INTO retrieval_log (session_id, query, entity_id, rank, source, retrieved_at, cited) "
            "VALUES ('unknown', 'old q', ?, 0, 'search_nodes', ?, 0)",
            (eid, old_ts),
        )
    for i in range(10):
        conn.execute(
            "INSERT INTO retrieval_log (session_id, query, entity_id, rank, source, retrieved_at, cited) "
            "VALUES (?, 'new q', ?, 0, 'search_nodes', ?, ?)",
            (f"sess-{i}", eid, recent_ts, 1 if i < 5 else 0),
        )
    # 3. citation_coverage: 10 old unmatched pairs (>30d) + 4 recent pairs (3 matched = 75%) -> no alert!
    for i in range(3):
        conn.execute(
            "INSERT INTO retrieval_utility (session_id, entity_id, entity_name, cited, utility_score, evidence, source, evaluated_at) "
            "VALUES (?, ?, 'reference-kestrel-pin', 1, 1.0, 'exact', 'recall_gate_transcript', ?)",
            (f"rs-{i}", eid, recent_ts),
        )
    conn.commit()
    conn.close()

    ledger = tmp_path / "ledger.jsonl"
    lg_lines = [
        json.dumps({"ts": old_ts, "decision": "inject", "session_id": f"old-{i}", "name": "reference-kestrel-pin"})
        for i in range(10)
    ] + [
        json.dumps({"ts": recent_ts, "decision": "inject", "session_id": f"rs-{i}", "name": "reference-kestrel-pin"})
        for i in range(4)
    ]
    ledger.write_text("\n".join(lg_lines) + "\n", encoding="utf-8")

    rep = mor.build_observability_report(
        db_path=db_path,
        state_dir=tmp_path / "state",
        recall_gate_ledger=ledger,
        recall_shadow_log=rs_log,
        md_dir=tmp_path / "missing_md",
        hindsight_dir=tmp_path / "missing_hs",
        work_tmp=tmp_path / "work_tmp",
        probe_hindsight=False,
    )

    assert rep["recall_shadow"]["recent_7d"]["total_events"] == 20
    assert rep["recall_shadow"]["recent_7d"]["error_rate"] == 0.0
    assert rep["recall_shadow"]["error_rate"] > 0.5  # lifetime still visible
    assert rep["enhanced_memory"]["retrieval_log"]["recent_7d"]["unknown_session_pct"] == 0.0
    assert rep["enhanced_memory"]["retrieval_log"]["recent_7d"]["cited_rows"] == 5
    assert rep["citation_coverage"]["recent_30d"]["coverage_rate"] == 0.75
    assert rep["citation_coverage"]["coverage_rate"] < 0.5  # lifetime still visible

    alert_surfaces = {a["surface"] for a in rep["alerts"]}
    assert "recall_shadow" not in alert_surfaces
    assert "retrieval_log" not in alert_surfaces
    assert "citation_feedback" not in alert_surfaces

    # Conversely, recent slow recall_shadow (>5s, <=15s, low error) must STILL emit a medium alert,
    # and recent high error (>=5%) must emit a high alert.
    rs_log_slow = tmp_path / "recall_shadow_slow.jsonl"
    rs_log_slow.write_text(
        "\n".join(
            json.dumps({"ts": recent_ts, "status": "ok", "latency_ms": 8500}) for _ in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    rep_slow = mor.build_observability_report(
        db_path=db_path,
        state_dir=tmp_path / "state",
        recall_gate_ledger=ledger,
        recall_shadow_log=rs_log_slow,
        md_dir=tmp_path / "missing_md",
        hindsight_dir=tmp_path / "missing_hs",
        work_tmp=tmp_path / "work_tmp",
        probe_hindsight=False,
    )
    rs_alerts = [a for a in rep_slow["alerts"] if a["surface"] == "recall_shadow"]
    assert len(rs_alerts) == 1 and rs_alerts[0]["severity"] == "medium"

    # Rendered text must include both all_time and recent_7d sections cleanly.
    rendered = mor.render_report(rep_slow)
    assert "recent_7d" in rendered
    assert "recent_30d" in rendered


def test_semantic_recall_json_logs_resolved_session_id(tmp_path: Path, monkeypatch) -> None:
    import types

    db_path = tmp_path / "memory.db"
    eid = _make_minimal_db(db_path)

    fake_hit = types.SimpleNamespace(
        id=eid,
        score=0.88,
        payload={"name": "reference-kestrel-pin", "entity_type": "auto_memory/reference"},
    )

    class _FakeQClient:
        def __init__(self, *args, **kwargs):
            pass

        def query_points(self, *args, **kwargs):
            return types.SimpleNamespace(points=[fake_hit])

        def scroll(self, *args, **kwargs):
            return ([fake_hit], None)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "qdrant_client", types.SimpleNamespace(QdrantClient=_FakeQClient))
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client.models",
        types.SimpleNamespace(Filter=lambda **kw: kw, HasIdCondition=lambda **kw: kw),
    )
    monkeypatch.setitem(
        sys.modules,
        "embedding_providers",
        types.SimpleNamespace(
            embed_with_fallback=lambda texts, model: types.SimpleNamespace(
                vectors=[[0.1, 0.2, 0.3]], backend="fake"
            )
        ),
    )
    svt._clear_qdrant_caches()
    try:
        raw = asyncio.run(
            svt.semantic_recall_json(
                db_path, "kestrel pin", limit=5, session_id="sess-vec-77"
            )
        )
    finally:
        svt._clear_qdrant_caches()
    parsed = json.loads(raw)
    assert parsed["count"] == 1

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT session_id, entity_id, source FROM retrieval_log WHERE source='semantic_recall'"
    ).fetchall()
    conn.close()
    assert rows == [("sess-vec-77", eid, "semantic_recall")]
