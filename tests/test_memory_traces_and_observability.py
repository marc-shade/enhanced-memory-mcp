"""Tests for structured memory traces, cross-system observability scorecard,
Antigravity citation feedback, and upgraded memory_recall eval adapters."""

from __future__ import annotations

import asyncio
import http.server
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals" / "memory_recall"))

from ops import agy_citation_feedback as acf  # noqa: E402
from ops import memory_observability_report as mor  # noqa: E402
from ops import memory_traces as mt  # noqa: E402
from recall_eval.queries import load_queries  # noqa: E402
from recall_eval.runner import evaluate  # noqa: E402
from recall_eval.systems import HindsightSystem, PlainFilesSystem, ServerError  # noqa: E402


def _make_minimal_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            entity_type TEXT,
            access_count INTEGER DEFAULT 0,
            archived_at TEXT,
            superseded_by INTEGER,
            tier TEXT DEFAULT 'working'
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            content TEXT NOT NULL
        );
        CREATE TABLE forgetting_curves (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER,
            initial_strength REAL,
            current_strength REAL
        );
        CREATE TABLE retrieval_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            query TEXT,
            entity_id INTEGER NOT NULL,
            rank INTEGER,
            source TEXT,
            retrieved_at TEXT NOT NULL,
            cited INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_id INTEGER NOT NULL,
            entity_name TEXT,
            cited INTEGER NOT NULL DEFAULT 0,
            utility_score REAL NOT NULL DEFAULT 0.0,
            evidence TEXT,
            source TEXT NOT NULL,
            evaluated_at TEXT NOT NULL,
            UNIQUE(session_id, entity_id, source)
        );
        CREATE TABLE goal_outcomes (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT);
        """
    )
    conn.execute(
        "INSERT INTO entities (id, name, entity_type, access_count) VALUES (1, 'hydra-config-rule', 'feedback', 0)"
    )
    conn.execute(
        "INSERT INTO observations (entity_id, content) VALUES (1, 'Always manage ML experiment configs with Hydra snapshots and verify z3 proofs.')"
    )
    conn.execute("INSERT INTO forgetting_curves (entity_id, initial_strength, current_strength) VALUES (1, 1.0, 0.4)")
    conn.execute(
        "INSERT INTO retrieval_log (session_id, query, entity_id, rank, source, retrieved_at, cited) "
        "VALUES ('unknown', 'hydra config', 1, 0, 'search_nodes', '2026-12-28T00:00:00+00:00', 0)"
    )
    conn.commit()
    conn.close()


def test_memory_traces_record_scrub_percentiles_and_span(tmp_path):
    db = tmp_path / "memory.db"
    jsonl = tmp_path / "traces.jsonl"
    _make_minimal_db(db)

    # Privacy scrubbing: secrets & CFGI work scope must never persist in previews.
    secret_q = "bearer " + "sampleTokenValue1234567890" + " check recall"
    rec1 = mt.record_trace(
        system="enhanced_memory_hybrid",
        operation="recall",
        query=secret_q,
        latency_ms=12.5,
        status="ok",
        session_id="sess-001",
        client="agy",
        backend="local",
        candidate_count=20,
        returned_ids=[1, 2],
        top_score=0.91,
        payload_bytes=1024,
        db_path=db,
        jsonl_path=jsonl,
    )
    assert "sampleTokenValue" not in rec1["query_preview"]
    assert "[REDACTED_SECRET]" in rec1["query_preview"]

    rec_cfgi = mt.record_trace(
        system="enhanced_memory_lexical",
        operation="search",
        query="cfgi_internal_report quarterly",
        latency_ms=4.0,
        status="ok",
        session_id="sess-001",
        client="claude-code",
        db_path=db,
        jsonl_path=jsonl,
    )
    assert rec_cfgi["query_preview"] == "[REDACTED_WORK_SCOPE]"

    # Canary query flagged and excluded by default in summarize_traces.
    mt.record_trace(
        system="enhanced_memory_dense",
        operation="recall",
        query="canary-nonce:abc123 probe",
        latency_ms=999.0,
        status="ok",
        client="canary",
        db_path=db,
        jsonl_path=jsonl,
    )

    # trace_span captures real latency and exception status without suppressing errors.
    with pytest.raises(TimeoutError):
        with mt.trace_span(
            system="proactive_recall_hook",
            operation="inject",
            query="embedding timeout test",
            session_id="sess-002",
            client="claude-code",
            db_path=db,
            jsonl_path=jsonl,
        ):
            time.sleep(0.005)
            raise TimeoutError("local ollama busy")

    summary = mt.summarize_traces(db_path=db, window_hours=24.0, exclude_canary=True)
    assert summary["present"] is True
    assert summary["total_traces"] == 3  # canary excluded
    assert summary["statuses"]["timeout"] == 1
    assert summary["by_system"]["proactive_recall_hook"]["error_or_timeout_rate"] == 1.0
    assert summary["by_system"]["proactive_recall_hook"]["latency_ms"]["p50"] >= 4.0

    # JSONL permissions must be owner-only (0600) and contain all 4 traces.
    assert (jsonl.stat().st_mode & 0o777) == 0o600
    assert len(jsonl.read_text().splitlines()) == 4

    # Invalid system / status / negative latency must fail closed.
    with pytest.raises(ValueError):
        mt.record_trace(system="bogus_sys", operation="recall", db_path=db, write_jsonl=False)
    with pytest.raises(ValueError):
        mt.record_trace(system="hindsight", operation="recall", status="mystery", db_path=db, write_jsonl=False)
    with pytest.raises(ValueError):
        mt.record_trace(system="hindsight", operation="recall", latency_ms=-1.0, db_path=db, write_jsonl=False)


def test_observability_report_flags_real_alerts_and_renders_cleanly(tmp_path):
    db = tmp_path / "memory.db"
    _make_minimal_db(db)
    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO retrieval_utility "
        "(session_id, entity_id, entity_name, cited, utility_score, evidence, source, evaluated_at) "
        "VALUES ('s1', 1, 'hydra-config-rule', 1, 1.0, 'v2:matched', 'recall_gate_transcript', '2026-12-28T02:00:00+00:00')"
    )
    conn.commit()
    conn.close()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "lifecycle_last.json").write_text(
        json.dumps(
            {
                "counts": {"ok": 1},
                "steps": [
                    {
                        "step": "forgetting",
                        "status": "ok",
                        "result": {"candidates": 3, "archived": 0, "dry_run": False},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        "\n".join([
            json.dumps({"decision": "inject", "session_id": "s1", "name": "hydra-config-rule", "ts": "2026-12-28T01:00:00Z"}),
            json.dumps({"decision": "inject", "session_id": "s1", "name": "other-rule", "ts": "2026-12-28T01:01:00Z"}),
            json.dumps({"decision": "inject", "session_id": "s2", "name": "third-rule", "ts": "2026-12-28T01:02:00Z"}),
        ]) + "\n"
    )
    shadow = tmp_path / "recall_shadow.jsonl"
    shadow.write_text(
        "\n".join([
            json.dumps({"status": "ok", "latency_ms": 1200, "ts": "2026-12-28T01:00:00Z"}),
            json.dumps({"status": "error", "latency_ms": 62000, "ts": "2026-12-28T01:01:00Z"}),
        ]) + "\n"
    )
    md_dir = tmp_path / "md"
    md_dir.mkdir()
    (md_dir / "MEMORY.md").write_text("# Memory\n- [linked](linked.md)\n")
    (md_dir / "linked.md").write_text("linked content")
    (md_dir / "orphan1.md").write_text("orphan content")

    rep = mor.build_observability_report(
        db_path=db,
        state_dir=state_dir,
        recall_gate_ledger=ledger,
        recall_shadow_log=shadow,
        md_dir=md_dir,
        hindsight_dir=tmp_path / "no-hindsight",
        hindsight_url="http://127.0.0.1:9",
        repo_root=tmp_path,
        work_tmp=tmp_path,
        forgetting_audit_path=tmp_path / "missing_audit.jsonl",
        probe_hindsight=False,
    )
    surfaces = {a["surface"] for a in rep["alerts"]}
    assert "retrieval_log" in surfaces
    assert "citation_feedback" in surfaces
    assert "decay" in surfaces
    assert "recall_shadow" in surfaces
    assert "memory_md" in surfaces
    # Hindsight offline alert must be suppressed when HTTP probing is disabled.
    assert "hindsight" not in surfaces
    assert rep["hindsight"]["status"] == "unprobed"
    assert rep["hindsight"]["daemon_live"] is None
    rendered = mor.render_report(rep)
    assert "MEMORY OBSERVABILITY & EVAL SCORECARD" in rendered
    assert "ALERTS & BLIND SPOTS" in rendered


def test_agy_citation_feedback_matches_post_injection_turns_only(tmp_path):
    db = tmp_path / "memory.db"
    _make_minimal_db(db)
    ledger = tmp_path / "ledger.jsonl"
    sid = "11111111-2222-3333-4444-555555555555"
    ledger.write_text(
        json.dumps({"decision": "inject", "session_id": sid, "name": "hydra-config-rule", "ts": "2026-12-28T10:00:00Z"}) + "\n"
    )
    agy_root = tmp_path / "brain"
    tpath = agy_root / sid / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    # Real Antigravity transcript.jsonl uses uppercase type="PLANNER_RESPONSE", source="MODEL", created_at, content.
    tpath.write_text(
        "\n".join([
            json.dumps({"type": "PLANNER_RESPONSE", "source": "MODEL", "created_at": "2026-12-28T09:55:00Z", "content": "unrelated pre turn"}),
            json.dumps({"type": "PLANNER_RESPONSE", "source": "MODEL", "created_at": "2026-12-28T10:02:00Z", "content": "We manage experiment configs with Hydra snapshots and check z3 proofs."}),
        ]) + "\n"
    )

    dry = acf.evaluate_agy_citations(db_path=db, ledger_path=ledger, agy_root=agy_root, apply=False)
    assert dry["agy_sessions_matched"] == 1
    assert dry["scored"] == 1 and dry["cited"] == 1 and dry["applied"] is False

    applied = acf.evaluate_agy_citations(db_path=db, ledger_path=ledger, agy_root=agy_root, apply=True)
    assert applied["applied"] is True and applied["cited"] == 1

    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT session_id, entity_id, cited, source FROM retrieval_utility").fetchall()
    conn.close()
    assert rows == [(sid, 1, 1, "agy_transcript_feedback")]

    # Negative control: if the matching text occurred BEFORE injection, cited MUST be 0.
    tpath.write_text(
        json.dumps({"role": "model", "timestamp": "2026-12-28T09:50:00Z", "parts": [{"text": "Hydra snapshots and z3 proofs"}]}) + "\n"
    )
    neg = acf.evaluate_agy_citations(db_path=db, ledger_path=ledger, agy_root=agy_root, apply=False)
    assert neg["scored"] == 1 and neg["cited"] == 0


def test_memory_recall_runner_captures_latency_traces_and_memory_md_orphans(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "MEMORY.md").write_text("# Index\n- [linked](mem_linked.md)\n")
    (corpus / "mem_linked.md").write_text("zephyr turbine calibration value 42")
    (corpus / "mem_orphan.md").write_text("obsidian compass bearing 270")

    qfile = tmp_path / "q.jsonl"
    qfile.write_text(
        "\n".join([
            json.dumps({"id": "q1", "category": "paraphrase", "split": "dev", "query": "zephyr turbine calibration", "relevant": ["mem_linked"]}),
            json.dumps({"id": "q2", "category": "paraphrase", "split": "dev", "query": "obsidian compass bearing", "relevant": ["mem_orphan"]}),
        ]) + "\n"
    )
    qs = load_queries(qfile, "dev")

    full_res = asyncio.run(evaluate(PlainFilesSystem(corpus), qs, 5, 10, 0.5, 100, 0.95, 0))
    idx_res = asyncio.run(evaluate(PlainFilesSystem(corpus, indexed_only=True), qs, 5, 10, 0.5, 100, 0.95, 0))

    assert full_res["summary"]["all"]["recall@k"]["mean"] == 1.0
    assert idx_res["summary"]["all"]["recall@k"]["mean"] == 0.5  # orphan missed when indexed_only=True
    assert full_res["latency_ms"]["n"] == 2 and full_res["latency_ms"]["p50"] >= 0.0
    assert len(full_res["traces"]) == 2
    assert all("latency_ms" in t and "status" in t for t in full_res["traces"])


def test_hindsight_system_adapter_roundtrip_and_fail_loud():
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({
                "results": [
                    {"document_id": "doc_alpha", "score": 0.88},
                    {"document_id": "doc_beta", "score": 0.42},
                ]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return None

    try:
        srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    except PermissionError:
        pytest.skip("loopback socket bind blocked in sandbox")

    port = srv.server_address[1]
    th = threading.Thread(target=srv.handle_request, daemon=True)
    th.start()
    try:
        hs = HindsightSystem(f"http://127.0.0.1:{port}", "coding-agent::demo")
        ret = asyncio.run(hs.retrieve("alpha query", 5))
        assert ret.ids == ("doc_alpha", "doc_beta")
        assert ret.top_score == pytest.approx(0.88)
    finally:
        srv.server_close()

    # Non-http scheme must fail closed immediately.
    bad_hs = HindsightSystem("file:///etc/passwd", "bank")
    with pytest.raises(ServerError, match="http"):
        asyncio.run(bad_hs.retrieve("q", 5))


def test_ensure_schema_preserves_open_transaction(tmp_path: Path) -> None:
    """Individual DDL statements in memory_traces.ensure_schema must never implicitly commit caller transactions."""
    db_path = tmp_path / "tx_traces.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE outer_probe (id INTEGER PRIMARY KEY, label TEXT)")
        conn.commit()
        conn.execute("INSERT INTO outer_probe (label) VALUES ('pending')")
        assert conn.in_transaction is True
        mt.ensure_schema(conn)
        assert conn.in_transaction is True
        conn.rollback()
        assert conn.execute("SELECT COUNT(*) FROM outer_probe").fetchone()[0] == 0
    finally:
        conn.close()
