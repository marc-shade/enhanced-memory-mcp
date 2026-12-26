"""Regression tests for sleeping consolidation fixes, goal outcome closure, and dream digest."""

from __future__ import annotations

import asyncio
import http.server
import json
import sqlite3
import stat
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "ops") not in sys.path:
    sys.path.insert(0, str(ROOT / "ops"))

import dream_distill  # noqa: E402
import goal_outcomes  # noqa: E402
import lifecycle_run as lr  # noqa: E402
import living_pages  # noqa: E402
from safla_orchestrator import SAFLAOrchestrator  # noqa: E402


def test_safla_curation_does_not_starve_recurring_event_types_behind_top20_singletons(tmp_path: Path):
    db = tmp_path / "safla.db"
    orch = SAFLAOrchestrator(db)
    for i in range(20):
        orch.add_episode(
            event_type=f"singleton_type_{i}",
            episode_data={"summary": f"one-off event {i}"},
            significance_score=1.0,
        )
    for i in range(5):
        orch.add_episode(
            event_type="finding",
            episode_data={"summary": f"recurring finding {i}"},
            significance_score=0.9,
        )

    stats = asyncio.run(orch.autonomous_memory_curation())
    assert stats["promoted_to_semantic"] == 1
    assert stats["episodes_consolidated"] == 5
    assert stats["memories_promoted"] == 1

    stats2 = asyncio.run(orch.autonomous_memory_curation())
    assert stats2["promoted_to_semantic"] == 0
    assert stats2["episodes_consolidated"] == 0

    concepts = orch.get_concepts(concept_type="learned_pattern")
    assert any(c["concept_name"] == "pattern_finding" and "recurring finding" in c["definition"] for c in concepts)


def test_causal_discovery_extracts_failure_recovery_chains_and_skips_cfgi_and_secrets(tmp_path: Path, monkeypatch):
    db = tmp_path / "causal.db"
    c = sqlite3.connect(db)
    c.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE consolidation_jobs (
            job_id INTEGER PRIMARY KEY AUTOINCREMENT, job_type TEXT NOT NULL,
            status TEXT DEFAULT 'pending', time_window_start TIMESTAMP, time_window_end TIMESTAMP,
            entity_count INTEGER, started_at TIMESTAMP, completed_at TIMESTAMP,
            duration_seconds INTEGER, patterns_found INTEGER DEFAULT 0,
            chains_created INTEGER DEFAULT 0, links_created INTEGER DEFAULT 0,
            memories_promoted INTEGER DEFAULT 0, memories_compressed INTEGER DEFAULT 0,
            error_message TEXT, retry_count INTEGER DEFAULT 0, results_summary TEXT,
            metadata TEXT DEFAULT '{}', patterns_extracted INTEGER DEFAULT 0,
            semantic_memories_created INTEGER DEFAULT 0, agent_id TEXT DEFAULT 'default'
        );
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, session_id TEXT,
            action_type TEXT NOT NULL, action_description TEXT NOT NULL, action_context TEXT,
            success_score REAL DEFAULT 0.5, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT DEFAULT '{}'
        );
        CREATE TABLE semantic_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT, concept_name TEXT UNIQUE NOT NULL,
            concept_type TEXT, definition TEXT, related_concepts TEXT,
            confidence_score REAL DEFAULT 0.5, source_episodes TEXT,
            abstraction_level INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    now = datetime.now()
    fake_bearer = "Bearer " + ("abc123" * 4)
    rows = [
        ("s1", "command_execution", "pytest tests/test_a.py", "Bash", 0.0, (now - timedelta(minutes=20)).isoformat()),
        ("s1", "code_change", "fix living_pages.py", "Edit", 1.0, (now - timedelta(minutes=18)).isoformat()),
        ("s2", "command_execution", "pytest tests/test_b.py", "Bash", 0.0, (now - timedelta(minutes=15)).isoformat()),
        ("s2", "code_change", "update server.py", "Edit", 1.0, (now - timedelta(minutes=13)).isoformat()),
        ("s3", "command_execution", "pytest cfgi_internal_suite.py", "Bash", 0.0, (now - timedelta(minutes=10)).isoformat()),
        ("s3", "code_change", "edit cfgi.py", "Edit", 1.0, (now - timedelta(minutes=9)).isoformat()),
        ("s4", "command_execution", f"curl -H 'Authorization: {fake_bearer}' http://127.0.0.1", "Bash", 0.0, (now - timedelta(minutes=8)).isoformat()),
        ("s4", "code_change", "edit auth.py", "Edit", 1.0, (now - timedelta(minutes=7)).isoformat()),
    ]
    c.executemany(
        "INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, success_score, executed_at) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    c.commit()
    c.close()

    import agi.consolidation as mod

    monkeypatch.setattr(mod, "DB_PATH", str(db))
    eng = mod.ConsolidationEngine()
    first = eng.run_causal_discovery(time_window_hours=2, min_confidence=0.6)
    assert first["recovery_chains_created"] >= 1
    assert first["links_created"] >= 1

    names = [
        r[0]
        for r in sqlite3.connect(db)
        .execute("SELECT concept_name FROM semantic_memory WHERE concept_type='causal_pattern'")
        .fetchall()
    ]
    assert "recovery_cmd:pytest->edit:py" in names
    assert not any("cfgi" in n.lower() or "curl" in n.lower() for n in names)

    second = eng.run_causal_discovery(time_window_hours=2, min_confidence=0.6)
    assert second["links_created"] == 0
    assert second["recovery_chains_created"] == 0


def test_causal_discovery_handles_mixed_utc_and_local_timestamps_and_cd_wrappers(tmp_path: Path, monkeypatch):
    from datetime import timezone

    db = tmp_path / "causal_tz.db"
    c = sqlite3.connect(db)
    c.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE consolidation_jobs (
            job_id INTEGER PRIMARY KEY AUTOINCREMENT, job_type TEXT NOT NULL,
            status TEXT DEFAULT 'pending', time_window_start TIMESTAMP, time_window_end TIMESTAMP,
            entity_count INTEGER, started_at TIMESTAMP, completed_at TIMESTAMP,
            duration_seconds INTEGER, patterns_found INTEGER DEFAULT 0,
            chains_created INTEGER DEFAULT 0, links_created INTEGER DEFAULT 0,
            memories_promoted INTEGER DEFAULT 0, memories_compressed INTEGER DEFAULT 0,
            error_message TEXT, retry_count INTEGER DEFAULT 0, results_summary TEXT,
            metadata TEXT DEFAULT '{}', patterns_extracted INTEGER DEFAULT 0,
            semantic_memories_created INTEGER DEFAULT 0, agent_id TEXT DEFAULT 'default'
        );
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, session_id TEXT,
            action_type TEXT NOT NULL, action_description TEXT NOT NULL, action_context TEXT,
            success_score REAL DEFAULT 0.5, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT DEFAULT '{}'
        );
        CREATE TABLE semantic_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT, concept_name TEXT UNIQUE NOT NULL,
            concept_type TEXT, definition TEXT, related_concepts TEXT,
            confidence_score REAL DEFAULT 0.5, source_episodes TEXT,
            abstraction_level INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    # Reproduces the production timezone mismatch: transcript-reconciled failure rows are UTC ('Z'),
    # while hook-written success rows are naive local time.
    now_local = datetime.now().astimezone()
    t1_fail_utc = (now_local - timedelta(minutes=25)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    t1_win_local = (now_local - timedelta(minutes=24)).replace(tzinfo=None).isoformat()
    t2_fail_utc = (now_local - timedelta(minutes=15)).astimezone(timezone.utc).isoformat()
    t2_win_local = (now_local - timedelta(minutes=14)).replace(tzinfo=None).isoformat()
    rows = [
        ("tz-1", "command_execution", "cd /tmp/repo && pytest tests/test_x.py", "Bash", 0.0, t1_fail_utc),
        ("tz-1", "code_change", "fix app.py", "Edit", 1.0, t1_win_local),
        ("tz-2", "command_execution", "export FOO=1; cd /tmp/repo && pytest tests/test_y.py", "Bash", 0.0, t2_fail_utc),
        ("tz-2", "code_change", "fix util.py", "Edit", 1.0, t2_win_local),
    ]
    c.executemany(
        "INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, success_score, executed_at) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    c.commit()
    c.close()

    import agi.consolidation as mod

    monkeypatch.setattr(mod, "DB_PATH", str(db))
    eng = mod.ConsolidationEngine()
    res = eng.run_causal_discovery(time_window_hours=2, min_confidence=0.6)
    assert res["recovery_chains_created"] >= 1
    names = [
        r[0]
        for r in sqlite3.connect(db)
        .execute("SELECT concept_name FROM semantic_memory WHERE concept_type='causal_pattern'")
        .fetchall()
    ]
    assert "recovery_cmd:pytest->edit:py" in names
    assert not any("cmd:cd" in n for n in names)

    step_names = [s.name for s in lr.default_steps()]
    assert step_names.index("outcome_reconciliation") < step_names.index("causal_discovery")


def test_living_page_refresh_semantic_match_llm_bullet_and_watermark_preservation(tmp_path: Path):
    db = tmp_path / "lp_sem.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'semantic',
            archived_at TIMESTAMP,
            superseded_by INTEGER,
            valid_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            content TEXT NOT NULL
        );
        CREATE TABLE entity_visibility (
            entity_id INTEGER PRIMARY KEY,
            visibility TEXT NOT NULL
        );
        """
    )
    con.commit()
    con.close()

    living_pages.upsert_living_page(
        db,
        slug="architecture/enhanced-memory",
        folder="/architecture",
        title="Memory Retrieval Architecture",
        question="How does hybrid retrieval and online reranking operate?",
        sections=[{"heading": "Overview", "blocks": [{"markdown": "Base architecture.", "based_on": []}]}],
    )

    con = sqlite3.connect(db)
    con.execute("INSERT INTO entities (name, entity_type) VALUES ('owm-checkpoint-update', 'architecture')")
    eid = con.execute("SELECT last_insert_rowid()").fetchone()[0]
    con.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (eid, "Linear ranker weights synced across nodes."))
    con.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (eid,))
    con.commit()
    con.close()

    unreachable = living_pages.refresh_living_pages(
        db, dry_run=False, use_semantic=True, ollama_url="http://127.0.0.1:1"
    )
    assert unreachable["semantic_unavailable"] is True
    assert unreachable["pages"][0]["status"] == "deferred_semantic_unavailable"
    assert living_pages.get_living_page(db, "architecture/enhanced-memory")["last_entity_id"] == 0

    class FakeOllama(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/embed":
                vecs = [[1.0, 0.0, 0.0] for _ in req["input"]]
                body = json.dumps({"embeddings": vecs}).encode("utf-8")
            else:
                body = json.dumps(
                    {"message": {"content": "Online OWM linear ranker weights now sync automatically across all cluster nodes."}}
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = living_pages.refresh_living_pages(
            db,
            dry_run=False,
            use_semantic=True,
            use_llm=True,
            ollama_url=f"http://127.0.0.1:{port}",
            llm_model="gemma4:e4b-it-q8_0",
        )
        assert res["success"] is True
        assert res["semantic_used"] is True
        assert res["pages_updated"] == 1
        assert res["llm_bullets_used"] == 1
        page = living_pages.get_living_page(db, "architecture/enhanced-memory")
        assert "owm-checkpoint-update" in page["based_on"]
        assert "Online OWM linear ranker weights now sync" in page["rendered_markdown"]
        assert page["last_entity_id"] == eid
    finally:
        srv.shutdown()
        srv.server_close()


def test_goal_outcomes_closure_feedback_and_reconciliation(tmp_path: Path):
    db = tmp_path / "goals.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            action_type TEXT,
            action_description TEXT,
            goal_outcome REAL
        );
        CREATE TABLE distilled_strategies (
            strategy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            signature_key TEXT UNIQUE,
            domain TEXT,
            confidence REAL,
            active INTEGER DEFAULT 1,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO action_outcomes (session_id, action_type, action_description, goal_outcome)
            VALUES ('sess-1', 'command_execution', 'pytest', NULL);
        INSERT INTO distilled_strategies (signature_key, domain, confidence, active)
            VALUES ('testing_pytest:pytest', 'testing_pytest', 0.60, 1);
        """
    )
    con.commit()
    con.close()

    refused = goal_outcomes.record_goal_outcome(
        db, goal_id="g-cfgi", title="CFGI audit", status="succeeded", score=1.0
    )
    assert refused["success"] is False

    synth_secret = "password=" + "demoValue99999"
    rec = goal_outcomes.record_goal_outcome(
        db,
        goal_id="g-tests",
        title=f"Verify pytest suite with {synth_secret}",
        status="succeeded",
        score=1.0,
        session_id="sess-1",
        linked_strategy_keys=["testing_pytest:pytest"],
        domain="testing_pytest",
        external_key="manual:g-tests:1",
    )
    assert rec["success"] is True and rec["inserted"] is True
    assert rec["action_rows_backfilled"] == 1
    assert rec["strategies_adjusted"] == 1

    dup = goal_outcomes.record_goal_outcome(
        db,
        goal_id="g-tests",
        title="Duplicate",
        status="succeeded",
        score=1.0,
        external_key="manual:g-tests:1",
    )
    assert dup["success"] is True and dup["inserted"] is False

    con = sqlite3.connect(db)
    assert con.execute("SELECT goal_outcome FROM action_outcomes WHERE session_id='sess-1'").fetchone()[0] == 1.0
    assert con.execute("SELECT confidence FROM distilled_strategies WHERE signature_key='testing_pytest:pytest'").fetchone()[0] == 0.63
    title_saved = con.execute("SELECT title FROM goal_outcomes WHERE external_key='manual:g-tests:1'").fetchone()[0]
    assert "demoValue99999" not in title_saved
    con.close()

    checks_dir = tmp_path / "checks"
    checks_dir.mkdir()
    (checks_dir / "notices.jsonl").write_text(
        json.dumps({"id": "e2e-must-fail", "at": 1796000000, "kind": "failed", "message": "test"}) + "\n"
        + json.dumps({"id": "studio-canary-green", "at": 1796000100, "kind": "recovered", "message": "Recovered. See ops/reference_memory_health_fix.md"}) + "\n",
        encoding="utf-8",
    )
    durable_db = tmp_path / "agents.db"
    dcon = sqlite3.connect(durable_db)
    dcon.executescript(
        """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE submissions (id TEXT PRIMARY KEY, session_id TEXT, status TEXT, content TEXT, answer TEXT, created_at REAL, settled_at REAL);
        INSERT INTO sessions VALUES ('sid1', 'nightly-bot');
        INSERT INTO submissions VALUES ('sub1', 'sid1', 'done', 'check fleet health', 'all green', 1796000000, 1796000050);
        """
    )
    dcon.commit()
    dcon.close()

    dry = goal_outcomes.reconcile_goal_outcomes(
        db, outcome_checks_dir=checks_dir, durable_db_path=durable_db, dry_run=True
    )
    assert dry["candidates"] == 2 and dry["outcomes_recorded"] == 0

    applied = goal_outcomes.reconcile_goal_outcomes(
        db, outcome_checks_dir=checks_dir, durable_db_path=durable_db, dry_run=False
    )
    assert applied["outcomes_recorded"] == 2
    again = goal_outcomes.reconcile_goal_outcomes(
        db, outcome_checks_dir=checks_dir, durable_db_path=durable_db, dry_run=False
    )
    assert again["outcomes_recorded"] == 0 and again["skipped_existing"] == 2


def test_dream_digest_audits_memory_and_respects_fleet_halt(tmp_path: Path):
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    (mem_dir / "MEMORY.md").write_text(
        "# Index\n- [Missing](missing_leaf.md)\n", encoding="utf-8"
    )
    (mem_dir / "reflect_captures.md").write_text("- capture 1\n- capture 2\n", encoding="utf-8")
    (mem_dir / "leaf.md").write_text("See `/home/dev/does_not_exist_xyz_999.py`.\n", encoding="utf-8")

    db = tmp_path / "mem.db"
    sqlite3.connect(db).close()
    state_dir = tmp_path / "state"
    halt_file = tmp_path / "HALT"

    rep = dream_distill.run_dream_digest(
        db_path=db, state_dir=state_dir, memory_dir=mem_dir, halt_file=halt_file, dry_run=False
    )
    assert rep["success"] is True and rep["digest_written"] == 1
    assert rep["broken_index_links"] == 1
    assert rep["broken_file_refs"] == 1
    assert len(rep["top_3_actionable"]) >= 2
    assert stat.S_IMODE((state_dir / "dream_last.json").stat().st_mode) == 0o600
    assert (state_dir / "dream_journal.jsonl").is_file()

    halt_file.write_text("paused by operator\n", encoding="utf-8")
    halted_dream = dream_distill.run_dream_digest(
        db_path=db, state_dir=state_dir, memory_dir=mem_dir, halt_file=halt_file
    )
    assert halted_dream["halted"] is True and halted_dream["digest_written"] == 0

    summary, code = lr.run(lr.Config(state_dir=state_dir, halt_file=halt_file))
    assert code == 0 and summary["status"] == "halted"
