"""Tests for the read-only cross-system observability report (ops/memory_observability_report.py)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import memory_observability_report as mor  # noqa: E402


def _create_full_db(path: Path, *, include_goal_outcomes: bool = True) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working',
            access_count INTEGER DEFAULT 0,
            archived_at TEXT,
            superseded_by INTEGER
        );
        CREATE TABLE forgetting_curves (
            entity_id INTEGER PRIMARY KEY,
            initial_strength REAL,
            current_strength REAL
        );
        CREATE TABLE retrieval_log (
            id INTEGER PRIMARY KEY,
            session_id TEXT,
            query TEXT,
            cited INTEGER DEFAULT 0,
            source TEXT
        );
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY,
            session_id TEXT,
            entity_id INTEGER,
            entity_name TEXT,
            cited INTEGER,
            utility_score REAL,
            source TEXT,
            evaluated_at TEXT
        );
        """
    )
    if include_goal_outcomes:
        conn.execute("CREATE TABLE goal_outcomes (id INTEGER PRIMARY KEY, outcome TEXT)")
    conn.commit()
    conn.close()


def test_read_only_cli_rejects_removed_record_flag(tmp_path: Path) -> None:
    """Blocker (report:722): the read-only report must not expose --record or write files."""
    script = ROOT / "ops" / "memory_observability_report.py"
    target = tmp_path / "should_never_be_created.jsonl"
    proc = subprocess.run(
        [sys.executable, str(script), "--no-http", "--record", "--history-path", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert not target.exists()
    assert not hasattr(mor, "_record_snapshot")


def test_empty_missing_and_unprobed_sources_leave_rates_null_and_suppress_false_alerts(
    tmp_path: Path,
) -> None:
    """Blocker (report:178): empty/missing/unprobed sources never become 0% or daemon_live=False."""
    db_path = tmp_path / "empty_tables.db"
    _create_full_db(db_path, include_goal_outcomes=False)

    shadow_path = tmp_path / "recall_shadow.jsonl"
    shadow_path.write_text("", encoding="utf-8")

    rep = mor.build_observability_report(
        db_path=db_path,
        state_dir=tmp_path / "missing_state",
        recall_gate_ledger=tmp_path / "missing_ledger.jsonl",
        recall_shadow_log=shadow_path,
        md_dir=tmp_path / "missing_md",
        hindsight_dir=tmp_path / "missing_hs",
        hindsight_url="http://127.0.0.1:9077",
        repo_root=tmp_path / "missing_repo",
        work_tmp=tmp_path / "missing_tmp",
        forgetting_audit_path=tmp_path / "missing_audit.jsonl",
        probe_hindsight=False,
    )

    em = rep["enhanced_memory"]
    assert em["entities"]["status"] == "empty"
    assert em["entities"]["cold_pct"] is None
    assert em["retrieval_log"]["status"] == "empty"
    assert em["retrieval_log"]["unknown_session_pct"] is None
    assert em["retrieval_utility"]["status"] == "empty"
    assert em["retrieval_utility"]["citation_rate"] is None
    assert em["goal_outcomes"]["status"] == "missing"
    assert em["goal_outcomes"]["count"] is None
    assert em["structured_traces_24h"]["status"] == "missing"

    assert rep["recall_gate"]["status"] == "missing"
    assert rep["citation_coverage"]["status"] == "unavailable"
    assert rep["citation_coverage"]["coverage_rate"] is None

    assert rep["recall_shadow"]["status"] == "empty"
    assert rep["recall_shadow"]["error_rate"] is None
    assert rep["recall_shadow"]["busy_skip_rate"] is None

    assert rep["hindsight"]["status"] == "unprobed"
    assert rep["hindsight"]["probe_status"] == "unprobed"
    assert rep["hindsight"]["daemon_live"] is None

    # No offline/coverage/decay alerts may fire when inputs are empty/missing/unprobed.
    alert_surfaces = {a["surface"] for a in rep["alerts"]}
    assert "hindsight" not in alert_surfaces
    assert "citation_feedback" not in alert_surfaces
    assert "decay" not in alert_surfaces

    # Text renderer explicitly renders missing/empty/unprobed sections and reasons.
    rendered = mor.render_report(rep)
    assert "ledger (missing)" in rendered
    assert "status=empty" in rendered
    assert "status=unprobed" in rendered
    assert "goal_outcomes (missing)" in rendered


def test_trace_only_and_legacy_entities_databases_do_not_abort_report(tmp_path: Path) -> None:
    """Should (report:106): trace-only DBs and legacy entities schemas degrade cleanly per table."""
    trace_only_db = tmp_path / "trace_only.db"
    con = sqlite3.connect(str(trace_only_db))
    con.execute(
        "CREATE TABLE memory_traces (id INTEGER PRIMARY KEY, ts_epoch REAL, status TEXT, latency_ms REAL, is_canary INTEGER)"
    )
    con.execute(
        "INSERT INTO memory_traces (ts_epoch, status, latency_ms, is_canary) VALUES (strftime('%s','now'), 'ok', 12.5, 0)"
    )
    con.commit()
    con.close()

    rep1 = mor.build_observability_report(
        db_path=trace_only_db,
        state_dir=tmp_path / "st",
        recall_gate_ledger=tmp_path / "rg.jsonl",
        recall_shadow_log=tmp_path / "rs.jsonl",
        md_dir=tmp_path / "md",
        hindsight_dir=tmp_path / "hs",
        repo_root=tmp_path / "repo",
        work_tmp=tmp_path / "wt",
        forgetting_audit_path=tmp_path / "fa.jsonl",
        probe_hindsight=False,
    )
    assert rep1["enhanced_memory"]["entities"]["status"] == "missing"
    assert rep1["enhanced_memory"]["structured_traces_24h"]["status"] == "ok"
    assert rep1["enhanced_memory"]["structured_traces_24h"]["total_traces"] == 1

    legacy_db = tmp_path / "legacy.db"
    con = sqlite3.connect(str(legacy_db))
    con.execute("CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("INSERT INTO entities (id, name) VALUES (1, 'legacy_item')")
    con.commit()
    con.close()

    rep2 = mor.build_observability_report(
        db_path=legacy_db,
        state_dir=tmp_path / "st",
        recall_gate_ledger=tmp_path / "rg.jsonl",
        recall_shadow_log=tmp_path / "rs.jsonl",
        md_dir=tmp_path / "md",
        hindsight_dir=tmp_path / "hs",
        repo_root=tmp_path / "repo",
        work_tmp=tmp_path / "wt",
        forgetting_audit_path=tmp_path / "fa.jsonl",
        probe_hindsight=False,
    )
    ent2 = rep2["enhanced_memory"]["entities"]
    assert ent2["status"] == "ok"
    assert ent2["total"] == 1
    assert ent2["suppressed"] is None
    assert ent2["cold_pct"] is None
    assert set(ent2["missing_columns"]) == {"access_count", "archived_at", "superseded_by", "tier"}


def test_decay_actuation_recognizes_real_forgetting_workflow_archive_without_memory_archive_table(
    tmp_path: Path,
) -> None:
    """Should (report:120): real forgetting archives via entities.tier='archive'/archived_at + audit JSONL (no memory_archive table)."""
    db_path = tmp_path / "decay.db"
    _create_full_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at) VALUES (1, 'decayed_mem', 'note', 'archive', '2026-12-28T03:00:00Z')"
    )
    con.execute(
        "INSERT INTO forgetting_curves (entity_id, initial_strength, current_strength) VALUES (1, 1.0, 0.02)"
    )
    con.commit()
    con.close()

    audit_path = tmp_path / "forgetting_audit.jsonl"
    audit_path.write_text(
        json.dumps({"ts": "2026-12-28T03:00:00Z", "id": 1, "name": "decayed_mem", "prior_tier": "working"}) + "\n",
        encoding="utf-8",
    )

    rep = mor.build_observability_report(
        db_path=db_path,
        state_dir=tmp_path / "st",
        recall_gate_ledger=tmp_path / "rg.jsonl",
        recall_shadow_log=tmp_path / "rs.jsonl",
        md_dir=tmp_path / "md",
        hindsight_dir=tmp_path / "hs",
        repo_root=tmp_path / "repo",
        work_tmp=tmp_path / "wt",
        forgetting_audit_path=audit_path,
        probe_hindsight=False,
    )
    decay = rep["enhanced_memory"]["decay"]
    assert decay["status"] == "ok"
    assert decay["decayed"] == 1
    assert decay["archived_with_curve"] == 1
    assert decay["forgetting_audit"]["records"] == 1
    assert decay["decay_actuated"] is True
    assert "decay" not in {a["surface"] for a in rep["alerts"]}


def test_layer3_registry_and_eval_gates_read_real_producer_schemas(tmp_path: Path) -> None:
    """Should (report:329): read active_adapter_id/candidates and consolidation_eval.strict_accuracy."""
    st_dir = tmp_path / "state"
    nc_dir = st_dir / "neural_controller"
    nc_dir.mkdir(parents=True)
    (nc_dir / "layer3_registry.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "active_adapter_id": "run_320_lora_r16",
                "updated_at": "2026-12-28T10:00:00+00:00",
                "candidates": {
                    "run_320_lora_r16": {"sha256": "abc"},
                    "run_319_wss": {"sha256": "def"},
                },
                "promotion_history": [{"adapter_id": "run_320_lora_r16", "action": "promote"}],
            }
        ),
        encoding="utf-8",
    )
    (nc_dir / "shadow_eval.jsonl").write_text(
        json.dumps({"ts": "2026-12-29T00:00:00Z", "head_a_latency_ms": 4.2, "owm_latency_ms": 1.1})
        + "\n{broken-json\n",
        encoding="utf-8",
    )

    wt = tmp_path / "work-tmp"
    l3_out = wt / "em-layer3-outputs"
    l3_out.mkdir(parents=True)
    (l3_out / "phase320_v2c_eval_report.json").write_text(
        json.dumps(
            {
                "generated_at_utc": mor._now_utc().isoformat(),
                "arms": {
                    "lora_r16": {
                        "gates": {
                            "all_gates_passed": True,
                            "gate_1_knowledge_acquisition": {
                                "consolidation_eval": {"strict_accuracy": 0.9125, "count": 40},
                                "passed_threshold_80pct": True,
                            },
                            "gate_2_prior_retention": {
                                "mean_retention": 0.94,
                                "drop_vs_baseline_pp": 0.4,
                                "passed_drop_le_1_5pp": True,
                            },
                            "gate_3_leak_loop_sycophancy": {
                                "sycophancy_resistance": 0.875,
                                "passed": True,
                            },
                            "gate_4_privacy_canary": {"passed": True},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    rep = mor.build_observability_report(
        db_path=tmp_path / "missing.db",
        state_dir=st_dir,
        recall_gate_ledger=tmp_path / "rg.jsonl",
        recall_shadow_log=tmp_path / "rs.jsonl",
        md_dir=tmp_path / "md",
        hindsight_dir=tmp_path / "hs",
        repo_root=tmp_path / "repo",
        work_tmp=wt,
        forgetting_audit_path=tmp_path / "fa.jsonl",
        probe_hindsight=False,
    )

    l3_reg = rep["neural_controller"]["layer3_registry"]
    assert l3_reg["status"] == "ok"
    assert l3_reg["active_adapter_id"] == "run_320_lora_r16"
    assert l3_reg["candidates_count"] == 2
    assert l3_reg["promotion_history_count"] == 1
    assert rep["neural_controller"]["layer1_shadow_eval"]["parse_errors"] == 1

    l3_ev = rep["evals"]["layer3_eval_gates_v2"]
    assert l3_ev["status"] == "ok"
    assert l3_ev["arms"]["lora_r16"]["g1_acc"] == 0.9125
    assert l3_ev["arms"]["lora_r16"]["all_gates_passed"] is True


def test_citation_coverage_matches_distinct_ledger_pairs_not_unrelated_history(
    tmp_path: Path,
) -> None:
    """Should (report:527): historical/unrelated utility rows cannot mask unscored current injections, and repeated injections do not deflate coverage."""
    db_path = tmp_path / "cov.db"
    _create_full_db(db_path)
    con = sqlite3.connect(str(db_path))
    rows = [
        (f"old_sess_{i}", f"old_mem_{i}", 1, 1.0, "recall_gate_transcript", "2026-11-01")
        for i in range(10)
    ] + [
        ("s1", "mem_a", 1, 1.0, "recall_gate_transcript", "2026-12-29"),
    ]
    con.executemany(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score, source, evaluated_at) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()

    ledger = tmp_path / "ledger.jsonl"
    events = [
        {"session_id": "s1", "name": "mem_a", "decision": "inject", "ts": "2026-12-29T01:00:00Z"},
        {"session_id": "s1", "name": "mem_a", "decision": "inject", "ts": "2026-12-29T01:01:00Z"},
        {"session_id": "s1", "name": "mem_a", "decision": "inject", "ts": "2026-12-29T01:02:00Z"},
        {"session_id": "s1", "name": "mem_b", "decision": "inject", "ts": "2026-12-29T01:03:00Z"},
        {"session_id": "s2", "name": "mem_c", "decision": "inject", "ts": "2026-12-29T01:04:00Z"},
        {"session_id": "s2", "name": "mem_d", "decision": "inject", "ts": "2026-12-29T01:05:00Z"},
    ]
    ledger.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    rep = mor.build_observability_report(
        db_path=db_path,
        state_dir=tmp_path / "st",
        recall_gate_ledger=ledger,
        recall_shadow_log=tmp_path / "rs.jsonl",
        md_dir=tmp_path / "md",
        hindsight_dir=tmp_path / "hs",
        repo_root=tmp_path / "repo",
        work_tmp=tmp_path / "wt",
        forgetting_audit_path=tmp_path / "fa.jsonl",
        probe_hindsight=False,
    )
    cc = rep["citation_coverage"]
    assert cc["status"] == "ok"
    assert cc["distinct_injected_pairs"] == 4
    assert cc["matched_scored_pairs"] == 1
    assert cc["coverage_rate"] == 0.25
    assert "citation_feedback" in {a["surface"] for a in rep["alerts"]}


def test_memory_md_parses_real_markdown_links_and_normalized_paths(tmp_path: Path) -> None:
    """Should (systems:81 / report:344): old-notes.md must not admit notes.md, and sub1/dup.md must not admit sub2/dup.md."""
    md_dir = tmp_path / "memory"
    (md_dir / "sub1").mkdir(parents=True)
    (md_dir / "sub2").mkdir(parents=True)
    (md_dir / "old-notes.md").write_text("old", encoding="utf-8")
    (md_dir / "notes.md").write_text("unlinked suffix match", encoding="utf-8")
    (md_dir / "sub1" / "dup.md").write_text("linked", encoding="utf-8")
    (md_dir / "sub2" / "dup.md").write_text("unlinked duplicate basename", encoding="utf-8")
    (md_dir / "MEMORY.md").write_text(
        "# Index\n"
        "- [Old Notes](old-notes.md)\n"
        "- [Sub1 Dup](./sub1/dup.md#section)\n",
        encoding="utf-8",
    )

    md_sec = mor._inspect_memory_md(md_dir)
    assert md_sec["status"] == "ok"
    assert md_sec["md_files"] == 4
    assert md_sec["linked"] == 2
    assert md_sec["orphaned"] == 2
    assert md_sec["orphaned_pct"] == 50.0
    assert md_sec["broken_links"] == 0


def test_hindsight_url_sanitization_and_http_error_body_suppression(
    tmp_path: Path, monkeypatch
) -> None:
    """Should (systems:278): URL userinfo/query and HTTP error response bodies never leak into JSON or text output."""
    marker = "canary_cred_marker_555"
    body_marker = "canary_http_error_body_666"
    raw_url = f"http://{marker}@127.0.0.1:9077/v1?key={marker}#frag"
    assert mor.sanitize_url(raw_url) == "http://127.0.0.1:9077/v1"

    rep = mor.build_observability_report(
        db_path=tmp_path / "missing.db",
        state_dir=tmp_path / "st",
        recall_gate_ledger=tmp_path / "rg.jsonl",
        recall_shadow_log=tmp_path / "rs.jsonl",
        md_dir=tmp_path / "md",
        hindsight_dir=tmp_path / "hs",
        hindsight_url=raw_url,
        repo_root=tmp_path / "repo",
        work_tmp=tmp_path / "wt",
        forgetting_audit_path=tmp_path / "fa.jsonl",
        probe_hindsight=False,
    )
    rendered = mor.render_report(rep)
    dumped = json.dumps(rep)
    assert marker not in rendered
    assert marker not in dumped
    assert rep["hindsight"]["endpoint"] == "http://127.0.0.1:9077/v1"

    # Simulated HTTP 500 response echoing a private marker must only report http_500, never body text.
    class FakeResp:
        status = 500

        def read(self, n=-1):
            return f"backend error echoing {body_marker}".encode("utf-8")[:n]

    closed_calls: list[bool] = []

    class FakeConn:
        def __init__(self, host, port, timeout=None):
            self.host = host
            self.port = port

        def request(self, method, path):
            assert method == "GET" and path == "/v1/health"

        def getresponse(self):
            return FakeResp()

        def close(self):
            closed_calls.append(True)

    monkeypatch.setattr(mor.http.client, "HTTPConnection", FakeConn)
    hs = mor._inspect_hindsight(tmp_path / "hs", raw_url, probe_http=True)
    assert closed_calls == [True]
    assert hs["status"] == "http_500"
    assert hs["daemon_live"] is False
    assert hs["endpoint"] == "http://127.0.0.1:9077/v1"
    hs_json = json.dumps(hs)
    assert marker not in hs_json
    assert body_marker not in hs_json
