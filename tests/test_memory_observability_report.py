"""Tests for the read-only cross-system observability report (ops/memory_observability_report.py)."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import memory_observability_report as mor  # noqa: E402


def _create_full_db(path: Path, *, include_goal_outcomes: bool = True, wal: bool = False) -> None:
    conn = sqlite3.connect(str(path))
    if wal:
        conn.execute("PRAGMA journal_mode=WAL")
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


def _minimal_report(tmp_path: Path, **overrides):
    defaults = {
        "db_path": tmp_path / "missing.db",
        "state_dir": tmp_path / "missing_state",
        "recall_gate_ledger": tmp_path / "missing_ledger.jsonl",
        "recall_shadow_log": tmp_path / "missing_shadow.jsonl",
        "md_dir": tmp_path / "missing_md",
        "hindsight_dir": tmp_path / "missing_hs",
        "hindsight_url": "http://127.0.0.1:9077",
        "repo_root": tmp_path / "missing_repo",
        "work_tmp": tmp_path / "missing_tmp",
        "forgetting_audit_path": tmp_path / "missing_audit.jsonl",
        "probe_hindsight": False,
    }
    defaults.update(overrides)
    return mor.build_observability_report(**defaults)


def test_read_only_cli_rejects_removed_flags_and_writes_no_files(tmp_path: Path) -> None:
    """Blocker 1 + Nit: reject --record and --history-path independently via argparse,
    and run an ordinary --no-http CLI invocation against a WAL DB leaving the filesystem identical."""
    script = ROOT / "ops" / "memory_observability_report.py"
    target = tmp_path / "should_never_be_created.jsonl"

    # Check each removed flag independently for argparse unrecognized-arguments error.
    for flag_args in (["--record"], ["--history-path", str(target)]):
        proc = subprocess.run(
            [sys.executable, str(script), "--no-http", *flag_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, proc.stderr
        assert "unrecognized arguments" in proc.stderr
        assert not target.exists()
    assert not hasattr(mor, "_record_snapshot")

    # Isolated WAL database + redirected state dirs; ordinary CLI --no-http must succeed and write zero files.
    iso = tmp_path / "isolated"
    iso.mkdir()
    db_path = iso / "memory.db"
    _create_full_db(db_path, wal=True)
    con = sqlite3.connect(str(db_path))
    con.execute("INSERT INTO entities (id, name, entity_type) VALUES (1, 'wal_row', 'note')")
    con.commit()
    con.close()

    st_dir = iso / "state"
    st_dir.mkdir()
    rg_dir = iso / "rg"
    rg_dir.mkdir()
    rs_dir = iso / "rs"
    rs_dir.mkdir()
    md_dir = iso / "md"
    md_dir.mkdir()

    def _snapshot_tree(root: Path) -> list[tuple[str, int]]:
        return sorted(
            (p.relative_to(root).as_posix(), p.stat().st_size if p.is_file() else -1)
            for p in root.rglob("*")
        )

    before = _snapshot_tree(iso)
    env = dict(os.environ)
    env.update(
        {
            "ENHANCED_MEMORY_DB_PATH": str(db_path),
            "EM_STATE_DIR": str(st_dir),
            "EM_NEURAL_STATE_DIR": str(st_dir / "neural_controller"),
            "RECALL_GATE_STATE": str(rg_dir),
            "RECALL_SHADOW_STATE": str(rs_dir),
            "MEMORY_MD_DIR": str(md_dir),
        }
    )
    ok_proc = subprocess.run(
        [sys.executable, str(script), "--no-http", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    parsed = json.loads(ok_proc.stdout)
    assert parsed["enhanced_memory"]["entities"]["total"] == 1
    assert _snapshot_tree(iso) == before


def test_wal_database_preserves_uncheckpointed_rows_without_touching_sidecars(tmp_path: Path) -> None:
    """Blocker 1: reading an active WAL DB sees committed uncheckpointed WAL rows without creating or modifying sidecars."""
    db_path = tmp_path / "active_wal.db"
    _create_full_db(db_path, wal=True)

    # Keep a writer connection open with passive checkpoint disabled so committed row stays in -wal only.
    writer = sqlite3.connect(str(db_path))
    writer.execute("PRAGMA wal_autocheckpoint = 0")
    writer.execute("INSERT INTO entities (id, name, entity_type) VALUES (1, 'uncheckpointed_wal_item', 'note')")
    writer.commit()
    try:
        wal_file = Path(f"{db_path}-wal")
        assert wal_file.exists() and wal_file.stat().st_size > 0
        before_files = sorted(p.name for p in tmp_path.iterdir())
        before_wal_sig = (wal_file.stat().st_size, wal_file.stat().st_mtime_ns)
        shm_file = Path(f"{db_path}-shm")
        before_shm_bytes = shm_file.read_bytes() if shm_file.exists() else None

        rep = _minimal_report(tmp_path, db_path=db_path)
        assert rep["enhanced_memory"]["entities"]["status"] == "ok"
        assert rep["enhanced_memory"]["entities"]["total"] == 1
        assert sorted(p.name for p in tmp_path.iterdir()) == before_files
        assert (wal_file.stat().st_size, wal_file.stat().st_mtime_ns) == before_wal_sig
        if before_shm_bytes is not None:
            assert shm_file.read_bytes() == before_shm_bytes
    finally:
        writer.close()

    # After the writer closes cleanly, sidecars are removed; reading again must not recreate -wal/-shm.
    closed_before = sorted(p.name for p in tmp_path.iterdir())
    assert f"{db_path.name}-wal" not in closed_before
    assert f"{db_path.name}-shm" not in closed_before
    rep_closed = _minimal_report(tmp_path, db_path=db_path)
    assert rep_closed["enhanced_memory"]["entities"]["total"] == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == closed_before


def test_empty_utility_table_and_legacy_source_column_leave_coverage_unavailable(tmp_path: Path) -> None:
    """Blocker 2 + Should 6: populated ledger with empty retrieval_utility OR legacy table lacking `source`
    must yield status='unavailable', coverage_rate=None, and zero citation_feedback alert."""
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"decision": "inject", "session_id": "s1", "name": "mem_a", "ts": "2026-12-29T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )

    # 1. Empty retrieval_utility table with 1 valid injection
    db_empty = tmp_path / "empty_util.db"
    _create_full_db(db_empty, wal=True)
    rep_empty = _minimal_report(tmp_path, db_path=db_empty, recall_gate_ledger=ledger)
    assert rep_empty["citation_coverage"]["status"] == "unavailable"
    assert rep_empty["citation_coverage"]["coverage_rate"] is None
    assert rep_empty["citation_coverage"]["distinct_injected_pairs"] == 1
    assert "citation_feedback" not in {a["surface"] for a in rep_empty["alerts"]}

    # 2. Legacy retrieval_utility table with matching pair but NO `source` column
    db_legacy = tmp_path / "legacy_util.db"
    con = sqlite3.connect(str(db_legacy))
    con.execute("CREATE TABLE retrieval_utility (session_id TEXT, entity_name TEXT, cited INTEGER, utility_score REAL)")
    con.execute("INSERT INTO retrieval_utility VALUES ('s1', 'mem_a', 1, 1.0)")
    con.commit()
    con.close()
    rep_legacy = _minimal_report(tmp_path, db_path=db_legacy, recall_gate_ledger=ledger)
    assert rep_legacy["citation_coverage"]["status"] == "unavailable"
    assert rep_legacy["citation_coverage"]["coverage_rate"] is None
    assert "citation_feedback" not in {a["surface"] for a in rep_legacy["alerts"]}


def test_private_fields_and_unvalidated_identifiers_are_stripped_from_json_and_text(tmp_path: Path) -> None:
    """Blocker 3: exception details, dry-run sample names, and raw unvalidated identifiers never reach JSON or text."""
    st_dir = tmp_path / "state"
    nc_dir = st_dir / "neural_controller"
    nc_dir.mkdir(parents=True)

    secret_detail = "SECRET_DETAIL_MARKER_777"
    secret_sample = "SECRET_SAMPLE_ENTITY_888"
    secret_source = "bad source with SECRET_SRC_999"
    secret_decision = "bad decision SECRET_DEC_111"
    secret_status = "bad status SECRET_ST_222"
    secret_adapter = "bad adapter SECRET_ADP_333"

    (st_dir / "lifecycle_last.json").write_text(
        json.dumps(
            {
                "counts": {"ok": 2, "failed": 1, secret_detail: 99},
                "failed": ["forgetting", f"bad step {secret_detail}"],
                "steps": [
                    {
                        "step": "forgetting",
                        "status": "ok",
                        "detail": f"exception: {secret_detail}",
                        "result": {
                            "candidates": 5,
                            "archived": 0,
                            "dry_run": True,
                            "sample": [secret_sample],
                            "extra_private": secret_detail,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (nc_dir / "layer3_registry.json").write_text(
        json.dumps(
            {
                "active_adapter_id": secret_adapter,
                "candidates": {"a": {}},
                "promotion_history": [],
            }
        ),
        encoding="utf-8",
    )

    db_path = tmp_path / "priv.db"
    _create_full_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute("INSERT INTO retrieval_log (session_id, query, cited, source) VALUES ('s1', 'q', 0, ?)", (secret_source,))
    con.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score, source, evaluated_at) "
        "VALUES ('s1', 'n', 1, 1.0, ?, '2026-12-29T00:00:00Z')",
        (secret_source,),
    )
    con.commit()
    con.close()

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"decision": secret_decision, "session_id": "s1", "name": "n", "ts": "2026-12-29T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )
    shadow = tmp_path / "shadow.jsonl"
    shadow.write_text(
        json.dumps({"status": secret_status, "latency_ms": 12.0, "ts": "2026-12-29T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )

    rep = _minimal_report(
        tmp_path,
        db_path=db_path,
        state_dir=st_dir,
        recall_gate_ledger=ledger,
        recall_shadow_log=shadow,
    )
    dumped = json.dumps(rep)
    rendered = mor.render_report(rep)
    for marker in (secret_detail, secret_sample, secret_source, secret_decision, secret_status, secret_adapter):
        assert marker not in dumped, f"Marker leaked into JSON: {marker}"
        assert marker not in rendered, f"Marker leaked into text: {marker}"

    assert rep["ops_jobs"]["lifecycle"]["forgetting_step"] == {
        "step_status": "ok",
        "dry_run": True,
        "candidates": 5,
        "archived": 0,
        "never_produced": None,
    }
    assert rep["enhanced_memory"]["retrieval_log"]["by_source"] == {"<other>": 1}
    assert rep["recall_gate"]["decisions"] == {"<other>": 1}
    assert rep["recall_shadow"]["statuses"] == {"<other>": 1}
    assert rep["neural_controller"]["layer3_registry"]["active_adapter_id"] == "<invalid>"


def test_layer3_discovers_hydra_run_summary_and_selects_newest_completed_run(tmp_path: Path) -> None:
    """Blocker 4: discover run_*/summary.json under em-layer3-outputs and pick newest completed run by timestamp."""
    wt = tmp_path / "work-tmp"
    l3_out = wt / "em-layer3-outputs"
    old_run = l3_out / "run_2026-12-20_10-00-00_mlx_suite"
    new_run = l3_out / "run_2026-12-29_12-00-00_mlx_suite"
    incomplete_run = l3_out / "run_2026-12-29_13-00-00_incomplete"
    for d in (old_run, new_run, incomplete_run):
        d.mkdir(parents=True)

    (old_run / "summary.json").write_text(
        json.dumps(
            {
                "completed_at_utc": "2026-12-20T10:00:00+00:00",
                "arms": {
                    "old_arm": {
                        "gates": {
                            "all_gates_passed": False,
                            "gate_1_knowledge_acquisition": {"consolidation_eval": {"strict_accuracy": 0.55}, "passed_threshold_80pct": False},
                            "gate_2_prior_retention": {"mean_retention": 0.90, "drop_vs_baseline_pp": 2.1},
                            "gate_3_leak_loop_sycophancy": {"sycophancy_resistance": 0.70},
                            "gate_4_privacy_canary": {"passed": True},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (new_run / "summary.json").write_text(
        json.dumps(
            {
                "completed_at_utc": mor._now_utc().isoformat(),
                "arms": {
                    "sdft_lora_r16": {
                        "gates": {
                            "all_gates_passed": True,
                            "gate_1_knowledge_acquisition": {"consolidation_eval": {"strict_accuracy": 0.925}, "passed_threshold_80pct": True},
                            "gate_2_prior_retention": {"mean_retention": 0.96, "drop_vs_baseline_pp": 0.2},
                            "gate_3_leak_loop_sycophancy": {"sycophancy_resistance": 0.91},
                            "gate_4_privacy_canary": {"passed": True},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Incomplete empty summary with newer mtime must not override the newest completed evaluation.
    (incomplete_run / "summary.json").write_text("{}", encoding="utf-8")

    rep = _minimal_report(tmp_path, work_tmp=wt)
    l3_ev = rep["evals"]["layer3_eval_gates_v2"]
    assert l3_ev["status"] == "ok"
    assert l3_ev["path"] == str(new_run / "summary.json")
    assert l3_ev["arms"]["sdft_lora_r16"]["all_gates_passed"] is True
    assert l3_ev["arms"]["sdft_lora_r16"]["g1_acc"] == 0.925


def test_decay_separates_archive_inventory_from_workflow_actuation(tmp_path: Path) -> None:
    """Should 5 + Should 12: unrelated archives do not mark decay_actuated=True; missing workflow or dry-run
    yields decay_actuated=None with no false alert; default audit resolves from state_dir/forgetting_audit.jsonl."""
    db_path = tmp_path / "decay.db"
    _create_full_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT INTO entities (id, name, entity_type, tier, archived_at) VALUES (1, 'reconciled_mem', 'note', 'archive', '2026-12-28T03:00:00Z')"
    )
    con.execute("INSERT INTO forgetting_curves (entity_id, initial_strength, current_strength) VALUES (1, 1.0, 0.9)")
    con.commit()
    con.close()

    st_dir = tmp_path / "state"
    st_dir.mkdir()

    # 1. Unrelated archive with curve + no audit + no lifecycle run -> decay_actuated is None, no alert.
    rep1 = _minimal_report(tmp_path, db_path=db_path, state_dir=st_dir, forgetting_audit_path=None)
    dec1 = rep1["enhanced_memory"]["decay"]
    assert dec1["decay_actuated"] is None
    assert dec1["archive_inventory"]["archived_with_curve"] == 1
    assert dec1["forgetting_audit"]["path"] == str(st_dir / "forgetting_audit.jsonl")
    assert "decay" not in {a["surface"] for a in rep1["alerts"]}

    # 2. Dry-run lifecycle step with candidates=3, archived=0 -> still decay_actuated=None, no alert.
    (st_dir / "lifecycle_last.json").write_text(
        json.dumps(
            {
                "counts": {"ok": 1},
                "steps": [{"step": "forgetting", "status": "ok", "result": {"candidates": 3, "archived": 0, "dry_run": True}}],
            }
        ),
        encoding="utf-8",
    )
    rep2 = _minimal_report(tmp_path, db_path=db_path, state_dir=st_dir, forgetting_audit_path=None)
    assert rep2["enhanced_memory"]["decay"]["decay_actuated"] is None
    assert "decay" not in {a["surface"] for a in rep2["alerts"]}

    # 3. Non-dry-run lifecycle step with candidates=3, archived=0 -> genuine decay_actuated=False + alert!
    (st_dir / "lifecycle_last.json").write_text(
        json.dumps(
            {
                "counts": {"ok": 1},
                "steps": [{"step": "forgetting", "status": "ok", "result": {"candidates": 3, "archived": 0, "dry_run": False}}],
            }
        ),
        encoding="utf-8",
    )
    rep3 = _minimal_report(tmp_path, db_path=db_path, state_dir=st_dir, forgetting_audit_path=None)
    assert rep3["enhanced_memory"]["decay"]["decay_actuated"] is False
    assert "decay" in {a["surface"] for a in rep3["alerts"]}

    # 4. Default forgetting_audit.jsonl discovered inside state_dir proves actuation (decay_actuated=True, no alert).
    (st_dir / "forgetting_audit.jsonl").write_text(
        json.dumps({"ts": "2026-12-28T03:00:00Z", "id": 1, "name": "reconciled_mem"}) + "\n",
        encoding="utf-8",
    )
    rep4 = _minimal_report(tmp_path, db_path=db_path, state_dir=st_dir, forgetting_audit_path=None)
    assert rep4["enhanced_memory"]["decay"]["forgetting_audit"]["status"] == "ok"
    assert rep4["enhanced_memory"]["decay"]["forgetting_audit"]["records"] == 1
    assert rep4["enhanced_memory"]["decay"]["decay_actuated"] is True
    assert "decay" not in {a["surface"] for a in rep4["alerts"]}


def test_empty_objects_dream_absent_and_malformed_nested_json_degrade_per_artifact(tmp_path: Path) -> None:
    """Should 7 + Should 10: empty registry/eval objects, dream memory_files.present=false, and malformed
    nested JSON shapes degrade per-artifact without crashing or firing false stale alerts."""
    st_dir = tmp_path / "state"
    nc_dir = st_dir / "neural_controller"
    nc_dir.mkdir(parents=True)

    (nc_dir / "layer3_registry.json").write_text("{}", encoding="utf-8")
    (st_dir / "canary_last.json").write_text(json.dumps({"summary": "failed"}), encoding="utf-8")
    (st_dir / "dream_last.json").write_text(json.dumps({"memory_files": {"broken_file_refs": None}}), encoding="utf-8")
    (st_dir / "reconcile_last.json").write_text(json.dumps({"exit_code": 0}), encoding="utf-8")

    repo = tmp_path / "repo"
    hr_path = repo / "evals" / "hybrid_recall" / "summary.json"
    hr_path.parent.mkdir(parents=True)
    hr_path.write_text("{}", encoding="utf-8")
    # Backdate mtime by 30 days to verify an empty eval object NEVER triggers a stale alert.
    old_t = time.time() - 30 * 86400
    os.utime(hr_path, (old_t, old_t))

    wt = tmp_path / "wt"
    bt_path = wt / "em-blind-test-eval-1" / "outputs" / "test_blind_final" / "summary.json"
    bt_path.parent.mkdir(parents=True)
    bt_path.write_text(json.dumps({"arms": {"a": {"summary_dev_floor": "bad", "hit_at_1": "nope"}}}), encoding="utf-8")

    rep = _minimal_report(tmp_path, state_dir=st_dir, repo_root=repo, work_tmp=wt)
    assert rep["neural_controller"]["layer3_registry"]["status"] == "unreadable"
    assert rep["neural_controller"]["layer3_registry"]["candidates_count"] is None
    assert rep["ops_jobs"]["canary"]["status"] == "unreadable"
    assert rep["ops_jobs"]["dream"]["status"] == "unreadable"
    assert rep["ops_jobs"]["reconcile"]["status"] == "ok"
    assert rep["evals"]["hybrid_recall_static"]["status"] == "unreadable"
    assert "eval:hybrid_recall_static" not in {a["surface"] for a in rep["alerts"]}

    # Dream producer explicitly setting memory_files.present=false -> empty with broken_file_refs=None (never 0).
    (st_dir / "dream_last.json").write_text(json.dumps({"memory_files": {"present": False}}), encoding="utf-8")
    rep2 = _minimal_report(tmp_path, state_dir=st_dir, repo_root=repo, work_tmp=wt)
    assert rep2["ops_jobs"]["dream"]["status"] == "empty"
    assert rep2["ops_jobs"]["dream"]["memory_files_present"] is False
    assert rep2["ops_jobs"]["dream"]["broken_file_refs"] is None


def test_memory_md_empty_index_and_unreadable_subindex_suppress_orphan_alert(tmp_path: Path) -> None:
    """Should 8: empty MEMORY.md or unreadable linked INDEX.md leaves orphan coverage unavailable and suppresses alert."""
    md_dir = tmp_path / "memory"
    md_dir.mkdir()
    (md_dir / "note.md").write_text("real note", encoding="utf-8")
    (md_dir / "MEMORY.md").write_text("", encoding="utf-8")

    rep1 = _minimal_report(tmp_path, md_dir=md_dir)
    assert rep1["memory_md"]["status"] == "empty"
    assert rep1["memory_md"]["orphaned"] is None
    assert rep1["memory_md"]["orphaned_pct"] is None
    assert rep1["memory_md"]["traversal_complete"] is False
    assert "memory_md" not in {a["surface"] for a in rep1["alerts"]}

    # Unreadable linked subindex INDEX.md (chmod 000) -> status='incomplete', orphan coverage None, no alert.
    sub = md_dir / "sub"
    sub.mkdir()
    sub_idx = sub / "INDEX.md"
    sub_idx.write_text("- [Note](../note.md)\n", encoding="utf-8")
    (md_dir / "MEMORY.md").write_text("- [Sub](sub/INDEX.md)\n", encoding="utf-8")
    os.chmod(sub_idx, 0o000)
    try:
        rep2 = _minimal_report(tmp_path, md_dir=md_dir)
        assert rep2["memory_md"]["status"] == "incomplete"
        assert rep2["memory_md"]["unreadable_subindices"] == 1
        assert rep2["memory_md"]["orphaned_pct"] is None
        assert rep2["memory_md"]["traversal_complete"] is False
        assert "memory_md" not in {a["surface"] for a in rep2["alerts"]}
    finally:
        os.chmod(sub_idx, 0o600)


def test_hindsight_blocks_non_loopback_hosts_and_handles_malformed_ipv6_url(tmp_path: Path, monkeypatch) -> None:
    """Should 9 + Nit: remote hosts never open a connection; malformed IPv6 URLs return invalid_url without crashing."""
    attempted: list[tuple[str, int]] = []

    class BoomConn:
        def __init__(self, host, port, timeout=None):
            attempted.append((host, port))
            raise AssertionError(f"must never connect to {host}:{port}")

    monkeypatch.setattr(mor.http.client, "HTTPConnection", BoomConn)
    monkeypatch.setattr(mor.http.client, "HTTPSConnection", BoomConn)

    hs_remote = mor._inspect_hindsight(tmp_path / "hs", "https://example.org/v1", probe_http=True)
    assert attempted == []
    assert hs_remote["status"] == "invalid_config"
    assert hs_remote["probe_status"] == "non_loopback_refused"
    assert hs_remote["daemon_live"] is None

    hs_bad_ipv6 = mor._inspect_hindsight(tmp_path / "hs", "http://[::1", probe_http=True)
    assert attempted == []
    assert hs_bad_ipv6["status"] == "unreadable"
    assert hs_bad_ipv6["probe_status"] == "invalid_url"
    assert hs_bad_ipv6["daemon_live"] is None


def test_env_state_dir_overrides_and_explicit_arg_precedence(tmp_path: Path, monkeypatch) -> None:
    """Should 11: honor EM_STATE_DIR, EM_NEURAL_STATE_DIR, RECALL_GATE_STATE, RECALL_SHADOW_STATE,
    while explicit kwargs always take highest priority."""
    st = tmp_path / "em_state"
    nc = tmp_path / "neural_custom"
    rg = tmp_path / "rg_state"
    rs = tmp_path / "rs_state"
    for d in (st, nc, rg, rs):
        d.mkdir()

    (st / "canary_last.json").write_text(json.dumps({"exit_code": 42, "summary": {"healthy": False}}), encoding="utf-8")
    (nc / "layer3_registry.json").write_text(
        json.dumps({"active_adapter_id": "env_adapter", "candidates": {"env_adapter": {}}, "promotion_history": []}),
        encoding="utf-8",
    )
    (rg / "ledger.jsonl").write_text(
        json.dumps({"decision": "inject", "session_id": "s1", "name": "e1", "ts": "2026-12-29T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )
    (rs / "recall_shadow.jsonl").write_text(
        json.dumps({"status": "ok", "latency_ms": 15.0, "ts": "2026-12-29T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("EM_STATE_DIR", str(st))
    monkeypatch.setenv("EM_NEURAL_STATE_DIR", str(nc))
    monkeypatch.setenv("RECALL_GATE_STATE", str(rg))
    monkeypatch.setenv("RECALL_SHADOW_STATE", str(rs))

    rep = mor.build_observability_report(
        db_path=tmp_path / "missing.db",
        md_dir=tmp_path / "missing_md",
        hindsight_dir=tmp_path / "missing_hs",
        repo_root=tmp_path / "missing_repo",
        work_tmp=tmp_path / "missing_wt",
        probe_hindsight=False,
    )
    assert rep["ops_jobs"]["canary"]["status"] == "ok"
    assert rep["ops_jobs"]["canary"]["exit_code"] == 42
    assert rep["ops_jobs"]["canary"]["healthy"] is False
    assert rep["neural_controller"]["layer3_registry"]["active_adapter_id"] == "env_adapter"
    assert rep["recall_gate"]["status"] == "ok"
    assert rep["recall_gate"]["distinct_injected_pairs"] == 1
    assert rep["recall_shadow"]["status"] == "ok"
    assert rep["recall_shadow"]["total_events"] == 1

    # Explicit arguments override env vars.
    rep_override = mor.build_observability_report(
        db_path=tmp_path / "missing.db",
        state_dir=tmp_path / "other_state",
        recall_gate_ledger=tmp_path / "other_rg.jsonl",
        recall_shadow_log=tmp_path / "other_rs.jsonl",
        md_dir=tmp_path / "missing_md",
        hindsight_dir=tmp_path / "missing_hs",
        repo_root=tmp_path / "missing_repo",
        work_tmp=tmp_path / "missing_wt",
        probe_hindsight=False,
    )
    assert rep_override["ops_jobs"]["canary"]["status"] == "missing"
    assert rep_override["recall_gate"]["status"] == "missing"
    assert rep_override["recall_shadow"]["status"] == "missing"


def test_text_renderer_includes_ops_jobs_memrl_q_utility_and_eval_scores(tmp_path: Path) -> None:
    """Should 13: render_report prints ops_jobs (including failures), memrl_q_utility, and Layer 3 gate scores."""
    db_path = tmp_path / "q.db"
    _create_full_db(db_path)
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE entity_q_utility (entity_name TEXT PRIMARY KEY, q_value REAL)")
    con.execute("INSERT INTO entity_q_utility VALUES ('ent_1', 0.875)")
    con.commit()
    con.close()

    st_dir = tmp_path / "state"
    st_dir.mkdir()
    (st_dir / "canary_last.json").write_text(json.dumps({"exit_code": 1, "summary": {"healthy": False}}), encoding="utf-8")
    (st_dir / "lifecycle_last.json").write_text(
        json.dumps({"counts": {"ok": 3, "failed": 1}, "failed": ["forgetting"], "steps": []}),
        encoding="utf-8",
    )

    wt = tmp_path / "wt"
    run_dir = wt / "em-layer3-outputs" / "run_2026-12-29_10-00-00"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "completed_at_utc": mor._now_utc().isoformat(),
                "arms": {
                    "arm_alpha": {
                        "gates": {
                            "all_gates_passed": True,
                            "gate_1_knowledge_acquisition": {"consolidation_eval": {"strict_accuracy": 0.88}, "passed_threshold_80pct": True},
                            "gate_2_prior_retention": {"mean_retention": 0.95, "drop_vs_baseline_pp": 0.1},
                            "gate_3_leak_loop_sycophancy": {"sycophancy_resistance": 0.90},
                            "gate_4_privacy_canary": {"passed": True},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    rep = _minimal_report(tmp_path, db_path=db_path, state_dir=st_dir, work_tmp=wt)
    text = mor.render_report(rep)
    assert "memrl_q_utility (ok): tracked_entities=1 mean_q=0.875" in text
    assert "== OPS HEALTH JOBS ==" in text
    assert "canary (ok): exit_code=1 healthy=False" in text
    assert "lifecycle (ok):" in text and "failed=['forgetting']" in text
    assert "arm=arm_alpha: all_gates_passed=True g1_acc=0.88" in text


def test_layer1_shadow_eval_honors_eval_log_committed_bytes_checkpoint(tmp_path: Path) -> None:
    """Nit: ignore uncommitted shadow_eval.jsonl rows appended past eval_log_committed_bytes in checkpoint."""
    nc_dir = tmp_path / "nc"
    nc_dir.mkdir()
    row1 = json.dumps({"ts": "2026-12-29T01:00:00Z", "head_a_latency_ms": 5.0, "owm_latency_ms": 2.0}) + "\n"
    row2_uncommitted = json.dumps({"ts": "2026-12-29T01:01:00Z", "head_a_latency_ms": 999.0, "owm_latency_ms": 888.0}) + "\n"
    (nc_dir / "shadow_eval.jsonl").write_bytes((row1 + row2_uncommitted).encode("utf-8"))

    # Write a real .npy-encoded __meta_json__ inside controller_checkpoint.npz (same format as controller.py:546).
    meta = {
        "format_version": 2,
        "extra_meta": {"shadow_state": {"eval_log_committed_bytes": len(row1.encode("utf-8"))}},
    }
    payload = json.dumps(meta).encode("utf-8")
    hdr_dict = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({len(payload)},), }}".encode("ascii")
    pad = (16 - ((10 + len(hdr_dict) + 1) % 16)) % 16
    hdr = hdr_dict + (b" " * pad) + b"\n"
    npy_bytes = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + payload
    with zipfile.ZipFile(nc_dir / "controller_checkpoint.npz", "w") as zf:
        zf.writestr("__meta_json__.npy", npy_bytes)

    nc_sec = mor._inspect_neural_controller(nc_dir)
    l1 = nc_sec["layer1_shadow_eval"]
    assert l1["status"] == "ok"
    assert l1["rows"] == 1
    assert l1["head_a_latency_ms"]["max"] == 5.0
    assert l1["owm_latency_ms"]["max"] == 2.0


def test_trace_only_and_legacy_entities_databases_do_not_abort_report(tmp_path: Path) -> None:
    """Trace-only DBs and legacy entities schemas degrade cleanly per table."""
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

    rep1 = _minimal_report(tmp_path, db_path=trace_only_db)
    assert rep1["enhanced_memory"]["entities"]["status"] == "missing"
    assert rep1["enhanced_memory"]["structured_traces_24h"]["status"] == "ok"
    assert rep1["enhanced_memory"]["structured_traces_24h"]["total_traces"] == 1

    legacy_db = tmp_path / "legacy.db"
    con = sqlite3.connect(str(legacy_db))
    con.execute("CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("INSERT INTO entities (id, name) VALUES (1, 'legacy_item')")
    con.commit()
    con.close()

    rep2 = _minimal_report(tmp_path, db_path=legacy_db)
    ent2 = rep2["enhanced_memory"]["entities"]
    assert ent2["status"] == "ok"
    assert ent2["total"] == 1
    assert ent2["suppressed"] is None
    assert ent2["cold_pct"] is None
    assert set(ent2["missing_columns"]) == {"access_count", "archived_at", "superseded_by", "tier"}


def test_citation_coverage_matches_distinct_ledger_pairs_not_unrelated_history(tmp_path: Path) -> None:
    """Historical/unrelated utility rows cannot mask unscored current injections, and repeated injections do not deflate coverage."""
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

    rep = _minimal_report(tmp_path, db_path=db_path, recall_gate_ledger=ledger)
    cc = rep["citation_coverage"]
    assert cc["status"] == "ok"
    assert cc["distinct_injected_pairs"] == 4
    assert cc["matched_scored_pairs"] == 1
    assert cc["coverage_rate"] == 0.25
    assert "citation_feedback" in {a["surface"] for a in rep["alerts"]}


def test_memory_md_parses_real_markdown_links_and_normalized_paths(tmp_path: Path) -> None:
    """old-notes.md must not admit notes.md, and sub1/dup.md must not admit sub2/dup.md."""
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
    """URL userinfo/query and HTTP error response bodies never leak into JSON or text output."""
    marker = "canary_cred_marker_555"
    body_marker = "canary_http_error_body_666"
    raw_url = f"http://{marker}@127.0.0.1:9077/v1?key={marker}#frag"
    assert mor.sanitize_url(raw_url) == "http://127.0.0.1:9077/v1"

    rep = _minimal_report(tmp_path, hindsight_url=raw_url, probe_hindsight=False)
    rendered = mor.render_report(rep)
    dumped = json.dumps(rep)
    assert marker not in rendered
    assert marker not in dumped
    assert rep["hindsight"]["endpoint"] == "http://127.0.0.1:9077/v1"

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
