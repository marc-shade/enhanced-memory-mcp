"""Unit and regression tests for Rule-5 deterministic check graduation (`ops/check_graduation.py`)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import check_graduation as cg  # noqa: E402


def _seed_db(db_path: Path) -> None:
    con = sqlite3.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            archived_at TIMESTAMP,
            superseded_by INTEGER,
            tier TEXT DEFAULT 'working'
        )
        """
    )
    con.execute(
        """
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            content TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE distilled_strategies (
            strategy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            signature_key TEXT NOT NULL,
            domain TEXT NOT NULL,
            title TEXT NOT NULL,
            trigger_pattern TEXT NOT NULL,
            strategy_text TEXT NOT NULL,
            anti_pattern TEXT NOT NULL,
            support_count INTEGER NOT NULL,
            recovery_rate REAL NOT NULL,
            confidence REAL NOT NULL,
            active INTEGER NOT NULL DEFAULT 1
        )
        """
    )
    con.execute(
        """
        INSERT INTO distilled_strategies (
            signature_key, domain, title, trigger_pattern, strategy_text,
            anti_pattern, support_count, recovery_rate, confidence, active
        ) VALUES
            ('python_env:python3', 'python_env', 'Bare python3 crashes', 'python3 on 3.9',
             'Use explicit project venv', 'Calling bare python3', 24, 0.30, 0.75, 1),
            ('enhanced_memory_shipping:bare_python3_subproc', 'python_env',
             'Shipping module calls bare python3', 'subprocess bare python3 in package',
             'Use sys.executable in shipping code', 'subprocess.run(["python3", ...])', 14, 0.40, 0.80, 1),
            ('sql:b608_fstring', 'security', 'SQL f-string B608 violation', 'f-string in execute()',
             'Use static parameterized SQL', 'String interpolation in SQL', 8, 0.50, 0.85, 1),
            ('low_support:oneoff', 'ops', 'Single transient glitch', 'timeout',
             'Retry', 'None', 2, 0.90, 0.40, 1)
        """
    )
    con.executemany(
        "INSERT INTO entities (name, entity_type, archived_at, superseded_by, tier) VALUES (?, ?, ?, ?, ?)",
        [
            ("feedback_no_bare_python3_2026_11_01", "auto_memory/feedback", None, None, "working"),
            ("feedback_no_bare_python3_2026_12_15", "auto_memory/feedback", None, None, "working"),
            ("feedback_one_off_note_2026_12_20", "auto_memory/feedback", None, None, "working"),
            ("Process hygiene", "auto_memory/feedback", None, None, "working"),
            ("process-hygiene", "auto_memory/feedback", None, None, "working"),
            # Repeated bullets in ONE session: must NOT count as 2 distinct sessions.
            ("reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:1", "reasoning_lesson/failure", None, None, "working"),
            ("reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:2", "reasoning_lesson/failure", None, None, "working"),
            ("reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:3", "reasoning_lesson/failure", None, None, "working"),
            # Identical failure lessons across TWO distinct sessions: MUST cluster and surface!
            ("reasoning_lesson:aaaa1111:1", "reasoning_lesson/failure", None, None, "working"),
            ("reasoning_lesson:bbbb2222:1", "reasoning_lesson/failure", None, None, "working"),
            # Archived, quarantined, and superseded feedback rows: MUST all be excluded!
            ("archived_repeat_a_2026_01_01", "auto_memory/feedback", "2026-06-01", None, "working"),
            ("archived_repeat_a_2026_02_01", "auto_memory/feedback", "2026-06-01", None, "working"),
            ("quarantined_poison_rule_2026_01_01", "auto_memory/feedback", None, None, "quarantine"),
            ("quarantined_poison_rule_2026_02_01", "auto_memory/feedback", None, None, "quarantine"),
            ("superseded_stale_rule_2026_01_01", "auto_memory/feedback", None, 999, "working"),
            ("superseded_stale_rule_2026_02_01", "auto_memory/feedback", None, 999, "working"),
        ],
    )
    # Seed observations for the session-named failure lessons.
    id_map = {name: eid for eid, name in con.execute("SELECT id, name FROM entities").fetchall()}
    con.executemany(
        "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
        [
            (id_map["reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:1"], "Single session flake on widget alpha"),
            (id_map["reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:2"], "Single session flake on widget alpha"),
            (id_map["reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:3"], "Single session flake on widget alpha"),
            (id_map["reasoning_lesson:aaaa1111:1"], "Socket timeout connecting to qdrant loopback port"),
            (id_map["reasoning_lesson:bbbb2222:1"], "Socket timeout connecting to qdrant loopback port"),
        ],
    )
    con.commit()
    con.close()


def test_scan_ranks_high_repeat_candidates_and_respects_strength_ladder(tmp_path: Path) -> None:
    db_path = tmp_path / "grad.db"
    _seed_db(db_path)

    rep = cg.scan_graduation_candidates(db_path, min_support=5, min_lesson_repeats=2)
    assert rep["ok"] is True
    assert rep["read_only"] is True
    by_sig = {c["signature_key"]: c for c in rep["candidates"]}

    assert "python_env:python3" in by_sig
    assert "sql:b608_fstring" in by_sig
    assert "low_support:oneoff" not in by_sig
    assert by_sig["sql:b608_fstring"]["recommended_strength_level"] == 2
    assert by_sig["python_env:python3"]["recommended_strength_level"] == 3
    assert any(k.startswith("auto_memory/feedback:bare:python3") for k in by_sig)
    assert not any("one:off" in k for k in by_sig)
    assert not any("archived" in k for k in by_sig)
    assert not any("process:hygiene" in k for k in by_sig)
    assert rep["candidates"][0]["signature_key"] == "python_env:python3"


def test_scan_excludes_quarantined_and_superseded_feedback_including_legacy_schema(
    tmp_path: Path,
) -> None:
    """Finding #11: quarantined and superseded rows must never supply repeat support."""
    db_path = tmp_path / "grad_supp.db"
    _seed_db(db_path)
    rep = cg.scan_graduation_candidates(db_path, min_support=5, min_lesson_repeats=2)
    sigs = {c["signature_key"] for c in rep["candidates"]}
    assert not any("quarantined" in s for s in sigs)
    assert not any("superseded" in s for s in sigs)

    # Partial legacy schema (no archived_at column, but has tier and superseded_by).
    legacy_db = tmp_path / "legacy_supp.db"
    con = sqlite3.connect(str(legacy_db))
    con.execute(
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, entity_type TEXT, superseded_by INTEGER, tier TEXT)"
    )
    con.executemany(
        "INSERT INTO entities (name, entity_type, superseded_by, tier) VALUES (?, ?, ?, ?)",
        [
            ("quarantined_legacy_a_2026_01_01", "auto_memory/feedback", None, "quarantine"),
            ("quarantined_legacy_a_2026_02_01", "auto_memory/feedback", None, "quarantine"),
            ("superseded_legacy_b_2026_01_01", "auto_memory/feedback", 42, "working"),
            ("superseded_legacy_b_2026_02_01", "auto_memory/feedback", 42, "working"),
        ],
    )
    con.commit()
    con.close()
    leg_rep = cg.scan_graduation_candidates(legacy_db, min_lesson_repeats=2)
    assert leg_rep["candidates"] == []


def test_scan_clusters_session_named_failure_lessons_across_distinct_sessions_only(
    tmp_path: Path,
) -> None:
    """Finding #12: identical observations across 2 sessions surface; 3 bullets in 1 session do not."""
    db_path = tmp_path / "grad_lessons.db"
    _seed_db(db_path)
    rep = cg.scan_graduation_candidates(db_path, min_support=5, min_lesson_repeats=2)
    by_sig = {c["signature_key"]: c for c in rep["candidates"]}

    # Cross-session `reasoning_lesson:aaaa1111:1` + `reasoning_lesson:bbbb2222:1` MUST surface.
    cross_keys = [k for k in by_sig if k.startswith("reasoning_lesson/failure:") and "socket" in k]
    assert len(cross_keys) == 1
    assert by_sig[cross_keys[0]]["support_count"] == 2

    # Single-session repeated bullets MUST NOT surface.
    assert not any("widget" in k or "01a1be1e" in k for k in by_sig)


def test_register_and_graduate_measure_real_red_green_and_reject_unsupported_or_always_passing(
    tmp_path: Path,
) -> None:
    """Blockers #1 & #2: measure red+green directly on fixed fault fixtures; expose --graduate CLI."""
    db_path = tmp_path / "grad_gate.db"
    _seed_db(db_path)

    # 1. Default CLI scan MUST remain strictly read-only (does not create graduated_checks table).
    rc_scan = cg.main(["--db", str(db_path), "--json"])
    assert rc_scan == 0
    con = sqlite3.connect(str(db_path))
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()
    assert "graduated_checks" not in tables

    # 2. Unsupported lesson (sql:b608_fstring) CANNOT be verified or retired even with an approved check path.
    with pytest.raises(ValueError, match="unsupported signature_key"):
        cg.register_graduated_check(
            db_path,
            signature_key="sql:b608_fstring",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:2"],
            strength_level=2,
            check_path="tests/test_static_hygiene_checks.py",
            status="verified",
            prose_retired=True,
            repo_root=ROOT,
        )

    # 3. Supported exact key paired with a mismatched check path MUST be refused.
    with pytest.raises(ValueError, match="mismatched check_path"):
        cg.register_graduated_check(
            db_path,
            signature_key="enhanced_memory_shipping:bare_python3_subproc",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:2"],
            strength_level=3,
            check_path="ops/verify_feature_map.py",
            status="verified",
            repo_root=ROOT,
        )

    # 4. Always-passing check MUST be caught by the runner's own RED measurement (not caller claims).
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "tests").mkdir(parents=True)
    (fake_repo / "tests" / "test_always_pass.py").write_text(
        "def test_always_green():\n    assert True\n", encoding="utf-8"
    )
    bogus_rules = {
        "always_pass_rule": {
            "check_path": "tests/test_always_pass.py",
            "pytest_node": "test_always_green",
            "fault_key": "bare_python3_subproc",
            "strength_level": 3,
            "exact_signature_keys": frozenset(
                {"enhanced_memory_shipping:bare_python3_subproc"}
            ),
            "fault_filename": "bad.py",
            "fault_content": "import subprocess\nsubprocess.run(['python3', 'x.py'])\n",
            "description": "Always passes",
        }
    }
    with pytest.raises(RuntimeError, match="did NOT fail red"):
        cg.register_graduated_check(
            db_path,
            signature_key="enhanced_memory_shipping:bare_python3_subproc",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:2"],
            strength_level=3,
            check_path="tests/test_always_pass.py",
            status="verified",
            repo_root=fake_repo,
            rules=bogus_rules,
        )

    # 5. Retiring prose before verification MUST be refused.
    with pytest.raises(ValueError, match="prose_retired"):
        cg.register_graduated_check(
            db_path,
            signature_key="enhanced_memory_shipping:bare_python3_subproc",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:2"],
            strength_level=3,
            check_path="tests/test_static_hygiene_checks.py",
            status="proposed",
            prose_retired=True,
            repo_root=ROOT,
        )

    # 6. Explicit production graduation CLI keeps unsupported lesson proposed and refuses --retire-prose.
    assert cg.main(["--db", str(db_path), "--graduate", "sql:b608_fstring", "--retire-prose", "--repo-root", str(ROOT)]) == 1
    assert cg.main(["--db", str(db_path), "--graduate", "sql:b608_fstring", "--repo-root", str(ROOT)]) == 0
    listed_after_prop = {r["signature_key"]: r for r in cg.list_graduated_checks(db_path)}
    assert listed_after_prop["sql:b608_fstring"]["status"] == "proposed"
    assert listed_after_prop["sql:b608_fstring"]["prose_retired"] is False

    # 7. Explicit production graduation CLI graduates supported exact key via real measured red + green.
    rc_grad = cg.main(
        [
            "--db",
            str(db_path),
            "--graduate",
            "enhanced_memory_shipping:bare_python3_subproc",
            "--retire-prose",
            "--repo-root",
            str(ROOT),
        ]
    )
    assert rc_grad == 0
    listed = {r["signature_key"]: r for r in cg.list_graduated_checks(db_path)}
    rec = listed["enhanced_memory_shipping:bare_python3_subproc"]
    assert rec["status"] == "verified"
    assert rec["prose_retired"] is True
    proof_obj = cg.json.loads(rec["falsification_proof"])
    assert proof_obj["measured_by_runner"] is True
    assert proof_obj["red_exit_code"] != 0
    assert proof_obj["fault_detected_on_red"] is True
    assert proof_obj["green_exit_code"] == 0

    after_scan = cg.scan_graduation_candidates(db_path, min_support=5)
    remaining = {c["signature_key"] for c in after_scan["candidates"]}
    assert "enhanced_memory_shipping:bare_python3_subproc" not in remaining
    assert "python_env:python3" in remaining
    assert "sql:b608_fstring" in remaining
    assert after_scan["distilled_strategies_already_verified"] == 1


def test_exact_signature_key_matching_rejects_agent_commands_and_lookalike_keys(
    tmp_path: Path,
) -> None:
    """Blocker #1: rules match only exact shipping-package keys; agent-shell and lookalike keys stay proposed."""
    db_path = tmp_path / "grad_exact.db"
    _seed_db(db_path)

    live_agent_keys = (
        "python_env:python3",
        "python_env:python3 -b",
        "python_env:python3 -i",
        "python_env:python3.13",
        "python_env:python3.13 -i",
        "python_env:python3.15",
    )
    lookalike_keys = (
        "sql:syntax_error_near",
        "bash:syntax error near unexpected token",
        "llm:invalid_json_reply",
        "api:json_parse_model_output",
        "subprocess:shell_quoting",
    )
    all_rejected = live_agent_keys + lookalike_keys

    con = sqlite3.connect(str(db_path))
    for key in all_rejected:
        if key == "python_env:python3":
            continue
        con.execute(
            """
            INSERT INTO distilled_strategies (
                signature_key, domain, title, trigger_pattern, strategy_text,
                anti_pattern, support_count, recovery_rate, confidence, active
            ) VALUES (?, 'ops', 'Unrelated agent/runtime failure', 'shell', 'fix', 'anti', 10, 0.5, 0.8, 1)
            """,
            (key,),
        )
    con.commit()
    con.close()

    for key in all_rejected:
        assert cg.match_graduation_rule(key) is None, f"key {key!r} must not match any shipping-code rule"
        assert (
            cg.main(
                ["--db", str(db_path), "--graduate", key, "--retire-prose", "--repo-root", str(ROOT)]
            )
            == 1
        )
        assert (
            cg.main(["--db", str(db_path), "--graduate", key, "--repo-root", str(ROOT)]) == 0
        )

    listed = {r["signature_key"]: r for r in cg.list_graduated_checks(db_path)}
    for key in all_rejected:
        assert listed[key]["status"] == "proposed"
        assert listed[key]["prose_retired"] is False

    # Confirm an exact shipping-package key still matches and graduates cleanly.
    assert (
        cg.match_graduation_rule("enhanced_memory_shipping:bare_python3_subproc")
        == "bare_python3_subproc"
    )
