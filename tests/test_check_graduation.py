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


def test_register_graduated_check_requires_approved_check_and_measured_red_green_proof(
    tmp_path: Path,
) -> None:
    """Finding #4: reject prose-only proof, arbitrary/unrelated files, and always-passing checks."""
    db_path = tmp_path / "grad_gate.db"
    _seed_db(db_path)
    arbitrary_comment_file = tmp_path / "comment_only.py"
    arbitrary_comment_file.write_text("# comment only\n", encoding="utf-8")

    # 1. Plain 12+ char prose string WITHOUT structured measured_proof MUST be refused.
    with pytest.raises(ValueError, match="measured_proof"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path="tests/test_static_hygiene_checks.py",
            falsification_proof="abcdefghijkl",
            status="verified",
            repo_root=ROOT,
        )

    # 2. Arbitrary file outside repo_root or not in APPROVED_CHECKS MUST be refused.
    with pytest.raises(ValueError, match="outside repo_root|unapproved"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path=str(arbitrary_comment_file),
            measured_proof={
                "fault_injected": "Injected bare python3 call",
                "red_exit_code": 1,
                "green_exit_code": 0,
            },
            status="verified",
            repo_root=ROOT,
        )

    # 3. Unapproved checked-in file (not a deterministic check) MUST be refused.
    with pytest.raises(ValueError, match="unapproved"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path="ops/check_graduation.py",
            measured_proof={
                "fault_injected": "Injected bare python3 call",
                "red_exit_code": 1,
                "green_exit_code": 0,
            },
            status="verified",
            repo_root=ROOT,
        )

    # 4. Always-passing check (red_exit_code == 0) MUST be refused.
    with pytest.raises(ValueError, match="red_exit_code"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path="tests/test_static_hygiene_checks.py",
            measured_proof={
                "fault_injected": "Check passed even when fault was injected",
                "red_exit_code": 0,
                "green_exit_code": 0,
            },
            status="verified",
            repo_root=ROOT,
        )

    # 5. Retiring prose before verification MUST be refused.
    with pytest.raises(ValueError, match="prose_retired"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path="tests/test_static_hygiene_checks.py",
            status="proposed",
            prose_retired=True,
            repo_root=ROOT,
        )

    # 6. Approved check + measured red/green proof + live green verification succeeds.
    res = cg.register_graduated_check(
        db_path,
        signature_key="python_env:python3",
        source_kind="distilled_strategy",
        source_refs=["distilled_strategies:1"],
        strength_level=3,
        check_path="tests/test_static_hygiene_checks.py",
        measured_proof={
            "fault_injected": "Injected bare python3 subprocess call into shipping AST fixture",
            "red_exit_code": 1,
            "green_exit_code": 0,
        },
        status="verified",
        prose_retired=True,
        repo_root=ROOT,
    )
    assert res["ok"] is True
    assert res["status"] == "verified"
    assert res["prose_retired"] is True
    assert res["live_green_verified"] is True

    after_scan = cg.scan_graduation_candidates(db_path, min_support=5)
    assert "python_env:python3" not in {c["signature_key"] for c in after_scan["candidates"]}
    assert after_scan["distilled_strategies_already_verified"] == 1
