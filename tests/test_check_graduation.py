"""Unit and falsification tests for Rule-5 deterministic check graduation (`ops/check_graduation.py`)."""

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
            archived_at TIMESTAMP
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
        "INSERT INTO entities (name, entity_type, archived_at) VALUES (?, ?, ?)",
        [
            ("feedback_no_bare_python3_2026_11_01", "auto_memory/feedback", None),
            ("feedback_no_bare_python3_2026_12_15", "auto_memory/feedback", None),
            ("feedback_one_off_note_2026_12_20", "auto_memory/feedback", None),
            ("Process hygiene", "auto_memory/feedback", None),
            ("process-hygiene", "auto_memory/feedback", None),
            ("reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:1", "reasoning_lesson/failure", None),
            ("reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:2", "reasoning_lesson/failure", None),
            ("reasoning_lesson:01a1be1e-d82c-7f80-b03b-ce8b082f:3", "reasoning_lesson/failure", None),
            ("archived_repeat_a_2026_01_01", "auto_memory/feedback", "2026-06-01"),
            ("archived_repeat_a_2026_02_01", "auto_memory/feedback", "2026-06-01"),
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

    # High-support strategies included, low-support (2 < 5) excluded.
    assert "python_env:python3" in by_sig
    assert "sql:b608_fstring" in by_sig
    assert "low_support:oneoff" not in by_sig

    # Strength ladder classification: SQL/B608 -> L2 lint rule, python_env -> L3 guard/hook.
    assert by_sig["sql:b608_fstring"]["recommended_strength_level"] == 2
    assert by_sig["python_env:python3"]["recommended_strength_level"] == 3

    # Repeated feedback cluster (>= 2 distinct occasions) surfaced; one-off, archived,
    # case-only duplicates, and single-session UUID lesson bullets excluded.
    assert any(k.startswith("auto_memory/feedback:bare:python3") for k in by_sig)
    assert not any("one:off" in k for k in by_sig)
    assert not any("archived" in k for k in by_sig)
    assert not any("process:hygiene" in k for k in by_sig)
    assert not any("01a1be1e" in k for k in by_sig)

    # Priority ordering puts highest repeat * (2 - recovery_rate) first.
    assert rep["candidates"][0]["signature_key"] == "python_env:python3"


def test_register_graduated_check_enforces_falsification_gate_and_retires_open_candidate(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "grad_gate.db"
    _seed_db(db_path)
    real_check = tmp_path / "check_python_venv.py"
    real_check.write_text("# real check\n", encoding="utf-8")

    # Fail-closed 1: verified status WITHOUT falsification proof is refused.
    with pytest.raises(ValueError, match="falsification_proof"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path=str(real_check),
            falsification_proof="too short",
            status="verified",
        )

    # Fail-closed 2: verified status pointing to a nonexistent check file is refused.
    with pytest.raises(FileNotFoundError, match="does not exist on disk"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path=str(tmp_path / "missing_check.py"),
            falsification_proof="Broke script -> exit 1; fixed -> exit 0",
            status="verified",
        )

    # Fail-closed 3: retiring prose before verification is refused.
    with pytest.raises(ValueError, match="prose_retired"):
        cg.register_graduated_check(
            db_path,
            signature_key="python_env:python3",
            source_kind="distilled_strategy",
            source_refs=["distilled_strategies:1"],
            strength_level=3,
            check_path=str(real_check),
            status="proposed",
            prose_retired=True,
        )

    # Valid verified registration succeeds and removes signature from open scan.
    res = cg.register_graduated_check(
        db_path,
        signature_key="python_env:python3",
        source_kind="distilled_strategy",
        source_refs=["distilled_strategies:1"],
        strength_level=3,
        check_path=str(real_check),
        falsification_proof="Injected bare python3 call -> guard exited 1; restored venv -> exit 0",
        status="verified",
        prose_retired=True,
    )
    assert res["ok"] is True
    assert res["status"] == "verified"
    assert res["prose_retired"] is True

    after_scan = cg.scan_graduation_candidates(db_path, min_support=5)
    assert "python_env:python3" not in {c["signature_key"] for c in after_scan["candidates"]}
    assert after_scan["distilled_strategies_already_verified"] == 1

    listed = cg.list_graduated_checks(db_path)
    assert len(listed) == 1
    assert listed[0]["signature_key"] == "python_env:python3"
    assert listed[0]["prose_retired"] is True
