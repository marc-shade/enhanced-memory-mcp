"""run_causal_discovery must count only genuinely new patterns as created.

Regression for 2026-09-26: the nightly job re-upserted the same ~16 tool-type
pairs and counted every re-fire, reporting 846 links created over 240 jobs for
16 distinct rows.

Runs against a temp DB; the three tables are the production columns the code
touches (copied 2026-09-26), trimmed of unused columns.

Gaps / not covered: the Inngest schedule that calls this nightly is not exercised.
"""

import sqlite3
from datetime import datetime, timedelta

import pytest

DDL = [
    "CREATE TABLE entities (id INTEGER PRIMARY KEY, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
    """CREATE TABLE consolidation_jobs (
        job_id INTEGER PRIMARY KEY AUTOINCREMENT, job_type TEXT NOT NULL,
        status TEXT DEFAULT 'pending', time_window_start TIMESTAMP, time_window_end TIMESTAMP,
        entity_count INTEGER, started_at TIMESTAMP, completed_at TIMESTAMP,
        duration_seconds INTEGER, patterns_found INTEGER DEFAULT 0,
        chains_created INTEGER DEFAULT 0, links_created INTEGER DEFAULT 0,
        memories_promoted INTEGER DEFAULT 0, memories_compressed INTEGER DEFAULT 0,
        error_message TEXT, retry_count INTEGER DEFAULT 0, results_summary TEXT,
        metadata TEXT DEFAULT '{}', patterns_extracted INTEGER DEFAULT 0,
        semantic_memories_created INTEGER DEFAULT 0, agent_id TEXT DEFAULT 'default')""",
    """CREATE TABLE action_outcomes (
        action_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, session_id TEXT,
        action_type TEXT NOT NULL, action_description TEXT NOT NULL, action_context TEXT,
        success_score REAL DEFAULT 0.5, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        metadata TEXT DEFAULT '{}')""",
    """CREATE TABLE semantic_memory (
        id INTEGER PRIMARY KEY AUTOINCREMENT, concept_name TEXT UNIQUE NOT NULL,
        concept_type TEXT, definition TEXT, related_concepts TEXT,
        confidence_score REAL DEFAULT 0.5, source_episodes TEXT,
        abstraction_level INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    db = tmp_path / "m.db"
    c = sqlite3.connect(db)
    for stmt in DDL:
        c.execute(stmt)
    now = datetime.now()
    for k in range(6):  # code_change/command_execution alternating, all successful
        c.execute(
            "INSERT INTO action_outcomes (action_type, action_description, action_context,"
            " success_score, executed_at) VALUES (?, 'x', ?, 1.0, ?)",
            (
                "code_change" if k % 2 == 0 else "command_execution",
                f"ctx{k}",
                (now - timedelta(minutes=10 - k)).isoformat(),
            ),
        )
    c.commit()
    c.close()
    import agi.consolidation as mod

    monkeypatch.setattr(mod, "DB_PATH", str(db))
    return mod.ConsolidationEngine(), db


def test_second_run_creates_nothing_new(engine):
    eng, db = engine
    first = eng.run_causal_discovery(time_window_hours=1, min_confidence=0.5)
    second = eng.run_causal_discovery(time_window_hours=1, min_confidence=0.5)
    distinct = (
        sqlite3.connect(db)
        .execute(
            "SELECT COUNT(*) FROM semantic_memory WHERE concept_type='causal_pattern'"
        )
        .fetchone()[0]
    )
    assert distinct >= 1
    assert first["links_created"] == distinct
    assert second["links_created"] == 0
    assert second["chains_created"] == 0
