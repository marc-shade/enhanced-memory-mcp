"""A store built from migrations/002 alone must still accept scheduled jobs.

Regression for 2026-11-13: ai-lab's consolidation_jobs had the migration's
columns only, schedule_consolidation writes agent_id, and the first nightly run
failed pattern_extraction and causal_discovery with "no column named agent_id".

Gaps / not covered: the table DDL here is copied from the migration by hand, not
loaded from the .sql file; no real node database is opened.
"""

import sqlite3

import pytest

MIGRATION_002_JOBS = """CREATE TABLE consolidation_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT, job_type TEXT NOT NULL,
    status TEXT DEFAULT 'pending', time_window_start TIMESTAMP, time_window_end TIMESTAMP,
    entity_count INTEGER, started_at TIMESTAMP, completed_at TIMESTAMP,
    duration_seconds INTEGER, patterns_found INTEGER DEFAULT 0,
    chains_created INTEGER DEFAULT 0, links_created INTEGER DEFAULT 0,
    memories_promoted INTEGER DEFAULT 0, memories_compressed INTEGER DEFAULT 0,
    error_message TEXT, retry_count INTEGER DEFAULT 0, results_summary TEXT,
    metadata TEXT DEFAULT '{}')"""


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE entities (id INTEGER PRIMARY KEY, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    c.execute(MIGRATION_002_JOBS)
    c.commit()
    c.close()
    import agi.consolidation as mod

    monkeypatch.setattr(mod, "DB_PATH", str(path))
    return mod, path


def test_a_job_can_be_scheduled_on_the_migration_schema(db):
    mod, path = db
    job_id = mod.ConsolidationEngine().schedule_consolidation("pattern_extraction", 24)
    row = sqlite3.connect(path).execute(
        "SELECT job_type, status, agent_id FROM consolidation_jobs WHERE job_id = ?", (job_id,)
    ).fetchone()
    assert row == ("pattern_extraction", "pending", "system-consolidation")


def test_the_column_is_added_once_and_existing_rows_survive(db):
    mod, path = db
    c = sqlite3.connect(path)
    c.execute("INSERT INTO consolidation_jobs (job_type) VALUES ('causal_discovery')")
    c.commit()
    c.close()
    mod.ConsolidationEngine()
    mod.ConsolidationEngine()
    c = sqlite3.connect(path)
    cols = [r[1] for r in c.execute("PRAGMA table_info(consolidation_jobs)")]
    assert cols.count("agent_id") == 1
    assert c.execute("SELECT job_type, agent_id FROM consolidation_jobs").fetchall() == [
        ("causal_discovery", "default")
    ]
