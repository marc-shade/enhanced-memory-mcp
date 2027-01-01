"""Every entity row that pattern extraction inserts must carry an origin.

Gaps / not covered: runs on a temporary database with a hand-made subset of the
schema, not through the daemon and not on a copy of a live store.
"""

import logging
import sqlite3
from pathlib import Path

import pytest

import write_gate

SCHEMA = """
CREATE TABLE entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
    entity_type TEXT NOT NULL, tier TEXT DEFAULT 'working',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE episodic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE semantic_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT, concept_name TEXT, concept_type TEXT,
    definition TEXT, confidence_score REAL, updated_at TIMESTAMP);
CREATE TABLE consolidation_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT, job_type TEXT, status TEXT,
    agent_id TEXT DEFAULT 'default', time_window_start TEXT, time_window_end TEXT,
    entity_count INTEGER, started_at TEXT, completed_at TEXT,
    duration_seconds INTEGER, patterns_found INTEGER, memories_promoted INTEGER,
    results_summary TEXT, error_message TEXT);
"""


def _engine(tmp_path: Path, monkeypatch, origin_tables: bool):
    db = tmp_path / "consolidation_origin.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    if origin_tables:
        write_gate.ensure_tables(conn.cursor())
    for event_type in ("alpha", "beta"):
        conn.executemany(
            "INSERT INTO episodic_memory (event_type) VALUES (?)", [(event_type,)] * 3
        )
    conn.commit()
    conn.close()

    import agi.consolidation as mod

    monkeypatch.setattr(mod, "DB_PATH", str(db))
    return mod.ConsolidationEngine(), db


def _rows(db: Path, sql: str):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_each_pattern_row_gets_one_origin_naming_consolidation(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)

    result = engine.run_pattern_extraction()
    engine.run_pattern_extraction()  # existing names: nothing written, no new origin

    assert result["patterns_promoted"] == 2
    assert _rows(
        db,
        "SELECT e.entity_type, o.action, o.agent, o.session, o.channel "
        "FROM entities e LEFT JOIN entity_origin o ON o.entity_id = e.id "
        "ORDER BY e.entity_type",
    ) == [
        (f"pattern_{t}", "create", "agi/consolidation",
         f"job:{result['job_id']}", "consolidation")
        for t in ("alpha", "beta")
    ]


def test_store_without_origin_table_still_writes_and_logs(tmp_path, monkeypatch, caplog):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=False)

    with caplog.at_level(logging.WARNING, logger="consolidation"):
        result = engine.run_pattern_extraction()

    assert result["patterns_promoted"] == 2
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    for (name,) in _rows(db, "SELECT name FROM entities"):
        assert any(name in m and "entity_origin" in m for m in warnings)
    assert _rows(db, "SELECT 1 FROM sqlite_master WHERE name = 'entity_origin'") == []


def test_failed_origin_write_leaves_no_pattern_row_behind(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TRIGGER refuse_origin BEFORE INSERT ON entity_origin "
        "BEGIN SELECT RAISE(ABORT, 'origin refused'); END"
    )
    conn.commit()
    conn.close()

    with pytest.raises(sqlite3.IntegrityError, match="origin refused"):
        engine.run_pattern_extraction()

    assert _rows(db, "SELECT name FROM entities") == []
    assert _rows(db, "SELECT status FROM consolidation_jobs") == [("failed",)]
