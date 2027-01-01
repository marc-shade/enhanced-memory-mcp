"""Every entry that pattern extraction writes says what was found.

Before 2026-12-31 the job stored a row and its origin, but no text: a search returned a bare
name such as `pattern_fact_20261229`.

The last test starts the real service program on a throwaway store under /tmp (class `Service` of
test_service_clean_exit_20261230.py). The live service is never touched.

Gaps / not covered: the entries without a text that exist already stay as they are. The vector
index is not run here: whether a search by meaning finds the text depends on the backfill job.
"""

import re
import shutil
import sqlite3
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from test_consolidation_pattern_origin import SCHEMA, _engine, _rows
from test_service_clean_exit_20261230 import Service

TEXT = re.compile(
    r"Pattern extraction found (\d+) episodes of type '([^']+)' "
    r"in the (\d+) hours from (\S+) to (\S+)\.$"
)
TEXTS = (
    "SELECT e.name, o.content FROM entities e "
    "LEFT JOIN observations o ON o.entity_id = e.id ORDER BY e.name, o.id"
)


def change(db: Path, script: str) -> None:
    conn = sqlite3.connect(db, timeout=10)
    try:
        conn.executescript(script)
        conn.commit()
    finally:
        conn.close()


def parts(text) -> tuple:
    """Count, type, hours, start and end of the window, as the text says them."""
    match = TEXT.match(text or "")
    assert match, f"not the text of a pattern: {text!r}"
    return match.groups()


def test_each_entry_says_type_count_window_and_date(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    change(db, "INSERT INTO episodic_memory (event_type) VALUES ('beta');")
    before = datetime.now().astimezone().replace(microsecond=0)

    engine.run_pattern_extraction(time_window_hours=48)

    after = datetime.now().astimezone()
    entries = _rows(db, TEXTS)
    found = [TEXT.match(text or "") for _, text in entries]
    assert all(found), entries
    assert [m.group(1, 2, 3) for m in found] == [("3", "alpha", "48"), ("4", "beta", "48")]
    for match in found:
        start, end = (datetime.fromisoformat(match.group(n)) for n in (4, 5))
        assert before <= end <= after
        assert end - start == timedelta(hours=48)


@pytest.mark.parametrize("hours, count", [(24, "3"), (48, "5"), (72, "7")])
def test_the_count_is_the_one_of_the_window_named(tmp_path, monkeypatch, hours, count):
    """Both sources hold an episode 30 hours old, one 50 hours old and one of tomorrow."""
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    for age in ("-30 hours", "-50 hours", "+20 hours"):
        change(
            db,
            "INSERT INTO episodic_memory (event_type, created_at) "
            f"VALUES ('alpha', datetime('now', '{age}'));"
            "INSERT INTO entities (name, entity_type, tier, created_at) "
            f"VALUES ('note {age}', 'alpha', 'episodic', datetime('now', '{age}'));",
        )

    engine.run_pattern_extraction(time_window_hours=hours)

    texts = [text for name, text in _rows(db, TEXTS) if name.startswith("pattern_alpha_")]
    assert len(texts) == 1
    assert parts(texts[0])[:3] == (count, "alpha", str(hours))
    start, end = map(datetime.fromisoformat, parts(texts[0])[3:])
    assert end - start == timedelta(hours=hours)
    # Here the number of an entry differs from the number of its text.
    named = "SELECT e.name FROM entity_origin o LEFT JOIN entities e ON e.id = o.entity_id"
    day = end.strftime("%Y%m%d")
    assert sorted(_rows(db, named)) == [(f"pattern_alpha_{day}",), (f"pattern_beta_{day}",)]


def test_an_entry_without_text_stays_as_it_is(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    bare = f"pattern_alpha_{datetime.now().strftime('%Y%m%d')}"
    change(
        db,
        "INSERT INTO entities (name, entity_type, tier) "
        f"VALUES ('{bare}', 'pattern_alpha', 'semantic');",
    )

    engine.run_pattern_extraction()

    entries = _rows(db, TEXTS)
    assert entries[0] == (bare, None)
    assert len(entries) == 2 and parts(entries[1][1])[1] == "beta"
    assert _rows(db, "SELECT count(*) FROM observations") == [(1,)]


def test_second_run_on_the_same_day_adds_no_text(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)

    engine.run_pattern_extraction()
    first = _rows(db, TEXTS)
    change(db, "INSERT INTO episodic_memory (event_type) VALUES ('alpha');")
    engine.run_pattern_extraction()

    assert len(first) == 2 and all(text for _, text in first)
    assert _rows(db, TEXTS) == first
    assert _rows(db, "SELECT count(*) FROM observations") == [(2,)]


def test_refused_text_leaves_no_row_and_no_origin(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    change(
        db,
        "CREATE TRIGGER refuse_text BEFORE INSERT ON observations "
        "BEGIN SELECT RAISE(ABORT, 'text refused'); END;",
    )

    with pytest.raises(sqlite3.IntegrityError, match="text refused"):
        engine.run_pattern_extraction()

    assert _rows(db, "SELECT name FROM entities") == []
    assert _rows(db, "SELECT entity_id FROM entity_origin") == []
    assert _rows(db, "SELECT status FROM consolidation_jobs") == [("failed",)]


def test_refused_origin_leaves_no_text(tmp_path, monkeypatch):
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    change(
        db,
        "CREATE TRIGGER refuse_origin BEFORE INSERT ON entity_origin "
        "BEGIN SELECT RAISE(ABORT, 'origin refused'); END;",
    )

    with pytest.raises(sqlite3.IntegrityError, match="origin refused"):
        engine.run_pattern_extraction()

    assert _rows(db, "SELECT content FROM observations") == []
    assert _rows(db, "SELECT name FROM entities") == []


@pytest.fixture
def service():
    work = Path(tempfile.mkdtemp(prefix="em-ptext-", dir="/tmp"))
    running = None
    try:
        running = Service(work)
        yield running
    finally:
        if running and running.process.poll() is None:
            running.process.kill()
            running.process.wait(timeout=5)
        shutil.rmtree(work, ignore_errors=True)


def test_a_search_of_the_real_service_finds_the_entry_by_its_text(service, monkeypatch):
    import agi.consolidation as mod

    store = service.work / "memory.db"
    present = {name for (name,) in _rows(store, "SELECT name FROM sqlite_master")}
    assert {"entities", "observations", "entity_origin"} <= present
    for statement in SCHEMA.split(";"):
        table = re.search(r"CREATE TABLE (\w+)", statement)
        if table and table.group(1) not in present:
            change(store, statement + ";")
    change(store, "INSERT INTO episodic_memory (event_type) VALUES ('walnut'), ('walnut');")
    monkeypatch.setattr(mod, "DB_PATH", str(store))

    mod.ConsolidationEngine().run_pattern_extraction(min_pattern_frequency=2)

    # "episodes" is in the text only, not in the name or the type of the entry.
    answer = service.ask("search_nodes", {"query": "episodes"})
    hits = answer.get("result", answer)["results"]
    assert len(hits) == 1, answer
    assert hits[0]["name"].startswith("pattern_walnut_")
    [text] = hits[0]["observations"]
    assert parts(text)[:3] == ("2", "walnut", "24")
