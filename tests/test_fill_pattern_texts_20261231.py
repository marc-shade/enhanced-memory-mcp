"""ops/fill_pattern_texts.py gives an old pattern entry the text of the run that made it.

The entries are made by the real extraction; then their texts are removed, as if the program from
before 2026-12-31 had written them. The tests with `service` start the real service program on a
throwaway store under /tmp. The live service is never touched.

Gaps / not covered: the vector itself is not made here, only that the sweep takes the entry
(vector_write_indexer.pending_ids). A full disk is not tested.
"""

import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from test_consolidation_pattern_origin import SCHEMA, _engine, _rows
from test_pattern_text_20261231 import TEXTS, change, parts
from test_service_clean_exit_20261230 import Service

from ops import fill_pattern_texts as tool

PROGRAM = Path(tool.__file__)
MORE_COLUMNS = """
ALTER TABLE entities ADD COLUMN trust_rank INTEGER NOT NULL DEFAULT 2;
ALTER TABLE entities ADD COLUMN compressed_data BLOB;
ALTER TABLE entities ADD COLUMN superseded_by INTEGER;
ALTER TABLE entities ADD COLUMN archived_at TIMESTAMP;
ALTER TABLE entities ADD COLUMN vector_indexed_at TIMESTAMP;
"""
RUN_COLUMNS = (
    "job_type, status, time_window_start, time_window_end, started_at, completed_at, "
    "results_summary, memories_promoted"
)
SAME_RUN_AGAIN = (
    f"INSERT INTO consolidation_jobs ({RUN_COLUMNS}) SELECT {RUN_COLUMNS} FROM consolidation_jobs;"
)
RUN_WITH_COUNT_9 = SAME_RUN_AGAIN + (
    "UPDATE consolidation_jobs SET results_summary = "
    "json_set(results_summary, '$.patterns[0].frequency', 9) WHERE job_id = 2;"
)


def run(capsys, mode: str, db: Path, *more) -> tuple[int, dict]:
    code = tool.main([mode, str(db), *map(str, more)])
    return code, json.loads(capsys.readouterr().out)


def apply(capsys, db: Path) -> dict:
    code, report = run(capsys, "apply", db, "--backup", db.with_name("copy.db"))
    assert code == 0, report
    return report


def dump(db: Path) -> dict[str, list]:
    """Every row of every table, but not the record of the tool."""
    names = [n for (n,) in _rows(db, "SELECT name FROM sqlite_master WHERE type = 'table'")]
    own = ("sqlite_sequence", "pattern_text_fill")
    return {n: _rows(db, f'SELECT * FROM "{n}"') for n in names if n not in own}


def texts(db: Path) -> dict[str, list[str]]:
    """The texts of each entry; the name without its date."""
    found: dict[str, list[str]] = {}
    for name, text in _rows(db, TEXTS):
        found.setdefault(name.rsplit("_", 1)[0], []).extend([text] if text else [])
    return found


@pytest.fixture
def old(tmp_path, monkeypatch):
    """A store with an alpha entry (3 episodes) and a beta entry (4), both without a text."""
    engine, db = _engine(tmp_path, monkeypatch, origin_tables=True)
    change(db, MORE_COLUMNS + "INSERT INTO episodic_memory (event_type) VALUES ('beta');")
    engine.run_pattern_extraction(time_window_hours=48)
    change(
        db,
        "DELETE FROM observations; UPDATE entities SET vector_indexed_at = '2026-01-01 00:00:00';",
    )
    assert texts(db) == {"pattern_alpha": [], "pattern_beta": []}
    return db


def test_an_old_entry_gets_the_sentence_with_count_and_window_of_its_run(old, capsys):
    report = apply(capsys, old)

    assert (report["filled"], report["to_fill"]) == (2, 0)
    [[last]] = _rows(old, "SELECT time_window_end FROM consolidation_jobs")
    last = datetime.fromisoformat(last).astimezone()
    start, end = (t.isoformat(timespec="seconds") for t in (last - timedelta(hours=48), last))
    # parts() also checks the wording, with the pattern that the new texts are checked with.
    assert sorted(parts(text) for (text,) in _rows(old, "SELECT content FROM observations")) == [
        ("3", "alpha", "48", start, end), ("4", "beta", "48", start, end),
    ]


def test_look_changes_nothing_and_shows_no_name(old, capsys):
    before = old.read_bytes()

    code = tool.main(["look", str(old)])

    out = capsys.readouterr().out
    assert code == 0 and old.read_bytes() == before
    assert json.loads(out) == {
        "mode": "look", "store": str(old.resolve()), "to_fill": 2,
        "stay": {"no_run": 0, "runs_disagree": 0, "imported": 0}, "runs_unreadable": 0,
        "filled_by_this_tool": 0, "waiting_for_index": 0,
    }
    assert "alpha" not in out


@pytest.mark.parametrize(
    "reason, script",
    [
        ("no_run", "UPDATE entities SET created_at = datetime(created_at, '-1 minute') WHERE id = 1"),
        ("no_run", "UPDATE entities SET created_at = datetime(created_at, '+1 minute') WHERE id = 1"),
        ("no_run", "UPDATE entities SET name = 'pattern_alpha_20200101' WHERE id = 1"),
        ("no_run", "UPDATE entities SET entity_type = 'pattern_other' WHERE id = 1"),
        ("no_run", "UPDATE entities SET compressed_data = x'00' WHERE id = 1"),
        ("no_run", "UPDATE entity_origin SET agent = 'somebody' WHERE entity_id = 1"),
        ("no_run", "UPDATE entity_origin SET session = 'job:7' WHERE entity_id = 1"),
        ("no_run", "UPDATE consolidation_jobs SET results_summary = "
                   "json_remove(results_summary, '$.patterns[0]')"),
        ("runs_disagree", "DELETE FROM entity_origin;" + RUN_WITH_COUNT_9),
        ("imported", "CREATE TABLE replica_pull_origin_v2 (entity_id INTEGER PRIMARY KEY);"
                     "INSERT INTO replica_pull_origin_v2 VALUES (1)"),
    ],
)
def test_an_entry_that_no_single_run_explains_stays_as_it_is(old, capsys, reason, script):
    change(old, script + ";")
    before = dump(old)

    report = apply(capsys, old)

    assert report["filled"] == 1
    assert {k: n for k, n in report["stay"].items() if n} == {reason: 1}
    after = dump(old)
    [added] = after.pop("observations")
    assert added[1] == 2 and parts(added[2])[1] == "beta"
    before.pop("observations")
    assert after == before


def test_a_run_cannot_have_made_more_entries_than_it_stored(old, capsys):
    """The run found both, but stored only one: somebody else made the other during the run."""
    change(old, "DELETE FROM entity_origin; UPDATE consolidation_jobs SET memories_promoted = 3;")
    before = dump(old)

    report = apply(capsys, old)

    assert (report["to_fill"], report["stay"]["runs_disagree"]) == (0, 2)
    assert dump(old) == before


@pytest.mark.parametrize(
    "the_other, filled",
    [
        ("", 0),
        # Not made by the run, so the run can have stored the first one.
        ("UPDATE entities SET created_at = datetime(created_at, '-1 minute') WHERE id = 2;", 1),
        ("UPDATE entities SET compressed_data = x'00' WHERE id = 2;", 1),
        ("CREATE TABLE replica_pull_origin_v2 (entity_id INTEGER PRIMARY KEY);"
         "INSERT INTO replica_pull_origin_v2 VALUES (2);", 1),
    ],
    ids=["of the run", "older", "packed", "imported"],
)
def test_an_entry_with_a_text_counts_as_one_that_the_run_stored(old, capsys, the_other, filled):
    """The run stored one entry. The other one has a text, and each of the two can be it."""
    change(old, "DELETE FROM entity_origin; UPDATE consolidation_jobs SET memories_promoted = 3;")
    change(old, "INSERT INTO observations (entity_id, content) VALUES (2, 'its text');" + the_other)
    before = dump(old)

    report = apply(capsys, old)

    assert report["filled" if filled else "to_fill"] == filled
    stay = {"no_run": 0, "runs_disagree": 1 - filled, "imported": 0}
    assert report["stay"] == stay, "an entry with a text is not one that stays without"
    assert dump(old)["observations"][:1] == before["observations"]
    assert len(dump(old)["observations"]) == 1 + filled


def test_a_vector_of_the_same_second_is_made_again(old, capsys, monkeypatch):
    """The sweep looks for texts that are newer than the vector, in whole seconds."""
    import vector_write_indexer as index

    change(
        old,
        "CREATE TRIGGER indexed_now AFTER INSERT ON observations WHEN NEW.entity_id = 1 BEGIN "
        "UPDATE entities SET vector_indexed_at = NEW.created_at WHERE id = 1; END;",
    )
    monkeypatch.setattr(index, "DB", str(old))

    assert apply(capsys, old)["waiting_for_index"] == 2

    assert index.pending_ids() == [1, 2]


@pytest.mark.parametrize(
    "script",
    [
        "UPDATE consolidation_jobs SET status = 'failed'",
        "UPDATE consolidation_jobs SET job_type = 'causal_discovery'",
        "UPDATE consolidation_jobs SET results_summary = NULL",
        "UPDATE consolidation_jobs SET results_summary = '{}'",
        "UPDATE consolidation_jobs SET time_window_start = NULL",
        "UPDATE consolidation_jobs SET completed_at = NULL",
        "UPDATE consolidation_jobs SET memories_promoted = NULL",
        # The run made 2 concepts for the meanings, and no entry.
        "DELETE FROM entity_origin; UPDATE consolidation_jobs SET memories_promoted = 2",
        "DELETE FROM consolidation_jobs",
        "ALTER TABLE consolidation_jobs RENAME TO something_else",
    ],
)
def test_without_a_usable_history_nothing_is_written(old, capsys, script):
    change(old, script + ";")
    before = old.read_bytes()

    report = apply(capsys, old)

    assert report["to_fill"] == 0 and report["stay"]["no_run"] == 2
    assert old.read_bytes() == before
    assert not old.with_name("copy.db").exists()
    # The same when the entries got a text between the copy and the write.
    tool.in_one_write(old, tool.add_texts)
    assert old.read_bytes() == before


@pytest.mark.parametrize(
    "damage",
    [
        "results_summary = ''",
        "results_summary = 'null'",
        "results_summary = json_set(results_summary, '$.patterns[0].frequency', 3.9)",
        "results_summary = json_remove(results_summary, '$.patterns[0].frequency')",
        "results_summary = json_set(results_summary, '$.patterns[0].type', 5)",
        "results_summary = json_set(results_summary, '$.patterns[0].frequency', -7)",
        "time_window_end = 'yesterday'",
        "time_window_end = time_window_start",
    ],
)
def test_a_damaged_run_is_counted_and_does_not_stop_the_others(old, capsys, damage):
    change(old, SAME_RUN_AGAIN + f"UPDATE consolidation_jobs SET {damage} WHERE job_id = 2;")

    report = apply(capsys, old)

    assert (report["filled"], report["runs_unreadable"]) == (2, 1)
    assert sorted(parts(found)[0] for [found] in texts(old).values()) == ["3", "4"]


def test_two_runs_that_say_the_same_fill_the_entry(old, capsys):
    change(old, "DELETE FROM entity_origin;" + SAME_RUN_AGAIN)

    assert apply(capsys, old)["filled"] == 2
    assert {name: len(found) for name, found in texts(old).items()} == {
        "pattern_alpha": 1, "pattern_beta": 1,
    }


def test_the_recorded_maker_decides_between_two_runs(old, capsys):
    change(old, RUN_WITH_COUNT_9)

    assert apply(capsys, old)["filled"] == 2
    assert parts(texts(old)["pattern_alpha"][0])[0] == "3"


def test_other_entries_and_entries_with_a_text_are_not_touched(old, capsys):
    day = _rows(old, "SELECT substr(name, -8) FROM entities")[0][0]
    change(
        old,
        "INSERT INTO observations (entity_id, content) VALUES (1, 'a text of its own');"
        "INSERT INTO entities (name, entity_type) VALUES ('note', 'pattern_alpha'), "
        f"('Pattern_beta_{day}', 'pattern_beta'), ('patternXbeta_{day}', 'pattern_beta');",
    )
    before = dump(old)

    report = apply(capsys, old)

    assert report["filled"] == 1 and not any(report["stay"].values())
    after = dump(old)
    assert after["observations"][:-1] == before["observations"]
    assert after["observations"][-1][1] == 2
    assert after["entities"] == before["entities"]


@pytest.mark.parametrize(
    "hidden",
    [
        "archived_at = '2026-06-01 00:00:00'",
        "tier = 'archive'",
        "tier = 'quarantine'",
        "superseded_by = 2",
    ],
)
def test_rank_dates_and_hidden_state_stay_and_the_sweep_takes_what_is_visible(
    old, capsys, monkeypatch, hidden
):
    import vector_write_indexer as index

    change(old, f"UPDATE entities SET trust_rank = 1, {hidden} WHERE id = 1;")
    monkeypatch.setattr(index, "DB", str(old))
    before = dump(old)
    assert index.pending_ids() == []

    report = apply(capsys, old)

    after = dump(old)
    assert len(after.pop("observations")) == 2 and not before.pop("observations")
    assert after == before
    assert index.pending_ids() == [2]
    assert (report["filled"], report["waiting_for_index"]) == (2, 1)
    # What the sweep notes when it has made the vector.
    change(old, "UPDATE entities SET vector_indexed_at = CURRENT_TIMESTAMP WHERE id = 2;")
    assert run(capsys, "look", old)[1]["waiting_for_index"] == 0


def test_a_second_apply_changes_nothing(old, capsys):
    apply(capsys, old)
    first = old.read_bytes()

    code, report = run(capsys, "apply", old, "--backup", old.with_name("second.db"))

    assert (code, report["to_fill"], report["filled_by_this_tool"]) == (0, 0, 2)
    assert old.read_bytes() == first
    assert not old.with_name("second.db").exists()


def test_a_text_that_somebody_removed_is_filled_and_counted_once(old, capsys):
    apply(capsys, old)
    change(old, "DELETE FROM observations WHERE entity_id = 1;")
    look = run(capsys, "look", old)[1]
    assert (look["filled_by_this_tool"], look["waiting_for_index"]) == (1, 1)
    old.with_name("copy.db").unlink()

    report = apply(capsys, old)

    assert (report["filled"], report["filled_by_this_tool"], report["waiting_for_index"]) == (1, 2, 2)
    undone = run(capsys, "undo", old)[1]
    assert (undone["removed"], undone["already_gone"]) == (2, 0)


def test_the_copy_is_the_store_from_before(old, capsys):
    before = dump(old)

    apply(capsys, old)

    copy = old.with_name("copy.db")
    assert dump(copy) == before and dump(old) != before
    assert copy.stat().st_mode & 0o777 == 0o600


def test_the_counts_and_the_copy_are_of_one_moment(old, capsys, monkeypatch):
    change(old, "PRAGMA journal_mode = WAL;")
    before = dump(old)
    copy, counts = old.with_name("copy.db"), tool.counts

    def counts_and_then_another_program_writes(conn):
        found = counts(conn)
        if not copy.exists():
            change(old, "INSERT INTO entities (name, entity_type) VALUES ('later', 'note');")
        return found

    monkeypatch.setattr(tool, "counts", counts_and_then_another_program_writes)

    assert apply(capsys, old)["filled"] == 2

    assert dump(copy) == before
    assert _rows(old, "SELECT COUNT(*) FROM entities WHERE name = 'later'") == [(1,)]


def test_without_a_copy_nothing_is_written(old, capsys):
    before = old.read_bytes()
    taken = old.with_name("taken.db")
    taken.write_text("not to be lost")

    assert run(capsys, "apply", old, "--backup", taken)[0] == 3
    assert run(capsys, "apply", old, "--backup", old.with_name("no") / "folder.db")[0] == 3
    assert run(capsys, "apply", old)[0] == 2

    assert old.read_bytes() == before and taken.read_text() == "not to be lost"


@pytest.mark.parametrize("mode", ["look", "apply", "undo"])
def test_a_file_that_is_no_store_of_this_service(old, capsys, mode):
    copy = old.with_name("copy.db")
    more = ["--backup", copy] if mode == "apply" else []
    other, text = old.with_name("other.db"), old.with_name("text.db")
    change(other, "CREATE TABLE something (id INTEGER);")
    text.write_text("no database at all, but long enough to be read as one" * 20)
    change(old, "ALTER TABLE entities DROP COLUMN archived_at;")
    before = old.read_bytes()

    for db in (old, other, text, old.with_name("absent.db")):
        assert run(capsys, mode, db, *more)[0] == 2, db

    assert old.read_bytes() == before
    assert not copy.exists() and not old.with_name("absent.db").exists()


def test_all_texts_or_none(old, capsys):
    change(
        old,
        "CREATE TRIGGER refuse_beta BEFORE INSERT ON observations WHEN NEW.entity_id = 2 "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END;",
    )
    before = dump(old)

    code, report = run(capsys, "apply", old, "--backup", old.with_name("copy.db"))

    assert code == 4 and "refused" in report["error"]
    assert dump(old) == before
    assert not _rows(old, "SELECT 1 FROM sqlite_master WHERE name = 'pattern_text_fill'")


def test_undo_all_or_nothing(old, capsys):
    apply(capsys, old)
    change(
        old,
        "CREATE TRIGGER refuse_beta BEFORE DELETE ON observations WHEN OLD.entity_id = 2 "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END;",
    )
    before = dump(old), _rows(old, "SELECT * FROM pattern_text_fill")

    assert run(capsys, "undo", old)[0] == 4

    assert (dump(old), _rows(old, "SELECT * FROM pattern_text_fill")) == before


def test_undo_gives_the_store_back_and_apply_works_again(old, capsys):
    before = dump(old)
    apply(capsys, old)
    first = texts(old)

    code, report = run(capsys, "undo", old)

    assert (code, report["removed"]) == (0, 2)
    assert dump(old) == before
    assert run(capsys, "undo", old)[1]["removed"] == 0
    old.with_name("copy.db").unlink()
    assert apply(capsys, old)["filled"] == 2
    assert texts(old) == first


def test_undo_does_not_need_the_history(old, capsys):
    before = dump(old)["entities"]
    apply(capsys, old)
    change(old, "ALTER TABLE consolidation_jobs DROP COLUMN results_summary;")
    assert run(capsys, "look", old)[0] == 2

    assert run(capsys, "undo", old) == (0, {
        "mode": "undo", "store": str(old.resolve()),
        "removed": 2, "changed_since": 0, "already_gone": 0,
    })
    assert dump(old)["entities"] == before and not dump(old)["observations"]


def test_undo_removes_only_what_apply_added(old, capsys):
    change(old, "INSERT INTO episodic_memory (event_type) VALUES ('gamma'), ('gamma'), ('gamma');")
    import agi.consolidation as mod

    mod.ConsolidationEngine().run_pattern_extraction()  # a new entry, with its own text
    apply(capsys, old)
    change(
        old,
        "UPDATE observations SET content = 'changed by somebody' WHERE entity_id = 1;"
        "INSERT INTO observations (entity_id, content) VALUES (2, 'a later text');",
    )

    code, report = run(capsys, "undo", old)

    assert (code, report["removed"], report["changed_since"]) == (0, 1, 1)
    left = texts(old)
    assert left["pattern_alpha"] == ["changed by somebody"]
    assert left["pattern_beta"] == ["a later text"]
    assert len(left["pattern_gamma"]) == 1


def test_undo_when_the_text_was_removed_or_written_again(old, capsys):
    """Somebody removed both texts; one came back as a row of its own, with the same number."""
    apply(capsys, old)
    change(
        old,
        "UPDATE entities SET vector_indexed_at = '2100-01-01 00:00:00';"
        "DELETE FROM observations WHERE entity_id = 1;"
        "UPDATE observations SET created_at = '2100-01-01 00:00:00' WHERE entity_id = 2;",
    )

    report = run(capsys, "undo", old)[1]

    assert (report["removed"], report["changed_since"], report["already_gone"]) == (0, 1, 1)
    assert len(texts(old)["pattern_beta"]) == 1
    assert _rows(old, "SELECT entity_id FROM pattern_text_fill") == [(2,)]
    # The vector of the first one can still hold the text.
    assert _rows(old, "SELECT vector_indexed_at FROM entities ORDER BY id") == [
        (None,), ("2100-01-01 00:00:00",),
    ]


def test_undo_has_the_vector_made_again_only_where_it_holds_the_text(old, capsys):
    apply(capsys, old)
    change(old, "UPDATE entities SET vector_indexed_at = '2100-01-01 00:00:00' WHERE id = 2;")

    run(capsys, "undo", old)

    assert _rows(old, "SELECT id, vector_indexed_at FROM entities ORDER BY id") == [
        (1, "2026-01-01 00:00:00"), (2, None),
    ]


@pytest.fixture
def new_york(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("day, created", [("20260702", "03:59:59"), ("20260703", "04:00:01")])
def test_a_run_over_midnight_of_last_summer(tmp_path, capsys, new_york, day, created):
    db = tmp_path / "summer.db"
    change(
        db,
        SCHEMA + MORE_COLUMNS +
        "INSERT INTO entities (name, entity_type, created_at) "
        f"VALUES ('pattern_fact_{day}', 'pattern_fact', '2026-07-03 {created}');"
        f"INSERT INTO consolidation_jobs ({RUN_COLUMNS}) VALUES ('pattern_extraction', 'completed', "
        "'2026-07-01T23:59:58.100000', '2026-07-02T23:59:58.100000', '2026-07-02T23:59:58.200000', "
        "'2026-07-03T00:00:01.300000', '{\"patterns\": [{\"type\": \"fact\", \"frequency\": 5}]}', 1);",
    )

    apply(capsys, db)

    assert texts(db) == {"pattern_fact": [
        "Pattern extraction found 5 episodes of type 'fact' in the 24 hours "
        "from 2026-07-01T23:59:58-04:00 to 2026-07-02T23:59:58-04:00."
    ]}


@pytest.mark.parametrize("created", ["05:30:00", "06:30:00"])
def test_a_run_in_the_hour_that_the_clock_repeats(tmp_path, capsys, new_york, created):
    """01:30 on this day was 05:30 and 06:30 UTC. The history does not say which."""
    db = tmp_path / "autumn.db"
    change(
        db,
        SCHEMA + MORE_COLUMNS +
        "INSERT INTO entities (name, entity_type, created_at) "
        f"VALUES ('pattern_fact_20261101', 'pattern_fact', '2026-11-01 {created}');"
        f"INSERT INTO consolidation_jobs ({RUN_COLUMNS}) VALUES ('pattern_extraction', 'completed', "
        "'2026-10-31T01:30:00.100000', '2026-11-01T01:30:00.100000', '2026-11-01T01:30:00.200000', "
        "'2026-11-01T01:30:00.300000', '{\"patterns\": [{\"type\": \"fact\", \"frequency\": 5}]}', 1);",
    )

    report = apply(capsys, db)

    assert (report["to_fill"], report["stay"]["no_run"], report["runs_unreadable"]) == (0, 1, 1)
    # The same when only the start of the window is in that hour.
    change(
        db,
        "UPDATE entities SET name = 'pattern_fact_20261102', created_at = '2026-11-02 06:30:00';"
        "UPDATE consolidation_jobs SET time_window_start = '2026-11-01T01:30:00.100000', "
        "time_window_end = '2026-11-02T01:30:00.100000', started_at = '2026-11-02T01:30:00.200000', "
        "completed_at = '2026-11-02T01:30:00.300000';",
    )
    report = apply(capsys, db)
    assert (report["to_fill"], report["runs_unreadable"]) == (0, 1)


@pytest.fixture
def service():
    work = Path(tempfile.mkdtemp(prefix="em-fill-", dir="/tmp"))
    running = None
    try:
        running = Service(work)
        yield running
    finally:
        if running and running.process.poll() is None:
            running.process.kill()
            running.process.wait(timeout=5)
        shutil.rmtree(work, ignore_errors=True)


def test_a_store_that_the_running_service_uses(service, monkeypatch):
    import agi.consolidation as mod

    store = service.work / "memory.db"
    present = {name for (name,) in _rows(store, "SELECT name FROM sqlite_master")}
    for statement in SCHEMA.split(";"):
        if "CREATE TABLE" in statement and statement.split()[2] not in present:
            change(store, statement + ";")
    change(store, "INSERT INTO episodic_memory (event_type) VALUES ('walnut'), ('walnut');")
    monkeypatch.setattr(mod, "DB_PATH", str(store))
    mod.ConsolidationEngine().run_pattern_extraction(min_pattern_frequency=2)
    change(store, "DELETE FROM observations;")

    def program(*words) -> dict:
        done = subprocess.run(
            [sys.executable, "-B", str(PROGRAM), words[0], str(store), *map(str, words[1:])],
            capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return json.loads(done.stdout)

    def hits() -> list[dict]:
        answer = service.ask("search_nodes", {"query": "episodes"})
        return answer.get("result", answer)["results"]

    assert hits() == []
    entities = _rows(store, "SELECT * FROM entities")

    # Another program writes at the moment: the tool waits for it.
    writer = sqlite3.connect(store, isolation_level=None, check_same_thread=False)
    writer.execute("BEGIN IMMEDIATE")
    release = threading.Timer(1.5, lambda: writer.execute("COMMIT"))
    release.start()
    assert program("apply", "--backup", service.work / "copy.db")["filled"] == 1
    release.join()
    writer.close()

    assert _rows(store, "SELECT * FROM entities") == entities
    [hit] = hits()
    assert hit["name"].startswith("pattern_walnut_")
    assert parts(hit["observations"][0])[:3] == ("2", "walnut", "24")
    entity = {"name": "later", "entityType": "note", "observations": ["written after the fill"]}
    assert service.ask("create_entities", {"entities": [entity]})["success"] is True

    assert program("undo")["removed"] == 1
    assert hits() == []
    assert _rows(store, "PRAGMA integrity_check") == [("ok",)]
