"""reconcile_file_memories: each behavior must fail when the code is broken.

Real throwaway SQLite DB and real files in tmp_path; the server's create_entities
is replaced by a double that behaves like the real one on the points that matter
(appends observations to an existing name, prepends a "[Context:" observation).

Gaps / not covered: the real MCP transport and server are not touched; the
double mirrors memory_db_service.create_entities by reading it, not by running
it; vector indexing is not observed.
"""

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import reconcile_file_memories as rf  # noqa: E402

DDL = [
    """CREATE TABLE entities (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
       entity_type TEXT NOT NULL, tier TEXT DEFAULT 'working', archived_at TIMESTAMP,
       superseded_by INTEGER, vector_indexed_at TIMESTAMP)""",
    "CREATE TABLE observations (id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, content TEXT)",
    "CREATE TABLE memory_scope (entity_name TEXT PRIMARY KEY, scope TEXT NOT NULL, subpath TEXT, source_file TEXT, updated_at TEXT)",
]


class FakeServer:
    def __init__(self, db: Path, fail: bool = False):
        self.db, self.calls, self.fail = db, [], fail

    async def create_entities(self, entities):
        self.calls.append(entities)
        if self.fail:
            return {"created": 0, "failed": len(entities), "results": []}
        conn = sqlite3.connect(self.db)
        results = []
        for e in entities:
            row = conn.execute("SELECT id FROM entities WHERE name=?", (e["name"],)).fetchone()
            if row:
                eid = row[0]
                conn.execute("UPDATE entities SET entity_type=? WHERE id=?", (e["entityType"], eid))
            else:
                eid = conn.execute(
                    "INSERT INTO entities (name, entity_type) VALUES (?,?)", (e["name"], e["entityType"])
                ).lastrowid
                conn.execute("INSERT INTO observations (entity_id, content) VALUES (?,?)", (eid, "[Context: generated]"))
            have = {r[0] for r in conn.execute("SELECT content FROM observations WHERE entity_id=?", (eid,))}
            for o in e["observations"]:
                if o not in have:
                    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?,?)", (eid, o))
            results.append({"name": e["name"], "id": eid})
        conn.commit()
        conn.close()
        return {"created": len(results), "failed": 0, "results": results}


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "mem"
    (root / "ops").mkdir(parents=True)
    db = tmp_path / "m.db"
    conn = sqlite3.connect(db)
    for stmt in DDL:
        conn.execute(stmt)
    conn.commit()
    conn.close()
    return root, db, tmp_path / "state"


def write_mem(root, rel, name, body="Body text.", typ="feedback", desc="Desc"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nname: {name}\ndescription: {desc}\nmetadata:\n  type: x\ntype: {typ}\n---\n\n{body}\n")
    return p


def seed_entity(db, name, typ="auto_memory/feedback", obs=("o",), linked=True, tier="reference"):
    conn = sqlite3.connect(db)
    eid = conn.execute("INSERT INTO entities (name, entity_type, tier) VALUES (?,?,?)", (name, typ, tier)).lastrowid
    for o in obs:
        conn.execute("INSERT INTO observations (entity_id, content) VALUES (?,?)", (eid, o))
    if linked:
        conn.execute("INSERT INTO memory_scope VALUES (?,?,?,?,?)", (name, "global", "", f"{name}.md", "t"))
    conn.commit()
    conn.close()
    return eid


def digest(db):
    return hashlib.sha256(Path(db).read_bytes()).hexdigest()


def go(root, db, state, server=None, **kw):
    return rf.run(root, db, state_dir=state, writer=server, **kw)


def rows(db, sql, args=()):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def test_dry_run_plans_add_and_writes_nothing(env):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    server = FakeServer(db)
    before = digest(db)
    report, code = go(root, db, state, server)
    assert code == 0 and report["add"] == ["alpha"] and report["mode"] == "dry-run"
    assert server.calls == [] and digest(db) == before and not state.exists()


def test_deleted_file_plans_retire_and_apply_archives_not_deletes(env):
    root, db, state = env
    seed_entity(db, "gone")
    report, _ = go(root, db, state)
    assert report["retire"] == ["gone"]
    report, code = go(root, db, state, FakeServer(db), apply=True)
    assert code == 0 and report["applied"]["retired"] == 1
    r = rows(db, "SELECT archived_at, tier, vector_indexed_at FROM entities WHERE name='gone'")
    assert r[0][0] is not None and r[0][1] == "archive"  # suppressed, row kept
    assert rows(db, "SELECT count(*) FROM observations")[0][0] == 1
    assert (state / "reconcile_audit.jsonl").read_text().count("gone") == 1


def test_unlinked_entity_missing_from_tree_is_reported_never_retired(env):
    root, db, state = env
    seed_entity(db, "orphan", linked=False)
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert report["unmatched"] == ["orphan"] and report["retire"] == []
    assert rows(db, "SELECT archived_at FROM entities WHERE name='orphan'")[0][0] is None


def test_non_auto_memory_entity_is_never_touched(env):
    root, db, state = env
    seed_entity(db, "other", typ="session_episode/x", linked=True)
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert report["retire"] == [] and report["unmatched"] == []


def test_retire_threshold_refuses_whole_apply_without_force(env):
    root, db, state = env
    for n in ("r1", "r2", "r3"):
        seed_entity(db, n)
    write_mem(root, "new.md", "newone")
    server = FakeServer(db)
    before = digest(db)
    report, code = go(root, db, state, server, apply=True, max_retire=2)
    assert code == 3 and "refused" in report
    assert server.calls == [] and digest(db) == before  # nothing written, adds included
    report, code = go(root, db, state, server, apply=True, max_retire=2, force=True)
    assert code == 0 and report["applied"]["retired"] == 3


def test_changed_file_updates_without_stale_observations_and_is_idempotent(env):
    root, db, state = env
    write_mem(root, "a.md", "alpha", body="old body")
    server = FakeServer(db)
    go(root, db, state, server, apply=True)
    write_mem(root, "a.md", "alpha", body="new body")
    report, _ = go(root, db, state, server)
    assert report["update"] == ["alpha"]
    go(root, db, state, server, apply=True)
    obs = [r[0] for r in rows(db, "SELECT content FROM observations ORDER BY id")]
    assert not any("old body" in o for o in obs) and any("new body" in o for o in obs)
    again, code = go(root, db, state, server, apply=True)
    assert code == 0 and again["counts"]["add"] == again["counts"]["update"] == again["counts"]["retire"] == 0


def test_server_failure_is_reported_not_swallowed(env):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    report, code = go(root, db, state, FakeServer(db, fail=True), apply=True)
    assert code == 4 and report["applied"]["write_failures"]
    assert rows(db, "SELECT count(*) FROM memory_scope WHERE entity_name='alpha'")[0][0] == 0


def test_archive_dir_and_reserved_names_never_promote(env):
    root, db, state = env
    write_mem(root, "archive/old.md", "retired-rule")
    write_mem(root, "MEMORY.md", "idx")
    write_mem(root, "ops/INDEX.md", "idx2")
    write_mem(root, "ops/real.md", "real")
    report, _ = go(root, db, state)
    assert report["add"] == ["real"]


def test_archived_entity_with_file_is_reported_stale_and_left_alone(env):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    eid = seed_entity(db, "alpha", obs=("Desc", "Body text."))
    conn = sqlite3.connect(db)
    conn.execute("UPDATE entities SET archived_at='2026-01-01', tier='archive' WHERE id=?", (eid,))
    conn.commit()
    conn.close()
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert report["stale_archived"] == ["alpha"]
    assert rows(db, "SELECT archived_at FROM entities WHERE name='alpha'")[0][0] == "2026-01-01"


def _main(root, db, state, monkeypatch, *extra):
    monkeypatch.setattr(rf, "McpWriter", lambda url: FakeServer(db))
    return rf.main(["--root", str(root), "--db", str(db), "--state-dir", str(state), *extra])


def test_apply_pass_that_changes_nothing_prints_nothing_but_still_heartbeats(env, monkeypatch, capsys):
    """Runs every minute under launchd with stdout appended to a file."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    first = capsys.readouterr().out
    assert '"written": 1' in first  # a pass that wrote something reports in full
    before = (state / "reconcile_last.json").stat().st_mtime_ns
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    assert capsys.readouterr().out == ""
    last = state / "reconcile_last.json"
    assert last.stat().st_mtime_ns > before and '"unchanged": 1' in last.read_text()


@pytest.fixture
def not_utc(monkeypatch):
    """On a machine whose own zone is UTC, local time would pass as UTC."""
    import time

    if not hasattr(time, "tzset"):
        yield
        return
    monkeypatch.setenv("TZ", "EST+5")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()  # the zone the process had, for the tests that follow


def test_result_file_carries_the_time_the_pass_finished(env, monkeypatch, capsys, not_utc):
    """The file's modification time changes when it is copied; the record's own time does not."""
    from datetime import datetime, timezone

    root, db, state = env
    write_mem(root, "a.md", "alpha")
    real_run, returned = rf.run, []

    def timed_run(*args, **kwargs):
        out = real_run(*args, **kwargs)
        returned.append(datetime.now(timezone.utc))
        return out

    monkeypatch.setattr(rf, "run", timed_run)
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    t1 = datetime.now(timezone.utc)
    first = datetime.fromisoformat(json.loads((state / "reconcile_last.json").read_text())["ts"])
    # After the work, not before it: a slow pass must not report its start as its end.
    assert first.utcoffset() is not None and first.utcoffset().total_seconds() == 0  # UTC, as the canary writes
    assert returned[0] <= first <= t1
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    second = datetime.fromisoformat(json.loads((state / "reconcile_last.json").read_text())["ts"])
    assert second > first  # a pass that changed nothing still stamps its own time
    capsys.readouterr()
    assert _main(root, db, state, monkeypatch) == 0  # a dry run reports its own time too
    dry = datetime.fromisoformat(json.loads(capsys.readouterr().out)["ts"])
    assert dry.utcoffset().total_seconds() == 0 and second < returned[2] <= dry <= datetime.now(timezone.utc)
    assert datetime.fromisoformat(json.loads((state / "reconcile_last.json").read_text())["ts"]) == second


def test_noop_apply_pass_prints_with_verbose_and_dry_run_always_prints(env, monkeypatch, capsys):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    capsys.readouterr()
    assert _main(root, db, state, monkeypatch, "--apply", "--verbose") == 0
    assert '"unchanged": 1' in capsys.readouterr().out
    assert _main(root, db, state, monkeypatch) == 0
    assert '"mode": "dry-run"' in capsys.readouterr().out


def test_failed_apply_pass_always_prints(env, monkeypatch, capsys):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    monkeypatch.setattr(rf, "McpWriter", lambda url: FakeServer(db, fail=True))
    code = rf.main(["--root", str(root), "--db", str(db), "--state-dir", str(state), "--apply"])
    assert code == 4
    assert "write_failures" in capsys.readouterr().out
    assert json.loads((state / "reconcile_last.json").read_text())["exit_code"] == 4  # what the canary reads


def test_result_file_is_replaced_whole_never_written_in_place(env, monkeypatch, capsys):
    """The canary and the session hook read it while a pass may be writing it."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    last = state / "reconcile_last.json"
    seen = []
    real_replace = rf.os.replace

    def watching_replace(src, dst):
        # At the moment of the swap the old record is still complete and the new one is too.
        was = Path(dst).read_text() if Path(dst).exists() else None
        seen.append((Path(src).parent, Path(dst), was, json.loads(Path(src).read_text())["ts"]))
        real_replace(src, dst)

    monkeypatch.setattr(rf.os, "replace", watching_replace)
    assert _main(root, db, state, monkeypatch, "--apply") == 0  # the first result is moved into place too
    old = last.read_text()
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    # Written in the same folder: a move from another filesystem is not one step and can fail.
    assert [(s[0], s[1], s[2]) for s in seen] == [(state, last, None), (state, last, old)]
    assert json.loads(last.read_text())["ts"] == seen[1][3] != json.loads(old)["ts"]
    assert [p.name for p in state.iterdir() if p.name.startswith("reconcile_last")] == ["reconcile_last.json"]
    capsys.readouterr()
    before = last.read_text()
    assert _main(root, db, state, monkeypatch) == 0  # a dry run leaves the result file alone
    assert last.read_text() == before


def test_a_pass_that_cannot_start_replaces_the_last_good_result(env, monkeypatch, capsys):
    """Otherwise the result file keeps saying exit 0 for a job that fails every minute."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    last = state / "reconcile_last.json"
    good = last.read_text()
    assert rf.main(["--root", str(root / "gone"), "--db", str(db), "--state-dir", str(state)]) == 2
    assert last.read_text() == good  # a dry run never writes the result file
    assert rf.main(["--root", str(root / "gone"), "--db", str(db), "--state-dir", str(state), "--apply"]) == 2
    rec = json.loads(last.read_text())
    assert rec["exit_code"] == 2 and "missing" in rec["error"] and rec["ts"] > json.loads(good)["ts"]


def test_a_pass_that_raises_records_the_failure_and_still_raises(env, monkeypatch, capsys):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0

    def broken_run(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(rf, "run", broken_run)
    with pytest.raises(sqlite3.OperationalError):
        _main(root, db, state, monkeypatch, "--apply")
    rec = json.loads((state / "reconcile_last.json").read_text())
    assert rec["exit_code"] == 1 and rec["error"] == "OperationalError: database is locked" and rec["ts"]


def test_a_result_that_cannot_be_moved_into_place_leaves_no_temporary_file(env, monkeypatch, capsys):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    good = (state / "reconcile_last.json").read_text()

    def full_disk(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rf.os, "replace", full_disk)
    with pytest.raises(OSError):
        _main(root, db, state, monkeypatch, "--apply")
    assert [p.name for p in state.iterdir() if p.name.startswith("reconcile_last")] == ["reconcile_last.json"]
    assert (state / "reconcile_last.json").read_text() == good


def _utc(ts):
    from datetime import datetime

    when = datetime.fromisoformat(ts)
    assert when.utcoffset() is not None and when.utcoffset().total_seconds() == 0, ts
    return when


def test_failure_records_carry_a_utc_time_the_canary_can_read(env, monkeypatch, capsys, not_utc):
    from datetime import datetime, timezone

    root, db, state = env
    write_mem(root, "a.md", "alpha")
    t0 = datetime.now(timezone.utc)
    assert rf.main(["--root", str(root / "gone"), "--db", str(db), "--state-dir", str(state), "--apply"]) == 2
    assert t0 <= _utc(json.loads((state / "reconcile_last.json").read_text())["ts"]) <= datetime.now(timezone.utc)

    def broken_run(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(rf, "run", broken_run)
    t1 = datetime.now(timezone.utc)
    with pytest.raises(RuntimeError):
        _main(root, db, state, monkeypatch, "--apply")
    rec = json.loads((state / "reconcile_last.json").read_text())
    assert rec["exit_code"] == 1 and t1 <= _utc(rec["ts"]) <= datetime.now(timezone.utc)


def test_a_cancelled_server_call_is_recorded_too(env, monkeypatch, capsys):
    """asyncio.CancelledError is not an Exception; the job must not leave exit 0 standing for it."""
    import asyncio

    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0

    def cancelled_run(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(rf, "run", cancelled_run)
    with pytest.raises(asyncio.CancelledError):
        _main(root, db, state, monkeypatch, "--apply")
    rec = json.loads((state / "reconcile_last.json").read_text())
    assert rec["exit_code"] == 1 and rec["error"].startswith("CancelledError")


def test_a_root_that_cannot_be_read_is_recorded_as_a_failed_pass(env, monkeypatch, capsys):
    """Path.is_dir raises for a permission error; it does not answer False."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    real_is_dir = Path.is_dir

    def denied(self, *args, **kwargs):
        if self == root:
            raise PermissionError(1, "Operation not permitted", str(self))
        return real_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", denied)
    with pytest.raises(PermissionError):
        _main(root, db, state, monkeypatch, "--apply")
    rec = json.loads((state / "reconcile_last.json").read_text())
    assert rec["exit_code"] == 1 and rec["error"].startswith("PermissionError")


def test_a_result_that_cannot_be_written_leaves_no_temporary_file(env, monkeypatch, capsys):
    """A full disk fails the write after the file was created, before any move."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    good = (state / "reconcile_last.json").read_text()
    real_write = Path.write_text

    def full_disk(self, *args, **kwargs):
        if self.name.startswith("reconcile_last.json."):
            self.touch()
            raise OSError(28, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError):
        _main(root, db, state, monkeypatch, "--apply")
    assert [p.name for p in state.iterdir() if p.name.startswith("reconcile_last")] == ["reconcile_last.json"]
    assert (state / "reconcile_last.json").read_text() == good


needs_real_permissions = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a user that folder permissions apply to"
)


@needs_real_permissions
@pytest.mark.parametrize("which", ["root", "subfolder"])
def test_an_unreadable_folder_fails_the_pass_and_archives_nothing(env, monkeypatch, capsys, which):
    """A glob passes over a folder it cannot list; its memories then looked like deleted files."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    write_mem(root, "sub/b.md", "beta")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    for name in ("alpha", "beta"):  # linked to files, as the hook leaves them: eligible for retire
        conn = sqlite3.connect(db)
        conn.execute("INSERT OR REPLACE INTO memory_scope VALUES (?,?,?,?,?)", (name, "global", "", name, "t"))
        conn.commit()
        conn.close()
    target = root if which == "root" else root / "sub"
    target.chmod(0)
    try:
        with pytest.raises(PermissionError):
            _main(root, db, state, monkeypatch, "--apply")
    finally:
        target.chmod(0o755)
    rec = json.loads((state / "reconcile_last.json").read_text())
    assert rec["exit_code"] == 1 and rec["error"].startswith("PermissionError")
    assert rows(db, "SELECT name FROM entities WHERE archived_at IS NOT NULL") == []
    assert _main(root, db, state, monkeypatch, "--apply") == 0  # readable again: nothing to retire
    assert json.loads((state / "reconcile_last.json").read_text())["counts"]["retire"] == 0


@needs_real_permissions
def test_an_unreadable_excluded_folder_is_not_an_error(env, monkeypatch, capsys):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    write_mem(root, "archive/old.md", "old")
    (root / "archive").chmod(0)
    try:
        assert _main(root, db, state, monkeypatch, "--apply") == 0
    finally:
        (root / "archive").chmod(0o755)
    assert rows(db, "SELECT name FROM entities") == [("alpha",)]


def test_a_dry_run_that_raises_leaves_the_result_file_alone(env, monkeypatch, capsys):
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    assert _main(root, db, state, monkeypatch, "--apply") == 0
    good = (state / "reconcile_last.json").read_text()

    def broken_run(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(rf, "run", broken_run)
    with pytest.raises(sqlite3.OperationalError):
        _main(root, db, state, monkeypatch)
    assert (state / "reconcile_last.json").read_text() == good
