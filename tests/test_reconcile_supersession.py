"""reconcile_file_memories: the `superseded_by` frontmatter marker.

A memory file that names its replacement stays in the tree as history, but its
entity must be marked superseded so recall stops returning it. Real throwaway
SQLite DB and real files; the server write is a double.

Run: python -m pytest -q tests/test_reconcile_supersession.py

Gaps / not covered: the recall paths that read `superseded_by` are tested
elsewhere (tests/test_recall_fusion_transport.py); the vector point of a
superseded entity is not evicted here, only its `vector_indexed_at` cleared.
"""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import reconcile_file_memories as rf  # noqa: E402

DDL = [
    """CREATE TABLE entities (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
       entity_type TEXT NOT NULL, tier TEXT DEFAULT 'working', archived_at TIMESTAMP,
       superseded_by INTEGER, valid_until TIMESTAMP, vector_indexed_at TIMESTAMP)""",
    "CREATE TABLE observations (id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, content TEXT)",
    "CREATE TABLE memory_scope (entity_name TEXT PRIMARY KEY, scope TEXT NOT NULL, subpath TEXT, source_file TEXT, updated_at TEXT)",
]


class FakeServer:
    def __init__(self, db: Path):
        self.db, self.calls = db, []

    async def create_entities(self, entities):
        self.calls.append(entities)
        conn = sqlite3.connect(self.db)
        results = []
        for e in entities:
            row = conn.execute("SELECT id FROM entities WHERE name=?", (e["name"],)).fetchone()
            eid = row[0] if row else conn.execute(
                "INSERT INTO entities (name, entity_type, tier, vector_indexed_at) VALUES (?,?,?,?)",
                (e["name"], e["entityType"], "reference", "2026-01-01"),
            ).lastrowid
            for o in e["observations"]:
                conn.execute("INSERT INTO observations (entity_id, content) VALUES (?,?)", (eid, o))
            results.append({"name": e["name"], "id": eid})
        conn.commit()
        conn.close()
        return {"created": len(results), "failed": 0, "results": results}


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "mem"
    root.mkdir()
    db = tmp_path / "m.db"
    conn = sqlite3.connect(db)
    for stmt in DDL:
        conn.execute(stmt)
    conn.commit()
    conn.close()
    return root, db, tmp_path / "state"


def write_mem(root, name, body="Body text.", superseded_by=None):
    extra = f"superseded_by: {superseded_by}\n" if superseded_by else ""
    (root / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: about {name}\ntype: feedback\n{extra}---\n\n{body}\n"
    )


def row(db, name):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(
            "SELECT id, superseded_by, valid_until, vector_indexed_at, archived_at FROM entities WHERE name=?",
            (name,),
        ).fetchone()
    finally:
        conn.close()


def go(env, **kw):
    root, db, state = env
    return rf.run(root, db, state_dir=state, writer=FakeServer(db), **kw)


def test_marker_plans_supersession_and_dry_run_writes_nothing(env):
    root, db, _ = env
    write_mem(root, "old-rule", superseded_by="new-rule")
    write_mem(root, "new-rule")
    go(env, apply=True)  # first pass creates both and supersedes
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    write_mem(root, "older-rule", superseded_by="new-rule")
    report, code = go(env)
    assert code == 0 and report["supersede"] == [["older-rule", "new-rule"]]
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_apply_marks_the_old_entity_superseded_by_the_successor_id(env):
    root, db, state = env
    write_mem(root, "old-rule", superseded_by="new-rule")
    write_mem(root, "new-rule")
    report, code = go(env, apply=True)
    assert code == 0 and report["applied"]["superseded"] == 1
    old, new = row(db, "old-rule"), row(db, "new-rule")
    assert old[1] == new[0]  # superseded_by is the successor's id
    assert old[2] is not None  # valid_until closed
    assert old[3] is None  # vector index invalidated for the old entity
    assert old[4] is None  # superseded, not archived: history is kept
    assert new[1] is None and new[3] is not None  # successor untouched
    audit = [json.loads(x) for x in (state / "reconcile_audit.jsonl").read_text().splitlines()]
    assert audit[-1]["name"] == "old-rule" and audit[-1]["superseded_by"] == "new-rule"
    assert audit[-1]["reversal_args"] == [None, None, old[0]]


def test_second_pass_is_a_no_op(env):
    root, db, _ = env
    write_mem(root, "old-rule", superseded_by="new-rule")
    write_mem(root, "new-rule")
    go(env, apply=True)
    before = row(db, "old-rule")
    report, code = go(env, apply=True)
    assert code == 0 and report["supersede"] == [] and report["counts"]["name_conflicts"] == 0
    assert report["applied"]["superseded"] == 0 and row(db, "old-rule") == before


def test_wiki_link_form_of_the_marker_is_accepted(env):
    root, db, _ = env
    write_mem(root, "old-rule", superseded_by="[[new-rule]]")
    write_mem(root, "new-rule")
    go(env, apply=True)
    assert row(db, "old-rule")[1] == row(db, "new-rule")[0]


@pytest.mark.parametrize("target", ["no-such-memory", "old-rule"])
def test_unknown_or_self_target_is_reported_and_nothing_is_superseded(env, target):
    root, db, _ = env
    write_mem(root, "old-rule", superseded_by=target)
    report, code = go(env, apply=True)
    assert code == 0 and report["supersede_unknown_target"] == ["old-rule"]
    assert report["supersede"] == [] and row(db, "old-rule")[1] is None


def test_a_file_without_the_marker_is_never_superseded(env):
    root, db, _ = env
    write_mem(root, "plain-rule")
    write_mem(root, "new-rule")
    report, _ = go(env, apply=True)
    assert report["supersede"] == [] and row(db, "plain-rule")[1] is None


class VanishingSuccessor(FakeServer):
    """A server on which the successor's entity disappears while the pass is writing."""

    async def create_entities(self, entities):
        out = await super().create_entities(entities)
        conn = sqlite3.connect(self.db)
        conn.execute("DELETE FROM entities WHERE name='new-rule'")
        conn.commit()
        conn.close()
        return out


def test_a_supersede_mark_that_could_not_be_set_fails_the_pass(env):
    """Otherwise the result file says exit 0 while a replaced memory stays in recall."""
    root, db, state = env
    write_mem(root, "old-rule")
    write_mem(root, "new-rule")
    go(env, apply=True)
    write_mem(root, "old-rule", superseded_by="new-rule")
    write_mem(root, "third-rule")  # an add, so the server is called during this pass
    report, code = rf.run(root, db, apply=True, state_dir=state, writer=VanishingSuccessor(db))
    assert report["applied"]["supersede_failures"] == [["old-rule", "new-rule"]]
    assert report["applied"]["write_failures"] == [] and report["applied"]["verify_missing_after_add"] == []
    assert code == 4 and row(db, "old-rule")[1] is None


def test_the_result_file_reports_a_failed_supersede_mark(env, monkeypatch, capsys):
    """The canary and the session hook read exit_code from the file, not from the process."""
    root, db, state = env
    write_mem(root, "old-rule")
    write_mem(root, "new-rule")
    go(env, apply=True)
    write_mem(root, "old-rule", superseded_by="new-rule")
    write_mem(root, "third-rule")
    monkeypatch.setattr(rf, "McpWriter", lambda url: VanishingSuccessor(db))
    assert rf.main(["--root", str(root), "--db", str(db), "--state-dir", str(state), "--apply"]) == 4
    rec = json.loads((state / "reconcile_last.json").read_text())
    assert rec["exit_code"] == 4 and rec["applied"]["supersede_failures"] == [["old-rule", "new-rule"]]
    assert "supersede_failures" in capsys.readouterr().out  # and the job's log shows the pass


@pytest.mark.parametrize("tail", ["", "\n", "\n\n"])
def test_a_file_that_is_only_frontmatter_still_supersedes(env, tail):
    """A retired memory kept as a bare marker has no body; its marker must still be read."""
    root, db, _ = env
    write_mem(root, "old-rule")
    write_mem(root, "new-rule")
    go(env, apply=True)
    (root / "old-rule.md").write_text(
        "---\nname: old-rule\ndescription: about old-rule\ntype: feedback\nsuperseded_by: new-rule\n---" + tail
    )
    report, code = go(env, apply=True)
    assert code == 0 and report["supersede"] == [["old-rule", "new-rule"]] and report["update"] == []
    assert row(db, "old-rule")[1] == row(db, "new-rule")[0]


@pytest.mark.parametrize("tail", ["", "\n", "\n\n", " \n", "\nBody.\n"])
def test_frontmatter_is_read_whatever_follows_the_closing_line(tail):
    """The parser itself, on text that was not stripped first."""
    meta, body = rf.parse_frontmatter("---\nname: old-rule\nsuperseded_by: new-rule\n---" + tail)
    assert meta == {"name": "old-rule", "superseded_by": "new-rule"}
    assert body == tail.strip()
