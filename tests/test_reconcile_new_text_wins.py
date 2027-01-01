"""The reconcile job follows the rule "show it again": a new text wins.

Gaps / not covered: the server is a stand-in that stores and shows nothing again; whether it does
is tested in test_show_again_20261227.py.
"""

import sqlite3

import pytest
from test_reconcile_file_memories import (  # noqa: F401
    FakeServer,
    env,
    go,
    rows,
    seed_entity,
    write_mem,
)

SAYS = ("Desc", "Body text.")  # what write_mem puts into a file


def sql(db, *statements):
    conn = sqlite3.connect(db)
    for statement in statements:
        conn.execute(statement)
    conn.commit()
    conn.close()


@pytest.fixture
def written_after_the_file(env):  # noqa: F811
    """alpha came from a file; later a program wrote another text under its name."""
    root, db, state = env
    entity = seed_entity(db, "alpha", obs=("a text of a program",))
    sql(
        db,
        "ALTER TABLE entities ADD COLUMN valid_until TEXT",
        "CREATE TABLE memory_versions (id INTEGER PRIMARY KEY, entity_id INTEGER, created_at TEXT)",
        "UPDATE memory_scope SET updated_at = '2026-12-01 10:00:00'",
        f"INSERT INTO memory_versions (entity_id, created_at) VALUES ({entity}, '2026-12-01 10:00:00')",
        f"INSERT INTO memory_versions (entity_id, created_at) VALUES ({entity}, '2026-12-01 10:01:00')",
    )
    return root, db, state


@pytest.mark.parametrize("mark", ["archived_at = '2026-01-01', tier = 'archive'", "superseded_by = 2"])
def test_a_hidden_entry_takes_a_new_text_of_its_file(env, mark):  # noqa: F811
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    seed_entity(db, "alpha")
    write_mem(root, "b.md", "beta")
    seed_entity(db, "beta", obs=SAYS)
    sql(db, f"UPDATE entities SET {mark} WHERE name = 'alpha'")
    server = FakeServer(db)
    report, code = go(root, db, state, server, apply=True)
    assert (code, report["update"]) == (0, ["alpha"])
    assert [sent["observations"] for sent in server.calls[0]] == [list(SAYS)]
    # The file says the same now, so the entry is left alone, whatever its marks are.
    again, _ = go(root, db, state, server, apply=True)
    assert again["update"] == [] and len(server.calls) == 1
    assert again["stale_archived"] + again["name_conflicts"] == ["alpha"]


def test_an_entry_with_a_newer_text_than_its_deleted_file_stays(written_after_the_file):
    root, db, state = written_after_the_file
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert (report["retire"], report["kept_new_text"]) == ([], ["alpha"])
    assert rows(db, "SELECT archived_at FROM entities") == [(None,)]
    # When the file has come back and spoken last, its deletion counts again.
    sql(db, "UPDATE memory_scope SET updated_at = '2026-12-01 10:02:00'")
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert (report["retire"], report["kept_new_text"]) == (["alpha"], [])


def test_an_entry_with_a_newer_text_is_not_marked_as_replaced(written_after_the_file):
    root, db, state = written_after_the_file
    write_mem(root, "b.md", "beta")
    seed_entity(db, "beta", obs=SAYS)
    (root / "a.md").write_text("---\nname: alpha\nsuperseded_by: beta\ntype: feedback\n---\n\nold\n")
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert (report["supersede"], report["kept_new_text"]) == ([], ["alpha"])
    sql(db, "UPDATE memory_scope SET updated_at = '2026-12-01 10:02:00'")
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert (report["supersede"], report["kept_new_text"]) == ([["alpha", "beta"]], [])


def test_the_old_test_with_a_file_that_says_the_same(env):  # noqa: F811
    """The text that is proposed for test_archived_entity_with_file_is_reported_stale_and_left_alone."""
    root, db, state = env
    write_mem(root, "a.md", "alpha")
    eid = seed_entity(db, "alpha", obs=("Desc", "Body text."))
    sql(db, f"UPDATE entities SET archived_at='2026-01-01', tier='archive' WHERE id={eid}")
    report, _ = go(root, db, state, FakeServer(db), apply=True)
    assert report["stale_archived"] == ["alpha"]
    assert rows(db, "SELECT archived_at FROM entities WHERE name='alpha'")[0][0] == "2026-01-01"
