"""What an attack on the replacement by relation found, repaired and tested 2026-12-30.

Repaired after commit c4b1d6ef:
- A note that every agent sees could be replaced by an entry that only some or none may see, or
  that prompts never show. Then prompts and searches with a viewer_agent showed neither of them.
- A stored fact that won a conflict could replace the user's own memory note.
- In a store with an older table form every write failed, and so did the list of hidden entries.

Right before, but without a test: the searches with a scope or a viewer, the graph neighbours,
the stored rank of a target, a version that cannot be read, a refused undo, the pages of the
list, the write lock of the undo, and an undo after several calls.

Each test failed with a deliberate fault in the code that it is about.

Gaps / not covered: as in test_replace_by_relation_20261230.py. The older table form is made
here by taking columns out of a new store; no real old store is opened.
"""

import sqlite3

import pytest
import server
import supersession_filter
import write_gate
from memory_db_service import MemoryDatabase
from ops.recall_gate_sql import build_hook_gate_sql
from _store_fixture import (  # noqa: F401  (fixtures)
    damage,
    finish,
    store,
    store_fact,
)
from test_replace_by_relation_20261230 import (  # noqa: F401  (fixtures)
    CALLER,
    DREAM,
    HOOK,
    USER,
    everywhere,
    notes,
    replace,
    tools,
)

SHARED = ("cluster", "public")


def let_see(store, entity, visibility):  # noqa: F811
    store.sql("DELETE FROM entity_visibility WHERE entity_id = ?", entity)
    if visibility:
        store.sql(
            "INSERT INTO entity_visibility (entity_id, visibility, owner_agent) VALUES (?, ?, 'owner')",
            entity,
            visibility,
        )


def others_see(store, ids):  # noqa: F811
    """What the prompt hook, by its own query, and a search of another agent show."""
    conn = sqlite3.connect(store.path)
    try:
        gate = build_hook_gate_sql(conn, include_name=True)
        hook = {name for name, entity in ids.items() if conn.execute(gate, (entity,)).fetchone()}
    finally:
        conn.close()
    return {"prompts": hook, "another agent": set(store.shown("walnut", "reader")) & set(ids)}


# ---- somebody else sees one of the two ----------------------------------------------------


@pytest.mark.parametrize("new", [None, "private", *SHARED])
@pytest.mark.parametrize("old", [None, "private", *SHARED])
def test_whoever_saw_the_old_note_sees_one_of_the_two(store, notes, replace, old, new):  # noqa: F811
    ids = notes("old", "new")
    let_see(store, ids["old"], old)
    let_see(store, ids["new"], new)
    before = others_see(store, ids)
    assert before["prompts"] == before["another agent"]
    assert ("old" in before["prompts"], "new" in before["prompts"]) == (old in SHARED, new in SHARED)
    rights = store.sql("SELECT * FROM entity_visibility")

    answer = replace(ids["new"], ids["old"], origin=CALLER)

    after = others_see(store, ids)
    lost = old in SHARED and new not in SHARED
    assert answer["success"] is not lost, answer
    assert after == (before if lost else {reader: names - {"old"} for reader, names in before.items()})
    assert store.sql("SELECT * FROM entity_visibility") == rights, "nobody's right to see changes"
    if not lost:
        return
    assert "would show neither of them" in answer["error"]
    assert store.sql("SELECT count(*) FROM relations") == [(0,)]
    assert store.lock_is_free()
    # The way out that the answer names.
    assert f"set_entity_visibility(entity_id={ids['new']}, visibility='cluster')" in answer["error"]
    let_see(store, ids["new"], "cluster")
    assert replace(ids["new"], ids["old"], origin=CALLER)["success"]
    assert others_see(store, ids) == {"prompts": {"new"}, "another agent": {"new"}}


@pytest.mark.parametrize(
    "kind, origin, texts",
    [
        ("note", None, ["walnut new"]),  # the default: a writer without a name
        ("note", {"agent": "papers", "channel": "external:paper"}, ["walnut new"]),
        ("session_episode/decision", HOOK, ["walnut new"]),
        ("note", HOOK, []),
    ],
)
def test_an_entry_that_prompts_never_show_does_not_replace_one_that_they_show(
    store, notes, replace, kind, origin, texts  # noqa: F811
):
    ids = notes("old")
    ids["new"] = store.write("new", *texts, kind=kind, origin=origin)
    let_see(store, ids["new"], "cluster")
    assert others_see(store, ids)["prompts"] == {"old"}

    answer = replace(ids["new"], ids["old"], origin=CALLER)

    assert answer["success"] is False
    assert "prompts show 'old', but never 'new'" in answer["error"]
    assert others_see(store, ids)["prompts"] == {"old"}
    # Prompts never showed this one either, so they lose nothing.
    ids["quiet"] = store.write("quiet", "walnut quiet")
    let_see(store, ids["quiet"], "cluster")
    assert replace(ids["new"], ids["quiet"], origin=CALLER)["success"]


# ---- every search leaves the replaced note out --------------------------------------------


@pytest.mark.parametrize("scope, viewer", [("ops", None), ("ops", "reader"), (None, "reader")])
@pytest.mark.parametrize("query", ["walnut", "old", "ol"])  # a word, the whole name, a part of it
def test_a_search_with_scope_or_viewer_leaves_the_replaced_note_out(
    store, notes, replace, scope, viewer, query  # noqa: F811
):
    ids = notes("new", "old")
    store.sql("CREATE TABLE memory_scope (entity_name TEXT PRIMARY KEY, scope TEXT)")
    store.sql("INSERT INTO memory_scope SELECT name, 'ops' FROM entities")

    def found():
        answer = store.db.search_nodes(query, 50, viewer, scope)
        assert answer["success"], answer
        return {hit["name"] for hit in answer["results"]}

    assert "old" in found()
    assert replace(ids["new"], ids["old"])["success"]
    assert found() == ({"new"} if query == "walnut" else set())


@pytest.mark.parametrize("direction", ["outbound", "inbound"])
def test_the_graph_neighbours_leave_the_replaced_note_out(
    store, notes, replace, tools, direction  # noqa: F811
):
    ids = notes("new", "old", "friend")
    for name in ("new", "old"):
        pair = (ids["friend"], ids[name]) if direction == "outbound" else (ids[name], ids["friend"])
        assert finish(tools["add_entity_relationship"](*pair, "relates_to"))["success"]

    def neighbours():
        answer = finish(tools["get_entity_neighbors"](ids["friend"], direction=direction))
        return {found["neighbor_name"] for found in answer["neighbors"]}

    assert neighbours() == {"new", "old"}
    assert replace(ids["new"], ids["old"])["success"]
    assert neighbours() == {"new"}


# ---- the user's own entries ---------------------------------------------------------------


def only_its_rank(store):  # noqa: F811
    store.sql("UPDATE entities SET trust_rank = ? WHERE name = 'mine'", write_gate.TRUST_USER)


def once_a_memory_note(store):  # noqa: F811
    store.write("mine", "walnut mine", kind="auto_memory/feedback", origin=HOOK)
    store.write("mine", "walnut mine", kind="fact", origin=HOOK)
    store.sql("UPDATE entities SET trust_rank = 2")


def a_memory_note(store):  # noqa: F811
    store.write("mine", "walnut mine", kind="auto_memory/feedback", origin=HOOK)
    store.sql("UPDATE entities SET trust_rank = 2")


def test_a_note_that_only_its_stored_rank_protects_is_not_replaced(store, notes, replace):  # noqa: F811
    ids = notes("new", "mine")
    only_its_rank(store)
    answer = replace(ids["new"], ids["mine"], origin=USER)
    assert answer["success"] is False
    assert "a relation cannot supersede 'mine': it is or was the user's own" in answer["error"]
    assert everywhere(store, ids) == {"new", "mine"}


def test_a_version_that_cannot_be_read_stops_the_replacement(store, notes, replace):  # noqa: F811
    """It may be the one that says that the entry was the user's own."""
    ids = notes("new", "mine")
    once_a_memory_note(store)
    damage(store, "mine", 2)
    answer = replace(ids["new"], ids["mine"], origin=CALLER)
    assert answer["success"] is False and answer["error"]
    assert everywhere(store, ids) == {"new", "mine"}
    assert store.sql("SELECT count(*) FROM relations") == [(0,)]
    assert store.lock_is_free()


@pytest.mark.parametrize("make", [a_memory_note, once_a_memory_note, only_its_rank])
def test_a_fact_does_not_replace_the_users_own_note(store, notes, store_fact, make):  # noqa: F811
    ids = notes("mine")
    make(store)
    conflict = {"id": str(ids["mine"]), "name": "mine"}
    answer = store_fact("fact", "walnut is otherwise", "CONFLICT_RESOLVED", conflict)
    assert (answer["action"], answer["superseded"]) == ("CONFLICT_UNRESOLVED", None)
    assert "'mine' is or was the user's own entry" in answer["reason"]
    assert answer["conflict_with"] == conflict
    assert "trust_lock_blocked" not in answer, "the lock is off"
    assert store.sql("SELECT superseded_by, valid_until FROM entities WHERE name = 'mine'") == [
        (None, None)
    ]
    assert others_see(store, ids)["prompts"] == {"mine"}
    assert set(store.shown("walnut")) == {"mine", "fact"}, "both are current, as the answer says"
    assert store.lock_is_free()


# ---- the way back, and the list -----------------------------------------------------------


def test_a_refused_undo_is_no_success(store, notes, replace, tools):  # noqa: F811
    ids = notes("new", "old", "other")
    undo = tools["undo_supersedes"]
    replace(ids["new"], ids["old"], origin=CALLER)
    for source, caller in (("other", CALLER), ("new", DREAM)):  # no such call; a lower rank
        answer = finish(undo(ids[source], ids["old"], origin=caller))
        assert answer["success"] is False and answer["error"], answer
        assert "relationship_id" not in answer
    assert everywhere(store, ids) == {"new", "other"}
    assert finish(undo(ids["new"], ids["old"], origin=CALLER))["success"] is True


def test_the_list_gives_every_hidden_entry_once_page_by_page(store):  # noqa: F811
    names = [f"n{number}" for number in range(5)]
    for name in [*names, "live"]:
        store.write(name, f"walnut {name}")
    store.sql("UPDATE entities SET archived_at = CURRENT_TIMESTAMP WHERE name != 'live'")
    pages = [finish(server.list_hidden_entities.fn(limit=2, offset=at)) for at in (0, 2, 4, 6)]
    assert [[entry["name"] for entry in page["hidden_entities"]] for page in pages] == [
        names[0:2], names[2:4], names[4:5], [],
    ]
    assert [(page["total_hidden"], page["offset"], page["count"]) for page in pages] == [
        (5, 0, 2), (5, 2, 2), (5, 4, 1), (5, 6, 0),
    ]


def test_the_undo_looks_and_writes_with_the_write_lock(store, notes, replace, tools, monkeypatch):  # noqa: F811
    ids = notes("new", "old")
    replace(ids["new"], ids["old"])
    look, free = supersession_filter._calls, []

    def looking(cursor):
        free.append(store.lock_is_free())
        return look(cursor)

    monkeypatch.setattr(supersession_filter, "_calls", looking)
    assert finish(tools["undo_supersedes"](ids["new"], ids["old"]))["success"]
    assert free == [False]


def test_the_undo_takes_back_the_last_of_several_calls(store, notes, replace, tools):  # noqa: F811
    """Two calls for the same pair in one second: only their order tells them apart."""
    ids = notes("new", "old")
    first = replace(ids["new"], ids["old"], origin=CALLER)["relationship_id"]
    store.write("old", "walnut corrected", origin=HOOK)  # shows it again
    store.sql("UPDATE entities SET valid_until = '2099-01-01' WHERE id = ?", ids["old"])
    last = replace(ids["new"], ids["old"], origin=HOOK)["relationship_id"]
    store.sql(
        "UPDATE relations SET created_at = (SELECT valid_until FROM entities WHERE id = ?)", ids["old"]
    )
    [entry] = finish(server.list_hidden_entities.fn())["hidden_entities"]
    assert entry["replaced_by"]["agent"] == HOOK["agent"]

    undo = tools["undo_supersedes"]
    assert finish(undo(ids["new"], ids["old"], origin=CALLER))["relationship_id"] == last != first

    assert store.sql("SELECT id, relation_type FROM relations ORDER BY id") == [
        (first, "supersedes"),
        (last, "superseded_before"),
    ]
    assert store.sql("SELECT superseded_by, valid_until FROM entities WHERE id = ?", ids["old"]) == [
        (None, "2099-01-01")
    ]
    assert everywhere(store, ids) == {"new", "old"}
    assert "no supersedes relation" in finish(undo(ids["new"], ids["old"], origin=CALLER))["error"]


# ---- a store with an older table form -----------------------------------------------------

# One computer has such a store (measured 2026-12-30): these columns are missing there.
MISSING = {
    "entities": ("trust_rank", "valid_until", "vector_indexed_at"),
    "relations": ("weight", "is_causal", "context"),
}


def make_older(store):  # noqa: F811
    for table, columns in MISSING.items():
        there = {row[1] for row in store.sql(f"PRAGMA table_info({table})")}  # test-only text
        for column in set(columns) & there:
            store.sql(f"ALTER TABLE {table} DROP COLUMN {column}")  # test-only text


def test_the_service_and_the_server_bring_an_older_store_up_to_date(store, request):  # noqa: F811
    store.write("old", "walnut old", origin=HOOK)
    make_older(store)
    store.db = MemoryDatabase(store.path)  # the service starts
    replace_, tools_ = (request.getfixturevalue(name) for name in ("replace", "tools"))  # the server

    for table, columns in MISSING.items():
        there = {row[1] for row in store.sql(f"PRAGMA table_info({table})")}  # test-only text
        assert set(columns) <= there, table
    ids = {"old": store.write("old", "walnut old corrected"), "new": store.write("new", "walnut new")}
    assert replace_(ids["new"], ids["old"], origin=CALLER)["success"]
    assert set(store.shown("walnut")) == {"new"}
    assert finish(tools_["undo_supersedes"](ids["new"], ids["old"], origin=CALLER))["success"]
    assert set(store.shown("walnut")) == {"new", "old"}


@pytest.mark.parametrize("server_started", [False, True])
def test_an_older_store_that_no_service_has_opened_gives_clear_answers(
    store, request, server_started  # noqa: F811
):
    ids = {name: store.write(name, f"walnut {name}") for name in ("new", "old", "gone")}
    make_older(store)
    if server_started:
        request.getfixturevalue("tools")
    store.write("later", "walnut later")
    store.sql("UPDATE entities SET superseded_by = ? WHERE id = ?", ids["new"], ids["gone"])

    listed = finish(server.list_hidden_entities.fn())
    assert [(entry["name"], entry["reasons"]) for entry in listed["hidden_entities"]] == [
        ("gone", ["replaced by 'new'"])
    ]
    for change in (supersession_filter.replace_entry, supersession_filter.undo_replacement):
        answer = change(store.path, ids["new"], ids["old"])
        assert "older table form without " in answer["error"]
        assert "entities.valid_until" in answer["error"]
        assert ("relations.context" in answer["error"]) is not server_started
    assert store.lock_is_free()
    assert set(store.shown("walnut")) == {"new", "old", "later"}
