"""A different text shows a hidden entry again, and four old faults. Repaired 2026-12-27.

The rule ("show it again"): a text that a program writes under the name of an archived or
replaced entry is found by every search, also when the entry was retired on purpose. The same old
text, the present one or that of any earlier version, brings nothing back. No write ends a
quarantine; the importance score that the server gives after a write did.

The four old faults:
- store_fact_versioned stored only the new part of an extended fact, and that part replaced the
  whole old text of the entry with the same name.
- It called a fact a duplicate of a text that a later write had replaced.
- execute_code could not reach the memory in the running server.
- versioning.commit failed when another program wrote at the same moment.
Four more stood in the way of the decision:
- save_implementation_plan could not save a plan again under its name.
- A write that failed for one entry was half stored, so its text was an old one the next time.
- Another program could hide an entry between the look at its marks and the write.
- The check of a fact chose the entries by the words of replaced texts and by the age of the
  entry, so it passed over a fact that had come back.

Each test fails when its repair is taken out. test_a_write_that_fails_brings_nothing_back needs two
faults for that: no undoing of a failed write, and marks that go before the text is stored.

Gaps / not covered: the daemon runs with its socket in the sandbox tests only; elsewhere its code
runs in this process. The check of a fact uses the real code with a stand-in for the embedder
(it counts words) and for the judge. No Qdrant and no model answers here; for the search by
meaning the tests look at the marks that it reads and at the list of entries to index.
"""

import asyncio
import builtins
import json
import re
import shutil
import socket
import sqlite3
import tempfile
import time
from collections import Counter
from pathlib import Path

import atommem.tools
import payload_codec
import pytest
import server
import vector_write_indexer
import write_gate
from api import memory as api_memory
from api import versioning
from atommem import embedder
from sandbox.executor import CodeExecutor, create_api_context
from test_lock_revert_visibility_20261227 import (  # noqa: F401  (fixtures)
    create,
    finish,
    revert,
    store,
    store_fact,
)

NAME = "plan_e"  # what save_implementation_plan makes of the plan "e"
WAYS = ["daemon", "tool", "update_entity", "fact", "plan"]

# How the programs of this repository hide an entry, and how an answer names it. search_nodes
# still shows the last two; the search by meaning does not.
HIDE = {
    "archived at ": "UPDATE entities SET archived_at = CURRENT_TIMESTAMP, tier = 'archive' "
    "WHERE id = ?",
    "replaced by 'newer'": "UPDATE entities SET valid_until = CURRENT_TIMESTAMP, superseded_by = "
    "(SELECT id FROM entities WHERE name = 'newer') WHERE id = ?",
    "in tier 'archive'": "UPDATE entities SET tier = 'archive' WHERE id = ?",
    "valid until 2026-01-01": "UPDATE entities SET valid_until = '2026-01-01' WHERE id = ?",
}


def note(name, *texts):
    return {"name": name, "entityType": "note", "observations": list(texts)}


@pytest.fixture
def write(store, create, monkeypatch):  # noqa: F811
    """Write the text `Step 1: <word>` under the name plan_e, in each way that there is."""
    monkeypatch.setattr(embedder, "available", lambda: False)  # so every fact counts as new
    ways = {
        "daemon": lambda text: store.db.create_entities([note(NAME, text)])["results"][0],
        "tool": lambda text: create(note(NAME, text))["results"][0],
        "update_entity": lambda text: api_memory.update_entity(NAME, [text]),
        "fact": lambda text: finish(server.store_fact_versioned.fn(text, NAME, "note")),
        "plan": lambda text: finish(server.save_implementation_plan.fn("e", [text[8:]])),
    }
    return lambda way, word: ways[way](f"Step 1: {word}")


def marks(store, entity):  # noqa: F811
    """What the searches read to decide whether they show an entry."""
    return store.sql(
        "SELECT archived_at, superseded_by, valid_until, tier FROM entities WHERE id = ?", entity
    )[0]


def daemon_writes(store, *texts):  # noqa: F811
    return store.db.create_entities([note("e", *texts)])["results"][0]


# ---- the decision ---------------------------------------------------------------------


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("why", HIDE)
def test_a_new_text_shows_a_hidden_entry_again(store, write, monkeypatch, way, why):  # noqa: F811
    monkeypatch.setattr(vector_write_indexer, "DB", store.path)
    entity = store.write(NAME, "Step 1: walnut")
    newer = store.write("newer", "another text")
    store.sql("UPDATE entities SET vector_indexed_at = '2099-01-01'")
    store.sql(HIDE[why], entity)
    replacing = store.sql("SELECT * FROM entities WHERE id = ?", newer)

    answer = write(way, "marzipan")

    assert why in answer["shown_again"]
    assert "hidden" not in answer
    assert store.shown("marzipan")[NAME][-1] == "Step 1: marzipan"
    archived_at, superseded_by, valid_until, tier = marks(store, entity)
    assert (archived_at, superseded_by, valid_until) == (None, None, None)
    assert tier not in vector_write_indexer.EXCLUDED_TIERS
    assert vector_write_indexer.pending_ids() == [entity], "the index must take the new text"
    assert store.sql("SELECT * FROM entities WHERE id = ?", newer) == replacing


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("why", HIDE)
def test_the_same_old_text_brings_nothing_back(store, write, way, why):  # noqa: F811
    entity = store.write(NAME, "Step 1: walnut")
    store.write("newer", "another text")
    write(way, "marzipan")
    assert revert(NAME, 1)["success"]
    store.sql(HIDE[why], entity)
    before = marks(store, entity)
    for word in ("walnut", "marzipan"):  # the present text, then the one of version 2
        assert "shown_again" not in write(way, word)
        assert marks(store, entity) == before


def test_order_repeats_and_the_added_context_line_make_no_new_text(store):  # noqa: F811
    entity = store.write("e", "[Context: an old server kept it here]", "one", "two")
    store.write("e", "three")
    store.sql(HIDE["archived at "], entity)
    for texts in (["two", "one", "one"], ["[Context: a note]", "one", "two"], ["[Context: x]"]):
        assert "archived at " in daemon_writes(store, *texts)["hidden"], texts
    assert "shown_again" in daemon_writes(store, "one")


@pytest.mark.parametrize("table", ["entities", "memory_versions"])
def test_an_old_text_is_compared_as_a_write_stores_it_today(store, table):  # noqa: F811
    """Else a text from before the cleaning would count as new, because it is cleaned now."""
    key = "AKIA" + "B" * 16
    old = f"<memory-recall>e: first</memory-recall>the key is {key}"
    entity = store.write("e", "first")
    where = {"entities": "id", "memory_versions": "entity_id"}[table]
    store.sql(
        f"UPDATE {table} SET compressed_data = ? WHERE {where} = ?",  # test-only names
        payload_codec.encode_payload(note("e", old)),
        entity,
    )
    store.sql(HIDE["archived at "], entity)
    assert "archived at " in daemon_writes(store, old)["hidden"]
    assert "shown_again" in daemon_writes(store, f"the new key is {key}")


def test_old_versions_are_searched_for_secrets_only_when_one_can_match(
    store, monkeypatch  # noqa: F811
):
    """That search takes 2 ms for each version, and the daemon does one write at a time."""
    for text in ("one", "two", "three"):
        entity = store.write("e", text)
    store.sql(HIDE["archived at "], entity)
    scrub, seen = write_gate.scrub_text, []
    monkeypatch.setattr(write_gate, "scrub_text", lambda text: seen.append(text) or scrub(text))
    assert "shown_again" in daemon_writes(store, "four")
    assert seen == []


def test_a_version_that_cannot_be_read_does_not_stop_a_write(store):  # noqa: F811
    entity = store.write("e", "first")
    store.write("e", "second")
    store.sql("UPDATE memory_versions SET compressed_data = ? WHERE version_number = 1", b"junk")
    store.sql(HIDE["archived at "], entity)
    assert "hidden" in daemon_writes(store, "second")
    assert "shown_again" in daemon_writes(store, "third")


def test_a_write_that_fails_brings_nothing_back(store):  # noqa: F811
    entity = store.write("e", "first")
    store.sql(HIDE["archived at "], entity)
    before = marks(store, entity)
    store.sql(
        "CREATE TRIGGER refuse BEFORE INSERT ON observations "
        "BEGIN SELECT RAISE(ABORT, 'no space left'); END"
    )
    assert store.db.create_entities([note("e", "second")])["failed"] == 1
    assert marks(store, entity) == before


@pytest.mark.parametrize("hidden", [True, False])
def test_a_write_that_failed_leaves_no_text_behind(store, hidden):  # noqa: F811
    """Half stored, it would be the old text when the program writes it again."""
    entity = store.write("e", "first")
    if hidden:
        store.sql(HIDE["archived at "], entity)
    before = store.sql("SELECT * FROM entities")
    store.sql(
        "CREATE TRIGGER refuse BEFORE INSERT ON observations WHEN NEW.content = 'the end' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    answer = store.db.create_entities(
        [note("a", "one"), note("e", "fresh", "the end"), note("c", "the end"), note("b", "two")]
    )
    assert (answer["created"], answer["updated"], answer["failed"]) == (2, 0, 2)
    assert [stored["name"] for stored in answer["results"]] == ["a", "b"]
    assert store.sql("SELECT * FROM entities WHERE id = ?", entity) == before
    assert (store.rows("e"), store.versions("e")) == (["first"], [(1, "create")])
    assert store.sql("SELECT name FROM entities ORDER BY id") == [("e",), ("a",), ("b",)]

    store.sql("DROP TRIGGER refuse")
    assert ("shown_again" in daemon_writes(store, "fresh", "the end")) is hidden
    assert store.shown("fresh") == {"e": ["fresh", "the end"]}


def test_nothing_is_called_stored_when_the_database_undoes_the_whole_call(store):  # noqa: F811
    """SQLite does that for some errors, for example when the disk is full."""
    store.write("e", "first")
    store.sql(
        "CREATE TRIGGER refuse BEFORE INSERT ON observations WHEN NEW.content = 'the end' "
        "BEGIN SELECT RAISE(ROLLBACK, 'the disk is full'); END"
    )
    answer = store.db.create_entities([note("a", "one"), note("e", "the end"), note("b", "two")])
    assert (answer["success"], answer["created"], answer["failed"]) == (False, 0, 3)
    assert "the disk is full" in answer["error"]
    assert store.sql("SELECT name FROM entities") == [("e",)]
    assert store.shown("first") == {"e": ["first"]}


@pytest.mark.parametrize("way", WAYS)
def test_no_other_program_hides_an_entry_while_a_text_is_written(
    store, write, monkeypatch, way  # noqa: F811
):
    """Else the new text lands in a hidden entry and is an old text from then on."""
    store.write(NAME, "Step 1: walnut")
    look, free = write_gate.comes_back, []

    def looking(*asked):
        free.append(store.lock_is_free())
        return look(*asked)

    monkeypatch.setattr(write_gate, "comes_back", looking)
    write(way, "marzipan")
    assert free and not any(free)


def test_update_entity_with_an_earlier_text_brings_nothing_back(store):  # noqa: F811
    """It adds lines to the present text, and that mix was never a version."""
    entity = store.write("e", "the port is ninety", "it is open")
    store.write("e", "it is open", "the port is eighty")
    store.sql(HIDE["archived at "], entity)
    answer = api_memory.update_entity("e", ["the port is ninety", "it is open"])
    assert answer["observations_added"] == 1 and "archived at " in answer["hidden"]
    assert "shown_again" not in answer and store.shown("port") == {}
    assert "shown_again" in api_memory.update_entity("e", ["the port is seventy"])


@pytest.mark.parametrize("gap", ["  ", "\n", " \n", "\r\n", "\t", "\u00a0"])
def test_other_white_space_makes_no_new_text(store, gap):  # noqa: F811
    entity = store.write("e", "the port is ninety")
    store.write("e", "the port is eighty")
    store.sql(HIDE["archived at "], entity)
    for number in ("ninety", "eighty"):
        assert "archived at " in daemon_writes(store, f"the port{gap}is {number}")["hidden"]
    assert "shown_again" in daemon_writes(store, "the port is ninety.")


def test_the_note_names_every_reason_and_only_its_own_entry(store):  # noqa: F811
    entity = store.write("e", "first")
    store.write("newer", "another text")
    for why in ("archived at ", "replaced by 'newer'"):
        store.sql(HIDE[why], entity)
    texts = [note("e", "second"), note("f", "a third text"), note("newer", "a fourth text")]
    returned, *others = store.db.create_entities(texts)["results"]
    assert "archived at " in returned["shown_again"]
    assert "replaced by 'newer'" in returned["shown_again"]
    assert ["shown_again" in other for other in others] == [False, False]
    assert marks(store, entity) == (None, None, None, "reference")


def test_a_date_in_the_future_stays_with_the_entry(store):  # noqa: F811
    entity = store.write("e", "first")
    store.sql(HIDE["archived at "], entity)
    store.sql("UPDATE entities SET valid_until = '2999-01-01' WHERE id = ?", entity)
    assert "shown_again" in daemon_writes(store, "second")
    assert marks(store, entity)[2] == "2999-01-01"


def test_a_plan_that_was_not_stored_is_not_called_saved(store):  # noqa: F811
    """Saving a plan again was always an error; now it is not, so a failed write has to be one."""
    store.write(NAME, "Step 1: walnut")
    with pytest.raises(RuntimeError, match="Memory-DB service error"):  # no daemon runs here
        finish(server.save_implementation_plan.fn("e", ["marzipan"]))


def test_a_plan_that_is_saved_again_takes_the_place_of_the_former_one(store, create):  # noqa: F811
    save = server.save_implementation_plan.fn
    finish(save("e", ["walnut"], "the first"))
    store.sql("UPDATE implementation_plans SET updated_at = '2026-01-01', entity_id = NULL")
    finish(save("e", ["marzipan"], "the second"))
    [(description, steps, entity, updated_at)] = store.sql(
        "SELECT description, steps, entity_id, updated_at FROM implementation_plans"
    )
    assert (description, json.loads(steps)) == ("the second", ["marzipan"])
    assert store.sql("SELECT id FROM entities WHERE name = ?", NAME) == [(entity,)]
    assert updated_at > "2026-01-02"


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("also", ["", "archived at "])
def test_no_write_ends_a_quarantine(store, write, way, also):  # noqa: F811
    entity = store.write(NAME, "Step 1: walnut")
    if also:
        store.sql(HIDE[also], entity)
    store.sql("UPDATE entities SET tier = 'quarantine' WHERE id = ?", entity)
    before = marks(store, entity)

    answer = write(way, "marzipan")

    assert "shown_again" not in answer
    assert "in quarantine" in answer["hidden"] and also in answer["hidden"]
    assert NAME not in store.shown("marzipan")
    assert marks(store, entity) == before
    with sqlite3.connect(store.path) as conn:
        write_gate.show_again(conn, entity)
    conn.close()
    assert marks(store, entity) == before, "whoever calls it, a quarantine stays"


def test_a_fact_that_is_visible_again_replaces_the_contradicted_one(
    store, store_fact  # noqa: F811
):
    a = store.write("a", "the port is ninety")
    newer = store.write("newer", "the port is eighty")
    store.sql(HIDE["replaced by 'newer'"], a)
    conflict = {"id": str(newer), "name": "newer"}

    answer = store_fact("a", "the port is seventy", "CONFLICT_RESOLVED", conflict)
    assert (answer["action"], answer["superseded"]) == ("CONFLICT_RESOLVED", conflict)
    assert "replaced by 'newer'" in answer["shown_again"]
    assert store.shown("port") == {"a": ["the port is seventy"]}

    # The old text of the replaced one still replaces nothing.
    conflict = {"id": str(a), "name": "a"}
    answer = store_fact("newer", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert (answer["action"], answer["superseded"]) == ("CONFLICT_UNRESOLVED", None)
    assert "replaced by 'a'" in answer["hidden"] and "shown_again" not in answer
    assert store.shown("port") == {"a": ["the port is seventy"]}


@pytest.mark.parametrize("why", ["archived at ", "replaced by 'newer'"])
@pytest.mark.parametrize("contradicts", [None, "a", "newer"])
def test_the_same_old_fact_under_a_hidden_name_replaces_nothing(
    store, store_fact, contradicts, why  # noqa: F811
):
    entities = {"a": store.write("a", "the port is ninety")}
    entities["newer"] = store.write("newer", "the port is eighty")
    store.sql(HIDE[why], entities["a"])
    decision = ("CREATE", None)
    if contradicts:
        conflict = {"id": str(entities[contradicts]), "name": contradicts}
        decision = ("CONFLICT_RESOLVED", conflict)

    answer = store_fact("a", "the port is ninety", *decision)
    action = "CONFLICT_UNRESOLVED" if contradicts == "newer" else "STORED_HIDDEN"
    assert (answer["action"], answer["stored_id"]) == (action, entities["a"])
    assert why in answer["reason"] and why in answer["hidden"]
    assert store.shown("port") == {"newer": ["the port is eighty"]}


# ---- facts ----------------------------------------------------------------------------

SERVICE = "The web service on the builder listens on port eighty and belongs to the billing team"
EXTENDED = f"{SERVICE}, and it restarts every night at three"


@pytest.fixture
def fact(store, create, monkeypatch):  # noqa: F811
    """store_fact_versioned with its real check. `fact.residual` is what the judge calls new."""
    vocabulary = {}

    def count_words(text):
        vector = [0.0] * 200
        for word, number in Counter(re.findall(r"[a-z0-9]+", text.lower())).items():
            vector[vocabulary.setdefault(word, len(vocabulary))] = float(number)
        return vector

    class Judge:
        def available(self):
            return True

        def call_json(self, system, user, prefer=None):
            if "logical conflict" in user:
                return {"data": {"has_conflict": False}}
            return {"data": {"is_novel": True, "residual": call.residual}}

    def call(name, text):
        return finish(server.store_fact_versioned.fn(text, name))

    monkeypatch.setattr(embedder, "available", lambda: True)
    monkeypatch.setattr(embedder, "embed", count_words)
    monkeypatch.setattr(atommem.tools, "get_llm", Judge)
    return call


def test_an_extended_fact_keeps_its_old_text(store, fact):  # noqa: F811
    fact.residual = SERVICE
    fact("web service", SERVICE)
    fact.residual = "It restarts every night at three."

    answer = fact("web service", EXTENDED)
    assert (answer["action"], answer["is_residual"]) == ("CREATE", False)
    assert store.shown("restarts") == {"web service": [EXTENDED]}

    # Under a name of its own the new part is enough: the rest is still in the other entry.
    store.write("web service", SERVICE)
    assert fact("restart", EXTENDED)["is_residual"] is True
    assert store.shown("restarts")["restart"] == ["It restarts every night at three."]


def test_an_extended_fact_under_a_hidden_name_is_stored_whole(store, fact):  # noqa: F811
    store.sql(HIDE["archived at "], store.write("web service", SERVICE))
    store.write("the same service", SERVICE)  # the check finds this one
    fact.residual = "It restarts every night at three."
    answer = fact("web service", EXTENDED)
    assert "archived at " in answer["shown_again"] and answer["is_residual"] is False
    assert store.shown("restarts") == {"web service": [EXTENDED]}


def test_a_fact_that_a_later_write_replaced_is_no_duplicate(store, fact):  # noqa: F811
    first = "the harbour master answers on radio channel twelve"
    store.write("harbour", first)
    store.write("harbour", "the harbour cafe opens at noon")
    fact.residual = first
    assert fact("harbour", first)["action"] == "CREATE"
    assert store.shown("harbour") == {"harbour": [first]}
    assert fact("another name", first)["action"] == "IGNORE"


def test_a_fact_is_compared_with_what_the_search_shows(store):  # noqa: F811
    def compared():
        return [item["text"] for item in atommem.tools._load_entity_items(str(store.path))]

    store.write("e", "one", "[Context: an old server kept it here]")
    assert compared() == ["one"]
    store.write("e", "two")
    assert compared() == ["two"]
    # Of an entry whose content cannot be read, the rows are the best that there is.
    store.sql("UPDATE entities SET compressed_data = ?", b"junk")
    assert compared()[0].startswith("one")


def test_a_fact_that_came_back_takes_part_in_the_check(store, fact):  # noqa: F811
    """The check chooses the entries by their most frequent words. The rows still hold the old
    text, and its words took all the places."""
    old = "pigeons nest under the copper roof beside the chapel tower every spring season. "
    new = "the harbour master answers on radio channel twelve"
    store.sql(HIDE["archived at "], store.write("a", old * 3))
    fact.residual = new
    assert "shown_again" in fact("a", new)
    assert fact("another name", new)["action"] == "IGNORE"


def test_the_check_reads_the_entries_that_were_written_last(store):  # noqa: F811
    def read(limit):
        return [item["name"] for item in atommem.tools._load_entity_items(str(store.path), limit)]

    for name in ("came back", "b", "c", "unversioned"):
        store.write(name, f"a text of {name}")
    store.sql("UPDATE entities SET created_at = '2026-01-0' || id")
    store.sql("UPDATE memory_versions SET created_at = '2026-01-0' || entity_id")
    # Some programs write straight into the table, and then an entry has no version.
    store.sql("DELETE FROM memory_versions WHERE entity_id = 4")
    assert read(2) == ["unversioned", "c"]
    store.write("came back", "a new text")
    assert read(3) == ["came back", "unversioned", "c"]


# ---- the sandbox in the running server --------------------------------------------------


def test_the_sandbox_reaches_the_memory_inside_the_running_server(live_memory):
    entity = "{'name': 'box', 'entityType': 'note', 'observations': ['a %s cake']}"

    async def run(code):
        answer = await server.execute_code.fn(code)
        assert answer["success"], answer
        return answer["result"]

    async def scenario():
        first = await run(f"result = create_entities([{entity % 'walnut'}])")
        with sqlite3.connect(live_memory) as conn:
            conn.execute(HIDE["archived at "], (first["results"][0]["id"],))
        conn.close()
        assert await run("result = search_nodes('walnut')") == []
        second = await run(f"result = create_entities([{entity % 'marzipan'}])")
        assert "archived at " in second["results"][0]["shown_again"]
        return await run("result = search_nodes('marzipan')")

    assert [hit["name"] for hit in asyncio.run(scenario())] == ["box"]


def test_the_time_limit_of_the_sandbox_ends_a_call_to_a_hung_daemon(monkeypatch):
    folder = Path(tempfile.mkdtemp(prefix="em-hung-", dir="/tmp"))  # a socket path must be short
    monkeypatch.setenv("MEMORY_DB_SOCKET_PATH", str(folder / "s"))
    monkeypatch.setenv("MEMORY_DB_RESPONSE_TIMEOUT", "6")
    try:
        with socket.socket(socket.AF_UNIX) as hung:
            hung.bind(str(folder / "s"))
            hung.listen()
            started = time.monotonic()
            answer = CodeExecutor(timeout_seconds=1).execute(
                "result = search_nodes('x')", context=create_api_context()
            )
            took = time.monotonic() - started
    finally:
        shutil.rmtree(folder)
    assert "Timeout" in answer.error
    assert took < 4


# ---- commit ---------------------------------------------------------


def test_a_commit_keeps_other_writers_out_while_it_counts_versions(
    store, monkeypatch  # noqa: F811
):
    store.write("e", "first")
    compress = server.compress_data

    def meanwhile(data):
        if store.lock_is_free():
            store.write("e", "from another program")
        return compress(data)

    monkeypatch.setattr(server, "compress_data", meanwhile)
    assert versioning.commit("e", "a snapshot")["version"] == 2


def test_a_commit_loads_the_server_before_it_keeps_other_writers_out(
    store, monkeypatch  # noqa: F811
):
    """In a new process that takes seconds."""
    store.write("e", "first")
    load, free = builtins.__import__, []

    def loading(name, *how, **more):
        if name == "server":
            free.append(store.lock_is_free())
        return load(name, *how, **more)

    monkeypatch.setattr(builtins, "__import__", loading)
    versioning.commit("e", "a snapshot")
    assert free and all(free)
