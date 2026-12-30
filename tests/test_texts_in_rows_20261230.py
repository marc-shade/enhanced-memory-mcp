"""The two places of a text, repaired 2026-12-30.

An entry keeps its text packed in entities.compressed_data and as rows in the table
observations. A note imported from another node has only the rows. An entry that got a
corrected text still has the row of the old one, and before the new one.

Old faults, one or more tests for each (more on update_entity in
test_update_imported_note_20261230.py, on search_nodes in test_search_text_rows_20261230.py):
- A text added with update_entity made the other texts of an imported note vanish from search.
- detect_memory_conflicts passed over imported notes.
- The same old text showed a hidden imported note again, because the note counted as empty.
- The query of the prompt hook gave the oldest row, so a corrected note put its old text into
  prompts.

Gaps / not covered: the installed prompt hook itself is not run, only the query that it takes
from ops/recall_gate_sql.py, loaded in the same way. When that file cannot be loaded, the hook
uses a query of its own, which still gives the oldest row. An import that brought replaced
texts along cannot be told from one that did not: all rows of an imported note count as present.
"""

import json
import pickle
import sqlite3
import subprocess
import sys
import zlib
from pathlib import Path

import payload_codec
import pytest
import server
from api import memory as api_memory
from ops.recall_gate_sql import build_hook_gate_sql, verify_gate_rejects_ineligible
from _store_fixture import finish, store  # noqa: F401  (fixture)

OPS = Path(__file__).resolve().parent.parent / "ops"
TEXTS = ["Zinc roof plan", "Budget is open", "Ask the harbor office"]


def bring(store, name, *texts):  # noqa: F811
    """Store a note the way the import does: rows only, no packed text."""
    store.sql(
        "INSERT INTO entities (name, entity_type, tier) VALUES (?, 'note', 'reference')", name
    )
    for text in texts:
        store.sql(
            "INSERT INTO observations (entity_id, content) "
            "SELECT id, ? FROM entities WHERE name = ?",
            text,
            name,
        )


# ---- update_entity --------------------------------------------------------------------


def test_an_added_text_keeps_the_other_texts_of_an_imported_note(store):  # noqa: F811
    bring(store, "roof", *TEXTS)
    answer = api_memory.update_entity("roof", ["Start in May"])
    assert answer["observations_added"] == 1
    assert store.shown("roof") == {"roof": [*TEXTS, "Start in May"]}
    assert store.rows("roof") == [*TEXTS, "Start in May"]


def test_a_text_that_an_imported_note_has_is_not_added_again(store):  # noqa: F811
    bring(store, "roof", *TEXTS)
    answer = api_memory.update_entity("roof", [TEXTS[1]])
    assert (answer["observations_added"], answer["version_id"]) == (0, None)
    assert store.shown("roof") == {"roof": TEXTS}
    assert store.rows("roof") == TEXTS


def test_an_added_text_does_not_bring_a_replaced_one_back(store):  # noqa: F811
    store.write("roof", "Tin roof plan")
    store.write("roof", "Zinc roof plan")
    api_memory.update_entity("roof", ["Start in May"])
    assert store.shown("roof") == {"roof": ["Zinc roof plan", "Start in May"]}


# ---- a hidden imported note -----------------------------------------------------------


@pytest.mark.parametrize("way", ["daemon", "update_entity"])
def test_only_a_new_text_shows_a_hidden_imported_note_again(store, way):  # noqa: F811
    bring(store, "roof", *TEXTS)
    store.sql("UPDATE entities SET archived_at = CURRENT_TIMESTAMP")

    def write(*texts):
        if way == "update_entity":
            return api_memory.update_entity("roof", list(texts))
        entity = {"name": "roof", "entityType": "note", "observations": list(texts)}
        return store.db.create_entities([entity])["results"][0]

    same = write(*reversed(TEXTS))
    assert "shown_again" not in same and same["hidden"].startswith("not shown by search_nodes")
    assert store.shown("roof") == {}
    assert "archived at" in write("Start in May")["shown_again"]
    assert "Start in May" in store.shown("roof")["roof"]


# ---- detect_memory_conflicts ----------------------------------------------------------


def test_an_imported_note_is_compared_with_the_others(store):  # noqa: F811
    texts = ["the same long text for the comparison of all the entries", "HARBOR 2222 ZINC 1111 " * 3]
    store.write("twin_a", *texts)
    bring(store, "twin_b", *texts)
    bring(store, "blank_a")
    bring(store, "blank_b")
    answer = finish(server.detect_memory_conflicts.fn())
    assert answer["scanned"] == 2, "a note without any text is not compared"
    pairs = [{c["entity1"]["name"], c["entity2"]["name"]} for c in answer["conflicts"]]
    assert pairs == [{"twin_a", "twin_b"}]


# ---- the query of the prompt hook -----------------------------------------------------


@pytest.fixture
def hook(store):  # noqa: F811
    """hook(name): the text that the prompt hook may show of an entry, or None."""
    store.db.search_nodes("walnut", 1, "reader")  # makes the visibility tables

    def ask(name, visibility="cluster", include_name=True):
        entity = store.sql("SELECT id FROM entities WHERE name = ?", name)[0][0]
        store.sql(
            "INSERT OR REPLACE INTO entity_visibility (entity_id, visibility) VALUES (?, ?)",
            entity,
            visibility,
        )
        conn = sqlite3.connect(f"{store.path.as_uri()}?mode=ro", uri=True)
        try:
            gate = build_hook_gate_sql(conn, include_name=include_name)
            row = conn.execute(gate, (entity,)).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        assert row[0] is not None, "the hook expects no row, and not a row without a text"
        assert row[1:] == ((name,) if include_name else ())
        return row[0]

    return ask


@pytest.mark.parametrize("include_name", [True, False])
@pytest.mark.parametrize("origin", [True, False])
def test_the_prompt_hook_gets_the_corrected_text(store, hook, include_name, origin):  # noqa: F811
    store.write("harbor", "The port is 1111", "Ask Ann", origin="test")
    store.write("harbor", "Not true: The port is 1111. It is 2222", "Ask Ann", origin="test")
    if not origin:  # a store without this table has a query of its own
        store.sql("ALTER TABLE entity_origin RENAME TO entity_origin_away")
    assert store.rows("harbor")[0] == "The port is 1111", "the row of the old text stays"
    assert hook("harbor", include_name=include_name) == "Not true: The port is 1111. It is 2222"


def test_the_prompt_hook_shows_no_text_of_a_note_that_was_emptied(store, hook):  # noqa: F811
    store.write("harbor", "The port is 1111", origin="test")
    store.write("harbor", origin="test")
    assert store.shown("harbor") == {"harbor": []}
    assert hook("harbor") is None


def packed(texts):
    return {"name": "harbor", "type": "note", "observations": texts}


@pytest.mark.parametrize(
    "blob, text",
    [
        pytest.param(None, "old row", id="an imported note"),
        pytest.param(b"", "old row", id="no bytes"),
        pytest.param(b"no packed text", "old row", id="cannot be read"),
        pytest.param(zlib.compress(b"Note: old row, second row"), "old row", id="plain text"),
        pytest.param(payload_codec.encode_payload({"name": "x"}), "old row", id="no list of texts"),
        pytest.param(payload_codec.encode_payload(packed(["now"])), "now", id="json"),
        pytest.param(payload_codec.encode_payload(packed([" ", "now"])), "now", id="blank first"),
        pytest.param(payload_codec.encode_payload(packed([{"a": 1}])), "{'a': 1}", id="no string"),
        pytest.param(
            zlib.compress(b"\x01" + json.dumps(packed(["now"])).encode()), "now", id="0x01 json"
        ),
        pytest.param(zlib.compress(pickle.dumps(packed(["now"]))), "now", id="old pickle"),
    ],
)
def test_the_prompt_hook_reads_every_packed_form(store, hook, blob, text):  # noqa: F811
    bring(store, "harbor", "old row", "second row")
    store.sql("UPDATE entities SET compressed_data = ?", blob)
    assert hook("harbor") == text


@pytest.mark.parametrize(
    "why, visibility",
    [
        ("UPDATE entities SET archived_at = CURRENT_TIMESTAMP", "cluster"),
        ("UPDATE entities SET superseded_by = 7", "cluster"),
        ("UPDATE entities SET tier = 'quarantine'", "cluster"),
        ("UPDATE entities SET entity_type = 'Reasoning_Lesson/v1'", "cluster"),
        ("UPDATE entity_origin SET agent = 'unknown'", "cluster"),
        ("UPDATE entity_origin SET channel = 'external:paper'", "cluster"),
        ("UPDATE observations SET entity_id = 7", "cluster"),
        ("SELECT 1", "private"),
    ],
)
def test_the_prompt_hook_keeps_all_its_conditions(store, hook, why, visibility):  # noqa: F811
    store.write("harbor", "The port is 2222", origin="test")
    assert hook("harbor") == "The port is 2222"
    store.sql(why)
    assert hook("harbor", visibility) is None


def test_without_the_visibility_table_the_query_fails(store, hook):  # noqa: F811
    store.write("harbor", "The port is 2222", origin="test")
    assert hook("harbor") == "The port is 2222"
    store.sql("ALTER TABLE entity_visibility RENAME TO entity_visibility_away")
    conn = sqlite3.connect(store.path)
    try:
        with pytest.raises(sqlite3.OperationalError, match="no such table: entity_visibility"):
            conn.execute(build_hook_gate_sql(conn), (1,)).fetchone()
    finally:
        conn.close()
    assert verify_gate_rejects_ineligible()[0]


def test_the_query_loads_with_only_its_own_folder_on_the_path(store, hook, tmp_path):  # noqa: F811
    store.write("harbor", "The port is 1111", origin="test")
    store.write("harbor", "The port is 2222", origin="test")
    assert hook("harbor") == "The port is 2222"
    code = (
        "import sqlite3, sys; sys.path.insert(0, sys.argv[1]); "
        "from recall_gate_sql import build_hook_gate_sql as build; "
        "conn = sqlite3.connect(sys.argv[2] + '?mode=ro', uri=True); "
        "print(conn.execute(build(conn, include_name=True), (1,)).fetchone())"
    )
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(OPS), store.path.as_uri()],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert run.stdout.strip() == "('The port is 2222', 'harbor')", run.stderr
