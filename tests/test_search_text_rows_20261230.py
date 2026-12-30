"""search_nodes shows the text of a note that has no packed text.

The import of notes from other nodes writes the text to the observations table and
leaves entities.compressed_data empty. Search found such a note and returned it with
`observations: []`, which reads like a note without content.

Run: python -m pytest -q tests/test_search_text_rows_20261230.py

Gaps / not covered: the import program itself is not run here; `_import_note` writes
the same two tables in the same way. Other readers of the packed text are not tested.
"""

import sqlite3

import pytest

import memory_db_service
import payload_codec
from memory_db_service import MemoryDatabase


def _import_note(path, name, texts):
    """Store a note the way the import does: rows only, no packed text."""
    with sqlite3.connect(path) as conn:
        eid = conn.execute(
            "INSERT INTO entities (name, entity_type, tier) VALUES (?, 'auto_memory/project', 'reference')",
            (name,),
        ).lastrowid
        conn.executemany(
            "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
            [(eid, text) for text in texts],
        )
    conn.close()


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "rows.db"
    return MemoryDatabase(path), path


def _found(db, query, limit=10):
    resp = db.search_nodes(query, limit)
    assert resp["success"] is True
    return {r["name"]: r["observations"] for r in resp["results"]}


def _write_during_search(monkeypatch, path, *statements):
    """Let another connection write once, after a search chose its notes and before it
    reads their text. Returns a list that holds True when the write was done."""
    connect = memory_db_service.connect_db
    written = []

    def write_once(statement):
        if written or not statement.startswith("SELECT content FROM observations"):
            return
        with sqlite3.connect(path) as other:
            for sql in statements:
                other.execute(sql)
        other.close()
        written.append(True)

    def watched(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(write_once)
        return conn

    monkeypatch.setattr(memory_db_service, "connect_db", watched)
    return written


def test_an_imported_note_found_by_name_shows_its_text_in_order(store):
    db, path = store
    texts = ["Zinc roof plan", "Budget is open", "Ask the harbor office"]
    _import_note(path, "roof-plan", texts)
    assert _found(db, "roof-plan")["roof-plan"] == texts


def test_an_imported_note_found_by_one_text_shows_all_its_texts(store):
    db, path = store
    texts = ["The lighthouse lamp was replaced", "Next check in spring"]
    _import_note(path, "coast-log", texts)
    assert _found(db, "lighthouse lamp") == {"coast-log": texts}


def test_two_imported_notes_keep_their_own_texts(store):
    db, path = store
    _import_note(path, "ferry-east", ["The ferry leaves at nine"])
    _import_note(path, "ferry-west", ["The ferry leaves at noon"])
    assert _found(db, "ferry leaves") == {
        "ferry-east": ["The ferry leaves at nine"],
        "ferry-west": ["The ferry leaves at noon"],
    }


def test_a_note_with_packed_text_does_not_show_a_replaced_text(store):
    db, path = store
    db.create_entities(
        [{"name": "tide-note", "entityType": "note", "observations": ["High tide is at six"]}]
    )
    before = _found(db, "tide-note")["tide-note"]
    assert "High tide is at six" in before
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO observations (entity_id, content) "
            "SELECT id, 'High tide is at four' FROM entities WHERE name = 'tide-note'"
        )
    conn.close()
    assert _found(db, "tide-note")["tide-note"] == before


def test_a_packed_note_without_texts_does_not_show_an_old_row(store):
    db, path = store
    _import_note(path, "cleared-note", ["This was taken back"])
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE entities SET compressed_data = ? WHERE name = 'cleared-note'",
            (payload_codec.encode_payload({"observations": []}),),
        )
    conn.close()
    assert _found(db, "cleared-note") == {"cleared-note": []}


def test_a_note_that_turns_private_during_a_search_does_not_show_its_new_text(
    store, monkeypatch
):
    db, path = store
    _import_note(path, "harbor-key", ["The harbor gate is open"])
    db._ensure_governance_tables()
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO entity_visibility (entity_id, visibility) "
            "SELECT id, 'public' FROM entities WHERE name = 'harbor-key'"
        )
    conn.close()

    written = _write_during_search(
        monkeypatch,
        path,
        "UPDATE entity_visibility SET visibility = 'private', owner_agent = 'alice'",
        "UPDATE observations SET content = 'The harbor code is secret'",
    )
    resp = db.search_nodes("harbor", 10, viewer_agent="bob")
    assert written == [True]
    assert [r["observations"] for r in resp["results"]] == [["The harbor gate is open"]]
    assert db.search_nodes("harbor", 10, viewer_agent="bob")["results"] == []


def test_a_search_counts_its_use_when_another_program_writes_meanwhile(store, monkeypatch):
    db, path = store
    _import_note(path, "count-me", ["Counted lines"])
    written = _write_during_search(
        monkeypatch, path, "UPDATE observations SET content = 'Counted lines, changed'"
    )
    resp = db.search_nodes("count-me", 5, count_access=True)
    assert written == [True]
    assert resp["success"] is True, resp
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT access_count FROM entities").fetchall() == [(1,)]
    conn.close()


def test_a_note_without_any_text_is_still_listed(store):
    db, path = store
    _import_note(path, "blank-page", [])
    assert _found(db, "blank-page") == {"blank-page": []}
