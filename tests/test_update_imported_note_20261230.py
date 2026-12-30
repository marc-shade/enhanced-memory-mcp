"""update_entity keeps the texts of a note that has no packed text.

The import of notes from other nodes writes the text to the observations table and leaves
entities.compressed_data empty. update_entity built the new packed text from the empty one,
so the note held only the added line, and search no longer showed the texts of the import.

Run: python -m pytest -q tests/test_update_imported_note_20261230.py

Gaps / not covered: the import program itself is not run here; `_import_note` writes the
same two tables in the same way. The version history of an imported note starts with the
first added line, so no version holds the note as it was before.
"""

import sqlite3

import payload_codec
import pytest
import server
from api import memory as api_memory
from memory_db_service import MemoryDatabase

TEXTS = ["Zinc roof plan", "Budget is open", "Ask the harbor office"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "imported.db"
    monkeypatch.setenv("ENHANCED_MEMORY_DB_PATH", str(path))
    monkeypatch.delenv("ENHANCED_MEMORY_TRUST_LOCK", raising=False)
    monkeypatch.setattr(server, "DB_PATH", path)
    return MemoryDatabase(path), path


def _sql(path, statement, *params):
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(statement, params).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _import_note(path, name, texts):
    """Store a note the way the import does: rows only, no packed text."""
    _sql(
        path,
        "INSERT INTO entities (name, entity_type, tier) "
        "VALUES (?, 'auto_memory/project', 'reference')",
        name,
    )
    for text in texts:
        _sql(
            path,
            "INSERT INTO observations (entity_id, content) "
            "SELECT id, ? FROM entities WHERE name = ?",
            text,
            name,
        )


def _shown(db, name):
    answer = db.search_nodes(name, 10)
    assert answer["success"] is True, answer
    return {hit["name"]: hit["observations"] for hit in answer["results"]}[name]


def _rows(path, name):
    return [
        row[0]
        for row in _sql(
            path,
            "SELECT o.content FROM observations o JOIN entities e ON e.id = o.entity_id "
            "WHERE e.name = ? ORDER BY o.id",
            name,
        )
    ]


def _versions(path, name):
    return [
        payload_codec.decode_payload(row[0])["observations"]
        for row in _sql(
            path,
            "SELECT v.compressed_data FROM memory_versions v "
            "JOIN entities e ON e.id = v.entity_id WHERE e.name = ? ORDER BY v.id",
            name,
        )
    ]


def test_an_added_line_does_not_hide_the_imported_texts(store):
    db, path = store
    _import_note(path, "roof-plan", TEXTS)
    _import_note(path, "ferry-east", ["The ferry leaves at nine"])
    assert api_memory.update_entity("roof-plan", ["Paid in May"])["observations_added"] == 1
    everything = [*TEXTS, "Paid in May"]
    assert _shown(db, "roof-plan") == everything
    assert _rows(path, "roof-plan") == everything
    assert _versions(path, "roof-plan") == [everything]
    assert _sql(path, "SELECT entity_type FROM entities WHERE name = 'roof-plan'") == [
        ("auto_memory/project",)
    ]
    assert _shown(db, "ferry-east") == ["The ferry leaves at nine"]


def test_a_packed_text_of_zero_bytes_counts_as_none(store):
    db, path = store
    _import_note(path, "roof-plan", TEXTS)
    _sql(path, "UPDATE entities SET compressed_data = X'' WHERE name = 'roof-plan'")
    api_memory.update_entity("roof-plan", ["Paid in May"])
    assert _shown(db, "roof-plan") == [*TEXTS, "Paid in May"]


def test_a_packed_note_without_texts_does_not_get_an_old_row_back(store):
    db, path = store
    _import_note(path, "cleared-note", ["This was taken back"])
    _sql(
        path,
        "UPDATE entities SET compressed_data = ? WHERE name = 'cleared-note'",
        payload_codec.encode_payload({"observations": []}),
    )
    api_memory.update_entity("cleared-note", ["Start again"])
    assert _shown(db, "cleared-note") == ["Start again"]


def test_a_second_added_line_keeps_the_first_and_the_imported_texts(store):
    db, path = store
    _import_note(path, "roof-plan", TEXTS)
    api_memory.update_entity("roof-plan", ["Paid in May"])
    api_memory.update_entity("roof-plan", ["Done in June"])
    assert _shown(db, "roof-plan") == [*TEXTS, "Paid in May", "Done in June"]


def test_a_line_that_the_imported_note_holds_already_changes_nothing(store):
    db, path = store
    _import_note(path, "roof-plan", TEXTS)
    answer = api_memory.update_entity("roof-plan", ["Budget is open"])
    assert (answer["observations_added"], answer["version_id"]) == (0, None)
    assert _shown(db, "roof-plan") == TEXTS
    assert _rows(path, "roof-plan") == TEXTS
    assert _versions(path, "roof-plan") == []


def test_a_note_with_packed_text_does_not_get_a_replaced_row_back(store):
    db, path = store
    db.create_entities(
        [{"name": "tide-note", "entityType": "note", "observations": ["High tide is at six"]}]
    )
    before = _shown(db, "tide-note")
    _sql(
        path,
        "INSERT INTO observations (entity_id, content) "
        "SELECT id, 'High tide is at four' FROM entities WHERE name = 'tide-note'",
    )
    api_memory.update_entity("tide-note", ["Bring boots"])
    assert _shown(db, "tide-note") == [*before, "Bring boots"]
