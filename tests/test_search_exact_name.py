"""search_nodes: an exact entity name is a lookup key, so that entity comes first.

Without this, entities whose notes only mention the name can fill the page and
push the named entity itself out of the results.

Run: python -m pytest -q tests/test_search_exact_name.py

Gaps / not covered: names that differ only in letter case (the match is exact);
ranking quality on the real corpus (that is the job of evals/memory_recall).
"""

import sqlite3

import pytest

from memory_db_service import MemoryDatabase

KEY = "harbor-crane"


@pytest.fixture
def db(tmp_path):
    d = MemoryDatabase(tmp_path / "exact.db")
    d.create_entities(
        [{"name": KEY, "entityType": "note", "observations": ["Lifts containers at the north pier."]}]
        + [
            {
                "name": f"log-{word}",
                "entityType": "note",
                "observations": [f"The {word} inspection mentions harbor-crane twice: harbor-crane."],
            }
            for word in ("autumn", "winter", "spring")
        ]
    )
    return d


def _names(resp):
    assert resp["success"] is True
    return [r["name"] for r in resp["results"]]


def test_the_named_entity_comes_first_when_mentions_fill_the_page(db):
    names = _names(db.search_nodes(KEY, 2))
    assert names[0] == KEY
    assert len(names) == 2


def test_the_named_entity_is_listed_once_and_the_mentions_stay(db):
    names = _names(db.search_nodes(KEY, 10))
    assert sorted(names) == ["harbor-crane", "log-autumn", "log-spring", "log-winter"]


def test_a_named_entity_that_also_matched_by_text_keeps_its_text_confidence(db):
    db.create_entities(
        [{"name": "tide-table", "entityType": "note", "observations": ["The tide-table hangs by the door."]}]
    )
    resp = db.search_nodes("tide-table", 5)
    assert _names(resp) == ["tide-table"]
    assert resp["results"][0]["confidence"] > 0.5


def test_a_replaced_entity_is_not_brought_back_by_its_exact_name(db):
    with sqlite3.connect(db.db_path) as con:
        columns = {row[1] for row in con.execute("PRAGMA table_info(entities)")}
        assert "superseded_by" in columns
        con.execute(
            "UPDATE entities SET superseded_by = (SELECT id FROM entities WHERE name = 'log-winter') WHERE name = ?",
            (KEY,),
        )
    assert KEY not in _names(db.search_nodes(KEY, 10))


def test_a_scoped_viewer_does_not_get_a_private_entity_by_its_exact_name(db):
    assert KEY not in _names(db.search_nodes(KEY, 10, viewer_agent="visitor"))
