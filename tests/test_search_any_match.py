"""search_nodes(match="any"): question-style queries must reach observations.

Measured 2026-11-12 on a staging copy of the real store: with the default
all-terms matching, 8 of 8 natural-language questions returned zero lexical
hits, so "fused" recall was dense-only without saying so.

Run: python -m pytest -q tests/test_search_any_match.py

Gaps / not covered: ranking quality on the real corpus (that is the job of
evals/memory_recall); only the English stopword list is exercised.
"""

import pytest

from memory_db_service import MemoryDatabase


@pytest.fixture
def db(tmp_path):
    d = MemoryDatabase(tmp_path / "any.db")
    d.create_entities(
        [
            {
                "name": "kettle-note",
                "entityType": "note",
                "observations": ["The copper kettle is recalibrated by the tide clerk."],
            },
            {
                "name": "ladder-note",
                "entityType": "note",
                "observations": ["The ladder is stored behind the boathouse."],
            },
        ]
    )
    return d


QUESTION = "Who recalibrates the copper kettle, and how often?"


def _names(resp):
    assert resp["success"] is True
    return [r["name"] for r in resp["results"]]


def test_default_search_falls_back_to_any_term_and_says_so(db):
    # Strict all-terms matching finds nothing for a question (no observation
    # holds every word). The default search used to return [] here; it now
    # retries with any-term matching and labels the response.
    resp = db.search_nodes(QUESTION, 5)
    assert _names(resp) == ["kettle-note"]
    assert resp["match"].startswith("any-term")


def test_a_strict_hit_is_not_labelled_as_a_fallback(db):
    resp = db.search_nodes("copper kettle", 5)
    assert _names(resp) == ["kettle-note"]
    assert "match" not in resp


def test_no_fallback_note_when_nothing_matches_at_all(db):
    resp = db.search_nodes("zeppelin marmalade quorum", 5)
    assert _names(resp) == []
    assert "match" not in resp


def test_single_term_query_does_not_fall_back(db):
    # One content term: strict and any-term are the same query.
    resp = db.search_nodes("zeppelin", 5)
    assert _names(resp) == [] and "match" not in resp


def test_any_terms_matching_finds_it_and_only_it(db):
    assert _names(db.search_nodes(QUESTION, 5, match="any")) == ["kettle-note"]


def test_any_mode_ranks_the_observation_matching_more_terms_first(db):
    db.create_entities(
        [
            {
                "name": "kettle-aside",
                "entityType": "note",
                "observations": ["A kettle was mentioned once in passing."],
            }
        ]
    )
    names = _names(db.search_nodes("copper kettle tide clerk", 5, match="any"))
    assert names[0] == "kettle-note" and "kettle-aside" in names


def test_a_query_of_only_stopwords_keeps_all_terms_behaviour(db):
    # Nothing to OR: must not degrade into matching every observation.
    assert _names(db.search_nodes("how is it", 5, match="any")) == []


def test_fts_operators_in_the_query_stay_inert_in_any_mode(db):
    names = _names(db.search_nodes('kettle NEAR "ladder" -copper *', 5, match="any"))
    assert set(names) == {"kettle-note", "ladder-note"}
