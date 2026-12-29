"""The visibility check and the optional Q ranking use one database file: a hidden entry must not come back through the ranking.

Gaps / not covered: only hybrid_search is asked here, with made-up rankings; no Qdrant, no embedding.
"""

import asyncio
import sqlite3
from pathlib import Path

import pytest

import goal_outcomes
import hybrid_recall_tools as hrt

NAMES = ["plain_one", "hidden_star", "plain_two", "old_one"]


async def _lex(q, n):
    return list(NAMES), None, {}


async def _den(q, n):
    return list(NAMES), None, {name: {"score": 0.9 - i * 0.02} for i, name in enumerate(NAMES)}


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Four entries; the best Q value belongs to one that is hidden."""
    path = tmp_path / "memory.db"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, tier TEXT, archived_at TEXT, superseded_by INTEGER)"
    )
    con.executemany(
        "INSERT INTO entities (id, name, tier, archived_at, superseded_by) VALUES (?, ?, ?, NULL, ?)",
        [(1, "plain_one", "reference", None), (2, "hidden_star", "quarantine", None),
         (3, "plain_two", None, None), (4, "old_one", "reference", 1)],
    )
    con.commit()
    con.close()
    for i in range(5):
        goal_outcomes.record_goal_outcome(
            path, goal_id=f"g-{i}", title="solved", status="succeeded", score=1.0,
            linked_entities=["hidden_star", "plain_two"], use_memrl=True,
        )
    return path


def _names(out):
    return [r["name"] for r in out["results"]]


def test_a_hidden_entry_with_the_best_q_value_stays_out(db: Path) -> None:
    out = asyncio.run(
        hrt.hybrid_search("q", 4, _lex, _den, use_memrl=True, db_path=db, memrl_lambda=0.9, sim_threshold=0.1)
    )
    assert "error" not in out
    assert out["fusion"].endswith("+memrl(lambda=0.9)")
    assert _names(out) == ["plain_two", "plain_one"]


def test_the_switch_off_keeps_the_same_visible_entries_in_plain_order(db: Path) -> None:
    out = asyncio.run(hrt.hybrid_search("q", 4, _lex, _den, use_memrl=False, db_path=db))
    assert out["fusion"] == "rrf(k=60)"
    assert _names(out) == ["plain_one", "plain_two"]


def test_superseded_entries_return_only_when_asked_for(db: Path) -> None:
    out = asyncio.run(
        hrt.hybrid_search("q", 4, _lex, _den, use_memrl=False, db_path=db, include_superseded=True)
    )
    assert _names(out) == ["plain_one", "plain_two", "old_one"]


def test_a_missing_file_gives_an_error_and_no_names(tmp_path: Path) -> None:
    out = asyncio.run(hrt.hybrid_search("q", 4, _lex, _den, use_memrl=True, db_path=tmp_path / "gone.db"))
    assert out["results"] == []
    assert out["error"].startswith("visibility check failed")
