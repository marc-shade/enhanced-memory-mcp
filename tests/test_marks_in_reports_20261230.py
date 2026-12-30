"""What the two reports say about the marks, which kind of session id the three search tools send, and two
faults that no test noticed (second review of 2026-12-30: deliberate faults 13 and 21).

The marks come from the real scorer and the real learner on a made-up store, the reports from their own
build and render functions.
Gaps / not covered: the search tools are called directly, not over HTTP, and with a client that only
records; what a real store prints was looked at by hand on copies.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from ops import citation_feedback as cf  # noqa: E402
from ops import memory_compounding_report as mcr  # noqa: E402
from ops import memory_observability_report as mor  # noqa: E402
from ops import retrieval_log as rl  # noqa: E402
from ops import take_back_marks as tbm  # noqa: E402
from test_marks_and_session_ids_20261230 import CHAT_VARS, FILLER, _gate_world, _store, _words  # noqa: E402

HONEST = "the answer is on the subject of the note; no proof that the note was used"


# --- the main report ----------------------------------------------------------------------------------


def _learn(world: dict, tmp_path: Path, **kw) -> dict:
    """One cycle of the real learner. Its status file is where the report finds the scorer's last result."""
    pytest.importorskip("numpy")
    from neural_controller.shadow_daemon import run_cycle

    state = tmp_path / "state/neural_controller"
    small = {"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 1}
    assert run_cycle(state_dir=state, shadow_log=tmp_path / "no-shadow.jsonl", cfg=small, **world, **kw)["ok"]
    return json.loads((state / "shadow_status.json").read_text(encoding="utf-8"))


def _main_report(world: dict, tmp_path: Path) -> tuple[dict, str]:
    absent = ("recall_shadow_log", "md_dir", "hindsight_dir", "repo_root", "work_tmp", "forgetting_audit_path")
    rep = mor.build_observability_report(
        db_path=world["db_path"], state_dir=tmp_path / "state", recall_gate_ledger=world["ledger_path"],
        probe_hindsight=False, **{name: tmp_path / "absent" / name for name in absent},
    )  # fmt: skip
    return rep, mor.render_report(rep)


def _add_older_marks(world: dict, count: int = 5) -> None:
    for i in range(count):
        rl.record_utility(
            f"old-chat-{i}", 2, entity_name="inject-00", cited=True, utility_score=1.0, evidence="matched=3/9:a,b,c",
            source="recall_gate_transcript", db_path=str(world["db_path"]), record_gate_retrieval=True,
        )


def _fifteen_of_twenty(i: int) -> list[str]:
    return [_words("inject", i)] if i < 15 else [FILLER]


def test_the_report_shows_the_marks_beside_the_chance_rate_of_the_last_run(tmp_path):
    world = _gate_world(tmp_path, _fifteen_of_twenty)
    run = _learn(world, tmp_path)["citation_feedback"]
    rep, text = _main_report(world, tmp_path)
    assert (run["evaluated"], run["cited"], run["chance_rate"], run["told_apart"], run["marks_held_back"]) == (20, 15, 0.0, True, 0)
    assert "marks=20 answer_on_subject_of_note=15 (75.0%)" in text and "older" not in text
    assert "answer_on_subject_of_note=15/20 (75.0%) chance_rate=0.0% (notes that the gate never named) told_apart=True marks_held_back=0" in text
    assert "cited=15 (search=0, recall_gate=15)" in text and "matched=20/20" in text
    assert HONEST in text and "citation_rate" not in text
    assert rep["enhanced_memory"]["retrieval_utility"]["mark_means"] == HONEST


def test_older_marks_are_not_counted_and_there_is_no_rate_beside_them(tmp_path):
    world = _gate_world(tmp_path, _fifteen_of_twenty)
    _add_older_marks(world)
    rep, text = _main_report(world, tmp_path)  # after the install, before the first cycle of the learner
    ru, log = rep["enhanced_memory"]["retrieval_utility"], rep["enhanced_memory"]["retrieval_log"]
    assert (ru["status"], ru["total_rows"], ru["cited_rows"], ru["older_marks_not_counted"]) == ("empty", 0, 0, 5)
    assert "no marks: the learner has written no status file" in text and "older marks, not counted: 5" in text
    assert (log["cited_rows"], log["older_marks_not_counted"], log["recent_7d"]["older_marks_not_counted"]) == (0, 5, 5)

    _learn(world, tmp_path)
    rep, text = _main_report(world, tmp_path)
    ru, log = rep["enhanced_memory"]["retrieval_utility"], rep["enhanced_memory"]["retrieval_log"]
    assert (ru["total_rows"], ru["cited_rows"], ru["older_marks_not_counted"]) == (20, 15, 5)
    assert ru["citation_rate"] is None and ru["mean_utility_score"] is None
    assert ru["by_source"] == {"recall_gate_transcript": {"rows": 20, "cited": 15}}
    assert "answer_on_subject_of_note=15 (no rate: an older mark keeps its place" in text
    assert "answer_on_subject_of_note=15/20 (75.0%)" in text  # the scorer's own figure is there
    assert (log["cited_recall_gate_rows"], log["older_marks_not_counted"]) == (15, 5)
    assert "cited=15 (search=0, recall_gate=15) older_marks_not_counted=5" in text and "(older marks included)" in text


@pytest.mark.parametrize("older", [0, 5])
def test_the_report_says_that_the_marks_were_held_back(tmp_path, older):
    others = " ".join(_words("free", j) for j in range(10))  # every answer fits every note
    world = _gate_world(tmp_path, lambda i: [_words("inject", i) + " " + others])
    _add_older_marks(world, older)
    _learn(world, tmp_path)
    rep, text = _main_report(world, tmp_path)
    ru = rep["enhanced_memory"]["retrieval_utility"]
    assert (ru["status"], ru["total_rows"], ru["older_marks_not_counted"]) == ("empty", 0, older)
    assert "no marks: the last run of the scorer held all 20 back" in text
    assert "chance_rate=100.0%" in text and "told_apart=False marks_held_back=20" in text
    assert ("older marks, not counted: 5" in text) is (older > 0)
    if not older:
        assert rep["citation_coverage"]["reason"] == ru["reason"]


def test_a_store_with_only_a_part_of_the_marks_of_a_run_gives_no_rate(tmp_path):
    world = _gate_world(tmp_path, _fifteen_of_twenty)
    _learn(world, tmp_path)
    conn = sqlite3.connect(world["db_path"])
    conn.execute("DELETE FROM retrieval_utility WHERE cited = 1 AND id > 5")  # what a take-back can leave
    conn.commit()
    conn.close()
    rep, text = _main_report(world, tmp_path)
    assert rep["enhanced_memory"]["retrieval_utility"]["citation_rate"] is None
    assert "marks=10 answer_on_subject_of_note=5 (no rate: the last run of the scorer scored 20 injections)" in text


def test_a_run_that_found_nothing_to_score_is_named_as_the_reason(tmp_path):
    world = _gate_world(tmp_path, _fifteen_of_twenty)
    for path in world["transcript_roots"][0].glob("*.jsonl"):
        path.unlink()
    _learn(world, tmp_path)
    assert "no marks: the last run of the scorer found no injection that it could score" in _main_report(world, tmp_path)[1]


def test_the_learner_keeps_the_last_result_in_a_cycle_without_the_scorer(tmp_path):
    world = _gate_world(tmp_path, _fifteen_of_twenty)
    first = _learn(world, tmp_path)["citation_feedback"]  # the first cycle writes the status file at another place
    second = _learn(world, tmp_path)["citation_feedback"]
    assert second["ts"] > first["ts"] and first["cited"] == second["cited"] == 15
    assert _learn(world, tmp_path, skip_citation_feedback=True)["citation_feedback"] == second


@pytest.mark.parametrize(
    "content, reason",
    [("{", "status file of the learner: JSONDecodeError"), ("[1]", "has stored no result"), ('{"ts": "x"}', "has stored no result")],
)
def test_a_status_file_without_a_result_does_not_stop_the_report(tmp_path, content, reason):
    world = _gate_world(tmp_path, _fifteen_of_twenty)
    (tmp_path / "state/neural_controller").mkdir(parents=True)
    (tmp_path / "state/neural_controller/shadow_status.json").write_text(content)
    assert reason in _main_report(world, tmp_path)[1]


# --- the compounding report ---------------------------------------------------------------------------


def _compounding(db: Path, tmp_path: Path, monkeypatch) -> tuple[dict, str]:
    monkeypatch.setenv("ENHANCED_MEMORY_DB_PATH", str(db))
    monkeypatch.setenv("MEMORY_MD_DIR", str(tmp_path / "no-notes"))
    rep = mcr.build_report()
    return rep["compounding_metric"], mcr.render(rep)


def _log(db: Path, rows: int, days: int, source: str, cited: int) -> None:
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    conn = sqlite3.connect(db)
    conn.executemany(
        "INSERT INTO retrieval_log (session_id, session_id_source, query, entity_id, rank, source, retrieved_at, cited) "
        "VALUES ('c', 'chat', ?, ?, 0, ?, ?, ?)",
        [(f"for {source}", i + 1, source, (start + timedelta(days=i % days)).isoformat(), cited) for i in range(rows)],
    )
    conn.commit()
    conn.close()


def _store_with_notes(tmp_path: Path) -> Path:
    db = tmp_path / "memory.db"
    conn = _store(db)
    conn.executemany("INSERT INTO entities (name, entity_type) VALUES (?, 'note')", [(f"n{i}",) for i in range(80)])
    conn.commit()
    conn.close()
    rl.init_schema(str(db))
    return db


def test_a_store_without_a_search_has_no_compounding_rate(tmp_path, monkeypatch):
    db = _store_with_notes(tmp_path)
    _log(db, rows=60, days=10, source="recall_gate", cited=1)
    metric, text = _compounding(db, tmp_path, monkeypatch)
    assert metric["status"] == "unavailable" and "no row of a search" in text
    assert "resurfacing_rate=" not in text


@pytest.mark.parametrize("days, status", [(8, "available"), (3, "insufficient_data")])
def test_the_gate_rows_change_no_figure_of_the_compounding_report(tmp_path, monkeypatch, days, status):
    db = _store_with_notes(tmp_path)
    _log(db, rows=40, days=days, source="search_nodes", cited=0)
    before, text = _compounding(db, tmp_path, monkeypatch)
    _log(db, rows=60, days=20, source="recall_gate", cited=1)  # more days, more notes, all marked
    assert _compounding(db, tmp_path, monkeypatch) == (before, text)
    assert (before["status"], before["logged_retrievals"], before["distinct_entities"]) == (status, 40, 40)
    assert before["distinct_days"] == before["days_resurfacing_prior_memory"] == days
    assert f"marked searches: 0 of 40 (a mark says: {HONEST})" in text
    assert "never wired" not in text and "hit_utility" not in text


# --- the kind of the session id -----------------------------------------------------------------------


@pytest.fixture
def sent(monkeypatch, tmp_path):
    """What the search tools send, in a process that knows only the id of a connection."""
    import semantic_vector_tools as svt

    for var in CHAT_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MCP_SESSION_ID", "conn-7")
    monkeypatch.setenv("EM_NEURAL_STATE_DIR", str(tmp_path / "neural"))
    calls: dict[str, tuple] = {}

    async def lexical(query, limit=10, viewer_agent=None, scope=None, match=None, *, session_id=None, session_id_source=None):
        calls["lexical"] = (session_id, session_id_source)
        return {"success": True, "results": []}

    async def dense(db_path, query, limit=5, viewer_agent=None, scope=None, *, include_superseded=False, session_id=None, session_id_source=None):
        calls["dense"] = (session_id, session_id_source)
        return json.dumps({"query": query, "results": []})

    monkeypatch.setattr(svt, "semantic_recall_json", dense)
    calls["client"] = lexical
    return calls


class _App:
    """Keeps the functions that a module registers as tools."""

    def __init__(self):
        self.tools = {}

    def tool(self):
        return lambda fn: self.tools.setdefault(fn.__name__, fn)


def test_search_nodes_sends_the_kind_of_the_session_id(sent, monkeypatch):
    import server

    monkeypatch.setattr(server.memory_client, "search_nodes", sent["client"])
    out = asyncio.run(getattr(server.search_nodes, "fn", server.search_nodes)(query="kestrel"))
    assert out["count"] == 0 and sent["lexical"] == ("conn-7", "connection")


@pytest.mark.parametrize("name", ["semantic_recall", "hybrid_recall"])
def test_the_fused_searches_send_the_kind_of_the_session_id_on_both_paths(sent, tmp_path, name):
    from hybrid_recall_tools import register_hybrid_recall_tools
    from semantic_vector_tools import register_semantic_vector_tools

    db, app = tmp_path / "memory.db", _App()
    _store(db).close()
    register = {"semantic_recall": register_semantic_vector_tools, "hybrid_recall": register_hybrid_recall_tools}[name]
    register(app, db, sent["client"])
    asyncio.run(app.tools[name](query="kestrel"))
    assert sent["lexical"] == sent["dense"] == ("conn-7", "connection")


# --- which gate rows are deleted, and their time ------------------------------------------------------


def test_take_back_removes_the_gate_row_of_a_note_that_has_a_new_mark_in_another_chat(tmp_path):
    world = _gate_world(tmp_path, lambda i: [_words("inject", i)])
    cf.evaluate_ledger(**world, apply=True)
    _add_older_marks(world)  # on the note of chat-00, in five other chats
    db = world["db_path"]

    def rows() -> list:
        conn = sqlite3.connect(db)
        try:
            return conn.execute("SELECT session_id FROM retrieval_log WHERE entity_id = 2 ORDER BY session_id").fetchall()
        finally:
            conn.close()

    assert rows() == [("chat-00",)] + [(f"old-chat-{i}",) for i in range(5)]
    assert tbm.main(["--db", str(db), "--apply", "--backup", str(tmp_path / "back.db")]) == 0
    assert rows() == [("chat-00",)]


def test_a_gate_row_has_the_time_of_the_injection(tmp_path):
    world = _gate_world(tmp_path, lambda i: [_words("inject", i)])
    cf.evaluate_ledger(**world, apply=True)
    conn = sqlite3.connect(world["db_path"])
    times = conn.execute("SELECT DISTINCT source, retrieved_at FROM retrieval_log").fetchall()
    conn.close()
    assert times == [("recall_gate", "2026-12-29T10:00:00+00:00")]
