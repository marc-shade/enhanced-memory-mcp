"""lesson_dedup: a re-stated lesson is folded into the earlier one, reversibly.

Real throwaway SQLite database. The Qdrant neighbor query is replaced by a
table of similarities, so every rule the sweep applies to a hit runs for real.

Gaps / not covered: no real Qdrant and no real embeddings, so nothing here says
0.90 is the right cutoff; the HTTP query function is covered only for its
"no point" answer against a local fake server.
"""

import json
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import lesson_dedup as ld  # noqa: E402

DDL = [
    """CREATE TABLE entities (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE,
       entity_type TEXT, tier TEXT DEFAULT 'working', archived_at TIMESTAMP, superseded_by INTEGER,
       valid_until TIMESTAMP, vector_indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
]


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "m.db"
    conn = sqlite3.connect(db)
    for stmt in DDL:
        conn.execute(stmt)
    conn.commit()
    conn.close()
    return db, tmp_path / "state"


def add(db, name, typ="reasoning_lesson/failure", **cols):
    conn = sqlite3.connect(db)
    eid = conn.execute("INSERT INTO entities (name, entity_type) VALUES (?, ?)", (name, typ)).lastrowid
    for k, v in cols.items():
        conn.execute(f"UPDATE entities SET {k} = ? WHERE id = ?", (v, eid))  # test-only column names
    conn.commit()
    conn.close()
    return eid


def sims(table, missing=()):
    """A neighbor function from {(a, b): score}; symmetric; honours the floor."""

    def query(eid, min_sim, top_k):
        if eid in missing:
            return None
        hits = []
        for (a, b), score in table.items():
            if eid in (a, b) and score >= min_sim:
                hits.append({"id": b if a == eid else a, "score": score})
        return sorted(hits, key=lambda h: -h["score"])[:top_k]

    return query


def col(db, eid, column="superseded_by"):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(f"SELECT {column} FROM entities WHERE id = ?", (eid,)).fetchone()[0]
    finally:
        conn.close()


def test_newer_restatement_is_folded_into_the_earlier_lesson(env):
    db, state = env
    a, b, c = add(db, "a"), add(db, "b"), add(db, "c")
    res = ld.run(db, sims({(a, b): 0.93, (a, c): 0.60}), state, apply=True)
    assert (res["checked"], res["absorbed"], res["unique"]) == (3, 1, 2)
    assert col(db, b) == a and col(db, b, "valid_until") is not None
    assert col(db, a) is None and col(db, c) is None
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT count FROM entity_reinforcement WHERE entity_id=?", (a,)).fetchone()[0] == 1
    conn.close()


def test_below_the_cutoff_nothing_is_folded(env):
    db, state = env
    a, b = add(db, "a"), add(db, "b")
    res = ld.run(db, sims({(a, b): 0.899}), state, min_sim=0.90, apply=True)
    assert res["absorbed"] == 0 and col(db, b) is None


def test_a_different_lesson_type_is_never_a_match(env):
    db, state = env
    a = add(db, "a", typ="reasoning_lesson/success")
    b = add(db, "b", typ="reasoning_lesson/failure")
    res = ld.run(db, sims({(a, b): 0.97}), state, apply=True)
    assert res["absorbed"] == 0 and col(db, b) is None


def test_only_live_lessons_absorb_and_non_lessons_are_ignored(env):
    db, state = env
    gone = add(db, "gone", archived_at="2026-11-01")
    held = add(db, "held", tier="quarantine")
    curated = add(db, "curated", typ="auto_memory/feedback")
    b = add(db, "b")
    res = ld.run(db, sims({(gone, b): 0.95, (held, b): 0.95, (curated, b): 0.95}), state, apply=True)
    assert res["absorbed"] == 0 and res["checked"] == 1  # only b is a live lesson
    assert col(db, b) is None and col(db, curated) is None


def test_a_chain_settles_on_a_live_lesson_never_on_a_folded_one(env):
    db, state = env
    a, b, c = add(db, "a"), add(db, "b"), add(db, "c")
    # c is closest to b, which is itself folded into a earlier in the same run.
    res = ld.run(db, sims({(a, b): 0.95, (b, c): 0.96, (a, c): 0.91}), state, apply=True)
    assert res["absorbed"] == 2
    assert col(db, b) == a and col(db, c) == a


def test_dry_run_reports_the_same_folds_and_writes_nothing(env):
    db, state = env
    a, b, c = add(db, "a"), add(db, "b"), add(db, "c")
    table = {(a, b): 0.95, (b, c): 0.96, (a, c): 0.91}
    before = Path(db).read_bytes()
    dry = ld.run(db, sims(table), state)
    assert dry["mode"] == "dry-run" and dry["absorbed"] == 2
    assert Path(db).read_bytes() == before and not state.exists()
    assert ld.run(db, sims(table), state, apply=True)["absorbed"] == dry["absorbed"]


def test_each_lesson_is_checked_once_and_a_missing_vector_is_retried(env):
    db, state = env
    a, b = add(db, "a"), add(db, "b")
    calls = []
    table = sims({(a, b): 0.95}, missing={b})

    def counting(eid, min_sim, top_k):
        calls.append(eid)
        return table(eid, min_sim, top_k)

    first = ld.run(db, counting, state, apply=True)
    assert (first["checked"], first["no_vector"], first["pending_after"]) == (1, 1, 1)
    calls.clear()
    second = ld.run(db, sims({(a, b): 0.95}), state, apply=True)  # b has a vector now
    assert second["checked"] == 1 and second["absorbed"] == 1 and col(db, b) == a
    third = ld.run(db, counting, state, apply=True)
    assert third["checked"] == 0 and calls == []


def test_lowering_the_cutoff_rechecks_lessons_found_unique_at_the_higher_one(env):
    db, state = env
    a, b = add(db, "a"), add(db, "b")
    table = {(a, b): 0.87}
    high = ld.run(db, sims(table), state, min_sim=0.90, apply=True)
    assert high["absorbed"] == 0 and high["pending_after"] == 0
    again = ld.run(db, sims(table), state, min_sim=0.90, apply=True)
    assert again["checked"] == 0  # same cutoff: nothing is due
    low = ld.run(db, sims(table), state, min_sim=0.85, apply=True)
    assert low["checked"] == 2 and low["absorbed"] == 1 and col(db, b) == a
    assert ld.run(db, sims(table), state, min_sim=0.85, apply=True)["checked"] == 0


def test_a_lesson_recorded_before_cutoffs_were_stored_is_checked_again(env):
    db, state = env
    a, b = add(db, "a"), add(db, "b")
    ld.run(db, sims({}), state, min_sim=0.90, apply=True)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE lesson_dedup_seen SET sim = NULL")  # rows written by the first version
    conn.commit()
    conn.close()
    res = ld.run(db, sims({(a, b): 0.87}), state, min_sim=0.85, apply=True)
    assert res["checked"] == 2 and res["absorbed"] == 1


def test_the_default_cutoff_is_the_one_the_operator_chose():
    assert ld.DEFAULT_MIN_SIM == 0.85


def test_every_mark_has_an_audit_line_whose_statement_undoes_it(env):
    db, state = env
    a, b = add(db, "a"), add(db, "b")
    ld.run(db, sims({(a, b): 0.95}), state, apply=True)
    lines = [json.loads(x) for x in (state / "lesson_dedup_audit.jsonl").read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["id"] == b and lines[0]["superseded_by"] == a
    conn = sqlite3.connect(db)
    conn.execute(lines[0]["reversal"], lines[0]["reversal_args"])
    conn.commit()
    conn.close()
    assert col(db, b) is None and col(db, b, "valid_until") is None and col(db, b, "vector_indexed_at") is None


def test_no_other_writer_hides_the_earlier_lesson_between_the_look_and_the_mark(env, monkeypatch):
    """Else each of the two lessons hides the other one, and no search shows the text."""
    db, state = env
    a = add(db, "a")
    ld.run(db, sims({}), state, apply=True)  # so that the next run writes nothing before the mark
    b = add(db, "b")
    connect, other_writer = sqlite3.connect, []

    class Overtaken(sqlite3.Connection):
        def execute(self, statement, *params):
            if statement.startswith("UPDATE entities SET superseded_by") and not other_writer:
                other = connect(db, timeout=0)
                try:
                    other.execute("UPDATE entities SET superseded_by = ? WHERE id = ?", (b, a))
                    other.commit()
                    other_writer.append("wrote")
                except sqlite3.OperationalError as exc:
                    other_writer.append(str(exc))
                finally:
                    other.close()
            return super().execute(statement, *params)

    monkeypatch.setattr(sqlite3, "connect", lambda *x, **k: connect(*x, **{**k, "factory": Overtaken}))
    assert ld.run(db, sims({(a, b): 0.95}), state, apply=True)["absorbed"] == 1
    assert other_writer == ["database is locked"]
    assert (col(db, a), col(db, b)) == (None, a)


def test_no_writer_waits_for_qdrant_and_a_lesson_hidden_meanwhile_is_left_alone(env):
    db, state = env
    a, b, c, d = (add(db, name) for name in "abcd")
    table = sims({(a, b): 0.95, (c, d): 0.95})

    def while_qdrant_answers(eid, min_sim, top_k):
        other = sqlite3.connect(db, timeout=0)  # refused at once when the sweep holds the lock
        if eid == d:
            other.execute("UPDATE entities SET superseded_by = 'by hand' WHERE id IN (?, ?)", (a, d))
            other.commit()
        else:
            other.execute("BEGIN IMMEDIATE")
        other.close()
        return table(eid, min_sim, top_k)

    res = ld.run(db, while_qdrant_answers, state, apply=True)
    assert (res["checked"], res["absorbed"], res["unique"]) == (2, 0, 2)  # b and c
    assert [col(db, eid) for eid in (a, b, c, d)] == ["by hand", None, None, "by hand"]


def test_a_bad_threshold_in_the_environment_is_refused(monkeypatch):
    monkeypatch.setenv("MEMORY_LESSON_DEDUP_MIN_SIM", "0.2")
    with pytest.raises(ld.DedupError):
        ld.min_sim_default()
    monkeypatch.setenv("MEMORY_LESSON_DEDUP_MIN_SIM", "0.88")
    assert ld.min_sim_default() == 0.88


def test_http_query_reports_a_missing_point_as_none_and_a_dead_server_as_an_error():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["query"] == 404:
                raw, status = b'{"status":{"error":"Not found"}}', 404
            else:
                raw = json.dumps({"result": {"points": [{"id": 3, "score": 0.91}]}}).encode()
                status = 200
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        q = ld.qdrant_neighbors(f"http://127.0.0.1:{srv.server_address[1]}", "c", timeout=2)
        assert q(404, 0.9, 5) is None
        assert q(5, 0.9, 5) == [{"id": 3, "score": 0.91}]
    finally:
        srv.shutdown()
    with pytest.raises(ld.DedupError):
        ld.qdrant_neighbors("http://127.0.0.1:1", "c", timeout=1)(5, 0.9, 5)
