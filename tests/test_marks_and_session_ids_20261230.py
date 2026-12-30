"""Tests for the repair of the measuring part (review of 2026-12-30): which rows count as a chat session,
where a chat id may come from, the old retrieval_log table, a log that cannot be written, and citation
marks that are limited and compared with chance.

Gaps / not covered: no running HTTP or stdio server (the memory service is started in a process of its
own, but called directly); the rates on real transcripts are measured in ops/citation_feedback.py.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import memory_db_service as mdb  # noqa: E402
from ops import citation_feedback as cf  # noqa: E402
from ops import memory_compounding_report as mcr  # noqa: E402
from ops import retrieval_log as rl  # noqa: E402
from ops import take_back_marks as tbm  # noqa: E402

CHAT_VARS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "CODEX_THREAD_ID")
OLD_TABLE = """
CREATE TABLE retrieval_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, query TEXT, entity_id INTEGER NOT NULL,
    rank INTEGER, source TEXT, retrieved_at TIMESTAMP NOT NULL, cited INTEGER NOT NULL DEFAULT 0
);
INSERT INTO retrieval_log (session_id, query, entity_id, rank, source, retrieved_at)
VALUES ('unknown', 'an older row', 1, 0, 'search_nodes', '2026-12-01T00:00:00+00:00');
"""


def _store(path: Path) -> sqlite3.Connection:
    """A store with one note 'reference-kestrel-pin' (id 1) and no log table."""
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working', compressed_data BLOB, original_size INTEGER DEFAULT 0,
            compressed_size INTEGER DEFAULT 0, compression_ratio REAL DEFAULT 1.0, checksum TEXT,
            access_count INTEGER DEFAULT 0, created_at TIMESTAMP DEFAULT '2026-01-01T00:00:00+00:00',
            last_accessed TIMESTAMP DEFAULT '2026-01-01T00:00:00+00:00', archived_at TIMESTAMP,
            superseded_by INTEGER, pinned INTEGER DEFAULT 0
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER NOT NULL, content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO entities (name, entity_type) VALUES ('reference-kestrel-pin', 'auto_memory/reference');
        INSERT INTO observations (entity_id, content) VALUES (1, 'Kestrel pin uses port 19442.');
        """
    )
    conn.commit()
    return conn


def _search(db: Path, **extra) -> dict:
    svc = mdb.MemoryDBServer(str(db.parent / "mem.sock"), db)
    return svc._dispatch("search_nodes", {"query": "reference-kestrel-pin", "limit": 5, **extra})


# --- which rows count as a session ------------------------------------------------------------------


def _log_many_days(conn: sqlite3.Connection, session_of, source_of, label_of) -> None:
    """45 rows over 10 days on 45 notes: enough for the report to call its rate 'available', also without a third."""
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    for i in range(45):
        conn.execute(
            "INSERT INTO retrieval_log (session_id, session_id_source, query, entity_id, rank, source, retrieved_at) "
            "VALUES (?, ?, 'q', ?, 0, ?, ?)",
            (session_of(i), label_of(i), i + 1, source_of(i), (start + timedelta(days=i % 10)).isoformat()),
        )
    conn.commit()


@pytest.mark.parametrize("chat_searches", [0, 2])
def test_compounding_report_counts_only_searches_with_a_chat_id(tmp_path, monkeypatch, chat_searches):
    db = tmp_path / "memory.db"
    conn = _store(db)
    rl.init_schema(str(db))
    conn.executemany(
        "INSERT INTO entities (name, entity_type) VALUES (?, 'auto_memory/reference')", [(f"n{i}",) for i in range(50)]
    )
    # A third each: no id, a connection id (new for each call), and rows that the citation job wrote.
    kinds = [("unknown", "search_nodes", "none"), ("conn", "search_nodes", "connection"), ("gate", "recall_gate", "chat")]
    _log_many_days(
        conn,
        lambda i: "unknown" if i % 3 == 0 else f"{kinds[i % 3][0]}-{i}",
        lambda i: kinds[i % 3][1],
        lambda i: kinds[i % 3][2],
    )
    for i in range(chat_searches):
        rl.log_retrieval(f"chat-{i}", "q", [1], "search_nodes", str(db), session_id_source="chat")
    conn.close()

    monkeypatch.setenv("ENHANCED_MEMORY_DB_PATH", str(db))
    monkeypatch.setenv("MEMORY_MD_DIR", str(tmp_path / "no-notes"))
    report = mcr.build_report()
    metric, text = report["compounding_metric"], mcr.render(report)
    assert metric["status"] == "available"
    assert metric["distinct_sessions"] == metric["sessions_resurfacing_prior_memory"] == chat_searches
    assert metric["session_id_degenerate"] is (chat_searches == 0)
    assert ("session-based rate DEGENERATE" in text) is (chat_searches == 0)
    assert (f"({chat_searches}/{chat_searches} sessions)" in text) is (chat_searches > 0)


def test_compounding_report_on_a_store_without_the_column(tmp_path):
    conn = _store(tmp_path / "memory.db")
    conn.executescript(OLD_TABLE)
    conn.execute("UPDATE retrieval_log SET session_id='no-label'")
    metric = mcr.true_compounding_metric(conn)
    conn.close()
    assert metric["session_id_degenerate"] is True and metric["distinct_sessions"] == 0


# --- where a chat id may come from ------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sse", "streamable-http", "http", "Streamable-HTTP"])
def test_a_shared_http_server_never_takes_a_chat_id_from_its_own_environment(monkeypatch, mode):
    for var in CHAT_VARS:
        monkeypatch.setenv(var, "chat-of-the-shell-that-started-the-server")
    monkeypatch.setenv("MCP_TRANSPORT", mode)
    monkeypatch.delenv("MCP_SESSION_ID", raising=False)
    assert rl.resolve_session_identity() == ("unknown", "none")
    assert rl.resolve_session_identity("sent-by-the-caller", "chat") == ("sent-by-the-caller", "chat")


@pytest.mark.parametrize("mode", [None, "stdio"])
def test_a_stdio_server_knows_the_claude_code_chat(monkeypatch, mode):
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)
    if mode:
        monkeypatch.setenv("MCP_TRANSPORT", mode)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "claude-code-chat")
    assert rl.resolve_session_identity() == ("claude-code-chat", "chat")


def test_the_memory_service_logs_only_what_the_caller_sent_and_does_not_load_fastmcp(tmp_path):
    db = tmp_path / "memory.db"
    _store(db).close()
    script = (
        "import sys, json, sqlite3, pathlib, memory_db_service as mdb\n"
        "db = pathlib.Path(sys.argv[1])\n"
        "svc = mdb.MemoryDBServer(str(db.parent / 'mem.sock'), db)\n"
        "ask = {'query': 'reference-kestrel-pin', 'limit': 5}\n"
        "ok = [svc._dispatch('search_nodes', ask)['success'],\n"
        "      svc._dispatch('search_nodes', {**ask, 'session_id': 's-1', 'session_id_source': 'connection'})['success']]\n"
        "rows = sqlite3.connect(db).execute('SELECT session_id, session_id_source FROM retrieval_log ORDER BY id').fetchall()\n"
        "print(json.dumps([ok, rows, 'fastmcp' in sys.modules]))\n"
    )
    rl.init_schema(str(db))
    env = {k: v for k, v in os.environ.items() if k != "MCP_TRANSPORT"}
    env.update({var: "chat-of-somebody-else" for var in CHAT_VARS}, MCP_SESSION_ID="conn-of-somebody-else")
    out = subprocess.run(
        [sys.executable, "-B", "-c", script, str(db)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr[-2000:]
    ok, rows, fastmcp_loaded = json.loads(out.stdout.strip().splitlines()[-1])
    assert ok == [True, True]
    assert rows == [["unknown", "none"], ["s-1", "connection"]]
    assert fastmcp_loaded is False


# --- the old table and a log that cannot be written ---------------------------------------------------


def test_a_search_adds_the_column_to_the_old_table_and_is_logged(tmp_path):
    db = tmp_path / "memory.db"
    conn = _store(db)
    conn.executescript(OLD_TABLE)
    assert _search(db, session_id="chat-1", session_id_source="chat")["success"] is True
    rows = conn.execute("SELECT session_id, session_id_source, entity_id FROM retrieval_log ORDER BY id").fetchall()
    conn.close()
    assert rows == [("unknown", None, 1), ("chat-1", "chat", 1)]


def test_a_writer_that_loses_the_race_for_the_new_column_still_logs(tmp_path):
    db = tmp_path / "memory.db"
    conn = _store(db)
    conn.executescript(OLD_TABLE)
    altered = []

    class Late:
        """The connection of the slower writer: between its look and its ALTER another one adds the column."""

        def execute(self, sql, *args):
            if sql.startswith("ALTER"):
                altered.append(sql)
            result = conn.execute(sql, *args)
            if sql.startswith("PRAGMA table_info"):
                result = result.fetchall()
                other = sqlite3.connect(db)
                other.execute("ALTER TABLE retrieval_log ADD COLUMN session_id_source TEXT")
                other.commit()
                other.close()
            return result

    rl._ensure_session_source_column(Late())
    assert len(altered) == 1  # it did try, and lost
    assert rl.log_retrieval("chat-1", "q", [1], "search_nodes", str(db), session_id_source="chat") == 1
    assert conn.execute("SELECT session_id_source FROM retrieval_log").fetchall() == [(None,), ("chat",)]
    conn.close()


def test_the_first_failed_log_write_of_a_process_is_a_warning(tmp_path, monkeypatch, caplog):
    db = tmp_path / "memory.db"
    conn = _store(db)
    conn.execute("CREATE TABLE retrieval_log (id INTEGER PRIMARY KEY, session_id TEXT)")  # a write must fail
    conn.commit()
    conn.close()
    monkeypatch.setattr(rl, "_log_failure_told", False)
    with caplog.at_level(logging.DEBUG, logger=rl.logger.name):
        answers = [_search(db) for _ in range(3)]
    assert all(a["success"] and len(a["results"]) == 1 for a in answers)
    told = [r for r in caplog.records if r.name == rl.logger.name and "write failed" in r.getMessage()]
    assert [r.levelno for r in told] == [logging.WARNING, logging.DEBUG, logging.DEBUG]
    assert "OperationalError" in told[0].getMessage() and "kestrel" not in caplog.text


# --- marks that are limited and compared with chance --------------------------------------------------


def _words(kind: str, i: int) -> str:
    return " ".join(f"{kind}word{i:02d}{c}" for c in "abc")


def _gate_world(tmp_path: Path, answer_of, *, sessions: int = 20, free_notes: int = 10) -> dict:
    """`sessions` chats with one injected note each, and `free_notes` notes that the gate never named."""
    db, ledger, tdir = tmp_path / "memory.db", tmp_path / "ledger.jsonl", tmp_path / "transcripts"
    tdir.mkdir()
    conn = _store(db)
    conn.execute("DELETE FROM entities")
    lines = []
    for kind, count in (("inject", sessions), ("free", free_notes)):
        for i in range(count):
            cur = conn.execute(
                "INSERT INTO entities (name, entity_type) VALUES (?, 'auto_memory/reference')", (f"{kind}-{i:02d}",)
            )
            conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (cur.lastrowid, _words(kind, i)))
    for i in range(sessions):
        lines.append({"ts": "2026-12-29T10:00:00Z", "decision": "inject", "session_id": f"chat-{i:02d}", "name": f"inject-{i:02d}"})
        turns = [
            {"timestamp": f"2026-12-29T10:{m:02d}:00Z", "role": "assistant", "content": t}
            for m, t in enumerate(answer_of(i), start=1)
        ]
        (tdir / f"chat-{i:02d}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns), encoding="utf-8")
    ledger.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    conn.commit()
    conn.close()
    rl.init_schema(str(db))
    return {"db_path": db, "ledger_path": ledger, "transcript_roots": (tdir,)}


def _stored(db: Path) -> tuple[list, list]:
    conn = sqlite3.connect(db)
    try:
        return (
            conn.execute("SELECT entity_name, cited, evidence FROM retrieval_utility ORDER BY entity_name").fetchall(),
            conn.execute("SELECT session_id, source, cited FROM retrieval_log ORDER BY session_id").fetchall(),
        )
    finally:
        conn.close()


FILLER = "plain text without any of the terms. " * 100  # 3,700 characters


def test_only_the_first_characters_after_the_injection_are_scored(tmp_path):
    # 15 chats use the note at once, 5 only after a long answer about something else.
    world = _gate_world(tmp_path, lambda i: [_words("inject", i)] if i < 15 else [FILLER, _words("inject", i)])
    report = cf.evaluate_ledger(**world, apply=True)
    assert (report["evaluated"], report["cited"], report["citation_rate"]) == (20, 15, 0.75)
    assert (report["chance_rate"], report["chance_scored"], report["told_apart"]) == (0.0, 100, True)
    utility, log = _stored(world["db_path"])
    assert [cited for _, cited, _ in utility] == [1] * 15 + [0] * 5
    assert all(evidence.startswith(cf.MARK_PREFIX) for _, _, evidence in utility)
    assert [cited for _, _, cited in log] == [1] * 15 + [0] * 5
    text, _ = cf._post_injection_text([(1.0, "a" * 1500), (2.0, "b" * 1500), (3.0, "c")], 0.0)
    assert text == "a" * 1500 + "\n" + "b" * (cf.SCORED_CHARS - 1501)


@pytest.mark.parametrize(
    "case", ["every note fits", "6 of 10 notes fit", "no control notes", "one pair"]
)
def test_marks_too_close_to_chance_are_held_back_and_nothing_is_written(tmp_path, case):
    fitting = {"every note fits": 10, "6 of 10 notes fit": 6}.get(case, 0)
    others = " ".join(_words("free", j) for j in range(fitting))
    world = _gate_world(
        tmp_path,
        lambda i: [_words("inject", i) + " " + others],
        sessions=1 if case == "one pair" else 20,
        free_notes=0 if case == "no control notes" else 10,
    )
    report = cf.evaluate_ledger(**world, apply=True)
    assert report["ok"] is True and report["citation_rate"] == 1.0
    assert report["told_apart"] is False and report["written"] == 0
    assert report["marks_held_back"] == report["evaluated"] == (1 if case == "one pair" else 20)
    if case == "every note fits":
        assert report["chance_rate"] == 1.0
    if case == "no control notes":
        assert report["chance_rate"] is None
    assert _stored(world["db_path"]) == ([], [])


@pytest.mark.parametrize(
    "counts, apart",
    [
        ((237, 591, 401, 2955), True),  # first 2,000 characters, 2026-12-30
        ((279, 501, 698, 2505), False),  # first 4,000: clearly more than chance, but less than twice
        ((493, 626, 1918, 3130), False),  # whole sessions, as before the repair
        ((400, 1000, 1000, 5000), False),  # exactly twice: the ends of the intervals decide
        ((3, 3, 0, 15), True),
        ((1, 1, 0, 5), False),
        ((0, 0, 0, 0), False),
    ],
)
def test_told_apart_needs_twice_the_chance_rate_at_the_bad_ends(counts, apart):
    assert cf.told_apart(*counts) is apart


def test_the_control_uses_only_live_notes_that_the_gate_never_named(tmp_path):
    # Every answer holds the words of free-00 and free-01. The gate named the first, the second is archived.
    world = _gate_world(tmp_path, lambda i: [" ".join((_words("inject", i), _words("free", 0), _words("free", 1)))])
    with world["ledger_path"].open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": "2026-12-29T11:00:00Z", "decision": "repeat", "session_id": "chat-00", "name": "free-00"}) + "\n")
    conn = sqlite3.connect(world["db_path"])
    conn.execute("UPDATE entities SET archived_at='2026-12-01' WHERE name='free-01'")
    conn.commit()
    conn.close()
    report = cf.evaluate_ledger(**world)
    assert report["chance_rate"] == 0.0 and report["chance_scored"] == 100


def test_each_run_draws_the_same_control_notes(tmp_path):
    fits = " ".join(_words("free", j) for j in range(5))  # 5 of the 10 control notes
    world = _gate_world(tmp_path, lambda i: [_words("inject", i) + " " + fits])
    rates = {cf.evaluate_ledger(**world)["chance_rate"] for _ in range(8)}
    assert len(rates) == 1 and 0.3 < rates.pop() < 0.7


def test_a_broken_line_after_the_scored_text_does_not_drop_the_pair(tmp_path):
    world = _gate_world(tmp_path, lambda i: [FILLER])
    for path in world["transcript_roots"][0].glob("*.jsonl"):
        with path.open("a", encoding="utf-8") as fh:
            fh.write('{"timestamp": "2026-12-29T11:00:00Z", "role": "assistant", "content": "cut off')
    report = cf.evaluate_ledger(**world)
    assert (report["evaluated"], report["cited"], report["truncated_skipped"]) == (20, 0, 0)


def test_each_transcript_is_read_once_and_only_one_is_held(tmp_path, monkeypatch):
    world = _gate_world(tmp_path, lambda i: [_words("inject", i)], sessions=4)
    lines = world["ledger_path"].read_text(encoding="utf-8")
    world["ledger_path"].write_text(  # the chats take turns
        lines + "".join(json.dumps({**json.loads(x), "name": "free-00"}) + "\n" for x in lines.splitlines()),
        encoding="utf-8",
    )
    read = []
    reader = cf._assistant_turns_from_jsonl
    monkeypatch.setattr(cf, "_assistant_turns_from_jsonl", lambda p: read.append(p.stem) or reader(p))
    assert cf.evaluate_ledger(**world)["evaluated"] == 8
    assert read == ["chat-00", "chat-01", "chat-02", "chat-03"]


# --- taking the marks from before the limit back ------------------------------------------------------


def _mixed_store(tmp_path: Path) -> Path:
    """20 marks with the limit, 5 from before it, one search row."""
    world = _gate_world(tmp_path, lambda i: [_words("inject", i)])
    cf.evaluate_ledger(**world, apply=True)
    db = world["db_path"]
    for i in range(5):
        rl.record_utility(
            f"old-chat-{i}", 1, entity_name="inject-00", cited=True, utility_score=1.0, evidence="matched=3/9:a,b,c",
            source="recall_gate_transcript", db_path=str(db), record_gate_retrieval=True,
        )
    rl.log_retrieval("chat-00", "a search", [1], "search_nodes", str(db), session_id_source="chat")
    return db


def _run(capsys, *args) -> tuple[int, dict]:
    code = tbm.main([str(a) for a in args])
    return code, json.loads(capsys.readouterr().out)


def test_take_back_reads_only_by_default_and_needs_a_backup(tmp_path, capsys):
    db = _mixed_store(tmp_path)
    before = _stored(db)
    code, report = _run(capsys, "--db", db)
    assert code == 0 and report["mode"] == "dry-run"
    assert report["old_marks"] == {"utility_rows": 5, "utility_cited": 5, "log_rows": 5, "log_cited": 5}
    assert _run(capsys, "--db", db, "--apply")[0] == 2
    taken = tmp_path / "taken.db"
    taken.write_text("somebody's file")
    code, report = _run(capsys, "--db", db, "--apply", "--backup", taken)
    assert code == 3 and taken.read_text() == "somebody's file"
    assert _run(capsys, "--db", tmp_path / "missing.db")[0] == 2 and not (tmp_path / "missing.db").exists()
    assert _stored(db) == before


def test_take_back_removes_only_the_marks_from_before_the_limit(tmp_path, capsys):
    db, backup = _mixed_store(tmp_path), tmp_path / "back.db"
    before = _stored(db)
    code, report = _run(capsys, "--db", db, "--apply", "--backup", backup)
    assert code == 0 and report["removed"]["utility_rows"] == report["removed"]["log_rows"] == 5
    utility, log = _stored(db)
    assert utility == [r for r in before[0] if r[2].startswith(cf.MARK_PREFIX)] and len(utility) == 20
    assert log == [r for r in before[1] if not r[0].startswith("old-chat")] and len(log) == 21
    assert _stored(backup) == before and backup.stat().st_mode & 0o777 == 0o600
    assert _run(capsys, "--db", db)[1]["old_marks"] == dict.fromkeys(report["removed"], 0)


def test_take_back_removes_nothing_when_the_store_changed_after_the_backup(tmp_path, capsys, monkeypatch):
    db, copy = _mixed_store(tmp_path), tbm._back_up

    def copy_then_write(src, dest):
        expected = copy(src, dest)
        rl.record_utility("late-chat", 1, entity_name="inject-00", cited=True, evidence="matched=3/9:a", db_path=str(db),
                          source="recall_gate_transcript", record_gate_retrieval=True)
        return expected

    monkeypatch.setattr(tbm, "_back_up", copy_then_write)
    code, _ = _run(capsys, "--db", db, "--apply", "--backup", tmp_path / "back.db")
    assert code == 4 and [len(x) for x in _stored(db)] == [26, 27]
