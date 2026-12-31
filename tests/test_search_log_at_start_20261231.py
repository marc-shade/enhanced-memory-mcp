"""The memory service creates the tables of its search log at start.

Before 2026-12-31 the service left that to `ops/retrieval_log.py` and the citation job. On a node
without them (music) each search answered and none was logged; one warning in the service log
said so.

All tests but the last start the real program in a process of its own, on a throwaway store and
socket under /tmp (class `Service` of test_service_clean_exit_20261230.py). The live service is
never touched.

Gaps / not covered: a store that another process holds locked for longer than the 15 seconds that
the log module waits; the start then takes those seconds more, warns, and answers. The searches of
the MCP server that do not go through this service write to the same tables, but are not run here.
"""

import json
import shutil
import signal
import sqlite3
import tempfile
from pathlib import Path

import pytest
from ops import retrieval_log
from test_service_clean_exit_20261230 import Service

TABLES = {"retrieval_log", "retrieval_utility"}
NOT_CREATED = "search log not complete"
NOT_WRITTEN = "retrieval_log write failed"


class Starts:
    """Starts the service on the same store as often as a test needs; one at a time."""

    def __init__(self, work: Path):
        self.work = work
        self.store = work / "memory.db"
        self.services: list = []

    def __call__(self) -> Service:
        self.services.append(Service(self.work))
        return self.services[-1]


@pytest.fixture
def start():
    work = Path(tempfile.mkdtemp(prefix="em-slog-", dir="/tmp"))
    starts = Starts(work)
    try:
        yield starts
    finally:
        for service in starts.services:
            if service.process.poll() is None:
                service.process.kill()
                service.process.wait(timeout=5)
        shutil.rmtree(work, ignore_errors=True)


def rows(store: Path, sql: str) -> list:
    conn = sqlite3.connect(store, timeout=10)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def change(store: Path, script: str) -> None:
    conn = sqlite3.connect(store, timeout=10)
    try:
        conn.executescript(script)
        conn.commit()
    finally:
        conn.close()


def note(service: Service, name: str) -> None:
    entity = {"name": name, "entityType": "fact", "observations": [f"walnut {name}"]}
    answer = service.ask("create_entities", {"entities": [entity]})
    assert answer["success"] is True, json.dumps(answer)


def found(service: Service, chat: str) -> list:
    """The names that a search finds, in order."""
    asked = {"query": "walnut", "session_id": chat, "session_id_source": "chat"}
    answer = service.ask("search_nodes", asked)
    result = answer.get("result", answer)
    assert result["success"] is True, json.dumps(answer)
    return [hit["name"] for hit in result["results"]]


def test_the_first_search_of_a_new_store_is_logged(start):
    service = start()
    tables = {name for (name,) in rows(start.store, "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert TABLES <= tables
    note(service, "one")
    assert found(service, "chat-1") == ["one"]
    logged = rows(
        start.store,
        "SELECT l.session_id, l.session_id_source, l.query, l.source, e.name "
        "FROM retrieval_log l JOIN entities e ON e.id = l.entity_id",
    )
    assert logged == [("chat-1", "chat", "walnut", "search_nodes", "one")]
    assert NOT_CREATED not in service.text()
    assert NOT_WRITTEN not in service.text()


def test_a_store_that_has_the_log_stays_as_it_is(start):
    service = start()
    note(service, "one")
    assert found(service, "chat-1") == ["one"]
    assert service.stop(signal.SIGTERM) == 0
    change(
        start.store,
        "UPDATE retrieval_log SET cited = 1;"
        "INSERT INTO retrieval_utility (session_id, entity_id, cited, utility_score, evaluated_at) "
        "VALUES ('chat-1', 1, 1, 0.5, '2026-12-31T00:00:00+00:00');",
    )
    everything = (
        "SELECT * FROM retrieval_log ORDER BY id",
        "SELECT * FROM retrieval_utility ORDER BY id",
        "SELECT type, name, sql FROM sqlite_master WHERE tbl_name LIKE 'retrieval_%' ORDER BY name",
    )
    before = [rows(start.store, sql) for sql in everything]
    assert [len(part) for part in before[:2]] == [1, 1]
    again = start()
    assert [rows(start.store, sql) for sql in everything] == before
    assert NOT_CREATED not in again.text()


def test_the_service_answers_when_the_log_cannot_be_created_and_says_so(start):
    service = start()
    note(service, "one")
    assert service.stop(signal.SIGTERM) == 0
    # A view has the name of the table: SQLite can neither index it nor write to it.
    change(
        start.store,
        "ALTER TABLE retrieval_log RENAME TO former_log;"
        "CREATE VIEW retrieval_log AS SELECT 1 AS entity_id, 'x' AS session_id, 'x' AS retrieved_at;",
    )
    again = start()
    warnings = [line for line in again.text().splitlines() if NOT_CREATED in line]
    assert len(warnings) == 1
    assert "WARNING" in warnings[0]
    assert "searches answer, but may not be logged" in warnings[0]
    note(again, "two")
    assert sorted(found(again, "chat-2")) == ["one", "two"]
    assert again.stop(signal.SIGTERM) == 0


def test_a_writer_without_the_service_still_repairs_an_old_log(tmp_path):
    """The start now adds the column too, so a test that starts the service first cannot see this."""
    db = tmp_path / "memory.db"
    retrieval_log.init_schema(str(db))
    change(db, "ALTER TABLE retrieval_log DROP COLUMN session_id_source")
    written = retrieval_log.log_retrieval("chat-1", "walnut", [7], "search_nodes", str(db), session_id_source="chat")
    assert written == 1
    assert rows(db, "SELECT session_id_source, entity_id FROM retrieval_log") == [("chat", 7)]
