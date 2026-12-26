"""Reliability tests for memory_client.py and memory_db_service.py.

Each test targets a fault that used to hang or silently drop work: a client with
no timeout, SQLite connections without busy_timeout, a service that truncated a
large request, a world-writable socket, and unknown methods.

Everything runs against throwaway paths under /tmp; the production socket and
database are never touched (conftest.py blocks both).

Gaps / not covered: write ordering is guaranteed by construction (one writer
thread) and is not stress-tested; the batch_consolidation.py caller lives under
~/.claude and is not exercised here.
"""

import asyncio
import json
import os
import shutil
import sqlite3
import stat
import tempfile
import threading
import time
from pathlib import Path

import pytest

import memory_client
from memory_client import MemoryClient, MemoryServiceError
import memory_db_service
from memory_db_service import MemoryDBServer, connect_db


def run(coro, limit=30):
    """Run a coroutine with a hard bound so a regression fails instead of hanging."""
    async def bounded():
        return await asyncio.wait_for(coro, timeout=limit)

    return asyncio.run(bounded())


@pytest.fixture
def workdir():
    d = Path(tempfile.mkdtemp(prefix="em-rel-", dir="/tmp"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


class Running:
    """An in-process service on a throwaway socket and database."""

    def __init__(self, workdir: Path):
        self.sock = str(workdir / "s.sock")
        self.db_path = workdir / "memory.db"
        self.server = MemoryDBServer(self.sock, self.db_path)
        self.task = None

    async def __aenter__(self):
        self.task = asyncio.create_task(self.server.start())
        for _ in range(200):
            if os.path.exists(self.sock):
                return self
            await asyncio.sleep(0.02)
        raise AssertionError("service did not bind its socket")

    async def __aexit__(self, *exc):
        await self.server.stop()
        self.task.cancel()
        try:
            await self.task
        except (asyncio.CancelledError, Exception):
            pass


# ---------------------------------------------------------------- client ----


def test_hung_service_times_out_naming_socket(workdir, monkeypatch):
    """A service that accepts and never answers must not hang the caller."""
    monkeypatch.setenv("MEMORY_DB_RESPONSE_TIMEOUT", "0.5")
    sock = str(workdir / "hung.sock")

    async def scenario():
        async def hang(reader, writer):
            await asyncio.sleep(60)

        server = await asyncio.start_unix_server(hang, path=sock)
        try:
            start = time.monotonic()
            with pytest.raises(MemoryServiceError) as info:
                await MemoryClient(sock).search_nodes("x")
            return time.monotonic() - start, str(info.value)
        finally:
            server.close()

    elapsed, message = run(scenario(), limit=15)
    assert sock in message
    assert elapsed < 5


def test_missing_socket_raises_clear_error(workdir):
    sock = str(workdir / "absent.sock")
    with pytest.raises(MemoryServiceError) as info:
        run(MemoryClient(sock).ping())
    assert sock in str(info.value)


def test_read_is_retried_once_but_create_entities_is_not(monkeypatch):
    calls = {"n": 0}
    real_open = asyncio.open_unix_connection

    async def flaky(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionRefusedError("refused")
        return await real_open(path)

    monkeypatch.setattr(asyncio, "open_unix_connection", flaky)
    client = MemoryClient("/tmp/em-no-such.sock")

    with pytest.raises(MemoryServiceError):
        run(client.search_nodes("q"))
    assert calls["n"] == 2  # one retry, then the final error

    calls["n"] = 0
    with pytest.raises(MemoryServiceError):
        run(client.create_entities([{"name": "a"}]))
    assert calls["n"] == 1  # never auto-retried


def test_invalid_timeout_env_is_rejected(monkeypatch):
    monkeypatch.setenv("MEMORY_DB_RESPONSE_TIMEOUT", "abc")
    with pytest.raises(ValueError):
        run(MemoryClient("/tmp/em-none.sock").ping())


# --------------------------------------------------------------- service ----


def test_socket_mode_is_owner_only(workdir):
    async def scenario():
        async with Running(workdir) as svc:
            return stat.S_IMODE(os.stat(svc.sock).st_mode)

    assert run(scenario()) == 0o600


def test_large_payload_round_trips_with_new_client(workdir):
    big = "x" * (12 * 1024 * 1024)  # past the old single 10MB read

    async def scenario():
        async with Running(workdir) as svc:
            client = MemoryClient(svc.sock)
            created = await client.create_entities(
                [{"name": "big", "entityType": "t", "observations": [big]}]
            )
            found = await client.search_nodes("big", limit=1)
            return created, found

    created, found = run(scenario())
    assert created.get("success") is True, created
    assert created["created"] == 1


def test_old_style_client_without_eof_still_works(workdir):
    """Old clients write once and wait for the answer without half-closing."""
    payload = json.dumps(
        {
            "method": "create_entities",
            "params": {
                "entities": [
                    {
                        "name": "old-client",
                        "entityType": "t",
                        "observations": ["y" * (3 * 1024 * 1024)],
                    }
                ]
            },
        }
    ).encode()

    async def scenario():
        async with Running(workdir) as svc:
            reader, writer = await asyncio.open_unix_connection(svc.sock)
            writer.write(payload)  # no write_eof
            await writer.drain()
            data = await asyncio.wait_for(reader.read(-1), timeout=20)
            writer.close()
            return json.loads(data)

    assert run(scenario())["success"] is True


def test_unknown_method_is_an_explicit_error(workdir):
    async def scenario():
        async with Running(workdir) as svc:
            return await MemoryClient(svc.sock)._send_request("rb_learn", {"q": 1})

    result = run(scenario())
    assert result["success"] is False
    assert "Unknown method" in result["error"]


def test_ping_is_answered(workdir):
    async def scenario():
        async with Running(workdir) as svc:
            return await MemoryClient(svc.sock).ping()

    assert run(scenario())["success"] is True


def test_oversized_request_is_refused_not_truncated(workdir, monkeypatch):
    monkeypatch.setattr(MemoryDBServer, "MAX_REQUEST_BYTES", 1024 * 1024)

    async def scenario():
        async with Running(workdir) as svc:
            try:
                return await MemoryClient(svc.sock).create_entities(
                    [{"name": "n", "observations": ["z" * (2 * 1024 * 1024)]}]
                )
            except MemoryServiceError as exc:
                # The service may drop the connection while the client is still
                # writing; that is a loud refusal too, never a stored entity.
                assert svc.sock in str(exc)
                return {"success": False, "error": "exceeds (connection dropped)"}

    result = run(scenario())
    assert result["success"] is False
    assert "exceeds" in result["error"]

    check = sqlite3.connect(workdir / "memory.db")
    try:
        assert check.execute("SELECT COUNT(*) FROM entities WHERE name='n'").fetchone()[0] == 0
    finally:
        check.close()


def test_event_loop_is_not_blocked_by_slow_database_call(workdir):
    async def scenario():
        async with Running(workdir) as svc:
            def slow(entities):
                time.sleep(1.5)
                return {"success": True}

            svc.server.db.create_entities = slow
            slow_call = asyncio.create_task(
                MemoryClient(svc.sock).create_entities([{"name": "s"}])
            )
            await asyncio.sleep(0.2)
            start = time.monotonic()
            await MemoryClient(svc.sock).ping()
            ping_time = time.monotonic() - start
            await slow_call
            return ping_time

    assert run(scenario()) < 1.0


# ---------------------------------------------------------------- sqlite ----


def test_every_connection_sets_busy_timeout(workdir, monkeypatch):
    monkeypatch.setenv("MEMORY_DB_BUSY_TIMEOUT_MS", "4321")
    conn = connect_db(workdir / "x.db")
    try:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 4321
    finally:
        conn.close()


def test_database_is_wal_after_init(workdir):
    memory_db_service.MemoryDatabase(workdir / "w.db")
    conn = sqlite3.connect(workdir / "w.db")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_write_waits_out_a_lock_held_by_another_process_longer_than_old_default(
    workdir,
):
    """A direct writer holds the lock 6s; the old 5s default gave up first."""
    db = memory_db_service.MemoryDatabase(workdir / "c.db")
    blocker = sqlite3.connect(
        workdir / "c.db", isolation_level=None, check_same_thread=False
    )
    blocker.execute("BEGIN IMMEDIATE")

    def release():
        time.sleep(6)
        blocker.execute("COMMIT")

    t = threading.Thread(target=release)
    t.start()
    try:
        result = db.create_entities(
            [{"name": "after-lock", "entityType": "t", "observations": ["o"]}]
        )
    finally:
        t.join()
        blocker.close()
    assert result["success"] is True, result
