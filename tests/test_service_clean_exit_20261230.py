"""A stop that was asked for ends with exit code 0; every other end does not.

server.close() cancels serve_forever(), so each stop by launchd or systemd used
to leave main() with a CancelledError: a traceback in the log, exit code 1, and
"Failed with result 'exit-code'" for a restart that somebody planned. The ops
boards then counted planned restarts as crashes.

The first tests start the real program in a process of its own, on a throwaway
store and socket under /tmp. The live service is never touched.

Gaps / not covered: launchd and systemd themselves are not run here. A write that
is still running when the stop arrives is not tested, only an answered one. If a
second signal comes after the first stop has closed everything, and only that
second stop fails, the exit code is 0 and asyncio logs the error. With
Restart=on-failure (or KeepAlive SuccessfulExit=false) a service that is stopped
by a bare `kill` now stays down, because its exit is a success.
"""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import memory_db_service

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVICE = REPO_ROOT / "memory_db_service.py"


class Service:
    """The real service program with its own store, socket and log."""

    def __init__(self, work: Path):
        self.work = work
        self.sock = work / "s.sock"
        self.log = work / "service.log"
        env = dict(os.environ)
        env["MEMORY_DB_SOCKET_PATH"] = str(self.sock)
        env["ENHANCED_MEMORY_DB_PATH"] = str(work / "memory.db")
        env["ENHANCED_MEMORY_DIR"] = str(work)
        with open(self.log, "w") as out:
            self.process = subprocess.Popen(
                [sys.executable, str(SERVICE)],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        deadline = time.time() + 20
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(f"service ended at start: {self.text()}")
            try:
                if self.ask("ping")["success"]:
                    return
            except OSError:
                time.sleep(0.05)
        self.process.kill()
        raise AssertionError(f"service did not answer within 20 s: {self.text()}")

    def text(self) -> str:
        return self.log.read_text()

    def connect(self) -> socket.socket:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(20)
        try:
            client.connect(str(self.sock))
        except OSError:
            client.close()
            raise
        return client

    def ask(self, method: str, params=None) -> dict:
        with self.connect() as client:
            client.sendall(json.dumps({"method": method, "params": params or {}}).encode())
            client.shutdown(socket.SHUT_WR)
            answer = b""
            while chunk := client.recv(65536):
                answer += chunk
        return json.loads(answer.decode())

    def wait_until_accepted(self):
        """Connections are accepted in order: an answer to a later one proves it."""
        assert self.ask("ping")["success"] is True

    def wait_for_text(self, text: str, count: int):
        deadline = time.time() + 20
        while self.text().count(text) < count:
            assert time.time() < deadline, f"{count} x {text!r} not in: {self.text()}"
            time.sleep(0.01)

    def stop(self, sig) -> int:
        self.process.send_signal(sig)
        return self.process.wait(timeout=20)


@pytest.fixture
def service():
    work = Path(tempfile.mkdtemp(prefix="em-exit-", dir="/tmp"))
    running = None
    try:
        running = Service(work)
        yield running
    finally:
        if running is not None and running.process.poll() is None:
            running.process.kill()
            running.process.wait(timeout=5)
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_requested_stop_is_a_clean_exit(service, sig):
    assert service.stop(sig) == 0
    log = service.text()
    assert "Received shutdown signal" in log
    assert "Memory-DB service stopped" in log
    assert "Traceback" not in log
    assert not service.sock.exists()


def test_a_second_stop_signal_is_still_a_clean_exit(service):
    # Both signals wait while the process is paused and arrive together when it
    # goes on, so nothing depends on how long a stop takes. That differs: with a
    # client open, 3.11 and 3.14.11 end at once, 3.12.13 and 3.14.6 wait for it.
    # Two different signals, because two equal ones can arrive as one.
    with service.connect():
        service.wait_until_accepted()
        service.process.send_signal(signal.SIGSTOP)
        _, status = os.waitpid(service.process.pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status), "the service is not paused"
        service.process.send_signal(signal.SIGTERM)
        service.process.send_signal(signal.SIGINT)
        service.process.send_signal(signal.SIGCONT)
        service.wait_for_text("Received shutdown signal", 2)
    assert service.process.wait(timeout=20) == 0
    assert service.text().count("Received shutdown signal") == 2
    assert "Traceback" not in service.text()


def test_a_write_before_the_stop_is_in_the_store(service):
    made = service.ask(
        "create_entities",
        {
            "entities": [
                {
                    "name": "clean-exit-note",
                    "entityType": "test",
                    "observations": ["kept over the restart"],
                }
            ]
        },
    )
    assert made["success"] is True
    assert service.stop(signal.SIGTERM) == 0

    again = Service(service.work)
    try:
        found = again.ask("search_nodes", {"query": "clean-exit-note"})
        assert [r["name"] for r in found["results"]] == ["clean-exit-note"]
        assert again.stop(signal.SIGTERM) == 0
    finally:
        if again.process.poll() is None:
            again.process.kill()
            again.process.wait(timeout=5)


def test_a_socket_in_use_is_still_refused_with_code_2(service):
    env = dict(os.environ)
    env["MEMORY_DB_SOCKET_PATH"] = str(service.sock)
    env["ENHANCED_MEMORY_DB_PATH"] = str(service.work / "other.db")
    env["ENHANCED_MEMORY_DIR"] = str(service.work)
    second = subprocess.run(
        [sys.executable, str(SERVICE)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert second.returncode == 2, second.stderr
    assert service.ask("ping")["success"] is True


class _Server:
    """Stands in for MemoryDBServer, so that a test controls the order of events."""

    def __init__(self, ending=None, first_stop_fails=False):
        self.ending = ending
        self.first_stop_fails = first_stop_fails
        self.stops = 0
        self.serving = None

    async def start(self):
        if self.ending is not None:
            raise self.ending
        self.serving = asyncio.get_running_loop().create_future()
        await self.serving

    async def stop(self):
        self.stops += 1
        if self.serving is not None:
            self.serving.cancel()  # what server.close() does to serve_forever()
        if self.first_stop_fails and self.stops == 1:
            raise OSError("socket file cannot be removed")


def run_main(monkeypatch, server, act=lambda handler, task: None):
    """Run the real main(); `act` gets its SIGTERM handler and its task.

    The handlers are kept here and not installed, so pytest keeps its own.
    """
    monkeypatch.setattr(memory_db_service, "MemoryDBServer", lambda *_: server)

    async def go():
        handlers = {}
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", handlers.__setitem__)
        task = asyncio.create_task(memory_db_service.main())
        for _ in range(5):
            await asyncio.sleep(0)
        if not task.done():
            act(handlers[signal.SIGTERM], task)
        return await asyncio.wait_for(task, timeout=10)

    return asyncio.run(go())


def test_two_stop_signals_are_still_a_clean_exit(monkeypatch):
    server = _Server()

    def twice(handler, _task):
        handler()
        handler()

    assert run_main(monkeypatch, server, twice) == 0
    assert server.stops == 3  # one for each signal, one at the end of main()


def test_a_stop_that_fails_is_not_a_clean_exit(monkeypatch):
    server = _Server(first_stop_fails=True)
    with pytest.raises(OSError, match="cannot be removed"):
        run_main(monkeypatch, server, lambda handler, _task: handler())


def test_a_cancel_from_elsewhere_during_a_stop_is_not_a_clean_exit(monkeypatch):
    def both(handler, task):
        handler()
        task.cancel()

    with pytest.raises(asyncio.CancelledError):
        run_main(monkeypatch, _Server(), both)


@pytest.mark.parametrize(
    "ending", [asyncio.CancelledError(), RuntimeError("disk is gone")]
)
def test_an_end_that_nobody_asked_for_is_not_a_clean_exit(monkeypatch, ending):
    server = _Server(ending)
    with pytest.raises(type(ending)):
        run_main(monkeypatch, server)
    assert server.stops == 1
