"""local_ollama.py: the time of a request holds for the lookup of the name and for the whole reply, 2027-01-01.

Before, a slow name server, or a server that sends its reply in small pieces, could use up the time of the next
endpoint. The servers are real ones on 127.0.0.1. The slow lookup takes the place of socket.getaddrinfo.

Gaps / not covered: no real name server and no real Ollama server. A slow lookup is not stopped, only left behind.
"""

import json
import socket
import threading
import time

import pytest

import local_ollama as lo
from test_local_ollama import LOCAL, ask, fakes, no_setting  # noqa: F401  (fixtures)

PIECE = 0.1  # seconds between two bytes


class Drip:
    """Answers like Ollama. From `slow` on (the headers or the body of one request) it sends a byte at a time."""

    def __init__(self, request, slow, status="200 OK"):
        self.request, self.slow, self.status = request, slow, status
        self.stop = threading.Event()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        self.accepting = threading.Thread(target=self._serve, daemon=True)
        self.accepting.start()

    def _serve(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            if self.stop.is_set():
                connection.close()
                return
            threading.Thread(target=self._answer, args=(connection,), daemon=True).start()

    def _answer(self, connection):
        with connection:
            asked = connection.recv(65536).decode()
            path = asked.split()[1]
            body = json.dumps({"models": [{"name": LOCAL}]} if path == "/api/tags" else {"message": {"content": "slow pong"}})
            here = path == self.request
            head = f"HTTP/1.1 {self.status if here else '200 OK'}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            fast, drips = {"headers": ("", head + body), "body": (head, body)}[self.slow] if here else (head + body, "")
            try:
                connection.sendall(fast.encode())
                for byte in drips.encode():
                    if self.stop.wait(PIECE):
                        return
                    connection.sendall(bytes([byte]))
            except OSError:
                pass  # the client is gone

    def close(self):
        self.stop.set()
        # on Linux, closing the listener does not wake a waiting accept(); one more connection does
        with socket.create_connection(self.listener.getsockname(), timeout=5):
            self.accepting.join(5)
        self.listener.close()


@pytest.fixture
def drip():
    made = []

    def make(*args, **kwargs):
        made.append(Drip(*args, **kwargs))
        return made[-1]

    yield make
    for server in made:
        server.close()


@pytest.mark.parametrize("asked", [False, True])
def test_a_closed_server_waits_for_no_more_requests(asked):
    server = Drip("/api/tags", "body")
    if asked:
        with socket.create_connection(server.listener.getsockname()) as client:
            client.sendall(b"GET /api/tags HTTP/1.1\r\n\r\n")
            assert client.recv(8) == b"HTTP/1.1"
    else:
        time.sleep(0.2)  # until its thread waits in accept()
    server.close()
    assert not server.accepting.is_alive()


@pytest.mark.parametrize("slow", ["headers", "body"])
@pytest.mark.parametrize("request_path", ["/api/tags", "/api/chat"])
def test_a_reply_in_small_pieces_leaves_time_for_the_next_server(fakes, drip, request_path, slow):  # noqa: F811
    (good,) = fakes({})
    started = time.monotonic()
    assert ask(drip(request_path, slow).url, good, timeout=2.0)["endpoint"] == good.url
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize("slow", ["headers", "body"])
def test_a_direct_call_ends_when_its_time_is_up(drip, slow):
    server = drip("/api/tags", slow)
    started = time.monotonic()
    with pytest.raises(lo.TRANSPORT_ERRORS):
        lo.LocalOllama([server.url]).local_models(server.url, timeout=0.5)
    assert time.monotonic() - started < 1.5


def test_a_refusal_whose_text_comes_in_small_pieces_is_still_a_refusal(drip):
    started = time.monotonic()
    with pytest.raises(lo.OllamaRequestError, match="HTTP 400: .body unreadable"):
        ask(drip("/api/chat", "body", status="400 Bad Request"), timeout=1.0)
    assert time.monotonic() - started < 2.0


def test_a_slow_reply_that_ends_in_time_is_used(drip):
    reply = ask(drip("/api/chat", "body"), timeout=30.0)
    assert reply["content"] == "slow pong"


@pytest.fixture
def slow_name(monkeypatch):
    """The name slow.example is answered when the test is over, or after 20 seconds."""
    real, over = socket.getaddrinfo, threading.Event()

    def lookup(host, port, *args, **kwargs):
        if host == "slow.example":
            over.wait(20)
            host = "127.0.0.1"
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    yield "slow.example"
    over.set()


def test_a_slow_name_server_leaves_time_for_the_next_server(fakes, slow_name):  # noqa: F811
    unused, good = fakes({}, {})
    started = time.monotonic()
    assert ask(f"http://{slow_name}:{unused.port}", good, timeout=2.0)["endpoint"] == good.url
    assert time.monotonic() - started < 2.0
    assert unused.requests == []


def test_a_lookup_that_fails_is_reported_as_before(fakes, monkeypatch):  # noqa: F811
    (good,) = fakes({})
    real = socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        if host == "gone.example":
            raise socket.gaierror(socket.EAI_NONAME, "no such name")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    assert ask("http://gone.example:1", good)["endpoint"] == good.url
    with pytest.raises(ValueError, match="model list: gaierror"):
        ask("http://gone.example:1")
