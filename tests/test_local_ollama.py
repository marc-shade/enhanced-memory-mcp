"""local_ollama.py: requests go to local servers and local models only, with one time budget.

The servers are real HTTP servers on 127.0.0.1 that answer like Ollama's /api/tags and /api/chat
and record every request, so "no request was sent" is checked. Name lookups are replaced by a
table: no test asks a real name server.

Gaps / not covered: no real Ollama server or model. The timing tests use budgets of a few seconds
and assert which server answered; they assert the time only with a wide margin.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import local_ollama as lo  # noqa: E402

CLIENT = Path(lo.__file__).resolve()
LOCAL = "qwen3:8b"


class Fake:
    """`tags` and `chat` are an HTTP status with the usual body, a (status, body) pair,
    ("stall", seconds), "truncate", or ("redirect", url)."""

    def __init__(self, models=(LOCAL,), tags=200, chat=200):
        self.models = [m if isinstance(m, dict) else {"name": m} for m in models]
        self.tags, self.chat = tags, chat
        self.requests = []
        self.release = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, outcome, usual):
                status, body = 200, usual
                if isinstance(outcome, int):
                    status = outcome
                elif outcome[0] == "stall":
                    fake.release.wait(outcome[1])
                elif outcome[0] == "redirect":
                    self.send_response(302)
                    self.send_header("Location", outcome[1] + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                elif outcome != "truncate":
                    status, body = outcome
                data = json.dumps(body).encode()
                cut_off = outcome == "truncate" or (status >= 400 and body == "cut off")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data) + (500 if cut_off else 0)))
                self.end_headers()
                self.wfile.write(data[: max(1, len(data) // 2)] if cut_off else data)
                if cut_off:  # fewer bytes than announced, then the end of the connection
                    self.wfile.flush()
                    self.close_connection = True

            def do_GET(self):
                fake.requests.append(("GET", self.path, None))
                self._send(fake.tags, {"models": fake.models})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(("POST", self.path, body))
                self._send(fake.chat, {"message": {"content": f"pong from {fake.url}"}, "eval_count": 7})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def chats(self):
        return [body for verb, _, body in self.requests if verb == "POST"]

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fakes():
    made = []

    def make(*configs):
        for config in configs:
            made.append(Fake(**config))
        return made[-len(configs):]

    yield make
    for fake in made:
        fake.close()


@pytest.fixture(autouse=True)
def no_setting(monkeypatch):
    monkeypatch.delenv("MEMORY_OLLAMA_ENDPOINTS", raising=False)
    monkeypatch.delenv("MEMORY_OLLAMA_URL", raising=False)


def ask(*servers, timeout=10.0, **kwargs):
    urls = [server if isinstance(server, str) else server.url for server in servers]
    return lo.LocalOllama(urls).chat_reply(LOCAL, "ping", timeout=timeout, **kwargs)


# which endpoints ------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://ollama.com", "http://ollama.com", "http://api.ollama.com:11434", "https://127.0.0.1:11434",
    "http://8.8.8.8:11434", "http://[::ffff:8.8.8.8]:11434", "http://[2001:4860:4860::8888]:11434",
    "http://user:pw@127.0.0.1:11434", "http://127.0.0.1:11434/v1", "http://127.0.0.1:port",
    "127.0.0.1:11434", "file:///etc/hosts", "",
])
def test_an_endpoint_that_is_not_allowed(url):
    assert lo.allowed_endpoint(url) is False


@pytest.mark.parametrize("url", [
    lo.DEFAULT_ENDPOINT, "http://localhost:11434", "http://[::1]:11434", "http://10.1.2.3:11434",
    "http://[::ffff:127.0.0.1]:11434", "http://host.containers.internal:11434", "http://ollama:11434/",
])
def test_an_endpoint_that_may_be_tried(url):
    assert lo.allowed_endpoint(url) is True


def test_the_endpoints_come_from_the_environment_in_order(monkeypatch):
    assert lo.LocalOllama().endpoints == [lo.DEFAULT_ENDPOINT]
    monkeypatch.setenv("MEMORY_OLLAMA_URL", "http://10.1.2.3:11434/")
    assert lo.LocalOllama().endpoints == ["http://10.1.2.3:11434"]
    monkeypatch.setenv("MEMORY_OLLAMA_ENDPOINTS", "http://127.0.0.1:1, https://ollama.com ,http://10.1.2.4:2")
    client = lo.LocalOllama()
    assert client.endpoints == ["http://127.0.0.1:1", "http://10.1.2.4:2"]
    assert client.rejected_endpoints == ["https://ollama.com"]


def test_a_setting_without_an_allowed_endpoint_does_not_fall_back_to_the_default(monkeypatch):
    monkeypatch.setenv("MEMORY_OLLAMA_URL", "https://ollama.com")
    client = lo.LocalOllama()
    assert client.endpoints == []
    with pytest.raises(ValueError, match="https://ollama.com: not a local endpoint"):
        client.chat_reply(LOCAL, "ping")


# names ----------------------------------------------------------------------------------------

@pytest.fixture
def names(monkeypatch):
    """A table of host names in place of the name server; the lookups are recorded."""
    table, asked = {}, []
    real = socket.getaddrinfo

    def lookup(host, port, *args, **kwargs):
        if host not in table:
            return real(host, port, *args, **kwargs)
        asked.append(host)
        found = table[host].pop(0) if isinstance(table[host][0], list) else table[host]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in found]

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    table_and_log = type("Names", (), {"table": table, "asked": asked})
    return table_and_log


@pytest.fixture
def connections(monkeypatch):
    made = []
    real = socket.create_connection

    def connect(address, *args, **kwargs):
        made.append(address[0])
        return real(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", connect)
    return made


def test_a_name_of_a_local_address_is_used(fakes, names, connections):
    (server,) = fakes({})
    names.table["host.containers.internal"] = ["127.0.0.1"]
    reply = ask(f"http://host.containers.internal:{server.port}")
    assert reply["content"] == f"pong from {server.url}"
    assert set(connections) == {"127.0.0.1"}  # the address that was checked, never the name


@pytest.mark.parametrize("addresses", [["8.8.8.8"], ["127.0.0.1", "8.8.8.8"]])
def test_a_name_with_an_address_outside_gets_no_connection(fakes, names, connections, addresses):
    (server,) = fakes({})
    names.table["models.example"] = addresses
    with pytest.raises(ValueError, match="models.example has the address 8.8.8.8, which is not local"):
        ask(f"http://models.example:{server.port}")
    assert connections == [] and server.requests == []


def test_a_name_that_changes_its_address_between_two_requests_is_checked_again(fakes, names, connections):
    (server,) = fakes({})
    names.table["models.example"] = [["127.0.0.1"], ["8.8.8.8"]]
    with pytest.raises(ValueError, match="which is not local"):
        ask(f"http://models.example:{server.port}")
    assert [verb for verb, *_ in server.requests] == ["GET"]  # the list arrived, the text did not leave
    assert names.asked == ["models.example"] * 2 and connections == ["127.0.0.1"]


# redirects and proxies ------------------------------------------------------------------------

def test_a_redirect_is_not_followed(fakes):
    (target,) = fakes({})
    (first, second) = fakes({"tags": ("redirect", target.url)}, {"chat": ("redirect", target.url)})
    with pytest.raises(ValueError, match="HTTP 302.*HTTP 302"):
        ask(first, second)
    assert target.requests == []


def test_a_proxy_of_the_environment_is_not_used(fakes, tmp_path):
    """In a process of its own: urllib reads the proxy settings when the module is loaded."""
    server, proxy = fakes({}, {})
    done = run_client([server.url], ["run", LOCAL, "ping"], http_proxy=proxy.url, HTTP_PROXY=proxy.url, no_proxy="")
    assert done.stdout == f"pong from {server.url}\n"
    assert proxy.requests == []


# models ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("tag", ["qwen3:20b-cloud", "QWEN3:CLOUD"])
def test_a_cloud_tag_is_refused_before_any_request(fakes, tag):
    (server,) = fakes({"models": [tag]})
    with pytest.raises(ValueError, match="cloud tag"):
        lo.LocalOllama([server.url]).chat_reply(tag, "ping")
    assert server.requests == []
    assert lo.LocalOllama([server.url]).local_models(server.url) == []


@pytest.mark.parametrize("mark", [{"remote_host": "https://ollama.com:443"}, {"remote_model": "x"}])
def test_a_model_that_the_server_forwards_is_passed_over(fakes, mark):
    first, second = fakes({"models": [{"name": LOCAL, **mark}]}, {})
    assert ask(first, second)["endpoint"] == second.url
    assert first.chats == []


def test_a_model_that_is_not_installed_is_an_error_and_is_not_downloaded(fakes):
    (server,) = fakes({"models": ["other:1b"]})
    with pytest.raises(ValueError, match="not installed as a local model"):
        ask(server)
    assert [path for _, path, _ in server.requests] == ["/api/tags"]


@pytest.mark.parametrize("wanted, listed, found", [
    ("llama3.2", ["llama3.2:latest"], "llama3.2:latest"),
    ("hf.example:443/team/model", ["hf.example:443/team/model:latest"], "hf.example:443/team/model:latest"),
    ("llama3.2", ["llama3.2:1b"], None),
    ("llama3.2:1b", ["llama3.2:latest"], None),
])
def test_a_name_without_a_tag_means_latest(wanted, listed, found):
    assert lo.listed_name(wanted, listed) == found


# the next endpoint, or an error ---------------------------------------------------------------

@pytest.mark.parametrize("fault", [
    {"chat": 500}, {"chat": 503}, {"chat": 408}, {"chat": 429}, {"chat": "truncate"}, {"tags": "truncate"},
    {"tags": 500}, {"chat": (200, {"error": "failed"})}, {"chat": (200, {"message": None})},
    {"chat": (200, {"message": {"content": None}})}, {"chat": (200, [])}, {"tags": (200, [])},
    {"tags": (200, {"models": None})}, {"tags": (200, {"models": [1, None, {"name": 5}, {"name": ""}]})},
])
def test_a_server_that_gives_no_usable_answer_is_passed_over(fakes, fault):
    first, second = fakes(fault, {})
    assert ask(first, second)["endpoint"] == second.url
    with pytest.raises(ValueError, match="no local Ollama server answered"):
        ask(first)


def test_a_closed_port_is_passed_over(fakes):
    (server,) = fakes({})
    assert ask("http://127.0.0.1:1", server)["endpoint"] == server.url


@pytest.mark.parametrize("fault", [{"chat": (400, "no such option")}, {"tags": (404, "no such option")}])
def test_a_refused_request_stops_the_call(fakes, fault):
    first, second = fakes(fault, {})
    with pytest.raises(lo.OllamaRequestError, match="HTTP 40[04]: .*no such option"):
        ask(first, second)
    assert second.requests == []


def test_a_refusal_with_a_cut_off_body_is_still_a_refusal(fakes):
    first, second = fakes({"chat": (400, "cut off")}, {})
    with pytest.raises(lo.OllamaRequestError, match="HTTP 400: .body unreadable"):
        ask(first, second)
    assert second.requests == []


def test_a_reply_nested_too_deeply_is_passed_over(fakes, monkeypatch):
    first, second = fakes({}, {})
    real = json.loads

    def loads(data):
        if first.url.encode() in data:
            raise RecursionError("too deep")
        return real(data)

    monkeypatch.setattr(lo.json, "loads", loads)
    assert ask(first, second)["endpoint"] == second.url


# time and what is sent ------------------------------------------------------------------------

def test_stalled_servers_leave_time_for_the_last_one(fakes):
    first, second, third = fakes({"tags": ("stall", 30)}, {"chat": ("stall", 30)}, {})
    started = time.monotonic()
    reply = ask(first, second, third, timeout=3.0)
    assert reply["endpoint"] == third.url
    assert time.monotonic() - started < 6.0
    assert first.chats == [] and len(second.chats) == 1


def test_what_is_sent(fakes):
    (server,) = fakes({})
    reply = ask(server, system="be brief", options={"temperature": 0})
    ask(server)
    first, second = server.chats
    assert first == {
        "model": LOCAL, "stream": False, "options": {"temperature": 0},
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "ping"}],
    }
    assert second == {"model": LOCAL, "stream": False, "messages": [{"role": "user", "content": "ping"}]}
    assert reply["reply"]["eval_count"] == 7 and reply["model"] == LOCAL


# the command line -----------------------------------------------------------------------------

def run_client(endpoints, argv, **more):
    env = {**os.environ, "MEMORY_OLLAMA_ENDPOINTS": ",".join(endpoints), **more}
    return subprocess.run([sys.executable, "-I", str(CLIENT), *argv], capture_output=True, text=True, timeout=30, env=env)


def test_the_command_line_prints_the_answer_only(fakes):
    (server,) = fakes({})
    done = run_client([server.url], ["--budget", "10", "run", LOCAL, "--budget"])
    assert (done.returncode, done.stdout, done.stderr) == (0, f"pong from {server.url}\n", "")
    assert server.chats[0]["messages"] == [{"role": "user", "content": "--budget"}]  # a text, not an option


def test_the_command_line_switches_the_thinking_phase_off(fakes):
    """A thinking phase can take longer than the whole budget of a caller, and then no answer comes."""
    (server,) = fakes({})
    assert run_client([server.url], ["run", LOCAL, "ping"]).returncode == 0
    assert server.chats[0]["think"] is False


def test_the_library_call_leaves_the_thinking_phase_to_the_server(fakes):
    (server,) = fakes({})
    ask(server)
    ask(server, think=True)
    assert "think" not in server.chats[0] and server.chats[1]["think"] is True


def test_the_command_line_fails_when_nothing_answers(fakes):
    (server,) = fakes({"chat": (400, "no such option")})
    for endpoint, text in (("https://ollama.com", "not a local endpoint"), ("http://127.0.0.1:1", "ConnectionRefusedError"),
                           (server.url, "HTTP 400")):
        done = run_client([endpoint], ["run", LOCAL, "ping"])
        assert done.returncode == 1 and done.stdout == "" and text in done.stderr
    assert run_client([server.url], ["run", LOCAL]).returncode == 2
    assert run_client([server.url], ["--budget", "soon", "run", LOCAL, "ping"]).returncode == 2


def test_the_list_names_each_server(fakes):
    server, empty = fakes({"models": [LOCAL, "x:cloud"]}, {"models": []})
    done = run_client([server.url, empty.url, "http://127.0.0.1:1", "https://ollama.com"], [])
    assert done.returncode == 0
    assert set(done.stdout.splitlines()) == {
        f"{server.url}: {LOCAL}", f"{empty.url}: no local model", "http://127.0.0.1:1: ConnectionRefusedError",
        "https://ollama.com: not a local endpoint",
    }
    assert run_client(["http://127.0.0.1:1"], []).returncode == 1
