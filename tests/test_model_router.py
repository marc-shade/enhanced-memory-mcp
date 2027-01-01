"""model_router.py sends its work to local servers only, through local_ollama.py.

Gaps / not covered: no real Ollama server or model; the servers are those of test_local_ollama.py.
"""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model_router  # noqa: E402
from test_local_ollama import fakes, no_setting  # noqa: E402,F401  (fixtures)

BIG = "big-model:1b"


@pytest.fixture
def router(monkeypatch):
    def make(*servers):
        monkeypatch.setenv("MEMORY_ROUTER_COMPLEX_MODEL", BIG)
        monkeypatch.setenv("MEMORY_ROUTER_POWERFUL_MODEL", "middle-model")
        monkeypatch.setenv("MEMORY_OLLAMA_ENDPOINTS", ",".join(s if isinstance(s, str) else s.url for s in servers))
        return model_router.IntelligentModelRouter()
    return make


def hard(router):
    return asyncio.run(router.execute_with_routing("hard", {"complexity": 80}, options={"temperature": 0}))


def test_work_goes_to_the_next_server_when_one_is_busy(fakes, router):  # noqa: F811
    busy, free = fakes({"models": [BIG], "chat": 503}, {"models": [BIG]})
    out = hard(router(busy, free))
    assert out["response"] == f"pong from {free.url}" and "error" not in out
    assert (out["model_used"], out["location"], out["tokens_generated"]) == (BIG, "local", 7)
    assert free.chats == [{"model": BIG, "stream": False, "options": {"temperature": 0},
                           "messages": [{"role": "user", "content": "hard"}]}]


def test_a_copy_that_the_server_forwards_to_a_cloud_is_never_called(fakes, router):  # noqa: F811
    (server,) = fakes({"models": [{"name": BIG, "remote_host": "https://ollama.com:443"}]})
    out = hard(router(server))
    assert "not installed as a local model" in out["error"] and server.chats == []


def test_a_server_that_is_not_local_gets_nothing(router):
    out = hard(router("https://ollama.com"))
    assert "https://ollama.com: not a local endpoint" in out["error"]


def test_the_health_check_says_where_each_model_is_and_what_did_not_answer(fakes, router):  # noqa: F811
    one, two = fakes({"models": ["middle-model:latest"]}, {"models": [{"name": BIG, "remote_model": "x"}]})
    health = asyncio.run(router(one, two, "http://127.0.0.1:1", "https://ollama.com").health_check())
    assert health["ollama_available"] is True
    assert health["models_available"]["local_powerful"] == {
        "name": "middle-model", "available": True, "endpoints": [one.url]}
    assert health["models_available"]["most_capable"]["available"] is False
    assert "http://127.0.0.1:1: " in health["error"] and "https://ollama.com: not a local endpoint" in health["error"]
    assert one.chats == [] and two.chats == []


def test_a_server_without_models_is_available_and_no_server_is_not(fakes, router):  # noqa: F811
    (empty,) = fakes({"models": []})
    health = asyncio.run(router(empty).health_check())
    assert health["ollama_available"] is True and "error" not in health
    health = asyncio.run(router("http://127.0.0.1:1").health_check())
    assert health["ollama_available"] is False and health["error"]
