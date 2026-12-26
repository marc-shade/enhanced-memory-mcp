"""The enrichment wait is one setting, and no write lock is held while waiting.

Two things changed on 2026-11-11 after a cold model on the builder took 75.8 s to
load and every such call fell back to the template at the old 30 s limit:

- `contextual_llm.OLLAMA_TIMEOUT_S` (default 120, env ENRICHMENT_OLLAMA_TIMEOUT_S) is
  the limit handed to the HTTP call. A slower answer than the limit is the template,
  reported as such; a faster one is the model's sentence.
- `server._enrich_new_entities` commits after each entity. Before, the first insert
  opened a write transaction that stayed open while the next entity waited on the
  model, so any other writer got "database is locked" for up to the whole wait.

The slow endpoint is a real local HTTP server on 127.0.0.1 that sleeps before it
answers; nothing outside this process is contacted.

Gaps / not covered: a real 120 s wait is not run (the limit is shortened to keep the
test fast); a batch against an endpoint that hangs still costs one full wait per
entity; the live database and daemon are not touched.
"""

import importlib
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import contextual_llm
from contextual_llm import ContextualPrefixGenerator


@pytest.fixture
def slow_ollama():
    """A local stand-in for ollama that answers /api/generate after `delay` seconds."""
    state = {"delay": 0.0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            time.sleep(state["delay"])
            body = json.dumps(
                {"response": "A slow but real sentence.", "prompt_eval_count": 7, "eval_count": 5}
            ).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the client gave up first; that is the case under test

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def _gen(url):
    gen = ContextualPrefixGenerator()
    gen.ollama_url = url
    return gen


@pytest.mark.asyncio
async def test_answer_slower_than_the_limit_is_the_template(slow_ollama, monkeypatch):
    slow_ollama["delay"] = 1.0
    monkeypatch.setattr(contextual_llm, "OLLAMA_TIMEOUT_S", 0.2)
    gen = _gen(slow_ollama["url"])
    prefix, ti, to = await gen.generate_prefix("e1", "reference", ["an observation"])
    assert prefix.startswith("[Context: This is a ")
    assert (ti, to) == (0, 0)
    assert gen.get_stats()["backend"] == "template"
    assert gen.get_stats()["using_fallback"] is True


@pytest.mark.asyncio
async def test_same_slow_answer_inside_a_longer_limit_is_the_model(slow_ollama, monkeypatch):
    slow_ollama["delay"] = 1.0
    monkeypatch.setattr(contextual_llm, "OLLAMA_TIMEOUT_S", 10.0)
    gen = _gen(slow_ollama["url"])
    prefix, ti, to = await gen.generate_prefix("e1", "reference", ["an observation"])
    assert prefix == "[Context: A slow but real sentence.]"
    assert (ti, to) == (7, 5)
    assert gen.get_stats()["backend"] == "ollama"
    assert gen.get_stats()["using_fallback"] is False


def test_default_limit_is_120_seconds_and_the_env_var_overrides_it(monkeypatch):
    try:
        monkeypatch.delenv("ENRICHMENT_OLLAMA_TIMEOUT_S", raising=False)
        assert importlib.reload(contextual_llm).OLLAMA_TIMEOUT_S == 120.0
        monkeypatch.setenv("ENRICHMENT_OLLAMA_TIMEOUT_S", "45")
        assert importlib.reload(contextual_llm).OLLAMA_TIMEOUT_S == 45.0
    finally:
        monkeypatch.undo()
        importlib.reload(contextual_llm)


@pytest.mark.asyncio
async def test_no_write_lock_is_held_while_the_next_entity_waits(tmp_path, monkeypatch):
    import server

    db = tmp_path / "memory.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT);"
        "CREATE TABLE observations (entity_id INTEGER, content TEXT, created_at TEXT);"
        "CREATE TABLE other_writer (n INTEGER);"
        "INSERT INTO entities (id, name) VALUES (1, 'first'), (2, 'second');"
        "INSERT INTO observations VALUES (1, 'o1', '2026-11-11 10:00:00'), (2, 'o2', '2026-11-11 10:00:00');"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(server, "DB_PATH", db)

    attempts = []

    class Gen:
        calls = 0

        async def generate_prefix(self, entity_name, entity_type, observations):
            Gen.calls += 1
            if Gen.calls == 2:
                # the first entity's prefix has been inserted; another writer arrives
                # while this entity is "waiting on the model"
                other = sqlite3.connect(db, timeout=0.2)
                try:
                    other.execute("INSERT INTO other_writer VALUES (1)")
                    other.commit()
                    attempts.append("ok")
                except sqlite3.OperationalError as e:
                    attempts.append(str(e))
                finally:
                    other.close()
            return f"[Context: about {entity_name}]", 1, 1

        def get_stats(self):
            return {"backend": "ollama", "using_fallback": False}

    monkeypatch.setattr(contextual_llm, "get_prefix_generator", lambda: Gen())
    result = await server._enrich_new_entities(
        [
            {"name": "first", "entityType": "reference", "observations": ["o1"]},
            {"name": "second", "entityType": "reference", "observations": ["o2"]},
        ]
    )
    assert attempts == ["ok"]
    assert result["enriched"] == 2 and result["failed"] == 0
    rows = sqlite3.connect(db).execute(
        "SELECT entity_id, content FROM observations WHERE content LIKE '[Context:%' ORDER BY entity_id"
    ).fetchall()
    assert rows == [(1, "[Context: about first]"), (2, "[Context: about second]")]
