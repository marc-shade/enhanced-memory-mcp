"""Local-first embedder, fused semantic_recall, ranking prior and validity,
non-blocking create_entities, and the stateless HTTP transport.

Everything here is offline: embedding backends are throwaway localhost HTTP
servers, the lexical path and the dense path are fakes, the database is a
temporary sqlite file. Nothing touches the live DB or Qdrant.

Gaps / not covered: the real Qdrant query and real ollama are not exercised
(the dense path is faked at semantic_recall_json); the HTTP test runs the ASGI
app in-process, not a socket-bound uvicorn server; a real server restart is
modelled by building a second app, not by killing a process.
"""

import asyncio
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import embedding_providers as ep
import semantic_vector_tools as svt


# ---------------------------------------------------------------- embedder --


def _serve(dim=3, status=200):
    hits = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            hits.append(body["model"])
            payload = json.dumps({"embedding": [0.1] * dim}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", hits


def _dead_url():
    srv = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = srv.server_address[1]
    srv.server_close()
    return f"http://127.0.0.1:{port}"


def test_embedder_prefers_local_and_never_touches_lan(monkeypatch):
    s1, local, hits_local = _serve()
    s2, lan, hits_lan = _serve()
    monkeypatch.setenv("MEMORY_EMBED_LOCAL_URL", local)
    monkeypatch.setenv("MEMORY_EMBED_LAN_URL", lan)
    out = ep.embed_with_fallback(["a", "b"], "embeddinggemma")
    assert out.backend == "local" and len(out.vectors) == 2
    assert hits_local == ["embeddinggemma"] * 2 and hits_lan == []
    s1.shutdown(), s2.shutdown()


def test_embedder_falls_back_to_lan_with_same_model(monkeypatch):
    s2, lan, hits_lan = _serve()
    monkeypatch.setenv("MEMORY_EMBED_LOCAL_URL", _dead_url())
    monkeypatch.setenv("MEMORY_EMBED_LAN_URL", lan)
    monkeypatch.setenv("MEMORY_EMBED_CONNECT_TIMEOUT_S", "1")
    out = ep.embed_with_fallback(["a"], "embeddinggemma")
    assert out.backend == "lan" and hits_lan == ["embeddinggemma"]
    assert out.attempts and out.attempts[0]["backend"] == "local"
    s2.shutdown()


def test_embedder_lan_missing_model_is_failure_not_fallback_model(monkeypatch):
    s2, lan, hits = _serve(status=404)
    monkeypatch.setenv("MEMORY_EMBED_LOCAL_URL", _dead_url())
    monkeypatch.setenv("MEMORY_EMBED_LAN_URL", lan)
    with pytest.raises(ep.EmbedUnavailable) as ei:
        ep.embed_with_fallback(["a"], "embeddinggemma")
    assert len(ei.value.attempts) == 2
    assert set(hits) == {"embeddinggemma"}  # no other model was tried
    s2.shutdown()


def test_embedder_legacy_url_becomes_lan_fallback(monkeypatch):
    monkeypatch.delenv("MEMORY_EMBED_LAN_URL", raising=False)
    monkeypatch.setenv("MEMORY_EMBED_LOCAL_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("MEMORY_OLLAMA_URL", "http://lan-host:11434/")
    assert [b[0] for b in ep.embed_backends()] == ["local", "lan"]
    assert ep.embed_backends()[1][1] == "http://lan-host:11434"


# ------------------------------------------------------------ fused recall --


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "m.db"
    c = sqlite3.connect(p)
    c.executescript(
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, entity_type TEXT,"
        " superseded_by INTEGER, valid_until TEXT);"
        "INSERT INTO entities VALUES (1,'lesson-a','reasoning_lesson/x',NULL,NULL),"
        "(2,'curated-b','auto_memory/feedback',NULL,NULL),"
        "(3,'old-c','auto_memory/project',2,'2026-01-01 00:00:00'),"
        "(4,'expired-d','auto_memory/project',NULL,'2020-01-01 00:00:00'),"
        "(5,'live-e','auto_memory/project',NULL,'2999-01-01 00:00:00');"
    )
    c.commit()
    c.close()
    return p


def _dense_fake(names_scores, error=None, embedder="local"):
    async def f(db_path, q, n, v=None, s=None, include_superseded=False):
        if error:
            return json.dumps({"query": q, "error": error, "results": []})
        return json.dumps(
            {
                "embedder": embedder,
                "results": [
                    {"name": n_, "entity_type": t, "score": sc}
                    for n_, t, sc in names_scores
                ],
            }
        )

    return f


def _lex_fake(items, fail=False, seen=None):
    async def f(q, n, v=None, s=None, match=None):
        if seen is not None:
            seen.append(match)
        if fail:
            raise ConnectionError("daemon down")
        return {
            "success": True,
            "results": [{"name": a, "entityType": b} for a, b in items],
        }

    return f


def test_fused_recall_asks_the_lexical_path_for_any_term_matching(tmp_path, monkeypatch):
    """A question-style query matched nothing under all-terms matching
    (measured 2026-11-12), so the fused tool must request match="any"."""
    db = tmp_path / "m.db"
    sqlite3.connect(db).close()
    seen = []
    _run(db, monkeypatch, _dense_fake([]), _lex_fake([("a", "t")], seen=seen))
    assert seen == ["any"]


def _run(db, monkeypatch, dense, lex, **kw):
    monkeypatch.setattr(svt, "semantic_recall_json", dense)
    raw = asyncio.new_event_loop().run_until_complete(
        svt.fused_recall_json(db, "q", 5, search_nodes_fn=lex, **kw)
    )
    return json.loads(raw)


def test_default_is_fused_and_reports_backend(db, monkeypatch):
    out = _run(
        db,
        monkeypatch,
        _dense_fake([("curated-b", "auto_memory/feedback", 0.8)]),
        _lex_fake([("lesson-a", "reasoning_lesson/x")]),
    )
    assert out["mode"] == "hybrid" and "degraded" not in out
    assert out["embedder"] == "local"
    names = {r["name"]: r for r in out["results"]}
    assert names["lesson-a"]["lexical_rank"] == 1 and names["lesson-a"]["dense_rank"] is None
    assert names["curated-b"]["score"] == 0.8 and names["lesson-a"]["score"] is None
    assert out["confidence"] == 0.8


def test_degrades_to_lexical_when_embedder_down(db, monkeypatch):
    out = _run(
        db,
        monkeypatch,
        _dense_fake([], error="EmbedUnavailable: no embedding backend answered"),
        _lex_fake([("lesson-a", "reasoning_lesson/x")]),
    )
    assert out["mode"] == "lexical-only"
    assert "dense failed" in out["degraded"] and "EmbedUnavailable" in out["degraded"]
    assert [r["name"] for r in out["results"]] == ["lesson-a"]


def test_degrades_to_dense_when_lexical_down(db, monkeypatch):
    out = _run(
        db,
        monkeypatch,
        _dense_fake([("curated-b", "auto_memory/feedback", 0.7)]),
        _lex_fake([], fail=True),
    )
    assert out["mode"] == "dense-only" and "lexical failed" in out["degraded"]
    assert out["results"][0]["name"] == "curated-b"


def test_both_down_is_an_error_not_empty_success(db, monkeypatch):
    out = _run(db, monkeypatch, _dense_fake([], error="boom"), _lex_fake([], fail=True))
    assert out["error"] and out["results"] == []


def test_curated_outranks_lesson_at_equal_relevance(db, monkeypatch):
    # lesson-a leads the lexical list, curated-b leads the dense list: equal RRF
    # score, lesson wins the tie-break unless the curated prior applies.
    dense = _dense_fake([("curated-b", "auto_memory/feedback", 0.8)])
    lex = _lex_fake([("lesson-a", "reasoning_lesson/x")])
    out = _run(db, monkeypatch, dense, lex)
    assert [r["name"] for r in out["results"]] == ["curated-b", "lesson-a"]
    # Both priors off: the raw tie-break puts the lesson first.
    monkeypatch.setenv("MEMORY_CURATED_BOOST", "0")
    monkeypatch.setenv("MEMORY_AUTO_TYPE_WEIGHT", "1")
    out0 = _run(db, monkeypatch, dense, lex)
    assert [r["name"] for r in out0["results"]] == ["lesson-a", "curated-b"]
    # The lesson demotion alone (no curated boost) is enough to reorder them,
    # and it scales the lesson's score by exactly the configured weight.
    monkeypatch.setenv("MEMORY_AUTO_TYPE_WEIGHT", "0.6")
    out1 = _run(db, monkeypatch, dense, lex)
    assert [r["name"] for r in out1["results"]] == ["curated-b", "lesson-a"]
    raw = {r["name"]: r["rrf_score"] for r in out0["results"]}
    demoted = {r["name"]: r["rrf_score"] for r in out1["results"]}
    assert demoted["lesson-a"] == pytest.approx(raw["lesson-a"] * 0.6, abs=1e-6)
    assert demoted["curated-b"] == raw["curated-b"]


def test_non_lesson_auto_types_are_not_demoted(db, monkeypatch):
    dense = _dense_fake([("episode-x", "session_episode/decision", 0.8)])
    monkeypatch.setenv("MEMORY_AUTO_TYPE_WEIGHT", "1")
    base = _run(db, monkeypatch, dense, _lex_fake([]))["results"][0]["rrf_score"]
    monkeypatch.setenv("MEMORY_AUTO_TYPE_WEIGHT", "0.6")
    assert _run(db, monkeypatch, dense, _lex_fake([]))["results"][0]["rrf_score"] == base


def test_superseded_and_expired_excluded_by_default(db, monkeypatch):
    dense = _dense_fake(
        [
            ("old-c", "auto_memory/project", 0.9),
            ("expired-d", "auto_memory/project", 0.85),
            ("live-e", "auto_memory/project", 0.8),
        ]
    )
    out = _run(db, monkeypatch, dense, _lex_fake([]))
    assert [r["name"] for r in out["results"]] == ["live-e"]
    assert out["excluded_invalid"] == 2


def test_superseded_marked_when_included(db, monkeypatch):
    dense = _dense_fake(
        [("old-c", "auto_memory/project", 0.9), ("live-e", "auto_memory/project", 0.8)]
    )
    out = _run(db, monkeypatch, dense, _lex_fake([]), include_superseded=True)
    by = {r["name"]: r for r in out["results"]}
    assert by["old-c"]["superseded_by"] == 2 and by["old-c"]["superseded_by_name"] == "curated-b"
    assert by["old-c"]["valid_until"] == "2026-01-01 00:00:00"
    assert "superseded_by" not in by["live-e"]


def _entities_db(path, columns: str, rows: str):
    c = sqlite3.connect(path)
    c.executescript(f"CREATE TABLE entities ({columns}); INSERT INTO entities VALUES {rows};")
    c.commit()
    c.close()
    return path


_THREE = [("old", "auto_memory/x", 0.9), ("gone", "auto_memory/x", 0.85), ("live", "auto_memory/x", 0.8)]


def test_missing_expiry_column_keeps_the_superseded_filter(tmp_path, monkeypatch):
    p = _entities_db(
        tmp_path / "old.db",
        "id INTEGER PRIMARY KEY, name TEXT, entity_type TEXT, superseded_by INTEGER, created_at TEXT",
        "(1,'old','auto_memory/x',3,'2026-01-01'),(2,'gone','auto_memory/x',NULL,'2026-01-01'),"
        "(3,'live','auto_memory/x',NULL,'2026-01-01')",
    )
    out = _run(p, monkeypatch, _dense_fake(_THREE), _lex_fake([]))
    assert "degraded" not in out
    assert [r["name"] for r in out["results"]] == ["gone", "live"]
    assert out["excluded_invalid"] == 1
    # The date that is there still arrives.
    assert svt._validity_by_name(p, ["live"])["live"]["created_at"] == "2026-01-01"


def test_neither_date_column_keeps_the_superseded_filter(tmp_path, monkeypatch):
    p = _entities_db(
        tmp_path / "oldest.db",
        "id INTEGER PRIMARY KEY, name TEXT, superseded_by INTEGER",
        "(1,'old',3),(2,'gone',NULL),(3,'live',NULL)",
    )
    out = _run(p, monkeypatch, _dense_fake(_THREE), _lex_fake([]))
    assert "degraded" not in out
    assert [r["name"] for r in out["results"]] == ["gone", "live"]


@pytest.mark.parametrize(
    "expiry", ["VALID_UNTIL TEXT DEFAULT '2020-01-01'", "valid_until TEXT GENERATED ALWAYS AS ('2020-01-01') STORED"]
)
def test_every_column_sqlite_can_read_counts_as_present(tmp_path, monkeypatch, expiry):
    p = tmp_path / "odd.db"
    c = sqlite3.connect(p)
    c.executescript(
        f"CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, superseded_by INTEGER, CREATED_AT TEXT, {expiry});"
        "INSERT INTO entities (id, name, CREATED_AT) VALUES (1, 'gone', '2019-05-05');"
    )
    c.commit()
    c.close()
    row = svt._validity_by_name(p, ["gone"])["gone"]
    assert (row["expired"], row["created_at"]) == (True, "2019-05-05")
    out = _run(p, monkeypatch, _dense_fake([("gone", "auto_memory/x", 0.9)]), _lex_fake([]))
    assert (out["results"], out["excluded_invalid"]) == ([], 1)


def test_full_schema_returns_both_dates(tmp_path):
    p = _entities_db(
        tmp_path / "full.db",
        "id INTEGER PRIMARY KEY, name TEXT, superseded_by INTEGER, valid_until TEXT, created_at TEXT",
        "(1,'old',2,'2020-01-01 00:00:00','2019-05-05 00:00:00'),(2,'live',NULL,NULL,'2026-02-02 00:00:00')",
    )
    assert svt._validity_by_name(p, ["old", "live", "absent"]) == {
        "old": {
            "superseded_by": 2,
            "valid_until": "2020-01-01 00:00:00",
            "expired": True,
            "superseded_by_name": "live",
            "created_at": "2019-05-05 00:00:00",
        },
        "live": {
            "superseded_by": None,
            "valid_until": None,
            "expired": False,
            "superseded_by_name": None,
            "created_at": "2026-02-02 00:00:00",
        },
    }


def test_database_without_superseded_by_is_reported_as_degraded(tmp_path, monkeypatch):
    p = _entities_db(tmp_path / "bad.db", "id INTEGER PRIMARY KEY, name TEXT", "(1,'live')")
    out = _run(p, monkeypatch, _dense_fake(_THREE), _lex_fake([]))
    assert "superseded_by" in out["degraded"]


# ------------------------------------------------ create_entities ordering --


@pytest.mark.asyncio
async def test_create_entities_returns_while_enrichment_hangs(monkeypatch):
    import server

    async def fake_create(entities):
        return {"success": True, "count": 1, "results": [{"id": 7, "name": "n"}]}

    async def hang(entities):
        await asyncio.sleep(60)

    async def score(entities):
        return {"scored": 0}

    monkeypatch.setattr(server.memory_client, "create_entities", fake_create)
    monkeypatch.setattr(server, "_enrich_new_entities", hang)
    monkeypatch.setattr(server, "_score_and_tier_entities", score)
    monkeypatch.setenv("MEMORY_WRITE_ENRICH_WAIT_S", "0.2")
    t0 = time.monotonic()
    out = await server.create_entities.fn(
        [{"name": "n", "entityType": "t", "observations": ["o"]}]
    )
    elapsed = time.monotonic() - t0
    for t in list(server._POST_WRITE_TASKS):
        t.cancel()
    assert elapsed < 3, elapsed
    assert out["created"] == 1
    assert out["contextual_enrichment"] == {"status": "scheduled", "background": True}


# -------------------------------------------------------------- transport --


def test_http_kwargs_env_selection():
    import server

    sse = server._http_run_kwargs({"MCP_TRANSPORT": "sse"})
    assert sse == {"transport": "sse", "host": "127.0.0.1", "port": 9106}
    st = server._http_run_kwargs({"MCP_TRANSPORT": "streamable-http", "MCP_PORT": "9107"})
    assert st == {
        "transport": "streamable-http",
        "host": "127.0.0.1",
        "port": 9107,
        "stateless_http": True,
    }
    assert server._http_run_kwargs(
        {"MCP_TRANSPORT": "http", "MCP_STATELESS_HTTP": "0"}
    )["stateless_http"] is False
    with pytest.raises(ValueError):
        server._http_run_kwargs({"MCP_TRANSPORT": "sse", "MCP_HOST": "0.0.0.0"})


def test_stateless_http_app_answers_tool_call_without_session(monkeypatch):
    from starlette.testclient import TestClient

    import server

    async def fake_search(query, limit=10, viewer_agent=None, scope=None):
        return {"success": True, "results": [{"name": "x"}], "confidence": 0.5}

    monkeypatch.setattr(server.memory_client, "search_nodes", fake_search)
    headers = {"Accept": "application/json, text/event-stream"}
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search_nodes", "arguments": {"query": "q"}},
    }
    # two independently built apps = a server restart between calls; the client
    # sends no session id either time and both calls must succeed.
    for _ in range(2):
        app = server.app.http_app(transport="streamable-http", stateless_http=True)
        with TestClient(app) as client:
            r = client.post("/mcp", json=body, headers=headers)
        assert r.status_code == 200, r.text
        data = [ln[5:] for ln in r.text.splitlines() if ln.startswith("data:")]
        msg = json.loads(data[-1] if data else r.text)
        assert "error" not in msg, msg
        assert msg["result"]["isError"] is False
        assert msg["result"]["structuredContent"]["results"] == [{"name": "x"}]
