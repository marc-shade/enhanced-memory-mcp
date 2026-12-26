#!/usr/bin/env python3
"""End-to-end canary for the enhanced-memory stack.

Question answered: does a fact written through the server's real front door
become findable by meaning, on the same path the per-prompt recall hook uses?
Earlier failures (per-prompt recall, lifecycle jobs, sync) were silent because
nothing exercised the whole chain. Every stage below can fail on its own and
names itself in the output.

Stages, in order (live mode):
  write         create_entities through the MCP front door (fastmcp client)
  sqlite        the entity and this run's nonce are in memory.db (read-only)
  vector        a Qdrant point exists for the entity id within --vector-wait
  recall        semantic_recall, queried by a PARAPHRASE, returns the entity
  hook_embed    the hook's embed request (embeddinggemma via ollama) answers
  hook_query    the hook's Qdrant query (limit 3, score_threshold 0.50) returns
                the entity AND it survives the hook's SQL gate
  cleanup       see below

Dry mode (the default) writes nothing anywhere. It runs read-only probes: MCP
reachable and exposing the needed tools, memory.db readable, the embed request
answers, the Qdrant collection exists. Pass --live to write the canary entity.

Cleanup: the server exposes no delete, archive or tombstone tool (checked by
grep over the tool surface). So the canary reuses ONE fixed entity name. The
server's create_entities APPENDS observations to an existing name, so the write
stage first deletes that entity's prior observations by SQL (only for a row
whose name is the canary name AND whose type is canary_probe; any other type
under that name is refused). Without that, each run added a nonce line and the
entity's embedding drifted under the hook floor (0.578 -> 0.50 in five runs,
measured on live 2026-11-12). The cleanup stage then counts nonce lines and
fails unless exactly one remains.

Exit status: 0 healthy; otherwise 10 + the index of the first failed stage
(write=10 ... cleanup=16, dry probes 20-23). The JSON summary on stdout lists
every stage with ok/detail, and one "FAIL <stage>: <reason>" line per failure
goes to stderr.

Configuration (flag, then env, then default):
  --mcp-url      EM_CANARY_MCP_URL     http://127.0.0.1:9106/mcp
  --db           EM_CANARY_DB          ~/.claude/enhanced_memories/memory.db
  --ollama-url   EM_CANARY_OLLAMA_URL  http://127.0.0.1:11434
  --qdrant-url   EM_CANARY_QDRANT_URL  http://127.0.0.1:6333
  --collection   EM_CANARY_COLLECTION  enhanced_memory__embeddinggemma
  --model        EM_CANARY_MODEL       embeddinggemma

The hook request shapes mirror ~/.claude/hooks/system_router_userprompt.py
(_proactive_recall), read-only: POST {ollama}/api/embeddings {model, prompt};
POST {qdrant}/collections/{c}/points/query {query, limit 3, score_threshold
0.50, with_payload}; then the entities join that drops archive/quarantine
tiers, archived or superseded rows, reasoning_lesson and session_episode types.

Gaps / not covered: --live was never run against the real stack by the author
(the contract forbids it), so the default paraphrase clearing the hook's 0.50
cosine floor on the real embedding model is UNVERIFIED; the default MCP URL path
(/mcp vs /sse) is a guess to be set per deployment; a re-run of the fixed name
may not re-index the vector (the vector stage then fails, which is itself a
true finding); the hook SQL gate is a copy and can drift from the hook; the
canary does not exercise the sync, decay or consolidation jobs, the
search_nodes lexical path, or scoped/viewer filtering. Tests cover each stage
failing against fakes (a local HTTP server and an in-memory MCP double), not
against the real services.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

try:
    from recall_gate_sql import (
        CANONICAL_HOOK_GATE_SQL,
        build_hook_gate_sql,
        count_untagged_curated,
        verify_gate_rejects_ineligible,
    )
except ImportError:
    from ops.recall_gate_sql import (
        CANONICAL_HOOK_GATE_SQL,
        build_hook_gate_sql,
        count_untagged_curated,
        verify_gate_rejects_ineligible,
    )

CANARY_NAME = "canary:memory-pipeline-probe"
CANARY_TYPE = "canary_probe"
CANARY_FACT = (
    "Pipeline probe fact: the copper kettle in the lighthouse annex is "
    "recalibrated every ninth Tuesday by the tide clerk."
)
# A question about the fact, not the entity name. Measured 2026-11-12 with
# embeddinggemma: this scores 0.578 against the fact, above the hook's 0.50
# floor. A full synonym swap ("brass teapot at the beacon outbuilding") scored
# 0.415: rank 1, but under the floor, so the hook would inject nothing for it.
# The margin is thin; if the hook stage fails with the vector stage passing,
# check the score before suspecting the pipeline.
CANARY_PARAPHRASE = (
    "Who recalibrates the copper kettle in the lighthouse annex, and how often?"
)

HOOK_LIMIT = 3
HOOK_SCORE_THRESHOLD = 0.50

STAGES = ["write", "sqlite", "vector", "recall", "hook_embed", "hook_query", "cleanup"]
DRY_STAGES = ["dry_mcp", "dry_sqlite", "dry_embed", "dry_qdrant"]
EXIT_BASE = {s: 10 + i for i, s in enumerate(STAGES)}
EXIT_BASE.update({s: 20 + i for i, s in enumerate(DRY_STAGES)})

HOOK_GATE_SQL = CANONICAL_HOOK_GATE_SQL


class StageFailure(Exception):
    """A stage did not meet its contract; the message is the reason."""


@dataclass
class Config:
    mcp_url: str
    db_path: Path
    ollama_url: str
    qdrant_url: str
    collection: str
    model: str
    live: bool = False
    vector_wait: float = 20.0
    http_timeout: float = 5.0
    name: str = CANARY_NAME
    fact: str = CANARY_FACT
    paraphrase: str = CANARY_PARAPHRASE


# --- transports -------------------------------------------------------------

HttpFn = Callable[[str, str, Any, float], "tuple[int, Any]"]


def http_json(method: str, url: str, body: Any, timeout: float) -> tuple[int, Any]:
    """JSON over HTTP. Returns (status, parsed body); raises StageFailure only
    when the socket itself is unusable (refused, DNS, timeout)."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            status = r.status
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        status = exc.code
    except (urllib.error.URLError, OSError) as exc:
        raise StageFailure(f"cannot reach {url}: {exc}") from exc
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, raw.decode("utf-8", "replace")


MCP_CALL_TIMEOUT_ENV = "EM_MCP_CALL_TIMEOUT_S"
MCP_CALL_TIMEOUT_DEFAULT = 180.0


def mcp_call_timeout() -> float:
    raw = os.environ.get(MCP_CALL_TIMEOUT_ENV)
    if not raw:
        return MCP_CALL_TIMEOUT_DEFAULT
    try:
        value = float(raw)
    except ValueError as exc:
        raise StageFailure(f"{MCP_CALL_TIMEOUT_ENV} is not a number: {raw!r}") from exc
    if value <= 0:
        raise StageFailure(f"{MCP_CALL_TIMEOUT_ENV} must be positive, got {value}")
    return value


class McpSession:
    """Real front door: a fastmcp client session. Tests substitute a double
    exposing the same two coroutines.

    The timeout is not optional. Measured 2026-11-12 against fastmcp 2.14.1 on
    stateless streamable HTTP: a client built without one drops the connection
    after 5 s and then waits FOREVER for the answer (the server logs
    ClosedResourceError when it tries to reply). Any tool call slower than 5 s
    therefore hung its caller for good: the canary, the file reconcile and the
    lifecycle runner all come through here. With a timeout the call either
    returns or raises.
    """

    def __init__(self, url: str, timeout: float | None = None):
        self._url = url
        self._timeout = mcp_call_timeout() if timeout is None else float(timeout)
        self._client: Any = None

    async def __aenter__(self) -> "McpSession":
        try:
            from fastmcp import Client
        except ImportError as exc:  # fastmcp is already a dependency of the server
            raise StageFailure(f"fastmcp client unavailable: {exc}") from exc
        self._client = Client(self._url, timeout=self._timeout)
        try:
            await asyncio.wait_for(self._client.__aenter__(), timeout=self._timeout + 5)
        except Exception as exc:
            raise StageFailure(f"cannot connect to MCP server {self._url}: {exc}") from exc
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)

    async def _bounded(self, what: str, coro: Awaitable[Any]) -> Any:
        # Second bound, outside the library: whatever the client does with its
        # own timeout, this caller never waits past it.
        try:
            return await asyncio.wait_for(coro, timeout=self._timeout + 5)
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise StageFailure(
                f"{what} got no answer from {self._url} within {self._timeout:.0f}s"
            ) from exc

    async def list_tool_names(self) -> list[str]:
        return [t.name for t in await self._bounded("list_tools", self._client.list_tools())]

    async def call(self, tool: str, args: dict[str, Any]) -> Any:
        res = await self._bounded(tool, self._client.call_tool(tool, args))
        return _unwrap(res)


def _unwrap(res: Any) -> Any:
    data = getattr(res, "data", None)
    if data is not None:
        return data
    content = getattr(res, "content", None)
    if content:
        text = getattr(content[0], "text", None)
        if text is not None:
            try:
                return json.loads(text)
            except ValueError:
                return text
    return res


McpFactory = Callable[[str], Any]


# --- helpers ----------------------------------------------------------------


def _ro_connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise StageFailure(f"memory.db not found at {path}")
    try:
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2)
    except sqlite3.Error as exc:
        raise StageFailure(f"cannot open {path} read-only: {exc}") from exc


def _embed(cfg: Config, http: HttpFn, text: str, stage_hint: str) -> list[float]:
    """The hook's embed request, verbatim shape."""
    status, body = http(
        "POST",
        f"{cfg.ollama_url}/api/embeddings",
        {"model": cfg.model, "prompt": text[:2000]},
        cfg.http_timeout,
    )
    if status != 200:
        raise StageFailure(
            f"embed request returned HTTP {status} for model {cfg.model}: {str(body)[:160]}"
        )
    vec = body.get("embedding") if isinstance(body, dict) else None
    if not vec:
        raise StageFailure("embed response held no embedding vector")
    return vec


def _parse_recall(payload: Any) -> dict[str, Any]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError as exc:
            raise StageFailure(f"semantic_recall returned non-JSON: {payload[:120]}") from exc
    if not isinstance(payload, dict):
        raise StageFailure(f"semantic_recall returned {type(payload).__name__}, not an object")
    return payload


def _entity_id(conn: sqlite3.Connection, name: str) -> int | None:
    row = conn.execute("SELECT id FROM entities WHERE name = ?", (name,)).fetchone()
    return None if row is None else int(row[0])


# --- stages -----------------------------------------------------------------


def _prune_prior_observations(cfg: Config) -> int:
    """Delete the canary entity's own prior observations; return how many.

    create_entities appends to an existing name, so without this the fixed
    entity grows a line per run. Touches nothing unless the row is the canary:
    same name AND type canary_probe. A different type under the canary name is
    somebody else's memory and is refused.
    """
    if not cfg.db_path.exists():
        raise StageFailure(f"memory.db not found at {cfg.db_path}")
    conn = sqlite3.connect(str(cfg.db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        row = conn.execute(
            "SELECT id, entity_type FROM entities WHERE name = ?", (cfg.name,)
        ).fetchone()
        if row is None:
            return 0
        if row[1] != CANARY_TYPE:
            raise StageFailure(
                f"entity {cfg.name!r} exists with type {row[1]!r}, not {CANARY_TYPE!r}: "
                "refusing to touch it"
            )
        cur = conn.execute("DELETE FROM observations WHERE entity_id = ?", (int(row[0]),))
        conn.commit()
        return cur.rowcount
    except sqlite3.Error as exc:
        raise StageFailure(f"could not prune prior canary observations: {exc}") from exc
    finally:
        conn.close()


def _ensure_canary_visibility(cfg: Config) -> None:
    """Ensure the canary probe entity itself has cluster visibility when the
    entity_visibility table exists, without overriding an explicit private tag."""
    if not cfg.db_path.exists():
        return
    conn = sqlite3.connect(str(cfg.db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        has_vis = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_visibility'"
        ).fetchone()
        if not has_vis:
            return
        row = conn.execute(
            "SELECT id, entity_type FROM entities WHERE name = ?", (cfg.name,)
        ).fetchone()
        if row is None or row[1] != CANARY_TYPE:
            return
        conn.execute(
            "INSERT OR IGNORE INTO entity_visibility (entity_id, visibility, set_by) "
            "VALUES (?, 'cluster', 'memory_canary')",
            (int(row[0]),),
        )
        conn.commit()
    finally:
        conn.close()


async def stage_write(cfg: Config, mcp: Any, ctx: dict[str, Any]) -> str:
    nonce = uuid.uuid4().hex[:12]
    ctx["nonce"] = nonce
    ctx["started"] = time.time()
    pruned = _prune_prior_observations(cfg)
    res = await mcp.call(
        "create_entities",
        {
            "entities": [
                {
                    "name": cfg.name,
                    "entityType": CANARY_TYPE,
                    "observations": [cfg.fact, f"canary-nonce: {nonce}"],
                    "origin": {"agent": "memory_canary", "channel": "ops"},
                }
            ]
        },
    )
    # The server's create_entities answers {"created", "failed", "results"}
    # with no "success" key (measured against the real server 2026-11-12); the
    # socket service answers with "success". Accept either, but only when the
    # canary's own name came back with an id and nothing failed.
    landed = isinstance(res, dict) and any(
        isinstance(r, dict) and r.get("name") == cfg.name and r.get("id") is not None
        for r in res.get("results") or []
    )
    refused = not isinstance(res, dict) or res.get("success") is False or res.get("failed")
    if refused or not (landed or res.get("success") is True):
        raise StageFailure(f"create_entities did not report success: {str(res)[:200]}")
    _ensure_canary_visibility(cfg)
    return f"created/updated {cfg.name} nonce={nonce}, pruned {pruned} prior lines"


def stage_sqlite(cfg: Config, ctx: dict[str, Any]) -> str:
    conn = _ro_connect(cfg.db_path)
    try:
        eid = _entity_id(conn, cfg.name)
        if eid is None:
            raise StageFailure(f"entity {cfg.name!r} not in {cfg.db_path} after write")
        row = conn.execute(
            "SELECT 1 FROM observations WHERE entity_id = ? AND content LIKE ?",
            (eid, f"%{ctx['nonce']}%"),
        ).fetchone()
        if row is None:
            raise StageFailure(
                f"entity {eid} exists but holds no observation with this run's nonce "
                "(write did not land, or the daemon writes a different database)"
            )
    finally:
        conn.close()
    ctx["entity_id"] = eid
    return f"entity id {eid} holds nonce {ctx['nonce']}"


async def stage_vector(cfg: Config, http: HttpFn, ctx: dict[str, Any]) -> str:
    eid = ctx["entity_id"]
    url = f"{cfg.qdrant_url}/collections/{cfg.collection}/points"
    deadline = time.monotonic() + cfg.vector_wait
    last = "no response"
    while True:
        status, body = http("POST", url, {"ids": [eid], "with_payload": True}, cfg.http_timeout)
        if status == 200 and isinstance(body, dict) and body.get("result"):
            pt = body["result"][0]
            pname = (pt.get("payload") or {}).get("name")
            if pname != cfg.name:
                raise StageFailure(f"point {eid} carries name {pname!r}, expected {cfg.name!r}")
            return f"point {eid} present in {cfg.collection}"
        last = f"HTTP {status}, result={str(body)[:120]}"
        if status not in (200, 404) and status >= 400:
            raise StageFailure(f"Qdrant retrieve failed: {last}")
        if time.monotonic() >= deadline:
            raise StageFailure(
                f"no vector point for entity {eid} in {cfg.collection} within "
                f"{cfg.vector_wait:g}s ({last})"
            )
        await asyncio.sleep(min(0.5, max(0.01, deadline - time.monotonic())))


async def stage_recall(cfg: Config, mcp: Any, ctx: dict[str, Any]) -> str:
    raw = await mcp.call("semantic_recall", {"query": cfg.paraphrase, "limit": 10})
    payload = _parse_recall(raw)
    names = [r.get("name") for r in payload.get("results", []) if isinstance(r, dict)]
    if cfg.name not in names:
        raise StageFailure(
            f"paraphrase query did not surface {cfg.name!r}; got {names[:5]} "
            f"(confidence={payload.get('confidence')})"
        )
    return f"rank {names.index(cfg.name) + 1} of {len(names)} for the paraphrase"


def stage_hook_embed(cfg: Config, http: HttpFn, ctx: dict[str, Any]) -> str:
    ctx["vec"] = _embed(cfg, http, cfg.paraphrase, "hook_embed")
    return f"{cfg.model} returned a {len(ctx['vec'])}-dim vector"


def stage_hook_query(cfg: Config, http: HttpFn, ctx: dict[str, Any]) -> str:
    status, body = http(
        "POST",
        f"{cfg.qdrant_url}/collections/{cfg.collection}/points/query",
        {
            "query": ctx["vec"],
            "limit": HOOK_LIMIT,
            "score_threshold": HOOK_SCORE_THRESHOLD,
            "with_payload": True,
        },
        cfg.http_timeout,
    )
    if status != 200:
        raise StageFailure(f"Qdrant query returned HTTP {status}: {str(body)[:160]}")
    pts = ((body or {}).get("result") or {}).get("points", []) if isinstance(body, dict) else []
    hit = next((p for p in pts if (p.get("payload") or {}).get("name") == cfg.name), None)
    if hit is None:
        seen = [(p.get("payload") or {}).get("name") for p in pts]
        raise StageFailure(
            f"hook query (limit {HOOK_LIMIT}, floor {HOOK_SCORE_THRESHOLD}) did not return "
            f"{cfg.name!r}; got {seen}"
        )
    neg_ok, neg_detail = verify_gate_rejects_ineligible()
    if not neg_ok:
        raise StageFailure(f"hook SQL gate negative self-check failed: {neg_detail}")
    conn = _ro_connect(cfg.db_path)
    try:
        gate_sql = build_hook_gate_sql(conn)
        row = conn.execute(gate_sql, (hit["id"],)).fetchone()
        untagged = count_untagged_curated(conn)
    except sqlite3.Error as exc:
        raise StageFailure(f"hook SQL gate could not run: {exc}") from exc
    finally:
        conn.close()
    if row is None:
        raise StageFailure(
            f"hook returned point {hit['id']} but its SQL gate drops it "
            "(tier, archived/superseded, visibility, origin, or entity type excluded from injection)"
        )
    if untagged > 0:
        raise StageFailure(
            f"{untagged} live curated auto_memory/* entities lack entity_visibility rows "
            "and are silently barred from per-prompt recall"
        )
    return f"hook would inject it (sim {hit.get('score', float('nan')):.3f}, floor {HOOK_SCORE_THRESHOLD})"


def stage_cleanup(cfg: Config) -> str:
    """Prove nothing accumulated: the fixed entity holds exactly one nonce line."""
    conn = _ro_connect(cfg.db_path)
    try:
        eid = _entity_id(conn, cfg.name)
        if eid is None:
            raise StageFailure(f"entity {cfg.name!r} is gone at cleanup")
        nonces = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE entity_id = ? AND content LIKE ?",
            (eid, "canary-nonce: %"),
        ).fetchone()[0]
        total = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE entity_id = ?", (eid,)
        ).fetchone()[0]
    finally:
        conn.close()
    if nonces != 1:
        raise StageFailure(
            f"entity {eid} holds {nonces} nonce lines ({total} lines in all), expected 1: "
            "prior runs are accumulating and the embedding will drift"
        )
    return f"fixed name {cfg.name!r} holds 1 nonce line, {total} lines in all"


# --- dry probes -------------------------------------------------------------


async def probe_mcp(cfg: Config, mcp: Any) -> str:
    names = await mcp.list_tool_names()
    missing = [t for t in ("create_entities", "semantic_recall") if t not in names]
    if missing:
        raise StageFailure(f"MCP server at {cfg.mcp_url} lacks tools: {missing}")
    return f"{len(names)} tools, create_entities and semantic_recall present"


def probe_sqlite(cfg: Config) -> str:
    conn = _ro_connect(cfg.db_path)
    try:
        n = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
    except sqlite3.Error as exc:
        raise StageFailure(f"entities table unreadable: {exc}") from exc
    finally:
        conn.close()
    return f"entities table readable ({n} rows)"


def probe_qdrant(cfg: Config, http: HttpFn) -> str:
    status, body = http("GET", f"{cfg.qdrant_url}/collections/{cfg.collection}", None, cfg.http_timeout)
    if status != 200:
        raise StageFailure(f"collection {cfg.collection} not available: HTTP {status}")
    return f"collection {cfg.collection} exists"


# --- runner -----------------------------------------------------------------


def _record(results: list[dict[str, Any]], stage: str, fn_result: Any = None, err: str | None = None) -> bool:
    results.append(
        {"stage": stage, "ok": err is None, "detail": err if err is not None else fn_result}
    )
    return err is None


async def _run_stage(results: list[dict[str, Any]], stage: str, fn: Callable[[], Any]) -> bool:
    """Run one stage. fn is called inside the try so a sync stage that raises
    is recorded as that stage's failure instead of escaping."""
    try:
        val = fn()
        if asyncio.iscoroutine(val):
            val = await val
    except StageFailure as exc:
        return _record(results, stage, err=str(exc))
    except Exception as exc:  # any other failure is still a failed stage, never a crash
        return _record(results, stage, err=f"{type(exc).__name__}: {exc}")
    return _record(results, stage, val)


async def run(cfg: Config, mcp_factory: McpFactory = McpSession, http: HttpFn = http_json) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    ctx: dict[str, Any] = {}

    def skip(stage: str, why: str) -> None:
        results.append({"stage": stage, "ok": False, "detail": f"skipped: {why}"})

    try:
        mcp_cm = mcp_factory(cfg.mcp_url)
        async with mcp_cm as mcp:
            if not cfg.live:
                await _run_stage(results, "dry_mcp", lambda: probe_mcp(cfg, mcp))
                await _run_stage(results, "dry_sqlite", lambda: probe_sqlite(cfg))
                await _run_stage(results, "dry_embed", lambda: _embed_probe(cfg, http))
                await _run_stage(results, "dry_qdrant", lambda: probe_qdrant(cfg, http))
            else:
                await _live(cfg, mcp, http, results, ctx, skip)
    except StageFailure as exc:
        first = "dry_mcp" if not cfg.live else "write"
        stages = DRY_STAGES if not cfg.live else STAGES
        results.append({"stage": first, "ok": False, "detail": str(exc)})
        for s in stages:
            if s != first:
                skip(s, f"{first} failed")
    return _summarize(cfg, results)


def _embed_probe(cfg: Config, http: HttpFn) -> str:
    vec = _embed(cfg, http, cfg.paraphrase, "dry_embed")
    return f"{cfg.model} returned a {len(vec)}-dim vector"


async def _live(cfg, mcp, http, results, ctx, skip) -> None:
    chain = [
        ("write", lambda: stage_write(cfg, mcp, ctx)),
        ("sqlite", lambda: stage_sqlite(cfg, ctx)),
        ("vector", lambda: stage_vector(cfg, http, ctx)),
        ("recall", lambda: stage_recall(cfg, mcp, ctx)),
    ]
    blocked: str | None = None
    for stage, make in chain:
        if blocked:
            skip(stage, f"{blocked} failed")
            continue
        if not await _run_stage(results, stage, make):
            blocked = stage
    # The hook path depends only on the entity existing in Qdrant and SQLite,
    # so it still runs when the MCP recall tool missed: that isolates the fault.
    embed_ok = await _run_stage(results, "hook_embed", lambda: stage_hook_embed(cfg, http, ctx))
    if not embed_ok:
        skip("hook_query", "hook_embed failed")
    elif "entity_id" not in ctx and blocked in ("write", "sqlite"):
        skip("hook_query", f"{blocked} failed")
    else:
        await _run_stage(results, "hook_query", lambda: stage_hook_query(cfg, http, ctx))
    await _run_stage(results, "cleanup", lambda: stage_cleanup(cfg))


def _summarize(cfg: Config, results: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [r for r in results if not r["ok"]]
    code = 0
    if failed:
        code = min(EXIT_BASE.get(r["stage"], 99) for r in failed)
    return {
        "mode": "live" if cfg.live else "dry",
        "healthy": not failed,
        "exit_code": code,
        "failed_stages": [r["stage"] for r in failed],
        "stages": results,
    }


def main(argv: list[str] | None = None) -> int:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="End-to-end canary for enhanced-memory (dry unless --live).")
    ap.add_argument("--live", action="store_true", help="write the canary entity to the real stack")
    ap.add_argument("--mcp-url", default=env("EM_CANARY_MCP_URL", "http://127.0.0.1:9106/mcp"))
    ap.add_argument("--db", default=env("EM_CANARY_DB", str(Path.home() / ".claude/enhanced_memories/memory.db")))
    ap.add_argument("--ollama-url", default=env("EM_CANARY_OLLAMA_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--qdrant-url", default=env("EM_CANARY_QDRANT_URL", "http://127.0.0.1:6333"))
    ap.add_argument("--collection", default=env("EM_CANARY_COLLECTION", "enhanced_memory__embeddinggemma"))
    ap.add_argument("--model", default=env("EM_CANARY_MODEL", "embeddinggemma"))
    ap.add_argument("--vector-wait", type=float, default=20.0, help="seconds to wait for the vector point")
    ap.add_argument("--http-timeout", type=float, default=5.0)
    a = ap.parse_args(argv)
    cfg = Config(
        mcp_url=a.mcp_url,
        db_path=Path(a.db).expanduser(),
        ollama_url=a.ollama_url.rstrip("/"),
        qdrant_url=a.qdrant_url.rstrip("/"),
        collection=a.collection,
        model=a.model,
        live=a.live,
        vector_wait=a.vector_wait,
        http_timeout=a.http_timeout,
    )
    summary = asyncio.run(run(cfg))
    for r in summary["stages"]:
        if not r["ok"]:
            print(f"FAIL {r['stage']}: {r['detail']}", file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
