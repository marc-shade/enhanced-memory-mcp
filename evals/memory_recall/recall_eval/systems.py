"""Retrieval systems behind one interface.

Every system answers `retrieve(query, pool) -> Retrieval(ids, top_score)`:
ranked memory ids plus the confidence of its best hit (used only for the
abstention floor; scores are comparable within a system, never across them).

  PlainFilesSystem   baseline: case-insensitive term matching over a markdown
                     tree, read-only, no index, no embeddings.
  ServerSystem       the running server through its front door:
                       lexical -> search_nodes     (per-result `confidence`)
                       dense   -> semantic_recall  (per-result `score`)
                       fused   -> hybrid_recall    (rank fusion; it reports no
                                  calibrated confidence, so top_score is the
                                  larger of the two component confidences,
                                  obtained with two extra component calls)

A server call that errors, or a fused answer that degraded to one path, raises
instead of scoring as a miss: a dead backend must not read as "retrieval is bad".
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

from .metrics import Retrieval

CallTool = Callable[[str, dict[str, Any]], Awaitable[Any]]

_STOP = frozenset(
    "the and for are was were with that this from have has had not but you your our "
    "what when where which who whom how why does did can could would should will "
    "into about than then them they their there here been being also any all its "
    "his her she him one two out off per via use used using".split()
)
_WORD = re.compile(r"[a-z0-9]+")


class ServerError(RuntimeError):
    pass


class System(Protocol):
    name: str

    async def retrieve(self, query: str, pool: int) -> Retrieval: ...


def query_terms(query: str) -> list[str]:
    seen: list[str] = []
    for w in _WORD.findall(query.lower()):
        if len(w) >= 3 and w not in _STOP and w not in seen:
            seen.append(w)
    return seen


class PlainFilesSystem:
    """ripgrep-style matching: each query term is a case-insensitive substring
    search over every *.md file (like `rg -i -c term`). A document scores the
    idf-weighted fraction of query terms it contains (0..1, also its confidence);
    total match count breaks ties. Only documents matching at least one term are
    returned, as grep would. The id of a document is its file stem."""

    name = "plain_files"

    def __init__(self, root: str | Path, *, indexed_only: bool = False):
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise FileNotFoundError(f"memory tree not found: {self.root}")
        index_text = ""
        if indexed_only:
            self.name = "memory_md_indexed"
            idx_file = self.root / "MEMORY.md"
            if idx_file.is_file():
                index_text = idx_file.read_text(encoding="utf-8", errors="replace")
        self._docs: dict[str, str] = {}
        for p in sorted(self.root.rglob("*.md")):
            if indexed_only and p.name != "MEMORY.md" and p.name not in index_text:
                continue
            try:
                self._docs.setdefault(p.stem, p.read_text(encoding="utf-8", errors="replace").lower())
            except OSError:
                continue
        if not self._docs:
            raise FileNotFoundError(f"no markdown files under {self.root}")

    async def retrieve(self, query: str, pool: int) -> Retrieval:
        terms = query_terms(query)
        if not terms:
            return Retrieval((), 0.0)
        n = len(self._docs)
        df = {t: sum(t in d for d in self._docs.values()) for t in terms}
        idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in terms}
        total = sum(idf.values())
        scored = []
        for doc_id, text in self._docs.items():
            hit = [t for t in terms if t in text]
            if not hit:
                continue
            cov = sum(idf[t] for t in hit) / total
            scored.append((cov, sum(text.count(t) for t in hit), doc_id))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        scored = scored[:pool]
        return Retrieval(tuple(s[2] for s in scored), scored[0][0] if scored else 0.0)


def _as_obj(raw: Any, tool: str) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise ServerError(f"{tool} returned non-JSON: {raw[:120]!r}") from exc
    if not isinstance(raw, dict):
        raise ServerError(f"{tool} returned {type(raw).__name__}, expected an object")
    if raw.get("error") or raw.get("success") is False:
        raise ServerError(f"{tool} failed: {raw.get('error') or raw}")
    return raw


class ServerSystem:
    def __init__(self, kind: str, call_tool: CallTool, allow_degraded: bool = False,
                 aliases: dict[str, str] | None = None, record_telemetry: bool = False):
        if kind not in ("lexical", "dense", "fused"):
            raise ValueError(f"unknown server system kind {kind!r}")
        self.kind = kind
        self.name = f"server_{kind}"
        self._call = call_tool
        self._allow_degraded = allow_degraded
        self._record_telemetry = bool(record_telemetry)
        # server entity name -> query-file id (file stem). Real memory entities are
        # named by their frontmatter name or a dashed stem, not the raw stem; names
        # not in the map pass through unchanged.
        self._aliases = dict(aliases or {})

    def _id(self, name: str) -> str:
        return self._aliases.get(name, name)

    def _tool_args(self, query: str, pool: int) -> dict[str, Any]:
        args: dict[str, Any] = {"query": query, "limit": pool}
        if not self._record_telemetry:
            args["record_telemetry"] = False
        return args

    async def _lexical(self, query: str, pool: int) -> tuple[list[str], float]:
        obj = _as_obj(await self._call("search_nodes", self._tool_args(query, pool)), "search_nodes")
        rows = [r for r in obj.get("results", []) if isinstance(r, dict) and r.get("name")]
        top = max((float(r.get("confidence") or 0.0) for r in rows), default=0.0)
        return [self._id(r["name"]) for r in rows], top

    async def _dense(self, query: str, pool: int) -> tuple[list[str], float]:
        obj = _as_obj(await self._call("semantic_recall", self._tool_args(query, pool)), "semantic_recall")
        rows = [r for r in obj.get("results", []) if isinstance(r, dict) and r.get("name")]
        top = max((float(r.get("score") or 0.0) for r in rows), default=0.0)
        return [self._id(r["name"]) for r in rows], top

    async def retrieve(self, query: str, pool: int) -> Retrieval:
        if self.kind == "lexical":
            ids, top = await self._lexical(query, pool)
            return Retrieval(tuple(ids), top)
        if self.kind == "dense":
            ids, top = await self._dense(query, pool)
            return Retrieval(tuple(ids), top)
        obj = _as_obj(await self._call("hybrid_recall", self._tool_args(query, pool)), "hybrid_recall")
        if obj.get("mode") != "hybrid" and not self._allow_degraded:
            raise ServerError(f"hybrid_recall degraded to {obj.get('mode')!r}: {obj.get('degraded')}")
        ids = [self._id(r["name"]) for r in obj.get("results", []) if isinstance(r, dict) and r.get("name")]
        _, lex_top = await self._lexical(query, pool)
        _, den_top = await self._dense(query, pool)
        return Retrieval(tuple(ids), max(lex_top, den_top))


def unwrap_tool_result(res: Any) -> Any:
    data = getattr(res, "data", None)
    if data is not None:
        return data
    content = getattr(res, "content", None)
    if content and getattr(content[0], "text", None) is not None:
        text = content[0].text
        try:
            return json.loads(text)
        except ValueError:
            return text
    return res


class open_server:
    """Async context manager yielding a CallTool bound to a fastmcp client."""

    def __init__(self, url: str):
        self._url = url
        self._client: Any = None

    async def __aenter__(self) -> CallTool:
        from fastmcp import Client

        self._client = Client(self._url)
        await self._client.__aenter__()

        async def call(tool: str, args: dict[str, Any]) -> Any:
            return unwrap_tool_result(await self._client.call_tool(tool, args))

        return call

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)


def load_corpus(root: str | Path) -> dict[str, str]:
    """id (file stem) -> markdown body, read-only."""
    r = Path(root).expanduser()
    return {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in sorted(r.rglob("*.md"))}


async def seed_server(call_tool: CallTool, corpus: dict[str, str]) -> int:
    """Write the corpus to a server as entities (name = id). WRITES: point it at
    a scratch instance only. Returns the number of entities created."""
    for name, body in corpus.items():
        res = _as_obj(
            await call_tool(
                "create_entities",
                {"entities": [{"name": name, "entityType": "eval_fixture", "observations": [body]}]},
            ),
            "create_entities",
        )
        if not res.get("success"):
            raise ServerError(f"create_entities for {name!r} did not succeed: {res}")
    return len(corpus)


class HindsightSystem:
    """HTTP adapter for a Hindsight memory bank (`POST /v1/default/banks/{bank}/memories/recall`).

    Fails loudly via ServerError when the Hindsight daemon is offline or returns non-2xx so
    an unreachable backend never masquerades as 0.0 recall.
    """

    def __init__(
        self,
        url: str,
        bank: str,
        *,
        timeout_s: float = 10.0,
        aliases: dict[str, str] | None = None,
    ):
        self.url = url.strip().rstrip("/")
        self.bank = bank.strip()
        if not self.bank:
            raise ValueError("HindsightSystem requires a non-empty bank id")
        self.timeout_s = float(timeout_s)
        self.name = f"hindsight_{self.bank}"
        self._aliases = dict(aliases or {})

    def _id(self, raw_id: str) -> str:
        return self._aliases.get(raw_id, raw_id)

    def _recall_sync(self, query: str, pool: int) -> Retrieval:
        import http.client
        import urllib.parse

        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ServerError(f"Hindsight URL must be http(s), got {self.url!r}")
        base_path = parsed.path.rstrip("/")
        path = f"{base_path}/v1/default/banks/{urllib.parse.quote(self.bank, safe='')}/memories/recall"
        payload = json.dumps({"query": query, "max_tokens": max(256, pool * 64), "limit": int(pool)}).encode("utf-8")
        conn_cls = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        hc = conn_cls(parsed.hostname, port, timeout=self.timeout_s)
        try:
            hc.request(
                "POST",
                path,
                body=payload,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            resp = hc.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status < 200 or resp.status >= 300:
                raise ServerError(f"Hindsight recall HTTP {resp.status} at {path}: {raw[:160]!r}")
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            raise ServerError(f"Hindsight recall failed at {self.url}{path}: {exc}") from exc
        finally:
            hc.close()
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            raise ServerError(f"Hindsight returned non-JSON: {raw[:120]!r}") from exc
        if not isinstance(obj, dict):
            raise ServerError(f"Hindsight returned {type(obj).__name__}, expected object")
        items = obj.get("results") or obj.get("memories") or []
        if not isinstance(items, list):
            raise ServerError(f"Hindsight results field has unexpected type: {type(items).__name__}")
        ids: list[str] = []
        top = 0.0
        for it in items:
            if not isinstance(it, dict):
                continue
            ident = (
                it.get("document_id")
                or it.get("title")
                or it.get("name")
                or (it.get("metadata") or {}).get("id")
                or it.get("id")
            )
            if ident:
                ids.append(self._id(str(ident)))
            sc = it.get("score")
            if sc is None:
                sc = it.get("similarity")
            if isinstance(sc, (int, float)):
                top = max(top, float(sc))
        return Retrieval(tuple(ids[:pool]), top)

    async def retrieve(self, query: str, pool: int) -> Retrieval:
        import asyncio

        return await asyncio.to_thread(self._recall_sync, query, pool)
