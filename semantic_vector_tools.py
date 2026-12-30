"""Native vector (semantic) search MCP tool for enhanced-memory.

Adds `semantic_recall`: FUSED retrieval (dense + lexical, RRF k=60) by default.
The dense half embeds the query with `local_semantic_recall.DEFAULT_MODEL`
(embeddinggemma 768d; nomic-embed-text before 2026-07-02) through
`embedding_providers.embed_with_fallback` (local ollama first, then the LAN
host) and searches `collection_for(DEFAULT_MODEL)`, i.e. the Qdrant
`enhanced_memory__embeddinggemma` collection. `semantic_recall_json` stays the
DENSE-only function (hybrid_recall and the eval harness import it);
`fused_recall_json` is what the `semantic_recall` tool calls. The bare `enhanced_memory`
collection is the frozen legacy nomic index and is NOT what this tool reads
(a stale version of this docstring said otherwise and cost an hour on
2026-08-23: measuring the legacy collection produced a false "index is blind"
finding). Returns top matches by MEANING, complementing `search_nodes`.

The indexer uses the same helper and model name, so query and document vectors
never come from different models (no doc-vs-query drift). Fail-soft: returns a
JSON error rather than raising, so a degraded embedding backend never breaks the
MCP server.
"""

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("enhanced-memory")


class _SearchCancelled(BaseException):
    """Internal signal raised in worker threads when the awaiting search is cancelled."""


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _SearchCancelled()


@dataclass
class _ClientEntry:
    client: object
    active_uses: int = 0
    retired: bool = False


_QDRANT_CACHE_LOCK = threading.Lock()
_QDRANT_CLIENTS: dict[tuple[type, str], _ClientEntry] = {}
# Cache entry: (monotonic_ts, generation, frozenset[int] | None).
# None means the collection exceeded MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE.
_INDEXED_IDS_CACHE: dict[
    tuple[type, str, str], tuple[float, int, frozenset[int] | None]
] = {}
_INDEXED_IDS_GENERATION: dict[tuple[type, str, str], int] = {}


@dataclass
class _InflightScan:
    generation: int
    event: threading.Event = field(default_factory=threading.Event)
    result: frozenset[int] | None = None
    error: Exception | None = None
    owner_cancelled: bool = False


_INDEXED_IDS_INFLIGHT: dict[tuple[type, str, str], _InflightScan] = {}
DEFAULT_INDEXED_IDS_TTL_S = 60.0
DEFAULT_INDEXED_IDS_MAX_CACHE = 50000
DEFAULT_SUPPRESS_CAP = 4000
DEFAULT_MAX_REFILL_LIMIT = 10000
_MAX_REFILL_ROUNDS = 12


def _indexed_ids_ttl_s() -> float:
    raw = os.environ.get("MEMORY_QDRANT_INDEXED_IDS_TTL_S", "").strip()
    if not raw:
        return DEFAULT_INDEXED_IDS_TTL_S
    try:
        val = float(raw)
        return max(0.0, val) if val == val else DEFAULT_INDEXED_IDS_TTL_S
    except ValueError:
        return DEFAULT_INDEXED_IDS_TTL_S


def _indexed_ids_max_cache() -> int:
    raw = os.environ.get("MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE", "").strip()
    if not raw:
        return DEFAULT_INDEXED_IDS_MAX_CACHE
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_INDEXED_IDS_MAX_CACHE


def _max_refill_limit(limit: int) -> int:
    raw = os.environ.get("MEMORY_QDRANT_MAX_REFILL_LIMIT", "").strip()
    if not raw:
        return max(limit, DEFAULT_MAX_REFILL_LIMIT)
    try:
        parsed = int(raw)
        return max(limit, parsed if parsed > 0 else DEFAULT_MAX_REFILL_LIMIT)
    except ValueError:
        return max(limit, DEFAULT_MAX_REFILL_LIMIT)


def _close_client_safely(client: object) -> None:
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as exc:
            logger.debug("semantic_recall: failed to close retired Qdrant client (%s)", exc)


def _clear_qdrant_caches() -> None:
    """Reset cached Qdrant clients and indexed point ID sets (for tests or reloads)."""
    to_close: list[object] = []
    with _QDRANT_CACHE_LOCK:
        for entry in _QDRANT_CLIENTS.values():
            entry.retired = True
            if entry.active_uses == 0:
                to_close.append(entry.client)
        _QDRANT_CLIENTS.clear()
        _INDEXED_IDS_CACHE.clear()
        for key in set(_INDEXED_IDS_GENERATION) | set(_INDEXED_IDS_INFLIGHT):
            _INDEXED_IDS_GENERATION[key] = _INDEXED_IDS_GENERATION.get(key, 0) + 1
        _INDEXED_IDS_INFLIGHT.clear()
    for client in to_close:
        _close_client_safely(client)


def _evict_qdrant_client(
    qdrant_cls,
    url: str,
    *,
    expected_entry: _ClientEntry | None = None,
    preserve_scan: tuple[tuple[type, str, str], _InflightScan] | None = None,
) -> bool:
    """Invalidate a cached Qdrant client and endpoint snapshots if `expected_entry` still owns it.

    Returns True if eviction occurred, or False if a replacement client already owns
    the endpoint (preventing late failures from retired clients from wiping fresh state).
    Closing the retired client is deferred until its final active borrower releases it.
    """
    key = (qdrant_cls, url)
    client_to_close = None
    with _QDRANT_CACHE_LOCK:
        current = _QDRANT_CLIENTS.get(key)
        if expected_entry is not None and current is not expected_entry:
            return False
        if current is not None:
            _QDRANT_CLIENTS.pop(key, None)
            current.retired = True
            if current.active_uses == 0:
                client_to_close = current.client
        cache_keys = [
            ck
            for ck in (
                set(_INDEXED_IDS_CACHE)
                | set(_INDEXED_IDS_GENERATION)
                | set(_INDEXED_IDS_INFLIGHT)
            )
            if ck[0] is qdrant_cls and ck[1] == url
        ]
        for ck in cache_keys:
            _INDEXED_IDS_CACHE.pop(ck, None)
            new_gen = _INDEXED_IDS_GENERATION.get(ck, 0) + 1
            _INDEXED_IDS_GENERATION[ck] = new_gen
            if (
                preserve_scan is not None
                and ck == preserve_scan[0]
                and _INDEXED_IDS_INFLIGHT.get(ck) is preserve_scan[1]
            ):
                preserve_scan[1].generation = new_gen
            else:
                _INDEXED_IDS_INFLIGHT.pop(ck, None)
    if client_to_close is not None:
        _close_client_safely(client_to_close)
    return True


@contextmanager
def _borrow_qdrant_client(qdrant_cls, url: str):
    """Lease the cached Qdrant client entry, deferring close on retirement until last borrower exits."""
    key = (qdrant_cls, url)
    with _QDRANT_CACHE_LOCK:
        entry = _QDRANT_CLIENTS.get(key)
        if entry is None:
            entry = _ClientEntry(client=qdrant_cls(url=url))
            _QDRANT_CLIENTS[key] = entry
        entry.active_uses += 1
    try:
        yield entry
    finally:
        client_to_close = None
        with _QDRANT_CACHE_LOCK:
            entry.active_uses -= 1
            if entry.retired and entry.active_uses == 0:
                client_to_close = entry.client
        if client_to_close is not None:
            _close_client_safely(client_to_close)


def _scroll_indexed_ids_bounded(
    qdrant_cls,
    url: str,
    collection: str,
    max_cache: int,
    *,
    active_scan: tuple[tuple[type, str, str], _InflightScan] | None = None,
    cancel_event: threading.Event | None = None,
) -> frozenset[int] | None:
    """Scroll up to `max_cache` point IDs from Qdrant with one client-recovery retry."""
    if max_cache <= 0:
        return None

    for attempt in range(2):
        _check_cancelled(cancel_event)
        with _borrow_qdrant_client(qdrant_cls, url) as entry:
            ids: set[int] = set()
            offset = None
            page_size = min(10000, max_cache + 1)
            try:
                while True:
                    _check_cancelled(cancel_event)
                    kwargs = {
                        "collection_name": collection,
                        "limit": page_size,
                        "with_payload": False,
                        "with_vectors": False,
                    }
                    if offset is not None:
                        kwargs["offset"] = offset
                    pts, next_offset = entry.client.scroll(**kwargs)
                    _check_cancelled(cancel_event)
                    for p in pts:
                        ids.add(int(p.id))
                        if len(ids) > max_cache:
                            logger.warning(
                                "semantic_recall: collection %s exceeds %d indexed-ID cache cap; "
                                "falling back to progressive post-filtering",
                                collection,
                                max_cache,
                            )
                            return None
                    if next_offset is None or not pts:
                        break
                    offset = next_offset
                return frozenset(ids)
            except Exception:
                preserve = active_scan if attempt == 0 else None
                evicted = _evict_qdrant_client(
                    qdrant_cls,
                    url,
                    expected_entry=entry,
                    preserve_scan=preserve,
                )
                if attempt == 1:
                    raise
                _check_cancelled(cancel_event)
                # If another thread already evicted `entry` while our attempt 0 was
                # failing, reuse a freshly cached snapshot or re-bind our active scan
                # to a fresh generation before attempt 1 so coalescing and caching work.
                if active_scan is not None and not evicted:
                    ck, scan = active_scan
                    with _QDRANT_CACHE_LOCK:
                        cached = _INDEXED_IDS_CACHE.get(ck)
                        if (
                            cached is not None
                            and cached[1] > scan.generation
                            and (time.monotonic() - cached[0]) < _indexed_ids_ttl_s()
                        ):
                            return cached[2]
                        if _INDEXED_IDS_INFLIGHT.get(ck) is None:
                            new_gen = _INDEXED_IDS_GENERATION.get(ck, 0) + 1
                            _INDEXED_IDS_GENERATION[ck] = new_gen
                            scan.generation = new_gen
                            _INDEXED_IDS_INFLIGHT[ck] = scan
    return None


def _get_indexed_ids(
    qdrant_cls,
    url: str,
    collection: str,
    *,
    force_refresh: bool = False,
    cancel_event: threading.Event | None = None,
) -> frozenset[int] | None:
    """Return cached Qdrant point IDs for `collection`, coalescing concurrent misses.

    Returns `None` if the collection exceeds `MEMORY_QDRANT_INDEXED_IDS_MAX_CACHE`,
    signaling the caller to use progressive post-filtering rather than unbounded RAM.
    """
    _check_cancelled(cancel_event)
    ttl = _indexed_ids_ttl_s()
    max_cache = _indexed_ids_max_cache()
    if max_cache <= 0:
        return None

    key = (qdrant_cls, url, collection)
    if ttl <= 0.0:
        return _scroll_indexed_ids_bounded(
            qdrant_cls, url, collection, max_cache, cancel_event=cancel_event
        )

    while True:
        _check_cancelled(cancel_event)
        now = time.monotonic()
        scan: _InflightScan | None = None
        is_owner = False
        with _QDRANT_CACHE_LOCK:
            if not force_refresh:
                cached = _INDEXED_IDS_CACHE.get(key)
                if cached is not None and (now - cached[0]) < ttl:
                    return cached[2]
                existing = _INDEXED_IDS_INFLIGHT.get(key)
                if existing is not None:
                    scan = existing
                else:
                    gen = _INDEXED_IDS_GENERATION.get(key, 0) + 1
                    _INDEXED_IDS_GENERATION[key] = gen
                    scan = _InflightScan(generation=gen)
                    _INDEXED_IDS_INFLIGHT[key] = scan
                    is_owner = True
            else:
                gen = _INDEXED_IDS_GENERATION.get(key, 0) + 1
                _INDEXED_IDS_GENERATION[key] = gen
                scan = _InflightScan(generation=gen)
                _INDEXED_IDS_INFLIGHT[key] = scan
                is_owner = True

        if not is_owner:
            if scan is None:
                raise RuntimeError("inflight scan unexpectedly missing")
            if cancel_event is None:
                scan.event.wait()
            else:
                while not scan.event.wait(timeout=0.05):
                    _check_cancelled(cancel_event)
                _check_cancelled(cancel_event)
            if scan.owner_cancelled:
                continue
            if scan.error is not None:
                raise scan.error
            with _QDRANT_CACHE_LOCK:
                cached = _INDEXED_IDS_CACHE.get(key)
                if cached is not None and cached[1] >= scan.generation:
                    return cached[2]
            return scan.result

        if scan is None:
            raise RuntimeError("inflight scan unexpectedly missing")
        try:
            result = _scroll_indexed_ids_bounded(
                qdrant_cls,
                url,
                collection,
                max_cache,
                active_scan=(key, scan),
                cancel_event=cancel_event,
            )
        except _SearchCancelled:
            with _QDRANT_CACHE_LOCK:
                if _INDEXED_IDS_INFLIGHT.get(key) is scan:
                    _INDEXED_IDS_INFLIGHT.pop(key, None)
                scan.owner_cancelled = True
                scan.event.set()
            raise
        except Exception as exc:
            with _QDRANT_CACHE_LOCK:
                if _INDEXED_IDS_INFLIGHT.get(key) is scan:
                    _INDEXED_IDS_INFLIGHT.pop(key, None)
                scan.error = exc
                scan.event.set()
            raise

        with _QDRANT_CACHE_LOCK:
            if _INDEXED_IDS_INFLIGHT.get(key) is scan:
                _INDEXED_IDS_INFLIGHT.pop(key, None)
            current_gen = _INDEXED_IDS_GENERATION.get(key, 0)
            if current_gen == scan.generation:
                _INDEXED_IDS_CACHE[key] = (time.monotonic(), scan.generation, result)
                scan.result = result
            else:
                cached = _INDEXED_IDS_CACHE.get(key)
                if cached is not None and cached[1] > scan.generation:
                    scan.result = cached[2]
                else:
                    scan.result = result
            scan.event.set()
        return scan.result


def _ro_sqlite_connect(db_path) -> sqlite3.Connection:
    ro_uri = f"{Path(db_path).expanduser().resolve().as_uri()}?mode=ro"
    return sqlite3.connect(ro_uri, uri=True, timeout=1.0)


def _validate_and_load_scope(db_path, scope: str) -> tuple[list[int] | None, dict | None]:
    """Validate `scope` and load matching entity IDs before calling any embedder."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scope):
        return None, {
            "error": f"invalid scope {scope!r}",
            "count": 0,
            "results": [],
        }
    con = _ro_sqlite_connect(db_path)
    try:
        has_tbl = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_scope'"
        ).fetchone()
        if not has_tbl:
            return None, {
                "error": "memory_scope table missing; run memory_promotion.py",
                "count": 0,
                "results": [],
            }
        known = {r[0] for r in con.execute("SELECT DISTINCT scope FROM memory_scope")}
        if scope not in known:
            return None, {
                "error": f"unknown scope {scope!r}",
                "known_scopes": sorted(known),
                "count": 0,
                "results": [],
            }
        scope_ids = [
            int(r[0])
            for r in con.execute(
                "SELECT e.id FROM memory_scope ms "
                "JOIN entities e ON e.name = ms.entity_name "
                "WHERE ms.scope = ?",
                (scope,),
            )
        ]
        return scope_ids, None
    finally:
        con.close()


_NOISY_SUPERSEDES_CONTEXT = "graph_enrichment_nightly"


def _load_curated_superseded_ids(
    con: sqlite3.Connection,
    candidate_ids: list[int] | None = None,
) -> set[int]:
    """Return entity IDs targeted by an explicit non-heuristic `supersedes` relation from a live entity.

    Strictly ignores `context = 'graph_enrichment_nightly'` heuristic edges (which
    historically mislabeled unrelated reference docs), self-loops, and edges whose
    superseding source entity is archived, quarantined, or itself superseded.
    Returns an empty set when the `relations` table does not exist.
    """
    has_rel = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'relations'"
    ).fetchone()
    if not has_rel:
        return set()
    rel_cols = {c[1].lower() for c in con.execute("PRAGMA table_xinfo(relations)")}
    ent_cols = {c[1].lower() for c in con.execute("PRAGMA table_xinfo(entities)")}
    has_ctx = "context" in rel_cols
    has_arch = "archived_at" in ent_cols
    has_sup = "superseded_by" in ent_cols
    has_tier = "tier" in ent_cols

    if has_ctx and has_arch and has_sup and has_tier:
        if candidate_ids is None:
            return {
                int(r[0])
                for r in con.execute(
                    "SELECT DISTINCT r.to_entity_id "
                    "FROM relations r "
                    "JOIN entities src ON src.id = r.from_entity_id "
                    "WHERE r.relation_type = 'supersedes' "
                    "AND COALESCE(r.context, '') != ? "
                    "AND r.from_entity_id != r.to_entity_id "
                    "AND src.archived_at IS NULL "
                    "AND src.superseded_by IS NULL "
                    "AND COALESCE(src.tier, '') NOT IN ('archive', 'quarantine')",
                    (_NOISY_SUPERSEDES_CONTEXT,),
                )
            }
        unique_ids = list(dict.fromkeys(int(i) for i in candidate_ids))
        if not unique_ids:
            return set()
        matched: set[int] = set()
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            for r in con.execute(
                "SELECT DISTINCT r.to_entity_id "
                "FROM relations r "
                "JOIN entities src ON src.id = r.from_entity_id "
                "WHERE r.relation_type = 'supersedes' "
                "AND COALESCE(r.context, '') != ? "
                "AND r.from_entity_id != r.to_entity_id "
                "AND src.archived_at IS NULL "
                "AND src.superseded_by IS NULL "
                "AND COALESCE(src.tier, '') NOT IN ('archive', 'quarantine') "
                "AND r.to_entity_id IN (SELECT value FROM json_each(?))",
                (_NOISY_SUPERSEDES_CONTEXT, json.dumps(chunk)),
            ):
                matched.add(int(r[0]))
        return matched

    # Schema-compat fallback for minimal test schemas missing optional columns.
    if has_ctx:
        rows = con.execute(
            "SELECT r.from_entity_id, r.to_entity_id, COALESCE(r.context, '') "
            "FROM relations r WHERE r.relation_type = 'supersedes' "
            "AND r.from_entity_id != r.to_entity_id"
        ).fetchall()
        cand_edges = [(int(a), int(b)) for a, b, ctx in rows if ctx != _NOISY_SUPERSEDES_CONTEXT]
    else:
        rows = con.execute(
            "SELECT r.from_entity_id, r.to_entity_id "
            "FROM relations r WHERE r.relation_type = 'supersedes' "
            "AND r.from_entity_id != r.to_entity_id"
        ).fetchall()
        cand_edges = [(int(a), int(b)) for a, b in rows]
    if not cand_edges:
        return set()
    src_ids = sorted({a for a, _ in cand_edges})
    live_srcs: set[int] = set()
    for idx in range(0, len(src_ids), 500):
        chunk = src_ids[idx : idx + 500]
        cur = con.execute(
            "SELECT * FROM entities WHERE id IN (SELECT value FROM json_each(?))",
            (json.dumps(chunk),),
        )
        col_idx = {d[0].lower(): pos for pos, d in enumerate(cur.description or ())}
        id_pos = col_idx["id"]
        arch_pos = col_idx.get("archived_at")
        sup_pos = col_idx.get("superseded_by")
        tier_pos = col_idx.get("tier")
        for srow in cur.fetchall():
            if arch_pos is not None and srow[arch_pos] is not None:
                continue
            if sup_pos is not None and srow[sup_pos] is not None:
                continue
            if tier_pos is not None and (srow[tier_pos] or "") in ("archive", "quarantine"):
                continue
            live_srcs.add(int(srow[id_pos]))
    out_ids = {b for a, b in cand_edges if a in live_srcs}
    if candidate_ids is not None:
        return out_ids & {int(i) for i in candidate_ids}
    return out_ids


def _load_curated_supersedes_by_name(
    con: sqlite3.Connection,
    names: list[str],
) -> dict[str, tuple[int, str]]:
    """Map target entity name -> (superseding_id, superseding_name) for curated `supersedes` edges."""
    if not names:
        return {}
    has_rel = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'relations'"
    ).fetchone()
    if not has_rel:
        return {}
    rel_cols = {c[1].lower() for c in con.execute("PRAGMA table_xinfo(relations)")}
    ent_cols = {c[1].lower() for c in con.execute("PRAGMA table_xinfo(entities)")}
    has_ctx = "context" in rel_cols
    has_arch = "archived_at" in ent_cols
    has_sup = "superseded_by" in ent_cols
    has_tier = "tier" in ent_cols

    out: dict[str, tuple[int, str]] = {}
    unique_names = list(dict.fromkeys(names))
    if has_ctx and has_arch and has_sup and has_tier:
        sql = (
            "SELECT dst.name, src.id, src.name "
            "FROM relations r "
            "JOIN entities dst ON dst.id = r.to_entity_id "
            "JOIN entities src ON src.id = r.from_entity_id "
            "WHERE dst.name IN (SELECT value FROM json_each(?)) "
            "AND r.relation_type = 'supersedes' "
            "AND COALESCE(r.context, '') != ? "
            "AND r.from_entity_id != r.to_entity_id "
            "AND src.archived_at IS NULL "
            "AND src.superseded_by IS NULL "
            "AND COALESCE(src.tier, '') NOT IN ('archive', 'quarantine') "
            "ORDER BY r.id DESC"
        )
        for i in range(0, len(unique_names), 500):
            chunk = unique_names[i : i + 500]
            for dst_name, src_id, src_name in con.execute(
                sql, (json.dumps(chunk), _NOISY_SUPERSEDES_CONTEXT)
            ):
                out.setdefault(str(dst_name), (int(src_id), str(src_name)))
        return out

    # Schema-compat path for minimal test DBs without all optional columns.
    live_sup_ids = _load_curated_superseded_ids(con)
    if not live_sup_ids:
        return {}
    if has_ctx:
        sql = (
            "SELECT dst.name, dst.id, src.id, src.name, COALESCE(r.context, '') "
            "FROM relations r "
            "JOIN entities dst ON dst.id = r.to_entity_id "
            "JOIN entities src ON src.id = r.from_entity_id "
            "WHERE dst.name IN (SELECT value FROM json_each(?)) "
            "AND r.relation_type = 'supersedes' "
            "AND r.from_entity_id != r.to_entity_id "
            "ORDER BY r.id DESC"
        )
        for i in range(0, len(unique_names), 500):
            chunk = unique_names[i : i + 500]
            for dst_name, dst_id, src_id, src_name, ctx in con.execute(sql, (json.dumps(chunk),)):
                if ctx != _NOISY_SUPERSEDES_CONTEXT and int(dst_id) in live_sup_ids:
                    out.setdefault(str(dst_name), (int(src_id), str(src_name)))
    else:
        sql = (
            "SELECT dst.name, dst.id, src.id, src.name "
            "FROM relations r "
            "JOIN entities dst ON dst.id = r.to_entity_id "
            "JOIN entities src ON src.id = r.from_entity_id "
            "WHERE dst.name IN (SELECT value FROM json_each(?)) "
            "AND r.relation_type = 'supersedes' "
            "AND r.from_entity_id != r.to_entity_id "
            "ORDER BY r.id DESC"
        )
        for i in range(0, len(unique_names), 500):
            chunk = unique_names[i : i + 500]
            for dst_name, dst_id, src_id, src_name in con.execute(sql, (json.dumps(chunk),)):
                if int(dst_id) in live_sup_ids:
                    out.setdefault(str(dst_name), (int(src_id), str(src_name)))
    return out


def _load_suppression_set(db_path, include_superseded: bool) -> set[int]:
    """Load suppressed entity IDs from SQLite; raises on DB failure (never fails open)."""
    con = _ro_sqlite_connect(db_path)
    try:
        if include_superseded:
            sup_sql = (
                "SELECT id FROM entities "
                "WHERE archived_at IS NOT NULL "
                "OR tier IN ('archive', 'quarantine')"
            )
            return {int(r[0]) for r in con.execute(sup_sql)}
        sup_sql = (
            "SELECT id FROM entities "
            "WHERE archived_at IS NOT NULL "
            "OR superseded_by IS NOT NULL "
            "OR tier IN ('archive', 'quarantine')"
        )
        sup_ids = {int(r[0]) for r in con.execute(sup_sql)}
        sup_ids |= _load_curated_superseded_ids(con)
        return sup_ids
    finally:
        con.close()


def _load_live_among_ids(
    db_path,
    candidate_ids: list[int],
    include_superseded: bool,
    *,
    cancel_event: threading.Event | None = None,
) -> set[int]:
    """Re-verify candidate point IDs against live SQLite visibility; raises on DB failure."""
    _check_cancelled(cancel_event)
    if not candidate_ids:
        return set()
    unique_ids = list(dict.fromkeys(int(i) for i in candidate_ids))
    if include_superseded:
        sql = (
            "SELECT id FROM entities "
            "WHERE id IN (SELECT value FROM json_each(?)) "
            "AND archived_at IS NULL "
            "AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')"
        )
    else:
        sql = (
            "SELECT id FROM entities "
            "WHERE id IN (SELECT value FROM json_each(?)) "
            "AND archived_at IS NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')"
        )
    live: set[int] = set()
    con = _ro_sqlite_connect(db_path)
    try:
        for i in range(0, len(unique_ids), 500):
            _check_cancelled(cancel_event)
            chunk = unique_ids[i : i + 500]
            for row in con.execute(sql, (json.dumps(chunk),)):
                live.add(int(row[0]))
        if not include_superseded and live:
            _check_cancelled(cancel_event)
            live -= _load_curated_superseded_ids(con, list(live))
    finally:
        con.close()
    return live


def _make_can_view(db_path):
    """Lazily import the visibility ACL checker (governance sidecar)."""
    import sys

    _mf = (
        Path(__file__).resolve().parent.parent.parent
        / "intelligent-agents"
        / "memory_federation"
    )
    if str(_mf) not in sys.path and _mf.exists():
        sys.path.insert(0, str(_mf))

    def can_view(entity_id, viewer):
        from visibility import can_view as _cv

        return _cv(db_path, entity_id, viewer)

    return can_view


async def semantic_recall_json(
    db_path,
    query: str,
    limit: int = 5,
    viewer_agent: str | None = None,
    scope: str | None = None,
    include_superseded: bool = False,
    session_id: str | None = None,
) -> str:
    """DENSE-only recall (Qdrant cosine), importable so other tools (hybrid_recall,
    the fused semantic_recall) reuse the exact dense path (suppression set, scope
    filter, ACL, telemetry) instead of copying it. Returns a JSON string.

    The query is embedded by embedding_providers.embed_with_fallback (local ollama
    first, then the LAN host); the answering backend is reported as `embedder`.
    `include_superseded=True` stops excluding superseded entities (archived and
    quarantined ones stay excluded); only entities still present in the index can
    be returned, since the indexer evicts superseded points."""
    cancel_event = threading.Event()
    try:
        from embedding_providers import embed_with_fallback
        from local_semantic_recall import (
            QDRANT,
            DEFAULT_MODEL,
            collection_for,
        )
        from qdrant_client import QdrantClient
        from retrieval_quality import vector_low_confidence

        collection = collection_for(DEFAULT_MODEL)
        suppress_cap = DEFAULT_SUPPRESS_CAP

        # Validate scoped requests BEFORE invoking any embedding backend so
        # invalid/unknown scopes return immediately and never lose their error
        # when the embedder is down.
        scope_ids: list[int] | None = None
        if scope is not None:
            scope_ids, scope_err = await asyncio.to_thread(
                _validate_and_load_scope, db_path, scope
            )
            if scope_err is not None:
                return json.dumps(scope_err)

        # Overlap SQLite suppression load with query embedding. If SQLite fails,
        # propagate the error (fail closed) so retired memories never leak.
        suppressed_set, outcome = await asyncio.gather(
            asyncio.to_thread(_load_suppression_set, db_path, include_superseded),
            asyncio.to_thread(embed_with_fallback, [query], DEFAULT_MODEL),
        )

        def _build_qfilter(sup_set: set[int], *, force_refresh: bool = False):
            _check_cancelled(cancel_event)
            local_conds = []
            local_must_not = []
            server_excluded = True
            if scope_ids is not None:
                from qdrant_client.models import HasIdCondition

                local_conds.append(HasIdCondition(has_id=scope_ids))

            if sup_set:
                from qdrant_client.models import HasIdCondition

                sup_list: list[int]
                try:
                    indexed = _get_indexed_ids(
                        QdrantClient,
                        QDRANT,
                        collection,
                        force_refresh=force_refresh,
                        cancel_event=cancel_event,
                    )
                    if indexed is not None:
                        sup_list = [i for i in sup_set if i in indexed]
                    else:
                        sup_list = list(sup_set)
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "semantic_recall: could not read the point set (%s); "
                        "falling back to the unintersected suppression list",
                        exc,
                    )
                    sup_list = list(sup_set)

                if len(sup_list) > suppress_cap:
                    server_excluded = False
                    logging.getLogger(__name__).warning(
                        "semantic_recall: %d suppressed entities exceeds "
                        "the %d cap; using progressive live post-filtering",
                        len(sup_list),
                        suppress_cap,
                    )
                elif sup_list:
                    local_must_not.append(HasIdCondition(has_id=sup_list))

            if local_conds or local_must_not:
                from qdrant_client.models import Filter

                return (
                    Filter(
                        must=local_conds or None,
                        must_not=local_must_not or None,
                    ),
                    server_excluded,
                )
            return None, server_excluded

        def _query_points_with_recovery(
            qv_vec, fetch_limit: int, qf, current_server_excluded: bool, cur_sup: set[int]
        ):
            """Execute Qdrant query_points, evicting and retrying once on client error."""
            cur_qf = qf
            cur_se = current_server_excluded
            for attempt in range(2):
                _check_cancelled(cancel_event)
                with _borrow_qdrant_client(QdrantClient, QDRANT) as entry:
                    try:
                        pts = entry.client.query_points(
                            collection,
                            query=qv_vec,
                            limit=fetch_limit,
                            query_filter=cur_qf,
                        ).points
                        _check_cancelled(cancel_event)
                        return pts, cur_qf, cur_se
                    except Exception:
                        _evict_qdrant_client(
                            QdrantClient, QDRANT, expected_entry=entry
                        )
                        if attempt == 1:
                            raise
                        _check_cancelled(cancel_event)
                        cur_qf, cur_se = _build_qfilter(cur_sup, force_refresh=False)
            return [], cur_qf, cur_se

        def _query_qdrant(qv_vec):
            _check_cancelled(cancel_event)
            if limit <= 0:
                return [], False

            effective_sup = set(suppressed_set)
            qf, server_excluded = _build_qfilter(effective_sup, force_refresh=False)
            max_window = _max_refill_limit(limit)

            # Fast path when server-side exclusion is active: request exact `limit`.
            # When over-cap (no server-side must_not), start with a wider window.
            fetch_limit = limit if server_excluded else min(max_window, max(limit * 4, limit + 8))
            refreshed_index = False
            live_hits = []

            for _ in range(_MAX_REFILL_ROUNDS):
                _check_cancelled(cancel_event)
                raw_hits, qf, server_excluded = _query_points_with_recovery(
                    qv_vec, fetch_limit, qf, server_excluded, effective_sup
                )
                _check_cancelled(cancel_event)
                if not raw_hits:
                    return [], False

                # Always re-verify returned IDs against CURRENT SQLite visibility
                # (catches mid-flight archive/quarantine/supersede/delete).
                live_ids = _load_live_among_ids(
                    db_path,
                    [int(h.id) for h in raw_hits],
                    include_superseded,
                    cancel_event=cancel_event,
                )
                _check_cancelled(cancel_event)
                live_hits = [h for h in raw_hits if int(h.id) in live_ids]

                if len(live_hits) >= limit:
                    return live_hits[:limit], False

                exhausted = len(raw_hits) < fetch_limit
                dropped_any = len(live_hits) < len(raw_hits)

                if not dropped_any or exhausted:
                    return live_hits, False

                # At least one hit was hidden/stale; record newly discovered hidden IDs.
                for h in raw_hits:
                    hid = int(h.id)
                    if hid not in live_ids:
                        effective_sup.add(hid)

                if server_excluded and not refreshed_index:
                    # Refresh indexed IDs once and re-query with updated must_not so
                    # newly indexed retired points or mid-flight quarantines are
                    # excluded server-side and top-k refills cleanly.
                    refreshed_index = True
                    qf, server_excluded = _build_qfilter(effective_sup, force_refresh=True)
                    if server_excluded:
                        continue
                    fetch_limit = min(max_window, max(limit * 4, limit + 8))
                    continue

                if fetch_limit >= max_window:
                    return live_hits, True
                fetch_limit = min(max_window, max(fetch_limit * 2, limit * 4))

            return live_hits, True

        qv = outcome.vectors[0]
        hits, truncated = await asyncio.to_thread(_query_qdrant, qv)
        # Fail-closed ACL scoping for scoped viewers (Phase D, 2026-08-05).
        can_view = _make_can_view(db_path) if viewer_agent else None
        results = [
            {
                "name": (h.payload or {}).get("name"),
                "entity_type": (h.payload or {}).get("entity_type"),
                "score": round(float(h.score), 4),
            }
            for h in hits
            if not can_view or can_view(int(h.id), viewer_agent)
        ]
        # Retrieval-quality signal (Phase G, 2026-08-05): the top cosine score
        # is the confidence, and a weak top match (or no match) flags a quiet
        # miss so the caller knows to broaden scope or fall back to raw text.
        top_score = results[0]["score"] if results else 0.0
        low_confidence = vector_low_confidence(top_score)
        # Append-only retrieval telemetry for the vector path. Qdrant point
        # ids are the entities-table ids (local_semantic_recall backfill).
        # Swallowed: telemetry must never break a retrieval.
        try:
            from ops.retrieval_log import log_retrieval, resolve_session_id

            log_retrieval(
                resolve_session_id(session_id),
                query,
                [h.id for h in hits],
                source="semantic_recall",
                db_path=str(db_path),
            )
        except Exception as exc:
            logger.debug("semantic_recall telemetry skipped (%s)", type(exc).__name__)
        payload = {
            "query": query,
            "count": len(results),
            "confidence": round(top_score, 4),
            "low_confidence": low_confidence,
            "embedder": outcome.backend,
            "results": results,
        }
        if truncated:
            payload["truncated"] = True
            payload["truncation_reason"] = "refill_limit_reached"
        return json.dumps(payload)
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    except _SearchCancelled:
        raise asyncio.CancelledError()
    except Exception as e:
        logger.warning(f"semantic_recall failed: {type(e).__name__}: {e}")
        return json.dumps(
            {"query": query, "error": f"{type(e).__name__}: {e}", "results": []}
        )


# --------------------------------------------------------------------------- #
# Fused recall (the `semantic_recall` tool)
# --------------------------------------------------------------------------- #
#
# Env:
#   MEMORY_CURATED_BOOST           default 0.10. Multiplier (1 + boost) applied to the
#                                  RRF score of curated entities. RRF scores of
#                                  neighbouring ranks differ by ~1.6%, so 0.10 is
#                                  worth roughly five ranks near the top: a tie-break
#                                  at equal relevance, not a filter. 0 disables it.
#   MEMORY_CURATED_TYPE_PREFIXES   default "auto_memory/". Comma separated
#                                  entity_type prefixes counted as curated. Measured
#                                  2026-11-12: reasoning_lesson/* (auto-generated)
#                                  was 55% of the live store, auto_memory/* ~5%.


def _curated_boost() -> tuple[float, tuple[str, ...]]:
    try:
        boost = float(os.environ.get("MEMORY_CURATED_BOOST", "0.10"))
    except ValueError:
        boost = 0.10
    prefixes = tuple(
        p.strip()
        for p in os.environ.get("MEMORY_CURATED_TYPE_PREFIXES", "auto_memory/").split(",")
        if p.strip()
    )
    return max(0.0, boost), prefixes


def _auto_type_weight() -> tuple[float, tuple[str, ...]]:
    """Multiplier (0..1] for auto-generated entity types.

    MEMORY_AUTO_TYPE_WEIGHT    default 0.6. Applied to the fused score of
                               entities whose type starts with one of
                               MEMORY_AUTO_TYPE_PREFIXES. 1 disables it.
    MEMORY_AUTO_TYPE_PREFIXES  default "reasoning_lesson".

    Why: once the lexical path matched question-style queries, lessons that
    share common words (hook, tool, call) appeared in BOTH rankings and pushed
    a dense rank-1 curated memory out of the top five (measured 2026-11-12 on a
    staging copy, 1 of 8 queries). The per-prompt hook already bars lessons
    from injection after measuring them 7% useful / 11% misleading there
    (2026-08-13). They stay retrievable, just ranked below equally relevant
    non-lesson memories. The 0.6 is NOT tuned on a held-out set.
    """
    try:
        weight = float(os.environ.get("MEMORY_AUTO_TYPE_WEIGHT", "0.6"))
    except ValueError:
        weight = 0.6
    prefixes = tuple(
        p.strip()
        for p in os.environ.get("MEMORY_AUTO_TYPE_PREFIXES", "reasoning_lesson").split(",")
        if p.strip()
    )
    return min(1.0, max(0.05, weight)), prefixes


def _validity_by_name(db_path, names: list[str]) -> dict[str, dict]:
    """superseded_by / valid_until / expired / created_at for each name (read-only SQL).

    The two dates are optional columns: a database without one simply has no such
    dates, and that must not switch off the superseded filter. `superseded_by` is
    required, so a database without it still raises.
    """
    from pathlib import Path

    out: dict[str, dict] = {}
    if not names:
        return out
    ro_uri = f"{Path(db_path).expanduser().resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(ro_uri, uri=True, timeout=1.0)
    try:
        # table_xinfo also lists generated columns; SQL column names ignore letter case.
        have = {col[1].lower() for col in con.execute("PRAGMA table_xinfo(entities)")}
        has_vu = "valid_until" in have
        has_ca = "created_at" in have
        if has_vu and has_ca:
            sql = (
                "SELECT v.name, v.superseded_by, v.valid_until, "
                "(v.valid_until IS NOT NULL AND datetime(v.valid_until) <= datetime('now')), "
                "COALESCE((SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "CASE WHEN typeof(v.superseded_by) = 'text' AND trim(v.superseded_by) != '' "
                "THEN v.superseded_by END), "
                "v.created_at "
                "FROM (SELECT e.name, e.superseded_by, e.valid_until, e.created_at "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        elif has_vu:
            sql = (
                "SELECT v.name, v.superseded_by, v.valid_until, "
                "(v.valid_until IS NOT NULL AND datetime(v.valid_until) <= datetime('now')), "
                "COALESCE((SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "CASE WHEN typeof(v.superseded_by) = 'text' AND trim(v.superseded_by) != '' "
                "THEN v.superseded_by END), "
                "NULL "
                "FROM (SELECT e.name, e.superseded_by, e.valid_until "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        elif has_ca:
            sql = (
                "SELECT v.name, v.superseded_by, NULL, 0, "
                "COALESCE((SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "CASE WHEN typeof(v.superseded_by) = 'text' AND trim(v.superseded_by) != '' "
                "THEN v.superseded_by END), "
                "v.created_at "
                "FROM (SELECT e.name, e.superseded_by, e.created_at "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        else:
            sql = (
                "SELECT v.name, v.superseded_by, NULL, 0, "
                "COALESCE((SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "CASE WHEN typeof(v.superseded_by) = 'text' AND trim(v.superseded_by) != '' "
                "THEN v.superseded_by END), "
                "NULL "
                "FROM (SELECT e.name, e.superseded_by "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        for i in range(0, len(names), 500):
            chunk = names[i : i + 500]
            for row in con.execute(sql, (json.dumps(chunk),)):
                out[row[0]] = {
                    "superseded_by": row[1],
                    "valid_until": row[2],
                    "expired": bool(row[3]),
                    "superseded_by_name": row[4],
                    "created_at": row[5],
                }
        unresolved = [nm for nm, info in out.items() if info.get("superseded_by") is None]
        if unresolved:
            for nm, (src_id, src_name) in _load_curated_supersedes_by_name(con, unresolved).items():
                out[nm]["superseded_by"] = src_id
                out[nm]["superseded_by_name"] = src_name
    finally:
        con.close()
    return out


def _load_hidden_names_by_visibility(db_path, names: list[str]) -> set[str]:
    """Return candidate names that are currently archived, quarantined, archive-tier, or deleted.

    Preserves schema-compat with minimal databases that lack `archived_at` and `tier`:
    checks whichever columns exist, and when both exist (every production schema), also
    excludes names deleted mid-flight. Raises on SQLite I/O or lock errors (fail closed).
    """
    if not names:
        return set()
    unique_names = list(dict.fromkeys(names))
    con = _ro_sqlite_connect(db_path)
    try:
        have = {col[1].lower() for col in con.execute("PRAGMA table_xinfo(entities)")}
        if not have:
            return set()
        has_archived = "archived_at" in have
        has_tier = "tier" in have
        if not has_archived and not has_tier:
            return set()
        if has_archived and has_tier:
            live: set[str] = set()
            sql = (
                "SELECT name FROM entities "
                "WHERE name IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL "
                "AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')"
            )
            for i in range(0, len(unique_names), 500):
                chunk_json = json.dumps(unique_names[i : i + 500])
                for (name,) in con.execute(sql, (chunk_json,)):
                    live.add(str(name))
            return {n for n in unique_names if n not in live}
        hidden: set[str] = set()
        for i in range(0, len(unique_names), 500):
            chunk_json = json.dumps(unique_names[i : i + 500])
            if has_archived:
                for (name,) in con.execute(
                    "SELECT name FROM entities "
                    "WHERE name IN (SELECT value FROM json_each(?)) "
                    "AND archived_at IS NOT NULL",
                    (chunk_json,),
                ):
                    hidden.add(str(name))
            if has_tier:
                for (name,) in con.execute(
                    "SELECT name FROM entities "
                    "WHERE name IN (SELECT value FROM json_each(?)) "
                    "AND COALESCE(tier, '') IN ('archive', 'quarantine')",
                    (chunk_json,),
                ):
                    hidden.add(str(name))
        return hidden
    finally:
        con.close()


async def fused_recall_json(
    db_path,
    query: str,
    limit: int = 5,
    viewer_agent: str | None = None,
    scope: str | None = None,
    search_nodes_fn=None,
    include_superseded: bool = False,
    deep_rerank: bool = False,
    session_id: str | None = None,
) -> str:
    """Dense + lexical retrieval fused by RRF, with a curated-type prior and
    validity filtering. Degrades to whichever path works and says so.

    Return shape is the old semantic_recall shape plus additive fields:
    {query, count, confidence, low_confidence, results: [{name, entity_type,
    score, rrf_score, lexical_rank, dense_rank, (superseded_by, valid_until)}],
    mode, fusion, embedder?, degraded?, excluded_invalid}. `score` is the dense
    cosine, or null for a hit only the lexical path found. `confidence` is the
    top dense cosine (0.0 when the dense path did not answer). `degraded` is the
    reason string and is present iff `mode` is not "hybrid".
    """
    from hybrid_recall_tools import (
        POOL,
        hybrid_search,
        make_dense_path,
        make_lexical_path,
    )

    from ops.retrieval_log import resolve_session_id

    eff_sid = resolve_session_id(session_id)
    sid_arg = None if eff_sid == "unknown" else eff_sid
    seen: dict[str, Any] = {}

    async def _dense(q, n, v, s):
        import inspect

        dense_kwargs: dict[str, Any] = {"include_superseded": include_superseded}
        try:
            sig = inspect.signature(semantic_recall_json)
        except (TypeError, ValueError):
            sig = None
        if sig is not None and any(
            p.name == "session_id"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            or p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        ):
            dense_kwargs["session_id"] = sid_arg
        raw = await semantic_recall_json(
            db_path,
            q,
            n,
            v,
            s,
            **dense_kwargs,
        )
        try:
            parsed = json.loads(raw)
            seen["embedder"] = parsed.get("embedder", "")
            if parsed.get("truncated"):
                seen["truncated"] = True
                seen["truncation_reason"] = parsed.get(
                    "truncation_reason", "refill_limit_reached"
                )
        except Exception:
            pass
        return raw

    async def _no_lexical(q, n, v, s, m=None):
        return {"success": False, "error": "lexical path not configured"}

    pool = max(POOL, limit * 4)
    fused = await hybrid_search(
        query,
        pool,
        make_lexical_path(
            search_nodes_fn or _no_lexical,
            viewer_agent,
            scope,
            "any",
            session_id=sid_arg,
        ),
        make_dense_path(_dense, viewer_agent, scope),
        pool=pool,
        include_detail=True,
    )
    if fused.get("error"):
        return json.dumps(
            {
                "query": query,
                "error": f"{fused['error']}: lexical={fused.get('lexical_error')}; "
                f"dense={fused.get('dense_error')}",
                "mode": "failed",
                "results": [],
            }
        )

    rows = fused["results"]
    hidden_dropped = 0
    if rows:
        try:
            hidden_names = await asyncio.to_thread(
                _load_hidden_names_by_visibility, db_path, [r["name"] for r in rows]
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("semantic_recall: post-fusion visibility check failed (%s)", exc)
            return json.dumps(
                {
                    "query": query,
                    "error": f"visibility check failed: {type(exc).__name__}: {exc}",
                    "mode": "failed",
                    "results": [],
                }
            )
        if hidden_names:
            visible_rows = [r for r in rows if r["name"] not in hidden_names]
            hidden_dropped = len(rows) - len(visible_rows)
            rows = visible_rows

    try:
        validity = _validity_by_name(db_path, [r["name"] for r in rows])
    except Exception as exc:
        logger.warning("semantic_recall: validity lookup failed (%s)", exc)
        validity = {}
        fused.setdefault("degraded", f"validity lookup failed: {exc}")

    dense_scores = [
        r["detail"]["score"]
        for r in rows
        if r["dense_rank"] is not None and r["detail"].get("score") is not None
    ]
    boost, prefixes = _curated_boost()
    auto_weight, auto_prefixes = _auto_type_weight()
    temporal_ranges: list[dict] = []
    temporal_boost = 0.0
    try:
        from temporal_query import (
            parse_temporal_ranges,
            temporal_boost_weight,
            temporal_overlap_score,
        )

        temporal_ranges = parse_temporal_ranges(query)
        temporal_boost = temporal_boost_weight() if temporal_ranges else 0.0
    except Exception:
        temporal_overlap_score = None  # type: ignore[assignment]
        temporal_ranges = []
        temporal_boost = 0.0

    kept, excluded = [], hidden_dropped
    for rank, r in enumerate(rows):
        v = validity.get(r["name"], {})
        invalid = v.get("superseded_by") is not None or v.get("expired")
        if invalid and not include_superseded:
            excluded += 1
            continue
        detail = r.pop("detail", {})
        etype = r.get("entity_type") or ""
        weight = 1.0 + (boost if prefixes and etype.startswith(prefixes) else 0.0)
        if auto_prefixes and etype.startswith(auto_prefixes):
            weight *= auto_weight
        t_overlap = 0.0
        if temporal_ranges and temporal_boost > 0.0 and temporal_overlap_score is not None:
            t_overlap = temporal_overlap_score(v, temporal_ranges)
            if t_overlap > 0.0:
                weight *= 1.0 + (temporal_boost * t_overlap)
        item = {
            "name": r["name"],
            "entity_type": r["entity_type"],
            "score": detail.get("score"),
            "rrf_score": round(r["rrf_score"] * weight, 6),
            "lexical_rank": r["lexical_rank"],
            "dense_rank": r["dense_rank"],
        }
        if t_overlap > 0.0:
            item["temporal_match"] = round(t_overlap, 2)
        if invalid:
            item["superseded_by"] = v.get("superseded_by")
            item["superseded_by_name"] = v.get("superseded_by_name")
            item["valid_until"] = v.get("valid_until")
        kept.append((-item["rrf_score"], rank, item))
    kept.sort(key=lambda t: (t[0], t[1]))
    pool_limit = max(0, max(limit * 3, 15)) if limit > 0 else 0
    candidate_pool = [t[2] for t in kept[:pool_limit]]

    # Layer 1 (gated Head B OWM reranking + Head A S3 1-hop graph expansion) + Layer 2
    # (strict k=1 distilled_strategy). Strictly post-gate (runs after ACL, scope, suppression,
    # and validity filters). Preserves `rrf_score` verbatim; fail-open with explicit status.
    neural_routing: dict = {"rerank_active": False, "reason": "not_run"}
    deep_rerank_meta: dict | None = None
    distilled_strategy: dict | None = None
    living_pages_hits: list[dict] = []
    graph_neighbors: list[dict] = []
    try:
        from neural_controller.live_serving import (
            _fetch_snippets_by_name,
            expand_graph_neighbors,
            lookup_mcp_living_pages,
            lookup_top1_strategy,
            record_substrate_outcome,
            rerank_mcp_candidates,
        )

        reranked_pool, neural_routing = await asyncio.to_thread(
            rerank_mcp_candidates, db_path, query, candidate_pool
        )
        if deep_rerank:
            from neural_controller.systemone_client import rerank_candidates_systemone

            pool_for_deep = reranked_pool[: min(len(reranked_pool), 10)]
            deep_snips = await asyncio.to_thread(
                _fetch_snippets_by_name,
                db_path,
                [str(it.get("name") or "") for it in pool_for_deep],
            )
            deep_reordered, deep_rerank_meta = await asyncio.to_thread(
                rerank_candidates_systemone,
                query,
                pool_for_deep,
                deep_snips,
                max_candidates=10,
            )
            reranked_pool = deep_reordered + reranked_pool[len(pool_for_deep) :]
        results = reranked_pool[: max(0, limit)]
        if viewer_agent is None:
            distilled_strategy = await asyncio.to_thread(
                lookup_top1_strategy, db_path, query, scope=scope
            )
            if not scope:
                living_pages_hits = await asyncio.to_thread(
                    lookup_mcp_living_pages, db_path, query, limit=2
                )
        selected_subs = neural_routing.get("selected_substrates") or []
        if results and "S3_graph_expanded" in selected_subs:
            can_view_graph = _make_can_view(db_path) if viewer_agent else None
            graph_neighbors = await asyncio.to_thread(
                expand_graph_neighbors,
                db_path,
                [r["name"] for r in results[:3]],
                viewer_agent=viewer_agent,
                scope=scope,
                can_view_fn=can_view_graph,
                limit=3,
            )
        s1_hits = sum(1 for r in results if r.get("lexical_rank") is not None)
        s2_hits = len(results)
        top_rrf = float(results[0].get("rrf_score", 0.0)) if results else 0.0
        await asyncio.to_thread(
            record_substrate_outcome,
            query,
            neural_routing,
            s1_hits=s1_hits,
            s2_hits=s2_hits,
            s3_hits=len(graph_neighbors),
            s4_hit=distilled_strategy is not None,
            top_rrf=top_rrf,
        )
    except Exception as exc:
        logger.warning("semantic_recall: neural live serving skipped (%s)", exc)
        neural_routing = {
            "rerank_active": False,
            "reason": f"error:{type(exc).__name__}",
        }
        results = [t[2] for t in kept[: max(0, limit)]]

    dense_ok = fused["mode"] in ("hybrid", "dense-only")
    confidence = round(max(dense_scores), 4) if dense_scores else 0.0
    if dense_ok:
        from retrieval_quality import vector_low_confidence

        low = vector_low_confidence(confidence)
    else:
        low = not results
    out = {
        "query": query,
        "count": len(results),
        "confidence": confidence,
        "low_confidence": low,
        "mode": fused["mode"],
        "fusion": fused["fusion"],
        "excluded_invalid": excluded,
        "neural_routing": neural_routing,
        "results": results,
    }
    if deep_rerank_meta is not None:
        out["deep_rerank"] = deep_rerank_meta
    if graph_neighbors:
        out["graph_neighbors"] = graph_neighbors
    if distilled_strategy is not None:
        out["distilled_strategy"] = distilled_strategy
    if living_pages_hits:
        out["living_pages"] = living_pages_hits
    if temporal_ranges:
        out["temporal_ranges"] = temporal_ranges
    if seen.get("embedder"):
        out["embedder"] = seen["embedder"]
    if seen.get("truncated"):
        out["truncated"] = True
        out["truncation_reason"] = seen.get(
            "truncation_reason", "refill_limit_reached"
        )
    if fused.get("degraded"):
        out["degraded"] = fused["degraded"]
    return json.dumps(out)


def register_semantic_vector_tools(app, db_path, search_nodes_fn=None):
    @app.tool()
    async def semantic_recall(
        query: str,
        limit: int = 5,
        viewer_agent: str | None = None,
        scope: str | None = None,
        include_superseded: bool = False,
        deep_rerank: bool = False,
    ) -> str:
        """Memory recall by meaning AND wording: dense vector search fused with
        lexical (FTS5) search by Reciprocal Rank Fusion (k=60).

        Dense half: the query is embedded with the cluster embedding model
        (embeddinggemma, 768d; local ollama first, then the LAN host) and matched
        against the Qdrant collection `enhanced_memory__embeddinggemma`. Lexical
        half: the same FTS5/bm25 search `search_nodes` runs. If one half is
        unavailable the other answers alone and the result says so (`mode`,
        `degraded`).

        Ranking: curated `auto_memory/*` entities get a modest score multiplier
        over auto-generated lessons (env MEMORY_CURATED_BOOST, default 0.10).
        Superseded or expired entities are excluded unless include_superseded is
        true, in which case they are returned marked with `superseded_by` /
        `valid_until`.

        Args:
            query: Natural-language query.
            limit: Max results (default 5).
            viewer_agent: Optional scoped viewer. When set, results are filtered
                fail-closed: only PUBLIC/CLUSTER entities plus PRIVATE ones this
                agent owns or is granted.
            scope: Optional project filter ('cfgi', 'arc-agi3', 'harness',
                'hardware', 'research', 'ops', 'kre', 'business', 'global'),
                matching search_nodes. An unknown scope errors with the valid
                list rather than returning an empty result set.
            include_superseded: Also return superseded/expired entities (marked).
            deep_rerank: Optional single-pass SystemOne neural reranking (default
                False; uses local `nemotron-3.5-decision:latest` `/v1/systemone`
                when installed, fail-soft otherwise).

        Returns:
            JSON string: {query, count, confidence, low_confidence, mode, fusion,
                          embedder?, degraded?, excluded_invalid, deep_rerank?,
                          results: [{name, entity_type, score, rrf_score,
                                     lexical_rank, dense_rank, deep_rerank_p?,
                                     superseded_by?, valid_until?}]}
        """
        from ops.retrieval_log import resolve_session_id

        sid = resolve_session_id()
        return await fused_recall_json(
            db_path,
            query,
            limit,
            viewer_agent,
            scope,
            search_nodes_fn=search_nodes_fn,
            include_superseded=include_superseded,
            deep_rerank=deep_rerank,
            session_id=None if sid == "unknown" else sid,
        )
