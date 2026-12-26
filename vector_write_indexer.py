#!/usr/bin/env python3
"""Write-path vector indexing for enhanced-memory (Phase 0 spine repair, 2026-07-02).

Root cause fixed here: create_entities never indexed into Qdrant, and the only
backfill ever run was --auto-only, leaving semantic_recall blind to 96% of the
store (audit: 364 points vs 9,841 entities).

Design: one self-healing choke point instead of per-writer hooks. Writers are
many (MCP create_entities, memory_promotion.py direct sqlite, consolidation
jobs), so correctness comes from the SWEEP, not from catching every write site:

  - `index_entities(ids)`   — immediate best-effort indexing (called by
                              create_entities for freshness).
  - `sweep(limit)`          — indexes every entity whose vector_indexed_at is
                              NULL or older than its newest observation. Catches
                              ALL writers, including direct-sqlite ones.
  - `start_sweeper(...)`    — daemon background thread: sweep every 5 min plus
                              recurring working-tier TTL demotion (config
                              ttl_minutes=60; the dedicated working_memory
                              table was never used, tier lives on entities).

Embedding: ollama embeddinggemma (768d) via embedding_providers.embed_with_fallback
(local ollama first, then the configured LAN host; the same helper and model as
the query path in semantic_recall, so no doc/query model drift). Collection: collection_for(DEFAULT_MODEL). Archive/quarantine tiers are
excluded from indexing and evicted from the collection if present.

Fail-soft everywhere: an unreachable embedder leaves vector_indexed_at NULL and
the next sweep retries; nothing raises into the caller.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from typing import Iterable, Optional

from local_semantic_recall import (
    DB,
    DEFAULT_MODEL,
    QDRANT,
    collection_for,
    ensure_collection,
)
from embedding_providers import embed_with_fallback
from ops.recall_gate_sql import is_hook_eligible_entity_type

logger = logging.getLogger(__name__)

EXCLUDED_TIERS = ("archive", "quarantine")
SWEEP_INTERVAL_SECONDS = 300
SWEEP_BATCH = 200
WORKING_TTL_MINUTES = 60
EVICT_INTERVAL_SECONDS = 3600
_EVICT_LOOKUP_BATCH = 1000
_last_evict: Optional[float] = None
_TEXT_CAP = 4000
_OBS_PER_ENTITY = 8

_sweeper_thread: Optional[threading.Thread] = None
_stop = threading.Event()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.row_factory = sqlite3.Row
    return conn


_archived_col: dict[str, bool] = {}


def _not_archived(conn: sqlite3.Connection, prefix: str = "") -> str:
    """SQL fragment that drops rows retired with `archived_at`.

    The forgetting step, the quarantine tool and the file reconcile retire a
    row by setting `archived_at` and may leave its tier alone. Every recall
    path already hides such a row in SQL, but the indexer keyed on tier only:
    on 2026-11-12 the live collection held 113 points for archived rows in the
    core / reference / long_term tiers, and 194 such rows were still marked
    indexed. Empty on a store older than the column.
    """
def _has_archived_col(conn: sqlite3.Connection) -> bool:
    if DB not in _archived_col:
        _archived_col[DB] = any(
            r[1] == "archived_at" for r in conn.execute("PRAGMA table_info(entities)").fetchall()
        )
    return _archived_col[DB]


def _not_archived(conn: sqlite3.Connection, prefix: str = "") -> str:
    """Backward-compatible helper returning static archived filter snippet."""
    return f" AND {prefix}archived_at IS NULL" if _has_archived_col(conn) else ""


def _entity_text(conn: sqlite3.Connection, entity_id: int) -> Optional[tuple]:
    if _has_archived_col(conn):
        row = conn.execute(
            "SELECT id, name, entity_type, tier, superseded_by FROM entities "
            "WHERE id=? AND archived_at IS NULL",
            (entity_id,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, name, entity_type, tier, superseded_by FROM entities WHERE id=?",
            (entity_id,),
        ).fetchone()
    if (
        row is None
        or (row["tier"] or "") in EXCLUDED_TIERS
        or row["superseded_by"] is not None
    ):
        return None
    obs = conn.execute(
        "SELECT content FROM observations WHERE entity_id=? ORDER BY id LIMIT ?",
        (entity_id, _OBS_PER_ENTITY),
    ).fetchall()
    text = (row["name"] + ": " + " ".join(o["content"] for o in obs)).strip()
    if len(text) <= 8:
        return None
    return (row["id"], row["name"], row["entity_type"], row["tier"], text[:_TEXT_CAP])


def index_entities(entity_ids: Iterable[int]) -> dict:
    """Embed + upsert the given entities. Best-effort; returns counts."""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import PointStruct
    except ImportError as e:
        return {"indexed": 0, "skipped": 0, "error": f"qdrant_client missing: {e}"}

    conn = _connect()
    rows = []
    try:
        for eid in entity_ids:
            r = _entity_text(conn, int(eid))
            if r:
                rows.append(r)
        if not rows:
            return {"indexed": 0, "skipped": 0}
        try:
            outcome = embed_with_fallback([r[4] for r in rows], DEFAULT_MODEL)
            vecs = outcome.vectors
        except Exception as e:
            logger.warning(f"vector indexing skipped (embedder unavailable): {e}")
            return {"indexed": 0, "skipped": len(rows), "error": str(e)}

        client = QdrantClient(url=QDRANT)
        coll = collection_for(DEFAULT_MODEL)
        ensure_collection(client, coll, len(vecs[0]))

        # Salience revival (Phase 2, 2026-07-02): every live write carried the
        # 0.5 schema default because nothing computed salience. Novelty is the
        # cheapest honest proxy and the embedding is already in hand: salience
        # = 1 - similarity(nearest OTHER point), queried BEFORE upserting this
        # batch so an entity never matches itself. Only rows still at the 0.5
        # default are updated (explicit salience is never clobbered).
        saliences: dict[int, float] = {}
        for r, v in zip(rows, vecs):
            try:
                hits = client.query_points(coll, query=v, limit=2).points
                others = [h for h in hits if h.id != r[0]]
                if others:
                    saliences[r[0]] = round(
                        max(0.0, min(1.0, 1.0 - others[0].score)), 3
                    )
            except Exception:
                pass  # salience stays at default; indexing must not fail on this

        client.upsert(
            coll,
            points=[
                PointStruct(
                    id=r[0],
                    vector=v,
                    payload={
                        "name": r[1],
                        "entity_type": r[2],
                        "tier": r[3],
                        "hook_eligible": is_hook_eligible_entity_type(r[2], r[3]),
                    },
                )
                for r, v in zip(rows, vecs)
            ],
        )
        conn.executemany(
            "UPDATE entities SET vector_indexed_at=CURRENT_TIMESTAMP WHERE id=?",
            [(r[0],) for r in rows],
        )
        if saliences:
            conn.executemany(
                "UPDATE entities SET salience_score=? WHERE id=? AND salience_score=0.5",
                [(s, eid) for eid, s in saliences.items()],
            )
        conn.commit()
        return {
            "indexed": len(rows),
            "skipped": 0,
            "salience_scored": len(saliences),
            "embedder": outcome.backend,
        }
    except Exception as e:
        logger.warning(f"vector indexing error: {e}")
        return {"indexed": 0, "skipped": 0, "error": str(e)}
    finally:
        conn.close()


def pending_ids(limit: int = SWEEP_BATCH) -> list[int]:
    """Entities needing (re-)indexing: never indexed, or observations newer
    than the last indexing. Excludes archive/quarantine tiers, superseded rows
    and rows retired with `archived_at`."""
    conn = _connect()
    try:
        excluded_json = json.dumps(list(EXCLUDED_TIERS))
        if _has_archived_col(conn):
            rows = conn.execute(
                """SELECT e.id FROM entities e
                   WHERE COALESCE(e.tier,'') NOT IN (SELECT value FROM json_each(?))
                     AND e.superseded_by IS NULL
                     AND e.archived_at IS NULL
                     AND (e.vector_indexed_at IS NULL
                          OR e.vector_indexed_at <
                             (SELECT MAX(o.created_at) FROM observations o
                              WHERE o.entity_id = e.id))
                   ORDER BY e.id LIMIT ?""",
                (excluded_json, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT e.id FROM entities e
                   WHERE COALESCE(e.tier,'') NOT IN (SELECT value FROM json_each(?))
                     AND e.superseded_by IS NULL
                     AND (e.vector_indexed_at IS NULL
                          OR e.vector_indexed_at <
                             (SELECT MAX(o.created_at) FROM observations o
                              WHERE o.entity_id = e.id))
                   ORDER BY e.id LIMIT ?""",
                (excluded_json, limit),
            ).fetchall()
        return [r["id"] for r in rows]
    finally:
        conn.close()


def evict_excluded() -> int:
    """Remove the points of retired rows from the collection (hygiene):
    archive/quarantine tiers, superseded rows, and rows with `archived_at` set.

    Asks the collection which excluded-tier ids it actually holds, instead of
    trusting `vector_indexed_at`: of 224 such points found on 2026-11-11, 194
    belonged to archive rows whose flag was already NULL, so a flag-driven
    eviction could never see them. Lets a failure raise; callers decide.
    """
    from qdrant_client import QdrantClient

    conn = _connect()
    try:
        # Superseded rows are skipped by the indexer but were never evicted:
        # on 2026-11-12 the live collection still held points for memories
        # marked superseded. Recall filters them in SQL, so this is hygiene.
        # The column is absent on stores older than the bi-temporal schema.
        cols = {r[1] for r in conn.execute("PRAGMA table_info(entities)").fetchall()}
        has_sup = "superseded_by" in cols
        has_arch = "archived_at" in cols
        excluded_json = json.dumps(list(EXCLUDED_TIERS))
        if has_sup and has_arch:
            q_rows = conn.execute(
                "SELECT id FROM entities "
                "WHERE COALESCE(tier,'') IN (SELECT value FROM json_each(?)) "
                "OR superseded_by IS NOT NULL OR archived_at IS NOT NULL",
                (excluded_json,),
            ).fetchall()
        elif has_sup:
            q_rows = conn.execute(
                "SELECT id FROM entities "
                "WHERE COALESCE(tier,'') IN (SELECT value FROM json_each(?)) "
                "OR superseded_by IS NOT NULL",
                (excluded_json,),
            ).fetchall()
        elif has_arch:
            q_rows = conn.execute(
                "SELECT id FROM entities "
                "WHERE COALESCE(tier,'') IN (SELECT value FROM json_each(?)) "
                "OR archived_at IS NOT NULL",
                (excluded_json,),
            ).fetchall()
        else:
            q_rows = conn.execute(
                "SELECT id FROM entities "
                "WHERE COALESCE(tier,'') IN (SELECT value FROM json_each(?))",
                (excluded_json,),
            ).fetchall()
        ids = [r["id"] for r in q_rows]
        if not ids:
            return 0
        client = QdrantClient(url=QDRANT)
        coll = collection_for(DEFAULT_MODEL)
        present: list[int] = []
        for i in range(0, len(ids), _EVICT_LOOKUP_BATCH):
            found = client.retrieve(
                coll,
                ids=ids[i : i + _EVICT_LOOKUP_BATCH],
                with_payload=False,
                with_vectors=False,
            )
            present.extend(p.id for p in found)
        if present:
            client.delete(collection_name=coll, points_selector=present)
            conn.executemany(
                "UPDATE entities SET vector_indexed_at=NULL WHERE id=?",
                [(i,) for i in present],
            )
            conn.commit()
        return len(present)
    finally:
        conn.close()


def demote_stale_working() -> int:
    """Recurring TTL enforcement for the working tier (config: 60 min)."""
    conn = _connect()
    try:
        cur = conn.execute(
            """UPDATE entities SET tier='reference'
               WHERE tier='working'
                 AND datetime(COALESCE(last_accessed, created_at))
                     < datetime('now', ?)""",
            (f"-{WORKING_TTL_MINUTES} minutes",),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def sweep(limit: int = SWEEP_BATCH) -> dict:
    """One sweep pass: index pending entities, enforce working TTL."""
    ids = pending_ids(limit)
    result = index_entities(ids) if ids else {"indexed": 0, "skipped": 0}
    result["pending_before"] = len(ids)
    result["ttl_demoted"] = demote_stale_working()
    result["evicted"] = _evict_if_due()
    return result


def _evict_if_due(now: Optional[float] = None) -> int:
    """Run `evict_excluded` at most once per EVICT_INTERVAL_SECONDS.

    Until 2026-11-11 nothing scheduled called it, so points for rows moved to an
    excluded tier stayed recallable until someone ran the purge by hand. A
    failure is logged and retried on the next due sweep; it does not stop the
    sweep from indexing.
    """
    global _last_evict
    now = time.monotonic() if now is None else now
    if _last_evict is not None and now - _last_evict < EVICT_INTERVAL_SECONDS:
        return 0
    _last_evict = now
    try:
        n = evict_excluded()
    except Exception as e:
        logger.warning(f"evict_excluded failed: {e}")
        return 0
    if n:
        logger.info(f"vector sweep evicted {n} archive/quarantine point(s)")
    return n


def coverage() -> dict:
    """Honest coverage stats for health reporting."""
    conn = _connect()
    try:
        # "Eligible" is what the indexer would index: a retired row (archived
        # or superseded) is not, and counting it made full coverage unreachable.
        cols = {r[1] for r in conn.execute("PRAGMA table_info(entities)").fetchall()}
        has_arch = _has_archived_col(conn)
        has_sup = "superseded_by" in cols
        excluded_json = json.dumps(list(EXCLUDED_TIERS))
        if has_arch and has_sup:
            eligible = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL AND superseded_by IS NULL",
                (excluded_json,),
            ).fetchone()[0]
            indexed = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL AND superseded_by IS NULL "
                "AND vector_indexed_at IS NOT NULL",
                (excluded_json,),
            ).fetchone()[0]
        elif has_arch:
            eligible = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL",
                (excluded_json,),
            ).fetchone()[0]
            indexed = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL AND vector_indexed_at IS NOT NULL",
                (excluded_json,),
            ).fetchone()[0]
        elif has_sup:
            eligible = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND superseded_by IS NULL",
                (excluded_json,),
            ).fetchone()[0]
            indexed = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND superseded_by IS NULL AND vector_indexed_at IS NOT NULL",
                (excluded_json,),
            ).fetchone()[0]
        else:
            eligible = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?))",
                (excluded_json,),
            ).fetchone()[0]
            indexed = conn.execute(
                "SELECT COUNT(*) FROM entities "
                "WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?)) "
                "AND vector_indexed_at IS NOT NULL",
                (excluded_json,),
            ).fetchone()[0]
    finally:
        conn.close()
    points = None
    try:
        from qdrant_client import QdrantClient

        points = QdrantClient(url=QDRANT).count(collection_for(DEFAULT_MODEL)).count
    except Exception:
        pass
    return {
        "eligible_entities": eligible,
        "indexed_entities": indexed,
        "coverage_pct": round(100.0 * indexed / eligible, 1) if eligible else 0.0,
        "qdrant_points": points,
        "collection": collection_for(DEFAULT_MODEL),
        "model": DEFAULT_MODEL,
    }


def backfill_salience(batch: int = 500) -> dict:
    """One-shot novelty-salience backfill for already-indexed entities still at
    the 0.5 schema default (Phase 2, 2026-07-02). Uses vectors already in
    Qdrant (retrieve by id, query nearest other) — no re-embedding."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as e:
        return {"scored": 0, "error": str(e)}
    client = QdrantClient(url=QDRANT)
    coll = collection_for(DEFAULT_MODEL)
    conn = _connect()
    scored = 0
    try:
        excluded_json = json.dumps(list(EXCLUDED_TIERS))
        ids = [
            r["id"]
            for r in conn.execute(
                """SELECT id FROM entities
                   WHERE COALESCE(tier,'') NOT IN (SELECT value FROM json_each(?))
                     AND superseded_by IS NULL
                     AND vector_indexed_at IS NOT NULL
                     AND salience_score = 0.5""",
                (excluded_json,),
            ).fetchall()
        ]
        for i in range(0, len(ids), batch):
            chunk = ids[i : i + batch]
            recs = client.retrieve(coll, ids=chunk, with_vectors=True)
            updates = []
            for rec in recs:
                if rec.vector is None:
                    continue
                hits = client.query_points(coll, query=rec.vector, limit=2).points
                others = [h for h in hits if h.id != rec.id]
                if others:
                    sal = round(max(0.0, min(1.0, 1.0 - others[0].score)), 3)
                    updates.append((sal, rec.id))
            if updates:
                conn.executemany(
                    "UPDATE entities SET salience_score=? WHERE id=? AND salience_score=0.5",
                    updates,
                )
                conn.commit()
                scored += len(updates)
        return {"candidates": len(ids), "scored": scored}
    finally:
        conn.close()


def _sweeper_loop(interval: float) -> None:
    while not _stop.wait(interval):
        try:
            r = sweep()
            if r.get("indexed") or r.get("ttl_demoted") or r.get("evicted"):
                logger.info(f"vector sweep: {r}")
        except Exception as e:
            logger.warning(f"vector sweeper iteration failed: {e}")


def sweeper_alive() -> bool:
    """Whether the background sweeper thread is running in THIS process.

    The sweeper is an in-process thread, not a launchd job, so it is invisible
    to `launchctl list` and (because this module's logger output does not reach
    the daemon log files) leaves no startup line either. Health checks that
    report only `pending_index` cannot distinguish a healthy sweeper behind a
    burst of writes from a dead one, so expose the mechanism directly.
    """
    return _sweeper_thread is not None and _sweeper_thread.is_alive()


def start_sweeper(interval: float = SWEEP_INTERVAL_SECONDS) -> bool:
    """Start the background sweeper thread (idempotent)."""
    global _sweeper_thread
    if _sweeper_thread is not None and _sweeper_thread.is_alive():
        return False
    _stop.clear()
    _sweeper_thread = threading.Thread(
        target=_sweeper_loop, args=(interval,), name="vector-sweeper", daemon=True
    )
    _sweeper_thread.start()
    logger.info(f"vector sweeper started (interval={interval}s, model={DEFAULT_MODEL})")
    return True


if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="index pending entities")
    s.add_argument("--all", action="store_true", help="loop until no pending remain")
    sub.add_parser("coverage")
    sub.add_parser("evict", help="remove archive/quarantine points from collection")
    sub.add_parser("salience-backfill", help="novelty salience for 0.5-default rows")
    args = ap.parse_args()
    if args.cmd == "coverage":
        print(json.dumps(coverage(), indent=2))
    elif args.cmd == "evict":
        print(json.dumps({"evicted": evict_excluded()}))
    elif args.cmd == "salience-backfill":
        print(json.dumps(backfill_salience(), indent=2))
    else:
        total = 0
        t0 = time.time()
        while True:
            r = sweep()
            total += r.get("indexed", 0)
            print(f"  batch: {r}  (total {total}, {time.time() - t0:.0f}s)")
            if r.get("error") or r["pending_before"] < SWEEP_BATCH or not args.all:
                break
        print(json.dumps(coverage(), indent=2))
