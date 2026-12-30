#!/usr/bin/env python3
"""Nightly sweep: fold a re-stated auto-generated lesson into the earlier one.

Why a sweep and not the write gate. The lesson writer
(~/.claude/scripts/reasoning_distill/distill.py) inserts straight into SQLite,
so the daemon's write gate never sees a lesson: on the live store its counters
read absorbed 0, passed 0 (measured 2026-11-12). Like the vector indexer, this
catches every writer by looking at what is in the store, not at who wrote it.

What it does. For each live `reasoning_lesson*` entity not yet checked, oldest
first, it asks Qdrant for the nearest points to that entity's own stored vector
at or above --min-sim. A hit counts only when it is an EARLIER (lower id) live
lesson of the SAME entity_type. The newer lesson is then marked
`superseded_by = <earlier id>` with a `valid_until`, the same reversible mark
the file reconcile uses and every recall path already excludes; the earlier
lesson's reinforcement count rises. Nothing is deleted. Every mark is appended
to <state-dir>/lesson_dedup_audit.jsonl with the statement that undoes it.

Qdrant is asked first, for all lessons. Then one write transaction looks at the lessons
and marks them, so no other writer can hide the earlier lesson in between (each of the two
would then hide the other), and nobody waits for Qdrant with the write lock held.

Each lesson is checked once per cutoff (table lesson_dedup_seen records the
cutoff a lesson was found unique at; lowering the cutoff re-checks it). A
lesson with no vector yet is not recorded, so it is checked on a later run.

Threshold. Default 0.85 (operator decision 2026-11-12, lowered from 0.90). On
the live store that day 0.90 folded 72 of 1,895 and 0.85 was measured to fold
196. A blind review of same-type pairs judged 26 of 27 in 0.85-0.90 and 28 of
29 at or above 0.90 to be the same lesson. See --min-sim /
MEMORY_LESSON_DEDUP_MIN_SIM.

Dry run by default: without --apply the database is opened read-only and the
result reports what would be folded.

Gaps / not covered: the stored vector embeds the entity name (which carries a
session id) and up to eight observations, so similarity is slightly diluted;
a lesson is compared only with what Qdrant returns in its top --top-k, so a
long run of near-identical lessons can leave a few unfolded; semantic
similarity cannot tell a lesson from its negation when the wording is close,
which is why the entity_type (success / failure / ...) must match.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

FAMILY = "reasoning_lesson"
DEFAULT_MIN_SIM = 0.85
DEFAULT_TOP_K = 12
DEFAULT_CAP = 5000
DEFAULT_DB = Path.home() / ".claude/enhanced_memories/memory.db"
DEFAULT_STATE = Path.home() / ".local/state/enhanced-memory"
DEFAULT_COLLECTION = "enhanced_memory__embeddinggemma"

DDL = (
    """CREATE TABLE IF NOT EXISTS lesson_dedup_seen (
        entity_id INTEGER PRIMARY KEY,
        outcome TEXT NOT NULL,
        matched_id INTEGER,
        sim REAL,
        checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS entity_reinforcement (
        entity_id INTEGER PRIMARY KEY,
        count INTEGER NOT NULL DEFAULT 0,
        first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
)

QueryFn = Callable[[int, float, int], "list[dict[str, Any]] | None"]


class DedupError(RuntimeError):
    pass


def min_sim_default() -> float:
    raw = os.environ.get("MEMORY_LESSON_DEDUP_MIN_SIM")
    if raw is None:
        return DEFAULT_MIN_SIM
    try:
        value = float(raw)
    except ValueError as exc:
        raise DedupError(f"MEMORY_LESSON_DEDUP_MIN_SIM is not a number: {raw!r}") from exc
    if not 0.5 <= value <= 1.0:
        raise DedupError(f"MEMORY_LESSON_DEDUP_MIN_SIM {value} is outside 0.5..1.0")
    return value


def qdrant_neighbors(qdrant_url: str, collection: str, timeout: float = 10.0) -> QueryFn:
    """Nearest points to a stored point, by its id. None when the point has no vector."""

    def query(entity_id: int, min_sim: float, top_k: int) -> list[dict[str, Any]] | None:
        req = urllib.request.Request(
            f"{qdrant_url.rstrip('/')}/collections/{collection}/points/query",
            data=json.dumps(
                {"query": entity_id, "limit": top_k, "score_threshold": min_sim}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None  # no point for this entity (not indexed yet, or evicted)
            raise DedupError(f"Qdrant query failed for {entity_id}: HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DedupError(f"cannot reach Qdrant at {qdrant_url}: {exc}") from exc
        return [
            {"id": int(p["id"]), "score": float(p["score"])}
            for p in (body.get("result") or {}).get("points") or []
        ]

    return query


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        is not None
    )


def pending(conn: sqlite3.Connection, cap: int, min_sim: float) -> list[tuple[int, str]]:
    """Live indexed lessons not yet checked at a cutoff this low. A lesson found
    unique at a HIGHER cutoff (or before the cutoff was recorded) is due again."""
    if _has_table(conn, "lesson_dedup_seen"):
        rows = conn.execute(
            """SELECT e.id, e.entity_type FROM entities e
               LEFT JOIN lesson_dedup_seen s ON s.entity_id = e.id
               WHERE e.entity_type LIKE 'reasoning\\_lesson%' ESCAPE '\\'
                 AND e.archived_at IS NULL AND e.superseded_by IS NULL
                 AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                 AND e.vector_indexed_at IS NOT NULL
                 AND (s.entity_id IS NULL OR (s.outcome = 'unique' AND COALESCE(s.sim, 1.0) > ?))
               ORDER BY e.id LIMIT ?""",
            (min_sim, cap),
        )
    else:
        rows = conn.execute(
            """SELECT e.id, e.entity_type FROM entities e
               WHERE e.entity_type LIKE 'reasoning\\_lesson%' ESCAPE '\\'
                 AND e.archived_at IS NULL AND e.superseded_by IS NULL
                 AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                 AND e.vector_indexed_at IS NOT NULL
               ORDER BY e.id LIMIT ?""",
            (cap,),
        )
    return [(int(r[0]), r[1]) for r in rows]


def run(
    db_path: Path,
    query: QueryFn,
    state_dir: Path,
    *,
    min_sim: float = DEFAULT_MIN_SIM,
    top_k: int = DEFAULT_TOP_K,
    cap: int = DEFAULT_CAP,
    apply: bool = False,
) -> dict[str, Any]:
    if apply:
        conn = sqlite3.connect(str(db_path), timeout=30)
        conn.execute("PRAGMA busy_timeout=30000")
        for stmt in DDL:
            conn.execute(stmt)
        conn.commit()
    else:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    out: dict[str, Any] = {
        "mode": "apply" if apply else "dry-run",
        "min_sim": min_sim,
        "checked": 0,
        "absorbed": 0,
        "unique": 0,
        "no_vector": 0,
        "examples": [],
    }
    folded: set[int] = set()  # folded in THIS run; a dry run has no row to read back
    audit: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    try:
        todo = pending(conn, cap, min_sim)
        neighbors = {eid: query(eid, min_sim, top_k) for eid, _ in todo}
        if apply:
            conn.execute("BEGIN IMMEDIATE")
            # Look again with the lock: another writer may have hidden one of them.
            todo = [lesson for lesson in pending(conn, cap, min_sim) if lesson[0] in neighbors]
        for eid, etype in todo:
            hits = neighbors[eid]
            if hits is None:
                out["no_vector"] += 1
                continue
            out["checked"] += 1
            match: tuple[int, float] | None = None
            for h in sorted(hits, key=lambda x: -x["score"]):
                if h["id"] >= eid or h["id"] in folded or h["score"] < min_sim:
                    continue
                row = conn.execute(
                    """SELECT e.entity_type FROM entities e
                       WHERE e.id = ?
                         AND e.entity_type LIKE 'reasoning\\_lesson%' ESCAPE '\\'
                         AND e.archived_at IS NULL AND e.superseded_by IS NULL
                         AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')""",
                    (h["id"],),
                ).fetchone()
                if row is not None and row[0] == etype:
                    match = (h["id"], h["score"])
                    break
            if match is None:
                out["unique"] += 1
                if apply:
                    conn.execute(
                        "INSERT OR REPLACE INTO lesson_dedup_seen (entity_id, outcome, sim) "
                        "VALUES (?, 'unique', ?)",  # sim = the cutoff it was unique at
                        (eid, min_sim),
                    )
                continue
            older, sim = match
            folded.add(eid)
            out["absorbed"] += 1
            if len(out["examples"]) < 10:
                out["examples"].append({"id": eid, "into": older, "sim": round(sim, 4)})
            if not apply:
                continue
            cur = conn.execute(
                "UPDATE entities SET superseded_by = ?, "
                "valid_until = COALESCE(valid_until, CURRENT_TIMESTAMP) "
                "WHERE id = ? AND superseded_by IS NULL",
                (older, eid),
            )
            if cur.rowcount != 1:
                raise DedupError(f"entity {eid} changed under the sweep; stopping")
            conn.execute(
                """INSERT INTO entity_reinforcement (entity_id, count) VALUES (?, 1)
                   ON CONFLICT(entity_id) DO UPDATE SET count = count + 1,
                                                        last_seen = CURRENT_TIMESTAMP""",
                (older,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO lesson_dedup_seen (entity_id, outcome, matched_id, sim) "
                "VALUES (?, 'absorbed', ?, ?)",
                (eid, older, sim),
            )
            audit.append(
                {
                    "ts": now,
                    "id": eid,
                    "superseded_by": older,
                    "sim": round(sim, 4),
                    "entity_type": etype,
                    "reversal": "UPDATE entities SET superseded_by=NULL, valid_until=NULL, "
                    "vector_indexed_at=NULL WHERE id=?",
                    "reversal_args": [eid],
                }
            )
        if apply:
            # The audit lines go to disk before the commit: a mark never exists
            # without the line that says how to undo it.
            if audit:
                state_dir.mkdir(parents=True, exist_ok=True)
                with (state_dir / "lesson_dedup_audit.jsonl").open("a", encoding="utf-8") as fh:
                    for a in audit:
                        fh.write(json.dumps(a) + "\n")
                out["audit_file"] = str(state_dir / "lesson_dedup_audit.jsonl")
            conn.commit()
        out["pending_after"] = len(pending(conn, cap, min_sim)) if apply else max(0, len(todo) - out["checked"])
    except Exception:
        if apply:
            conn.rollback()
        raise
    finally:
        conn.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fold re-stated lessons into the earlier one (dry run unless --apply).")
    ap.add_argument("--db", default=os.environ.get("EM_LIFECYCLE_DB", str(DEFAULT_DB)))
    ap.add_argument("--qdrant-url", default=os.environ.get("EM_CANARY_QDRANT_URL", "http://127.0.0.1:6333"))
    ap.add_argument("--collection", default=os.environ.get("MEMORY_QDRANT_COLLECTION", DEFAULT_COLLECTION))
    ap.add_argument("--state-dir", default=os.environ.get("EM_STATE_DIR", str(DEFAULT_STATE)))
    ap.add_argument("--min-sim", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--cap", type=int, default=DEFAULT_CAP)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = run(
            Path(a.db).expanduser(),
            qdrant_neighbors(a.qdrant_url, a.collection),
            Path(a.state_dir).expanduser(),
            min_sim=a.min_sim if a.min_sim is not None else min_sim_default(),
            top_k=a.top_k,
            cap=a.cap,
            apply=a.apply,
        )
    except (DedupError, sqlite3.Error) as exc:
        print(f"lesson_dedup FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
