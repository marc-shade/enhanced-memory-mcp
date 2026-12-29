#!/usr/bin/env python3
"""Unified structured memory trace store (SQLite + append-only JSONL).

Why this exists:
`retrieval_log` records only `(session_id, query, entity_id, rank, source, retrieved_at, cited)`.
Live inspection on mbp-max showed 100% of `retrieval_log` rows carried `session_id='unknown'`,
`cited=0`, no latency, no error/degraded status, no backend attribution, and no coverage of
`hybrid_recall`, `memrl_phase_b`, `omnimem_nhop`, `proactive_recall_hook`, or `hindsight`.

This module adds an additive `memory_traces` table (leaving `retrieval_log` untouched) plus an
optional append-only JSONL sink (`~/.local/state/enhanced-memory/traces.jsonl`, mode 0600) so
every memory operation records:
  - trace_id, ts (UTC ISO-8601), system, operation, session_id, client
  - privacy-safe query_hash (SHA-256[:16]) + secret-scrubbed query_preview
  - latency_ms, status (ok | empty | degraded | timeout | error), degraded_reason, backend
  - candidate_count, returned_count, returned_ids_json, top_score, payload_bytes, metadata_json

CLI:
  python3 ops/memory_traces.py --init
  python3 ops/memory_traces.py --selftest
  python3 ops/memory_traces.py --summary --hours 24
  python3 ops/memory_traces.py --tail 10
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger("enhanced-memory.traces")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_paths import get_db_path  # noqa: E402

DEFAULT_TRACE_JSONL = Path.home() / ".local" / "state" / "enhanced-memory" / "traces.jsonl"

VALID_SYSTEMS = frozenset({
    "enhanced_memory_lexical",
    "enhanced_memory_dense",
    "enhanced_memory_hybrid",
    "enhanced_memory_memrl",
    "enhanced_memory_nhop",
    "enhanced_memory_write",
    "proactive_recall_hook",
    "recall_shadow",
    "memory_md",
    "hindsight",
    "neural_layer1",
    "neural_layer2",
    "neural_layer3",
})

VALID_STATUSES = frozenset({"ok", "empty", "degraded", "timeout", "error"})

_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(bearer\s+[A-Za-z0-9._~+/=-]{12,})"),
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*\S{6,})"),
    re.compile(r"\b(?:sk|ghp|gho|AIza)[-_A-Za-z0-9]{16,}\b"),
)
_CFGI_RE = re.compile(r"(?<![a-z0-9])cfgi(?![a-z0-9])", re.IGNORECASE)

CANARY_QUERY_MARKERS = (
    "who recalibrates the copper kettle in the lighthouse annex",
    "canary:memory-pipeline-probe",
    "canary-nonce:",
)

SCHEMA_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS memory_traces (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        trace_id          TEXT NOT NULL UNIQUE,
        ts                TEXT NOT NULL,
        system            TEXT NOT NULL,
        operation         TEXT NOT NULL,
        session_id        TEXT NOT NULL,
        client            TEXT NOT NULL DEFAULT 'unknown',
        query_hash        TEXT NOT NULL,
        query_preview     TEXT NOT NULL DEFAULT '',
        latency_ms        REAL NOT NULL,
        status            TEXT NOT NULL,
        degraded_reason   TEXT,
        backend           TEXT,
        candidate_count   INTEGER NOT NULL DEFAULT 0,
        returned_count    INTEGER NOT NULL DEFAULT 0,
        returned_ids_json TEXT NOT NULL DEFAULT '[]',
        top_score         REAL,
        payload_bytes     INTEGER NOT NULL DEFAULT 0,
        is_canary         INTEGER NOT NULL DEFAULT 0,
        metadata_json     TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_memory_traces_ts      ON memory_traces(ts)",
    "CREATE INDEX IF NOT EXISTS idx_memory_traces_system  ON memory_traces(system, ts)",
    "CREATE INDEX IF NOT EXISTS idx_memory_traces_session ON memory_traces(session_id, ts)",
    "CREATE INDEX IF NOT EXISTS idx_memory_traces_status  ON memory_traces(status, ts)",
)


def _db_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser()
    return get_db_path()


def _jsonl_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get("ENHANCED_MEMORY_TRACE_JSONL")
    if env:
        return Path(env).expanduser()
    return DEFAULT_TRACE_JSONL


def _connect(db_path: str | Path | None = None, *, read_only: bool = False) -> sqlite3.Connection:
    p = _db_path(db_path)
    if read_only:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=10)
    else:
        conn = sqlite3.connect(str(p), timeout=15)
        conn.execute("PRAGMA busy_timeout=15000")
    conn.row_factory = sqlite3.Row
    return conn


def is_canary_query(query: str | None) -> bool:
    q = (query or "").strip().lower()
    return bool(q) and any(m in q for m in CANARY_QUERY_MARKERS)


def scrub_query_preview(query: str | None, max_chars: int = 160) -> str:
    """Return a privacy-safe preview: redact secrets/tokens and strip CFGI markers."""
    text = (query or "").strip()
    if not text:
        return ""
    if _CFGI_RE.search(text):
        return "[REDACTED_WORK_SCOPE]"
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED_SECRET]", text)
    text = " ".join(text.split())
    return text[:max_chars]


def query_hash(query: str | None) -> str:
    raw = (query or "").strip().encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create memory_traces table and indexes using individual DDL statements."""
    for stmt in SCHEMA_DDL_STATEMENTS:
        conn.execute(stmt)


def init_schema(db_path: str | Path | None = None) -> None:
    conn = _connect(db_path)
    try:
        ensure_schema(conn)
        conn.commit()
    finally:
        conn.close()


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 2)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(float(sorted_vals[lo]), 2)
    frac = rank - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(float(val), 2)


def latency_percentiles(values: list[float]) -> dict[str, Any]:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)) and float(v) >= 0.0)
    if not clean:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(sum(clean) / len(clean), 2),
        "p50": _percentile(clean, 50.0),
        "p95": _percentile(clean, 95.0),
        "p99": _percentile(clean, 99.0),
        "max": round(clean[-1], 2),
    }


def _append_jsonl(record: dict[str, Any], jsonl_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(str(jsonl_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def record_trace(
    *,
    system: str,
    operation: str,
    query: str = "",
    latency_ms: float = 0.0,
    status: str = "ok",
    session_id: str | None = None,
    client: str = "unknown",
    degraded_reason: str | None = None,
    backend: str | None = None,
    candidate_count: int = 0,
    returned_ids: list[Any] | None = None,
    returned_count: int | None = None,
    top_score: float | None = None,
    payload_bytes: int = 0,
    metadata: dict[str, Any] | None = None,
    trace_id: str | None = None,
    db_path: str | Path | None = None,
    jsonl_path: str | Path | None = None,
    write_jsonl: bool = True,
) -> dict[str, Any]:
    """Persist one structured memory trace to SQLite and (optionally) JSONL."""
    if system not in VALID_SYSTEMS:
        raise ValueError(f"Unsupported trace system {system!r}; expected one of {sorted(VALID_SYSTEMS)}")
    if status not in VALID_STATUSES:
        raise ValueError(f"Unsupported trace status {status!r}; expected one of {sorted(VALID_STATUSES)}")
    if not math.isfinite(float(latency_ms)) or float(latency_ms) < 0.0:
        raise ValueError(f"latency_ms must be finite and >= 0, got {latency_ms!r}")

    tid = trace_id or str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()
    sid = (session_id or os.environ.get("ENHANCED_MEMORY_SESSION_ID") or "unknown").strip() or "unknown"
    canary = 1 if (client == "canary" or is_canary_query(query)) else 0
    ids_list = list(returned_ids or [])
    ret_cnt = int(returned_count) if returned_count is not None else len(ids_list)
    preview = scrub_query_preview(query)
    qhash = query_hash(query)
    meta_dict = dict(metadata or {})
    top_s = round(float(top_score), 6) if top_score is not None and math.isfinite(float(top_score)) else None

    record = {
        "trace_id": tid,
        "ts": ts,
        "system": system,
        "operation": operation,
        "session_id": sid,
        "client": client,
        "query_hash": qhash,
        "query_preview": preview,
        "latency_ms": round(float(latency_ms), 3),
        "status": status,
        "degraded_reason": (degraded_reason[:240] if degraded_reason else None),
        "backend": backend,
        "candidate_count": max(0, int(candidate_count)),
        "returned_count": max(0, ret_cnt),
        "returned_ids": ids_list[:100],
        "top_score": top_s,
        "payload_bytes": max(0, int(payload_bytes)),
        "is_canary": bool(canary),
        "metadata": meta_dict,
    }

    conn = _connect(db_path)
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO memory_traces (
                trace_id, ts, system, operation, session_id, client,
                query_hash, query_preview, latency_ms, status, degraded_reason,
                backend, candidate_count, returned_count, returned_ids_json,
                top_score, payload_bytes, is_canary, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tid,
                ts,
                system,
                operation,
                sid,
                client,
                qhash,
                preview,
                record["latency_ms"],
                status,
                record["degraded_reason"],
                backend,
                record["candidate_count"],
                record["returned_count"],
                json.dumps(record["returned_ids"], ensure_ascii=False),
                top_s,
                record["payload_bytes"],
                canary,
                json.dumps(meta_dict, ensure_ascii=False),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    if write_jsonl:
        _append_jsonl(record, _jsonl_path(jsonl_path))

    return record


@contextlib.contextmanager
def trace_span(
    *,
    system: str,
    operation: str,
    query: str = "",
    session_id: str | None = None,
    client: str = "unknown",
    backend: str | None = None,
    db_path: str | Path | None = None,
    jsonl_path: str | Path | None = None,
    write_jsonl: bool = True,
) -> Iterator[dict[str, Any]]:
    """Measure latency and capture status/errors for a live memory call without breaking it."""
    state: dict[str, Any] = {
        "status": "ok",
        "degraded_reason": None,
        "backend": backend,
        "candidate_count": 0,
        "returned_ids": [],
        "returned_count": None,
        "top_score": None,
        "payload_bytes": 0,
        "metadata": {},
    }
    t0 = time.perf_counter()
    try:
        yield state
    except TimeoutError as exc:
        state["status"] = "timeout"
        state["degraded_reason"] = f"TimeoutError: {exc}"
        raise
    except Exception as exc:
        state["status"] = "error"
        state["degraded_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            record_trace(
                system=system,
                operation=operation,
                query=query,
                latency_ms=elapsed_ms,
                status=state["status"],
                session_id=session_id,
                client=client,
                degraded_reason=state["degraded_reason"],
                backend=state["backend"],
                candidate_count=state["candidate_count"],
                returned_ids=state["returned_ids"],
                returned_count=state["returned_count"],
                top_score=state["top_score"],
                payload_bytes=state["payload_bytes"],
                metadata=state["metadata"],
                db_path=db_path,
                jsonl_path=jsonl_path,
                write_jsonl=write_jsonl,
            )
        except Exception as exc:
            logger.warning("memory trace persistence failed: %s", exc)


def summarize_traces(
    *,
    db_path: str | Path | None = None,
    window_hours: float | None = 24.0,
    exclude_canary: bool = True,
) -> dict[str, Any]:
    """Read-only aggregation of memory_traces latency, error rates, and coverage."""
    p = _db_path(db_path)
    if not p.exists():
        return {"present": False, "reason": f"db missing: {p}"}
    conn = _connect(p, read_only=True)
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_traces'"
        ).fetchone()
        if not has_tbl:
            return {"present": False, "reason": "memory_traces table not initialized"}

        cutoff = (
            (datetime.now(timezone.utc) - timedelta(hours=float(window_hours))).isoformat()
            if window_hours is not None
            else None
        )
        rows = conn.execute(
            """
            SELECT system, operation, session_id, status, latency_ms, returned_count, payload_bytes
            FROM memory_traces
            WHERE (? = 0 OR is_canary = 0)
              AND (? IS NULL OR ts >= ?)
            """,
            (1 if exclude_canary else 0, cutoff, cutoff),
        ).fetchall()
        total = len(rows)
        if total == 0:
            return {
                "present": True,
                "window_hours": window_hours,
                "exclude_canary": exclude_canary,
                "total_traces": 0,
                "by_system": {},
            }

        by_sys: dict[str, dict[str, Any]] = {}
        unknown_sessions = 0
        all_lats: list[float] = []
        status_counts: dict[str, int] = {}
        for r in rows:
            sys_name = str(r["system"])
            st = str(r["status"])
            lat = float(r["latency_ms"])
            all_lats.append(lat)
            status_counts[st] = status_counts.get(st, 0) + 1
            if str(r["session_id"]).lower() in ("", "unknown", "none"):
                unknown_sessions += 1
            bucket = by_sys.setdefault(
                sys_name,
                {"count": 0, "latencies": [], "statuses": {}, "nonempty": 0, "payload_bytes": []},
            )
            bucket["count"] += 1
            bucket["latencies"].append(lat)
            bucket["statuses"][st] = bucket["statuses"].get(st, 0) + 1
            if int(r["returned_count"]) > 0:
                bucket["nonempty"] += 1
            bucket["payload_bytes"].append(int(r["payload_bytes"]))

        sys_summary: dict[str, Any] = {}
        for sname, b in sorted(by_sys.items()):
            cnt = b["count"]
            bad = b["statuses"].get("error", 0) + b["statuses"].get("timeout", 0)
            deg = b["statuses"].get("degraded", 0)
            sys_summary[sname] = {
                "count": cnt,
                "nonempty_rate": round(b["nonempty"] / cnt, 4),
                "error_or_timeout_rate": round(bad / cnt, 4),
                "degraded_rate": round(deg / cnt, 4),
                "statuses": b["statuses"],
                "latency_ms": latency_percentiles(b["latencies"]),
                "avg_payload_bytes": round(sum(b["payload_bytes"]) / cnt, 1),
            }

        return {
            "present": True,
            "window_hours": window_hours,
            "exclude_canary": exclude_canary,
            "total_traces": total,
            "unknown_session_rate": round(unknown_sessions / total, 4),
            "statuses": status_counts,
            "latency_ms": latency_percentiles(all_lats),
            "by_system": sys_summary,
        }
    finally:
        conn.close()


def tail_traces(limit: int = 10, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    p = _db_path(db_path)
    if not p.exists():
        return []
    conn = _connect(p, read_only=True)
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_traces'"
        ).fetchone()
        if not has_tbl:
            return []
        rows = conn.execute(
            "SELECT * FROM memory_traces ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def selftest(db_path: str | Path | None = None, jsonl_path: str | Path | None = None) -> bool:
    """Verify schema, redaction, write, read, summarize, then delete synthetic trace."""
    init_schema(db_path)
    tid = f"selftest-{uuid.uuid4()}"
    synthetic_query = "password" + "=" + "unitTestSample987 how fast is recall"
    rec = record_trace(
        system="enhanced_memory_hybrid",
        operation="recall",
        query=synthetic_query,
        latency_ms=14.25,
        status="ok",
        session_id="__trace_selftest__",
        client="eval",
        backend="local",
        candidate_count=10,
        returned_ids=[1, 2],
        top_score=0.87,
        payload_bytes=512,
        trace_id=tid,
        db_path=db_path,
        jsonl_path=jsonl_path,
        write_jsonl=False,
    )
    assert "unitTestSample987" not in rec["query_preview"], "secret was not scrubbed"
    assert "[REDACTED_SECRET]" in rec["query_preview"]
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT status, latency_ms FROM memory_traces WHERE trace_id=?", (tid,)).fetchone()
        assert row is not None and row["status"] == "ok" and abs(float(row["latency_ms"]) - 14.25) < 1e-6
    finally:
        conn.execute("DELETE FROM memory_traces WHERE trace_id=?", (tid,))
        conn.commit()
        conn.close()
    print(f"SELFTEST: trace_id={tid} scrub=ok write=ok read=ok cleanup=ok")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None, help="Override SQLite DB path")
    ap.add_argument("--init", action="store_true", help="Initialize memory_traces schema")
    ap.add_argument("--selftest", action="store_true", help="Run write/scrub/read/cleanup selftest")
    ap.add_argument("--summary", action="store_true", help="Print JSON summary of traces")
    ap.add_argument("--hours", type=float, default=24.0, help="Lookback window in hours (default 24)")
    ap.add_argument("--include-canary", action="store_true", help="Include canary probes in summary")
    ap.add_argument("--tail", type=int, default=0, help="Print last N trace rows")
    args = ap.parse_args()
    if args.init:
        init_schema(args.db)
        print("memory_traces schema ready")
    if args.selftest:
        if not selftest(args.db):
            return 1
    if args.summary:
        print(json.dumps(summarize_traces(db_path=args.db, window_hours=args.hours, exclude_canary=not args.include_canary), indent=2))
    if args.tail > 0:
        print(json.dumps(tail_traces(args.tail, db_path=args.db), indent=2))
    if not (args.init or args.selftest or args.summary or args.tail > 0):
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
