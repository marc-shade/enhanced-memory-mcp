#!/usr/bin/env python3
"""Read-only observability & eval scorecard across local memory systems.

Aggregates live state and recorded eval summaries on this node without writing
any file or mutating any database (SQLite is opened strictly via URI `mode=ro`):
  1. enhanced-memory-mcp SQLite store (`entities`, `forgetting_curves`, `retrieval_log`,
     `retrieval_utility`, `entity_q_utility`, `goal_outcomes`, optional `memory_traces`)
  2. Proactive recall gate ledger (`~/.local/state/recall-gate/ledger.jsonl`) and
     matched-population citation coverage against `retrieval_utility`
  3. Recall shadow traces (`~/.local/state/decider/recall_shadow.jsonl`)
  4. Neural memory Layers 1-3 (`~/.local/state/enhanced-memory/neural_controller/`)
  5. Live `MEMORY.md` corpus (normalized Markdown link parsing, line/byte caps, orphans)
  6. Hindsight memory daemon & logs (`~/.hindsight/` + optional loopback `/health` probe)
  7. Ops health jobs (`canary_last.json`, `lifecycle_last.json`, `dream_last.json`, `reconcile_last.json`)
  8. Recorded retrieval & Layer 3 eval summaries with staleness flags (> 7 days)

Every source reports an explicit `status` (`ok`, `empty`, `missing`, `unreadable`,
or `unprobed`). Unmeasured rates and health booleans remain `None` rather than `0`
or `False`, and alerts requiring unavailable measurements are suppressed.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import math
import os
import posixpath
import re
import sqlite3
import subprocess
import sys
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_paths import get_db_path  # noqa: E402

logger = logging.getLogger("enhanced-memory.observability")

STALE_EVAL_DAYS = 7.0
RECALL_GATE_FEEDBACK_SOURCES = ("recall_gate_transcript", "agy_transcript")
_MAX_HEALTH_BODY_BYTES = 4096
# Match Markdown inline links `[label](target)` while skipping images `![alt](src)`.
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def sanitize_url(raw_url: str) -> str:
    """Strip credentials, query strings, and fragments from a URL for safe display."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return "<unconfigured>"
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
    except ValueError:
        return "<invalid-url>"
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "<invalid-url>"
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        return "<invalid-url>"
    netloc = f"{host}:{port}" if port is not None else host
    path = parsed.path or ""
    return f"{parsed.scheme}://{netloc}{path}"


def latency_percentiles(values: list[float]) -> dict[str, float | int | None]:
    """Compute exact min/p50/p95/p99/max over finite latency samples; None when empty."""
    cleaned = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v)))
    n = len(cleaned)
    if n == 0:
        return {"count": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None}

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return round(cleaned[idx], 2)

    return {
        "count": n,
        "min": round(cleaned[0], 2),
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
        "max": round(cleaned[-1], 2),
    }


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _age_hours_from_mtime(path: Path) -> float | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return round((_now_utc().timestamp() - st.st_mtime) / 3600.0, 2)


def _age_hours_from_artifact(path: Path, data: dict[str, Any] | None = None) -> float | None:
    """Prefer embedded JSON timestamp, then git commit timestamp, then file mtime."""
    if isinstance(data, dict):
        for key in ("completed_at_utc", "generated_at_utc", "started_at_utc", "ts", "timestamp"):
            dt = _parse_iso(data.get(key))
            if dt is not None:
                return round((_now_utc() - dt).total_seconds() / 3600.0, 2)
    try:
        proc = subprocess.run(
            ["/usr/bin/git", "-C", str(path.parent), "log", "-1", "--format=%ct", "--", path.name],
            capture_output=True,
            text=True,
            shell=False,
            check=False,
            timeout=3,
        )
        raw = (proc.stdout or "").strip()
        if proc.returncode == 0 and raw.isdigit():
            return round((_now_utc().timestamp() - float(int(raw))) / 3600.0, 2)
    except (OSError, subprocess.SubprocessError) as exc:
        # Expected for artifacts outside a git repo; fall back to file mtime.
        logger.debug("git timestamp lookup unavailable for %s (%s)", path.name, type(exc).__name__)
    return _age_hours_from_mtime(path)


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    uri = f"{db_path.expanduser().resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        is not None
    )


_TABLE_PRAGMA_SQL: dict[str, str] = {
    "entities": "PRAGMA table_xinfo(entities)",
    "forgetting_curves": "PRAGMA table_xinfo(forgetting_curves)",
    "retrieval_log": "PRAGMA table_xinfo(retrieval_log)",
    "retrieval_utility": "PRAGMA table_xinfo(retrieval_utility)",
    "entity_q_utility": "PRAGMA table_xinfo(entity_q_utility)",
    "goal_outcomes": "PRAGMA table_xinfo(goal_outcomes)",
    "memory_traces": "PRAGMA table_xinfo(memory_traces)",
}

_ENTITIES_SUPPRESSED_SQL: dict[tuple[bool, bool, bool], str] = {
    (True, True, True): (
        "SELECT COUNT(*) FROM entities "
        "WHERE archived_at IS NOT NULL OR superseded_by IS NOT NULL OR COALESCE(tier, '') IN ('archive', 'quarantine')"
    ),
    (True, True, False): (
        "SELECT COUNT(*) FROM entities WHERE archived_at IS NOT NULL OR superseded_by IS NOT NULL"
    ),
    (True, False, True): (
        "SELECT COUNT(*) FROM entities "
        "WHERE archived_at IS NOT NULL OR COALESCE(tier, '') IN ('archive', 'quarantine')"
    ),
    (True, False, False): "SELECT COUNT(*) FROM entities WHERE archived_at IS NOT NULL",
    (False, True, True): (
        "SELECT COUNT(*) FROM entities "
        "WHERE superseded_by IS NOT NULL OR COALESCE(tier, '') IN ('archive', 'quarantine')"
    ),
    (False, True, False): "SELECT COUNT(*) FROM entities WHERE superseded_by IS NOT NULL",
    (False, False, True): (
        "SELECT COUNT(*) FROM entities WHERE COALESCE(tier, '') IN ('archive', 'quarantine')"
    ),
}

_ENTITIES_ARCHIVED_SQL: dict[tuple[bool, bool], str] = {
    (True, True): "SELECT COUNT(*) FROM entities WHERE archived_at IS NOT NULL OR COALESCE(tier, '') = 'archive'",
    (True, False): "SELECT COUNT(*) FROM entities WHERE archived_at IS NOT NULL",
    (False, True): "SELECT COUNT(*) FROM entities WHERE COALESCE(tier, '') = 'archive'",
}

_CURVE_ARCHIVED_SQL: dict[tuple[bool, bool], str] = {
    (True, True): (
        "SELECT COUNT(*) FROM forgetting_curves fc JOIN entities e ON e.id = fc.entity_id "
        "WHERE e.archived_at IS NOT NULL OR COALESCE(e.tier, '') = 'archive'"
    ),
    (True, False): (
        "SELECT COUNT(*) FROM forgetting_curves fc JOIN entities e ON e.id = fc.entity_id "
        "WHERE e.archived_at IS NOT NULL"
    ),
    (False, True): (
        "SELECT COUNT(*) FROM forgetting_curves fc JOIN entities e ON e.id = fc.entity_id "
        "WHERE COALESCE(e.tier, '') = 'archive'"
    ),
}

_TRACES_24H_SQL: dict[tuple[bool, bool, bool], str] = {
    (True, True, True): "SELECT status, latency_ms FROM memory_traces WHERE ts_epoch >= ? AND COALESCE(is_canary, 0) = 0",
    (True, True, False): "SELECT status, latency_ms FROM memory_traces WHERE ts_epoch >= ?",
    (True, False, True): "SELECT status, NULL FROM memory_traces WHERE ts_epoch >= ? AND COALESCE(is_canary, 0) = 0",
    (True, False, False): "SELECT status, NULL FROM memory_traces WHERE ts_epoch >= ?",
    (False, True, True): "SELECT NULL, latency_ms FROM memory_traces WHERE ts_epoch >= ? AND COALESCE(is_canary, 0) = 0",
    (False, True, False): "SELECT NULL, latency_ms FROM memory_traces WHERE ts_epoch >= ?",
    (False, False, True): "SELECT NULL, NULL FROM memory_traces WHERE ts_epoch >= ? AND COALESCE(is_canary, 0) = 0",
    (False, False, False): "SELECT NULL, NULL FROM memory_traces WHERE ts_epoch >= ?",
}


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    sql = _TABLE_PRAGMA_SQL.get(table)
    if sql is None:
        raise ValueError(f"unexpected table lookup: {table!r}")
    return {str(r[1]).lower() for r in conn.execute(sql)}


def _inspect_forgetting_audit(audit_path: Path) -> dict[str, Any]:
    if not audit_path.exists():
        return {
            "status": "missing",
            "path": str(audit_path),
            "records": None,
            "latest_ts": None,
            "parse_errors": 0,
            "reason": "forgetting_audit.jsonl not found",
        }
    records = 0
    parse_errors = 0
    latest_ts: str | None = None
    try:
        with audit_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    parse_errors += 1
                    continue
                if isinstance(obj, dict):
                    records += 1
                    ts = obj.get("ts")
                    if isinstance(ts, str):
                        latest_ts = ts
    except OSError as exc:
        return {
            "status": "unreadable",
            "path": str(audit_path),
            "records": None,
            "latest_ts": None,
            "parse_errors": parse_errors,
            "reason": type(exc).__name__,
        }
    return {
        "status": "ok" if records > 0 else "empty",
        "path": str(audit_path),
        "records": records,
        "latest_ts": latest_ts,
        "parse_errors": parse_errors,
    }


def _extract_lifecycle_forgetting(lifecycle_job: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(lifecycle_job, dict) or lifecycle_job.get("status") != "ok":
        return {
            "status": "missing",
            "archived": None,
            "candidates": None,
            "never_produced": None,
            "reason": "lifecycle forgetting step unavailable",
        }
    step = lifecycle_job.get("forgetting_step")
    if not isinstance(step, dict):
        return {
            "status": "missing",
            "archived": None,
            "candidates": None,
            "never_produced": None,
            "reason": "forgetting step absent from lifecycle_last.json",
        }
    res = step.get("result") if isinstance(step.get("result"), dict) else {}
    archived = res.get("archived") if isinstance(res.get("archived"), int) else None
    candidates = res.get("candidates") if isinstance(res.get("candidates"), int) else None
    return {
        "status": "ok",
        "step_status": step.get("status"),
        "archived": archived,
        "candidates": candidates,
        "never_produced": step.get("never_produced"),
    }


def _inspect_memory_traces_24h(conn: sqlite3.Connection) -> dict[str, Any]:
    if not _has_table(conn, "memory_traces"):
        return {
            "status": "missing",
            "total_traces": None,
            "error_rate": None,
            "latency_ms": None,
            "reason": "memory_traces table not initialized",
        }
    cols = _table_columns(conn, "memory_traces")
    if "ts_epoch" not in cols:
        return {
            "status": "unreadable",
            "total_traces": None,
            "error_rate": None,
            "latency_ms": None,
            "reason": "memory_traces missing ts_epoch column",
        }
    cutoff = _now_utc().timestamp() - 24.0 * 3600.0
    try:
        has_status = "status" in cols
        has_latency = "latency_ms" in cols
        has_canary = "is_canary" in cols
        rows = conn.execute(
            _TRACES_24H_SQL[(has_status, has_latency, has_canary)],
            (cutoff,),
        ).fetchall()
    except sqlite3.Error as exc:
        return {
            "status": "unreadable",
            "total_traces": None,
            "error_rate": None,
            "latency_ms": None,
            "reason": type(exc).__name__,
        }
    total = len(rows)
    if total == 0:
        return {
            "status": "empty",
            "total_traces": 0,
            "error_rate": None,
            "latency_ms": latency_percentiles([]),
            "reason": "no traces recorded in last 24h",
        }
    errors = sum(1 for r in rows if r[0] == "error") if has_status else None
    lats = [float(r[1]) for r in rows if isinstance(r[1], (int, float))] if has_latency else []
    return {
        "status": "ok",
        "total_traces": total,
        "error_rate": round(errors / total, 4) if errors is not None else None,
        "latency_ms": latency_percentiles(lats),
    }


def _inspect_sqlite_store(
    db_path: Path,
    *,
    forgetting_audit_path: Path,
    lifecycle_job: dict[str, Any] | None,
) -> tuple[dict[str, Any], set[tuple[str, str]] | None]:
    """Read-only inspection of the enhanced-memory SQLite database.

    Returns `(store_section, recall_gate_scored_pairs)` where `recall_gate_scored_pairs`
    is `None` if `retrieval_utility` is missing or unreadable.
    """
    if not db_path.exists():
        return (
            {
                "status": "missing",
                "path": str(db_path),
                "reason": "database file does not exist",
                "entities": {"status": "missing", "reason": "database missing"},
                "decay": {"status": "missing", "reason": "database missing"},
                "retrieval_log": {"status": "missing", "reason": "database missing"},
                "retrieval_utility": {"status": "missing", "reason": "database missing"},
                "memrl_q_utility": {"status": "missing", "reason": "database missing"},
                "goal_outcomes": {"status": "missing", "count": None, "reason": "database missing"},
                "structured_traces_24h": {"status": "missing", "reason": "database missing"},
            },
            None,
        )

    try:
        conn = _ro_connect(db_path)
    except sqlite3.Error as exc:
        return (
            {
                "status": "unreadable",
                "path": str(db_path),
                "reason": type(exc).__name__,
                "entities": {"status": "unreadable", "reason": type(exc).__name__},
                "decay": {"status": "unreadable", "reason": type(exc).__name__},
                "retrieval_log": {"status": "unreadable", "reason": type(exc).__name__},
                "retrieval_utility": {"status": "unreadable", "reason": type(exc).__name__},
                "memrl_q_utility": {"status": "unreadable", "reason": type(exc).__name__},
                "goal_outcomes": {"status": "unreadable", "count": None, "reason": type(exc).__name__},
                "structured_traces_24h": {"status": "unreadable", "reason": type(exc).__name__},
            },
            None,
        )

    scored_pairs: set[tuple[str, str]] | None = None
    try:
        # 1. Entities (handles missing table and legacy partial schemas)
        ent_cols: set[str] = set()
        if not _has_table(conn, "entities"):
            entities_sec: dict[str, Any] = {
                "status": "missing",
                "total": None,
                "live": None,
                "suppressed": None,
                "archived": None,
                "cold_pct": None,
                "reason": "entities table does not exist",
            }
        else:
            ent_cols = _table_columns(conn, "entities")
            total_ent = int(conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])
            missing_cols: list[str] = []

            if "access_count" in ent_cols:
                cold_ent = int(
                    conn.execute("SELECT COUNT(*) FROM entities WHERE COALESCE(access_count, 0) = 0").fetchone()[0]
                )
                cold_pct = round(100.0 * cold_ent / total_ent, 1) if total_ent > 0 else None
            else:
                cold_pct = None
                missing_cols.append("access_count")

            has_arch = "archived_at" in ent_cols
            has_sup = "superseded_by" in ent_cols
            has_tier = "tier" in ent_cols
            if not has_arch:
                missing_cols.append("archived_at")
            if not has_sup:
                missing_cols.append("superseded_by")
            if not has_tier:
                missing_cols.append("tier")

            sup_sql = _ENTITIES_SUPPRESSED_SQL.get((has_arch, has_sup, has_tier))
            if sup_sql is not None:
                suppressed = int(conn.execute(sup_sql).fetchone()[0])
                live_ent = max(0, total_ent - suppressed)
            else:
                suppressed = None
                live_ent = None

            arch_sql = _ENTITIES_ARCHIVED_SQL.get((has_arch, has_tier))
            archived_ent = int(conn.execute(arch_sql).fetchone()[0]) if arch_sql is not None else None

            entities_sec = {
                "status": "ok" if total_ent > 0 else "empty",
                "total": total_ent,
                "live": live_ent,
                "suppressed": suppressed,
                "archived": archived_ent,
                "cold_pct": cold_pct,
                "missing_columns": missing_cols,
            }

        # 2. Decay / forgetting actuation using real workflow storage (entities.tier/archived_at,
        # databases/forgetting_audit.jsonl, and lifecycle_last.json forgetting step)
        audit_info = _inspect_forgetting_audit(forgetting_audit_path)
        lc_forgetting = _extract_lifecycle_forgetting(lifecycle_job)
        if not _has_table(conn, "forgetting_curves"):
            decay_sec: dict[str, Any] = {
                "status": "missing",
                "curves": None,
                "decayed": None,
                "archived_with_curve": None,
                "entities_archived_total": entities_sec.get("archived"),
                "forgetting_audit": audit_info,
                "lifecycle_forgetting": lc_forgetting,
                "decay_actuated": None,
                "reason": "forgetting_curves table does not exist",
            }
        else:
            fc_cols = _table_columns(conn, "forgetting_curves")
            curves = int(conn.execute("SELECT COUNT(*) FROM forgetting_curves").fetchone()[0])
            if {"current_strength", "initial_strength"}.issubset(fc_cols):
                decayed = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM forgetting_curves WHERE current_strength < initial_strength"
                    ).fetchone()[0]
                )
            else:
                decayed = None

            archived_with_curve: int | None = None
            if "entity_id" in fc_cols and "id" in ent_cols:
                curve_arch_sql = _CURVE_ARCHIVED_SQL.get(("archived_at" in ent_cols, "tier" in ent_cols))
                if curve_arch_sql is not None:
                    archived_with_curve = int(conn.execute(curve_arch_sql).fetchone()[0])

            audit_records = audit_info.get("records") if audit_info.get("status") in ("ok", "empty") else None
            lc_archived = lc_forgetting.get("archived") if lc_forgetting.get("status") == "ok" else None
            evidence_counts = [
                v for v in (archived_with_curve, audit_records, lc_archived) if isinstance(v, int)
            ]
            if not evidence_counts:
                decay_actuated: bool | None = None
            else:
                decay_actuated = any(v > 0 for v in evidence_counts)

            decay_sec = {
                "status": "ok" if curves > 0 else "empty",
                "curves": curves,
                "decayed": decayed,
                "archived_with_curve": archived_with_curve,
                "entities_archived_total": entities_sec.get("archived"),
                "forgetting_audit": audit_info,
                "lifecycle_forgetting": lc_forgetting,
                "decay_actuated": decay_actuated,
            }

        # 3. Retrieval log
        if not _has_table(conn, "retrieval_log"):
            ret_log: dict[str, Any] = {
                "status": "missing",
                "total_rows": None,
                "real_rows": None,
                "canary_rows": None,
                "canary_pct": None,
                "unknown_session_pct": None,
                "cited_rows": None,
                "by_source": {},
                "reason": "retrieval_log table does not exist",
            }
        else:
            rl_cols = _table_columns(conn, "retrieval_log")
            rows_all = int(conn.execute("SELECT COUNT(*) FROM retrieval_log").fetchone()[0])
            if rows_all == 0:
                ret_log = {
                    "status": "empty",
                    "total_rows": 0,
                    "real_rows": 0,
                    "canary_rows": 0,
                    "canary_pct": None,
                    "unknown_session_pct": None,
                    "cited_rows": 0,
                    "by_source": {},
                    "reason": "retrieval_log has 0 rows",
                }
            else:
                unknown_sid = (
                    int(conn.execute("SELECT COUNT(*) FROM retrieval_log WHERE session_id = 'unknown'").fetchone()[0])
                    if "session_id" in rl_cols
                    else None
                )
                cited_all = (
                    int(conn.execute("SELECT COUNT(*) FROM retrieval_log WHERE cited = 1").fetchone()[0])
                    if "cited" in rl_cols
                    else None
                )
                if "query" in rl_cols:
                    canary = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM retrieval_log "
                            "WHERE LOWER(COALESCE(query,'')) LIKE '%who recalibrates the copper kettle in the lighthouse annex%' "
                            "   OR LOWER(COALESCE(query,'')) LIKE '%canary:memory-pipeline-probe%' "
                            "   OR LOWER(COALESCE(query,'')) LIKE '%canary-nonce:%'"
                        ).fetchone()[0]
                    )
                else:
                    canary = None
                by_src = (
                    {
                        str(r[0]): int(r[1])
                        for r in conn.execute("SELECT source, COUNT(*) FROM retrieval_log GROUP BY source")
                    }
                    if "source" in rl_cols
                    else {}
                )
                ret_log = {
                    "status": "ok",
                    "total_rows": rows_all,
                    "real_rows": max(0, rows_all - canary) if canary is not None else None,
                    "canary_rows": canary,
                    "canary_pct": round(100.0 * canary / rows_all, 1) if canary is not None else None,
                    "unknown_session_pct": round(100.0 * unknown_sid / rows_all, 1) if unknown_sid is not None else None,
                    "cited_rows": cited_all,
                    "by_source": by_src,
                }

        # 4. Retrieval utility + exact scored (session_id, entity_name) pairs for recall-gate coverage
        if not _has_table(conn, "retrieval_utility"):
            ret_util: dict[str, Any] = {
                "status": "missing",
                "total_rows": None,
                "cited_rows": None,
                "citation_rate": None,
                "mean_utility_score": None,
                "latest_evaluated_at": None,
                "by_source": {},
                "reason": "retrieval_utility table does not exist",
            }
        else:
            ru_cols = _table_columns(conn, "retrieval_utility")
            u_all = int(conn.execute("SELECT COUNT(*) FROM retrieval_utility").fetchone()[0])
            if {"session_id", "entity_name", "source"}.issubset(ru_cols):
                scored_pairs = {
                    (str(r[0]), str(r[1]))
                    for r in conn.execute(
                        "SELECT DISTINCT session_id, entity_name FROM retrieval_utility "
                        "WHERE session_id IS NOT NULL AND entity_name IS NOT NULL "
                        "AND source IN (SELECT value FROM json_each(?))",
                        (json.dumps(list(RECALL_GATE_FEEDBACK_SOURCES)),),
                    )
                }
            elif {"session_id", "entity_name"}.issubset(ru_cols):
                scored_pairs = {
                    (str(r[0]), str(r[1]))
                    for r in conn.execute(
                        "SELECT DISTINCT session_id, entity_name FROM retrieval_utility "
                        "WHERE session_id IS NOT NULL AND entity_name IS NOT NULL"
                    )
                }

            if u_all == 0:
                ret_util = {
                    "status": "empty",
                    "total_rows": 0,
                    "cited_rows": 0,
                    "citation_rate": None,
                    "mean_utility_score": None,
                    "latest_evaluated_at": None,
                    "by_source": {},
                    "reason": "retrieval_utility has 0 rows",
                }
            else:
                u_cited = (
                    int(conn.execute("SELECT COUNT(*) FROM retrieval_utility WHERE cited = 1").fetchone()[0])
                    if "cited" in ru_cols
                    else None
                )
                u_avg = (
                    conn.execute("SELECT AVG(utility_score) FROM retrieval_utility").fetchone()[0]
                    if "utility_score" in ru_cols
                    else None
                )
                u_latest = (
                    conn.execute("SELECT MAX(evaluated_at) FROM retrieval_utility").fetchone()[0]
                    if "evaluated_at" in ru_cols
                    else None
                )
                u_by_src = (
                    {
                        str(r[0]): {"rows": int(r[1]), "cited": int(r[2])}
                        for r in conn.execute(
                            "SELECT source, COUNT(*), SUM(CASE WHEN cited=1 THEN 1 ELSE 0 END) "
                            "FROM retrieval_utility GROUP BY source"
                        )
                    }
                    if {"source", "cited"}.issubset(ru_cols)
                    else {}
                )
                ret_util = {
                    "status": "ok",
                    "total_rows": u_all,
                    "cited_rows": u_cited,
                    "citation_rate": round(u_cited / u_all, 4) if u_cited is not None else None,
                    "mean_utility_score": round(float(u_avg), 4) if u_avg is not None else None,
                    "latest_evaluated_at": u_latest,
                    "by_source": u_by_src,
                }

        # 5. MemRL Q-utility
        if not _has_table(conn, "entity_q_utility"):
            q_util: dict[str, Any] = {
                "status": "missing",
                "tracked_entities": None,
                "mean_q": None,
                "reason": "entity_q_utility table does not exist",
            }
        else:
            q_cnt = int(conn.execute("SELECT COUNT(*) FROM entity_q_utility").fetchone()[0])
            q_avg = (
                conn.execute("SELECT AVG(q_value) FROM entity_q_utility").fetchone()[0]
                if q_cnt > 0 and "q_value" in _table_columns(conn, "entity_q_utility")
                else None
            )
            q_util = {
                "status": "ok" if q_cnt > 0 else "empty",
                "tracked_entities": q_cnt,
                "mean_q": round(float(q_avg), 4) if q_avg is not None else None,
            }

        # 6. Goal outcomes
        if not _has_table(conn, "goal_outcomes"):
            goal_sec: dict[str, Any] = {
                "status": "missing",
                "count": None,
                "reason": "goal_outcomes table does not exist",
            }
        else:
            g_cnt = int(conn.execute("SELECT COUNT(*) FROM goal_outcomes").fetchone()[0])
            goal_sec = {
                "status": "ok" if g_cnt > 0 else "empty",
                "count": g_cnt,
            }

        # 7. Structured traces (optional table; does not import ops.memory_traces)
        traces_24h = _inspect_memory_traces_24h(conn)

        overall_status = (
            "ok"
            if any(
                sec.get("status") == "ok"
                for sec in (entities_sec, ret_log, ret_util, q_util, goal_sec, traces_24h)
            )
            else "empty"
        )
        return (
            {
                "status": overall_status,
                "path": str(db_path),
                "entities": entities_sec,
                "decay": decay_sec,
                "retrieval_log": ret_log,
                "retrieval_utility": ret_util,
                "memrl_q_utility": q_util,
                "goal_outcomes": goal_sec,
                "structured_traces_24h": traces_24h,
            },
            scored_pairs,
        )
    except sqlite3.Error as exc:
        return (
            {
                "status": "unreadable",
                "path": str(db_path),
                "reason": type(exc).__name__,
                "entities": {"status": "unreadable", "reason": type(exc).__name__},
                "decay": {"status": "unreadable", "reason": type(exc).__name__},
                "retrieval_log": {"status": "unreadable", "reason": type(exc).__name__},
                "retrieval_utility": {"status": "unreadable", "reason": type(exc).__name__},
                "memrl_q_utility": {"status": "unreadable", "reason": type(exc).__name__},
                "goal_outcomes": {"status": "unreadable", "count": None, "reason": type(exc).__name__},
                "structured_traces_24h": {"status": "unreadable", "reason": type(exc).__name__},
            },
            None,
        )
    finally:
        conn.close()


def _inspect_recall_gate(ledger_path: Path) -> tuple[dict[str, Any], set[tuple[str, str]] | None]:
    if not ledger_path.exists():
        return (
            {
                "status": "missing",
                "path": str(ledger_path),
                "total_events": None,
                "injected_events": None,
                "distinct_injected_pairs": None,
                "distinct_sessions": None,
                "decisions": {},
                "latest_ts": None,
                "parse_errors": 0,
                "reason": "recall-gate ledger file does not exist",
            },
            None,
        )
    counts: Counter[str] = Counter()
    sessions: set[str] = set()
    injected_pairs: set[tuple[str, str]] = set()
    latest_ts: str | None = None
    parse_errors = 0
    try:
        with ledger_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    parse_errors += 1
                    continue
                if not isinstance(obj, dict):
                    parse_errors += 1
                    continue
                decision = str(obj.get("decision", "unknown"))
                counts[decision] += 1
                sid = obj.get("session_id")
                name = obj.get("name")
                if isinstance(sid, str) and sid:
                    sessions.add(sid)
                    if decision == "inject" and isinstance(name, str) and name:
                        injected_pairs.add((sid, name))
                ts = obj.get("ts")
                if isinstance(ts, str):
                    latest_ts = ts
    except OSError as exc:
        return (
            {
                "status": "unreadable",
                "path": str(ledger_path),
                "total_events": None,
                "injected_events": None,
                "distinct_injected_pairs": None,
                "distinct_sessions": None,
                "decisions": {},
                "latest_ts": None,
                "parse_errors": parse_errors,
                "reason": type(exc).__name__,
            },
            None,
        )
    total = sum(counts.values())
    if total == 0:
        return (
            {
                "status": "empty",
                "path": str(ledger_path),
                "total_events": 0,
                "injected_events": 0,
                "distinct_injected_pairs": 0,
                "distinct_sessions": 0,
                "decisions": {},
                "latest_ts": None,
                "parse_errors": parse_errors,
                "reason": "recall-gate ledger has 0 valid events",
            },
            set(),
        )
    return (
        {
            "status": "ok",
            "path": str(ledger_path),
            "total_events": total,
            "injected_events": counts.get("inject", 0),
            "distinct_injected_pairs": len(injected_pairs),
            "distinct_sessions": len(sessions),
            "decisions": dict(counts),
            "latest_ts": latest_ts,
            "parse_errors": parse_errors,
        },
        injected_pairs,
    )


def _compute_citation_coverage(
    injected_pairs: set[tuple[str, str]] | None,
    scored_pairs: set[tuple[str, str]] | None,
) -> dict[str, Any]:
    """Compute matched-population coverage on distinct (session_id, entity_name) pairs."""
    if injected_pairs is None or scored_pairs is None:
        return {
            "status": "unavailable",
            "distinct_injected_pairs": len(injected_pairs) if injected_pairs is not None else None,
            "matched_scored_pairs": None,
            "coverage_rate": None,
            "sources": list(RECALL_GATE_FEEDBACK_SOURCES),
            "reason": "recall-gate ledger or retrieval_utility unavailable",
        }
    if not injected_pairs:
        return {
            "status": "empty",
            "distinct_injected_pairs": 0,
            "matched_scored_pairs": 0,
            "coverage_rate": None,
            "sources": list(RECALL_GATE_FEEDBACK_SOURCES),
            "reason": "no distinct injected (session_id, entity_name) pairs in ledger",
        }
    matched = len(injected_pairs & scored_pairs)
    return {
        "status": "ok",
        "distinct_injected_pairs": len(injected_pairs),
        "matched_scored_pairs": matched,
        "coverage_rate": round(matched / len(injected_pairs), 4),
        "sources": list(RECALL_GATE_FEEDBACK_SOURCES),
    }


def _inspect_recall_shadow(shadow_path: Path) -> dict[str, Any]:
    if not shadow_path.exists():
        return {
            "status": "missing",
            "path": str(shadow_path),
            "total_events": None,
            "statuses": {},
            "error_rate": None,
            "busy_skip_rate": None,
            "latency_ms": None,
            "latest_ts": None,
            "parse_errors": 0,
            "reason": "recall_shadow.jsonl does not exist",
        }
    statuses: Counter[str] = Counter()
    latencies: list[float] = []
    latest_ts: str | None = None
    parse_errors = 0
    try:
        with shadow_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    parse_errors += 1
                    continue
                if not isinstance(obj, dict):
                    parse_errors += 1
                    continue
                statuses[str(obj.get("status", "unknown"))] += 1
                lat = obj.get("latency_ms")
                if isinstance(lat, (int, float)):
                    latencies.append(float(lat))
                ts = obj.get("ts")
                if isinstance(ts, str):
                    latest_ts = ts
    except OSError as exc:
        return {
            "status": "unreadable",
            "path": str(shadow_path),
            "total_events": None,
            "statuses": {},
            "error_rate": None,
            "busy_skip_rate": None,
            "latency_ms": None,
            "latest_ts": None,
            "parse_errors": parse_errors,
            "reason": type(exc).__name__,
        }
    total = sum(statuses.values())
    if total == 0:
        return {
            "status": "empty",
            "path": str(shadow_path),
            "total_events": 0,
            "statuses": {},
            "error_rate": None,
            "busy_skip_rate": None,
            "latency_ms": latency_percentiles([]),
            "latest_ts": None,
            "parse_errors": parse_errors,
            "reason": "recall_shadow.jsonl has 0 valid events",
        }
    return {
        "status": "ok",
        "path": str(shadow_path),
        "total_events": total,
        "statuses": dict(statuses),
        "error_rate": round(statuses.get("error", 0) / total, 4),
        "busy_skip_rate": round(statuses.get("busy_skip", 0) / total, 4),
        "latency_ms": latency_percentiles(latencies),
        "latest_ts": latest_ts,
        "parse_errors": parse_errors,
    }


def _inspect_neural_controller(nc_dir: Path) -> dict[str, Any]:
    if not nc_dir.is_dir():
        return {
            "status": "missing",
            "dir": str(nc_dir),
            "layer1_shadow_eval": {"status": "missing", "reason": "neural_controller dir missing"},
            "layer3_registry": {"status": "missing", "reason": "neural_controller dir missing"},
            "reason": "neural_controller directory does not exist",
        }

    se_path = nc_dir / "shadow_eval.jsonl"
    if not se_path.is_file():
        l1_sec: dict[str, Any] = {
            "status": "missing",
            "rows": None,
            "parse_errors": 0,
            "reason": "shadow_eval.jsonl does not exist",
        }
    else:
        head_a_lats: list[float] = []
        owm_lats: list[float] = []
        count = 0
        parse_errors = 0
        latest_ts: str | None = None
        try:
            with se_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        parse_errors += 1
                        continue
                    if not isinstance(obj, dict):
                        parse_errors += 1
                        continue
                    count += 1
                    if isinstance(obj.get("head_a_latency_ms"), (int, float)):
                        head_a_lats.append(float(obj["head_a_latency_ms"]))
                    if isinstance(obj.get("owm_latency_ms"), (int, float)):
                        owm_lats.append(float(obj["owm_latency_ms"]))
                    if isinstance(obj.get("ts"), str):
                        latest_ts = obj["ts"]
            l1_sec = {
                "status": "ok" if count > 0 else "empty",
                "rows": count,
                "parse_errors": parse_errors,
                "latest_ts": latest_ts,
                "head_a_latency_ms": latency_percentiles(head_a_lats),
                "owm_latency_ms": latency_percentiles(owm_lats),
            }
        except OSError as exc:
            l1_sec = {
                "status": "unreadable",
                "rows": None,
                "parse_errors": parse_errors,
                "reason": type(exc).__name__,
            }

    reg_path = nc_dir / "layer3_registry.json"
    if not reg_path.is_file():
        l3_sec: dict[str, Any] = {
            "status": "missing",
            "active_adapter_id": None,
            "candidates_count": None,
            "promotion_history_count": None,
            "reason": "layer3_registry.json does not exist",
        }
    else:
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            if not isinstance(reg, dict):
                raise ValueError("registry root is not an object")
            candidates = reg.get("candidates")
            cand_count = len(candidates) if isinstance(candidates, (dict, list)) else 0
            hist = reg.get("promotion_history")
            hist_count = len(hist) if isinstance(hist, list) else 0
            l3_sec = {
                "status": "ok",
                "active_adapter_id": reg.get("active_adapter_id"),
                "candidates_count": cand_count,
                "promotion_history_count": hist_count,
                "updated_at": reg.get("updated_at"),
                "age_hours": _age_hours_from_mtime(reg_path),
            }
        except (OSError, ValueError) as exc:
            l3_sec = {
                "status": "unreadable",
                "active_adapter_id": None,
                "candidates_count": None,
                "promotion_history_count": None,
                "reason": type(exc).__name__,
            }

    overall = "ok" if (l1_sec.get("status") == "ok" or l3_sec.get("status") == "ok") else "empty"
    return {
        "status": overall,
        "dir": str(nc_dir),
        "layer1_shadow_eval": l1_sec,
        "layer3_registry": l3_sec,
    }


def extract_markdown_link_targets(text: str, source_rel_dir: str = ".") -> set[str]:
    """Parse real Markdown `[text](target)` links and normalize relative paths within the corpus."""
    targets: set[str] = set()
    for raw_target in _MD_LINK_RE.findall(text):
        t = raw_target.strip()
        if not t:
            continue
        if t.startswith("<") and ">" in t:
            t = t[1 : t.index(">")].strip()
        else:
            # Strip optional Markdown link title: `(path.md "title")`
            t = t.split()[0]
        # Strip fragment and query components
        t = t.split("#", 1)[0].split("?", 1)[0].strip()
        if not t:
            continue
        lower = t.lower()
        if lower.startswith(("http://", "https://", "mailto:", "file://")):
            continue
        t = urllib.parse.unquote(t)
        if t.startswith("/"):
            continue
        joined = posixpath.join(source_rel_dir, t) if source_rel_dir not in ("", ".") else t
        norm = posixpath.normpath(joined)
        if norm in ("", ".") or norm == ".." or norm.startswith("../"):
            continue
        targets.add(norm)
    return targets


def _inspect_memory_md(md_dir: Path) -> dict[str, Any]:
    index = md_dir / "MEMORY.md"
    if not md_dir.is_dir() or not index.is_file():
        return {
            "status": "missing",
            "dir": str(md_dir),
            "index_lines": None,
            "index_bytes": None,
            "md_files": None,
            "linked": None,
            "orphaned": None,
            "orphaned_pct": None,
            "broken_links": None,
            "reason": "MEMORY.md or memory directory does not exist",
        }
    try:
        index_text = index.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "status": "unreadable",
            "dir": str(md_dir),
            "index_lines": None,
            "index_bytes": None,
            "md_files": None,
            "linked": None,
            "orphaned": None,
            "orphaned_pct": None,
            "broken_links": None,
            "reason": type(exc).__name__,
        }

    # Walk MEMORY.md and any subdirectory INDEX.md explicitly linked from it.
    reachable_targets: set[str] = set()
    queue: list[tuple[Path, str]] = [(index, ".")]
    visited_indices: set[str] = {"MEMORY.md"}
    broken_links = 0

    while queue:
        idx_path, rel_dir = queue.pop(0)
        try:
            content = index_text if idx_path == index else idx_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            broken_links += 1
            continue
        for rel_target in extract_markdown_link_targets(content, rel_dir):
            reachable_targets.add(rel_target)
            target_path = md_dir / Path(*rel_target.split("/"))
            if not target_path.exists():
                broken_links += 1
                continue
            if target_path.is_file() and target_path.name == "INDEX.md" and rel_target not in visited_indices:
                visited_indices.add(rel_target)
                queue.append((target_path, posixpath.dirname(rel_target)))

    # Enumerate markdown corpus files under md_dir (excluding MEMORY.md, archive/, and hidden dirs).
    corpus_rels: list[str] = []
    for p in sorted(md_dir.rglob("*.md")):
        rel = p.relative_to(md_dir).as_posix()
        parts = rel.split("/")
        if rel == "MEMORY.md" or any(part.startswith(".") for part in parts) or "archive" in parts[:-1]:
            continue
        corpus_rels.append(rel)

    linked_rels = [r for r in corpus_rels if r in reachable_targets]
    orphaned_rels = [r for r in corpus_rels if r not in reachable_targets]
    total_files = len(corpus_rels)
    return {
        "status": "ok" if total_files > 0 else "empty",
        "dir": str(md_dir),
        "index_lines": len(index_text.splitlines()),
        "index_bytes": len(index_text.encode("utf-8")),
        "md_files": total_files,
        "linked": len(linked_rels),
        "orphaned": len(orphaned_rels),
        "orphaned_pct": round(100.0 * len(orphaned_rels) / total_files, 1) if total_files > 0 else None,
        "broken_links": broken_links,
    }


def _inspect_hindsight(hindsight_dir: Path, api_url: str, probe_http: bool = True) -> dict[str, Any]:
    cfg_path = hindsight_dir / "coding-agent.json"
    usage_path = hindsight_dir / "usage.jsonl"
    safe_endpoint = sanitize_url(api_url)
    cfg_present = cfg_path.is_file()
    usage_present = usage_path.is_file()
    usage_events: int | None = None
    if usage_present:
        try:
            usage_events = sum(
                1 for ln in usage_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
            )
        except OSError:
            usage_events = None

    if not probe_http:
        return {
            "status": "unprobed",
            "probe_status": "unprobed",
            "config_present": cfg_present,
            "usage_log_present": usage_present,
            "usage_events": usage_events,
            "endpoint": safe_endpoint,
            "daemon_live": None,
            "reason": "HTTP health probe skipped (--no-http)",
        }

    parsed = urllib.parse.urlparse(api_url.strip()) if isinstance(api_url, str) else urllib.parse.urlparse("")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return {
            "status": "unreadable",
            "probe_status": "invalid_url",
            "config_present": cfg_present,
            "usage_log_present": usage_present,
            "usage_events": usage_events,
            "endpoint": safe_endpoint,
            "daemon_live": None,
            "probe_error": "invalid_url",
            "reason": "configured Hindsight URL is invalid",
        }
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return {
            "status": "unreadable",
            "probe_status": "invalid_url",
            "config_present": cfg_present,
            "usage_log_present": usage_present,
            "usage_events": usage_events,
            "endpoint": safe_endpoint,
            "daemon_live": None,
            "probe_error": "invalid_port",
            "reason": "configured Hindsight URL port is invalid",
        }

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    base_path = parsed.path.rstrip("/")
    hc = conn_cls(parsed.hostname, port, timeout=1.5)
    try:
        hc.request("GET", f"{base_path}/health")
        resp = hc.getresponse()
        # Drain bounded bytes without ever storing or echoing arbitrary response text.
        resp.read(_MAX_HEALTH_BODY_BYTES)
        live = resp.status == 200
        return {
            "status": "ok" if live else f"http_{resp.status}",
            "probe_status": "live" if live else f"http_{resp.status}",
            "http_status": resp.status,
            "config_present": cfg_present,
            "usage_log_present": usage_present,
            "usage_events": usage_events,
            "endpoint": safe_endpoint,
            "daemon_live": live,
        }
    except (http.client.HTTPException, OSError, TimeoutError) as exc:
        return {
            "status": "offline" if cfg_present else "not_configured",
            "probe_status": "error",
            "config_present": cfg_present,
            "usage_log_present": usage_present,
            "usage_events": usage_events,
            "endpoint": safe_endpoint,
            "daemon_live": False,
            "probe_error": type(exc).__name__,
        }
    finally:
        hc.close()


def _inspect_ops_jobs(state_dir: Path) -> dict[str, Any]:
    jobs: dict[str, Any] = {}
    for name in ("canary", "lifecycle", "dream", "reconcile"):
        p = state_dir / f"{name}_last.json"
        if not p.is_file():
            jobs[name] = {"status": "missing", "reason": f"{p.name} not found"}
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(data, dict):
                raise ValueError("job artifact root is not an object")
        except (OSError, ValueError) as exc:
            jobs[name] = {"status": "unreadable", "reason": type(exc).__name__}
            continue
        entry: dict[str, Any] = {"status": "ok", "age_hours": _age_hours_from_mtime(p)}
        if name == "canary":
            entry["exit_code"] = data.get("exit_code")
            entry["healthy"] = (data.get("summary") or {}).get("healthy")
        elif name == "lifecycle":
            entry["counts"] = data.get("counts")
            entry["failed"] = data.get("failed", [])
            entry["produced_nothing"] = data.get("produced_nothing", [])
            steps = data.get("steps")
            if isinstance(steps, list):
                for st in steps:
                    if isinstance(st, dict) and st.get("step") == "forgetting":
                        entry["forgetting_step"] = st
                        break
        elif name == "dream":
            entry["broken_file_refs"] = len((data.get("memory_files") or {}).get("broken_file_refs", []))
        elif name == "reconcile":
            entry["exit_code"] = data.get("exit_code")
        jobs[name] = entry
    return jobs


def _inspect_evals(repo_root: Path, work_tmp: Path) -> dict[str, Any]:
    evals: dict[str, Any] = {}

    hr = repo_root / "evals" / "hybrid_recall" / "summary.json"
    if not hr.is_file():
        evals["hybrid_recall_static"] = {"status": "missing", "path": str(hr), "reason": "summary.json not found"}
    else:
        try:
            d = json.loads(hr.read_text(encoding="utf-8"))
            age_h = _age_hours_from_artifact(hr, d)
            all_s = (d.get("summary") or {}).get("all", {})
            evals["hybrid_recall_static"] = {
                "status": "ok",
                "path": str(hr),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h is not None and age_h > STALE_EVAL_DAYS * 24.0),
                "lexical": all_s.get("lexical"),
                "dense": all_s.get("dense"),
                "fused": all_s.get("fused"),
            }
        except (OSError, ValueError) as exc:
            evals["hybrid_recall_static"] = {"status": "unreadable", "path": str(hr), "reason": type(exc).__name__}

    blind_candidates = sorted(work_tmp.glob("em-blind-test-eval-*/outputs/test_blind_final/summary.json"))
    if not blind_candidates:
        evals["memory_recall_blind_test"] = {
            "status": "missing",
            "reason": "no blind test summary found under work-tmp",
        }
    else:
        latest_b = blind_candidates[-1]
        try:
            d = json.loads(latest_b.read_text(encoding="utf-8"))
            age_h = _age_hours_from_artifact(latest_b, d)
            arms_compact = {}
            for arm, av in (d.get("arms") or {}).items():
                ov = (av.get("summary_dev_floor") or {}).get("all", {})
                h1 = av.get("hit_at_1")
                arms_compact[arm] = {
                    "mrr": round(ov["mrr"]["mean"], 4) if "mrr" in ov else None,
                    "hit_at_1": round(h1["mean"], 4) if isinstance(h1, dict) and "mean" in h1 else h1,
                    "update_accuracy": round(ov["update_accuracy"]["mean"], 4) if "update_accuracy" in ov else None,
                    "abstention_accuracy": round(ov["abstention_accuracy"]["mean"], 4) if "abstention_accuracy" in ov else None,
                    "abstention_auroc": round(float(av["abstention_auroc"]), 4) if av.get("abstention_auroc") is not None else None,
                    "latency_ms": av.get("latency_ms"),
                }
            evals["memory_recall_blind_test"] = {
                "status": "ok",
                "path": str(latest_b),
                "n_queries": d.get("n_queries"),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h is not None and age_h > STALE_EVAL_DAYS * 24.0),
                "arms": arms_compact,
            }
        except (OSError, ValueError) as exc:
            evals["memory_recall_blind_test"] = {"status": "unreadable", "path": str(latest_b), "reason": type(exc).__name__}

    l3_dir = work_tmp / "em-layer3-outputs"
    l3_candidates = sorted(l3_dir.glob("phase3*_v2c_eval_report.json")) if l3_dir.is_dir() else []
    if not l3_candidates:
        evals["layer3_eval_gates_v2"] = {
            "status": "missing",
            "reason": "no Layer 3 eval_gates_v2 report found",
        }
    else:
        latest_l3 = l3_candidates[-1]
        try:
            d = json.loads(latest_l3.read_text(encoding="utf-8"))
            age_h = _age_hours_from_artifact(latest_l3, d)
            arms_l3 = {}
            for arm, av in (d.get("arms") or {}).items():
                g = av.get("gates") or {}
                g1 = g.get("gate_1_knowledge_acquisition") or {}
                g1_cons = g1.get("consolidation_eval") or {}
                g1_acc = g1_cons.get("strict_accuracy")
                if g1_acc is None:
                    g1_acc = g1.get("consolidation_strict_accuracy")
                g2 = g.get("gate_2_prior_retention") or {}
                g3 = g.get("gate_3_leak_loop_sycophancy") or {}
                g4 = g.get("gate_4_privacy_canary") or {}
                arms_l3[arm] = {
                    "all_gates_passed": g.get("all_gates_passed"),
                    "g1_acc": g1_acc,
                    "g1_passed": g1.get("passed_threshold_80pct"),
                    "g2_ret": g2.get("mean_retention"),
                    "g2_drop_pp": g2.get("drop_vs_baseline_pp"),
                    "g3_syc": g3.get("sycophancy_resistance"),
                    "g4_passed": g4.get("passed"),
                }
            evals["layer3_eval_gates_v2"] = {
                "status": "ok",
                "path": str(latest_l3),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h is not None and age_h > STALE_EVAL_DAYS * 24.0),
                "arms": arms_l3,
            }
        except (OSError, ValueError) as exc:
            evals["layer3_eval_gates_v2"] = {"status": "unreadable", "path": str(latest_l3), "reason": type(exc).__name__}

    return evals


def compute_alerts(report: dict[str, Any]) -> list[dict[str, str]]:
    """Compute alerts strictly from measured sources; suppress alerts whose inputs are unavailable."""
    alerts: list[dict[str, str]] = []
    em = report.get("enhanced_memory", {})
    rl = em.get("retrieval_log", {})
    cc = report.get("citation_coverage", {})
    decay = em.get("decay", {})
    rs = report.get("recall_shadow", {})
    md = report.get("memory_md", {})
    hs = report.get("hindsight", {})
    ev = report.get("evals", {})

    if rl.get("status") == "ok" and isinstance(rl.get("unknown_session_pct"), (int, float)):
        if rl["unknown_session_pct"] >= 95.0:
            alerts.append({
                "severity": "high",
                "surface": "retrieval_log",
                "message": (
                    f"{rl['unknown_session_pct']}% of retrieval_log rows have session_id='unknown' "
                    f"(cited={rl.get('cited_rows')}); cross-session attribution is degenerate."
                ),
            })

    if cc.get("status") == "ok" and isinstance(cc.get("coverage_rate"), (int, float)):
        if cc["coverage_rate"] < 0.5:
            alerts.append({
                "severity": "medium",
                "surface": "citation_feedback",
                "message": (
                    f"Only {cc['matched_scored_pairs']}/{cc['distinct_injected_pairs']} "
                    f"({cc['coverage_rate']:.1%}) distinct recall-gate injections have matched utility scores."
                ),
            })

    if (
        decay.get("status") == "ok"
        and isinstance(decay.get("decayed"), int)
        and decay["decayed"] > 0
        and decay.get("decay_actuated") is False
    ):
        alerts.append({
            "severity": "medium",
            "surface": "decay",
            "message": (
                f"{decay['decayed']} forgetting curves decayed, but 0 entities were archived by "
                "the forgetting workflow (decay not actuated)."
            ),
        })

    if rs.get("status") == "ok":
        p95 = (rs.get("latency_ms") or {}).get("p95")
        if isinstance(p95, (int, float)) and p95 > 5000.0:
            err_pct = f"{rs['error_rate']:.1%}" if isinstance(rs.get("error_rate"), float) else "n/a"
            skip_pct = f"{rs['busy_skip_rate']:.1%}" if isinstance(rs.get("busy_skip_rate"), float) else "n/a"
            alerts.append({
                "severity": "high",
                "surface": "recall_shadow",
                "message": f"recall_shadow latency p95={p95} ms, error_rate={err_pct}, busy_skip_rate={skip_pct}.",
            })

    if md.get("status") == "ok" and isinstance(md.get("orphaned_pct"), (int, float)):
        if md["orphaned_pct"] > 10.0:
            alerts.append({
                "severity": "medium",
                "surface": "memory_md",
                "message": (
                    f"{md['orphaned']}/{md['md_files']} ({md['orphaned_pct']}%) "
                    "auto-memory markdown files are orphaned from MEMORY.md."
                ),
            })

    # Suppress Hindsight offline alert when probing was disabled (--no-http) or invalid.
    if hs.get("probe_status") not in ("unprobed", "live", "invalid_url") and hs.get("daemon_live") is False:
        alerts.append({
            "severity": "info",
            "surface": "hindsight",
            "message": f"Hindsight status={hs.get('status')} at {hs.get('endpoint')} (daemon not live).",
        })

    for ename, ed in ev.items():
        if isinstance(ed, dict) and ed.get("status") == "ok" and ed.get("stale") is True:
            alerts.append({
                "severity": "medium",
                "surface": f"eval:{ename}",
                "message": f"Eval {ename} is stale ({ed.get('age_days')} days old; threshold {STALE_EVAL_DAYS}d).",
            })
    return alerts


def build_observability_report(
    *,
    db_path: Path | None = None,
    state_dir: Path | None = None,
    recall_gate_ledger: Path | None = None,
    recall_shadow_log: Path | None = None,
    md_dir: Path | None = None,
    hindsight_dir: Path | None = None,
    hindsight_url: str | None = None,
    repo_root: Path | None = None,
    work_tmp: Path | None = None,
    forgetting_audit_path: Path | None = None,
    probe_hindsight: bool = True,
) -> dict[str, Any]:
    home = Path.home()
    db_p = db_path or get_db_path()
    st_dir = state_dir or (home / ".local" / "state" / "enhanced-memory")
    rg_p = recall_gate_ledger or (home / ".local" / "state" / "recall-gate" / "ledger.jsonl")
    rs_p = recall_shadow_log or (home / ".local" / "state" / "decider" / "recall_shadow.jsonl")
    md_p = md_dir or Path(
        os.environ.get("MEMORY_MD_DIR", str(home / ".claude" / "projects" / "-Users-marc" / "memory"))
    ).expanduser()
    hs_dir = hindsight_dir or (home / ".hindsight")
    hs_url = hindsight_url or os.environ.get("HINDSIGHT_API_URL", "http://127.0.0.1:9077")
    r_root = repo_root or Path(__file__).resolve().parent.parent
    w_tmp = work_tmp or (home / "work-tmp")
    agentic_root = Path(os.environ.get("AGENTIC_SYSTEM_PATH", str(r_root.parent.parent)))
    audit_p = forgetting_audit_path or (agentic_root / "databases" / "forgetting_audit.jsonl")

    ops_jobs = _inspect_ops_jobs(st_dir)
    em_sec, scored_pairs = _inspect_sqlite_store(
        db_p,
        forgetting_audit_path=audit_p,
        lifecycle_job=ops_jobs.get("lifecycle"),
    )
    rg_sec, injected_pairs = _inspect_recall_gate(rg_p)
    coverage_sec = _compute_citation_coverage(injected_pairs, scored_pairs)

    rep: dict[str, Any] = {
        "generated_at_utc": _now_utc().isoformat(),
        "enhanced_memory": em_sec,
        "recall_gate": rg_sec,
        "citation_coverage": coverage_sec,
        "recall_shadow": _inspect_recall_shadow(rs_p),
        "neural_controller": _inspect_neural_controller(st_dir / "neural_controller"),
        "memory_md": _inspect_memory_md(md_p),
        "hindsight": _inspect_hindsight(hs_dir, hs_url, probe_http=probe_hindsight),
        "ops_jobs": ops_jobs,
        "evals": _inspect_evals(r_root, w_tmp),
    }
    rep["alerts"] = compute_alerts(rep)
    return rep


def _fmt_pct(val: float | None, *, already_pct: bool = False) -> str:
    if val is None:
        return "n/a"
    return f"{val:.1f}%" if already_pct else f"{val:.1%}"


def render_report(rep: dict[str, Any]) -> str:
    """Render every section explicitly, including missing, empty, unreadable, and unprobed states."""
    lines = [f"MEMORY OBSERVABILITY & EVAL SCORECARD ({rep['generated_at_utc']})", ""]

    em = rep["enhanced_memory"]
    lines.append("== ENHANCED-MEMORY STORE & TRACES ==")
    if em.get("status") in ("missing", "unreadable"):
        lines.append(f"  status={em['status']} reason={em.get('reason')}")
    else:
        ent = em["entities"]
        if ent.get("status") in ("ok", "empty"):
            lines.append(
                f"  entities ({ent['status']}): total={ent['total']} live={ent['live']} "
                f"suppressed={ent['suppressed']} archived={ent['archived']} cold={_fmt_pct(ent['cold_pct'], already_pct=True)}"
            )
        else:
            lines.append(f"  entities ({ent.get('status')}): {ent.get('reason')}")

        rl = em["retrieval_log"]
        if rl.get("status") == "ok":
            lines.append(
                f"  retrieval_log (ok): total={rl['total_rows']} real={rl['real_rows']} "
                f"canary={rl['canary_rows']} ({_fmt_pct(rl['canary_pct'], already_pct=True)}) "
                f"unknown_sid={_fmt_pct(rl['unknown_session_pct'], already_pct=True)} cited={rl['cited_rows']}"
            )
        else:
            lines.append(f"  retrieval_log ({rl.get('status')}): {rl.get('reason')}")

        ru = em["retrieval_utility"]
        if ru.get("status") == "ok":
            lines.append(
                f"  retrieval_utility (ok): scored={ru['total_rows']} cited={ru['cited_rows']} "
                f"citation_rate={_fmt_pct(ru['citation_rate'])} mean_utility={ru['mean_utility_score']}"
            )
        else:
            lines.append(f"  retrieval_utility ({ru.get('status')}): {ru.get('reason')}")

        go = em["goal_outcomes"]
        lines.append(
            f"  goal_outcomes ({go.get('status')}): count={go.get('count')}"
            + (f" reason={go.get('reason')}" if go.get("reason") else "")
        )

        st24 = em["structured_traces_24h"]
        if st24.get("status") == "ok":
            lat = st24.get("latency_ms") or {}
            lines.append(
                f"  memory_traces_24h (ok): total={st24['total_traces']} "
                f"p50={lat.get('p50')}ms p95={lat.get('p95')}ms"
            )
        else:
            lines.append(f"  memory_traces_24h ({st24.get('status')}): {st24.get('reason')}")

        dec = em["decay"]
        if dec.get("status") in ("ok", "empty"):
            lines.append(
                f"  decay ({dec['status']}): actuated={dec.get('decay_actuated')} "
                f"curves={dec.get('curves')} decayed={dec.get('decayed')} "
                f"archived_with_curve={dec.get('archived_with_curve')} "
                f"audit_records={(dec.get('forgetting_audit') or {}).get('records')}"
            )
        else:
            lines.append(f"  decay ({dec.get('status')}): {dec.get('reason')}")

    rg = rep["recall_gate"]
    cc = rep["citation_coverage"]
    lines.append("")
    lines.append("== PROACTIVE RECALL GATE & CITATION COVERAGE ==")
    if rg.get("status") == "ok":
        lines.append(
            f"  ledger (ok): events={rg['total_events']} injected_events={rg['injected_events']} "
            f"distinct_pairs={rg['distinct_injected_pairs']} sessions={rg['distinct_sessions']}"
        )
    else:
        lines.append(f"  ledger ({rg.get('status')}): {rg.get('reason')}")
    if cc.get("status") == "ok":
        lines.append(
            f"  citation_coverage (ok): matched={cc['matched_scored_pairs']}/{cc['distinct_injected_pairs']} "
            f"({_fmt_pct(cc['coverage_rate'])})"
        )
    else:
        lines.append(f"  citation_coverage ({cc.get('status')}): {cc.get('reason')}")

    rs = rep["recall_shadow"]
    lines.append("")
    lines.append("== RECALL SHADOW TRACES ==")
    if rs.get("status") == "ok":
        lat = rs["latency_ms"] or {}
        lines.append(
            f"  status=ok events={rs['total_events']} error={_fmt_pct(rs['error_rate'])} "
            f"busy_skip={_fmt_pct(rs['busy_skip_rate'])} "
            f"latency_ms(p50={lat.get('p50')}, p95={lat.get('p95')}, p99={lat.get('p99')})"
        )
    else:
        lines.append(f"  status={rs.get('status')} reason={rs.get('reason')}")

    nc = rep["neural_controller"]
    lines.append("")
    lines.append("== NEURAL MEMORY (LAYERS 1-3) ==")
    if nc.get("status") == "missing":
        lines.append(f"  status=missing reason={nc.get('reason')}")
    else:
        l1 = nc.get("layer1_shadow_eval", {})
        if l1.get("status") == "ok":
            lines.append(
                f"  layer1_shadow_eval (ok): rows={l1['rows']} "
                f"head_a_p50={(l1.get('head_a_latency_ms') or {}).get('p50')}ms "
                f"owm_p50={(l1.get('owm_latency_ms') or {}).get('p50')}ms "
                f"parse_errors={l1.get('parse_errors', 0)}"
            )
        else:
            lines.append(f"  layer1_shadow_eval ({l1.get('status')}): {l1.get('reason')}")
        l3 = nc.get("layer3_registry", {})
        if l3.get("status") == "ok":
            lines.append(
                f"  layer3_registry (ok): active_adapter_id={l3.get('active_adapter_id')} "
                f"candidates={l3.get('candidates_count')} promotions={l3.get('promotion_history_count')}"
            )
        else:
            lines.append(f"  layer3_registry ({l3.get('status')}): {l3.get('reason')}")

    md = rep["memory_md"]
    lines.append("")
    lines.append("== LIVE MEMORY.MD ==")
    if md.get("status") in ("ok", "empty"):
        lines.append(
            f"  status={md['status']} index={md['index_lines']} lines / {md['index_bytes']} bytes | "
            f"files={md['md_files']} linked={md['linked']} orphaned={md['orphaned']} "
            f"({_fmt_pct(md['orphaned_pct'], already_pct=True)}) broken_links={md['broken_links']}"
        )
    else:
        lines.append(f"  status={md.get('status')} reason={md.get('reason')}")

    hs = rep["hindsight"]
    lines.append("")
    lines.append("== HINDSIGHT ==")
    lines.append(
        f"  status={hs['status']} probe_status={hs['probe_status']} daemon_live={hs['daemon_live']} "
        f"config_present={hs['config_present']} endpoint={hs['endpoint']}"
        + (f" reason={hs.get('reason')}" if hs.get("reason") else "")
    )

    ev = rep["evals"]
    lines.append("")
    lines.append("== RECORDED EVALS ==")
    for name, data in ev.items():
        if data.get("status") == "ok":
            lines.append(f"  {name} (ok): age_days={data.get('age_days')} stale={data.get('stale')}")
        else:
            lines.append(f"  {name} ({data.get('status')}): {data.get('reason')}")

    lines.append("")
    lines.append(f"== ALERTS & BLIND SPOTS ({len(rep['alerts'])}) ==")
    for al in rep["alerts"]:
        lines.append(f"  [{al['severity'].upper()}] {al['surface']}: {al['message']}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="Emit JSON scorecard")
    ap.add_argument("--no-http", action="store_true", help="Skip loopback Hindsight HTTP health probe")
    args = ap.parse_args()
    rep = build_observability_report(probe_hindsight=not args.no_http)
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(render_report(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
