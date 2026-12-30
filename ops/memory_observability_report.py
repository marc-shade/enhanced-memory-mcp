#!/usr/bin/env python3
"""Read-only observability & eval scorecard across local memory systems.

Aggregates live state and recorded eval summaries on this node without writing
any file or mutating any database in the inspected directories (WAL databases
are snapshotted into a private 0700 temporary directory that is removed on exit;
rollback-journal databases are opened via SQLite URI `mode=ro`):
  1. enhanced-memory-mcp SQLite store (`entities`, `forgetting_curves`, `retrieval_log`,
     `retrieval_utility`, `entity_q_utility`, `goal_outcomes`, optional `memory_traces`)
  2. Proactive recall gate ledger (`$RECALL_GATE_STATE/ledger.jsonl`) and
     matched-population citation coverage against `retrieval_utility`. Of the marks that
     `ops/citation_feedback.py` made, only those of its present rule count; older ones are
     printed as not counted. The result of its last run comes from the learner's
     `shadow_status.json`. A mark is no proof that a note was used (see that program).
  3. Recall shadow traces (`$RECALL_SHADOW_STATE/recall_shadow.jsonl`)
  4. Neural memory Layers 1-3 (`$EM_NEURAL_STATE_DIR` or `$EM_STATE_DIR/neural_controller`)
  5. Live `MEMORY.md` corpus (normalized Markdown link parsing, line/byte caps, orphans)
  6. Hindsight memory daemon & logs (`~/.hindsight/` + optional loopback `/health` probe)
  7. Ops health jobs (`canary_last.json`, `lifecycle_last.json`, `dream_last.json`, `reconcile_last.json`)
  8. Recorded retrieval & Layer 3 eval summaries (`run_*/summary.json` and legacy reports)
     with staleness flags (> 7 days)

Every source reports an explicit `status` (`ok`, `empty`, `missing`, `unreadable`,
`incomplete`, `invalid_config`, or `unprobed`). Unmeasured rates and health
booleans remain `None` rather than `0` or `False`, and alerts requiring
unavailable measurements are suppressed. All output fields are allowlisted and
validated so private exception details, memory names, or credentials never leak.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import ipaddress
import json
import logging
import math
import os
import posixpath
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_paths import get_db_path  # noqa: E402
from ops.citation_feedback import MARK_PREFIX  # noqa: E402
from ops.memory_compounding_report import MARK_MEANS  # noqa: E402
from ops.shadow_health import shadow_health_alerts  # noqa: E402

logger = logging.getLogger("enhanced-memory.observability")

STALE_EVAL_DAYS = 7.0
RECENT_WINDOW_DAYS = 7
CITATION_WINDOW_DAYS = 30
RECALL_GATE_FEEDBACK_SOURCES = ("recall_gate_transcript", "agy_transcript")
_MAX_HEALTH_BODY_BYTES = 4096
# Match Markdown inline links `[label](target)` while skipping images `![alt](src)`.
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_ADAPTER_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_SAFE_STEP_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
# The words that the writers use: ops/lifecycle_run.py (classify, run_step), harness/recall_gate/recall_gate.py
# (decide, "undelivered") and harness/decider/recall_shadow.py. A word that is not here is counted as "<other>".
_ALLOWED_STEP_STATUSES = frozenset({"ok", "empty", "failed", "timeout", "skipped", "unknown"})
_ALLOWED_DECISIONS = frozenset({"inject", "repeat", "not_a_prompt", "undelivered", "unknown"})
_ALLOWED_SHADOW_STATUSES = frozenset({"ok", "error", "busy_skip", "no_candidates", "unknown"})


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _strict_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _strict_nonneg_int(val: Any) -> int | None:
    iv = _strict_int(val)
    return iv if (iv is not None and iv >= 0) else None


def _strict_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return None


def _strict_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _safe_identifier(
    raw: Any,
    *,
    allowed: frozenset[str] | None = None,
    pattern: re.Pattern[str] = _SAFE_TOKEN_RE,
    fallback: str | None = "<other>",
) -> str | None:
    if not isinstance(raw, str):
        return fallback
    val = raw.strip()
    if not val:
        return fallback
    if allowed is not None:
        return val if val in allowed else fallback
    return val if pattern.fullmatch(val) else fallback


def _is_loopback_host(host: str) -> bool:
    if not isinstance(host, str) or not host:
        return False
    lower = host.strip().lower()
    if lower == "localhost":
        return True
    try:
        return ipaddress.ip_address(lower).is_loopback
    except ValueError:
        return False


def _parse_and_validate_url(raw_url: Any) -> tuple[str | None, str | None, int | None, str, str]:
    """Parse URL once inside guarded validation.

    Returns `(scheme, hostname, port, path, safe_display_url)`.
    Any invalid URL returns `(None, None, None, "", "<invalid-url>")`.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None, None, None, "", "<unconfigured>"
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
    except ValueError:
        return None, None, None, "", "<invalid-url>"
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None, None, None, "", "<invalid-url>"
    try:
        port = parsed.port
    except ValueError:
        return None, None, None, "", "<invalid-url>"
    host = parsed.hostname
    disp_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    netloc = f"{disp_host}:{port}" if port is not None else disp_host
    path = parsed.path or ""
    safe_url = f"{parsed.scheme}://{netloc}{path}"
    eff_port = port if port is not None else (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, host, eff_port, path, safe_url


def sanitize_url(raw_url: str) -> str:
    """Strip credentials, query strings, and fragments from a URL for safe display."""
    _, _, _, _, safe = _parse_and_validate_url(raw_url)
    return safe


def latency_percentiles(values: list[float]) -> dict[str, float | int | None]:
    """Compute exact min/p50/p95/p99/max over finite latency samples; None when empty."""
    cleaned = sorted(
        float(v)
        for v in values
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    )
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


def _artifact_timestamp_epoch(path: Path, data: dict[str, Any] | None = None) -> float | None:
    """Return completion epoch seconds from embedded JSON timestamp, git log, or file mtime."""
    if isinstance(data, dict):
        for key in ("completed_at_utc", "generated_at_utc", "started_at_utc", "ts", "timestamp"):
            dt = _parse_iso(data.get(key))
            if dt is not None:
                return dt.timestamp()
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
            return float(int(raw))
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("git timestamp lookup unavailable for %s (%s)", path.name, type(exc).__name__)
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _age_hours_from_artifact(path: Path, data: dict[str, Any] | None = None) -> float | None:
    ts = _artifact_timestamp_epoch(path, data)
    if ts is None:
        return None
    return round((_now_utc().timestamp() - ts) / 3600.0, 2)


def _stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _is_sqlite_wal_header(db_path: Path) -> bool:
    """Check SQLite header bytes 18-19 (write/read format version == 2 indicates WAL mode)."""
    try:
        with db_path.open("rb") as fh:
            hdr = fh.read(20)
        return len(hdr) >= 20 and hdr[:16] == b"SQLite format 3\x00" and hdr[18:20] == b"\x02\x02"
    except OSError:
        return False


def _copy_private_file(src: Path, dst: Path) -> None:
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as out_fh, src.open("rb") as in_fh:
            shutil.copyfileobj(in_fh, out_fh, length=1024 * 1024)
    except Exception:
        with contextlib.suppress(OSError):
            dst.unlink()
        raise


@contextlib.contextmanager
def _open_readonly_sqlite(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open SQLite strictly without creating or mutating any files in `db_path.parent`.

    For rollback-journal databases without a hot journal, opens directly via `mode=ro`.
    For WAL databases (or databases with an existing `-wal`/`-journal` sidecar), copies
    the database and any `-wal` sidecar into a private `0700` temporary directory while
    verifying unchanged source stat signatures before and after the copy (never using
    `immutable=1`), replays committed WAL frames privately inside the temp directory,
    enforces `PRAGMA query_only = ON`, and removes the temp directory on exit.
    """
    resolved = db_path.expanduser().resolve()
    wal_path = Path(f"{resolved}-wal")
    journal_path = Path(f"{resolved}-journal")
    needs_snapshot = _is_sqlite_wal_header(resolved) or wal_path.exists() or journal_path.exists()

    if not needs_snapshot:
        uri = f"{resolved.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON")
            yield conn
        finally:
            conn.close()
        return

    tmp_dir_str = tempfile.mkdtemp(prefix="em-obs-ro-")
    os.chmod(tmp_dir_str, 0o700)
    tmp_dir = Path(tmp_dir_str)
    conn: sqlite3.Connection | None = None
    try:
        tmp_db = tmp_dir / resolved.name
        tmp_wal = tmp_dir / f"{resolved.name}-wal"
        tmp_journal = tmp_dir / f"{resolved.name}-journal"
        snapshot_ok = False

        for attempt in range(3):
            for p in (tmp_db, tmp_wal, tmp_journal, Path(f"{tmp_db}-shm")):
                with contextlib.suppress(OSError):
                    p.unlink()

            before = (_stat_sig(resolved), _stat_sig(wal_path), _stat_sig(journal_path))
            if before[0] is None:
                raise sqlite3.OperationalError("database disappeared before snapshot")

            _copy_private_file(resolved, tmp_db)
            if before[1] is not None:
                _copy_private_file(wal_path, tmp_wal)
            if before[2] is not None:
                _copy_private_file(journal_path, tmp_journal)

            after = (_stat_sig(resolved), _stat_sig(wal_path), _stat_sig(journal_path))
            if before != after:
                if attempt < 2:
                    time.sleep(0.05)
                continue

            cand_conn = sqlite3.connect(str(tmp_db), timeout=5.0)
            cand_conn.row_factory = sqlite3.Row
            try:
                # Replays any copied -wal frames inside tmp_dir, then verifies structure.
                qc = cand_conn.execute("PRAGMA quick_check(1)").fetchone()
                if not qc or str(qc[0]).lower() != "ok":
                    raise sqlite3.DatabaseError("snapshot quick_check failed")
                cand_conn.execute("PRAGMA query_only = ON")
                conn = cand_conn
                snapshot_ok = True
                break
            except sqlite3.Error:
                cand_conn.close()
                if attempt < 2:
                    time.sleep(0.05)
                continue

        if not snapshot_ok or conn is None:
            raise sqlite3.OperationalError("unable to acquire consistent zero-write WAL snapshot")
        yield conn
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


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
                    dt = _parse_iso(obj.get("ts"))
                    if dt is not None:
                        latest_ts = dt.isoformat()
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
            "step_status": None,
            "dry_run": None,
            "archived": None,
            "candidates": None,
            "never_produced": None,
            "reason": "lifecycle forgetting step unavailable",
        }
    step = lifecycle_job.get("forgetting_step")
    if not isinstance(step, dict):
        return {
            "status": "missing",
            "step_status": None,
            "dry_run": None,
            "archived": None,
            "candidates": None,
            "never_produced": None,
            "reason": "forgetting step absent from lifecycle_last.json",
        }
    return {
        "status": "ok",
        "step_status": step.get("step_status"),
        "dry_run": step.get("dry_run"),
        "archived": step.get("archived"),
        "candidates": step.get("candidates"),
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
    lats = [
        float(r[1])
        for r in rows
        if isinstance(r[1], (int, float)) and not isinstance(r[1], bool) and math.isfinite(float(r[1]))
    ] if has_latency else []
    return {
        "status": "ok",
        "total_traces": total,
        "error_rate": round(errors / total, 4) if errors is not None else None,
        "latency_ms": latency_percentiles(lats),
    }


def _marked_pairs(conn: sqlite3.Connection) -> set[tuple[str, int]]:
    """(session, note) of each mark that says cited and was made with the present rule of the scorer."""
    if not _has_table(conn, "retrieval_utility") or not {
        "session_id", "entity_id", "cited", "evidence"
    }.issubset(_table_columns(conn, "retrieval_utility")):
        return set()
    return {
        (str(sid), eid)
        for sid, eid in conn.execute(
            "SELECT session_id, entity_id FROM retrieval_utility "
            "WHERE cited = 1 AND entity_id IS NOT NULL AND substr(evidence, 1, ?) = ?",
            (len(MARK_PREFIX), MARK_PREFIX),
        )
    }


def _read_last_scorer_run(nc_dir: Path) -> dict[str, Any]:
    """The result of the last run of ops/citation_feedback.py, as the learner stored it. Counts and rates only."""
    try:
        doc = json.loads((nc_dir / "shadow_status.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "missing", "reason": "the learner has written no status file"}
    except (OSError, ValueError) as exc:
        return {"status": "unreadable", "reason": f"status file of the learner: {type(exc).__name__}"}
    run = doc.get("citation_feedback") if isinstance(doc, dict) else None
    if not isinstance(run, dict):
        return {"status": "missing", "reason": "the learner has stored no result of the scorer"}
    ts = _parse_iso(run.get("ts"))
    return {
        "status": "ok",
        "ts": ts.isoformat(timespec="seconds") if ts is not None else None,
        "evaluated": _strict_nonneg_int(run.get("evaluated")),
        "cited_rows": _strict_nonneg_int(run.get("cited")),
        "citation_rate": _strict_float(run.get("citation_rate")),
        "chance_rate": _strict_float(run.get("chance_rate")),
        "told_apart": _strict_bool(run.get("told_apart")),
        "marks_held_back": _strict_nonneg_int(run.get("marks_held_back")),
    }


def _why_no_marks(run: dict[str, Any]) -> str:
    if run["status"] != "ok":
        return f"{run['reason']}; its next run scores the injections"
    if run["marks_held_back"]:
        return (
            f"the last run of the scorer held all {run['marks_held_back']} back, because they were not "
            "told apart from marks on notes that the gate never named"
        )
    if not run["evaluated"]:
        return "the last run of the scorer found no injection that it could score"
    return "the marks of the last run of the scorer are not in the store"


def _add_last_scorer_run(ret_util: dict[str, Any], run: dict[str, Any]) -> None:
    """Put the scorer's last result beside the marks in the store, and say why there are no marks or no rate."""
    ret_util["mark_means"] = MARK_MEANS
    ret_util["last_scorer_run"] = run
    if ret_util["status"] == "empty":
        ret_util["reason"] = f"no marks: {_why_no_marks(run)}"
    if ret_util["status"] != "ok":
        return
    # Without all marks of a run the store holds a one-sided part of them (measured: 31 of 150 cited, where
    # the scorer called 237 of 591 cited).
    if ret_util["older_marks_not_counted"]:
        ret_util["no_rate_because"] = "an older mark keeps its place when the new one has a lower score"
    elif (run.get("evaluated") or 0) > ret_util["total_rows"]:
        ret_util["no_rate_because"] = f"the last run of the scorer scored {run['evaluated']} injections"
    if ret_util.get("no_rate_because"):
        ret_util["citation_rate"] = ret_util["mean_utility_score"] = None


def _inspect_sqlite_store(
    db_path: Path,
    *,
    forgetting_audit_path: Path,
    inngest_audit_path: Path | None,
    lifecycle_job: dict[str, Any] | None,
) -> tuple[dict[str, Any], set[tuple[str, str]] | None, str | None]:
    """Read-only inspection of the enhanced-memory SQLite database.

    Returns `(store_section, recall_gate_scored_pairs, utility_unavailable_reason)`.
    `recall_gate_scored_pairs` is `None` when `retrieval_utility` is missing, unreadable,
    empty, or lacks the `source` attribution column.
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
            "database file does not exist",
        )

    scored_pairs: set[tuple[str, str]] | None = None
    utility_unavail_reason: str | None = None
    try:
        with _open_readonly_sqlite(db_path) as conn:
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

            # 2. Decay / forgetting actuation: keep general archive inventory separate
            # from attributable forgetting-workflow evidence (non-dry-run lifecycle step
            # or forgetting_audit.jsonl).
            audit_info = _inspect_forgetting_audit(forgetting_audit_path)
            inngest_audit_info = (
                _inspect_forgetting_audit(inngest_audit_path)
                if inngest_audit_path is not None and inngest_audit_path != forgetting_audit_path
                else None
            )
            lc_forgetting = _extract_lifecycle_forgetting(lifecycle_job)

            audit_records = audit_info.get("records") if audit_info.get("status") == "ok" else 0
            inngest_records = (
                inngest_audit_info.get("records")
                if isinstance(inngest_audit_info, dict) and inngest_audit_info.get("status") == "ok"
                else 0
            )
            lc_non_dry_ok = (
                lc_forgetting.get("status") == "ok"
                and lc_forgetting.get("step_status") == "ok"
                and lc_forgetting.get("dry_run") is False
            )
            lc_archived = lc_forgetting.get("archived") if lc_non_dry_ok else None
            lc_candidates = lc_forgetting.get("candidates") if lc_non_dry_ok else None

            if (
                (isinstance(audit_records, int) and audit_records > 0)
                or (isinstance(inngest_records, int) and inngest_records > 0)
                or (isinstance(lc_archived, int) and lc_archived > 0)
            ):
                decay_actuated: bool | None = True
            elif (
                lc_non_dry_ok
                and isinstance(lc_candidates, int)
                and lc_candidates > 0
                and lc_archived == 0
            ):
                decay_actuated = False
            else:
                decay_actuated = None

            if not _has_table(conn, "forgetting_curves"):
                decay_sec: dict[str, Any] = {
                    "status": "missing",
                    "curves": None,
                    "decayed": None,
                    "archive_inventory": {
                        "archived_with_curve": None,
                        "entities_archived_total": entities_sec.get("archived"),
                    },
                    "archived_with_curve": None,
                    "entities_archived_total": entities_sec.get("archived"),
                    "forgetting_audit": audit_info,
                    "lifecycle_forgetting": lc_forgetting,
                    "decay_actuated": decay_actuated,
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

                decay_sec = {
                    "status": "ok" if curves > 0 else "empty",
                    "curves": curves,
                    "decayed": decayed,
                    "archive_inventory": {
                        "archived_with_curve": archived_with_curve,
                        "entities_archived_total": entities_sec.get("archived"),
                    },
                    "archived_with_curve": archived_with_curve,
                    "entities_archived_total": entities_sec.get("archived"),
                    "forgetting_audit": audit_info,
                    "lifecycle_forgetting": lc_forgetting,
                    "decay_actuated": decay_actuated,
                }
            if inngest_audit_info is not None:
                decay_sec["inngest_forgetting_audit"] = inngest_audit_info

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
                    has_sid = "session_id" in rl_cols
                    has_sid_src = "session_id_source" in rl_cols
                    has_cited = "cited" in rl_cols
                    has_src = "source" in rl_cols
                    has_query = "query" in rl_cols
                    has_ret_at = "retrieved_at" in rl_cols
                    marked_pairs = _marked_pairs(conn)
                    cutoff_7d_dt = (
                        _now_utc() - timedelta(days=RECENT_WINDOW_DAYS)
                        if has_ret_at
                        else None
                    )

                    def _new_bucket() -> dict[str, int]:
                        return {
                            "total": 0,
                            "canary": 0,
                            "gate": 0,
                            "search": 0,
                            "chat": 0,
                            "connection": 0,
                            "none": 0,
                            "search_chat": 0,
                            "cited": 0,
                            "cited_gate": 0,
                            "cited_search": 0,
                            "older_marks": 0,
                        }

                    all_b = _new_bucket()
                    r7_b = _new_bucket()
                    by_src: Counter[str] = Counter()

                    # Single read-only streaming scan over retrieval_log using static SQL
                    # (schema-compat across full and minimal test schemas).
                    cur_rl = conn.execute("SELECT * FROM retrieval_log")
                    rl_idx = {d[0].lower(): pos for pos, d in enumerate(cur_rl.description or ())}
                    p_sid = rl_idx.get("session_id")
                    p_ssrc = rl_idx.get("session_id_source")
                    p_q = rl_idx.get("query")
                    p_c = rl_idx.get("cited")
                    p_src = rl_idx.get("source")
                    p_eid = rl_idx.get("entity_id")
                    p_ts = rl_idx.get("retrieved_at")

                    for row in cur_rl:
                        sid_val = str(row[p_sid] or "") if p_sid is not None else ""
                        ssrc_raw = row[p_ssrc] if p_ssrc is not None else None
                        q_low = str(row[p_q] or "").lower() if p_q is not None else ""
                        c_flag = int(row[p_c] or 0) == 1 if p_c is not None else False
                        src_raw = row[p_src] if p_src is not None else None
                        ts_val = str(row[p_ts] or "") if p_ts is not None else ""

                        if has_src:
                            src_key = _safe_identifier(src_raw, fallback="<other>") or "<other>"
                            by_src[src_key] += 1

                        is_can = (
                            has_query
                            and (
                                "who recalibrates the copper kettle in the lighthouse annex" in q_low
                                or "canary:memory-pipeline-probe" in q_low
                                or "canary-nonce:" in q_low
                            )
                        )
                        is_gate = has_src and src_raw == "recall_gate"
                        is_search = (not is_can) and (not is_gate)
                        # The mark on a gate row is a copy; the rule that made it stands in retrieval_utility.
                        is_older_mark = (
                            is_gate
                            and c_flag
                            and (p_eid is None or (sid_val, row[p_eid]) not in marked_pairs)
                        )

                        # Only explicit/chat session IDs count as known for transcript attribution.
                        # FastMCP transport UUIDs (`session_id_source='connection'`) do NOT match
                        # Claude/Codex transcripts and must stay counted as unknown.
                        if not has_sid:
                            sid_kind = "none"
                        elif sid_val.strip().lower() in ("", "unknown", "none", "null"):
                            sid_kind = "none"
                        elif has_sid_src and ssrc_raw == "connection":
                            sid_kind = "connection"
                        elif has_sid_src and ssrc_raw == "none":
                            sid_kind = "none"
                        elif has_sid_src and ssrc_raw not in (None, "chat"):
                            sid_kind = "none"
                        else:
                            sid_kind = "chat"

                        dt_val = _parse_iso(ts_val) if cutoff_7d_dt is not None else None
                        targets = (all_b, r7_b) if (dt_val is not None and cutoff_7d_dt is not None and dt_val >= cutoff_7d_dt) else (all_b,)
                        for b in targets:
                            b["total"] += 1
                            if is_can:
                                b["canary"] += 1
                            if is_gate:
                                b["gate"] += 1
                            if is_search:
                                b["search"] += 1
                            b[sid_kind] += 1
                            if is_search and sid_kind == "chat":
                                b["search_chat"] += 1
                            if is_older_mark:
                                b["older_marks"] += 1
                            elif c_flag:
                                b["cited"] += 1
                                if is_gate:
                                    b["cited_gate"] += 1
                                else:
                                    b["cited_search"] += 1

                    def _bucket_summary(b: dict[str, int]) -> dict[str, Any]:
                        tot = b["total"]
                        if tot == 0:
                            return {
                                "total_rows": 0,
                                "real_rows": 0 if has_query else None,
                                "search_rows": 0,
                                "recall_gate_rows": 0,
                                "canary_rows": 0 if has_query else None,
                                "unknown_session_pct": None,
                                "search_unknown_session_pct": None,
                                "session_id_sources": {"chat": 0, "connection": 0, "none": 0} if has_sid else None,
                                "cited_rows": 0 if has_cited else None,
                                "cited_search_rows": 0 if (has_cited and has_src) else None,
                                "cited_recall_gate_rows": 0 if (has_cited and has_src) else None,
                                "older_marks_not_counted": 0,
                            }
                        non_chat = tot - b["chat"]
                        s_tot = b["search"]
                        return {
                            "total_rows": tot,
                            "real_rows": max(0, tot - b["canary"]) if has_query else None,
                            "search_rows": s_tot,
                            "recall_gate_rows": b["gate"],
                            "canary_rows": b["canary"] if has_query else None,
                            "unknown_session_pct": round(100.0 * non_chat / tot, 1) if has_sid else None,
                            "search_unknown_session_pct": (
                                round(100.0 * max(0, s_tot - b["search_chat"]) / s_tot, 1)
                                if (has_sid and has_src and s_tot > 0)
                                else None
                            ),
                            "session_id_sources": (
                                {"chat": b["chat"], "connection": b["connection"], "none": b["none"]}
                                if has_sid
                                else None
                            ),
                            "cited_rows": b["cited"] if has_cited else None,
                            "cited_search_rows": b["cited_search"] if (has_cited and has_src) else None,
                            "cited_recall_gate_rows": b["cited_gate"] if (has_cited and has_src) else None,
                            "older_marks_not_counted": b["older_marks"],
                        }

                    all_s = _bucket_summary(all_b)
                    recent_7d_rl = (
                        {"window_days": RECENT_WINDOW_DAYS, **_bucket_summary(r7_b)}
                        if has_ret_at
                        else None
                    )
                    canary = all_s["canary_rows"]
                    ret_log = {
                        "status": "ok",
                        "total_rows": all_s["total_rows"],
                        "real_rows": all_s["real_rows"],
                        "search_rows": all_s["search_rows"],
                        "recall_gate_rows": all_s["recall_gate_rows"],
                        "canary_rows": canary,
                        "canary_pct": round(100.0 * canary / rows_all, 1) if canary is not None else None,
                        "unknown_session_pct": all_s["unknown_session_pct"],
                        "search_unknown_session_pct": all_s["search_unknown_session_pct"],
                        "session_id_sources": all_s["session_id_sources"],
                        "cited_rows": all_s["cited_rows"],
                        "cited_search_rows": all_s["cited_search_rows"],
                        "cited_recall_gate_rows": all_s["cited_recall_gate_rows"],
                        "older_marks_not_counted": all_s["older_marks_not_counted"],
                        "by_source": dict(by_src),
                        "recent_7d": recent_7d_rl,
                    }

            # 4. Retrieval utility + exact scored (session_id, entity_name) pairs for recall-gate coverage
            if not _has_table(conn, "retrieval_utility"):
                utility_unavail_reason = "retrieval_utility table does not exist"
                ret_util: dict[str, Any] = {
                    "status": "missing",
                    "total_rows": None,
                    "cited_rows": None,
                    "citation_rate": None,
                    "mean_utility_score": None,
                    "latest_evaluated_at": None,
                    "by_source": {},
                    "reason": utility_unavail_reason,
                }
            else:
                ru_cols = _table_columns(conn, "retrieval_utility")
                u_all = int(conn.execute("SELECT COUNT(*) FROM retrieval_utility").fetchone()[0])

                if u_all == 0:
                    scored_pairs = None
                    utility_unavail_reason = "retrieval_utility has 0 rows"
                    ret_util = {
                        "status": "empty",
                        "total_rows": 0,
                        "older_marks_not_counted": 0,
                        "cited_rows": 0,
                        "citation_rate": None,
                        "mean_utility_score": None,
                        "latest_evaluated_at": None,
                        "by_source": {},
                        "reason": utility_unavail_reason,
                    }
                else:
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
                    else:
                        scored_pairs = None
                        utility_unavail_reason = (
                            "retrieval_utility lacks source attribution columns; coverage unavailable"
                        )

                    # Only marks of the scorer's present rule count. A row without the prefix, or a table
                    # without the column, does not show that rule.
                    rule = (len(MARK_PREFIX), MARK_PREFIX)
                    u_new = u_cited = 0
                    u_avg = u_latest_raw = None
                    if {"evidence", "cited", "utility_score", "evaluated_at"}.issubset(ru_cols):
                        u_new, u_cited, u_avg, u_latest_raw = conn.execute(
                            "SELECT COUNT(*), COALESCE(SUM(cited = 1), 0), AVG(utility_score), MAX(evaluated_at) "
                            "FROM retrieval_utility WHERE substr(evidence, 1, ?) = ?",
                            rule,
                        ).fetchone()
                    u_latest_dt = _parse_iso(u_latest_raw)
                    u_latest = u_latest_dt.isoformat() if u_latest_dt is not None else None
                    u_by_src: dict[str, dict[str, int]] = {}
                    if {"source", "cited", "evidence"}.issubset(ru_cols):
                        for r in conn.execute(
                            "SELECT source, COUNT(*), SUM(CASE WHEN cited=1 THEN 1 ELSE 0 END) "
                            "FROM retrieval_utility WHERE substr(evidence, 1, ?) = ? GROUP BY source",
                            rule,
                        ):
                            src_key = _safe_identifier(r[0], fallback="<other>") or "<other>"
                            bucket = u_by_src.setdefault(src_key, {"rows": 0, "cited": 0})
                            bucket["rows"] += int(r[1])
                            bucket["cited"] += int(r[2] or 0)
                    ret_util = {
                        "status": "ok" if u_new else "empty",
                        "total_rows": u_new,
                        "older_marks_not_counted": u_all - u_new,
                        "cited_rows": u_cited,
                        "citation_rate": round(u_cited / u_new, 4) if u_new else None,
                        "mean_utility_score": round(float(u_avg), 4) if _strict_float(u_avg) is not None else None,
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
                    "mean_q": round(float(q_avg), 4) if _strict_float(q_avg) is not None else None,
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
                utility_unavail_reason,
            )
    except (sqlite3.Error, OSError) as exc:
        err_name = type(exc).__name__
        return (
            {
                "status": "unreadable",
                "path": str(db_path),
                "reason": err_name,
                "entities": {"status": "unreadable", "reason": err_name},
                "decay": {"status": "unreadable", "reason": err_name},
                "retrieval_log": {"status": "unreadable", "reason": err_name},
                "retrieval_utility": {"status": "unreadable", "reason": err_name},
                "memrl_q_utility": {"status": "unreadable", "reason": err_name},
                "goal_outcomes": {"status": "unreadable", "count": None, "reason": err_name},
                "structured_traces_24h": {"status": "unreadable", "reason": err_name},
            },
            None,
            err_name,
        )


def _inspect_recall_gate_with_window(
    ledger_path: Path,
) -> tuple[dict[str, Any], set[tuple[str, str]] | None, set[tuple[str, str]] | None]:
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
            None,
        )
    counts: Counter[str] = Counter()
    sessions: set[str] = set()
    injected_pairs: set[tuple[str, str]] = set()
    recent_30d_pairs: set[tuple[str, str]] = set()
    cutoff_30d = _now_utc() - timedelta(days=CITATION_WINDOW_DAYS)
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
                raw_dec = obj.get("decision", "unknown")
                decision = _safe_identifier(raw_dec, allowed=_ALLOWED_DECISIONS, fallback="<other>") or "<other>"
                counts[decision] += 1
                sid = obj.get("session_id")
                name = obj.get("name")
                dt = _parse_iso(obj.get("ts"))
                if dt is not None:
                    latest_ts = dt.isoformat()
                if isinstance(sid, str) and sid:
                    sessions.add(sid)
                    if decision == "inject" and isinstance(name, str) and name:
                        injected_pairs.add((sid, name))
                        if dt is not None and dt >= cutoff_30d:
                            recent_30d_pairs.add((sid, name))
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
            set(),
        )
    return (
        {
            "status": "ok",
            "path": str(ledger_path),
            "total_events": total,
            "injected_events": counts.get("inject", 0),
            "distinct_injected_pairs": len(injected_pairs),
            "recent_30d_injected_pairs": len(recent_30d_pairs),
            "distinct_sessions": len(sessions),
            "decisions": dict(counts),
            "latest_ts": latest_ts,
            "parse_errors": parse_errors,
        },
        injected_pairs,
        recent_30d_pairs,
    )


def _inspect_recall_gate(ledger_path: Path) -> tuple[dict[str, Any], set[tuple[str, str]] | None]:
    """Preserve the 2-tuple return contract expected by callers and writer-word tests."""
    sec, injected_pairs, _ = _inspect_recall_gate_with_window(ledger_path)
    return sec, injected_pairs


def _compute_citation_coverage(
    injected_pairs: set[tuple[str, str]] | None,
    scored_pairs: set[tuple[str, str]] | None,
    *,
    recent_30d_pairs: set[tuple[str, str]] | None = None,
    utility_reason: str | None = None,
) -> dict[str, Any]:
    """Compute matched-population coverage on distinct (session_id, entity_name) pairs."""
    if injected_pairs is None or scored_pairs is None:
        reason = utility_reason if (injected_pairs is not None and utility_reason) else (
            "recall-gate ledger or retrieval_utility unavailable"
        )
        return {
            "status": "unavailable",
            "distinct_injected_pairs": len(injected_pairs) if injected_pairs is not None else None,
            "matched_scored_pairs": None,
            "coverage_rate": None,
            "recent_30d": None,
            "sources": list(RECALL_GATE_FEEDBACK_SOURCES),
            "reason": reason,
        }
    if not injected_pairs:
        return {
            "status": "empty",
            "distinct_injected_pairs": 0,
            "matched_scored_pairs": 0,
            "coverage_rate": None,
            "recent_30d": None,
            "sources": list(RECALL_GATE_FEEDBACK_SOURCES),
            "reason": "no distinct injected (session_id, entity_name) pairs in ledger",
        }
    matched = len(injected_pairs & scored_pairs)
    recent_30d_sec: dict[str, Any] | None = None
    if recent_30d_pairs:
        matched_30d = len(recent_30d_pairs & scored_pairs)
        recent_30d_sec = {
            "window_days": CITATION_WINDOW_DAYS,
            "distinct_injected_pairs": len(recent_30d_pairs),
            "matched_scored_pairs": matched_30d,
            "coverage_rate": round(matched_30d / len(recent_30d_pairs), 4),
        }
    return {
        "status": "ok",
        "distinct_injected_pairs": len(injected_pairs),
        "matched_scored_pairs": matched,
        "coverage_rate": round(matched / len(injected_pairs), 4),
        "recent_30d": recent_30d_sec,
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
            "recent_7d": None,
            "latest_ts": None,
            "parse_errors": 0,
            "reason": "recall_shadow.jsonl does not exist",
        }
    statuses: Counter[str] = Counter()
    latencies: list[float] = []
    statuses_7d: Counter[str] = Counter()
    latencies_7d: list[float] = []
    cutoff_7d = _now_utc() - timedelta(days=RECENT_WINDOW_DAYS)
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
                st_tok = _safe_identifier(
                    obj.get("status", "unknown"), allowed=_ALLOWED_SHADOW_STATUSES, fallback="<other>"
                ) or "<other>"
                statuses[st_tok] += 1
                lat = _strict_float(obj.get("latency_ms"))
                if lat is not None:
                    latencies.append(lat)
                dt = _parse_iso(obj.get("ts"))
                if dt is not None:
                    latest_ts = dt.isoformat()
                    if dt >= cutoff_7d:
                        statuses_7d[st_tok] += 1
                        if lat is not None:
                            latencies_7d.append(lat)
    except OSError as exc:
        return {
            "status": "unreadable",
            "path": str(shadow_path),
            "total_events": None,
            "statuses": {},
            "error_rate": None,
            "busy_skip_rate": None,
            "latency_ms": None,
            "recent_7d": None,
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
            "recent_7d": None,
            "latest_ts": None,
            "parse_errors": parse_errors,
            "reason": "recall_shadow.jsonl has 0 valid events",
        }
    total_7d = sum(statuses_7d.values())
    recent_7d: dict[str, Any] = {
        "window_days": RECENT_WINDOW_DAYS,
        "total_events": total_7d,
        "statuses": dict(statuses_7d),
        "error_rate": round(statuses_7d.get("error", 0) / total_7d, 4) if total_7d else None,
        "busy_skip_rate": round(statuses_7d.get("busy_skip", 0) / total_7d, 4) if total_7d else None,
        "latency_ms": latency_percentiles(latencies_7d),
    }
    return {
        "status": "ok",
        "path": str(shadow_path),
        "total_events": total,
        "statuses": dict(statuses),
        "error_rate": round(statuses.get("error", 0) / total, 4),
        "busy_skip_rate": round(statuses.get("busy_skip", 0) / total, 4),
        "latency_ms": latency_percentiles(latencies),
        "recent_7d": recent_7d,
        "latest_ts": latest_ts,
        "parse_errors": parse_errors,
    }


def _read_eval_log_committed_bytes(nc_dir: Path) -> int | None:
    """Read `eval_log_committed_bytes` from controller_checkpoint.npz or shadow_state.json (pure stdlib)."""
    ckpt_path = nc_dir / "controller_checkpoint.npz"
    if ckpt_path.is_file():
        try:
            with zipfile.ZipFile(ckpt_path, "r") as zf:
                if "__meta_json__.npy" in zf.namelist():
                    raw = zf.read("__meta_json__.npy")
                    if len(raw) >= 10 and raw[:6] == b"\x93NUMPY":
                        major = raw[6]
                        if major == 1:
                            hdr_len = struct.unpack("<H", raw[8:10])[0]
                            payload = raw[10 + hdr_len :]
                        else:
                            hdr_len = struct.unpack("<I", raw[8:12])[0]
                            payload = raw[12 + hdr_len :]
                        meta = json.loads(payload.decode("utf-8"))
                        if isinstance(meta, dict):
                            extra = meta.get("extra_meta")
                            ss = extra.get("shadow_state") if isinstance(extra, dict) else None
                            cb = _strict_nonneg_int(ss.get("eval_log_committed_bytes")) if isinstance(ss, dict) else None
                            if cb is not None:
                                return cb
        except (OSError, zipfile.BadZipFile, ValueError, struct.error) as exc:
            logger.debug("could not read committed bytes from checkpoint (%s)", type(exc).__name__)

    state_path = nc_dir / "shadow_state.json"
    if state_path.is_file():
        try:
            ss = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(ss, dict):
                cb = _strict_nonneg_int(ss.get("eval_log_committed_bytes"))
                if cb is not None:
                    return cb
        except (OSError, ValueError) as exc:
            logger.debug("could not read committed bytes from shadow_state.json (%s)", type(exc).__name__)
    return None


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
    committed_bytes = _read_eval_log_committed_bytes(nc_dir)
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
            with se_path.open("rb") as fh:
                while True:
                    if committed_bytes is not None and fh.tell() >= committed_bytes:
                        break
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    if committed_bytes is not None and fh.tell() > committed_bytes:
                        break
                    line = raw_line.decode("utf-8", errors="replace")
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
                    ha = _strict_float(obj.get("head_a_latency_ms"))
                    if ha is not None:
                        head_a_lats.append(ha)
                    ow = _strict_float(obj.get("owm_latency_ms"))
                    if ow is not None:
                        owm_lats.append(ow)
                    dt = _parse_iso(obj.get("ts"))
                    if dt is not None:
                        latest_ts = dt.isoformat()
            l1_sec = {
                "status": "ok" if count > 0 else "empty",
                "rows": count,
                "committed_bytes": committed_bytes,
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
            hist = reg.get("promotion_history")
            if not isinstance(candidates, (dict, list)) or not isinstance(hist, list):
                l3_sec = {
                    "status": "unreadable",
                    "active_adapter_id": None,
                    "candidates_count": None,
                    "promotion_history_count": None,
                    "reason": "missing required registry fields (candidates, promotion_history)",
                }
            else:
                raw_active = reg.get("active_adapter_id")
                if raw_active is None:
                    safe_active: str | None = None
                else:
                    safe_active = _safe_identifier(raw_active, pattern=_SAFE_ADAPTER_RE, fallback="<invalid>")
                upd_dt = _parse_iso(reg.get("updated_at"))
                l3_sec = {
                    "status": "ok",
                    "active_adapter_id": safe_active,
                    "candidates_count": len(candidates),
                    "promotion_history_count": len(hist),
                    "updated_at": upd_dt.isoformat() if upd_dt is not None else None,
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

    if l1_sec.get("status") == "ok" or l3_sec.get("status") == "ok":
        overall = "ok"
    elif l1_sec.get("status") == "unreadable" or l3_sec.get("status") == "unreadable":
        overall = "unreadable"
    else:
        overall = "empty"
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
            t = t.split()[0]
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
            "unreadable_subindices": None,
            "traversal_complete": False,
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
            "unreadable_subindices": None,
            "traversal_complete": False,
            "reason": type(exc).__name__,
        }

    # Enumerate markdown corpus files under md_dir (excluding MEMORY.md, archive/, and hidden dirs).
    corpus_rels: list[str] = []
    for p in sorted(md_dir.rglob("*.md")):
        rel = p.relative_to(md_dir).as_posix()
        parts = rel.split("/")
        if rel == "MEMORY.md" or any(part.startswith(".") for part in parts) or "archive" in parts[:-1]:
            continue
        corpus_rels.append(rel)
    total_files = len(corpus_rels)
    index_lines = len(index_text.splitlines())
    index_bytes = len(index_text.encode("utf-8"))

    if not index_text.strip():
        return {
            "status": "empty",
            "dir": str(md_dir),
            "index_lines": index_lines,
            "index_bytes": index_bytes,
            "md_files": total_files,
            "linked": None,
            "orphaned": None,
            "orphaned_pct": None,
            "broken_links": 0,
            "unreadable_subindices": 0,
            "traversal_complete": False,
            "reason": "MEMORY.md index is empty; orphan coverage unavailable",
        }

    # Walk MEMORY.md and any subdirectory INDEX.md explicitly linked from it.
    reachable_targets: set[str] = set()
    queue: list[tuple[Path, str]] = [(index, ".")]
    visited_indices: set[str] = {"MEMORY.md"}
    broken_links = 0
    unreadable_subindices = 0

    while queue:
        idx_path, rel_dir = queue.pop(0)
        try:
            content = index_text if idx_path == index else idx_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            unreadable_subindices += 1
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

    if unreadable_subindices > 0:
        return {
            "status": "incomplete",
            "dir": str(md_dir),
            "index_lines": index_lines,
            "index_bytes": index_bytes,
            "md_files": total_files,
            "linked": None,
            "orphaned": None,
            "orphaned_pct": None,
            "broken_links": broken_links,
            "unreadable_subindices": unreadable_subindices,
            "traversal_complete": False,
            "reason": f"{unreadable_subindices} linked subindex file(s) unreadable; orphan coverage unavailable",
        }

    linked_rels = [r for r in corpus_rels if r in reachable_targets]
    orphaned_rels = [r for r in corpus_rels if r not in reachable_targets]
    return {
        "status": "ok" if total_files > 0 else "empty",
        "dir": str(md_dir),
        "index_lines": index_lines,
        "index_bytes": index_bytes,
        "md_files": total_files,
        "linked": len(linked_rels),
        "orphaned": len(orphaned_rels),
        "orphaned_pct": round(100.0 * len(orphaned_rels) / total_files, 1) if total_files > 0 else None,
        "broken_links": broken_links,
        "unreadable_subindices": 0,
        "traversal_complete": True,
    }


def _inspect_hindsight(hindsight_dir: Path, api_url: str, probe_http: bool = True) -> dict[str, Any]:
    cfg_path = hindsight_dir / "coding-agent.json"
    usage_path = hindsight_dir / "usage.jsonl"
    scheme, host, port, base_path, safe_endpoint = _parse_and_validate_url(api_url)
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

    if scheme is None or host is None or port is None:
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

    if not _is_loopback_host(host):
        return {
            "status": "invalid_config",
            "probe_status": "non_loopback_refused",
            "config_present": cfg_present,
            "usage_log_present": usage_present,
            "usage_events": usage_events,
            "endpoint": safe_endpoint,
            "daemon_live": None,
            "probe_error": "non_loopback_host",
            "reason": "Hindsight HTTP probe restricted to loopback destinations",
        }

    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    hc = conn_cls(host, port, timeout=1.5)
    try:
        hc.request("GET", f"{base_path.rstrip('/')}/health")
        resp = hc.getresponse()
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


def _sanitize_forgetting_step(st: dict[str, Any]) -> dict[str, Any]:
    """Allowlist strictly validated numeric/boolean/enum fields from a lifecycle forgetting step."""
    res = st.get("result") if isinstance(st.get("result"), dict) else {}
    dry_run = _strict_bool(res.get("dry_run"))
    if dry_run is None:
        dry_run = _strict_bool(res.get("dry"))
    return {
        "step_status": _safe_identifier(st.get("status"), allowed=_ALLOWED_STEP_STATUSES, fallback="unknown"),
        "dry_run": dry_run,
        "candidates": _strict_nonneg_int(res.get("candidates")),
        "archived": _strict_nonneg_int(res.get("archived")),
        "never_produced": _strict_bool(st.get("never_produced")),
    }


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

        age_h = _age_hours_from_mtime(p)
        if name == "canary":
            summary = data.get("summary")
            if summary is not None and not isinstance(summary, dict):
                jobs[name] = {"status": "unreadable", "reason": "invalid canary summary shape"}
                continue
            exit_code = _strict_int(data.get("exit_code"))
            healthy = _strict_bool(summary.get("healthy")) if isinstance(summary, dict) else None
            if exit_code is None and healthy is None:
                jobs[name] = {"status": "unreadable", "reason": "missing canary exit_code and summary.healthy"}
                continue
            jobs[name] = {
                "status": "ok",
                "age_hours": age_h,
                "exit_code": exit_code,
                "healthy": healthy,
            }
        elif name == "lifecycle":
            raw_counts = data.get("counts")
            raw_failed = data.get("failed")
            raw_prod_none = data.get("produced_nothing")
            raw_steps = data.get("steps")
            if (
                (raw_counts is not None and not isinstance(raw_counts, dict))
                or (raw_failed is not None and not isinstance(raw_failed, list))
                or (raw_prod_none is not None and not isinstance(raw_prod_none, list))
                or (raw_steps is not None and not isinstance(raw_steps, list))
            ):
                jobs[name] = {"status": "unreadable", "reason": "invalid lifecycle artifact shape"}
                continue
            safe_counts: dict[str, int] | None = None
            if isinstance(raw_counts, dict):
                by_status: Counter[str] = Counter()
                for k, v in raw_counts.items():
                    if _strict_nonneg_int(v) is not None:
                        by_status[_safe_identifier(k, allowed=_ALLOWED_STEP_STATUSES, fallback="<other>") or "<other>"] += v
                safe_counts = dict(by_status)
            safe_failed = [
                tok
                for tok in (
                    _safe_identifier(x, pattern=_SAFE_STEP_RE, fallback=None)
                    for x in (raw_failed or [])
                )
                if tok is not None
            ][:32]
            safe_prod_none = [
                tok
                for tok in (
                    _safe_identifier(x, pattern=_SAFE_STEP_RE, fallback=None)
                    for x in (raw_prod_none or [])
                )
                if tok is not None
            ][:32]
            forgetting_summary: dict[str, Any] | None = None
            if isinstance(raw_steps, list):
                for st in raw_steps:
                    if isinstance(st, dict) and st.get("step") == "forgetting":
                        forgetting_summary = _sanitize_forgetting_step(st)
                        break
            if safe_counts is None and forgetting_summary is None and raw_failed is None and raw_steps is None:
                jobs[name] = {"status": "unreadable", "reason": "missing lifecycle measurement fields"}
                continue
            entry: dict[str, Any] = {
                "status": "ok",
                "age_hours": age_h,
                "counts": safe_counts,
                "failed": safe_failed,
                "produced_nothing": safe_prod_none,
            }
            if forgetting_summary is not None:
                entry["forgetting_step"] = forgetting_summary
            jobs[name] = entry
        elif name == "dream":
            mf = data.get("memory_files")
            if not isinstance(mf, dict):
                jobs[name] = {"status": "unreadable", "reason": "missing or invalid dream memory_files object"}
                continue
            present = _strict_bool(mf.get("present"))
            if present is False:
                jobs[name] = {
                    "status": "empty",
                    "age_hours": age_h,
                    "memory_files_present": False,
                    "broken_file_refs": None,
                    "reason": "memory_files.present is false",
                }
                continue
            raw_refs = mf.get("broken_file_refs")
            if not isinstance(raw_refs, list):
                jobs[name] = {
                    "status": "unreadable",
                    "reason": "invalid dream memory_files.broken_file_refs type",
                }
                continue
            jobs[name] = {
                "status": "ok",
                "age_hours": age_h,
                "memory_files_present": True if present is None else present,
                "broken_file_refs": len(raw_refs),
            }
        elif name == "reconcile":
            exit_code = _strict_int(data.get("exit_code"))
            if exit_code is None:
                jobs[name] = {"status": "unreadable", "reason": "missing or invalid reconcile exit_code"}
                continue
            jobs[name] = {
                "status": "ok",
                "age_hours": age_h,
                "exit_code": exit_code,
            }
    return jobs


def _parse_layer3_arms(data: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """Validate and extract Layer 3 gate scores from either run_*/summary.json or v2c eval reports."""
    raw_arms = data.get("arms")
    if not isinstance(raw_arms, dict) or not raw_arms:
        return None
    arms_l3: dict[str, dict[str, Any]] = {}
    for arm_raw, av in raw_arms.items():
        if not isinstance(av, dict):
            continue
        g = av.get("gates")
        if not isinstance(g, dict) or not g:
            continue
        g1 = g.get("gate_1_knowledge_acquisition")
        g2 = g.get("gate_2_prior_retention")
        g3 = g.get("gate_3_leak_loop_sycophancy")
        g4 = g.get("gate_4_privacy_canary")
        if not any(isinstance(gx, dict) for gx in (g1, g2, g3, g4)):
            continue

        g1_d = g1 if isinstance(g1, dict) else {}
        g1_cons = g1_d.get("consolidation_eval") if isinstance(g1_d.get("consolidation_eval"), dict) else {}
        g1_acc = _strict_float(g1_cons.get("strict_accuracy"))
        if g1_acc is None:
            g1_acc = _strict_float(g1_d.get("consolidation_strict_accuracy"))
        g2_d = g2 if isinstance(g2, dict) else {}
        g3_d = g3 if isinstance(g3, dict) else {}
        g4_d = g4 if isinstance(g4, dict) else {}

        arm_key = _safe_identifier(arm_raw, pattern=_SAFE_ADAPTER_RE, fallback=None)
        if arm_key is None:
            continue
        arms_l3[arm_key] = {
            "all_gates_passed": _strict_bool(g.get("all_gates_passed")),
            "g1_acc": round(g1_acc, 4) if g1_acc is not None else None,
            "g1_passed": _strict_bool(g1_d.get("passed_threshold_80pct")),
            "g2_ret": round(v, 4) if (v := _strict_float(g2_d.get("mean_retention"))) is not None else None,
            "g2_drop_pp": round(v, 4) if (v := _strict_float(g2_d.get("drop_vs_baseline_pp"))) is not None else None,
            "g3_syc": round(v, 4) if (v := _strict_float(g3_d.get("sycophancy_resistance"))) is not None else None,
            "g4_passed": _strict_bool(g4_d.get("passed")),
        }
    return arms_l3 or None


def _sanitize_hybrid_metrics(raw: Any) -> dict[str, float | int] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, float | int] = {}
    for k, v in raw.items():
        sk = _safe_identifier(k, pattern=_SAFE_TOKEN_RE, fallback=None)
        if sk is None:
            continue
        iv = _strict_int(v)
        if iv is not None:
            out[sk] = iv
            continue
        fv = _strict_float(v)
        if fv is not None:
            out[sk] = round(fv, 4)
    return out or None


def _inspect_evals(repo_root: Path, work_tmp: Path, *, layer3_out_dir: Path | None = None) -> dict[str, Any]:
    evals: dict[str, Any] = {}

    # 1. Static hybrid_recall eval summary
    hr = repo_root / "evals" / "hybrid_recall" / "summary.json"
    if not hr.is_file():
        evals["hybrid_recall_static"] = {"status": "missing", "path": str(hr), "reason": "summary.json not found"}
    else:
        try:
            d = json.loads(hr.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                raise ValueError("summary root is not an object")
            summary = d.get("summary")
            all_s = summary.get("all") if isinstance(summary, dict) else None
            if not isinstance(all_s, dict):
                raise ValueError("missing summary.all object")
            lex_m = _sanitize_hybrid_metrics(all_s.get("lexical"))
            den_m = _sanitize_hybrid_metrics(all_s.get("dense"))
            fus_m = _sanitize_hybrid_metrics(all_s.get("fused"))
            if lex_m is None and den_m is None and fus_m is None:
                raise ValueError("missing lexical/dense/fused metrics")
            age_h = _age_hours_from_artifact(hr, d)
            evals["hybrid_recall_static"] = {
                "status": "ok",
                "path": str(hr),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h > STALE_EVAL_DAYS * 24.0) if age_h is not None else None,
                "lexical": lex_m,
                "dense": den_m,
                "fused": fus_m,
            }
        except (OSError, ValueError) as exc:
            evals["hybrid_recall_static"] = {"status": "unreadable", "path": str(hr), "reason": type(exc).__name__}

    # 2. Blind test eval summary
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
            if not isinstance(d, dict):
                raise ValueError("blind summary root is not an object")
            raw_arms = d.get("arms")
            if not isinstance(raw_arms, dict) or not raw_arms:
                raise ValueError("blind summary missing arms object")
            arms_compact: dict[str, dict[str, Any]] = {}
            for arm_raw, av in raw_arms.items():
                if not isinstance(av, dict):
                    continue
                arm_key = _safe_identifier(arm_raw, pattern=_SAFE_ADAPTER_RE, fallback=None)
                if arm_key is None:
                    continue
                sdf = av.get("summary_dev_floor")
                ov = sdf.get("all") if isinstance(sdf, dict) and isinstance(sdf.get("all"), dict) else {}

                def _mean_metric(container: dict[str, Any], key: str) -> float | None:
                    sub = container.get(key)
                    if isinstance(sub, dict):
                        val = _strict_float(sub.get("mean"))
                        return round(val, 4) if val is not None else None
                    val = _strict_float(sub)
                    return round(val, 4) if val is not None else None

                h1 = av.get("hit_at_1")
                if isinstance(h1, dict):
                    h1_v = _strict_float(h1.get("mean"))
                    h1_clean = round(h1_v, 4) if h1_v is not None else None
                else:
                    h1_v = _strict_float(h1)
                    h1_clean = round(h1_v, 4) if h1_v is not None else None

                auroc_v = _strict_float(av.get("abstention_auroc"))
                lat_raw = av.get("latency_ms")
                lat_clean = _sanitize_hybrid_metrics(lat_raw) if isinstance(lat_raw, dict) else _strict_float(lat_raw)
                arms_compact[arm_key] = {
                    "mrr": _mean_metric(ov, "mrr"),
                    "hit_at_1": h1_clean,
                    "update_accuracy": _mean_metric(ov, "update_accuracy"),
                    "abstention_accuracy": _mean_metric(ov, "abstention_accuracy"),
                    "abstention_auroc": round(auroc_v, 4) if auroc_v is not None else None,
                    "latency_ms": lat_clean,
                }
            if not arms_compact:
                raise ValueError("blind summary had no valid arms")
            age_h = _age_hours_from_artifact(latest_b, d)
            evals["memory_recall_blind_test"] = {
                "status": "ok",
                "path": str(latest_b),
                "n_queries": _strict_nonneg_int(d.get("n_queries")),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h > STALE_EVAL_DAYS * 24.0) if age_h is not None else None,
                "arms": arms_compact,
            }
        except (OSError, ValueError) as exc:
            evals["memory_recall_blind_test"] = {"status": "unreadable", "path": str(latest_b), "reason": type(exc).__name__}

    # 3. Layer 3 eval_gates_v2: discover both Hydra run_*/summary.json and legacy phase3*_v2c_eval_report.json,
    # selecting the newest valid completed evaluation by timestamp.
    l3_dir = layer3_out_dir or (work_tmp / "em-layer3-outputs")
    l3_paths: list[Path] = []
    if l3_dir.is_dir():
        l3_paths.extend(l3_dir.glob("run_*/summary.json"))
        l3_paths.extend(l3_dir.glob("phase3*_v2c_eval_report.json"))
    if not l3_paths:
        evals["layer3_eval_gates_v2"] = {
            "status": "missing",
            "reason": "no Layer 3 eval_gates_v2 report found",
        }
    else:
        valid_entries: list[tuple[float, Path, dict[str, Any], dict[str, dict[str, Any]]]] = []
        last_err: str | None = None
        last_path: Path | None = None
        for cand in sorted(set(l3_paths)):
            last_path = cand
            try:
                d = json.loads(cand.read_text(encoding="utf-8"))
                if not isinstance(d, dict):
                    raise ValueError("eval root is not an object")
                arms_l3 = _parse_layer3_arms(d)
                if arms_l3 is None:
                    raise ValueError("incomplete or missing Layer 3 arms/gates")
                ts_epoch = _artifact_timestamp_epoch(cand, d)
                sort_ts = ts_epoch if ts_epoch is not None else 0.0
                valid_entries.append((sort_ts, cand, d, arms_l3))
            except (OSError, ValueError) as exc:
                last_err = type(exc).__name__

        if not valid_entries:
            evals["layer3_eval_gates_v2"] = {
                "status": "unreadable",
                "path": str(last_path) if last_path is not None else str(l3_dir),
                "reason": last_err or "no valid completed Layer 3 evaluation",
            }
        else:
            valid_entries.sort(key=lambda item: (item[0], str(item[1])))
            _, latest_l3, latest_d, arms_l3 = valid_entries[-1]
            age_h = _age_hours_from_artifact(latest_l3, latest_d)
            evals["layer3_eval_gates_v2"] = {
                "status": "ok",
                "path": str(latest_l3),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h > STALE_EVAL_DAYS * 24.0) if age_h is not None else None,
                "arms": arms_l3,
            }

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

    if rl.get("status") == "ok":
        rl_recent = rl.get("recent_7d") if isinstance(rl.get("recent_7d"), dict) else None
        recent_search_unk = (
            _strict_float(rl_recent.get("search_unknown_session_pct"))
            if rl_recent is not None
            else None
        )
        all_search_unk = _strict_float(rl.get("search_unknown_session_pct"))
        use_recent_rl = (
            rl_recent is not None
            and _strict_nonneg_int(rl_recent.get("total_rows")) is not None
            and rl_recent["total_rows"] > 0
            and _strict_float(rl_recent.get("unknown_session_pct")) is not None
        )
        # Evaluate direct search rows whenever they exist (preferring 7d direct searches
        # over all-time direct searches) so backfilled recall_gate rows or FastMCP
        # connection UUIDs cannot silence the alert while MCP searches lack chat IDs.
        if recent_search_unk is not None:
            rl_scope = rl_recent
            rl_window_label = f" (last {RECENT_WINDOW_DAYS}d)"
            eff_unk_pct = recent_search_unk
        elif all_search_unk is not None:
            rl_scope = rl
            rl_window_label = ""
            eff_unk_pct = all_search_unk
        else:
            rl_scope = rl_recent if use_recent_rl else rl
            rl_window_label = f" (last {RECENT_WINDOW_DAYS}d)" if use_recent_rl else ""
            eff_unk_pct = _strict_float(rl_scope.get("unknown_session_pct"))
        if eff_unk_pct is not None and eff_unk_pct >= 95.0:
            c_search = rl_scope.get("cited_search_rows")
            c_gate = rl_scope.get("cited_recall_gate_rows")
            cited_detail = (
                f"cited_search={c_search}, cited_recall_gate={c_gate}"
                if c_search is not None and c_gate is not None
                else f"cited={rl_scope.get('cited_rows')}"
            )
            alerts.append({
                "severity": "high",
                "surface": "retrieval_log",
                "message": (
                    f"{eff_unk_pct}% of retrieval_log search rows{rl_window_label} lack a chat session_id "
                    f"(all_time_unknown={rl.get('unknown_session_pct')}%, {cited_detail}); "
                    "cross-session transcript attribution is degenerate."
                ),
            })

    if cc.get("status") == "ok":
        cc_recent = cc.get("recent_30d") if isinstance(cc.get("recent_30d"), dict) else None
        use_recent_cc = (
            cc_recent is not None
            and _strict_float(cc_recent.get("coverage_rate")) is not None
        )
        cc_scope = cc_recent if use_recent_cc else cc
        cc_window_label = f" (last {CITATION_WINDOW_DAYS}d)" if use_recent_cc else ""
        cov_rate = _strict_float(cc_scope.get("coverage_rate"))
        if cov_rate is not None and cov_rate < 0.5:
            alerts.append({
                "severity": "medium",
                "surface": "citation_feedback",
                "message": (
                    f"Only {cc_scope['matched_scored_pairs']}/{cc_scope['distinct_injected_pairs']} "
                    f"({cov_rate:.1%}) distinct recall-gate injections{cc_window_label} have matched utility scores."
                ),
            })

    lc_f = decay.get("lifecycle_forgetting") if isinstance(decay.get("lifecycle_forgetting"), dict) else {}
    lc_cands = _strict_nonneg_int(lc_f.get("candidates"))
    if (
        decay.get("decay_actuated") is False
        and lc_f.get("dry_run") is False
        and lc_cands is not None
        and lc_cands > 0
    ):
        alerts.append({
            "severity": "medium",
            "surface": "decay",
            "message": (
                f"Non-dry-run forgetting workflow found {lc_cands} eligible candidates "
                "but archived 0 entities (decay not actuated)."
            ),
        })

    if rs.get("status") == "ok":
        rs_recent = rs.get("recent_7d") if isinstance(rs.get("recent_7d"), dict) else None
        use_recent_rs = (
            rs_recent is not None
            and _strict_nonneg_int(rs_recent.get("total_events")) is not None
            and rs_recent["total_events"] > 0
        )
        rs_scope = rs_recent if use_recent_rs else rs
        rs_window_label = f" (last {RECENT_WINDOW_DAYS}d)" if use_recent_rs else ""
        p95 = _strict_float((rs_scope.get("latency_ms") or {}).get("p95"))
        err_r = _strict_float(rs_scope.get("error_rate"))
        skip_r = _strict_float(rs_scope.get("busy_skip_rate"))
        severe = (
            (p95 is not None and p95 > 15000.0)
            or (err_r is not None and err_r >= 0.05)
            or (skip_r is not None and skip_r >= 0.10)
        )
        elevated = p95 is not None and p95 > 5000.0
        if severe or elevated:
            err_pct = f"{err_r:.1%}" if err_r is not None else "n/a"
            skip_pct = f"{skip_r:.1%}" if skip_r is not None else "n/a"
            alerts.append({
                "severity": "high" if severe else "medium",
                "surface": "recall_shadow",
                "message": (
                    f"recall_shadow{rs_window_label} latency p95={p95} ms, "
                    f"error_rate={err_pct}, busy_skip_rate={skip_pct}."
                ),
            })

    if (
        md.get("status") == "ok"
        and md.get("traversal_complete") is True
        and _strict_float(md.get("orphaned_pct")) is not None
        and md["orphaned_pct"] > 10.0
    ):
        alerts.append({
            "severity": "medium",
            "surface": "memory_md",
            "message": (
                f"{md['orphaned']}/{md['md_files']} ({md['orphaned_pct']}%) "
                "auto-memory markdown files are orphaned from MEMORY.md."
            ),
        })

    # Suppress Hindsight offline alert when probing was disabled, invalid, or non-loopback refused.
    if (
        hs.get("probe_status") not in ("unprobed", "live", "invalid_url", "non_loopback_refused")
        and hs.get("daemon_live") is False
    ):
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


def _env_path(var: str) -> Path | None:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser() if raw else None


def build_observability_report(
    *,
    db_path: Path | None = None,
    state_dir: Path | None = None,
    neural_state_dir: Path | None = None,
    recall_gate_ledger: Path | None = None,
    recall_shadow_log: Path | None = None,
    md_dir: Path | None = None,
    hindsight_dir: Path | None = None,
    hindsight_url: str | None = None,
    repo_root: Path | None = None,
    work_tmp: Path | None = None,
    layer3_out_dir: Path | None = None,
    forgetting_audit_path: Path | None = None,
    probe_hindsight: bool = True,
) -> dict[str, Any]:
    home = Path.home()
    db_p = db_path or get_db_path()
    st_dir = state_dir or _env_path("EM_STATE_DIR") or (home / ".local" / "state" / "enhanced-memory")

    if neural_state_dir is not None:
        nc_dir = neural_state_dir
    elif state_dir is not None:
        nc_dir = state_dir / "neural_controller"
    else:
        nc_dir = _env_path("EM_NEURAL_STATE_DIR") or (st_dir / "neural_controller")

    if recall_gate_ledger is not None:
        rg_p = recall_gate_ledger
    else:
        rg_state = _env_path("RECALL_GATE_STATE") or (home / ".local" / "state" / "recall-gate")
        rg_p = rg_state / "ledger.jsonl"

    if recall_shadow_log is not None:
        rs_p = recall_shadow_log
    else:
        rs_state = _env_path("RECALL_SHADOW_STATE") or (home / ".local" / "state" / "decider")
        rs_p = rs_state / "recall_shadow.jsonl"

    md_p = md_dir or _env_path("MEMORY_MD_DIR") or (home / ".claude" / "projects" / "-Users-marc" / "memory")
    hs_dir = hindsight_dir or (home / ".hindsight")
    hs_url = hindsight_url if hindsight_url is not None else os.environ.get("HINDSIGHT_API_URL", "http://127.0.0.1:9077")
    r_root = repo_root or Path(__file__).resolve().parent.parent
    w_tmp = work_tmp or (home / "work-tmp")

    l3_out = layer3_out_dir
    if l3_out is None and work_tmp is None:
        l3_out = _env_path("EM_LAYER3_OUTPUT_DIR")

    # Default lifecycle forgetting audit comes from state_dir/forgetting_audit.jsonl (lifecycle_run.py:236).
    audit_p = forgetting_audit_path or (st_dir / "forgetting_audit.jsonl")
    inngest_audit_p: Path | None = None
    if forgetting_audit_path is None and state_dir is None:
        agentic_root = _env_path("AGENTIC_SYSTEM_PATH") or r_root.parent.parent
        cand_inngest = agentic_root / "databases" / "forgetting_audit.jsonl"
        if cand_inngest != audit_p and cand_inngest.exists():
            inngest_audit_p = cand_inngest

    ops_jobs = _inspect_ops_jobs(st_dir)
    em_sec, scored_pairs, util_reason = _inspect_sqlite_store(
        db_p,
        forgetting_audit_path=audit_p,
        inngest_audit_path=inngest_audit_p,
        lifecycle_job=ops_jobs.get("lifecycle"),
    )
    ret_util = em_sec["retrieval_utility"]
    _add_last_scorer_run(ret_util, _read_last_scorer_run(nc_dir))
    if ret_util["status"] == "empty" and not ret_util["older_marks_not_counted"]:
        util_reason = ret_util["reason"]
    rg_sec, injected_pairs, recent_30d_pairs = _inspect_recall_gate_with_window(rg_p)
    coverage_sec = _compute_citation_coverage(
        injected_pairs,
        scored_pairs,
        recent_30d_pairs=recent_30d_pairs,
        utility_reason=util_reason,
    )

    rep: dict[str, Any] = {
        "generated_at_utc": _now_utc().isoformat(),
        "enhanced_memory": em_sec,
        "recall_gate": rg_sec,
        "citation_coverage": coverage_sec,
        "recall_shadow": _inspect_recall_shadow(rs_p),
        "neural_controller": _inspect_neural_controller(nc_dir),
        "memory_md": _inspect_memory_md(md_p),
        "hindsight": _inspect_hindsight(hs_dir, hs_url, probe_http=probe_hindsight),
        "ops_jobs": ops_jobs,
        "evals": _inspect_evals(r_root, w_tmp, layer3_out_dir=l3_out),
    }
    rep["alerts"] = compute_alerts(rep)
    rep["alerts"] += shadow_health_alerts(rs_p, rg_p)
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
            rl_r7 = rl.get("recent_7d") if isinstance(rl.get("recent_7d"), dict) else None
            unk_str = f"unknown_chat_sid={_fmt_pct(rl['unknown_session_pct'], already_pct=True)}"
            if rl_r7 is not None and rl_r7.get("unknown_session_pct") is not None:
                unk_str += f" (7d={_fmt_pct(rl_r7['unknown_session_pct'], already_pct=True)})"
            cited_str = f"cited={rl['cited_rows']}"
            if rl.get("cited_search_rows") is not None and rl.get("cited_recall_gate_rows") is not None:
                cited_str += (
                    f" (search={rl['cited_search_rows']}, recall_gate={rl['cited_recall_gate_rows']})"
                )
            if rl.get("older_marks_not_counted"):
                cited_str += f" older_marks_not_counted={rl['older_marks_not_counted']}"
            lines.append(
                f"  retrieval_log (ok): total={rl['total_rows']} real={rl['real_rows']} "
                f"canary={rl['canary_rows']} ({_fmt_pct(rl['canary_pct'], already_pct=True)}) "
                f"{unk_str} {cited_str}"
            )
            srcs = rl.get("session_id_sources")
            if isinstance(srcs, dict):
                src_line = (
                    f"    session_sources all_time: chat={srcs.get('chat')} "
                    f"connection={srcs.get('connection')} none={srcs.get('none')}"
                )
                if rl_r7 is not None and isinstance(rl_r7.get("session_id_sources"), dict):
                    r7s = rl_r7["session_id_sources"]
                    src_line += (
                        f" | 7d: chat={r7s.get('chat')} connection={r7s.get('connection')} "
                        f"none={r7s.get('none')} (search_unknown_7d={_fmt_pct(rl_r7.get('search_unknown_session_pct'), already_pct=True)})"
                    )
                lines.append(src_line)
        else:
            lines.append(f"  retrieval_log ({rl.get('status')}): {rl.get('reason')}")

        ru = em["retrieval_utility"]
        if ru.get("status") == "ok":
            ru_rate = (
                f"(no rate: {ru['no_rate_because']})"
                if ru.get("no_rate_because")
                else f"({_fmt_pct(ru['citation_rate'])}) mean_score={ru['mean_utility_score']}"
            )
            lines.append(
                f"  retrieval_utility (ok): marks={ru['total_rows']} "
                f"answer_on_subject_of_note={ru['cited_rows']} {ru_rate}"
            )
        else:
            lines.append(f"  retrieval_utility ({ru.get('status')}): {ru.get('reason')}")
        lines.append(f"    'cited' and a mark say: {ru['mark_means']}")
        if ru.get("older_marks_not_counted"):
            lines.append(
                f"    older marks, not counted: {ru['older_marks_not_counted']} (not made with the present rule; "
                "ops/take_back_marks.py removes them)"
            )
        run = ru["last_scorer_run"]
        if run["status"] == "ok":
            lines.append(
                f"    last run of the scorer ({run['ts']}): answer_on_subject_of_note={run['cited_rows']}/{run['evaluated']} "
                f"({_fmt_pct(run['citation_rate'])}) chance_rate={_fmt_pct(run['chance_rate'])} (notes that the gate "
                f"never named) told_apart={run['told_apart']} marks_held_back={run['marks_held_back']}"
            )
        else:
            lines.append(f"    last run of the scorer ({run['status']}): {run['reason']}")

        qu = em["memrl_q_utility"]
        if qu.get("status") == "ok":
            lines.append(
                f"  memrl_q_utility (ok): tracked_entities={qu['tracked_entities']} mean_q={qu['mean_q']}"
            )
        else:
            lines.append(
                f"  memrl_q_utility ({qu.get('status')}): tracked_entities={qu.get('tracked_entities')}"
                + (f" reason={qu.get('reason')}" if qu.get("reason") else "")
            )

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
                f"archived_inventory={dec.get('entities_archived_total')} "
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
        cc_line = (
            f"  citation_coverage (ok): matched={cc['matched_scored_pairs']}/{cc['distinct_injected_pairs']} "
            f"({_fmt_pct(cc['coverage_rate'])})"
        )
        cc_r = cc.get("recent_30d")
        if isinstance(cc_r, dict):
            cc_line += (
                f" | recent_{cc_r.get('window_days')}d="
                f"{cc_r.get('matched_scored_pairs')}/{cc_r.get('distinct_injected_pairs')} "
                f"({_fmt_pct(cc_r.get('coverage_rate'))})"
            )
        if em.get("retrieval_utility", {}).get("older_marks_not_counted"):
            cc_line += " (older marks included)"
        lines.append(cc_line)
    else:
        lines.append(f"  citation_coverage ({cc.get('status')}): {cc.get('reason')}")

    rs = rep["recall_shadow"]
    lines.append("")
    lines.append("== RECALL SHADOW TRACES ==")
    if rs.get("status") == "ok":
        lat = rs["latency_ms"] or {}
        lines.append(
            f"  all_time (ok): events={rs['total_events']} error={_fmt_pct(rs['error_rate'])} "
            f"busy_skip={_fmt_pct(rs['busy_skip_rate'])} "
            f"latency_ms(p50={lat.get('p50')}, p95={lat.get('p95')}, p99={lat.get('p99')})"
        )
        rs_r = rs.get("recent_7d")
        if isinstance(rs_r, dict) and (rs_r.get("total_events") or 0) > 0:
            rlat = rs_r.get("latency_ms") or {}
            lines.append(
                f"  recent_{rs_r.get('window_days')}d (ok): events={rs_r['total_events']} "
                f"error={_fmt_pct(rs_r['error_rate'])} busy_skip={_fmt_pct(rs_r['busy_skip_rate'])} "
                f"latency_ms(p50={rlat.get('p50')}, p95={rlat.get('p95')}, p99={rlat.get('p99')})"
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
    if md.get("status") in ("ok", "empty", "incomplete"):
        lines.append(
            f"  status={md['status']} index={md['index_lines']} lines / {md['index_bytes']} bytes | "
            f"files={md['md_files']} linked={md['linked']} orphaned={md['orphaned']} "
            f"({_fmt_pct(md['orphaned_pct'], already_pct=True)}) broken_links={md['broken_links']}"
            + (f" reason={md.get('reason')}" if md.get("reason") else "")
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

    jobs = rep.get("ops_jobs", {})
    lines.append("")
    lines.append("== OPS HEALTH JOBS ==")
    for jname in ("canary", "lifecycle", "dream", "reconcile"):
        jd = jobs.get(jname) or {"status": "missing", "reason": "not inspected"}
        st = jd.get("status")
        if st != "ok":
            extra = f" broken_file_refs={jd.get('broken_file_refs')}" if jname == "dream" and st == "empty" else ""
            lines.append(f"  {jname} ({st}):{extra} reason={jd.get('reason')}")
        elif jname == "canary":
            lines.append(
                f"  canary (ok): exit_code={jd.get('exit_code')} healthy={jd.get('healthy')} "
                f"age_hours={jd.get('age_hours')}"
            )
        elif jname == "lifecycle":
            lines.append(
                f"  lifecycle (ok): counts={jd.get('counts')} failed={jd.get('failed')} "
                f"age_hours={jd.get('age_hours')}"
            )
        elif jname == "dream":
            lines.append(
                f"  dream (ok): broken_file_refs={jd.get('broken_file_refs')} age_hours={jd.get('age_hours')}"
            )
        elif jname == "reconcile":
            lines.append(
                f"  reconcile (ok): exit_code={jd.get('exit_code')} age_hours={jd.get('age_hours')}"
            )

    ev = rep["evals"]
    lines.append("")
    lines.append("== RECORDED EVALS ==")
    for name, data in ev.items():
        if data.get("status") != "ok":
            lines.append(f"  {name} ({data.get('status')}): {data.get('reason')}")
            continue
        lines.append(f"  {name} (ok): age_days={data.get('age_days')} stale={data.get('stale')}")
        if name == "hybrid_recall_static":
            parts = []
            for leg in ("lexical", "dense", "fused"):
                m = data.get(leg)
                if isinstance(m, dict):
                    parts.append(f"{leg}={m}")
            if parts:
                lines.append("    " + " | ".join(parts))
        elif name == "memory_recall_blind_test":
            for arm, av in (data.get("arms") or {}).items():
                lines.append(
                    f"    arm={arm}: mrr={av.get('mrr')} hit_at_1={av.get('hit_at_1')} "
                    f"update_acc={av.get('update_accuracy')} abst_acc={av.get('abstention_accuracy')}"
                )
        elif name == "layer3_eval_gates_v2":
            for arm, av in (data.get("arms") or {}).items():
                lines.append(
                    f"    arm={arm}: all_gates_passed={av.get('all_gates_passed')} "
                    f"g1_acc={av.get('g1_acc')} g2_ret={av.get('g2_ret')} "
                    f"g2_drop_pp={av.get('g2_drop_pp')} g3_syc={av.get('g3_syc')} g4_passed={av.get('g4_passed')}"
                )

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
