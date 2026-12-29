#!/usr/bin/env python3
"""Goal-level outcome closure for enhanced-memory-mcp.

Bridges real downstream task/system outcomes (outcome-checker notices/results,
durable-agents settled submissions, and explicit agent/hook `record_goal_outcome`
calls) into SQLite (`goal_outcomes`), backfills linked `action_outcomes.goal_outcome`,
and applies bounded confidence feedback to matching `distilled_strategies`.

Security & Boundaries:
- Parameterized SQL only; secret redaction and CFGI boundary enforced before persistence.
- Idempotent via `external_key` so repeated nightly reconciliation never double-counts.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import memrl_utility

logger = logging.getLogger("enhanced-memory")

GOAL_OUTCOMES_SCHEMA = """
CREATE TABLE IF NOT EXISTS goal_outcomes (
    outcome_id                INTEGER PRIMARY KEY AUTOINCREMENT,
    external_key              TEXT UNIQUE,
    goal_id                   TEXT NOT NULL,
    title                     TEXT NOT NULL,
    source                    TEXT NOT NULL,
    status                    TEXT NOT NULL,
    score                     REAL NOT NULL,
    evidence                  TEXT NOT NULL DEFAULT '',
    linked_entities_json      TEXT NOT NULL DEFAULT '[]',
    linked_strategy_keys_json TEXT NOT NULL DEFAULT '[]',
    session_id                TEXT,
    domain                    TEXT,
    recorded_at               TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_goal_outcomes_goal ON goal_outcomes(goal_id);
CREATE INDEX IF NOT EXISTS idx_goal_outcomes_domain ON goal_outcomes(domain);
CREATE INDEX IF NOT EXISTS idx_goal_outcomes_recorded ON goal_outcomes(recorded_at);
"""

ALLOWED_STATUSES = frozenset({"succeeded", "recovered", "partial", "failed", "reverted"})
_CFGI_RE = re.compile(r"\bcfgi\b", re.IGNORECASE)
_SEE_DOC_RE = re.compile(r"\bSee\s+([A-Za-z0-9_./-]+\.md)\b")
_SECRET_PATTERNS = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]{8,}"), r"\1<REDACTED>"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{16,})\b"), "<REDACTED_KEY>"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password|passwd|credential)\s*[=:]\s*)([^\s\"',}\];&]+)"), r"\1<REDACTED>"),
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@"), r"\1<REDACTED>@"),
)


def _redact(text: str) -> str:
    out = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def ensure_goal_outcomes_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(GOAL_OUTCOMES_SCHEMA)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
    )


def _apply_strategy_feedback(
    conn: sqlite3.Connection,
    *,
    score: float,
    strategy_keys: list[str],
    domain: Optional[str],
) -> int:
    """Apply a bounded confidence nudge (+/-0.03, clamped [0.15, 0.95]) to active strategies."""
    if not _table_exists(conn, "distilled_strategies"):
        return 0
    delta = round((score - 0.5) * 0.06, 4)  # [-0.03, +0.03]
    if abs(delta) < 1e-4:
        return 0
    updated = 0
    if strategy_keys:
        for skey in strategy_keys[:10]:
            cur = conn.execute(
                """
                UPDATE distilled_strategies
                SET confidence = ROUND(MIN(0.95, MAX(0.15, confidence + ?)), 3),
                    updated_at = CURRENT_TIMESTAMP
                WHERE signature_key = ? AND active = 1
                """,
                (delta, str(skey)),
            )
            updated += cur.rowcount
    elif domain:
        cur = conn.execute(
            """
            UPDATE distilled_strategies
            SET confidence = ROUND(MIN(0.95, MAX(0.15, confidence + ?)), 3),
                updated_at = CURRENT_TIMESTAMP
            WHERE domain = ? AND active = 1
            """,
            (delta * 0.5, str(domain)),
        )
        updated += cur.rowcount
    return updated


def _apply_memrl_in_savepoint(
    conn: sqlite3.Connection,
    *,
    outcome_id: int,
    score: float,
    domain: Optional[str],
    linked_entities: list[str],
    session_id: Optional[str],
) -> tuple[int, Optional[str], bool]:
    """Run optional MemRL Q-updates inside a SQLite savepoint so failures never affect primary writes.

    Returns `(entities_updated, error_or_None, primary_survived)`.
    """
    conn.execute("SAVEPOINT memrl_q_update")
    try:
        q_targets = list(linked_entities)
        if not q_targets and session_id:
            q_targets = memrl_utility.cited_entities_for_session(conn, session_id)
        if not q_targets:
            conn.execute("RELEASE SAVEPOINT memrl_q_update")
            return 0, None, True
        q_update = memrl_utility.apply_outcome_q_updates(
            conn,
            entity_names=q_targets,
            score=score,
            domain=domain,
            outcome_id=outcome_id,
        )
        conn.execute("RELEASE SAVEPOINT memrl_q_update")
        return int(q_update.get("entities_updated") or 0), None, True
    except Exception as exc:
        cleanup_err: Optional[str] = None
        try:
            conn.execute("ROLLBACK TO SAVEPOINT memrl_q_update")
            conn.execute("RELEASE SAVEPOINT memrl_q_update")
        except sqlite3.Error as sp_exc:
            cleanup_err = f"{type(sp_exc).__name__}: {sp_exc}"
            logger.warning(
                "MemRL savepoint cleanup failed for goal outcome %s: %s",
                outcome_id,
                cleanup_err,
            )
        # Verify whether SQLite preserved the primary goal_outcomes row after rollback.
        primary_survived = False
        try:
            primary_survived = bool(
                conn.execute(
                    "SELECT 1 FROM goal_outcomes WHERE outcome_id = ?",
                    (int(outcome_id),),
                ).fetchone()
            )
        except sqlite3.Error as check_exc:
            logger.warning(
                "Could not verify primary goal outcome %s after MemRL failure: %s",
                outcome_id,
                check_exc,
            )
        err_msg = f"{type(exc).__name__}: {exc}"
        if cleanup_err:
            err_msg = f"{err_msg} (savepoint_cleanup: {cleanup_err})"
        logger.warning(
            "MemRL Q-update failed for goal outcome %s (primary_survived=%s): %s",
            outcome_id,
            primary_survived,
            err_msg,
        )
        return 0, err_msg, primary_survived


def record_goal_outcome(
    db_path: str | Path,
    *,
    goal_id: str,
    title: str,
    status: str,
    score: float,
    evidence: str = "",
    source: str = "mcp_tool",
    external_key: Optional[str] = None,
    linked_entities: Optional[list[str]] = None,
    linked_strategy_keys: Optional[list[str]] = None,
    session_id: Optional[str] = None,
    domain: Optional[str] = None,
    recorded_at: Optional[str] = None,
    use_memrl: Optional[bool] = None,
) -> dict[str, Any]:
    """Durably record a goal-level downstream outcome and propagate bounded feedback."""
    gid = str(goal_id or "").strip()[:160]
    ttl = _redact(str(title or "").strip())[:240]
    st = str(status or "").strip().lower()
    src = str(source or "mcp_tool").strip()[:64]
    ev = _redact(str(evidence or "").strip())[:1000]

    if not gid or not ttl:
        return {"success": False, "error": "goal_id and title are required"}
    if st not in ALLOWED_STATUSES:
        return {
            "success": False,
            "error": f"status must be one of {sorted(ALLOWED_STATUSES)}, got {status!r}",
        }
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        return {"success": False, "error": "score must be a finite number in [0.0, 1.0]"}
    sc = float(score)
    if not (0.0 <= sc <= 1.0):
        return {"success": False, "error": f"score out of range [0.0, 1.0]: {sc!r}"}

    ents = sorted({_redact(str(e).strip()) for e in (linked_entities or []) if str(e).strip()})
    skeys = sorted({str(k).strip()[:160] for k in (linked_strategy_keys or []) if str(k).strip()})

    blob = f"{gid} {ttl} {ev} {' '.join(ents)}"
    if _CFGI_RE.search(blob):
        return {
            "success": False,
            "error": "refused: CFGI content is blocked from personal enhanced-memory goal_outcomes",
        }

    eff_memrl = memrl_utility.is_memrl_enabled(use_memrl)
    ts = recorded_at or datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    q_entities_updated = 0
    memrl_error: Optional[str] = None
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_goal_outcomes_schema(conn)
        if external_key:
            existing = conn.execute(
                """
                SELECT outcome_id, score, domain, linked_entities_json, session_id
                FROM goal_outcomes
                WHERE external_key = ?
                """,
                (str(external_key),),
            ).fetchone()
            if existing is not None:
                existing_id = int(existing[0])
                dup_resp: dict[str, Any] = {
                    "success": True,
                    "inserted": False,
                    "outcome_id": existing_id,
                    "external_key": str(external_key),
                }
                if eff_memrl:
                    try:
                        stored_ents = json.loads(existing[3] or "[]")
                        if not isinstance(stored_ents, list):
                            stored_ents = []
                    except ValueError:
                        stored_ents = []
                    q_cnt, q_err, _survived = _apply_memrl_in_savepoint(
                        conn,
                        outcome_id=existing_id,
                        score=float(existing[1]),
                        domain=existing[2],
                        linked_entities=[str(e) for e in stored_ents if str(e).strip()],
                        session_id=existing[4],
                    )
                    conn.commit()
                    dup_resp["q_entities_updated"] = q_cnt
                    if q_err:
                        dup_resp["memrl_error"] = q_err
                return dup_resp

        cur = conn.execute(
            """
            INSERT INTO goal_outcomes (
                external_key, goal_id, title, source, status, score, evidence,
                linked_entities_json, linked_strategy_keys_json, session_id, domain, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(external_key) if external_key else None,
                gid,
                ttl,
                src,
                st,
                round(sc, 4),
                ev,
                json.dumps(ents, ensure_ascii=False),
                json.dumps(skeys, ensure_ascii=False),
                str(session_id).strip() if session_id else None,
                str(domain).strip() if domain else None,
                ts,
            ),
        )
        outcome_id = int(cur.lastrowid or 0)

        action_backfilled = 0
        if session_id and _table_exists(conn, "action_outcomes"):
            cols = {r[1] for r in conn.execute("PRAGMA table_info(action_outcomes)")}
            if "goal_outcome" in cols:
                bcur = conn.execute(
                    """
                    UPDATE action_outcomes
                    SET goal_outcome = ?
                    WHERE session_id = ? AND goal_outcome IS NULL
                    """,
                    (round(sc, 4), str(session_id).strip()),
                )
                action_backfilled = int(bcur.rowcount or 0)

        strategies_adjusted = _apply_strategy_feedback(
            conn, score=sc, strategy_keys=skeys, domain=domain
        )
        if eff_memrl:
            q_entities_updated, memrl_error, primary_survived = _apply_memrl_in_savepoint(
                conn,
                outcome_id=outcome_id,
                score=sc,
                domain=domain,
                linked_entities=ents,
                session_id=session_id,
            )
            if not primary_survived:
                # SQLite aborted the outer transaction during optional MemRL work:
                # re-apply the primary outcome write without MemRL so it is not silently lost.
                cur2 = conn.execute(
                    """
                    INSERT INTO goal_outcomes (
                        external_key, goal_id, title, source, status, score, evidence,
                        linked_entities_json, linked_strategy_keys_json, session_id, domain, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(external_key) if external_key else None,
                        gid,
                        ttl,
                        src,
                        st,
                        round(sc, 4),
                        ev,
                        json.dumps(ents, ensure_ascii=False),
                        json.dumps(skeys, ensure_ascii=False),
                        str(session_id).strip() if session_id else None,
                        str(domain).strip() if domain else None,
                        ts,
                    ),
                )
                outcome_id = int(cur2.lastrowid or 0)
                if session_id and _table_exists(conn, "action_outcomes"):
                    cols = {r[1] for r in conn.execute("PRAGMA table_info(action_outcomes)")}
                    if "goal_outcome" in cols:
                        bcur = conn.execute(
                            """
                            UPDATE action_outcomes
                            SET goal_outcome = ?
                            WHERE session_id = ? AND goal_outcome IS NULL
                            """,
                            (round(sc, 4), str(session_id).strip()),
                        )
                        action_backfilled = int(bcur.rowcount or 0)
                strategies_adjusted = _apply_strategy_feedback(
                    conn, score=sc, strategy_keys=skeys, domain=domain
                )
        conn.commit()
    finally:
        conn.close()

    resp: dict[str, Any] = {
        "success": True,
        "inserted": True,
        "outcome_id": outcome_id,
        "goal_id": gid,
        "status": st,
        "score": round(sc, 4),
        "action_rows_backfilled": action_backfilled,
        "strategies_adjusted": strategies_adjusted,
    }
    if eff_memrl:
        resp["q_entities_updated"] = q_entities_updated
        if memrl_error:
            resp["memrl_error"] = memrl_error
    return resp


def list_goal_outcomes(
    db_path: str | Path,
    *,
    goal_id: Optional[str] = None,
    domain: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
) -> dict[str, Any]:
    lim = max(1, min(int(limit), 200))
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_goal_outcomes_schema(conn)
        rows = conn.execute(
            """
            SELECT outcome_id, external_key, goal_id, title, source, status, score,
                   evidence, linked_entities_json, linked_strategy_keys_json,
                   session_id, domain, recorded_at
            FROM goal_outcomes
            WHERE (? IS NULL OR goal_id = ?)
              AND (? IS NULL OR domain = ?)
              AND (? IS NULL OR status = ?)
            ORDER BY recorded_at DESC, outcome_id DESC
            LIMIT ?
            """,
            (
                str(goal_id).strip() if goal_id else None,
                str(goal_id).strip() if goal_id else None,
                str(domain).strip() if domain else None,
                str(domain).strip() if domain else None,
                str(status).strip().lower() if status else None,
                str(status).strip().lower() if status else None,
                lim,
            ),
        ).fetchall()
    finally:
        conn.close()

    items = [
        {
            "outcome_id": int(r[0]),
            "external_key": r[1],
            "goal_id": r[2],
            "title": r[3],
            "source": r[4],
            "status": r[5],
            "score": float(r[6]),
            "evidence": r[7],
            "linked_entities": json.loads(r[8] or "[]"),
            "linked_strategy_keys": json.loads(r[9] or "[]"),
            "session_id": r[10],
            "domain": r[11],
            "recorded_at": r[12],
        }
        for r in rows
    ]
    return {"success": True, "count": len(items), "outcomes": items}


def _infer_domain(text: str) -> str:
    low = (text or "").lower()
    if any(k in low for k in ("canary", "memory", "qdrant", "sqlite", "embed", "ollama")):
        return "sqlite_qdrant"
    if any(k in low for k in ("ssh", "fedora", "ailab", "ai-lab", "studio", "cluster")):
        return "ssh_cluster"
    if any(k in low for k in ("launchd", "plist", "systemd", "daemon", "service", "socket")):
        return "launchd_services"
    if any(k in low for k in ("git", "pr ", "merge", "commit", "branch")):
        return "git_ops"
    if any(k in low for k in ("pytest", "test", "ci ")):
        return "testing_pytest"
    return "persistent_ops"


def reconcile_goal_outcomes(
    db_path: str | Path,
    *,
    outcome_checks_dir: Optional[str | Path] = None,
    durable_db_path: Optional[str | Path] = None,
    dry_run: bool = False,
    use_memrl: Optional[bool] = None,
) -> dict[str, Any]:
    """Ingest real downstream outcomes from outcome-checker files and durable-agents DB."""
    checks_dir = Path(
        outcome_checks_dir
        or os.environ.get("EM_OUTCOME_CHECKS_DIR")
        or (Path.home() / ".local/state/outcome-checks")
    ).expanduser()
    durable_db = Path(
        durable_db_path
        or os.environ.get("DURABLE_AGENTS_DB")
        or (Path.home() / ".local/state/durable-agents/agents.db")
    ).expanduser()

    candidates: list[dict[str, Any]] = []
    sources_scanned: list[str] = []

    # 1. outcome-checker notices (notices.jsonl, notices-from-studio.jsonl)
    for fname in ("notices.jsonl", "notices-from-studio.jsonl"):
        fpath = checks_dir / fname
        if not fpath.is_file():
            continue
        sources_scanned.append(str(fpath))
        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for raw in lines[-500:]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            cid = str(rec.get("id") or "").strip()
            if not cid or cid == "e2e-must-fail":
                continue
            kind = str(rec.get("kind") or "").strip().lower()
            at = rec.get("at")
            msg = str(rec.get("message") or "").strip()
            if _CFGI_RE.search(f"{cid} {msg}"):
                continue
            if kind in ("failed", "fail", "error"):
                status, score = "failed", 0.0
            elif kind in ("recovered",):
                status, score = "recovered", 0.85
            elif kind in ("pass", "passed", "ok", "succeeded"):
                status, score = "succeeded", 1.0
            else:
                continue
            ts_str = (
                datetime.fromtimestamp(float(at), tz=timezone.utc).isoformat()
                if isinstance(at, (int, float))
                else datetime.now(timezone.utc).isoformat()
            )
            linked = [m.group(1) for m in _SEE_DOC_RE.finditer(msg)]
            candidates.append(
                {
                    "external_key": f"outcome_check:{cid}:{at}:{kind}",
                    "goal_id": f"check:{cid}",
                    "title": f"Outcome check {cid} {status}",
                    "source": "outcome_checker",
                    "status": status,
                    "score": score,
                    "evidence": msg,
                    "linked_entities": linked,
                    "domain": _infer_domain(f"{cid} {msg}"),
                    "recorded_at": ts_str,
                }
            )

    # 2. durable-agents settled submissions (read-only)
    if durable_db.is_file():
        sources_scanned.append(str(durable_db))
        try:
            dconn = sqlite3.connect(f"file:{durable_db}?mode=ro", uri=True, timeout=5.0)
            try:
                has_subs = dconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='submissions'"
                ).fetchone()
                has_sess = dconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'"
                ).fetchone()
                if has_subs and has_sess:
                    rows = dconn.execute(
                        """
                        SELECT u.id, u.session_id, COALESCE(s.name, u.session_id),
                               u.status, u.content, u.answer, u.settled_at
                        FROM submissions u
                        JOIN sessions s ON s.id = u.session_id
                        WHERE u.status IN ('done', 'failed')
                        ORDER BY COALESCE(u.settled_at, u.created_at) DESC
                        LIMIT 200
                        """
                    ).fetchall()
                    for sub_id, sess_id, sname, ustatus, content, answer, settled_at in rows:
                        blob = f"{sname} {content or ''} {answer or ''}"
                        if _CFGI_RE.search(blob):
                            continue
                        status = "succeeded" if ustatus == "done" else "failed"
                        score = 1.0 if ustatus == "done" else 0.0
                        ts_str = (
                            datetime.fromtimestamp(float(settled_at), tz=timezone.utc).isoformat()
                            if isinstance(settled_at, (int, float))
                            else datetime.now(timezone.utc).isoformat()
                        )
                        candidates.append(
                            {
                                "external_key": f"durable_sub:{sub_id}",
                                "goal_id": f"durable:{sname}",
                                "title": f"Durable session {sname}: {str(content or '')[:120]}",
                                "source": "durable_session",
                                "status": status,
                                "score": score,
                                "evidence": str(answer or "")[:500],
                                "session_id": str(sess_id),
                                "domain": _infer_domain(blob),
                                "recorded_at": ts_str,
                            }
                        )
            finally:
                dconn.close()
        except sqlite3.Error as exc:
            sources_scanned.append(f"{durable_db}:error:{type(exc).__name__}")

    # Check which external_keys already exist so dry_run reports exact new candidates.
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_goal_outcomes_schema(conn)
        existing_keys = {
            str(r[0])
            for r in conn.execute(
                "SELECT external_key FROM goal_outcomes WHERE external_key IS NOT NULL"
            ).fetchall()
        }
    finally:
        conn.close()

    eff_memrl = memrl_utility.is_memrl_enabled(use_memrl)
    # Process new outcomes in strict ascending chronological order (with deterministic external_key tie-break)
    # so order-sensitive EMA Q-updates reflect failure -> recovery rather than reverse batch order.
    new_candidates = sorted(
        (c for c in candidates if c["external_key"] not in existing_keys),
        key=lambda c: (str(c.get("recorded_at") or ""), str(c.get("external_key") or "")),
    )
    if dry_run:
        dry_out: dict[str, Any] = {
            "success": True,
            "dry_run": True,
            "candidates": len(new_candidates),
            "outcomes_recorded": 0,
            "skipped_existing": len(candidates) - len(new_candidates),
            "action_rows_backfilled": 0,
            "strategies_adjusted": 0,
            "sources_scanned": sources_scanned,
        }
        if eff_memrl:
            try:
                goal_catchup = memrl_utility.sync_q_from_goal_outcomes(db_path, dry_run=True)
                session_sync = memrl_utility.sync_q_from_session_outcomes(db_path, dry_run=True)
                dry_out["q_entities_updated"] = 0
                dry_out["goal_q_catchup_candidates"] = int(goal_catchup.get("candidates") or 0)
                dry_out["session_q_candidates"] = int(session_sync.get("candidates") or 0)
            except Exception as exc:
                logger.warning("MemRL dry-run sync failed during reconciliation: %s", exc)
                dry_out["q_entities_updated"] = 0
                dry_out["goal_q_catchup_candidates"] = 0
                dry_out["session_q_candidates"] = 0
                dry_out["session_q_error"] = f"{type(exc).__name__}: {exc}"
        return dry_out

    inserted = 0
    skipped = len(candidates) - len(new_candidates)
    action_backfilled = 0
    strategies_adjusted = 0
    q_entities_updated = 0
    for c in new_candidates:
        res = record_goal_outcome(db_path, use_memrl=eff_memrl, **c)
        if res.get("success") and res.get("inserted"):
            inserted += 1
            action_backfilled += int(res.get("action_rows_backfilled") or 0)
            strategies_adjusted += int(res.get("strategies_adjusted") or 0)
            if eff_memrl:
                q_entities_updated += int(res.get("q_entities_updated") or 0)
        else:
            skipped += 1

    out: dict[str, Any] = {
        "success": True,
        "dry_run": False,
        "candidates": len(new_candidates),
        "outcomes_recorded": inserted,
        "skipped_existing": skipped,
        "action_rows_backfilled": action_backfilled,
        "strategies_adjusted": strategies_adjusted,
        "sources_scanned": sources_scanned,
    }
    if eff_memrl:
        goal_q_catchup = 0
        session_q_events = 0
        session_q_error: Optional[str] = None
        # 1. Catch up any previously persisted goal outcomes (including those without a session_id)
        # whose Q update failed earlier, without modifying outcomes_recorded or strategy feedback.
        try:
            catchup = memrl_utility.sync_q_from_goal_outcomes(db_path, dry_run=False)
            goal_q_catchup = int(catchup.get("events_applied") or 0)
            q_entities_updated += goal_q_catchup
            if not catchup.get("success"):
                session_q_error = str(catchup.get("error") or "goal_q_catchup failed")
        except Exception as exc:
            logger.warning("MemRL goal catch-up sync failed during reconciliation; goal closure preserved: %s", exc)
            session_q_error = f"{type(exc).__name__}: {exc}"
        # 2. Sync cited retrieval_utility rows against unlinked goals and action_outcomes.
        try:
            session_sync = memrl_utility.sync_q_from_session_outcomes(db_path, dry_run=False)
            session_q_events = int(session_sync.get("events_applied") or 0)
            if not session_sync.get("success") and not session_q_error:
                session_q_error = str(session_sync.get("error") or "session_sync failed")
        except Exception as exc:
            logger.warning("MemRL session sync failed during reconciliation; goal closure preserved: %s", exc)
            if not session_q_error:
                session_q_error = f"{type(exc).__name__}: {exc}"
        out["q_entities_updated"] = q_entities_updated
        out["goal_q_catchup_applied"] = goal_q_catchup
        out["session_q_events_applied"] = session_q_events
        if session_q_error:
            out["session_q_error"] = session_q_error
    return out
