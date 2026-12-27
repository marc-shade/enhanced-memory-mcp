#!/usr/bin/env python3
"""MemRL runtime Q-utility learning and Two-Phase value-aware retrieval.

Clean-room implementation of the non-parametric runtime RL retrieval mechanism
from Zhang et al. (2026), "MemRL: Self-Evolving Agents via Runtime Reinforcement
Learning on Episodic Memory" (arXiv:2601.03192v2):

  1. Intent-Experience-Utility storage (`entity_q_utility` table in SQLite):
     tracks learned utility `Q in [-1.0, 1.0]` per `(entity_name, domain)` with
     neutral cold-start prior `Q_init = 0.0`.
  2. Runtime Monte Carlo Q-update (Eq. 4, default `alpha = 0.3`):
       reward = 2 * score - 1  in [-1.0, 1.0]
       Q_new  = Q_old + alpha * (reward - Q_old)
     Triggered from settled downstream `goal_outcomes` (idempotent on
     `external_key` so retries never double-count). Mapping `[0, 1] -> [-1, 1]`
     ensures failed memories drop strictly below unvisited `Q_init = 0.0`, while
     near-miss failure reflections that help later tasks succeed climb toward +1.
  3. Two-Phase Retrieval (Eq. 6-7, default OFF via
     `ENHANCED_MEMORY_MEMRL_PHASE_B=0`):
     - Phase A (Semantic Trust-Region Gate): filters dense candidates below
       `sim_threshold` (`delta`) so high-Q out-of-distribution memories cannot
       hijack unrelated queries.
     - Phase B (Value-Aware Selection): blends z-score normalized similarity
       and Q-value:
         score = (1 - lambda) * zscore(sim) + lambda * zscore(Q)
       default `lambda = 0.5`. At cold start (all `Q == 0.0`) or `lambda = 0`,
       ordering matches pure similarity ranking deterministically.

Security & Boundaries:
- Parameterized SQL only (`json_each(?)`, zero string-interpolated queries).
- Read-only SQLite access on retrieval (`mode=ro`, fails open to empty Q-map if
  the table has not been created yet).
- Runs strictly post-ACL, post-scope, and post-quarantine (Phase A candidates
  come from already-gated retrieval paths).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import quote

MEMRL_PHASE_B_ENV = "ENHANCED_MEMORY_MEMRL_PHASE_B"
MEMRL_LAMBDA_ENV = "ENHANCED_MEMORY_MEMRL_LAMBDA"
MEMRL_ALPHA_ENV = "ENHANCED_MEMORY_MEMRL_ALPHA"
MEMRL_SIM_GATE_ENV = "ENHANCED_MEMORY_MEMRL_SIM_GATE"

DEFAULT_ALPHA = 0.3
DEFAULT_LAMBDA = 0.5
DEFAULT_Q_INIT = 0.0
DEFAULT_SIM_GATE = 0.25
Q_MIN = -1.0
Q_MAX = 1.0
GLOBAL_DOMAIN = "global"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_CFGI_RE = re.compile(r"(?<![a-z0-9])cfgi(?![a-z0-9])", re.IGNORECASE)

MEMRL_UTILITY_SCHEMA = """
CREATE TABLE IF NOT EXISTS entity_q_utility (
    entity_name     TEXT NOT NULL,
    domain          TEXT NOT NULL DEFAULT 'global',
    q_value         REAL NOT NULL DEFAULT 0.0,
    update_count    INTEGER NOT NULL DEFAULT 0,
    success_count   INTEGER NOT NULL DEFAULT 0,
    failure_count   INTEGER NOT NULL DEFAULT 0,
    last_reward     REAL,
    last_outcome_id INTEGER,
    updated_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (entity_name, domain)
);
CREATE INDEX IF NOT EXISTS idx_entity_q_domain
    ON entity_q_utility(domain, q_value DESC);
CREATE TABLE IF NOT EXISTS memrl_applied_events (
    event_key   TEXT PRIMARY KEY,
    entity_name TEXT NOT NULL,
    source      TEXT NOT NULL,
    reward      REAL NOT NULL,
    applied_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def phase_b_enabled() -> bool:
    """Return True only when ENHANCED_MEMORY_MEMRL_PHASE_B is explicitly enabled."""
    return os.environ.get(MEMRL_PHASE_B_ENV, "0").strip().lower() in _TRUE_VALUES


def configured_lambda(override: Optional[float] = None) -> float:
    """Resolve Phase-B Q-weight lambda in [0.0, 1.0] (default 0.5)."""
    raw = override if override is not None else os.environ.get(MEMRL_LAMBDA_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_LAMBDA
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid memrl lambda: {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"memrl lambda must be finite in [0.0, 1.0], got {val!r}")
    return val


def configured_alpha(override: Optional[float] = None) -> float:
    """Resolve Monte Carlo learning rate alpha in (0.0, 1.0] (default 0.3)."""
    raw = override if override is not None else os.environ.get(MEMRL_ALPHA_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_ALPHA
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid memrl alpha: {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"memrl alpha must be finite in (0.0, 1.0], got {val!r}")
    return val


def configured_sim_gate(override: Optional[float] = None) -> float:
    """Resolve Phase-A dense similarity floor delta in [0.0, 1.0] (default 0.25)."""
    raw = override if override is not None else os.environ.get(MEMRL_SIM_GATE_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_SIM_GATE
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid memrl sim_gate: {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"memrl sim_gate must be finite in [0.0, 1.0], got {val!r}")
    return val


def ensure_memrl_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create the entity_q_utility table and index."""
    conn.executescript(MEMRL_UTILITY_SCHEMA)


def score_to_reward(score: float) -> float:
    """Map goal outcome score in [0.0, 1.0] linearly to reward in [-1.0, 1.0]."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"score must be a finite number in [0.0, 1.0], got {score!r}")
    sc = float(score)
    if not math.isfinite(sc) or not (0.0 <= sc <= 1.0):
        raise ValueError(f"score out of range [0.0, 1.0]: {sc!r}")
    return max(Q_MIN, min(Q_MAX, (2.0 * sc) - 1.0))


def update_q_value(
    q_old: float,
    reward: float,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Apply MemRL Eq. 4 Monte Carlo EMA utility update: Q <- Q + alpha * (r - Q)."""
    for label, val in (("q_old", q_old), ("reward", reward), ("alpha", alpha)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{label} must be finite, got {val!r}")
    qo = float(q_old)
    rw = float(reward)
    al = float(alpha)
    if not (Q_MIN <= qo <= Q_MAX):
        raise ValueError(f"q_old out of range [{Q_MIN}, {Q_MAX}]: {qo!r}")
    if not (Q_MIN <= rw <= Q_MAX):
        raise ValueError(f"reward out of range [{Q_MIN}, {Q_MAX}]: {rw!r}")
    if not (0.0 < al <= 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0], got {al!r}")
    q_new = qo + al * (rw - qo)
    return max(Q_MIN, min(Q_MAX, q_new))


def zscore_normalize(values: Sequence[float]) -> list[float]:
    """Return population z-scores; returns zeros when n == 0 or variance is zero."""
    n = len(values)
    if n == 0:
        return []
    floats = [float(v) for v in values]
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("zscore_normalize requires finite values")
    mean = sum(floats) / n
    var = sum((v - mean) ** 2 for v in floats) / n
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0] * n
    return [(v - mean) / std for v in floats]


def adaptive_similarity_threshold(
    similarities: Sequence[float],
    *,
    quantile: float = 0.80,
    floor: float = DEFAULT_SIM_GATE,
) -> float:
    """Compute MemRL Appendix E.2 top-(1-quantile) similarity threshold bounded by floor."""
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(f"quantile must be in [0.0, 1.0], got {quantile!r}")
    clean = sorted(float(v) for v in similarities if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not clean:
        return float(floor)
    idx = min(len(clean) - 1, max(0, int(math.floor(quantile * (len(clean) - 1)))))
    return max(float(floor), clean[idx])


def _normalize_domain(domain: Optional[str]) -> str:
    d = str(domain or "").strip().lower()[:64]
    return d if d else GLOBAL_DOMAIN


def apply_outcome_q_updates(
    conn: sqlite3.Connection,
    *,
    entity_names: Sequence[str],
    score: float,
    domain: Optional[str] = None,
    outcome_id: Optional[int] = None,
    alpha: Optional[float] = None,
) -> dict[str, Any]:
    """Update Q-values for all linked entities inside the caller's SQLite transaction.

    Updates both the specific domain row (when `domain` is provided and differs
    from 'global') and the 'global' fallback row so cross-domain retrieval
    inherits learned utility cleanly.
    """
    ensure_memrl_schema(conn)
    eff_alpha = configured_alpha(alpha)
    reward = score_to_reward(score)
    names = sorted({str(n).strip()[:200] for n in (entity_names or ()) if str(n).strip()})
    if not names:
        return {
            "entities_updated": 0,
            "rows_written": 0,
            "reward": round(reward, 6),
            "alpha": eff_alpha,
        }

    dom = _normalize_domain(domain)
    domains_to_update = [GLOBAL_DOMAIN] if dom == GLOBAL_DOMAIN else [dom, GLOBAL_DOMAIN]
    succ_inc = 1 if reward > 0.0 else 0
    fail_inc = 1 if reward < 0.0 else 0

    rows_written = 0
    for name in names:
        for target_domain in domains_to_update:
            row = conn.execute(
                """
                SELECT q_value, update_count, success_count, failure_count
                FROM entity_q_utility
                WHERE entity_name = ? AND domain = ?
                """,
                (name, target_domain),
            ).fetchone()
            if row is None:
                q_old, cnt, succ, fail = DEFAULT_Q_INIT, 0, 0, 0
            else:
                q_old = max(Q_MIN, min(Q_MAX, float(row[0])))
                cnt = int(row[1] or 0)
                succ = int(row[2] or 0)
                fail = int(row[3] or 0)

            q_new = round(update_q_value(q_old, reward, eff_alpha), 6)
            conn.execute(
                """
                INSERT INTO entity_q_utility (
                    entity_name, domain, q_value, update_count,
                    success_count, failure_count, last_reward, last_outcome_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(entity_name, domain) DO UPDATE SET
                    q_value = excluded.q_value,
                    update_count = excluded.update_count,
                    success_count = excluded.success_count,
                    failure_count = excluded.failure_count,
                    last_reward = excluded.last_reward,
                    last_outcome_id = excluded.last_outcome_id,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    name,
                    target_domain,
                    q_new,
                    cnt + 1,
                    succ + succ_inc,
                    fail + fail_inc,
                    round(reward, 6),
                    int(outcome_id) if outcome_id is not None else None,
                ),
            )
            rows_written += 1

    return {
        "entities_updated": len(names),
        "rows_written": rows_written,
        "reward": round(reward, 6),
        "alpha": eff_alpha,
    }


def _ro_uri(db_path: Path) -> str:
    return "file:" + quote(str(db_path.resolve())) + "?mode=ro"


def load_q_map(
    db_path: str | Path,
    entity_names: Sequence[str],
    *,
    domain: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    """Read learned Q-values for `entity_names` read-only, preferring `domain` over 'global'.

    Fails open to `{}` if the database file or `entity_q_utility` table does not exist.
    """
    names = sorted({str(n).strip() for n in (entity_names or ()) if str(n).strip()})
    if not names:
        return {}
    p = Path(db_path).expanduser()
    if not p.is_file():
        return {}

    dom = _normalize_domain(domain)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(_ro_uri(p), uri=True, timeout=5.0)
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_q_utility'"
        ).fetchone()
        if not has_table:
            return {}
        rows = conn.execute(
            """
            SELECT entity_name, domain, q_value, update_count,
                   success_count, failure_count, last_reward
            FROM entity_q_utility
            WHERE entity_name IN (SELECT value FROM json_each(?))
              AND domain IN (?, ?)
            """,
            (json.dumps(names), dom, GLOBAL_DOMAIN),
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        if conn is not None:
            conn.close()

    by_name: dict[str, dict[str, Any]] = {}
    for ename, rdom, qv, cnt, succ, fail, last_r in rows:
        rec = {
            "domain": str(rdom),
            "q_value": max(Q_MIN, min(Q_MAX, float(qv))),
            "update_count": int(cnt or 0),
            "success_count": int(succ or 0),
            "failure_count": int(fail or 0),
            "last_reward": float(last_r) if last_r is not None else None,
        }
        existing = by_name.get(ename)
        if existing is None:
            by_name[ename] = rec
        elif rdom == dom and existing["domain"] != dom and rec["update_count"] >= 1:
            by_name[ename] = rec
    return by_name


def phase_b_rerank(
    candidates: Sequence[Mapping[str, Any]],
    q_map: Mapping[str, Mapping[str, Any]],
    *,
    limit: int,
    lam: Optional[float] = None,
    sim_threshold: Optional[float] = DEFAULT_SIM_GATE,
    min_updates_for_q: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run MemRL Two-Phase filtering (Phase A gate) and value-aware selection (Phase B).

    Each candidate dict must have `name` and a numeric similarity key (`rrf_score`
    or `similarity_score`). If a candidate provides a finite dense cosine score
    (`dense_score` or `detail.score`), Phase A rejects it when
    `sim_threshold is not None and dense_score < sim_threshold`.

    Returns `(reranked_items[:limit], metadata)`.
    """
    eff_lam = configured_lambda(lam)
    eff_limit = max(0, int(limit))
    if sim_threshold is not None:
        if isinstance(sim_threshold, bool) or not math.isfinite(float(sim_threshold)):
            raise ValueError(f"sim_threshold must be finite or None, got {sim_threshold!r}")
        eff_gate: Optional[float] = float(sim_threshold)
    else:
        eff_gate = None

    admitted: list[tuple[int, dict[str, Any], float, float, int]] = []
    filtered_out = 0
    for idx, raw in enumerate(candidates):
        item = dict(raw)
        name = str(item.get("name") or "")
        sim_val = item.get("rrf_score", item.get("similarity_score", 0.0))
        sim = float(sim_val) if isinstance(sim_val, (int, float)) and math.isfinite(float(sim_val)) else 0.0

        dense_score = item.get("dense_score")
        if dense_score is None and isinstance(item.get("detail"), Mapping):
            dense_score = item["detail"].get("score")
        if (
            eff_gate is not None
            and isinstance(dense_score, (int, float))
            and not isinstance(dense_score, bool)
            and math.isfinite(float(dense_score))
            and float(dense_score) < eff_gate
        ):
            filtered_out += 1
            continue

        q_info = q_map.get(name)
        updates = int(q_info.get("update_count", 0)) if isinstance(q_info, Mapping) else 0
        if isinstance(q_info, Mapping) and updates >= min_updates_for_q:
            q_val = max(Q_MIN, min(Q_MAX, float(q_info.get("q_value", DEFAULT_Q_INIT))))
        else:
            q_val = DEFAULT_Q_INIT
        admitted.append((idx, item, sim, q_val, updates))

    meta = {
        "lambda": eff_lam,
        "sim_threshold": eff_gate,
        "phase_a_in": len(candidates),
        "phase_a_admitted": len(admitted),
        "phase_a_filtered_out": filtered_out,
        "q_backed_candidates": sum(1 for _, _, _, _, u in admitted if u >= min_updates_for_q),
    }
    if not admitted or eff_limit == 0:
        return [], meta

    sim_z = zscore_normalize([row[2] for row in admitted])
    q_z = zscore_normalize([row[3] for row in admitted])

    scored: list[tuple[float, float, float, int, dict[str, Any]]] = []
    for pos, (orig_idx, item, sim, q_val, updates) in enumerate(admitted):
        combined = ((1.0 - eff_lam) * sim_z[pos]) + (eff_lam * q_z[pos])
        item["q_value"] = round(q_val, 6)
        item["q_updates"] = updates
        item["memrl_score"] = round(combined, 6)
        # In 2-item pools at lambda=0.5, z-scores cancel to an exact 0.0 tie;
        # prefer higher Q when value weighting is active, falling back to sim
        # (so cold-start equal-Q and lambda=0 preserve pure similarity order).
        tie_primary = q_val if eff_lam > 0.0 else sim
        scored.append((combined, tie_primary, sim, orig_idx, item))

    scored.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3]))
    return [row[4] for row in scored[:eff_limit]], meta


def get_memrl_stats(
    db_path: str | Path,
    *,
    domain: Optional[str] = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Return read-only runtime Q-utility status and top/bottom entities."""
    p = Path(db_path).expanduser()
    lim = max(1, min(int(top_k), 50))
    out: dict[str, Any] = {
        "enabled": phase_b_enabled(),
        "lambda": configured_lambda(),
        "alpha": configured_alpha(),
        "sim_gate": configured_sim_gate(),
        "tracked_rows": 0,
        "total_updates": 0,
        "top_utility": [],
        "bottom_utility": [],
    }
    if not p.is_file():
        return out
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(_ro_uri(p), uri=True, timeout=5.0)
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_q_utility'"
        ).fetchone()
        if not has_table:
            return out
        dom_filter = _normalize_domain(domain) if domain else None
        agg = conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(update_count), 0)
            FROM entity_q_utility
            WHERE (? IS NULL OR domain = ?)
            """,
            (dom_filter, dom_filter),
        ).fetchone()
        out["tracked_rows"] = int(agg[0] or 0)
        out["total_updates"] = int(agg[1] or 0)
        top_rows = conn.execute(
            """
            SELECT entity_name, domain, q_value, update_count, success_count, failure_count
            FROM entity_q_utility
            WHERE (? IS NULL OR domain = ?)
            ORDER BY q_value DESC, update_count DESC, entity_name ASC
            LIMIT ?
            """,
            (dom_filter, dom_filter, lim),
        ).fetchall()
        bot_rows = conn.execute(
            """
            SELECT entity_name, domain, q_value, update_count, success_count, failure_count
            FROM entity_q_utility
            WHERE (? IS NULL OR domain = ?)
            ORDER BY q_value ASC, update_count DESC, entity_name ASC
            LIMIT ?
            """,
            (dom_filter, dom_filter, lim),
        ).fetchall()
        out["top_utility"] = [
            {
                "entity_name": r[0],
                "domain": r[1],
                "q_value": float(r[2]),
                "update_count": int(r[3]),
                "success_count": int(r[4]),
                "failure_count": int(r[5]),
            }
            for r in top_rows
        ]
        out["bottom_utility"] = [
            {
                "entity_name": r[0],
                "domain": r[1],
                "q_value": float(r[2]),
                "update_count": int(r[3]),
                "success_count": int(r[4]),
                "failure_count": int(r[5]),
            }
            for r in bot_rows
        ]
    except sqlite3.Error as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            conn.close()
    return out


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    return bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
    )


def cited_entities_for_session(
    conn: sqlite3.Connection,
    session_id: Optional[str],
    *,
    limit: int = 20,
) -> list[str]:
    """Return distinct cited entity names injected in `session_id` (from `retrieval_utility`)."""
    sid = str(session_id or "").strip()
    if not sid or not _table_exists(conn, "retrieval_utility"):
        return []
    rows = conn.execute(
        """
        SELECT DISTINCT entity_name
        FROM retrieval_utility
        WHERE session_id = ? AND cited = 1 AND entity_name IS NOT NULL AND entity_name != ''
        ORDER BY id DESC
        LIMIT ?
        """,
        (sid, max(1, min(int(limit), 50))),
    ).fetchall()
    return [str(r[0]).strip() for r in rows if str(r[0]).strip() and not _CFGI_RE.search(str(r[0]))]


def sync_q_from_session_outcomes(
    db_path: str | Path,
    *,
    dry_run: bool = False,
    min_actions: int = 1,
    alpha: Optional[float] = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Close the MemRL loop from cited `retrieval_utility` rows joined to real session outcomes.

    Only updates entities with `retrieval_utility.cited = 1` (memories actually
    used in the session) that have settled downstream outcomes (preferring
    `goal_outcomes.score` when present for that `session_id`, otherwise mean
    `action_outcomes.success_score` with at least `min_actions` executions).
    Idempotent via `memrl_applied_events` (`event_key = 'ru:<id>'`).
    """
    p = Path(db_path).expanduser()
    eff_alpha = configured_alpha(alpha)
    min_act = max(1, int(min_actions))
    lim = max(1, min(int(limit), 5000))

    if not p.is_file():
        return {
            "success": False,
            "error": f"database not found: {p}",
            "dry_run": bool(dry_run),
            "candidates": 0,
            "events_applied": 0,
            "skipped_existing": 0,
        }

    # Read-only candidate scan when dry_run=True so inspection never writes to the DB.
    if dry_run:
        conn = sqlite3.connect(_ro_uri(p), uri=True, timeout=10.0)
    else:
        conn = sqlite3.connect(str(p), timeout=30.0)
        conn.execute("PRAGMA busy_timeout = 30000")

    try:
        if not dry_run:
            ensure_memrl_schema(conn)

        if not _table_exists(conn, "retrieval_utility"):
            return {
                "success": True,
                "dry_run": bool(dry_run),
                "candidates": 0,
                "events_applied": 0,
                "skipped_existing": 0,
                "entities_touched": 0,
                "note": "retrieval_utility table absent",
            }

        has_actions = _table_exists(conn, "action_outcomes")
        has_goals = _table_exists(conn, "goal_outcomes")
        if not has_actions and not has_goals:
            return {
                "success": True,
                "dry_run": bool(dry_run),
                "candidates": 0,
                "events_applied": 0,
                "skipped_existing": 0,
                "entities_touched": 0,
                "note": "no action_outcomes or goal_outcomes table",
            }

        applied_keys: set[str] = set()
        if _table_exists(conn, "memrl_applied_events"):
            applied_keys = {
                str(r[0])
                for r in conn.execute("SELECT event_key FROM memrl_applied_events").fetchall()
            }

        goal_by_session: dict[str, tuple[float, Optional[str], int]] = {}
        if has_goals:
            for sid, sc, dom, oid in conn.execute(
                """
                SELECT session_id, score, domain, outcome_id
                FROM goal_outcomes
                WHERE session_id IS NOT NULL AND session_id != ''
                ORDER BY recorded_at ASC, outcome_id ASC
                """
            ).fetchall():
                goal_by_session[str(sid)] = (float(sc), dom, int(oid))

        action_by_session: dict[str, tuple[float, int]] = {}
        if has_actions:
            for sid, avg_sc, cnt in conn.execute(
                """
                SELECT session_id, AVG(success_score), COUNT(action_id)
                FROM action_outcomes
                WHERE session_id IS NOT NULL AND session_id != '' AND success_score IS NOT NULL
                GROUP BY session_id
                HAVING COUNT(action_id) >= ?
                """,
                (min_act,),
            ).fetchall():
                action_by_session[str(sid)] = (max(0.0, min(1.0, float(avg_sc))), int(cnt))

        ru_rows = conn.execute(
            """
            SELECT id, session_id, entity_name
            FROM retrieval_utility
            WHERE cited = 1
              AND session_id IS NOT NULL AND session_id != ''
              AND entity_name IS NOT NULL AND entity_name != ''
            ORDER BY id ASC
            LIMIT ?
            """,
            (lim,),
        ).fetchall()

        pending: list[tuple[str, str, float, Optional[str], Optional[int], str]] = []
        skipped_existing = 0
        for ru_id, sid_raw, ename_raw in ru_rows:
            ename = str(ename_raw).strip()
            sid = str(sid_raw).strip()
            if not ename or _CFGI_RE.search(ename):
                continue
            ekey = f"ru:{int(ru_id)}"
            if ekey in applied_keys:
                skipped_existing += 1
                continue
            if sid in goal_by_session:
                sc, dom, oid = goal_by_session[sid]
                pending.append((ekey, ename, sc, dom, oid, "goal_outcome"))
            elif sid in action_by_session:
                sc, _cnt = action_by_session[sid]
                pending.append((ekey, ename, sc, None, None, "action_outcomes"))

        if dry_run:
            return {
                "success": True,
                "dry_run": True,
                "candidates": len(pending),
                "events_applied": 0,
                "skipped_existing": skipped_existing,
                "entities_touched": len({row[1] for row in pending}),
                "sample": [
                    {
                        "event_key": row[0],
                        "entity_name": row[1],
                        "score": round(row[2], 4),
                        "reward": round(score_to_reward(row[2]), 4),
                        "source": row[5],
                    }
                    for row in pending[:10]
                ],
            }

        applied = 0
        touched: set[str] = set()
        for ekey, ename, sc, dom, oid, src in pending:
            upd = apply_outcome_q_updates(
                conn,
                entity_names=[ename],
                score=sc,
                domain=dom,
                outcome_id=oid,
                alpha=eff_alpha,
            )
            conn.execute(
                """
                INSERT INTO memrl_applied_events (event_key, entity_name, source, reward)
                VALUES (?, ?, ?, ?)
                """,
                (ekey, ename, src, float(upd["reward"])),
            )
            applied += 1
            touched.add(ename)

        conn.commit()
        return {
            "success": True,
            "dry_run": False,
            "candidates": len(pending),
            "events_applied": applied,
            "skipped_existing": skipped_existing,
            "entities_touched": len(touched),
            "alpha": eff_alpha,
        }
    finally:
        conn.close()


def _default_db_path() -> Path:
    try:
        from memory_paths import get_db_path

        return get_db_path()
    except Exception:
        return Path.home() / ".claude/enhanced_memories/memory.db"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MemRL runtime Q-utility inspection and outcome sync")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_stats = sub.add_parser("stats", help="Show read-only Q-utility summary")
    p_stats.add_argument("--db", default=None, help="Path to SQLite memory.db")
    p_stats.add_argument("--domain", default=None, help="Optional domain filter")
    p_stats.add_argument("--top-k", type=int, default=10, help="Top/bottom rows to display")

    p_sync = sub.add_parser("sync-outcomes", help="Sync Q-values from cited retrieval_utility + session outcomes")
    p_sync.add_argument("--db", default=None, help="Path to SQLite memory.db")
    p_sync.add_argument("--dry-run", action="store_true", help="Inspect pending updates read-only without writing")
    p_sync.add_argument("--min-actions", type=int, default=1, help="Minimum session action_outcomes rows required")
    p_sync.add_argument("--limit", type=int, default=500, help="Max retrieval_utility rows to scan")

    args = ap.parse_args(argv)
    dbp = Path(args.db).expanduser() if args.db else _default_db_path()
    if args.cmd == "stats":
        print(json.dumps(get_memrl_stats(dbp, domain=args.domain, top_k=args.top_k), indent=2))
        return 0
    res = sync_q_from_session_outcomes(
        dbp,
        dry_run=bool(args.dry_run),
        min_actions=args.min_actions,
        limit=args.limit,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
