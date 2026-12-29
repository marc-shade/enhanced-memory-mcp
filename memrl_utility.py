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
     Strictly opt-in (default OFF via `ENHANCED_MEMORY_MEMRL_PHASE_B=0`).
     Uses shared canonical event keys (`goal:<outcome_id>:<entity_name>`) stored
     atomically in `memrl_applied_events` so neither external-key retries nor
     session-outcome reconciliation can double-reward the same goal outcome.
  3. Two-Phase Retrieval (Eq. 6-7, default OFF):
     - Phase A (Semantic Trust-Region Gate): filters dense candidates below
       `sim_threshold` (`delta`) ONLY when value weighting is active
       (`lambda > 0` and at least one candidate has usable learned Q signal).
       At `lambda == 0` or cold start (no learned Q), Phase A is bypassed so
       original RRF selection is preserved identically.
     - Phase B (Value-Aware Selection): blends z-score normalized similarity
       and Q-value:
         score = (1 - lambda) * zscore(sim) + lambda * zscore(Q)
       default `lambda = 0.5`.

Security & Boundaries:
- Parameterized SQL only (`json_each(?)`, zero string-interpolated queries).
- Individual DDL statements in `ensure_memrl_schema` (never `executescript`, so
  caller transactions are never implicitly committed).
- Read-only SQLite access on retrieval (`mode=ro`); missing file/table returns
  `{}` cleanly, while actual SQLite errors or malformed stored numerics raise so
  callers can log and fail open to plain RRF without running Phase A on `{}`.
- Runs strictly post-ACL, post-scope, and post-quarantine.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import quote

logger = logging.getLogger("enhanced-memory")

MEMRL_PHASE_B_ENV = "ENHANCED_MEMORY_MEMRL_PHASE_B"
MEMRL_LAMBDA_ENV = "ENHANCED_MEMORY_MEMRL_LAMBDA"
MEMRL_ALPHA_ENV = "ENHANCED_MEMORY_MEMRL_ALPHA"
MEMRL_SIM_GATE_ENV = "ENHANCED_MEMORY_MEMRL_SIM_GATE"
MEMRL_DB_TIMEOUT_ENV = "ENHANCED_MEMORY_MEMRL_DB_TIMEOUT_S"

DEFAULT_ALPHA = 0.3
DEFAULT_LAMBDA = 0.5
DEFAULT_Q_INIT = 0.0
DEFAULT_SIM_GATE = 0.25
DEFAULT_DB_TIMEOUT_S = 0.25
MAX_DB_TIMEOUT_S = 2.0
Q_MIN = -1.0
Q_MAX = 1.0
GLOBAL_DOMAIN = "global"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_CFGI_RE = re.compile(r"(?<![a-z0-9])cfgi(?![a-z0-9])", re.IGNORECASE)

MEMRL_UTILITY_DDL_STATEMENTS: tuple[str, ...] = (
    """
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
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_entity_q_domain
        ON entity_q_utility(domain, q_value DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS memrl_applied_events (
        event_key   TEXT PRIMARY KEY,
        entity_name TEXT NOT NULL,
        source      TEXT NOT NULL,
        reward      REAL NOT NULL,
        applied_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
)


def is_memrl_enabled(override: Optional[bool] = None) -> bool:
    """Return True only when MemRL is explicitly opted in (override or env flag)."""
    if override is not None:
        return bool(override)
    return os.environ.get(MEMRL_PHASE_B_ENV, "0").strip().lower() in _TRUE_VALUES


def phase_b_enabled() -> bool:
    """Return True only when ENHANCED_MEMORY_MEMRL_PHASE_B is explicitly enabled."""
    return is_memrl_enabled(None)


def configured_lambda(override: Optional[float] = None) -> float:
    """Resolve Phase-B Q-weight lambda in [0.0, 1.0] (default 0.5)."""
    raw = override if override is not None else os.environ.get(MEMRL_LAMBDA_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_LAMBDA
    if isinstance(raw, bool):
        raise ValueError(f"invalid memrl lambda: {raw!r}")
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
    if isinstance(raw, bool):
        raise ValueError(f"invalid memrl alpha: {raw!r}")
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
    if isinstance(raw, bool):
        raise ValueError(f"invalid memrl sim_gate: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid memrl sim_gate: {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"memrl sim_gate must be finite in [0.0, 1.0], got {val!r}")
    return val


def configured_db_timeout_s(override: Optional[float] = None) -> float:
    """Resolve bounded hot-path SQLite lookup timeout in (0.0, MAX_DB_TIMEOUT_S] (default 0.25s)."""
    raw = override if override is not None else os.environ.get(MEMRL_DB_TIMEOUT_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_DB_TIMEOUT_S
    if isinstance(raw, bool):
        raise ValueError(f"invalid memrl db_timeout_s: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid memrl db_timeout_s: {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 < val <= MAX_DB_TIMEOUT_S):
        raise ValueError(
            f"memrl db_timeout_s must be finite in (0.0, {MAX_DB_TIMEOUT_S}], got {val!r}"
        )
    return val


def ensure_memrl_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create MemRL tables using individual statements (never executescript)."""
    for stmt in MEMRL_UTILITY_DDL_STATEMENTS:
        conn.execute(stmt)


def goal_entity_event_key(outcome_id: int, entity_name: str) -> str:
    """Canonical event identity shared by direct goal recording and session-outcome sync."""
    clean_name = str(entity_name or "").strip()
    return f"goal:{int(outcome_id)}:{clean_name}"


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


def _normalize_domain(domain: Optional[str]) -> str:
    d = str(domain or "").strip().lower()[:64]
    return d if d else GLOBAL_DOMAIN


def _parse_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"malformed {label}: {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed {label}: {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"non-finite {label}: {val!r}")
    return out


def _parse_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"malformed {label}: {val!r}")
    if val is None:
        return 0
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        raise ValueError(f"malformed {label}: {val!r}")
    try:
        out = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed {label}: {val!r}") from exc
    if out < 0:
        raise ValueError(f"negative {label}: {val!r}")
    return out


def apply_outcome_q_updates(
    conn: sqlite3.Connection,
    *,
    entity_names: Sequence[str],
    score: float,
    domain: Optional[str] = None,
    outcome_id: Optional[int] = None,
    alpha: Optional[float] = None,
    event_key_prefix: Optional[str] = None,
    event_source: str = "goal_outcome",
    ensure_schema: bool = True,
) -> dict[str, Any]:
    """Update Q-values for linked entities inside the caller's SQLite transaction.

    Validates `alpha` and `score` before touching the schema, uses individual
    DDL statements (no implicit commit), and records canonical event keys in
    `memrl_applied_events` atomically with the Q update so replays and later
    session sync cannot double-reward an entity for the same goal outcome.
    """
    eff_alpha = configured_alpha(alpha)
    reward = score_to_reward(score)
    names = sorted({str(n).strip() for n in (entity_names or ()) if str(n).strip()})
    if not names:
        return {
            "entities_updated": 0,
            "skipped_existing": 0,
            "rows_written": 0,
            "reward": round(reward, 6),
            "alpha": eff_alpha,
        }

    if ensure_schema:
        ensure_memrl_schema(conn)

    dom = _normalize_domain(domain)
    domains_to_update = [GLOBAL_DOMAIN] if dom == GLOBAL_DOMAIN else [dom, GLOBAL_DOMAIN]
    succ_inc = 1 if reward > 0.0 else 0
    fail_inc = 1 if reward < 0.0 else 0

    entities_updated = 0
    skipped_existing = 0
    rows_written = 0
    for name in names:
        ekey: Optional[str] = None
        if outcome_id is not None:
            ekey = goal_entity_event_key(int(outcome_id), name)
        elif event_key_prefix:
            ekey = f"{event_key_prefix}:{name}"

        if ekey is not None:
            ev_cur = conn.execute(
                """
                INSERT OR IGNORE INTO memrl_applied_events (event_key, entity_name, source, reward)
                VALUES (?, ?, ?, ?)
                """,
                (ekey, name, str(event_source or "goal_outcome"), round(reward, 6)),
            )
            if ev_cur.rowcount == 0:
                skipped_existing += 1
                continue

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
                q_old = max(Q_MIN, min(Q_MAX, _parse_finite_float(row[0], "q_value")))
                cnt = _parse_nonneg_int(row[1], "update_count")
                succ = _parse_nonneg_int(row[2], "success_count")
                fail = _parse_nonneg_int(row[3], "failure_count")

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
        entities_updated += 1

    return {
        "entities_updated": entities_updated,
        "skipped_existing": skipped_existing,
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
    timeout_s: Optional[float] = None,
) -> dict[str, dict[str, Any]]:
    """Read learned Q-values for `entity_names` read-only, preferring `domain` over 'global'.

    Uses a short bounded hot-path SQLite timeout (default 0.25s). Returns `{}` when
    the database file or `entity_q_utility` table does not exist (clean cold-start).
    Raises `sqlite3.Error` or `ValueError` on database errors or malformed stored
    numeric values so callers can log and fall back to plain RRF.
    """
    names = sorted({str(n).strip() for n in (entity_names or ()) if str(n).strip()})
    if not names:
        return {}
    p = Path(db_path).expanduser()
    if not p.is_file():
        return {}

    eff_timeout = configured_db_timeout_s(timeout_s)
    dom = _normalize_domain(domain)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(_ro_uri(p), uri=True, timeout=eff_timeout)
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
    finally:
        if conn is not None:
            conn.close()

    by_name: dict[str, dict[str, Any]] = {}
    for ename, rdom, qv, cnt, succ, fail, last_r in rows:
        q_float = _parse_finite_float(qv, f"entity_q_utility.q_value({ename})")
        rec = {
            "domain": str(rdom),
            "q_value": max(Q_MIN, min(Q_MAX, q_float)),
            "update_count": _parse_nonneg_int(cnt, f"entity_q_utility.update_count({ename})"),
            "success_count": _parse_nonneg_int(succ, f"entity_q_utility.success_count({ename})"),
            "failure_count": _parse_nonneg_int(fail, f"entity_q_utility.failure_count({ename})"),
            "last_reward": (
                _parse_finite_float(last_r, f"entity_q_utility.last_reward({ename})")
                if last_r is not None
                else None
            ),
        }
        existing = by_name.get(ename)
        if existing is None:
            by_name[ename] = rec
        elif rdom == dom and existing["domain"] != dom and rec["update_count"] >= 1:
            by_name[ename] = rec
    return by_name


def _candidate_q_signal(
    item: Mapping[str, Any],
    q_map: Mapping[str, Mapping[str, Any]],
    min_updates_for_q: int,
) -> tuple[float, int]:
    name = str(item.get("name") or "")
    q_info = q_map.get(name)
    if not isinstance(q_info, Mapping):
        return DEFAULT_Q_INIT, 0
    updates = _parse_nonneg_int(q_info.get("update_count", 0), f"q_map.update_count({name})")
    if updates >= min_updates_for_q:
        q_val = max(
            Q_MIN,
            min(Q_MAX, _parse_finite_float(q_info.get("q_value", DEFAULT_Q_INIT), f"q_map.q_value({name})")),
        )
        return q_val, updates
    return DEFAULT_Q_INIT, updates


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

    When `lambda == 0.0` or no candidate in `candidates` has usable learned Q
    (`update_count >= min_updates_for_q`), Phase A is bypassed completely so the
    original RRF selection and order are preserved identically (even if a top-k
    candidate has `dense_score < sim_threshold`).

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

    # Validate candidate Q entries up front and detect whether usable learned Q signal exists.
    parsed_q: list[tuple[float, int]] = [
        _candidate_q_signal(raw, q_map, min_updates_for_q) for raw in candidates
    ]
    q_backed_total = sum(1 for _, updates in parsed_q if updates >= min_updates_for_q)

    bypass_reason: Optional[str] = None
    if eff_lam == 0.0:
        bypass_reason = "lambda_zero"
    elif q_backed_total == 0:
        bypass_reason = "no_q_signal"

    if bypass_reason is not None:
        plain: list[dict[str, Any]] = []
        for raw, (q_val, updates) in zip(candidates[:eff_limit], parsed_q[:eff_limit]):
            item = dict(raw)
            item["q_value"] = round(q_val, 6)
            item["q_updates"] = updates
            plain.append(item)
        meta = {
            "lambda": eff_lam,
            "sim_threshold": eff_gate,
            "phase_a_in": len(candidates),
            "phase_a_admitted": len(candidates),
            "phase_a_filtered_out": 0,
            "phase_a_bypassed": True,
            "phase_a_bypass_reason": bypass_reason,
            "q_backed_candidates": q_backed_total,
        }
        return plain, meta

    admitted: list[tuple[int, dict[str, Any], float, float, int]] = []
    filtered_out = 0
    for idx, (raw, (q_val, updates)) in enumerate(zip(candidates, parsed_q)):
        item = dict(raw)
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

        admitted.append((idx, item, sim, q_val, updates))

    meta = {
        "lambda": eff_lam,
        "sim_threshold": eff_gate,
        "phase_a_in": len(candidates),
        "phase_a_admitted": len(admitted),
        "phase_a_filtered_out": filtered_out,
        "phase_a_bypassed": False,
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
        # prefer higher Q when value weighting is active, falling back to sim.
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


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    if not _table_exists(conn, table_name):
        return set()
    # Allowlist table names to keep PRAGMA strictly safe (static identifier set).
    allowed = {
        "retrieval_utility": "PRAGMA table_info(retrieval_utility)",
        "action_outcomes": "PRAGMA table_info(action_outcomes)",
        "goal_outcomes": "PRAGMA table_info(goal_outcomes)",
        "memrl_applied_events": "PRAGMA table_info(memrl_applied_events)",
        "entity_q_utility": "PRAGMA table_info(entity_q_utility)",
    }
    sql = allowed.get(table_name)
    if not sql:
        return set()
    return {str(r[1]) for r in conn.execute(sql).fetchall()}


def cited_entities_for_session(
    conn: sqlite3.Connection,
    session_id: Optional[str],
    *,
    limit: int = 20,
) -> list[str]:
    """Return distinct cited entity names injected in `session_id` (from `retrieval_utility`)."""
    sid = str(session_id or "").strip()
    if not sid:
        return []
    ru_cols = _table_columns(conn, "retrieval_utility")
    if not {"id", "session_id", "entity_name", "cited"}.issubset(ru_cols):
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


def _parse_linked_entities_json(raw: Any) -> list[str]:
    """Decode `goal_outcomes.linked_entities_json` safely without truncating entity names."""
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    return sorted(
        {
            str(e).strip()
            for e in parsed
            if str(e).strip() and not _CFGI_RE.search(str(e))
        }
    )


def sync_q_from_goal_outcomes(
    db_path: str | Path,
    *,
    dry_run: bool = False,
    alpha: Optional[float] = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Catch up unapplied Q updates for persisted `goal_outcomes` in chronological order.

    Recovers missed Q updates for previously recorded outcomes (including outcomes
    WITHOUT a `session_id`, such as outcome-checker notices with `linked_entities`)
    without duplicating `goal_outcomes` rows or replaying strategy feedback.

    Attribution policy:
    - Goals with non-empty `linked_entities_json` credit ONLY their named entities.
    - Goals without `linked_entities_json` that carry a `session_id` fall back to
      the distinct cited entities in `retrieval_utility` for that session.
    """
    p = Path(db_path).expanduser()
    eff_alpha = configured_alpha(alpha)
    lim = max(1, min(int(limit), 5000))

    if not p.is_file():
        return {
            "success": False,
            "error": f"database not found: {p}",
            "dry_run": bool(dry_run),
            "candidates": 0,
            "events_applied": 0,
            "skipped_existing": 0,
            "entities_touched": 0,
        }

    if dry_run:
        conn = sqlite3.connect(_ro_uri(p), uri=True, timeout=10.0)
    else:
        conn = sqlite3.connect(str(p), timeout=30.0)
        conn.execute("PRAGMA busy_timeout = 30000")

    try:
        goal_cols = _table_columns(conn, "goal_outcomes")
        required = {"outcome_id", "score", "domain", "linked_entities_json", "session_id", "recorded_at"}
        if not required.issubset(goal_cols):
            return {
                "success": True,
                "dry_run": bool(dry_run),
                "candidates": 0,
                "events_applied": 0,
                "skipped_existing": 0,
                "entities_touched": 0,
                "note": "goal_outcomes table absent or missing required columns",
            }

        applied_keys: set[str] = set()
        if _table_exists(conn, "memrl_applied_events"):
            applied_keys = {
                str(r[0])
                for r in conn.execute("SELECT event_key FROM memrl_applied_events").fetchall()
            }

        rows = conn.execute(
            """
            SELECT outcome_id, score, domain, linked_entities_json, session_id
            FROM goal_outcomes
            ORDER BY recorded_at ASC, outcome_id ASC
            """
        ).fetchall()

        cited_cache: dict[str, list[str]] = {}
        pending: list[tuple[str, str, float, Optional[str], int]] = []
        seen_pending_keys: set[str] = set()
        skipped_existing = 0

        for oid_raw, sc_raw, dom, linked_raw, sid_raw in rows:
            oid = int(oid_raw)
            sc = float(sc_raw)
            linked = _parse_linked_entities_json(linked_raw)
            if linked:
                targets = linked
            elif sid_raw and str(sid_raw).strip():
                sid = str(sid_raw).strip()
                if sid not in cited_cache:
                    cited_cache[sid] = cited_entities_for_session(conn, sid, limit=50)
                targets = cited_cache[sid]
            else:
                continue

            for ename in targets:
                ekey = goal_entity_event_key(oid, ename)
                if ekey in applied_keys or ekey in seen_pending_keys:
                    skipped_existing += 1
                    continue
                seen_pending_keys.add(ekey)
                pending.append((ekey, ename, sc, dom, oid))
                if len(pending) >= lim:
                    break
            if len(pending) >= lim:
                break

        if dry_run or not pending:
            return {
                "success": True,
                "dry_run": bool(dry_run),
                "candidates": len(pending),
                "events_applied": 0,
                "skipped_existing": skipped_existing,
                "entities_touched": len({row[1] for row in pending}) if dry_run else 0,
                "alpha": eff_alpha,
            }

        ensure_memrl_schema(conn)
        applied = 0
        touched: set[str] = set()
        for _ekey, ename, sc, dom, oid in pending:
            upd = apply_outcome_q_updates(
                conn,
                entity_names=[ename],
                score=sc,
                domain=dom,
                outcome_id=oid,
                alpha=eff_alpha,
                event_source="goal_outcome",
                ensure_schema=False,
            )
            if int(upd.get("entities_updated") or 0) > 0:
                applied += 1
                touched.add(ename)
            else:
                skipped_existing += int(upd.get("skipped_existing") or 0)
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
    except Exception:
        if not dry_run:
            conn.rollback()
        raise
    finally:
        conn.close()


def sync_q_from_session_outcomes(
    db_path: str | Path,
    *,
    dry_run: bool = False,
    min_actions: int = 1,
    alpha: Optional[float] = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Close the MemRL loop from cited `retrieval_utility` rows joined to real session outcomes.

    Attribution and ordering invariants:
    - Explicitly linked `goal_outcomes` (non-empty `linked_entities_json`) apply
      ONLY to their named entities and NEVER credit unrelated session citations.
    - Unlinked `goal_outcomes` (empty `linked_entities_json`) retain EVERY goal
      in chronological order (`recorded_at ASC, outcome_id ASC`) and apply each
      once per cited entity via canonical `goal:<outcome_id>:<entity_name>`.
    - Action-outcome fallback (`AVG(success_score)` via `COUNT(*)`, supporting
      statusline schemas with `id` instead of `action_id`) applies only to
      sessions that have no `goal_outcomes`.
    - Keyset-pages `retrieval_utility` and excludes applied and unsettled rows
      before filling `limit`.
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

    if dry_run:
        conn = sqlite3.connect(_ro_uri(p), uri=True, timeout=10.0)
    else:
        conn = sqlite3.connect(str(p), timeout=30.0)
        conn.execute("PRAGMA busy_timeout = 30000")

    try:
        ru_cols = _table_columns(conn, "retrieval_utility")
        if not {"id", "session_id", "entity_name", "cited"}.issubset(ru_cols):
            return {
                "success": True,
                "dry_run": bool(dry_run),
                "candidates": 0,
                "events_applied": 0,
                "skipped_existing": 0,
                "entities_touched": 0,
                "note": "retrieval_utility table absent or missing required columns",
            }

        action_cols = _table_columns(conn, "action_outcomes")
        goal_cols = _table_columns(conn, "goal_outcomes")
        has_actions = {"session_id", "success_score"}.issubset(action_cols)
        has_goals = {"session_id", "score", "domain", "outcome_id"}.issubset(goal_cols)
        has_linked_col = "linked_entities_json" in goal_cols
        if not has_actions and not has_goals:
            return {
                "success": True,
                "dry_run": bool(dry_run),
                "candidates": 0,
                "events_applied": 0,
                "skipped_existing": 0,
                "entities_touched": 0,
                "note": "no compatible action_outcomes or goal_outcomes table",
            }

        applied_keys: set[str] = set()
        if _table_exists(conn, "memrl_applied_events"):
            applied_keys = {
                str(r[0])
                for r in conn.execute("SELECT event_key FROM memrl_applied_events").fetchall()
            }

        # Retain ALL goals per session in chronological order and separate
        # explicitly-linked goals from unlinked session-level goals.
        sessions_with_goals: set[str] = set()
        linked_goals_by_session: dict[str, list[tuple[float, Optional[str], int, set[str], str]]] = {}
        unlinked_goals_by_session: dict[str, list[tuple[float, Optional[str], int, str]]] = {}
        if has_goals:
            if has_linked_col:
                g_rows = conn.execute(
                    """
                    SELECT session_id, score, domain, outcome_id, linked_entities_json, recorded_at
                    FROM goal_outcomes
                    WHERE session_id IS NOT NULL AND session_id != ''
                    ORDER BY recorded_at ASC, outcome_id ASC
                    """
                ).fetchall()
            else:
                g_rows = [
                    (r[0], r[1], r[2], r[3], "[]", r[4])
                    for r in conn.execute(
                        """
                        SELECT session_id, score, domain, outcome_id, recorded_at
                        FROM goal_outcomes
                        WHERE session_id IS NOT NULL AND session_id != ''
                        ORDER BY recorded_at ASC, outcome_id ASC
                        """
                    ).fetchall()
                ]
            for sid_raw, sc, dom, oid, linked_raw, rec_at in g_rows:
                sid = str(sid_raw).strip()
                sessions_with_goals.add(sid)
                linked_set = set(_parse_linked_entities_json(linked_raw))
                ts_key = str(rec_at or "")
                if linked_set:
                    linked_goals_by_session.setdefault(sid, []).append(
                        (float(sc), dom, int(oid), linked_set, ts_key)
                    )
                else:
                    unlinked_goals_by_session.setdefault(sid, []).append(
                        (float(sc), dom, int(oid), ts_key)
                    )

        action_by_session: dict[str, tuple[float, int]] = {}
        if has_actions:
            for sid, avg_sc, cnt in conn.execute(
                """
                SELECT session_id, AVG(success_score), COUNT(*)
                FROM action_outcomes
                WHERE session_id IS NOT NULL AND session_id != '' AND success_score IS NOT NULL
                GROUP BY session_id
                HAVING COUNT(*) >= ?
                """,
                (min_act,),
            ).fetchall():
                action_by_session[str(sid)] = (max(0.0, min(1.0, float(avg_sc))), int(cnt))

        # Keyset-page through retrieval_utility, excluding already-applied and
        # unsettled rows BEFORE filling `limit`.
        # Tuple: (sort_ts, sort_oid, sort_ru_id, ekey, ename, sc, dom, oid, src)
        pending: list[tuple[str, int, int, str, str, float, Optional[str], Optional[int], str]] = []
        seen_pending_keys: set[str] = set()
        skipped_existing = 0
        skipped_unsettled = 0
        last_ru_id = 0
        page_size = max(lim, 500)

        while len(pending) < lim:
            ru_rows = conn.execute(
                """
                SELECT id, session_id, entity_name
                FROM retrieval_utility
                WHERE cited = 1
                  AND id > ?
                  AND session_id IS NOT NULL AND session_id != ''
                  AND entity_name IS NOT NULL AND entity_name != ''
                ORDER BY id ASC
                LIMIT ?
                """,
                (last_ru_id, page_size),
            ).fetchall()
            if not ru_rows:
                break

            for ru_id, sid_raw, ename_raw in ru_rows:
                last_ru_id = int(ru_id)
                ename = str(ename_raw).strip()
                sid = str(sid_raw).strip()
                if not ename or _CFGI_RE.search(ename):
                    continue

                if sid in sessions_with_goals:
                    matched_any = False
                    # 1. Explicitly-linked goals apply ONLY if `ename` is in that goal's linked_entities.
                    for sc, dom, oid, linked_set, ts_key in linked_goals_by_session.get(sid, ()):
                        if ename not in linked_set:
                            continue
                        matched_any = True
                        ekey = goal_entity_event_key(oid, ename)
                        if ekey in applied_keys or ekey in seen_pending_keys:
                            skipped_existing += 1
                            continue
                        seen_pending_keys.add(ekey)
                        pending.append((ts_key, oid, last_ru_id, ekey, ename, sc, dom, oid, "goal_outcome"))
                        if len(pending) >= lim:
                            break
                    # 2. Unlinked goals in this session apply chronologically to all cited entities.
                    if len(pending) < lim:
                        for sc, dom, oid, ts_key in unlinked_goals_by_session.get(sid, ()):
                            matched_any = True
                            ekey = goal_entity_event_key(oid, ename)
                            if ekey in applied_keys or ekey in seen_pending_keys:
                                skipped_existing += 1
                                continue
                            seen_pending_keys.add(ekey)
                            pending.append((ts_key, oid, last_ru_id, ekey, ename, sc, dom, oid, "goal_outcome"))
                            if len(pending) >= lim:
                                break
                    if not matched_any:
                        # Session had only goals explicitly linked to other entities: do not misattribute.
                        skipped_unsettled += 1
                elif sid in action_by_session:
                    sc, _cnt = action_by_session[sid]
                    ekey = f"ru:{last_ru_id}"
                    if ekey in applied_keys or ekey in seen_pending_keys:
                        skipped_existing += 1
                        continue
                    seen_pending_keys.add(ekey)
                    pending.append(("", 0, last_ru_id, ekey, ename, sc, None, None, "action_outcomes"))
                else:
                    skipped_unsettled += 1
                    continue

                if len(pending) >= lim:
                    break

        # Apply goal-backed events in strict chronological order (recorded_at, outcome_id, ru_id).
        pending.sort(key=lambda row: (row[0], row[1], row[2]))

        if dry_run:
            return {
                "success": True,
                "dry_run": True,
                "candidates": len(pending),
                "events_applied": 0,
                "skipped_existing": skipped_existing,
                "skipped_unsettled": skipped_unsettled,
                "entities_touched": len({row[4] for row in pending}),
                "sample": [
                    {
                        "event_key": row[3],
                        "entity_name": row[4],
                        "score": round(row[5], 4),
                        "reward": round(score_to_reward(row[5]), 4),
                        "source": row[8],
                    }
                    for row in pending[:10]
                ],
            }

        if not pending:
            return {
                "success": True,
                "dry_run": False,
                "candidates": 0,
                "events_applied": 0,
                "skipped_existing": skipped_existing,
                "skipped_unsettled": skipped_unsettled,
                "entities_touched": 0,
                "alpha": eff_alpha,
            }

        ensure_memrl_schema(conn)

        applied = 0
        touched: set[str] = set()
        for _ts, _soid, _sru, ekey, ename, sc, dom, oid, src in pending:
            if oid is not None:
                upd = apply_outcome_q_updates(
                    conn,
                    entity_names=[ename],
                    score=sc,
                    domain=dom,
                    outcome_id=oid,
                    alpha=eff_alpha,
                    event_source=src,
                    ensure_schema=False,
                )
            else:
                ev_cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO memrl_applied_events (event_key, entity_name, source, reward)
                    VALUES (?, ?, ?, ?)
                    """,
                    (ekey, ename, src, round(score_to_reward(sc), 6)),
                )
                if ev_cur.rowcount == 0:
                    skipped_existing += 1
                    continue
                upd = apply_outcome_q_updates(
                    conn,
                    entity_names=[ename],
                    score=sc,
                    domain=None,
                    outcome_id=None,
                    alpha=eff_alpha,
                    ensure_schema=False,
                )
            if int(upd.get("entities_updated") or 0) > 0:
                applied += 1
                touched.add(ename)
            else:
                skipped_existing += int(upd.get("skipped_existing") or 0)

        conn.commit()
        return {
            "success": True,
            "dry_run": False,
            "candidates": len(pending),
            "events_applied": applied,
            "skipped_existing": skipped_existing,
            "skipped_unsettled": skipped_unsettled,
            "entities_touched": len(touched),
            "alpha": eff_alpha,
        }
    except Exception:
        if not dry_run:
            conn.rollback()
        raise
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
    p_sync.add_argument("--limit", type=int, default=500, help="Max eligible cited rows to apply")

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
