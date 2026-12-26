"""Write-path hygiene for the memory daemon: a gate for auto-generated types and
write-time origin (provenance) records.

Why. A measured pass over the live store found 55% of live entities were
auto-generated `reasoning_lesson/*`, near-duplicate observations were reported
and stored anyway, and hooks, distillers and subagents wrote with no origin.

GATE. A NEW entity whose entity_type starts with a configured prefix
(ENHANCED_MEMORY_GATE_TYPE_PREFIXES, comma separated, default
`reasoning_lesson`) is compared, by whole-entity simhash, against live
entities of the same prefix family. Within ENHANCED_MEMORY_GATE_MAX_DISTANCE
(default GATE_DEFAULT_MAX_DISTANCE) it is not stored: the existing entity
records the reinforcement (entity_reinforcement: count, first/last seen) and
the response names the absorbing entity. Curated types (`auto_memory/*`) and
everything else are untouched, and writes to an EXISTING name are never gated
(that is an update, not a new entity). The simhash is simhash_dedup.simhash64
(word tokens, blake2b), the same machinery as the per-observation check.
Enrichment ("[Context: ...]") observations are left out of the fingerprint:
they are generated per entity and would push identical lessons apart.

ORIGIN. Every create/update/absorb appends a row to entity_origin (agent,
session, channel, action, time). Callers that send no origin are accepted and
recorded with agent='unknown'; the unknown share is reported by
get_memory_status. Origin is provenance only. It is a caller-supplied string
and must never be used for authorization.

Schema changes are additive CREATE TABLE/INDEX IF NOT EXISTS: no existing table
is rewritten and no existing row is touched.

Gaps / not covered: the fingerprint is a bag-of-words simhash, so a lesson
that flips meaning with the same words (negation) can look identical; the
default threshold is conservative for that reason. Only entities written
through this daemon get a fingerprint; older family members are fingerprinted
lazily on first gate use, GATE_BACKFILL_BATCH per write.
"""

import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from simhash_dedup import hamming, simhash64

PREFIXES_ENV = "ENHANCED_MEMORY_GATE_TYPE_PREFIXES"
DISTANCE_ENV = "ENHANCED_MEMORY_GATE_MAX_DISTANCE"
ENABLED_ENV = "ENHANCED_MEMORY_WRITE_GATE"
DEFAULT_PREFIXES = "reasoning_lesson"
GATE_DEFAULT_MAX_DISTANCE = 6
GATE_MIN_TOKENS = 8
GATE_BACKFILL_BATCH = 400
UNKNOWN_AGENT = "unknown"
_FIELD_MAX = 200

DDL: Tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS entity_origin (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        entity_id INTEGER NOT NULL,
        action TEXT NOT NULL,
        agent TEXT NOT NULL,
        session TEXT,
        channel TEXT,
        written_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    "CREATE INDEX IF NOT EXISTS idx_entity_origin_entity ON entity_origin(entity_id)",
    """CREATE TABLE IF NOT EXISTS entity_reinforcement (
        entity_id INTEGER PRIMARY KEY,
        count INTEGER NOT NULL DEFAULT 0,
        first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS entity_fingerprint (
        entity_id INTEGER PRIMARY KEY,
        family TEXT NOT NULL,
        fp INTEGER NOT NULL,
        tokens INTEGER NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_entity_fingerprint_family ON entity_fingerprint(family)",
    """CREATE TABLE IF NOT EXISTS write_counters (
        name TEXT PRIMARY KEY,
        value INTEGER NOT NULL DEFAULT 0,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
)


def ensure_tables(cursor) -> None:
    for stmt in DDL:
        cursor.execute(stmt)


def gate_enabled() -> bool:
    return os.environ.get(ENABLED_ENV, "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def gate_prefixes() -> List[str]:
    raw = os.environ.get(PREFIXES_ENV, DEFAULT_PREFIXES)
    return [p.strip() for p in raw.split(",") if p.strip()]


def gate_max_distance() -> int:
    raw = os.environ.get(DISTANCE_ENV)
    if raw is None:
        return GATE_DEFAULT_MAX_DISTANCE
    try:
        value = int(raw)
    except ValueError:
        return GATE_DEFAULT_MAX_DISTANCE
    return max(0, min(value, 32))


def family_of(entity_type: Any, prefixes: Optional[List[str]] = None) -> Optional[str]:
    """The configured prefix this type belongs to, or None (not gated)."""
    if not isinstance(entity_type, str):
        return None
    for prefix in prefixes if prefixes is not None else gate_prefixes():
        if entity_type == prefix or entity_type.startswith(prefix):
            return prefix
    return None


def fingerprint_text(observations: List[Any]) -> str:
    """Observation text that identifies the lesson; enrichment lines excluded."""
    parts = [
        o for o in observations
        if isinstance(o, str) and not o.lstrip().startswith("[Context:")
    ]
    return "\n".join(parts)


def _signed(value: int) -> int:
    return value - (1 << 64) if value >= (1 << 63) else value


def _unsigned(value: int) -> int:
    return value + (1 << 64) if value < 0 else value


def fingerprint(observations: List[Any]) -> Tuple[int, int]:
    """(signed 64-bit simhash, token count) of an entity's lesson text."""
    text = fingerprint_text(observations)
    return _signed(simhash64(text)), len(re.findall(r"\w+", text))


def normalize_origin(value: Any, default_channel: str = "socket") -> Dict[str, str]:
    """Coerce a caller-supplied origin to {agent, session, channel}.

    Accepts a dict (agent|session|channel keys; also agent_id/session_id), a
    bare string (taken as the agent), or nothing. Anything unusable is
    recorded as agent='unknown'. Values are truncated; none is interpreted.
    """
    agent = session = channel = None
    if isinstance(value, str):
        agent = value
    elif isinstance(value, dict):
        agent = value.get("agent") or value.get("agent_id") or value.get("hook")
        session = value.get("session") or value.get("session_id")
        channel = value.get("channel")

    def clean(v: Any) -> Optional[str]:
        if v is None or isinstance(v, (dict, list)):
            return None
        s = str(v).strip()
        return s[:_FIELD_MAX] or None

    return {
        "agent": clean(agent) or UNKNOWN_AGENT,
        "session": clean(session) or "",
        "channel": clean(channel) or default_channel,
    }


def bump(cursor, name: str, by: int = 1) -> None:
    cursor.execute(
        """INSERT INTO write_counters (name, value) VALUES (?, ?)
           ON CONFLICT(name) DO UPDATE SET value = value + excluded.value,
                                           updated_at = CURRENT_TIMESTAMP""",
        (name, by),
    )


def record_origin(cursor, entity_id: int, action: str, origin: Dict[str, str]) -> None:
    cursor.execute(
        "INSERT INTO entity_origin (entity_id, action, agent, session, channel) "
        "VALUES (?, ?, ?, ?, ?)",
        (entity_id, action, origin["agent"], origin["session"], origin["channel"]),
    )
    bump(cursor, "origin_unknown" if origin["agent"] == UNKNOWN_AGENT else "origin_known")


def record_fingerprint(cursor, entity_id: int, family: str, observations: List[Any]) -> None:
    fp, tokens = fingerprint(observations)
    cursor.execute(
        """INSERT INTO entity_fingerprint (entity_id, family, fp, tokens)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(entity_id) DO UPDATE SET family = excluded.family,
                                                fp = excluded.fp, tokens = excluded.tokens""",
        (entity_id, family, fp, tokens),
    )


def _backfill(cursor, family: str) -> int:
    """Fingerprint up to GATE_BACKFILL_BATCH live family members that lack one."""
    rows = cursor.execute(
        """SELECT e.id FROM entities e
           LEFT JOIN entity_fingerprint f ON f.entity_id = e.id
           WHERE f.entity_id IS NULL AND e.entity_type LIKE ? ESCAPE '\\'
             AND e.archived_at IS NULL AND e.superseded_by IS NULL
             AND COALESCE(e.tier, '') != 'quarantine'
           LIMIT ?""",
        (_like_prefix(family), GATE_BACKFILL_BATCH),
    ).fetchall()
    for (eid,) in rows:
        obs = [r[0] for r in cursor.execute(
            "SELECT content FROM observations WHERE entity_id = ? ORDER BY id", (eid,)
        )]
        record_fingerprint(cursor, eid, family, obs)
    return len(rows)


def _like_prefix(prefix: str) -> str:
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def find_absorber(
    cursor, family: str, observations: List[Any], max_distance: int
) -> Optional[Tuple[int, str, int]]:
    """(entity_id, name, distance) of the closest live family member within
    max_distance, or None. Texts too short to fingerprint reliably never match."""
    fp, tokens = fingerprint(observations)
    if tokens < GATE_MIN_TOKENS:
        return None
    _backfill(cursor, family)
    new_u = _unsigned(fp)
    best: Optional[Tuple[int, int]] = None
    for eid, other, other_tokens in cursor.execute(
        """SELECT f.entity_id, f.fp, f.tokens FROM entity_fingerprint f
           JOIN entities e ON e.id = f.entity_id
           WHERE f.family = ? AND e.archived_at IS NULL AND e.superseded_by IS NULL
             AND COALESCE(e.tier, '') != 'quarantine'""",
        (family,),
    ).fetchall():
        if other_tokens < GATE_MIN_TOKENS:
            continue
        d = hamming(new_u, _unsigned(other))
        if d <= max_distance and (best is None or d < best[1]):
            best = (eid, d)
    if best is None:
        return None
    name = cursor.execute("SELECT name FROM entities WHERE id = ?", (best[0],)).fetchone()[0]
    return best[0], name, best[1]


def reinforce(cursor, entity_id: int) -> int:
    cursor.execute(
        """INSERT INTO entity_reinforcement (entity_id, count) VALUES (?, 1)
           ON CONFLICT(entity_id) DO UPDATE SET count = count + 1,
                                                last_seen = CURRENT_TIMESTAMP""",
        (entity_id,),
    )
    return cursor.execute(
        "SELECT count FROM entity_reinforcement WHERE entity_id = ?", (entity_id,)
    ).fetchone()[0]


def counters(conn: sqlite3.Connection) -> Dict[str, int]:
    return {n: v for n, v in conn.execute("SELECT name, value FROM write_counters")}
