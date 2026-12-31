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
get_memory_status. Origin is a caller-supplied provenance string (not
cryptographic authentication); it is ignored for write enforcement unless the
opt-in ENHANCED_MEMORY_TRUST_LOCK=1 guard is explicitly enabled. The relation tool
(supersession_filter.replace_entry) always uses it, with the lock on or off.

Schema changes add the auxiliary tables (`entity_origin`, `entity_fingerprint`,
`entity_reinforcement`, `write_counters`) via `CREATE TABLE IF NOT EXISTS` and
add the additive `entities.trust_rank` column (`DEFAULT 2`); existing rows are
not rewritten.

Gaps / not covered: the fingerprint is a bag-of-words simhash, so a lesson
that flips meaning with the same words (negation) can look identical; the
default threshold is conservative for that reason. Only entities written
through this daemon get a fingerprint; older family members are fingerprinted
lazily on first gate use, GATE_BACKFILL_BATCH per write.
"""

import logging
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from memory_sanitization import clean_observations
from payload_codec import decode_payload, payload_texts
from secret_scrubber import scrub_text
from simhash_dedup import hamming, simhash64

logger = logging.getLogger("write_gate")

PREFIXES_ENV = "ENHANCED_MEMORY_GATE_TYPE_PREFIXES"
DISTANCE_ENV = "ENHANCED_MEMORY_GATE_MAX_DISTANCE"
ENABLED_ENV = "ENHANCED_MEMORY_WRITE_GATE"
TRUST_LOCK_ENV = "ENHANCED_MEMORY_TRUST_LOCK"
DEFAULT_PREFIXES = "reasoning_lesson"
GATE_DEFAULT_MAX_DISTANCE = 6
GATE_MIN_TOKENS = 8
GATE_BACKFILL_BATCH = 400
UNKNOWN_AGENT = "unknown"
_FIELD_MAX = 200

# Opt-in source trust rank hierarchy: user (3) > tool (2) > assistant (1).
# Disabled by default (ENHANCED_MEMORY_TRUST_LOCK=0). Derived from caller-supplied
# origin and entity_type metadata (never from caller JSON `trust_rank` fields).
# Before enabling ENHANCED_MEMORY_TRUST_LOCK=1 on an existing database, backfill
# existing rows' trust_rank from entity_type and origin.
# Also repair first (found by a review, 2026-12-28): server.trust_refusal, which guards
# revert and update, takes the writer's rank from the entry's own type. Any caller
# therefore passes on a curated entry (`auto_memory/*`), and the lock does not protect
# it there. These paths have no origin, so they need a fixed rank of TRUST_TOOL.
TRUST_ASSISTANT = 1
TRUST_TOOL = 2
TRUST_USER = 3
TRUST_LABELS: Dict[int, str] = {
    TRUST_ASSISTANT: "assistant",
    TRUST_TOOL: "tool",
    TRUST_USER: "user",
}

_ASSISTANT_CHANNELS: frozenset[str] = frozenset(
    {"consolidation", "distiller", "rlm", "dream", "sleeptime", "assistant"}
)
_TOOL_ONLY_CHANNELS: frozenset[str] = frozenset(
    {"hook", "subagent", "tool", "ci", "cron", "sync", "backfill", "report"}
)
_USER_CHANNELS: frozenset[str] = frozenset(
    {"user", "operator", "human", "direct", "memory_promotion"}
)
_ASSISTANT_AGENT_PREFIXES: Tuple[str, ...] = (
    "agi/consolidation",
    "consolidation",
    "sleeptime",
    "rlm_distiller",
    "dream",
    "assistant",
)
_TOOL_AGENT_PREFIXES: Tuple[str, ...] = (
    "hook:",
    "hook/",
    "subagent:",
    "subagent/",
    "ci:",
    "tool:",
    "cron:",
)
_ASSISTANT_ENTITY_PREFIXES: Tuple[str, ...] = (
    "reasoning_lesson",
    "pattern_",
    "causal_pattern",
    "distilled_strategy",
    "dream_",
)
_USER_ENTITY_PREFIXES: Tuple[str, ...] = (
    "auto_memory",  # without a "/" too: a memory file that names no type
    "user_",
)


class SourceTrustError(PermissionError):
    """Raised when a lower-trust write attempts to overwrite or supersede a higher-trust memory."""

    def __init__(
        self,
        message: str,
        *,
        entity_name: str = "",
        incoming_rank: int = TRUST_ASSISTANT,
        existing_rank: int = TRUST_USER,
    ) -> None:
        super().__init__(message)
        self.entity_name = entity_name
        self.incoming_rank = int(incoming_rank)
        self.existing_rank = int(existing_rank)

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
             AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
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
    max_distance, or None. Texts too short to fingerprint reliably never match.
    An entry that a search leaves out absorbs nothing: the new text would be lost."""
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
             AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
             AND COALESCE(datetime(e.valid_until) > datetime('now'), 1)""",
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


def _replaced_by_relation(cursor, entity_id: int) -> bool:
    """Did the relation tool (supersession_filter) replace this entry?"""
    try:
        row = cursor.execute(
            """SELECT 1 FROM entities e JOIN relations r
                 ON r.from_entity_id = e.superseded_by AND r.to_entity_id = e.id
                AND r.relation_type = 'supersedes' AND r.created_at = e.valid_until
               WHERE e.id = ? LIMIT 1""",
            (entity_id,),
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such" not in str(exc):
            raise
        return False  # a table or column is missing: the tool does not write to such a store
    return row is not None


def hiding_marks(cursor, entity_id: int) -> List[str]:
    """What keeps an entry out of every search and out of the prompt hook."""
    row = cursor.execute(
        """SELECT e.archived_at, e.superseded_by,
                  COALESCE(newer.name, CASE WHEN typeof(e.superseded_by) = 'text' AND trim(e.superseded_by) != '' THEN e.superseded_by END),
                  e.tier
           FROM entities e LEFT JOIN entities newer ON newer.id = e.superseded_by
           WHERE e.id = ?""",
        (entity_id,),
    ).fetchone()
    archived_at, superseded_by, newer, tier = row or (None,) * 4
    marks = []
    if archived_at is not None:
        marks.append(f"archived at {archived_at}")
    if superseded_by is not None:
        # undo_supersedes takes back what the relation tool did.
        by_relation = _replaced_by_relation(cursor, entity_id)
        how = "superseded via relation" if by_relation else "replaced"
        marks.append(f"{how} by '{newer or superseded_by}'")
    if tier == "quarantine":
        marks.append("in quarantine")
    if tier == "archive" and archived_at is None:
        marks.append("in tier 'archive'")
    return marks


def hidden_reason(cursor, entity_id: int) -> Optional[str]:
    """Why search_nodes does not show an entry, or None."""
    marks = hiding_marks(cursor, entity_id)
    return f"not shown by search_nodes: {' and '.join(marks)}" if marks else None


def own_texts(observations: List[Any]) -> List[str]:
    """The texts of an entry, without the context line that the enrichment adds."""
    texts = (str(obs).strip() for obs in observations)
    return [text for text in texts if text and not text.startswith("[Context:")]


def row_texts(cursor, entity_id: int) -> List[Any]:
    """The texts of an entry in the observations table, also those that a later write
    replaced. A note imported from another node has no packed text, only these."""
    return [row[0] for row in cursor.execute(
        "SELECT content FROM observations WHERE entity_id = ? ORDER BY id", (entity_id,)
    )]


def comes_back(cursor, entity_id: int, *written: List[Any]) -> Optional[str]:
    """Why an entry was hidden that a write with these observations shows again, or None.

    A different text brings an entry back, also one that was retired on purpose (Marc,
    2026-12-27). The same old text does not: the present one or that of any earlier
    version, in any order and with any white space. Nothing takes an entry out of
    quarantine.

    Ask with all the cleaned observations that the entry will hold, before the write
    makes them a version of it and with the write lock held. A write that adds to an
    entry gives its own observations too, and each of the two has to be new. Call
    `show_again` when the write is complete.
    """
    marks = hiding_marks(cursor, entity_id)
    tier, expired, payload = cursor.execute(
        """SELECT tier, CASE WHEN datetime(valid_until) <= datetime('now') THEN valid_until END,
                  compressed_data
           FROM entities WHERE id = ?""",
        (entity_id,),
    ).fetchone()
    if tier == "quarantine":
        return None
    # search_nodes shows this one, but the search by meaning does not.
    if not marks and expired:
        marks.append(f"valid until {expired}")
    if not marks:
        return None

    # An old version can hold a secret that a write removes today. To look for secrets
    # takes long, and only a text in which one was removed can equal such a version.
    redact = any("[REDACTED:" in str(obs) for texts in written for obs in texts)

    def cleaned(texts: List[Any]) -> frozenset:
        if redact:
            texts = [scrub_text(str(text)).text for text in texts]
        return frozenset(" ".join(t.split()) for t in own_texts(clean_observations(texts)))

    new = [cleaned(texts) for texts in written]
    if not all(new):
        return None
    versions = cursor.execute(
        "SELECT compressed_data FROM memory_versions WHERE entity_id = ?", (entity_id,)
    )
    for blob in [payload, *(row[0] for row in versions)]:
        try:
            old = payload_texts(decode_payload(blob)) if blob else row_texts(cursor, entity_id)
        except Exception as exc:  # a bad old blob must not block the write
            logger.warning("entity %s: unreadable version not compared: %s", entity_id, exc)
            continue
        if cleaned(old) in new:
            return None
    return f"hidden until this write: {' and '.join(marks)}"


def show_again(cursor, entity_id: int) -> None:
    """Let every search find an entry again, and have its vector made from the new text."""
    cursor.execute(
        """UPDATE entities
           SET archived_at = NULL, superseded_by = NULL,
               valid_until = CASE WHEN datetime(valid_until) > datetime('now')
                                  THEN valid_until END,
               tier = CASE WHEN tier = 'archive' THEN 'reference' ELSE tier END,
               vector_indexed_at = NULL
           WHERE id = ? AND COALESCE(tier, '') != 'quarantine'""",
        (entity_id,),
    )


def counters(conn: sqlite3.Connection) -> Dict[str, int]:
    return {n: v for n, v in conn.execute("SELECT name, value FROM write_counters")}


def trust_lock_enabled() -> bool:
    return os.environ.get(TRUST_LOCK_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def ensure_trust_column(cursor) -> bool:
    """Idempotently add `entities.trust_rank INTEGER NOT NULL DEFAULT 2` if absent."""
    has_entities = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entities'"
    ).fetchone()
    if not has_entities:
        return False
    cols = {row[1] for row in cursor.execute("PRAGMA table_info(entities)").fetchall()}
    if "trust_rank" not in cols:
        try:
            cursor.execute(
                "ALTER TABLE entities ADD COLUMN trust_rank INTEGER NOT NULL DEFAULT 2"
            )
            return True
        except sqlite3.OperationalError as exc:
            if "duplicate column name" in str(exc).lower():
                return False
            raise
    return False


def resolve_trust_rank(
    origin: Optional[Dict[str, str]],
    entity_type: str = "",
) -> int:
    """Deterministically derive `trust_rank` in `{1, 2, 3}` (user 3 > tool 2 > assistant 1).

    Notes:
      - Never reads or honors caller-supplied `trust_rank` JSON fields.
      - Automated/derived entity types (`reasoning_lesson*`, `pattern_*`,
        `causal_pattern`, `distilled_strategy`, `dream_*`) resolve to `TRUST_ASSISTANT` (1).
      - Consolidation/sleep/distiller channels and agents resolve to `TRUST_ASSISTANT` (1).
      - Tool/hook/subagent/CI channels and agents resolve to `TRUST_TOOL` (2).
      - Derived from caller-supplied `origin` and `entity_type` metadata (advisory
        provenance, not cryptographic authentication).
    """
    et = (entity_type or "").strip().lower()
    if et.startswith(_ASSISTANT_ENTITY_PREFIXES):
        return TRUST_ASSISTANT

    orig = origin if isinstance(origin, dict) else {}
    agent = str(orig.get("agent") or UNKNOWN_AGENT).strip().lower()
    orig_channel = str(orig.get("channel") or "").strip().lower()

    # 1. Check origin channel / agent for assistant or tool-only provenance.
    if orig_channel in _ASSISTANT_CHANNELS or agent.startswith(_ASSISTANT_AGENT_PREFIXES):
        return TRUST_ASSISTANT
    if orig_channel in _TOOL_ONLY_CHANNELS or agent.startswith(_TOOL_AGENT_PREFIXES):
        return TRUST_TOOL

    # 2. User/operator channels or curated user memory types.
    if orig_channel in _USER_CHANNELS:
        return TRUST_USER
    if et.startswith(_USER_ENTITY_PREFIXES):
        return TRUST_USER
    return TRUST_TOOL


def rank_to_keep(existing_rank: int, former_type: str) -> int:
    """The rank that an entry keeps when a write may change its type.

    The user's own entry stays the user's own. Its former type says so where the column does
    not: rows from before the column have the default there, and imported ones have no version
    that remembers the type (all 1375 on macmini, 2026-12-30). That default is TRUST_TOOL; an
    entry of an automatic job (TRUST_ASSISTANT) has its rank from its writer, whatever its type.
    """
    if existing_rank == TRUST_TOOL and resolve_trust_rank(None, former_type) == TRUST_USER:
        return TRUST_USER
    return existing_rank


def write_rank_permits_update(incoming_rank: int, existing_rank: int) -> bool:
    """Return True iff `incoming_rank` is allowed to overwrite/supersede `existing_rank`.

    Fails closed on any rank outside `{TRUST_ASSISTANT, TRUST_TOOL, TRUST_USER}`.
    """
    if incoming_rank not in TRUST_LABELS or existing_rank not in TRUST_LABELS:
        return False
    return int(incoming_rank) >= int(existing_rank)


def enforce_write_rank_update(
    cursor,
    entity_id: int,
    incoming_rank: int,
    *,
    entity_name: str = "",
) -> int:
    """Check `entities.trust_rank` for `entity_id` and raise `SourceTrustError` if blocked.

    Returns the existing `trust_rank` when allowed.
    """
    ensure_trust_column(cursor)
    row = cursor.execute(
        "SELECT name, COALESCE(trust_rank, 2) FROM entities WHERE id = ?",
        (int(entity_id),),
    ).fetchone()
    if row is None:
        return TRUST_ASSISTANT
    name = entity_name or str(row[0] or "")
    existing_rank = int(row[1])
    if trust_lock_enabled() and not write_rank_permits_update(incoming_rank, existing_rank):
        inc_label = TRUST_LABELS.get(incoming_rank, str(incoming_rank))
        ext_label = TRUST_LABELS.get(existing_rank, str(existing_rank))
        raise SourceTrustError(
            f"trust lock refused write to '{name}': incoming rank {inc_label}({incoming_rank}) "
            f"< existing rank {ext_label}({existing_rank})",
            entity_name=name,
            incoming_rank=incoming_rank,
            existing_rank=existing_rank,
        )
    return existing_rank
