#!/usr/bin/env python3
"""Canonical SQL eligibility gate shared by recall hooks, shadow decider, and canary.

Single source of truth for which SQLite entities may be injected unsolicited into
prompts. Fails CLOSED when `entity_visibility` is absent (matching the installed
per-prompt recall hook). Uses explicit LIKE ESCAPE so SQLite and Python agree on
case and literal underscores (`reasoning_lesson%`, `session_episode/%`).

The text is the one that the entry holds now (`present_text`), not its oldest row: the rows
also keep the texts that a later write replaced.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

# The prompt hook loads this file with only ops/ on its path.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from payload_codec import decode_payload, inflate, is_pickle_payload, payload_texts  # noqa: E402

EXCLUDED_TIERS = ("archive", "quarantine")
EXCLUDED_HOOK_TYPE_PREFIXES = ("reasoning_lesson", "session_episode/")

# All static SQL queries ALWAYS enforce entity_visibility (fail-closed).
_SQL_VIS_CONTENT = (
    "SELECT o.content FROM observations o "
    "JOIN entities e ON e.id = o.entity_id "
    "WHERE o.entity_id = ? "
    "  AND COALESCE(e.tier,'') NOT IN ('archive','quarantine') "
    "  AND e.archived_at IS NULL AND e.superseded_by IS NULL "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'reasoning\\_lesson%' ESCAPE '\\' "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'session\\_episode/%' ESCAPE '\\' "
    "  AND EXISTS (SELECT 1 FROM entity_visibility v WHERE v.entity_id = e.id AND v.visibility IN ('cluster','public')) "
    "ORDER BY o.id LIMIT 1"
)

_SQL_FULL_CONTENT = (
    "SELECT o.content FROM observations o "
    "JOIN entities e ON e.id = o.entity_id "
    "WHERE o.entity_id = ? "
    "  AND COALESCE(e.tier,'') NOT IN ('archive','quarantine') "
    "  AND e.archived_at IS NULL AND e.superseded_by IS NULL "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'reasoning\\_lesson%' ESCAPE '\\' "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'session\\_episode/%' ESCAPE '\\' "
    "  AND EXISTS (SELECT 1 FROM entity_visibility v WHERE v.entity_id = e.id AND v.visibility IN ('cluster','public')) "
    "  AND NOT EXISTS (SELECT 1 FROM entity_origin g WHERE g.entity_id = e.id AND (g.agent = 'unknown' OR g.channel LIKE 'external:%')) "
    "ORDER BY o.id LIMIT 1"
)

_SQL_VIS_NAME = (
    "SELECT o.content, e.name FROM observations o "
    "JOIN entities e ON e.id = o.entity_id "
    "WHERE o.entity_id = ? "
    "  AND COALESCE(e.tier,'') NOT IN ('archive','quarantine') "
    "  AND e.archived_at IS NULL AND e.superseded_by IS NULL "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'reasoning\\_lesson%' ESCAPE '\\' "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'session\\_episode/%' ESCAPE '\\' "
    "  AND EXISTS (SELECT 1 FROM entity_visibility v WHERE v.entity_id = e.id AND v.visibility IN ('cluster','public')) "
    "ORDER BY o.id LIMIT 1"
)

_SQL_FULL_NAME = (
    "SELECT o.content, e.name FROM observations o "
    "JOIN entities e ON e.id = o.entity_id "
    "WHERE o.entity_id = ? "
    "  AND COALESCE(e.tier,'') NOT IN ('archive','quarantine') "
    "  AND e.archived_at IS NULL AND e.superseded_by IS NULL "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'reasoning\\_lesson%' ESCAPE '\\' "
    "  AND LOWER(COALESCE(e.entity_type,'')) NOT LIKE 'session\\_episode/%' ESCAPE '\\' "
    "  AND EXISTS (SELECT 1 FROM entity_visibility v WHERE v.entity_id = e.id AND v.visibility IN ('cluster','public')) "
    "  AND NOT EXISTS (SELECT 1 FROM entity_origin g WHERE g.entity_id = e.id AND (g.agent = 'unknown' OR g.channel LIKE 'external:%')) "
    "ORDER BY o.id LIMIT 1"
)

_GATE_QUERIES: dict[tuple[bool, bool], str] = {
    (False, False): _SQL_VIS_CONTENT,
    (False, True): _SQL_FULL_CONTENT,
    (True, False): _SQL_VIS_NAME,
    (True, True): _SQL_FULL_NAME,
}

CANONICAL_HOOK_GATE_SQL = _SQL_FULL_CONTENT


def is_hook_eligible_entity_type(entity_type: str | None, tier: str | None) -> bool:
    """True when an entity's type and tier can pass the automatic recall hook.

    Matches the SQLite LIKE ESCAPE predicate exactly (ASCII case-insensitive,
    literal underscore). SQLite remains the authoritative safety gate at query time.
    """
    if (tier or "") in EXCLUDED_TIERS:
        return False
    etype = (entity_type or "").lower()
    return not any(etype.startswith(p) for p in EXCLUDED_HOOK_TYPE_PREFIXES)


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        is not None
    )


def present_text(row: str, packed: bytes | None) -> str | None:
    """The first text that an entry holds now, or None when a later write left it none.

    `row` is its oldest row. It is the answer when there is no packed text (a note imported
    from another node), and when that cannot be read or has no list of texts, as before.
    """
    if not packed:
        return row
    try:
        raw = inflate(packed)
        if is_pickle_payload(raw):
            data = decode_payload(packed)
        else:
            data = json.loads(raw.removeprefix(b"\x01"))  # an old writer put this byte first
        if isinstance(data, dict) and "observations" not in data:
            return row
        texts = [str(text) for text in payload_texts(data)]
    except Exception:  # raised here, it would end the recall for every entry of the prompt
        return row
    return next((text for text in texts if text.strip()), None)


def build_hook_gate_sql(conn: sqlite3.Connection, *, include_name: bool = False) -> str:
    """Return the canonical fail-closed SQL gate for unsolicited memory injection.

    Always requires `entity_visibility` (never fails open when the table is missing).
    Enforces `entity_origin` when that table exists. Run the query on `conn`: it calls
    `present_text`, which is made known to this connection only.
    """
    has_orig = _has_table(conn, "entity_origin")
    sql = _GATE_QUERIES[(bool(include_name), has_orig)]
    if "compressed_data" not in {r[1] for r in conn.execute("PRAGMA table_info(entities)")}:
        return sql
    conn.create_function("present_text", 2, present_text, deterministic=True)
    return sql.replace(
        "SELECT o.content", "SELECT present_text(o.content, e.compressed_data)"
    ).replace(
        "ORDER BY o.id",
        "AND present_text(o.content, e.compressed_data) IS NOT NULL ORDER BY o.id",
    )


def count_untagged_curated(conn: sqlite3.Connection) -> int:
    """Count live curated auto_memory (bare or typed) entities lacking visibility.

    Fails closed: when `entity_visibility` is absent, every live curated entity
    counts as untagged rather than returning 0.
    """
    if not _has_table(conn, "entity_visibility"):
        row = conn.execute(
            "SELECT COUNT(*) FROM entities e "
            "WHERE (e.entity_type = 'auto_memory' OR e.entity_type LIKE 'auto\\_memory/%' ESCAPE '\\') "
            "  AND COALESCE(e.tier,'') NOT IN ('archive','quarantine') "
            "  AND e.archived_at IS NULL "
            "  AND (e.superseded_by IS NULL OR e.superseded_by = '')"
        ).fetchone()
        return int(row[0]) if row else 0
    row = conn.execute(
        "SELECT COUNT(*) FROM entities e "
        "WHERE (e.entity_type = 'auto_memory' OR e.entity_type LIKE 'auto\\_memory/%' ESCAPE '\\') "
        "  AND COALESCE(e.tier,'') NOT IN ('archive','quarantine') "
        "  AND e.archived_at IS NULL "
        "  AND (e.superseded_by IS NULL OR e.superseded_by = '') "
        "  AND NOT EXISTS (SELECT 1 FROM entity_visibility v WHERE v.entity_id = e.id)"
    ).fetchone()
    return int(row[0]) if row else 0


def verify_gate_rejects_ineligible() -> tuple[bool, str]:
    """Falsifiable self-check: prove build_hook_gate_sql rejects private/untagged/external/missing-table."""
    mem = sqlite3.connect(":memory:")
    try:
        mem.executescript(
            """
            CREATE TABLE entities (
                id INTEGER PRIMARY KEY, name TEXT, entity_type TEXT, tier TEXT,
                archived_at TEXT, superseded_by INTEGER
            );
            CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
            INSERT INTO entities VALUES (1, 'no-table', 'auto_memory/reference', 'reference', NULL, NULL);
            INSERT INTO observations VALUES (1, 1, 'must fail closed');
            """
        )
        # Missing entity_visibility table MUST fail closed (OperationalError), never admit row 1.
        failed_closed = False
        try:
            mem.execute(build_hook_gate_sql(mem), (1,)).fetchone()
        except sqlite3.OperationalError:
            failed_closed = True
        if not failed_closed:
            return False, "gate failed open when entity_visibility table was absent"

        mem.executescript(
            """
            CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
            CREATE TABLE entity_origin (id INTEGER PRIMARY KEY, entity_id INTEGER, agent TEXT, channel TEXT);

            INSERT INTO entities VALUES (2, 'good', 'auto_memory/reference', 'reference', NULL, NULL);
            INSERT INTO observations VALUES (2, 2, 'good fact');
            INSERT INTO entity_visibility VALUES (2, 'cluster');
            INSERT INTO entity_origin VALUES (1, 2, 'reconcile_file_memories', 'file:good.md');

            INSERT INTO entities VALUES (3, 'untagged', 'auto_memory/reference', 'reference', NULL, NULL);
            INSERT INTO observations VALUES (3, 3, 'untagged fact');

            INSERT INTO entities VALUES (4, 'priv', 'auto_memory/reference', 'reference', NULL, NULL);
            INSERT INTO observations VALUES (4, 4, 'private fact');
            INSERT INTO entity_visibility VALUES (4, 'private');

            INSERT INTO entities VALUES (5, 'ext', 'research_paper', 'reference', NULL, NULL);
            INSERT INTO observations VALUES (5, 5, 'external paper');
            INSERT INTO entity_visibility VALUES (5, 'cluster');
            INSERT INTO entity_origin VALUES (2, 5, 'research-paper-mcp', 'external:paper');

            INSERT INTO entities VALUES (6, 'mixed-case-lesson', 'Reasoning_Lesson/v1', 'reference', NULL, NULL);
            INSERT INTO observations VALUES (6, 6, 'lesson');
            INSERT INTO entity_visibility VALUES (6, 'cluster');

            -- A real store has this column, and the query for such a store is the one to check.
            ALTER TABLE entities ADD COLUMN compressed_data BLOB;
            """
        )
        sql = build_hook_gate_sql(mem)
        if mem.execute(sql, (2,)).fetchone() is None:
            return False, "gate rejected valid cluster-visible entity"
        if mem.execute(sql, (3,)).fetchone() is not None:
            return False, "gate admitted untagged entity with no entity_visibility row"
        if mem.execute(sql, (4,)).fetchone() is not None:
            return False, "gate admitted private entity"
        if mem.execute(sql, (5,)).fetchone() is not None:
            return False, "gate admitted external:* origin entity"
        if mem.execute(sql, (6,)).fetchone() is not None:
            return False, "gate admitted mixed-case Reasoning_Lesson entity"
        return True, "positive + 5 negative fail-closed gate checks passed"
    finally:
        mem.close()
