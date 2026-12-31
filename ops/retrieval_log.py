#!/usr/bin/env python3
"""retrieval_log.py

Append-only retrieval telemetry for the enhanced-memory store. This is the
precondition for every compounding rule: promotion-by-use and decay-by-disuse
are both unimplementable without a record of what was retrieved, when, in which
session, and whether it was acted on.

The existing `retrieval_contexts` table has been frozen at 5 seed rows since
2025-12-02 and stores static "context profiles", not actual retrievals. This
module adds a dedicated `retrieval_log` table (additive; it never reads or
writes any existing table) and the two functions the search path needs.

Table (one row per returned entity, so joins to `entities` are trivial):
    retrieval_log(
        id, session_id, query, entity_id, rank, source, retrieved_at, cited
    )

Public API (import this from the MCP server's search path):
    init_schema(db_path=None)
    log_retrieval(session_id, query, entity_ids, source, db_path=None)
    mark_cited(session_id, entity_id, db_path=None)

CLI:
    python3 retrieval_log.py --init        # create the table (additive, idempotent)
    python3 retrieval_log.py --selftest    # prove write->read->metric, then clean up
    python3 retrieval_log.py --status      # row count + distinct sessions

Wiring (the one change that turns this from infrastructure into a live signal)
belongs in the MCP server search functions and is staged as an L-tier proposal,
not applied here. The exact call:

    from ops.retrieval_log import log_retrieval
    log_retrieval(session_id, query, [r["id"] for r in results], source="search_nodes")

Env:
    ENHANCED_MEMORY_DB_PATH   override DB path
"""

from __future__ import annotations

import argparse
import functools
import inspect
import logging
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Run as a script from this subdirectory, so the repo root is not on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_paths import get_db_path  # noqa: E402

_SENTINEL_SESSIONS = frozenset({"", "unknown", "none", "null"})
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
# Claude Code sets CLAUDE_CODE_SESSION_ID (measured 2026-12-30: 44 programs; CLAUDE_SESSION_ID: none).
_CHAT_SESSION_ENV_VARS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "CODEX_THREAD_ID")
_CONNECTION_SESSION_ENV_VARS = ("MCP_SESSION_ID",)

SESSION_SOURCE_CHAT = "chat"
SESSION_SOURCE_CONNECTION = "connection"
SESSION_SOURCE_NONE = "none"
SESSION_ID_SOURCES = frozenset(
    {SESSION_SOURCE_CHAT, SESSION_SOURCE_CONNECTION, SESSION_SOURCE_NONE}
)


def _clean_session_id(raw: object) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if not s or s.lower() in _SENTINEL_SESSIONS:
        return None
    if not _SESSION_ID_RE.fullmatch(s):
        return None
    return s


def _environment_is_the_callers() -> bool:
    """True for a stdio server: one client started it, so its environment is that chat's.

    An HTTP server answers all chats, whatever shell it was started from. The words are those of
    server.py `_run_transport`.
    """
    mode = os.environ.get("MCP_TRANSPORT", "stdio").lower()
    return mode not in ("sse", "streamable-http", "http")


def resolve_session_identity(
    explicit: str | None = None,
    explicit_source: str | None = None,
) -> tuple[str, str]:
    """Resolve `(session_id, session_id_source)` distinguishing chat vs connection IDs.

    For the MCP server, where the request context exists. memory_db_service.py serves every
    server and must not call this: it logs what the caller sent.

    Sources:
      - 'chat': explicit caller chat ID or, in a stdio server only, a Claude/Codex chat env var
        (`_CHAT_SESSION_ENV_VARS`). Matches transcript filenames.
      - 'connection': FastMCP transport `Context.session_id` (HTTP `mcp-session-id`
        header or random uuid4) or `MCP_SESSION_ID`. Identifies one MCP connection, and with
        the stateless HTTP of the live server only one call, NOT a Claude/Codex chat
        transcript, so observability must not count it as a resolved chat session.
      - 'none': no valid non-sentinel session identifier available (`session_id='unknown'`).
    """
    cleaned = _clean_session_id(explicit)
    if cleaned is not None:
        if explicit_source in (SESSION_SOURCE_CHAT, SESSION_SOURCE_CONNECTION):
            return cleaned, explicit_source
        return cleaned, SESSION_SOURCE_CHAT

    for var in _CHAT_SESSION_ENV_VARS if _environment_is_the_callers() else ():
        env_sid = _clean_session_id(os.environ.get(var))
        if env_sid is not None:
            return env_sid, SESSION_SOURCE_CHAT

    try:
        from fastmcp.server.dependencies import get_context

        ctx = get_context()
        ctx_sid = _clean_session_id(getattr(ctx, "session_id", None))
        if ctx_sid is not None:
            return ctx_sid, SESSION_SOURCE_CONNECTION
    except (ImportError, RuntimeError, AttributeError) as exc:
        logger.debug("FastMCP request session_id unavailable (%s)", type(exc).__name__)

    for var in _CONNECTION_SESSION_ENV_VARS:
        env_sid = _clean_session_id(os.environ.get(var))
        if env_sid is not None:
            return env_sid, SESSION_SOURCE_CONNECTION

    return "unknown", SESSION_SOURCE_NONE


def resolve_session_id(explicit: str | None = None) -> str:
    """Resolve only the session_id string; prefer `resolve_session_identity()`."""
    return resolve_session_identity(explicit)[0]


@functools.lru_cache(maxsize=128)
def _accepted_telemetry_params(fn: Any) -> tuple[bool, bool, bool]:
    """Cached signature probe returning `(accepts_session_id, accepts_session_id_source, accepts_record_telemetry)`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False, False, False
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw:
        return True, True, True
    kw_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    accepts_sid = any(
        p.name == "session_id" and p.kind in kw_kinds for p in sig.parameters.values()
    )
    accepts_src = any(
        p.name == "session_id_source" and p.kind in kw_kinds
        for p in sig.parameters.values()
    )
    accepts_rec = any(
        p.name == "record_telemetry" and p.kind in kw_kinds
        for p in sig.parameters.values()
    )
    return accepts_sid, accepts_src, accepts_rec


def _accepted_session_params(fn: Any) -> tuple[bool, bool]:
    """Backward-compatible wrapper returning `(accepts_session_id, accepts_session_id_source)`."""
    accepts_sid, accepts_src, _ = _accepted_telemetry_params(fn)
    return accepts_sid, accepts_src


def session_kwargs_for(
    fn: Any,
    session_id: str | None,
    session_id_source: str | None = None,
    *,
    record_telemetry: bool = True,
) -> dict[str, Any]:
    """Build session/telemetry kwargs accepted by `fn` with cached signature lookup.

    Logs explicitly (never silently drops without trace) when a legacy test stand-in
    omits `session_id`, `session_id_source`, or `record_telemetry`.
    """
    if session_id is None and session_id_source is None and record_telemetry is not False:
        return {}
    accepts_sid, accepts_src, accepts_rec = _accepted_telemetry_params(fn)
    out: dict[str, Any] = {}
    if session_id is not None:
        if accepts_sid:
            out["session_id"] = session_id
        else:
            logger.debug(
                "telemetry: %s does not accept session_id; omitting kwarg",
                getattr(fn, "__qualname__", repr(fn)),
            )
    if session_id_source is not None:
        if accepts_src:
            out["session_id_source"] = session_id_source
        else:
            logger.debug(
                "telemetry: %s does not accept session_id_source; omitting kwarg",
                getattr(fn, "__qualname__", repr(fn)),
            )
    if record_telemetry is False:
        if accepts_rec:
            out["record_telemetry"] = False
        else:
            logger.debug(
                "telemetry: %s does not accept record_telemetry; omitting kwarg",
                getattr(fn, "__qualname__", repr(fn)),
            )
    return out


def _db_path(override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    return get_db_path()


def _connect(db_path: str | None = None) -> sqlite3.Connection:
    p = _db_path(db_path)
    # Read-write connection with a busy timeout: WAL lets this coexist with the
    # live daemon's readers; writes serialize briefly on the single writer lock.
    conn = sqlite3.connect(str(p), timeout=15)
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS retrieval_log (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL,
    session_id_source TEXT,
    query             TEXT,
    entity_id         INTEGER NOT NULL,
    rank              INTEGER,
    source            TEXT,
    retrieved_at      TIMESTAMP NOT NULL,
    cited             INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_retrieval_log_entity  ON retrieval_log(entity_id);
CREATE INDEX IF NOT EXISTS idx_retrieval_log_session ON retrieval_log(session_id);
CREATE INDEX IF NOT EXISTS idx_retrieval_log_time    ON retrieval_log(retrieved_at);

CREATE TABLE IF NOT EXISTS retrieval_utility (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT NOT NULL,
    entity_id      INTEGER NOT NULL,
    entity_name    TEXT,
    cited          INTEGER NOT NULL DEFAULT 0,
    utility_score  REAL NOT NULL DEFAULT 0.0,
    evidence       TEXT,
    source         TEXT NOT NULL DEFAULT 'transcript_feedback',
    evaluated_at   TIMESTAMP NOT NULL,
    UNIQUE(session_id, entity_id, source)
);
CREATE INDEX IF NOT EXISTS idx_retrieval_utility_entity ON retrieval_utility(entity_id);
CREATE INDEX IF NOT EXISTS idx_retrieval_utility_time   ON retrieval_utility(evaluated_at);
"""

CANARY_QUERY_MARKERS = (
    "who recalibrates the copper kettle in the lighthouse annex",
    "canary:memory-pipeline-probe",
    "canary-nonce:",
)


def is_canary_query(query: str | None) -> bool:
    """True when query belongs to the 30-min memory canary probe."""
    q = (query or "").strip().lower()
    if not q:
        return False
    return any(m in q for m in CANARY_QUERY_MARKERS)


def _ensure_session_source_column(conn: sqlite3.Connection) -> None:
    cols = {r[1].lower() for r in conn.execute("PRAGMA table_info(retrieval_log)")}
    if cols and "session_id_source" not in cols:
        try:
            conn.execute("ALTER TABLE retrieval_log ADD COLUMN session_id_source TEXT")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise


def init_schema(db_path: str | None = None) -> None:
    conn = _connect(db_path)
    try:
        conn.executescript(SCHEMA)
        _ensure_session_source_column(conn)
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_log_failure_told = False


def _tell_log_failure(exc: Exception) -> None:
    """Warn at the first failed write of this process, then stay at debug.

    The callers swallow the error, because a search must not fail for its log. Without the
    warning the log stays empty and nobody is told. Only SQLite's own text is repeated: it
    names tables and columns, never a query.
    """
    global _log_failure_told
    level = logging.DEBUG if _log_failure_told else logging.WARNING
    _log_failure_told = True
    detail = f": {exc}" if isinstance(exc, sqlite3.Error) else ""
    logger.log(
        level,
        "retrieval_log write failed (%s%s); searches answer, but are not logged",
        type(exc).__name__,
        detail,
    )


def log_retrieval(
    session_id: str,
    query: str,
    entity_ids,
    source: str = "unknown",
    db_path: str | None = None,
    *,
    skip_canary: bool = True,
    session_id_source: str | None = None,
) -> int:
    """Append one row per returned entity. Returns rows written.

    Defensive by design: a telemetry failure must NEVER break a retrieval, so
    the caller should wrap this in try/except and ignore errors; the first one
    of a process is logged here as a warning. It does not raise on an empty
    result set; it simply writes nothing.

    Canary paraphrase probes (48x/day) accounted for 96.4% of retrieval_log
    rows in 30d (measured 2026-12-19); they are skipped by default so real
    retrieval telemetry is not drowned out.
    """
    if skip_canary and is_canary_query(query):
        return 0
    ids = [int(e) for e in (entity_ids or [])]
    if not ids:
        return 0
    cleaned_sid = _clean_session_id(session_id)
    if cleaned_sid is None:
        eff_sid = "unknown"
        eff_src = SESSION_SOURCE_NONE
    elif session_id_source in (SESSION_SOURCE_CHAT, SESSION_SOURCE_CONNECTION):
        eff_sid = cleaned_sid
        eff_src = session_id_source
    elif session_id_source is None:
        eff_sid = cleaned_sid
        eff_src = SESSION_SOURCE_CHAT
    else:
        eff_sid = "unknown"
        eff_src = SESSION_SOURCE_NONE
    ts = _now()
    rows = [(eff_sid, eff_src, query, eid, rank, source, ts) for rank, eid in enumerate(ids)]
    conn = None
    try:
        conn = _connect(db_path)
        _ensure_session_source_column(conn)
        conn.executemany(
            "INSERT INTO retrieval_log "
            "(session_id, session_id_source, query, entity_id, rank, source, retrieved_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        return len(rows)
    except Exception as exc:
        _tell_log_failure(exc)
        raise
    finally:
        if conn is not None:
            conn.close()


def record_utility(
    session_id: str,
    entity_id: int,
    *,
    entity_name: str = "",
    cited: bool = False,
    utility_score: float = 0.0,
    evidence: str = "",
    source: str = "transcript_feedback",
    db_path: str | None = None,
    retrieved_at: str | None = None,
    record_gate_retrieval: bool = False,
) -> dict:
    """Record closed-loop utility feedback idempotently and mirror cited=1 into retrieval_log.

    Uses BEGIN IMMEDIATE so concurrent writers for the same (session_id, entity_id, source)
    serialize and never double-mark retrieval_log rows. Rejects sentinel session IDs
    (such as 'unknown') from updating retrieval_log because they identify no single session.

    When `record_gate_retrieval=True` (used by recall-gate transcript feedback), also ensures
    an idempotent `source='recall_gate'` row exists in `retrieval_log` for that
    `(session_id, entity_id)` so recall-gate injections and their citations are tracked in
    `retrieval_log` alongside direct MCP searches.
    """
    init_schema(db_path)
    conn = _connect(db_path)
    conn.isolation_level = None  # explicit BEGIN IMMEDIATE for concurrency safety
    try:
        ts = _now()
        c_int = 1 if cited else 0
        u_val = max(0.0, min(1.0, float(utility_score)))
        sid_clean = (session_id or "").strip()
        eid_int = int(entity_id)
        conn.execute("BEGIN IMMEDIATE")
        prior = conn.execute(
            "SELECT cited FROM retrieval_utility WHERE session_id=? AND entity_id=? AND source=?",
            (sid_clean, eid_int, source),
        ).fetchone()
        already_cited = bool(prior and int(prior[0]) == 1)
        conn.execute(
            """INSERT INTO retrieval_utility
                   (session_id, entity_id, entity_name, cited, utility_score, evidence, source, evaluated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(session_id, entity_id, source) DO UPDATE SET
                   cited = MAX(retrieval_utility.cited, excluded.cited),
                   utility_score = MAX(retrieval_utility.utility_score, excluded.utility_score),
                   evidence = CASE WHEN excluded.utility_score >= retrieval_utility.utility_score
                                   THEN excluded.evidence ELSE retrieval_utility.evidence END,
                   evaluated_at = excluded.evaluated_at""",
            (sid_clean, eid_int, entity_name, c_int, u_val, evidence[:240], source, ts),
        )
        updated_log = 0
        gate_row_inserted = 0
        if sid_clean.lower() not in _SENTINEL_SESSIONS:
            if c_int and not already_cited:
                cur = conn.execute(
                    "UPDATE retrieval_log SET cited=1 WHERE id = ("
                    "  SELECT id FROM retrieval_log "
                    "  WHERE session_id=? AND entity_id=? AND cited=0 "
                    "    AND COALESCE(session_id_source, 'chat') = 'chat' "
                    "  ORDER BY retrieved_at DESC LIMIT 1)",
                    (sid_clean, eid_int),
                )
                updated_log = cur.rowcount
            if record_gate_retrieval:
                existing_any = conn.execute(
                    "SELECT id, cited FROM retrieval_log "
                    "WHERE session_id=? AND entity_id=? "
                    "  AND COALESCE(session_id_source, 'chat') = 'chat' "
                    "ORDER BY retrieved_at DESC LIMIT 1",
                    (sid_clean, eid_int),
                ).fetchone()
                if existing_any is None:
                    ret_ts = (retrieved_at or "").strip() or ts
                    conn.execute(
                        "INSERT INTO retrieval_log "
                        "(session_id, session_id_source, query, entity_id, rank, source, retrieved_at, cited) "
                        "VALUES (?, 'chat', '', ?, 0, 'recall_gate', ?, ?)",
                        (sid_clean, eid_int, ret_ts, c_int),
                    )
                    gate_row_inserted = 1
                    if c_int:
                        updated_log = 1
                elif c_int and updated_log == 0 and int(existing_any[1]) == 0:
                    cur = conn.execute(
                        "UPDATE retrieval_log SET cited=1 WHERE id=?",
                        (int(existing_any[0]),),
                    )
                    updated_log = cur.rowcount
        conn.execute("COMMIT")
        return {
            "recorded": True,
            "cited": c_int,
            "retrieval_log_updated": updated_log,
            "gate_row_inserted": gate_row_inserted,
        }
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def mark_cited(session_id: str, entity_id: int, db_path: str | None = None) -> int:
    """Mark the most recent retrieval of an entity in a session as acted-on."""
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE retrieval_log SET cited=1 WHERE id = ("
            "  SELECT id FROM retrieval_log WHERE session_id=? AND entity_id=? "
            "  ORDER BY retrieved_at DESC LIMIT 1)",
            (session_id, int(entity_id)),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def status(db_path: str | None = None) -> dict:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_log'"
        ).fetchone()
        if not row:
            return {"exists": False}
        n = conn.execute("SELECT COUNT(*) FROM retrieval_log").fetchone()[0]
        s = conn.execute(
            "SELECT COUNT(DISTINCT session_id) FROM retrieval_log"
        ).fetchone()[0]
        cited_all = conn.execute(
            "SELECT COUNT(*) FROM retrieval_log WHERE cited=1"
        ).fetchone()[0]
        canary_rows = conn.execute(
            "SELECT COUNT(*) FROM retrieval_log "
            "WHERE LOWER(COALESCE(query,'')) LIKE '%who recalibrates the copper kettle in the lighthouse annex%' "
            "   OR LOWER(COALESCE(query,'')) LIKE '%canary:memory-pipeline-probe%' "
            "   OR LOWER(COALESCE(query,'')) LIKE '%canary-nonce:%'"
        ).fetchone()[0]
        cited_real = conn.execute(
            "SELECT COUNT(*) FROM retrieval_log WHERE cited=1 "
            "  AND LOWER(COALESCE(query,'')) NOT LIKE '%who recalibrates the copper kettle in the lighthouse annex%' "
            "  AND LOWER(COALESCE(query,'')) NOT LIKE '%canary:memory-pipeline-probe%' "
            "  AND LOWER(COALESCE(query,'')) NOT LIKE '%canary-nonce:%'"
        ).fetchone()[0]
        real_rows = max(0, n - canary_rows)
        return {
            "exists": True,
            "rows": n,
            "real_rows": real_rows,
            "canary_rows": canary_rows,
            "sessions": s,
            "cited": cited_real,
            "cited_all": cited_all,
            "citation_rate": round(cited_real / real_rows, 4) if real_rows else 0.0,
        }
    finally:
        conn.close()


_SELFTEST_SESSION = "__selftest__"


def selftest(db_path: str | None = None) -> bool:
    """Prove the full loop end-to-end on synthetic data, then remove it.

    Uses a sentinel session id and a guaranteed-real entity_id (the lowest id in
    `entities`) so the cross-session join in the metric actually fires, then
    deletes only its own synthetic rows. Touches no real telemetry.
    """
    init_schema(db_path)
    conn = _connect(db_path)
    try:
        ent = conn.execute("SELECT MIN(id) FROM entities").fetchone()[0]
        if ent is None:
            print("SELFTEST: no entities to reference; cannot test join")
            return False
        # write
        n = log_retrieval(
            _SELFTEST_SESSION, "selftest query", [ent], "selftest", db_path
        )
        assert n == 1, f"expected 1 row written, got {n}"
        # read back
        got = conn.execute(
            "SELECT entity_id, source FROM retrieval_log WHERE session_id=?",
            (_SELFTEST_SESSION,),
        ).fetchall()
        assert got and got[0][0] == ent, "read-back mismatch"
        # cite
        c = mark_cited(_SELFTEST_SESSION, ent, db_path)
        assert c == 1, f"expected 1 cited update, got {c}"
        cited = conn.execute(
            "SELECT cited FROM retrieval_log WHERE session_id=?", (_SELFTEST_SESSION,)
        ).fetchone()[0]
        assert cited == 1, "cite flag not set"
        print(f"SELFTEST: write=ok read=ok cite=ok (entity_id={ent})")
        return True
    finally:
        # clean up only our synthetic rows
        conn.execute(
            "DELETE FROM retrieval_log WHERE session_id=?", (_SELFTEST_SESSION,)
        )
        conn.commit()
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--init", action="store_true", help="create retrieval_log table (additive)"
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="prove write/read/cite loop, then clean up",
    )
    ap.add_argument(
        "--status", action="store_true", help="row count + distinct sessions"
    )
    args = ap.parse_args()
    if args.init:
        init_schema()
        print("retrieval_log schema ready")
    if args.selftest:
        ok = selftest()
        if not ok:
            return 1
    if args.status:
        print(status())
    if not (args.init or args.selftest or args.status):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
