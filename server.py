#!/usr/bin/env python3
"""
Enhanced Memory MCP Server with Git-like Version Control
Combines existing compression/tiering with version control features

ARCHITECTURE: Uses memory-db Unix socket service for core operations
- create_entities, search_nodes, get_memory_status: Delegated to memory-db
- Versioning, branching, conflicts: Local advanced features
- Concurrent access: Enabled via memory-db central coordinator
"""

import asyncio
import difflib
import hashlib
import inspect
import json
import logging
import logging.handlers
import os
import payload_codec
import platform
import sqlite3

# TPU Importance Scoring - Add to Python path with platform detection
import sys
import zlib
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Optional

# FastMCP implementation
from fastmcp import FastMCP

# Memory-DB client for concurrent access
from memory_client import MemoryClient

# Code Execution imports
from sandbox.executor import CodeExecutor, create_api_context
from sandbox.security import comprehensive_safety_check, sanitize_output


def _get_storage_base() -> Path:
    """Resolve the surrounding agentic-system checkout.

    Only used to put the optional hooks directory (tpu_importance) on
    sys.path. AGENTIC_SYSTEM_PATH wins when set; otherwise resolve relative
    to this file, following symlinks, so the node runtime dirs that are
    symlinked into the git clone resolve to the clone. Replaced a
    platform-specific path table on 2026-08-25 (same behaviour as the
    standalone release).
    """
    env_base = os.environ.get("AGENTIC_SYSTEM_PATH")
    if env_base:
        return Path(os.path.expandvars(os.path.expanduser(env_base)))
    return Path(__file__).resolve().parent.parent.parent


_STORAGE_BASE = _get_storage_base()
_HOOKS_PATH = _STORAGE_BASE / "scripts" / "hooks"
if str(_HOOKS_PATH) not in sys.path:
    sys.path.insert(0, str(_HOOKS_PATH))

try:
    from tpu_importance import is_tpu_available, score_importance

    TPU_SCORING_AVAILABLE = True
except ImportError:
    TPU_SCORING_AVAILABLE = False

    def score_importance(
        text: str, context: str = "memory", source: str = "direct"
    ) -> float:
        """Fallback heuristic scoring when TPU module unavailable."""
        score = 0.3
        text_lower = text.lower()
        high_kw = ["error", "critical", "security", "bug", "important", "urgent"]
        for kw in high_kw:
            if kw in text_lower:
                score += 0.15
        return min(1.0, score)

    def is_tpu_available() -> bool:
        return False


# Set up logging - CRITICAL: Must use stderr for MCP compatibility
# MCP protocol requires stdout is reserved for JSON-RPC messages only
import sys
from pathlib import Path as _LogPath

# MCP servers MUST NOT output to stderr - Claude Code interprets it as errors
# Force-redirect ALL logging to file (basicConfig doesn't work if already configured)
_log_file = _LogPath("/tmp") / "enhanced-memory-mcp.log"
_file_handler = logging.handlers.RotatingFileHandler(
    str(_log_file), mode="a", maxBytes=50 * 1024 * 1024, backupCount=2
)
_file_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)

# Remove ALL existing handlers from root logger and add file handler only
logging.root.handlers.clear()
logging.root.addHandler(_file_handler)
logging.root.setLevel(logging.INFO)

# WARNING and above ALSO go to stderr, unless MEMORY_LOG_STDERR=0.
#
# Routine INFO stays in the file, because MCP clients treat stderr chatter as
# errors. But warnings here are not chatter: a skipped tool group, a missing
# dependency, or the database split-brain banner are exactly what an operator
# has to see, and routing them only to a rotating file under /tmp meant nobody
# ever did. The AGI Phase 1 group failed to register on every startup and the
# sole record was a line in that file.
#
# If this is noisy in your client, the noise is the signal: a healthy install
# skips nothing. Set MEMORY_LOG_STDERR=0 to silence it anyway.
if os.environ.get("MEMORY_LOG_STDERR", "1") != "0":
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setLevel(logging.WARNING)
    _stderr_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logging.root.addHandler(_stderr_handler)

logger = logging.getLogger("enhanced-memory-git")


# Resolution order lives in memory_paths so the code-execution API and anything
# else that opens the database directly cannot drift from what the server uses.
from hub_shared_names import hub_shared_matches, shared_dir
from memory_paths import get_memory_paths as _get_memory_paths, open_db

# Configuration
MEMORY_DIR, DB_PATH = _get_memory_paths()

# NOTE: MEMORY_DIR is deliberately NOT created here. This used to run at module
# scope, so merely importing this module created the configured memory directory
# -- which meant any test, tooling or introspection that did `import server`
# reached into the operator's real memory location as a side effect of the
# import. exist_ok made it silent. Directory creation now happens in
# init_database(), which the __main__ block calls before anything touches the
# database. Importing this module must have no filesystem effect.

# Initialize FastMCP app
app = FastMCP("enhanced-memory")

# Initialize memory-db client for concurrent access
memory_client = MemoryClient(
    os.environ.get("MEMORY_DB_SOCKET_PATH", "/tmp/memory-db.sock")
)

# Exceptions that mean "the memory-db socket is not there / not accepting", as
# opposed to the daemon answering with an application-level error.
_UNREACHABLE_ERRORS = (
    FileNotFoundError,
    ConnectionRefusedError,
    ConnectionResetError,
    PermissionError,
    TimeoutError,
    asyncio.TimeoutError,
    OSError,
)


def _daemon_failure(error: str, *, unreachable: bool, **echo: Any) -> dict[str, Any]:
    """Build the response for a memory-db call that did not succeed.

    This envelope carries NO data-shaped keys on purpose: no counts, no empty
    result lists, no zeroed totals. A dead daemon and an empty memory system
    are different facts, and a caller must not be able to render one as the
    other. `echo` carries back only the request parameters (e.g. the query),
    never a fabricated result.

    Keys:
        error:  what went wrong.
        daemon: 'UNREACHABLE (<socket>)' when the socket could not be reached,
                'ERROR (<socket>)' when the daemon replied with a failure.
        status: always 'failed', so a truthiness check is not required.
    """
    state = "UNREACHABLE" if unreachable else "ERROR"
    return {
        "status": "failed",
        "error": error,
        "daemon": f"{state} ({memory_client.socket_path})",
        **echo,
    }


def _check_db_path_agreement() -> None:
    """Warn loudly when the server and the daemon resolve DIFFERENT databases.

    Setting ENHANCED_MEMORY_DB_PATH (or MEMORY_DB_PATH / ENHANCED_MEMORY_DIR)
    on the server alone does not move the daemon. The server then creates and
    reports an empty database at the new path while every front-door tool keeps
    serving the daemon's database. Both halves look healthy, and the operator
    concludes the memories are gone.

    The daemon is authoritative: create_entities, search_nodes and
    get_memory_status all go through the socket. This check is advisory and
    never blocks startup.
    """

    async def _probe() -> dict:
        return await asyncio.wait_for(memory_client.get_memory_status(), timeout=5.0)

    try:
        status = asyncio.run(_probe())
    except Exception as e:
        logger.warning(
            "DB-path agreement UNCHECKED: memory-db daemon not reachable at %s (%s: %s). "
            "Server would use %s; the tools will fail until the daemon is running.",
            memory_client.socket_path,
            type(e).__name__,
            e,
            DB_PATH,
        )
        return

    daemon_db = status.get("database_path")
    if not daemon_db:
        logger.warning(
            "DB-path agreement UNCHECKED: daemon at %s did not report a "
            "database_path (keys: %s).",
            memory_client.socket_path,
            sorted(status),
        )
        return

    if Path(daemon_db).resolve() != DB_PATH.resolve():
        logger.warning(
            "\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
            "!!  DATABASE SPLIT-BRAIN: server and daemon disagree          !!\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
            "  server resolved : %s\n"
            "  daemon serves   : %s   <-- the tools read and write HERE\n"
            "  socket          : %s\n"
            "\n"
            "  The server's path is NOT the one your memories live in. Point\n"
            "  the daemon at the same database (set ENHANCED_MEMORY_DB_PATH in\n"
            "  the daemon's environment and restart it), or unset the override\n"
            "  on the server. Until then the server-side path is a decoy: it\n"
            "  will be created empty and stay empty.\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
            DB_PATH,
            daemon_db,
            memory_client.socket_path,
        )
    else:
        logger.info("DB-path agreement OK: server and daemon both use %s", DB_PATH)


def init_database():
    """Initialize SQLite database with all tables including Git features"""
    # Created here rather than at import time; see the note beside MEMORY_DIR.
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with open_db(DB_PATH, timeout=30) as conn:
        _create_tables(conn)


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    except sqlite3.OperationalError as e:
        logger.warning("SQLite tuning skipped for %s: %s", DB_PATH, e)
    cursor = conn.cursor()

    # Original entities table with compression
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working',
            compressed_data BLOB,
            original_size INTEGER,
            compressed_size INTEGER,
            compression_ratio REAL,
            checksum TEXT,
            access_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            current_version INTEGER DEFAULT 1,
            current_branch TEXT DEFAULT 'main',
            trust_rank INTEGER NOT NULL DEFAULT 2
        )
    """)

    # Observations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER,
            content TEXT NOT NULL,
            compressed BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (entity_id) REFERENCES entities (id)
        )
    """)

    # Relations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            from_entity_id INTEGER,
            to_entity_id INTEGER,
            relation_type TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (from_entity_id) REFERENCES entities (id),
            FOREIGN KEY (to_entity_id) REFERENCES entities (id)
        )
    """)

    # NEW: Memory versions table for Git-like history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            version_number INTEGER NOT NULL,
            compressed_data BLOB NOT NULL,
            diff_from_previous TEXT,
            commit_message TEXT,
            author TEXT DEFAULT 'system',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_current BOOLEAN DEFAULT 0,
            branch_name TEXT DEFAULT 'main',
            parent_version_id INTEGER,
            FOREIGN KEY (entity_id) REFERENCES entities (id),
            FOREIGN KEY (parent_version_id) REFERENCES memory_versions (id),
            UNIQUE(entity_id, version_number, branch_name)
        )
    """)

    # NEW: Memory branches table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_branches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            branch_name TEXT NOT NULL,
            base_version_id INTEGER,
            is_active BOOLEAN DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            created_by TEXT DEFAULT 'system',
            description TEXT,
            FOREIGN KEY (entity_id) REFERENCES entities (id),
            FOREIGN KEY (base_version_id) REFERENCES memory_versions (id),
            UNIQUE(entity_id, branch_name)
        )
    """)

    # NEW: Conflict detection table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_conflicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity1_id INTEGER NOT NULL,
            entity2_id INTEGER NOT NULL,
            conflict_type TEXT NOT NULL,
            similarity_score REAL,
            detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            resolved BOOLEAN DEFAULT 0,
            resolution_notes TEXT,
            FOREIGN KEY (entity1_id) REFERENCES entities (id),
            FOREIGN KEY (entity2_id) REFERENCES entities (id)
        )
    """)

    # NEW: Implementation plans table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS implementation_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT,
            steps JSON NOT NULL,
            status TEXT DEFAULT 'draft',
            progress JSON,
            entity_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (entity_id) REFERENCES entities (id)
        )
    """)

    # NEW: Project handbooks table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS project_handbooks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_name TEXT UNIQUE NOT NULL,
            overview TEXT,
            architecture JSON,
            conventions JSON,
            setup_instructions TEXT,
            entity_id INTEGER,
            version INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (entity_id) REFERENCES entities (id)
        )
    """)

    # Create all indexes
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name)")
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_entities_accessed ON entities(last_accessed)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_versions_entity ON memory_versions(entity_id)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_versions_branch ON memory_versions(branch_name)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_versions_current ON memory_versions(is_current)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_conflicts_unresolved ON memory_conflicts(resolved)"
    )

    try:
        import write_gate

        write_gate.ensure_tables(cursor)
        write_gate.ensure_trust_column(cursor)
    except Exception as _wg_exc:
        logger.warning("write_gate schema init skipped: %s", _wg_exc)

    conn.commit()


def compress_data(data: Any) -> tuple[bytes, int, int, float]:
    """Compress data as JSON + zlib (rules/security.md: JSON only for new data)."""
    serialized = json.dumps(data, default=str).encode("utf-8")
    original_size = len(serialized)
    compressed = payload_codec.encode_payload(data)
    compressed_size = len(compressed)
    compression_ratio = compressed_size / original_size if original_size > 0 else 1.0
    return compressed, original_size, compressed_size, compression_ratio


def decompress_data(compressed: bytes) -> Any:
    """Decode any historical encoding of entities/memory_versions.compressed_data.

    Legacy zlib+pickle rows go through payload_codec's no-globals unpickler
    until migrations/reencode_legacy_pickle.py has been applied; with
    ENHANCED_MEMORY_LEGACY_PICKLE=0 such a row raises LegacyPickleError.
    """
    return payload_codec.decode_payload(compressed)


def calculate_checksum(data: bytes) -> str:
    """Calculate SHA256 checksum for data integrity"""
    return hashlib.sha256(data).hexdigest()


def classify_tier(entity_type: str, name: str) -> str:
    """Classify entity into memory tier"""
    if entity_type in ["system_role", "core_system"] or "orchestrator" in name.lower():
        return "core"
    elif entity_type in ["project", "session"] or "current" in name.lower():
        return "working"
    elif "archive" in name.lower() or "historical" in entity_type.lower():
        return "archive"
    else:
        return "reference"


def create_version(
    entity_id: int,
    data: Any,
    message: str = None,
    author: str = "system",
    conn: Optional[sqlite3.Connection] = None,
) -> int:
    """Create a new version when entity is updated.

    With `conn` the version is part of the caller's transaction, and the caller
    commits. A caller that has already written must pass its connection: a second
    one waits for the caller's own lock and then fails with "database is locked".
    """
    if conn is None:
        with open_db(DB_PATH) as own:
            version_id = create_version(entity_id, data, message, author, own)
            own.commit()
            return version_id

    cursor = conn.cursor()

    # Get current branch
    cursor.execute("SELECT current_branch FROM entities WHERE id = ?", (entity_id,))
    branch = cursor.fetchone()[0] or "main"

    # Get current version number
    cursor.execute(
        """
        SELECT MAX(version_number) FROM memory_versions
        WHERE entity_id = ? AND branch_name = ?
    """,
        (entity_id, branch),
    )

    current_version = cursor.fetchone()[0]
    new_version = (current_version or 0) + 1

    # Compress data
    compressed, _, _, _ = compress_data(data)

    # Calculate diff if there's a previous version
    diff_text = None
    if current_version:
        cursor.execute(
            """
            SELECT compressed_data FROM memory_versions
            WHERE entity_id = ? AND version_number = ? AND branch_name = ?
        """,
            (entity_id, current_version, branch),
        )

        prev_data = cursor.fetchone()
        if prev_data:
            try:
                prev_decompressed = decompress_data(prev_data[0])
                old_str = json.dumps(prev_decompressed, indent=2, default=str)
                new_str = json.dumps(data, indent=2, default=str)
                diff = difflib.unified_diff(
                    old_str.splitlines(keepends=True),
                    new_str.splitlines(keepends=True),
                    fromfile="previous",
                    tofile="current",
                )
                diff_text = "".join(diff)
            except Exception as exc:  # a bad old version must not block the write
                diff_text = f"(diff unavailable: {exc})"

    # Mark all previous versions as not current
    cursor.execute(
        """
        UPDATE memory_versions SET is_current = 0
        WHERE entity_id = ? AND branch_name = ?
    """,
        (entity_id, branch),
    )

    # Insert new version
    cursor.execute(
        """
        INSERT INTO memory_versions
        (entity_id, version_number, compressed_data, diff_from_previous,
         commit_message, author, is_current, branch_name)
        VALUES (?, ?, ?, ?, ?, ?, 1, ?)
    """,
        (entity_id, new_version, compressed, diff_text, message, author, branch),
    )

    # Update entity's current version
    cursor.execute(
        """
        UPDATE entities SET current_version = ? WHERE id = ?
    """,
        (new_version, entity_id),
    )

    return cursor.lastrowid


def trust_refusal(
    conn: sqlite3.Connection, entity_id: int, writer_rank: int
) -> Optional[str]:
    """Why the opt-in trust lock refuses this write to an entry, or None.

    `writer_rank` never comes from the entry `entity_id` itself: with the rank of its own
    type, every caller could change it. A caller who has no origin is TRUST_TOOL.

    Runs in the caller's transaction. A refusal is counted and committed, as the
    daemon does for its own writes; the caller then writes nothing more.
    """
    import write_gate

    cursor = conn.cursor()
    write_gate.ensure_tables(cursor)
    try:
        write_gate.enforce_write_rank_update(cursor, entity_id, writer_rank)
    except write_gate.SourceTrustError as trust_err:
        write_gate.bump(cursor, "trust_lock_blocks")
        conn.commit()
        return str(trust_err)
    return None


def replace_content(
    conn: sqlite3.Connection,
    entity_id: int,
    content: dict[str, Any],
    message: Optional[str],
    revert: Optional[dict[str, Any]] = None,
) -> int:
    """Make `content` what search shows for an entry, and record it as a new version.

    Runs in the caller's transaction, after `trust_refusal`. `revert` is kept in the
    version only (see `revert_entity`). Returns the id of the version.
    """
    compressed, original_size, compressed_size, ratio = compress_data(content)
    cursor = conn.cursor()
    # The checksum belongs to the payload: the daemon compares it to see whether a
    # later write changes the entry, and records a version only if it does.
    cursor.execute(
        """
        UPDATE entities SET
            entity_type = ?, compressed_data = ?, original_size = ?,
            compressed_size = ?, compression_ratio = ?, checksum = ?,
            last_accessed = CURRENT_TIMESTAMP
        WHERE id = ?
    """,
        (
            content["type"],
            compressed,
            original_size,
            compressed_size,
            ratio,
            calculate_checksum(compressed),
            entity_id,
        ),
    )
    # The fingerprint and the vector were made from the former content. The write gate
    # and the vector sweeper make them again.
    cursor.execute("DELETE FROM entity_fingerprint WHERE entity_id = ?", (entity_id,))
    columns = {row[1] for row in cursor.execute("PRAGMA table_info(entities)")}
    if "vector_indexed_at" in columns:
        cursor.execute(
            "UPDATE entities SET vector_indexed_at = NULL WHERE id = ?", (entity_id,)
        )
    recorded = {**content, "revert": revert} if revert else content
    return create_version(entity_id, recorded, message, conn=conn)


def entry_content(data: Any, name: str, entity_type: str) -> dict[str, Any]:
    """A stored payload in the form that the daemon writes: name, type, observations."""
    observations = payload_codec.payload_texts(data)
    if not isinstance(data, dict):
        data = {}
    form = {
        "name": name,
        "type": data.get("type") or entity_type,
        "observations": observations,
    }
    return {**form, **{key: value for key, value in data.items() if key not in form}}


# In the row of a context line, `observations.compressed` names the texts that the line
# was made from. No program used that column before 2027-01-01, so an older one ignores it.
# The texts are named by a hash: a copy would stay behind when a secret is taken out of them.


def _text_keys(texts: Any) -> list[str]:
    return [hashlib.sha256(str(text).strip().encode()).hexdigest() for text in texts]


def _has_key_column(cursor: sqlite3.Cursor) -> bool:
    """A table that another program made can be without the column."""
    return "compressed" in {row[1] for row in cursor.execute("PRAGMA table_info(observations)")}


def _add_context_line(
    cursor: sqlite3.Cursor,
    entity_id: int,
    line: str,
    made_from: list[str],
    created_at: Optional[str] = None,
) -> None:
    cursor.execute(
        "INSERT INTO observations (entity_id, content, created_at) "
        "VALUES (?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
        (entity_id, line, created_at),
    )
    row_id = cursor.lastrowid
    if _has_key_column(cursor):
        cursor.execute(
            "UPDATE observations SET compressed = ? WHERE id = ?",
            (payload_codec.encode_payload({"made_from": made_from}), row_id),
        )


def _made_from(stored: Any) -> Optional[list[str]]:
    """The keys of the texts that a context line was made from, or None: it names none."""
    try:
        keys = payload_codec.decode_payload(stored)["made_from"] if stored else None
    except Exception as exc:
        logger.warning("a context line does not say what it was made from: %s", exc)
        return None
    return keys if isinstance(keys, list) else None


def revert_entity(
    entity_name: str, version: int, db_path: Any = None, any_branch: bool = False
) -> dict[str, Any]:
    """Give an entry the content of one of its versions again, as a new version.

    One transaction: a failure changes nothing. The payload (what search shows) and the
    observation rows (what the text index, the vectors and the other recall tools read)
    go back together. A text that a later write brought leaves the rows, and with it the
    "[Context: ...]" line that the enrichment made from it. The new version lists what
    left, so a further revert brings it back. A text that no recorded write brought (it
    is older than the history) stays.

    A context line stays as long as the entry holds all the texts that it was made from, in
    its rows or in its payload alone (ENHANCED_MEMORY_NEAR_DUP_POLICY=skip). A line from
    before 2027-01-01 does not name its texts. It goes with the text that stands before it.

    Every text is cleaned as in a new write, because a version and a row can hold a secret
    from before the daemon cleaned its texts. A version that cannot be read stops only the
    revert to itself; the answer to another one names it (`unreadable_versions`), and a
    text that only it brought stays in the rows.

    The version is one of the entry's own branch. With `any_branch`, another branch will
    do when that one has no such version (see api.versioning.revert).
    """
    import write_gate
    from memory_sanitization import clean_observations, strip_injected_memory
    from secret_scrubber import scrub_entity, secret_action

    # Only a secret in the target version is a reason to refuse ("block").
    action = "off" if secret_action() == "off" else "redact"

    @cache  # the versions of an entry repeat its texts
    def cleaned(text: str) -> str:
        entry, _ = scrub_entity({"text": strip_injected_memory(text)}, action=action)
        return entry["text"]

    def read(blob: bytes) -> Any:
        """A version: its content, what it moved if it is a revert, its texts. Or the error."""
        try:
            data = decompress_data(blob)
        except Exception as exc:
            return exc
        record = (data.pop("revert", None) if isinstance(data, dict) else None) or {}
        step = {
            key: [cleaned(text) for text in record.get(key, [])]
            for key in ("removed", "restored")
        }
        step["lines"] = [(cleaned(line), keys) for line, keys in record.get("lines", [])]
        texts = [
            cleaned(text)
            for text in entry_content(data, entity_name, "")["observations"]
            if isinstance(text, str)
        ]
        return data, step, texts

    with open_db(db_path or DB_PATH) as conn:
        cursor = conn.cursor()
        # Cleaning a long history can take seconds, and the write lock stops every other
        # writer. So do it before the lock: `cleaned` keeps what it did for the read below.
        for (blob,) in cursor.execute(
            "SELECT compressed_data FROM memory_versions "
            "WHERE entity_id = (SELECT id FROM entities WHERE name = ?)",
            (entity_name,),
        ).fetchall():
            read(blob)
        cursor.execute("BEGIN IMMEDIATE")
        entity = cursor.execute(
            "SELECT id, entity_type, current_branch FROM entities WHERE name = ?",
            (entity_name,),
        ).fetchone()
        if not entity:
            return {"error": "Entity not found"}
        entity_id, entity_type, branch = entity[0], entity[1], entity[2] or "main"

        # All branches share the rows, so the history of the rows is the order of the ids.
        history = cursor.execute(
            """
            SELECT id, version_number, branch_name, compressed_data FROM memory_versions
            WHERE entity_id = ? ORDER BY id
        """,
            (entity_id,),
        ).fetchall()
        same_number = {row[2]: row[0] for row in history if row[1] == version}
        target_id = same_number.get(branch)
        if target_id is None and any_branch and same_number:
            target_id = max(same_number.values())
        if target_id is None:
            return {"error": f"Version {version} not found"}
        refusal = trust_refusal(conn, entity_id, write_gate.TRUST_TOOL)
        if refusal:
            return {"error": refusal}

        known: set[str] = set()  # texts that the entry had at the target version
        written: set[str] = set()  # texts that a recorded write brought
        listed: set[str] = set()  # all texts of the snapshots so far
        taken: list[str] = []  # texts that a revert after the target took away
        taken_lines: list[tuple[str, list[str]]] = []  # and context lines that name theirs
        unreadable: list[int] = []
        for version_id, number, _, blob in history:
            found = read(blob)
            if isinstance(found, Exception):
                if version_id == target_id:
                    return {"error": f"Version {version} cannot be read: {found}"}
                unreadable.append(number)
                continue
            data, step, texts = found
            # Without a name it is a snapshot of commit(), which lists all rows of the
            # entry, also those that no recorded write brought. A revert to it, and a write
            # after that, repeat such a text with a name. They did not bring it.
            if isinstance(data, dict) and "name" in data:
                written.update(set(texts) - listed)
            else:
                listed.update(texts)
            if version_id <= target_id:
                known.update(texts, step["restored"])
                known.difference_update(step["removed"])
            else:
                taken += step["removed"]
                taken_lines += step["lines"]
            if version_id == target_id:
                target, target_texts = data, texts

        content = entry_content(target, entity_name, entity_type)
        content["observations"] = clean_observations(content["observations"])
        content, secrets = scrub_entity(content)
        if content is None:
            return {"error": f"Version {version} holds a secret, blocked by secret_scrubber"}

        def positions(texts: list[str], wanted: Callable[[str], bool]) -> list[int]:
            """Where the wanted texts are, each with the context lines made from it."""
            found, take = [], False
            for position, text in enumerate(texts):
                if text in written or not text.startswith("[Context:"):
                    take = wanted(text)
                if take:
                    found.append(position)
            return found

        rows = cursor.execute(
            "SELECT id, content FROM observations "
            "WHERE entity_id = ? AND typeof(content) = 'text' ORDER BY id",
            (entity_id,),
        ).fetchall()
        named = {}  # id of a context line: the keys of the texts that it was made from
        if _has_key_column(cursor):
            for row_id, stored in cursor.execute(
                "SELECT id, compressed FROM observations "
                "WHERE entity_id = ? AND compressed IS NOT NULL",
                (entity_id,),
            ):
                keys = _made_from(stored)
                if keys is not None:
                    named[row_id] = keys
        lines = [(row_id, old, cleaned(old)) for row_id, old in rows if row_id in named]
        rows = [(row_id, old) for row_id, old in rows if row_id not in named]
        contents = [cleaned(text) for _, text in rows]
        leaving = positions(
            contents, lambda text: not text or (text in written and text not in known)
        )
        removed = [contents[position] for position in leaving]
        staying = {contents[p] for p in set(range(len(rows))).difference(leaving)}
        former = taken + target_texts
        returning = [former[p] for p in positions(former, lambda text: text in known)]
        held = set(_text_keys([*staying, *returning, *target_texts]))
        lines_leaving = [
            (row_id, line)
            for row_id, _, line in lines
            # A snapshot of commit() lists the lines too, so it is such a text itself.
            if line not in target_texts and not held.issuperset(named[row_id])
        ]
        gone = {row_id for row_id, _ in lines_leaving}
        staying.update(line for row_id, _, line in lines if row_id not in gone)
        restored = [t for t in dict.fromkeys(returning) if t and t not in staying]
        lines_restored = {
            line: keys
            for line, keys in taken_lines
            if held.issuperset(keys) and line not in staying and line not in restored
        }
        cursor.executemany(
            "DELETE FROM observations WHERE id = ?",
            [(rows[position][0],) for position in leaving] + [(row_id,) for row_id in gone],
        )
        # A row from before the cleaning keeps its place: its context lines follow it.
        cursor.executemany(
            "UPDATE observations SET content = ? WHERE id = ?",
            [
                (text, row_id)
                for (row_id, old), text in zip(rows, contents)
                if text != old.strip()
            ]
            + [(line, row_id) for row_id, old, line in lines if line != old.strip()],
        )
        cursor.executemany(
            "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
            [(entity_id, text) for text in restored],
        )
        for line, keys in lines_restored.items():
            _add_context_line(cursor, entity_id, line, keys)
        new_id = replace_content(
            conn,
            entity_id,
            content,
            f"Reverted to version {version}",
            {
                "to": version,
                "removed": removed,
                "restored": restored,
                "lines": [[line, named[row_id]] for row_id, line in lines_leaving],
            },
        )
        new_version = cursor.execute(
            "SELECT version_number FROM memory_versions WHERE id = ?", (new_id,)
        ).fetchone()[0]
        notes = {
            "unreadable_versions": unreadable,
            "secrets_redacted": sorted({secret["pattern"] for secret in secrets}),
            "hidden": write_gate.hidden_reason(cursor, entity_id),
        }
        conn.commit()

    return {
        "success": True,
        "entity": entity_name,
        "reverted_to": version,
        "new_version": new_version,
        "branch": branch,
        "message": f"Successfully reverted to version {version}",
        **{key: note for key, note in notes.items() if note},
    }


# ORIGINAL TOOLS WITH VERSION CONTROL ADDED


def _http_run_kwargs(env) -> dict[str, Any]:
    """Keyword arguments for `app.run()` in HTTP modes, from the environment.

    MCP_TRANSPORT: "sse" -> SSE; "streamable-http" or "http" -> streamable HTTP,
    stateless unless MCP_STATELESS_HTTP is 0/false/no/off. Always bound to
    MCP_HOST (default 127.0.0.1) and MCP_PORT (default 9106). Confirmed against
    fastmcp 2.14.1: FastMCP.run(transport, show_banner, **kw) forwards host, port
    and stateless_http to run_http_async; SSE has no stateless mode.
    """
    mode = env.get("MCP_TRANSPORT", "stdio").lower()
    host = env.get("MCP_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"MCP_HOST must be loopback, got {host!r}")
    kwargs: dict[str, Any] = {
        "transport": "sse" if mode == "sse" else "streamable-http",
        "host": host,
        "port": int(env.get("MCP_PORT", "9106")),
    }
    if kwargs["transport"] == "streamable-http":
        kwargs["stateless_http"] = env.get("MCP_STATELESS_HTTP", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
    return kwargs


def _http_guard_middleware(env, host: str, port: int) -> list[Any]:
    """Build loopback DNS-rebinding & browser CSRF ASGI middleware for HTTP transports."""
    allow_browser = env.get("MCP_ALLOW_BROWSER_ORIGINS", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    from mcp_hygiene import build_loopback_http_middleware

    return build_loopback_http_middleware(
        expected_port=port,
        allow_browser_origins=allow_browser,
    )


_POST_WRITE_TASKS: set = set()

# Entity types stored without a model-written [Context: ...] line. The memory check
# (ops/memory_canary.py) writes one probe every 30 minutes; enriching it loaded the
# 11 GB enrichment model, which pushed the embedding model off a shared GPU, and the
# check's own next step then timed out (ai-lab, 2026-12-22).
_NOT_ENRICHED_TYPES = frozenset({"canary_probe"})


async def _post_write_work(
    entities: list[dict[str, Any]], new_ids: list[int]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Vector indexing, then contextual enrichment, then a re-index so the
    vector sees the [Context: ...] observation.

    Indexing goes FIRST: enrichment waits on a model for up to
    ENRICHMENT_OLLAMA_TIMEOUT_S per entity, and with enrichment first a new
    memory stayed invisible to dense recall for that whole wait (measured
    2026-11-12 on a staging stack: no vector point 60s after the write).
    Never raises: failures are reported in the returned stats and the sweeper
    retries indexing."""

    async def _index() -> dict[str, Any]:
        try:
            from vector_write_indexer import index_entities as _vwi_index

            if new_ids:
                return await asyncio.to_thread(_vwi_index, new_ids)
            return {}
        except Exception as exc:
            return {"indexed": 0, "error": str(exc)}

    vector_stats = await _index()
    to_enrich = [e for e in entities if e.get("entityType") not in _NOT_ENRICHED_TYPES]
    if entities and not to_enrich:
        return {"enriched": 0, "failed": 0, "skipped": len(entities)}, vector_stats
    try:
        enrichment_stats = await _enrich_new_entities(to_enrich)
    except Exception as exc:
        logger.error(f"background enrichment failed: {exc}")
        enrichment_stats = {"enriched": 0, "failed": len(entities), "error": str(exc)}
    if enrichment_stats.get("enriched"):
        reindexed = await _index()
        if reindexed.get("error") and not vector_stats.get("error"):
            vector_stats["reindex_error"] = reindexed["error"]
        elif reindexed.get("indexed"):
            vector_stats = {**reindexed, "reindexed_after_enrichment": True}
    return enrichment_stats, vector_stats


def _spawn_post_write(
    entities: list[dict[str, Any]], new_ids: list[int]
) -> "asyncio.Task":
    """Start _post_write_work as a task that outlives the request; a strong
    reference is held until it finishes so it cannot be garbage collected."""
    task = asyncio.ensure_future(_post_write_work(entities, new_ids))
    _POST_WRITE_TASKS.add(task)
    task.add_done_callback(_POST_WRITE_TASKS.discard)
    return task


@app.tool()
async def create_entities(
    entities: list[dict[str, Any]], origin: str | dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Create entities with compression, storage, automatic versioning, and contextual enrichment.

    Writes go through the memory-db socket service (safe under concurrent callers).
    Each entity gets one "[Context: ...]" observation prepended: generated by the local
    ollama model (ENRICHMENT_OLLAMA_MODEL) when the daemon answers, else a fixed template.
    The entity is stored first; enrichment and vector indexing run in the background and
    the call waits at most MEMORY_WRITE_ENRICH_WAIT_S (default 1.0). When they finish in
    time, `contextual_enrichment.backend` ("ollama" | "template") and `using_llm` report
    which ran; otherwise `contextual_enrichment` and `vector_indexing` are
    {"status": "scheduled", "background": true}. Names must be unique; an existing name creates a new
    version rather than a duplicate.

    A new entity of an auto-generated type (default prefix `reasoning_lesson`) that is a
    near-duplicate of a live same-type entity is not stored: it is reported under
    `absorbed` (which entity took it) and the existing entity's reinforcement count rises.

    Args:
        entities: List of entity objects with name, entityType, and observations
        origin: Who is writing: an agent/hook name, or {"agent", "session", "channel"}.
            Caller-supplied provenance (not cryptographic auth); omitted writes are
            recorded as agent "unknown" and counted in get_memory_status. Ignored for
            write enforcement by default (used as advisory fallback only when opt-in
            ENHANCED_MEMORY_TRUST_LOCK=1 is enabled).

    Returns:
        Results with compression statistics and entity details. `shown_again` in a result:
        the entry was hidden, and its new text lets every search find it again; says why
        it was hidden. `hidden`: stored, but search_nodes does not show it; says why.
    """
    try:
        # Delegate to memory-db service for concurrent access. Origin rides on
        # each entity copy (memory_client forwards entities verbatim, so no
        # client change is needed; an old service ignores the extra key).
        wire_entities = entities
        if origin is not None:
            wire_entities = [
                {**e, "origin": e.get("origin", origin)} if isinstance(e, dict) else e
                for e in entities
            ]
        response = await memory_client.create_entities(wire_entities)

        if response.get("success"):
            # Store first, enrich afterwards: the write has landed. Enrichment
            # (LLM, up to ENRICHMENT_OLLAMA_TIMEOUT_S per entity) and vector
            # indexing run in a background task; the caller waits at most
            # MEMORY_WRITE_ENRICH_WAIT_S for them, so a slow or absent model
            # host cannot hold up the write. The sweeper self-heals anything
            # the task does not finish (vector_write_indexer.start_sweeper).
            new_ids = [
                r.get("id")
                for r in response.get("results", [])
                if isinstance(r, dict) and r.get("id") is not None
            ]
            stored_names = {
                r.get("name") for r in response.get("results", []) if isinstance(r, dict)
            }
            # Absorbed/blocked entities were not stored: enrichment, indexing and tier
            # scoring have nothing to act on for them. Scrub stored copies before
            # enrichment/Qdrant indexing so neither Ollama nor vectors see raw secrets.
            from secret_scrubber import scrub_entity as _scrub_entity
            from memory_sanitization import clean_observations as _clean_observations

            stored_entities = []
            for e in entities:
                if not isinstance(e, dict) or e.get("name") not in stored_names:
                    continue
                cleaned_e, _ = _scrub_entity(e)
                if cleaned_e is None:
                    continue
                cleaned_e["observations"] = _clean_observations(
                    cleaned_e.get("observations", [])
                )
                stored_entities.append(cleaned_e)
            post_write = _spawn_post_write(stored_entities, new_ids)
            try:
                wait_s = float(os.environ.get("MEMORY_WRITE_ENRICH_WAIT_S", "1.0"))
            except ValueError:
                wait_s = 1.0
            try:
                enrichment_stats, vector_stats = await asyncio.wait_for(
                    asyncio.shield(post_write), timeout=max(0.0, wait_s)
                )
            except asyncio.TimeoutError:
                enrichment_stats = {"status": "scheduled", "background": True}
                vector_stats = {"status": "scheduled", "background": True}

            # Score importance and assign memory tiers via TPU
            scoring_stats = await _score_and_tier_entities(stored_entities)

            # Layer 1 Head C live write-surprise scoring (read-only on cached controller; fail-soft)
            try:
                from neural_controller.live_serving import score_write_surprise_batch

                write_surprise_stats = await asyncio.to_thread(
                    score_write_surprise_batch, stored_entities
                )
            except Exception as _ws_exc:
                write_surprise_stats = {
                    "active": False,
                    "reason": f"error:{type(_ws_exc).__name__}",
                    "scored_count": 0,
                }

            out_payload = {
                "created": response.get("count", 0),
                "failed": response.get("failed", 0),
                "results": response.get("results", []),
                "absorbed_count": response.get("absorbed_count", 0),
                "absorbed": response.get("absorbed", []),
                "contextual_enrichment": enrichment_stats,
                "tpu_scoring": scoring_stats,
                "write_surprise": write_surprise_stats,
                "vector_indexing": vector_stats,
            }
            if response.get("secrets_redacted_count"):
                out_payload["secrets_redacted_count"] = response["secrets_redacted_count"]
            if response.get("secrets_blocked_count"):
                out_payload["secrets_blocked_count"] = response["secrets_blocked_count"]
            if response.get("secret_redactions"):
                out_payload["secret_redactions"] = response["secret_redactions"]
            if response.get("kept"):  # asked for with `replace_observations`, not stored
                out_payload["kept"] = response["kept"]
            return out_payload
        else:
            # A partial write reports what DID land. That is a measured fact,
            # not a zero-fill: `status: failed` and `error` are both present, so
            # this cannot be misread as an empty success.
            # Each key is included only when it carries real content, so a total
            # failure never emits `stored: 0` or `results: []`.
            partial: dict[str, Any] = {}
            stored = (response.get("created") or 0) + (response.get("updated") or 0)
            if stored:
                partial["stored"] = stored
            if response.get("failed"):
                partial["failed"] = response["failed"]
            # WHICH entities landed, not just how many: a caller retrying a
            # partial batch needs the names it does not have to write again.
            if response.get("results"):
                partial["results"] = response["results"]
            if response.get("errors"):
                partial["errors"] = response["errors"]
            if response.get("kept"):
                partial["kept"] = response["kept"]
            return _daemon_failure(
                response.get("error", "Unknown error from memory-db service"),
                unreachable=False,
                requested=len(entities),
                **partial,
            )

    except Exception as e:
        logger.error(f"Error creating entities via memory-db: {str(e)}")
        return _daemon_failure(
            f"Memory-DB service error: {e}",
            unreachable=isinstance(e, _UNREACHABLE_ERRORS),
            requested=len(entities),
        )


@app.tool()
async def store_fact_versioned(
    fact: str,
    name: str,
    entity_type: str = "fact",
    people: list[str] | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Bi-temporal fact write: runs verify_fact_before_store, then applies its decision
    (store, supersede the contradicted fact, or reject). Returns the decision and the
    entity written.

    Pipeline:
      IGNORE            -> not stored (duplicate), returns the matched fact
      CREATE            -> stored via create_entities (compression +
                           enrichment + vector indexing)
      CONFLICT_RESOLVED -> new fact stored, conflicting entity marked
                           superseded (valid_until=now, superseded_by=<new id>)
                           and evicted from the vector index. History is
                           preserved in sqlite — superseded facts are filtered
                           from current-state retrieval, never deleted.
                           When the contradicted fact is the entry `name`
                           itself, its content was replaced in place: nothing
                           is marked, and the former text stays as a version.
      CONFLICT_UNRESOLVED -> new fact stored, but the contradicted fact could
                           not be marked and is still current; `reason` says
                           why and `conflict_with` names it. So it is when that
                           fact is the user's own entry (auto_memory/*, user_*).
      STORED_HIDDEN     -> stored, but search_nodes does not show the entry `name`:
                           it is in quarantine, or it is archived or replaced and
                           the text is not new for it. Store the fact under
                           another name.
      ERROR             -> not stored, `reason` says why

    Args:
        fact: The fact text to store.
        name: Entity name for the stored fact (must be unique).
        entity_type: Entity type (default "fact").
        people: Optional people the fact is about (conflict gating).
        use_llm: Use the LLM for nuanced conflict judgment (default True,
                 ~5-20s; without it the conflict band falls through to
                 CREATE and contradictions accumulate). Set False only for
                 latency-critical duplicate-only screening.

    Returns:
        {"action": ..., "reason": ..., "stored_id": int|None,
         "superseded": {id, name}|None}, with `shown_again` as in create_entities
    """
    try:
        import supersession_filter
        import write_gate
        from atommem.tools import decide_fact

        decision = await asyncio.to_thread(
            decide_fact, str(DB_PATH), fact, 60, use_llm, people
        )
        action = decision.get("action")

        if action == "IGNORE":
            return {
                "action": "IGNORE",
                "reason": decision.get("reason"),
                "stored_id": None,
                "superseded": None,
                "duplicate_of": decision.get("conflict_with"),
            }

        # A write to an existing entry replaces its content. The new part of the fact
        # alone would then take the place of the text that it was trimmed against.
        with open_db(DB_PATH) as conn:
            exists = conn.execute(
                "SELECT 1 FROM entities WHERE name = ?", (name,)
            ).fetchone()
        text = fact if exists else decision.get("store_text") or fact

        # create_entities is a FastMCP FunctionTool at module level; the
        # underlying coroutine is .fn ('FunctionTool' object is not callable)
        _create = getattr(create_entities, "fn", create_entities)
        create_res = await _create(
            [
                {
                    "name": name,
                    "entityType": entity_type,
                    "observations": [text],
                }
            ]
        )
        results = create_res.get("results") or []
        stored = results[0] if results and isinstance(results[0], dict) else {}
        stored_id = stored.get("id")
        hidden = stored.get("hidden")
        if stored_id is None:
            # Nothing was stored under this name, so the answer must not say that it was.
            absorbed = (create_res.get("absorbed") or [None])[0]
            if absorbed:
                return {
                    "action": "IGNORE",
                    "reason": "near duplicate, absorbed by the write gate",
                    "stored_id": None,
                    "superseded": None,
                    "duplicate_of": {
                        "id": absorbed["absorbed_by_id"],
                        "name": absorbed["absorbed_by"],
                    },
                }
            raise RuntimeError(create_res.get("error") or f"not stored: {create_res}")

        reason = decision.get("reason")
        superseded = None
        trust_lock_blocked = False
        still_current = None  # why the contradicted fact could not be marked
        conflict = decision.get("conflict_with")
        if action == "CONFLICT_RESOLVED" and conflict:
            old_id = int(conflict["id"])
            if old_id == stored_id:
                # The write went to the contradicted entry itself and replaced its
                # content. Marked as replaced by itself, it would leave the search.
                reason = f"{reason}; '{name}' was that fact and now holds the new text"
            else:
                try:
                    with open_db(DB_PATH, timeout=30) as conn:
                        # An entry that search does not show must not replace one that it
                        # shows. Check and mark in one transaction: two facts that are
                        # stored at the same time could else replace each other.
                        conn.execute("BEGIN IMMEDIATE")
                        hidden = write_gate.hidden_reason(conn, stored_id)
                        if hidden:
                            still_current = f"'{name}' is {hidden}"
                        else:
                            # The type is that of the new fact, as in create_entities. One
                            # that claims the user's rank gains nothing: see users_own.
                            new_rank = write_gate.resolve_trust_rank(None, entity_type)
                            still_current = trust_refusal(conn, old_id, new_rank)
                            trust_lock_blocked = still_current is not None
                            # With the lock off too, as in add_entity_relationship.
                            still_current = still_current or supersession_filter.users_own(
                                conn, old_id
                            )
                        if not still_current:
                            marked = conn.execute(
                                """UPDATE entities
                                   SET valid_until=CURRENT_TIMESTAMP, superseded_by=?
                                   WHERE id=? AND superseded_by IS NULL""",
                                (stored_id, old_id),
                            )
                            conn.commit()
                            # No row: another writer has already replaced or removed it.
                            superseded = conflict if marked.rowcount else None
                except Exception as sup_err:
                    still_current = f"{type(sup_err).__name__}: {sup_err}"
                if still_current:
                    action = "CONFLICT_UNRESOLVED"
                    reason = f"stored, but the contradicted fact is still current: {still_current}"
                    logger.warning("entity %s not superseded: %s", old_id, still_current)
                else:
                    try:
                        from qdrant_client import QdrantClient

                        from local_semantic_recall import (
                            DEFAULT_MODEL,
                            QDRANT,
                            collection_for,
                        )

                        QdrantClient(url=QDRANT).delete(
                            collection_for(DEFAULT_MODEL), points_selector=[old_id]
                        )
                    except Exception as evict_err:
                        logger.warning(f"superseded-point eviction failed: {evict_err}")

        if hidden and action != "CONFLICT_UNRESOLVED":
            action = "STORED_HIDDEN"
            reason = f"stored, but '{name}' is {hidden}"

        out_res: dict[str, Any] = {
            "action": action,
            "reason": reason,
            "stored_id": stored_id,
            "superseded": superseded,
            "is_residual": decision.get("is_residual", False) and text != fact,
        }
        if still_current:
            out_res["conflict_with"] = conflict
        if stored.get("shown_again"):
            out_res["shown_again"] = stored["shown_again"]
        if hidden:
            out_res["hidden"] = hidden
        if trust_lock_blocked:
            out_res["trust_lock_blocked"] = True
        return out_res
    except Exception as e:
        logger.error(f"store_fact_versioned failed: {e}")
        return {
            "action": "ERROR",
            "reason": str(e),
            "stored_id": None,
            "superseded": None,
        }


def _still_holds(cursor: sqlite3.Cursor, entity_id: int, texts: list[Any]) -> bool:
    """Does the entry hold all these texts, in its rows or in its payload?

    Only the payload has a text that ENHANCED_MEMORY_NEAR_DUP_POLICY=skip kept out.
    """
    held = [
        row[0]
        for row in cursor.execute(
            "SELECT content FROM observations WHERE entity_id = ?", (entity_id,)
        )
    ]
    if all(text in held for text in texts):
        return True
    (blob,) = cursor.execute(
        "SELECT compressed_data FROM entities WHERE id = ?", (entity_id,)
    ).fetchone() or (None,)
    held += payload_codec.payload_texts(decompress_data(blob)) if blob else []
    return all(text in held for text in texts)


async def _enrich_new_entities(entities: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Add contextual prefixes to newly created entities.

    Part of RAG Tier 1 Strategy - Contextual Enrichment
    Expected improvement: -35% retrieval failures

    Args:
        entities: List of entity dictionaries

    Returns:
        Statistics about enrichment (enriched count, tokens used, cost). `skipped`: the
        entry no longer holds the texts that its context line describes.
    """
    try:
        from contextual_llm import get_prefix_generator

        generator = get_prefix_generator()
        enriched_count = 0
        failed_count = 0
        skipped_count = 0

        with open_db(DB_PATH) as conn:
            cursor = conn.cursor()

            for entity in entities:
                try:
                    entity_name = entity.get("name")
                    entity_type = entity.get("entityType", "unknown")
                    observations = entity.get("observations", [])

                    # Get entity ID
                    cursor.execute("SELECT id FROM entities WHERE name = ?", (entity_name,))
                    result = cursor.fetchone()
                    if not result:
                        logger.warning(f"Entity '{entity_name}' not found for enrichment")
                        failed_count += 1
                        continue

                    entity_id = result[0]

                    # Generate contextual prefix
                    prefix, input_tokens, output_tokens = await generator.generate_prefix(
                        entity_name=entity_name,
                        entity_type=entity_type,
                        observations=observations,
                    )

                    # While the model worked, a revert or a new text of a memory file can
                    # have taken the texts away. The line must not bring them back.
                    cursor.execute("BEGIN IMMEDIATE")
                    if not _still_holds(cursor, entity_id, observations):
                        conn.rollback()
                        skipped_count += 1
                        continue

                    # Get earliest observation timestamp to insert before it
                    cursor.execute(
                        """
                        SELECT MIN(created_at) FROM observations WHERE entity_id = ?
                    """,
                        (entity_id,),
                    )
                    min_created = cursor.fetchone()[0]

                    # Use earlier timestamp to ensure prefix is first
                    # Use SQL datetime format (YYYY-MM-DD HH:MM:SS) to match database format
                    if min_created:
                        # Parse timestamp (handle both ISO and SQL formats)
                        if "T" in min_created:
                            dt = datetime.fromisoformat(min_created.replace("Z", "+00:00"))
                        else:
                            dt = datetime.strptime(min_created, "%Y-%m-%d %H:%M:%S")

                        # Subtract 1 second and format as SQL datetime
                        insert_time = (dt - timedelta(seconds=1)).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    else:
                        insert_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    # Insert contextual prefix as first observation. It names its texts: one
                    # that only the payload holds has no row beside which the line could stand.
                    _add_context_line(
                        cursor, entity_id, prefix, _text_keys(observations), insert_time
                    )
                    # Commit per entity: the next iteration awaits the model for up
                    # to OLLAMA_TIMEOUT_S, and an open write transaction held across
                    # that wait locks every other writer out of the database.
                    conn.commit()

                    enriched_count += 1

                except Exception as e:
                    # A refused insert leaves its transaction open: the same wait as above.
                    conn.rollback()
                    logger.error(f"Error enriching entity '{entity.get('name')}': {e}")
                    failed_count += 1

        # Get enrichment statistics
        stats = generator.get_stats()

        return {
            "enriched": enriched_count,
            "failed": failed_count,
            **({"skipped": skipped_count} if skipped_count else {}),
            "tokens": {
                "input": stats.get("total_input_tokens", 0),
                "output": stats.get("total_output_tokens", 0),
            },
            "cost_usd": stats.get("estimated_cost_usd", 0.0),
            "using_llm": not stats.get("using_fallback", False),
            "backend": stats.get("backend", "unknown"),
        }

    except ImportError as e:
        logger.warning(f"Contextual enrichment not available: {e}")
        return {
            "enriched": 0,
            "failed": len(entities),
            "error": "contextual_llm module not available",
        }
    except Exception as e:
        logger.error(f"Error in contextual enrichment: {e}")
        return {"enriched": 0, "failed": len(entities), "error": str(e)}


def _score_meta() -> dict:
    try:
        import tpu_importance as _ti

        return dict(getattr(_ti, "LAST_SCORE_META", {}) or {})
    except Exception:
        return {}


async def _score_and_tier_entities(entities: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Score entity importance via TPU and assign appropriate memory tier.

    Importance scoring via the warm scoring service (port 8780) when reachable,
    else local heuristics. The response names the device that scored
    (warm_service_cpu / warm_service_tpu / heuristic).

    Tier assignment rules:
    - score >= 0.8: long_term (permanent storage, high importance)
    - score >= 0.6: episodic (time-bound experiences)
    - score < 0.6: working (temporary, session-scoped)

    An entry in the tier archive or quarantine keeps it: a new tier would bring it back.

    Args:
        entities: List of entity dictionaries with observations

    Returns:
        Statistics about scoring and tier assignments
    """
    scored_count = 0
    tier_changes = {"long_term": 0, "episodic": 0, "working": 0}
    tpu_used = is_tpu_available() if TPU_SCORING_AVAILABLE else False

    try:
        with open_db(DB_PATH) as conn:
            cursor = conn.cursor()

            for entity in entities:
                try:
                    entity_name = entity.get("name")
                    observations = entity.get("observations", [])

                    # Combine observations for scoring
                    combined_text = f"{entity_name}: " + " ".join(
                        str(obs)
                        for obs in observations[:5]  # Limit for speed
                    )

                    # Score importance via TPU or heuristics
                    importance = score_importance(
                        combined_text, context="memory", source="direct"
                    )

                    # Determine tier based on score
                    if importance >= 0.8:
                        new_tier = "long_term"
                    elif importance >= 0.6:
                        new_tier = "episodic"
                    else:
                        new_tier = "working"

                    # Update entity tier in database
                    cursor.execute(
                        """
                        UPDATE entities
                        SET tier = ?
                        WHERE name = ?
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                    """,
                        (new_tier, entity_name),
                    )
                    # Per entity, as in the enrichment: the next one waits for the
                    # scoring service, and an open write locks out every other writer.
                    conn.commit()

                    if cursor.rowcount > 0:
                        tier_changes[new_tier] += 1
                        scored_count += 1

                except Exception as e:
                    conn.rollback()
                    logger.debug(f"Error scoring entity '{entity.get('name')}': {e}")

        return {
            "scored": scored_count,
            "tier_assignments": tier_changes,
            "warm_service_reachable": tpu_used,
            # Named from what actually scored (the warm service reports its
            # device per request; on 2026-08-25 it was "cpu" for every call
            # while advertising tpu_available). "tpu_warm_service" was the
            # old label regardless of device.
            "scoring_method": (
                f"warm_service_{_score_meta().get('device') or 'unknown'}"
                if tpu_used and _score_meta().get("method") != "heuristic"
                else "heuristic"
            ),
        }

    except Exception as e:
        logger.error(f"Error in TPU scoring: {e}")
        return {"scored": 0, "error": str(e), "tpu_available": False}


@app.tool()
async def search_nodes(
    query: str,
    limit: int = 10,
    viewer_agent: Optional[str] = None,
    scope: Optional[str] = None,
    record_telemetry: bool = True,
) -> dict[str, Any]:
    """
    Search for entities by name or type with automatic version history.

    CONCURRENT ACCESS: Uses memory-db Unix socket service for database operations.

    Args:
        query: Search query string
        limit: Maximum number of results
        viewer_agent: Optional scoped viewer. When set, results are filtered
            fail-closed: only PUBLIC/CLUSTER entities plus PRIVATE ones this
            agent owns or is granted. Omit for the orchestrator/system view.
        scope: Optional project filter. Restricts results to memories filed
            under one project folder: 'cfgi', 'arc-agi3', 'harness', 'hardware',
            'research', 'ops', 'kre', 'business', or 'global' for top-level
            files. Applied in SQL before the limit, so a scoped search of 10
            returns the top 10 WITHIN that project rather than whatever survives
            filtering a global top 10. Errors rather than silently returning
            everything if the scope table is missing.
        record_telemetry: Append returned entity IDs to retrieval_log (default
            True). Set False for offline/blind evaluations so benchmark queries
            do not pollute live retrieval telemetry.

    Returns:
        List of matching entities with version information. On a node that
        holds the hub's names-only replica, `shared_from_hub` also lists
        matching names whose note text is kept on the hub.
    """
    try:
        # Delegate to memory-db service for concurrent access
        from ops.retrieval_log import resolve_session_identity, session_kwargs_for

        sid, sid_src = resolve_session_identity()
        sid_arg = None if sid == "unknown" else sid
        src_arg = None if sid == "unknown" else sid_src
        search_kwargs = session_kwargs_for(
            memory_client.search_nodes,
            sid_arg,
            src_arg,
            record_telemetry=record_telemetry,
        )
        response = await memory_client.search_nodes(
            query,
            limit,
            viewer_agent,
            scope,
            **search_kwargs,
        )

        if response.get("success"):
            entities = response.get("results", response.get("entities", []))
            found = {
                "query": query,
                "count": len(entities),
                "confidence": response.get("confidence", 0.0),
                "low_confidence": response.get("low_confidence", True),
                "results": entities,
            }
            shared = hub_shared_matches(
                shared_dir(MEMORY_DIR),
                query,
                limit,
                scope,
                frozenset(e["name"] for e in entities if e.get("name")),
            )
            if shared is not None:
                found["shared_from_hub"] = shared
            return found
        else:
            return _daemon_failure(
                response.get("error", "Unknown error from memory-db service"),
                unreachable=False,
                query=query,
            )

    except Exception as e:
        logger.error(f"Error searching nodes via memory-db: {str(e)}")
        return _daemon_failure(
            f"Memory-DB service error: {e}",
            unreachable=isinstance(e, _UNREACHABLE_ERRORS),
            query=query,
        )


@app.tool()
async def list_hidden_entities(
    limit: int = 100,
    offset: int = 0,
    reason_filter: str | None = None,
) -> dict:
    """List hidden memory entries together with the exact reason(s) each is excluded from search.

    Read-only audit tool covering archived entries, archive/quarantine tiers, entries that
    another one replaced, and expired `valid_until`. `replaced_by` names the caller when
    add_entity_relationship replaced the entry; undo_supersedes takes that back.
    """
    try:
        import supersession_filter

        return await asyncio.to_thread(
            supersession_filter.list_hidden_entities,
            DB_PATH,
            limit=limit,
            offset=offset,
            reason_filter=reason_filter,
        )
    except Exception as e:
        logger.error(f"Error listing hidden entities: {e}")
        return {"success": False, "error": str(e)}


# NEW GIT-LIKE TOOLS


@app.tool()
async def memory_diff(
    entity_name: str, version1: int = None, version2: int = None
) -> dict:
    """
    Get diff between two versions of a memory.

    Args:
        entity_name: Name of the entity
        version1: First version number (default: current-1)
        version2: Second version number (default: current)

    Returns:
        Diff information between versions
    """
    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, current_branch FROM entities WHERE name = ?", (entity_name,)
        )
        entity = cursor.fetchone()
        if not entity:
            return {"error": "Entity not found"}

        entity_id, branch = entity

        if version2 is None:
            cursor.execute(
                """
                SELECT MAX(version_number) FROM memory_versions
                WHERE entity_id = ? AND branch_name = ?
            """,
                (entity_id, branch),
            )
            version2 = cursor.fetchone()[0]

        if version1 is None:
            version1 = max(1, version2 - 1)

        cursor.execute(
            """
            SELECT compressed_data, version_number, commit_message, created_at
            FROM memory_versions
            WHERE entity_id = ? AND version_number IN (?, ?) AND branch_name = ?
            ORDER BY version_number
        """,
            (entity_id, version1, version2, branch),
        )

        versions = cursor.fetchall()

    if len(versions) != 2:
        return {"error": "Could not find both versions"}

    data1 = decompress_data(versions[0][0])
    data2 = decompress_data(versions[1][0])

    old_str = json.dumps(data1, indent=2, default=str)
    new_str = json.dumps(data2, indent=2, default=str)
    diff = difflib.unified_diff(
        old_str.splitlines(keepends=True),
        new_str.splitlines(keepends=True),
        fromfile=f"version_{versions[0][1]}",
        tofile=f"version_{versions[1][1]}",
    )

    return {
        "entity": entity_name,
        "branch": branch,
        "version1": {
            "number": versions[0][1],
            "message": versions[0][2],
            "timestamp": versions[0][3],
        },
        "version2": {
            "number": versions[1][1],
            "message": versions[1][2],
            "timestamp": versions[1][3],
        },
        "diff": "".join(diff),
    }


@app.tool()
async def memory_revert(entity_name: str, version: int) -> dict:
    """
    Revert a memory to a specific version.

    The content of that version becomes a new version, so the history stays complete
    and the revert can be reverted.

    Args:
        entity_name: Name of the entity
        version: Version number to revert to

    Returns:
        Result of the revert operation, with the number of the new version. When it
        applies also `hidden` (why search_nodes does not show this entry),
        `secrets_redacted` (what was removed from the old text) and
        `unreadable_versions` (a text that only they brought is still found)
    """
    # In a thread: a long history takes seconds, and the server answers others meanwhile.
    return await asyncio.to_thread(revert_entity, entity_name, version)


@app.tool()
async def memory_branch(
    entity_name: str, branch_name: str, description: str = None
) -> dict:
    """
    Create a branch of a memory for experimentation.

    Args:
        entity_name: Name of the entity to branch
        branch_name: Name for the new branch
        description: Optional description of the branch purpose

    Returns:
        Result of the branch creation
    """
    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, current_branch, compressed_data FROM entities WHERE name = ?",
            (entity_name,),
        )
        entity = cursor.fetchone()
        if not entity:
            return {"error": "Entity not found"}

        entity_id, base_branch, current_data = entity

        # Get current version from base branch
        cursor.execute(
            """
            SELECT id FROM memory_versions
            WHERE entity_id = ? AND branch_name = ? AND is_current = 1
        """,
            (entity_id, base_branch),
        )

        base_version = cursor.fetchone()
        if not base_version:
            return {"error": "No current version found"}

        # Create branch record
        cursor.execute(
            """
            INSERT INTO memory_branches (entity_id, branch_name, base_version_id, description)
            VALUES (?, ?, ?, ?)
        """,
            (entity_id, branch_name, base_version[0], description),
        )

        # Copy current version to new branch
        cursor.execute(
            """
            INSERT INTO memory_versions
            (entity_id, version_number, compressed_data, commit_message,
             author, is_current, branch_name, parent_version_id)
            VALUES (?, 1, ?, ?, 'system', 1, ?, ?)
        """,
            (
                entity_id,
                current_data,
                f"Branch created from {base_branch}",
                branch_name,
                base_version[0],
            ),
        )

        conn.commit()

    return {
        "success": True,
        "entity": entity_name,
        "branch": branch_name,
        "base_branch": base_branch,
        "description": description,
        "message": f"Branch '{branch_name}' created successfully",
    }


@app.tool()
async def detect_memory_conflicts(
    threshold: float = 0.85,
    entity_type_prefix: str = None,
    max_entities: int = 800,
) -> dict:
    """
    Detect duplicate or near-duplicate memories via pairwise text similarity.

    Args:
        threshold: Similarity threshold (0.0 to 1.0)
        entity_type_prefix: Optional filter, e.g. 'auto_memory/' to dedup only
            curated memories (recommended — the full store has ~9.5k entities).
        max_entities: Cap on the newest-N entities scanned (default 1500) to keep
            runtime bounded.

    Returns:
        Detected conflicts.

    Fixes vs the original: (1) decompresses each entity ONCE instead of n times in
    the inner loop; (2) tolerates all compressed_data encodings via decompress_data
    (the original raised on ~76% of entities); (3) bounds the scan + uses difflib
    real_quick_ratio/quick_ratio pre-filters so it returns quickly instead of an
    unbounded O(n^2) full-ratio over the whole store (which would stall the daemon).
    """
    from difflib import SequenceMatcher

    import write_gate

    with open_db(DB_PATH) as conn:
        cursor = conn.cursor()
        if entity_type_prefix:
            cursor.execute(
                "SELECT id, name, compressed_data, entity_type FROM entities WHERE entity_type LIKE ? ORDER BY id DESC",
                (entity_type_prefix + "%",),
            )
        else:
            cursor.execute(
                "SELECT id, name, compressed_data, entity_type FROM entities ORDER BY id DESC"
            )
        rows = cursor.fetchall()
        truncated = len(rows) > max_entities
        rows = rows[:max_entities]
        # A note imported from another node has no packed text, only its rows.
        unpacked = {
            row[0]: write_gate.row_texts(cursor, row[0]) for row in rows if not row[2]
        }

    # Decompress each entity ONCE (the original re-decompressed inside the loop),
    # and compare only the first 400 chars (name + description + start of body):
    # SequenceMatcher is O(len^2), so full-text over hundreds of entities took ~44s
    # vs ~5s at 400 chars with identical strong-duplicate detection.
    CMP_LEN = 400
    items = []  # (id, name, text)
    for eid, name, blob, entity_type in rows:
        if not blob and not unpacked[eid]:
            continue
        try:
            # The rows in the form that the daemon packs, so that the two can be equal.
            data = (
                decompress_data(blob)
                if blob
                else entry_content({"observations": unpacked[eid]}, name, entity_type)
            )
            items.append((eid, name, str(data)[:CMP_LEN]))
        except Exception:
            continue  # skip unreadable rather than crash the whole scan

    conflicts = []
    found = []  # written after the comparison, which would else hold the write lock
    for i in range(len(items)):
        id1, name1, t1 = items[i]
        for j in range(i + 1, len(items)):
            id2, name2, t2 = items[j]
            sm = SequenceMatcher(None, t1, t2)
            # Cheap pre-filters (O(1) then O(n)) before the O(n*m) full ratio.
            if sm.real_quick_ratio() < threshold or sm.quick_ratio() < threshold:
                continue
            similarity = sm.ratio()
            if similarity > threshold:
                found.append((id1, id2, similarity))
                conflicts.append(
                    {
                        "entity1": {"id": id1, "name": name1},
                        "entity2": {"id": id2, "name": name2},
                        "similarity": f"{similarity:.2%}",
                        "type": "duplicate" if similarity > 0.95 else "overlap",
                    }
                )

    with open_db(DB_PATH) as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO memory_conflicts
            (entity1_id, entity2_id, conflict_type, similarity_score)
            VALUES (?, ?, 'duplicate', ?)
        """,
            found,
        )
        conn.commit()

    return {
        "conflicts_detected": len(conflicts),
        "threshold": threshold,
        "scanned": len(items),
        "scope": entity_type_prefix or "all",
        "truncated": truncated,
        "conflicts": conflicts[:50],
        "recommendation": (
            "Review conflicts and consider merging or removing duplicates."
            + (
                f" NOTE: scanned the newest {max_entities} entities; narrow with "
                f"entity_type_prefix='auto_memory/' or raise max_entities to widen."
                if truncated
                else ""
            )
        ),
    }


@app.tool()
async def save_implementation_plan(
    name: str, steps: list[dict], description: str = None
) -> dict:
    """
    Save a structured implementation plan. A plan with a known name takes the place of
    the former one, whose text stays as a version of the entry.

    Args:
        name: Plan name
        steps: List of step dictionaries
        description: Optional plan description

    Returns:
        Result of the save operation, with `shown_again` or `hidden` as in create_entities
    """
    # Create entity for the plan
    entity_name = f"plan_{name}"

    # Create as entity with versioning. create_entities is @app.tool()-wrapped
    # (a FunctionTool, not callable — calling it directly raised
    # "'FunctionTool' object is not callable" on every invocation of this
    # tool); .fn is the underlying coroutine.
    saved = await create_entities.fn(
        [
            {
                "name": entity_name,
                "entityType": "implementation_plan",
                "observations": [
                    f"Step {i + 1}: {step}" for i, step in enumerate(steps)
                ],
            }
        ]
    )
    stored = (saved.get("results") or [{}])[0]
    if stored.get("id") is None:
        raise RuntimeError(saved.get("error") or f"not stored: {saved}")

    # Also save in specialized table
    with open_db(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO implementation_plans (name, description, steps, entity_id)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                description = excluded.description, steps = excluded.steps,
                entity_id = excluded.entity_id, updated_at = CURRENT_TIMESTAMP
        """,
            (name, description, json.dumps(steps), stored["id"]),
        )
        conn.commit()

    answer = {
        "success": True,
        "name": name,
        "step_count": len(steps),
        "entity_name": entity_name,
        "versioned": True,
        "message": f"Implementation plan '{name}' saved with version control",
    }
    notes = {key: stored[key] for key in ("shown_again", "hidden") if key in stored}
    return {**answer, **notes}


@app.tool()
async def get_memory_status() -> dict:
    """
    Get overall memory system status and statistics.

    CONCURRENT ACCESS: Uses memory-db Unix socket service for core stats.

    Returns:
        System statistics and health information
    """
    try:
        # Get basic stats from memory-db service
        response = await memory_client.get_memory_status()

        if response.get("success"):
            # Enrich status with Layer 1/2/3 neural subsystem telemetry (additive, fail-soft)
            try:
                from neural_controller.live_serving import get_neural_layer_status

                response["neural_layers"] = await asyncio.to_thread(
                    get_neural_layer_status, DB_PATH
                )
            except Exception as neural_exc:
                response["neural_layers"] = {
                    "error": f"{type(neural_exc).__name__}: {neural_exc}"
                }
            # Return the stats from memory-db
            return response
        else:
            return _daemon_failure(
                response.get("error", "Unknown error from memory-db service"),
                unreachable=False,
            )

    except Exception as e:
        logger.error(f"Error getting memory status via memory-db: {str(e)}")
        return _daemon_failure(
            f"Memory-DB service error: {e}",
            unreachable=isinstance(e, _UNREACHABLE_ERRORS),
        )


# === CODE EXECUTION TOOL ===
@app.tool()
async def execute_code(
    code: str, context_vars: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
        Execute Python code in secure sandbox with API access.

        Use it to batch several memory operations in one call or to process large
        results locally and return only the subset you need.

        Security Features:
        - RestrictedPython compilation
        - 30-second timeout
        - 500MB memory limit
        - Dangerous import blocking
        - PII tokenization

        Available APIs in code:
        - Memory: create_entities, search_nodes, get_status, update_entity
        - Versioning: diff, revert, branch, history, commit
        - Analysis: detect_conflicts, analyze_patterns, classify_content, find_related
        - Utils: filter_by_confidence, summarize_results, aggregate_stats, format_output
        - Filesystem: workspace, list_files, read_file, write_file, delete_file
        - Skills: save_skill, load_skill, list_skills

        Example Code:
            # Basic search and filter
            results = search_nodes("optimization", limit=100)
            high_conf = filter_by_confidence(results, 0.8)
            summary = summarize_results(high_conf)
            result = summary  # Return this

            # Save intermediate state
            write_file("results.json", json.dumps(results))

            # Save working code as skill
            code = '''
    def filter_high_confidence(query, threshold=0.8):
        results = search_nodes(query, limit=1000)
        return [r for r in results if r.confidence > threshold]
    '''
            save_skill("filter_high_confidence", code, "Filter memories by confidence")

        Args:
            code: Python code to execute
            context_vars: Additional variables to make available

        Returns:
            Execution result with success status, result data, and any errors
    """
    logger.info("🔧 Code execution requested")

    # Security check
    is_safe, safety_issues = comprehensive_safety_check(code)
    if not is_safe:
        logger.warning(f"⚠️  Code safety check failed: {safety_issues}")
        return {
            "success": False,
            "error": "Code safety check failed",
            "issues": safety_issues,
        }

    # Create executor FIRST (so it can create workspace)
    executor = CodeExecutor(timeout_seconds=30, memory_limit_bytes=500 * 1024 * 1024)

    # Create API context with all available functions (pass executor for filesystem access)
    api_context = create_api_context(executor=executor)

    # Add any additional context variables
    if context_vars:
        api_context.update(context_vars)

    # Execute code in sandbox
    exec_result = executor.execute(code, context=api_context)

    if exec_result.success:
        # Sanitize output (PII tokenization, size limits)
        sanitized_result = sanitize_output(exec_result.result)
        logger.info(
            f"✅ Code executed successfully in {exec_result.execution_time_ms:.2f}ms"
        )
        return {
            "success": True,
            "result": sanitized_result,
            "stdout": exec_result.stdout,
            "execution_time_ms": exec_result.execution_time_ms,
        }
    else:
        logger.error(f"❌ Code execution failed: {exec_result.error}")
        return {
            "success": False,
            "error": exec_result.error,
            "stdout": exec_result.stdout,
            "stderr": exec_result.stderr,
            "execution_time_ms": exec_result.execution_time_ms,
        }


# === REASONING PRIORITIZATION INTEGRATION (75/15 Rule) ===
try:
    from reasoning_tools import register_reasoning_tools
    # Don't register yet - will do in main block after db init
except Exception as e:
    logger.warning(f"⚠️  Reasoning prioritization integration skipped: {e}")

# === NEURAL MEMORY FABRIC INTEGRATION ===
try:
    from nmf_tools import register_nmf_tools
    # Don't register yet - will do in main block after db init
except Exception as e:
    logger.warning(f"⚠️  NMF integration skipped: {e}")


# =============================================================================
# CONSOLIDATED TOOL SURFACE (see docs/mcp/tool-design-standard.md)
#
# When this surface was designed the server registered 142 tools, ~23,334 tokens
# of schema, EAGERLY LOADED into every context window of every session whether or
# not memory is touched. That was 80% of the harness's entire eager tool-schema tax.
#
# MEASURED ON THIS TREE 2026-08-15 (stdio tools/list, production venv, Python
# 3.14): 211 tools. Identical with AGENTIC_SYSTEM_PATH set and unset, because
# _get_storage_base() below resolves the checkout by platform detection and does
# not consult that variable. The count was 195 until the AGI Phase 1 group was
# repaired the same day: its 16 tools had been failing to register on every
# startup, swallowed by a warning that only reached a log file under /tmp. The
# 142 figure is the historical decision point, not a current count.
#
# Tool count is a selection-accuracy variable, not just a token-cost one: ~18 of
# those tools were all "retrieve memories given a query" (search_nodes,
# semantic_recall, graph_enhanced_search, omnimem_nhop_retrieve, nmf_recall,
# atommem_graph_recall, find_similar_visual, search_by_emotion, ...). Asking a
# model to pick one of 18 near-synonyms, against 124 other distractors, is a
# selection problem we manufactured for ourselves.
#
# Rather than RENAME 142 tools (which would break CLAUDE.md, ~15 agent prompts and
# several hooks that call these names by hand), we keep the front-door names the
# harness already instructs and demote the long tail to hidden-but-callable:
#
#   registered : search_nodes, semantic_recall, create_entities,
#                get_memory_status, execute_code
#                + memory_catalog (discover the rest)
#                + memory_call    (invoke any of the rest)
#
# NOTHING IS LOST. Every hidden tool stays reachable through memory_call, and
# memory_catalog makes it discoverable. This is the same allowlist + escape-hatch
# pattern proven on cognitum-bridge (130 -> 14).
#
# Reversible without a code change: ENHANCED_MEMORY_CONSOLIDATE=0 restores all 142.
# =============================================================================

MEMORY_KEEP_TOOLS = {
    # The retrieval + write front doors CLAUDE.md, the agent prompts and the
    # hooks reference by name. Renaming these would buy no accuracy (they are
    # not ambiguous siblings; they are the primary entry points) and would break
    # a lot of callers.
    "search_nodes",
    "semantic_recall",
    "create_entities",
    "get_memory_status",
    # The pre-existing code-execution escape hatch.
    "execute_code",
    # The two facades registered below.
    "memory_catalog",
    "memory_call",
}

_HIDDEN_TOOLS: dict[str, Any] = {}

# The handful of operations the agent reaches for cold, many times a session.
# Everything else is long tail.
FRONT_DOOR_TOOLS = {
    "search_nodes",
    "semantic_recall",
    "create_entities",
    "get_memory_status",
    "execute_code",
}


def _stamp_front_door_meta() -> int:
    """Mark ONLY the front-door tools as eagerly-loaded, per-tool.

    The better surface (see evaluation/mcp_selection_ab/RESULTS.md): register all
    ~142 tools, but flag only the front door with `anthropic/alwaysLoad` so the
    client loads those schemas up front and leaves the rest deferred. The long
    tail then costs its NAMES, not its schemas, and the client's own ToolSearch
    reaches any of it in ONE hop.

    That beats hiding the tail behind memory_call, which measured 2-4 hops
    because memory_catalog is a worse reimplementation of ToolSearch.

    Requires the MCP client to honor per-tool `_meta`. Server-level `alwaysLoad`
    in ~/.claude.json is verified to work (it removes the ToolSearch hop); this
    is the per-tool form of the same flag.
    """
    manager = app._tool_manager
    stamped = 0
    for name in FRONT_DOOR_TOOLS:
        tool = manager._tools.get(name)
        if tool is None:
            logger.warning("front-door tool %r not registered; cannot stamp", name)
            continue
        meta = dict(getattr(tool, "meta", None) or {})
        meta["anthropic/alwaysLoad"] = True
        tool.meta = meta
        stamped += 1
    return stamped


def _consolidate_tool_surface() -> None:
    """Demote the long tail of memory tools to hidden-but-callable.

    Runs after every register_*_tools() call, immediately before transport start,
    so it sees the fully-populated registry.
    """
    # ENHANCED_MEMORY_SURFACE selects the tool surface:
    #
    #   frontdoor (DEFAULT) register all ~142 tools; stamp ONLY the front door
    #                       with anthropic/alwaysLoad so the client loads those
    #                       schemas eagerly and leaves the tail deferred. The
    #                       client's own ToolSearch reaches the tail in ONE hop.
    #   consolidated        register 7 tools; hide the tail behind memory_call.
    #   full                register everything, stamp nothing (all deferred).
    #
    # `frontdoor` is the default because it MEASURED best. Head-to-head over 14
    # tasks (evaluation/mcp_selection_ab/):
    #
    #                        consolidated   frontdoor
    #   right tool 1st try       5/14        13/14
    #   mean MCP calls           3.43         1.57
    #   long-tail median          3            1
    #   prompt tokens          74,135       76,377
    #
    # i.e. ~2.2k extra tokens (the deferred tool NAMES) halves the number of tool
    # calls. memory_catalog + memory_call turned out to be a worse
    # reimplementation of ToolSearch, which the client already has.
    #
    # NOTE: this only works if enhanced-memory does NOT carry server-level
    # "alwaysLoad": true in ~/.claude.json. That flag forces ALL tools eager and
    # would reinstate the ~23k/turn schema tax it was hiding.
    surface = os.environ.get("ENHANCED_MEMORY_SURFACE", "").lower()
    if not surface:
        # Back-compat: the old boolean still selects the old behavior.
        surface = (
            "consolidated"
            if os.environ.get("ENHANCED_MEMORY_CONSOLIDATE") == "1"
            else "frontdoor"
        )

    if surface != "consolidated":
        total = len(app._tool_manager._tools)
        if surface == "full":
            logger.info(f"Surface=full: all {total} tools registered, none stamped")
            return
        n = _stamp_front_door_meta()
        logger.info(
            f"Surface=frontdoor: {total} tools registered; {n} front-door tools "
            f"stamped anthropic/alwaysLoad, the other {total - n} left deferred "
            f"(ToolSearch reaches them in one hop)"
        )
        return

    manager = app._tool_manager
    before = len(manager._tools)

    for name, tool in list(manager._tools.items()):
        if name in MEMORY_KEEP_TOOLS:
            continue
        _HIDDEN_TOOLS[name] = tool
        manager.remove_tool(name)

    @app.tool()
    async def memory_catalog(query: str = "", limit: int = 40) -> dict:
        """
        Discover the advanced memory tools that are not registered directly.

        The memory server exposes a small front door (search_nodes,
        semantic_recall, create_entities, get_memory_status, execute_code) plus
        ~137 specialist tools kept out of the tool list to preserve selection
        accuracy. This lists those specialists so you can invoke them with
        memory_call.

        Covers: episodic/semantic/procedural tiers, graph + causal + temporal
        reasoning, visual and cross-modal memory, consolidation and decay,
        provenance and L-scores, emotional tagging, ART clustering, NMF blocks,
        semantic cache, and self-improvement cycles.

        Args:
            query: Filter by keyword against tool name and description.
                   Empty returns everything (grouped, name + one-line summary).
            limit: Max tools to return.

        Returns:
            Matching tool names with their one-line descriptions.
        """
        q = (query or "").lower().strip()
        hits = []
        for name, tool in sorted(_HIDDEN_TOOLS.items()):
            desc = (tool.description or "").strip()
            summary = desc.split("\n")[0][:140]
            if q and q not in name.lower() and q not in desc.lower():
                continue
            hits.append({"tool": name, "summary": summary})

        return {
            "matched": len(hits),
            "total_hidden": len(_HIDDEN_TOOLS),
            "showing": min(len(hits), limit),
            "tools": hits[:limit],
            "usage": "memory_call(tool='<name>', arguments={...})",
        }

    @app.tool()
    async def memory_call(tool: str, arguments: dict | None = None) -> Any:
        """
        Invoke any advanced memory tool by name.

        Escape hatch for the ~137 specialist memory tools that are not registered
        directly. Use memory_catalog to find the tool name and its arguments,
        then call it here. Behaves exactly as the tool would if registered.

        Args:
            tool: Tool name, e.g. "run_full_consolidation", "get_causal_chain",
                  "store_fact_versioned", "graph_enhanced_search".
            arguments: That tool's arguments as an object. Omit if it takes none.

        Returns:
            Whatever the underlying tool returns.
        """
        target = _HIDDEN_TOOLS.get(tool)
        if target is None:
            if tool in MEMORY_KEEP_TOOLS:
                return {
                    "error": f"{tool!r} is registered directly; call it as a tool, "
                    f"not through memory_call.",
                }
            return {
                "error": f"unknown memory tool: {tool!r}",
                "suggestion": "Use memory_catalog(query=...) to find the right name.",
            }
        result = target.fn(**(arguments or {}))
        if inspect.isawaitable(result):
            result = await result
        return result

    after = len(manager._tools)
    logger.info(
        f"Tool surface consolidated: {before} -> {after} registered "
        f"({len(_HIDDEN_TOOLS)} hidden, reachable via memory_call)"
    )


if __name__ == "__main__":
    _MEMORY_PROFILE = os.environ.get("MEMORY_PROFILE", "full").lower()
    _MINIMAL_MODE = _MEMORY_PROFILE in ("minimal", "codex", "gemini")
    _LITE_MODE = _MEMORY_PROFILE in (
        "orchestrator",
        "lite",
        "minimal",
        "codex",
        "gemini",
    )
    logger.info("Enhanced Memory MCP Server with Git Features starting...")
    logger.info(f"Database: {DB_PATH}")
    logger.info(f"Memory profile: {_MEMORY_PROFILE} (lite_mode={_LITE_MODE})")

    # Initialize database FIRST, inside main block
    init_database()

    # The daemon owns the data; say so at boot if the two paths disagree.
    _check_db_path_agreement()

    def _run_transport() -> None:
        try:
            from mcp_hygiene import install_mcp_hygiene

            install_mcp_hygiene(app)
        except Exception as _hyg_exc:
            logger.warning(f"MCP hygiene skipped: {_hyg_exc}")
        _consolidate_tool_surface()
        # Transport selection via MCP_TRANSPORT env:
        #   "stdio" (default)  - one subprocess per local client
        #   "sse"              - HTTP daemon, session state held in the process
        #   "streamable-http" / "http" - HTTP daemon, STATELESS by default
        #       (MCP_STATELESS_HTTP=0 turns session state back on): a server
        #       restart does not strand clients holding an old session id.
        transport_mode = os.environ.get("MCP_TRANSPORT", "stdio").lower()
        if transport_mode in ("sse", "streamable-http", "http"):
            http_kwargs = _http_run_kwargs(os.environ)
            host, port = http_kwargs["host"], http_kwargs["port"]
            logger.info(
                f"Enhanced-memory HTTP transport on {host}:{port} ({transport_mode})"
            )
            # Arm SIGUSR1 stack dumps + timestamped logging (accept-then-stall
            # self-diagnosis). Port-keyed so an operator can tell two HTTP
            # daemons apart in $STACK_DUMP_DIR. stack_dump_on_signal.py ships
            # in this repository; fail-soft by design so it never takes the
            # daemon down, while still surfacing a packaging ImportError loudly.
            from stack_dump_on_signal import install as _sd_install

            _sd_install(f"port-{port}")
            http_middleware = _http_guard_middleware(os.environ, host, port)
            app.run(show_banner=False, middleware=http_middleware, **http_kwargs)
        else:
            # Disable banner to prevent stdout pollution (MCP protocol requirement)
            app.run(transport="stdio", show_banner=False)

    if _MINIMAL_MODE:
        logger.info("Minimal memory profile: skipping optional integrations")
        _run_transport()
        raise SystemExit(0)

    # Register reasoning tools after database is ready
    try:
        from reasoning_tools import register_reasoning_tools

        register_reasoning_tools(app, DB_PATH)
        logger.info("✅ Reasoning Prioritization (75/15 rule) integrated")
    except Exception as e:
        logger.warning(f"⚠️  Reasoning prioritization integration skipped: {e}")

    # Register NMF tools after database is ready
    try:
        from nmf_tools import register_nmf_tools

        register_nmf_tools(app)
        logger.info("✅ Neural Memory Fabric tools integrated")
    except Exception as e:
        logger.warning(f"⚠️  NMF integration skipped: {e}")

    # Register SAFLA 4-tier memory tools
    try:
        from safla_orchestrator import SAFLAOrchestrator

        safla = SAFLAOrchestrator(DB_PATH)
        logger.info("✅ SAFLA 4-tier memory initialized")

        # SAFLA tool registration
        from safla_tools import register_safla_tools

        register_safla_tools(app, safla)
        logger.info("✅ SAFLA tools integrated")
    except Exception as e:
        logger.warning(f"⚠️  SAFLA integration skipped: {e}")

    # Register AGI Memory tools (Phase 1: Cross-session identity & memory-action loop)
    try:
        from agi_tools import register_agi_tools

        register_agi_tools(app, DB_PATH)
        logger.info("✅ AGI Memory tools integrated (Phase 1: Identity & Actions)")
    except Exception as e:
        logger.warning(f"⚠️  AGI Memory Phase 1 integration skipped: {e}")

    # Register AGI Memory Phase 2 tools (Temporal reasoning & consolidation)
    try:
        from agi_tools_phase2 import register_agi_phase2_tools

        register_agi_phase2_tools(app, DB_PATH)
        logger.info(
            "✅ AGI Memory Phase 2 tools integrated (Temporal Reasoning & Consolidation)"
        )
    except Exception as e:
        logger.warning(f"⚠️  AGI Memory Phase 2 integration skipped: {e}")

    # Register AGI Memory Phase 3 tools (Emotional tagging & associative networks)
    try:
        from agi_tools_phase3 import register_agi_phase3_tools

        register_agi_phase3_tools(app, DB_PATH)
        logger.info(
            "✅ AGI Memory Phase 3 tools integrated (Emotional Tagging & Associative Networks)"
        )
    except Exception as e:
        logger.warning(f"⚠️  AGI Memory Phase 3 integration skipped: {e}")

    # Register AGI Memory Phase 4 tools (Meta-cognition & self-improvement)
    try:
        from agi_tools_phase4 import register_agi_phase4_tools

        register_agi_phase4_tools(app, DB_PATH)
        logger.info(
            "✅ AGI Memory Phase 4 tools integrated (Meta-Cognitive Awareness & Self-Improvement)"
        )
    except Exception as e:
        logger.warning(f"⚠️  AGI Memory Phase 4 integration skipped: {e}")

    # Register Provenance & L-Score tools (God Agent integration - Phase 1)
    try:
        from provenance import register_provenance_tools

        register_provenance_tools(app, DB_PATH)
        logger.info(
            "✅ Provenance/L-Score tools integrated (God Agent Phase 1: Source chain tracking)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Provenance/L-Score integration skipped: {e}")

    # Register Shadow Vector tools (God Agent integration - Phase 3: Adversarial Validation)
    if _LITE_MODE:
        logger.info("⏭️  Shadow Vector tools skipped (lite_mode): Qdrant probe disabled")
    else:
        try:
            from shadow_vector import register_shadow_vector_tools

            register_shadow_vector_tools(app, DB_PATH)
            logger.info(
                "✅ Shadow Vector tools integrated (God Agent Phase 3: Adversarial contradiction detection)"
            )
        except Exception as e:
            logger.warning(f"⚠️  Shadow Vector integration skipped: {e}")

    # Surprise-Based Consolidation tools REMOVED 2026-08-25: calculate_surprise_score
    # rated every input (including verbatim copies of stored observations) novelty
    # 1.0 because its embedding lookup always returned [], and run_surprise_consolidation
    # failed on a missing column every call.

    # Register ART (Adaptive Resonance Theory) tools - Online learning without catastrophic forgetting
    try:
        from art_tools import register_art_tools

        register_art_tools(app)
        logger.info(
            "✅ ART tools integrated (Fuzzy ART clustering, vigilance control, hybrid architecture)"
        )
    except Exception as e:
        logger.warning(f"⚠️  ART integration skipped: {e}")

    # Initialize Neural Memory Fabric for RAG tools
    nmf_instance = None
    if _LITE_MODE:
        logger.info(
            "⏭️  NMF RAG init skipped (lite_mode): re-ranking/hybrid/query-expansion/multi-query/contextual tools disabled"
        )
    else:
        try:
            from neural_memory_fabric import get_nmf

            nmf_instance = asyncio.run(get_nmf())
            logger.info("✅ Neural Memory Fabric initialized for RAG")
        except Exception as e:
            logger.warning(f"⚠️  NMF initialization skipped: {e}")

    # Register Re-ranking tools (RAG Tier 1 Strategy) - NMF backend
    if nmf_instance:
        try:
            from reranking_tools_nmf import register_reranking_tools_nmf

            register_reranking_tools_nmf(app, nmf_instance)
            logger.info(
                "✅ Re-ranking (RAG Tier 1) integrated with NMF/Qdrant - Expected +40-55% precision"
            )
        except Exception as e:
            logger.warning(f"⚠️  Re-ranking integration skipped: {e}")
    else:
        logger.warning("⚠️  Re-ranking skipped: NMF not available")

    # Register Hybrid Search tools (RAG Tier 1 Strategy) - NMF backend
    if nmf_instance:
        try:
            from hybrid_search_tools_nmf import register_hybrid_search_tools_nmf

            register_hybrid_search_tools_nmf(app, nmf_instance)
            logger.info(
                "✅ Hybrid Search (RAG Tier 1) integrated with NMF/Qdrant - Expected +20-30% recall"
            )
        except Exception as e:
            logger.warning(f"⚠️  Hybrid search integration skipped: {e}")
    else:
        logger.warning("⚠️  Hybrid search skipped: NMF not available")

    # Register Query Expansion tools (RAG Tier 2 Strategy) - Query Optimization
    if nmf_instance:
        try:
            from query_expansion_tools import register_query_expansion_tools

            register_query_expansion_tools(app, nmf_instance)
            logger.info(
                "✅ Query Expansion (RAG Tier 2) integrated - Expected +15-25% recall"
            )
        except Exception as e:
            logger.warning(f"⚠️  Query expansion integration skipped: {e}")
    else:
        logger.warning("⚠️  Query expansion skipped: NMF not available")

    # Register Multi-Query RAG tools (RAG Tier 2 Strategy) - Query Optimization
    if nmf_instance:
        try:
            from multi_query_rag_tools import register_multi_query_rag_tools

            register_multi_query_rag_tools(app, nmf_instance)
            logger.info(
                "✅ Multi-Query RAG (RAG Tier 2) integrated - Expected +20-30% coverage"
            )
        except Exception as e:
            logger.warning(f"⚠️  Multi-Query RAG integration skipped: {e}")
    else:
        logger.warning("⚠️  Multi-Query RAG skipped: NMF not available")

    # Register Contextual Retrieval tools (RAG Tier 3.1 Strategy) - Context Enhancement
    if nmf_instance:
        try:
            from contextual_retrieval_tools import register_contextual_retrieval_tools

            register_contextual_retrieval_tools(app, nmf_instance)
            logger.info(
                "✅ Contextual Retrieval (RAG Tier 3.1) integrated - Expected +35-49% accuracy"
            )
        except Exception as e:
            logger.warning(f"⚠️  Contextual Retrieval integration skipped: {e}")

    # Register Hierarchical RAG tools (RAG Tier 3.3 Strategy) - Multi-level Indexing
    if nmf_instance:
        try:
            from hierarchical_rag_tools import register_hierarchical_rag_tools

            register_hierarchical_rag_tools(app, nmf_instance)
            logger.info(
                "✅ Hierarchical RAG (RAG Tier 3.3) integrated - document → section → chunk indexing"
            )
        except Exception as e:
            logger.warning(f"⚠️  Hierarchical RAG integration skipped: {e}")

    # Register GraphRAG tools (RAG Tier 4 Strategy) - Knowledge Graph Retrieval
    try:
        from graphrag_tools import register_graphrag_tools

        register_graphrag_tools(app, db_path=DB_PATH)
        logger.info(
            "✅ GraphRAG (RAG Tier 4) integrated - graph-enhanced search + entity neighbors"
        )
    except Exception as e:
        # Optional external integration: not shipped, not required.
        logger.warning(f"⚠️  GraphRAG (optional external integration) skipped: {e}")

    # Register Agentic RAG tools (RAG Tier 4.1+4.3 Strategy) - Self-Reflective Retrieval
    if nmf_instance:
        try:
            from agentic_rag_tools import register_agentic_rag_tools

            register_agentic_rag_tools(app, nmf_instance)
            logger.info(
                "✅ Agentic RAG (RAG Tier 4.1+4.3) integrated - autonomous + self-reflective retrieval"
            )
        except Exception as e:
            logger.warning(f"⚠️  Agentic RAG integration skipped: {e}")

    # Register Visual Memory tools (RAG Tier 4 Strategy) - TPU-Powered Visual Embeddings
    try:
        from visual_memory_tools import register_visual_memory_tools

        register_visual_memory_tools(app, use_tpu=True)
        logger.info(
            "✅ Visual Memory (RAG Tier 4) integrated - TPU embeddings for visual similarity"
        )
    except Exception as e:
        logger.warning(f"⚠️  Visual Memory integration skipped: {e}")

    # Register the vector/semantic honest-degradation health tool + guard proxy.
    # The guard wraps the vector/semantic tool entrypoints so a missing optional
    # dependency (qdrant_client / sentence_transformers) or an unreachable Qdrant
    # returns a STRUCTURED {status, reason, remediation} dict instead of leaking a
    # ModuleNotFoundError / traceback to the caller.
    try:
        from vector_health import (
            GuardedToolApp,
            _semantic_cache_precheck,
            _vector_precheck,
            register_vector_health_tools,
        )

        register_vector_health_tools(app)
        logger.info(
            "✅ Vector/semantic health tool integrated (vector_semantic_health)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Vector/semantic health tool integration skipped: {e}")
        GuardedToolApp = None  # type: ignore

    # Register Semantic Cache tools - LLM reasoning result caching with 30-40% hit rate
    try:
        from semantic_cache_tools import register_semantic_cache_tools

        cache_app = (
            GuardedToolApp(app, _semantic_cache_precheck)
            if GuardedToolApp is not None
            else app
        )
        register_semantic_cache_tools(cache_app)
        logger.info(
            "✅ Semantic Cache integrated - 30-40% hit rate, sub-50ms retrieval (guarded)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Semantic Cache integration skipped: {e}")

    # Register OmniMEM N-hop Graph Retrieval tools (OmniMEM-inspired, April 2026)
    try:
        from omnimem_nhop_tools import register_omnimem_nhop_tools

        register_omnimem_nhop_tools(app, DB_PATH)
        logger.info(
            "✅ OmniMEM N-hop graph retrieval integrated (distance-decaying relevance, set-union fusion)"
        )
    except Exception as e:
        logger.warning(f"⚠️  OmniMEM N-hop integration skipped: {e}")

    # Register semantic_recall: dense (Qdrant, embeddinggemma via local ollama
    # then the LAN host) fused with lexical search by RRF, degrading to whichever
    # path works. Deliberately NOT wrapped in GuardedToolApp: the vector precheck
    # would short-circuit the whole tool when the dense backend is down, but the
    # fused tool must fall back to lexical-only and say so.
    try:
        from semantic_vector_tools import register_semantic_vector_tools

        register_semantic_vector_tools(app, DB_PATH, memory_client.search_nodes)
        logger.info(
            "✅ semantic_recall integrated (fused dense + lexical RRF, local-first embedder)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Semantic vector recall integration skipped: {e}")

    # Register hybrid_recall: RRF (k=60) over search_nodes (lexical) and
    # semantic_recall (dense). Reports mode="hybrid" only when both answered.
    try:
        from hybrid_recall_tools import register_hybrid_recall_tools

        # Deliberately NOT wrapped in GuardedToolApp: the vector precheck would
        # short-circuit the whole tool when the dense backend is down, but
        # hybrid_recall must degrade to lexical-only instead.
        register_hybrid_recall_tools(app, DB_PATH, memory_client.search_nodes)
        logger.info("✅ hybrid_recall integrated (RRF k=60 over lexical + dense)")
    except Exception as e:
        logger.warning(f"⚠️  hybrid_recall integration skipped: {e}")

    # Register Layer 2 RLM distilled_strategies search tool + neural status access.
    try:
        from neural_controller.live_serving import (
            search_distilled_strategies as _search_distilled_strategies,
        )

        @app.tool()
        async def search_distilled_strategies(
            query: str = "",
            limit: int = 5,
            domain: str | None = None,
            min_score: float = 0.15,
            viewer_agent: str | None = None,
            scope: str | None = None,
        ) -> dict[str, Any]:
            """Search verified Layer 2 procedural recovery strategies distilled from action outcomes.

            Queries `distilled_strategies` (built nightly by the depth=1 RLM distiller)
            using read-only SQLite + domain/lexical overlap weighted by calibrated confidence,
            strictly enforcing `visibility IN ('cluster', 'public')` and optional scope filters.
            Pass an empty query to list the highest-confidence shared active strategies.

            Args:
                query: Error, command, or task description (empty string lists top strategies).
                limit: Max strategies to return (1..20, default 5).
                domain: Optional domain filter (e.g. 'git_ops', 'testing_pytest', 'ssh_cluster').
                min_score: Minimum relevance score when query is non-empty (default 0.15).
                viewer_agent: Optional scoped viewer identifier (recorded and enforced fail-closed).
                scope: Optional project scope filter matching search_nodes.
            """
            return await asyncio.to_thread(
                _search_distilled_strategies,
                DB_PATH,
                query,
                limit=limit,
                domain=domain,
                min_score=min_score,
                viewer_agent=viewer_agent,
                scope=scope,
            )

        logger.info(
            "✅ Layer 2 distilled_strategies tool integrated (search_distilled_strategies)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Layer 2 distilled_strategies tool skipped: {e}")

    # Register Layer 2 bounded depth=1 RLM cross-corpus scan escape hatch (`memory_deep_scan`).
    try:
        from neural_controller.deep_scan import run_memory_deep_scan as _run_memory_deep_scan

        @app.tool()
        async def memory_deep_scan(
            query: str,
            entity_type_prefix: str | None = None,
            name_contains: str | None = None,
            scope: str | None = None,
            since_days: int | None = None,
            max_entities: int = 200,
            max_subcalls: int = 12,
            use_llm: bool = True,
        ) -> dict[str, Any]:
            """Run a bounded depth=1 cross-corpus memory scan (RLM escape hatch).

            Use for exhaustive multi-entity synthesis or contradiction audits across
            dozens to hundreds of memories where top-k retrieval is too narrow. Exports
            the redacted, visibility-filtered slice (`cluster`/`public`) to
            `$MEMORY_WORK_TMP/em-deep-scan` (default `~/work-tmp/em-deep-scan`, mode
            `0600`) and runs at most `max_subcalls` (hard ceiling 20) bounded local
            Ollama map-reduce calls (or deterministic programmatic scan when
            `use_llm=False`).

            Args:
                query: Audit or synthesis question over the scoped memory slice.
                entity_type_prefix: Optional entity_type prefix filter (e.g. 'auto_memory/').
                name_contains: Optional case-insensitive substring filter on entity name.
                scope: Optional scope filter matching memory_scope.
                since_days: Optional recency filter in days.
                max_entities: Max eligible memories to scan (1..600, default 200).
                max_subcalls: Max bounded depth=1 Ollama subcalls (1..20, default 12).
                use_llm: Use local loopback Ollama map-reduce (True) or deterministic lexical scan (False).
            """
            return await asyncio.to_thread(
                _run_memory_deep_scan,
                DB_PATH,
                query,
                entity_type_prefix=entity_type_prefix,
                name_contains=name_contains,
                scope=scope,
                since_days=since_days,
                max_entities=max_entities,
                max_subcalls=max_subcalls,
                use_llm=use_llm,
            )

        logger.info("✅ Layer 2 RLM deep scan tool integrated (memory_deep_scan)")
    except Exception as e:
        logger.warning(f"⚠️  Layer 2 RLM deep scan tool skipped: {e}")

    # Register AtomMem upgrades (atomic facts, IDF keyword graph, residual-delta
    # verification, versioned temporal profiles — arXiv 2606.19847, added 2026-06-19).
    try:
        from atommem.tools import register_atommem_tools

        register_atommem_tools(app, DB_PATH)
        logger.info(
            "✅ AtomMem upgrades integrated (atomic-fact extraction, IDF keyword graph, "
            "residual-delta verify, versioned temporal profiles)"
        )
    except Exception as e:
        logger.warning(f"⚠️  AtomMem upgrades integration skipped: {e}")

    # Session evidence retention (the "never lose the road back to evidence"
    # layer): full tool outputs on disk, a compact navigable sketch in context.
    try:
        from session_evidence_tools import register_session_evidence_tools

        register_session_evidence_tools(app, DB_PATH)
        logger.info(
            "✅ Session evidence retention integrated (evidence_log/sketch/get/search/prune)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Session evidence retention integration skipped: {e}")

    # Governance: per-agent ACL + visibility tools (Phase D, 2026-08-05).
    try:
        from governance_tools import register_governance_tools

        register_governance_tools(app, DB_PATH)
        logger.info(
            "✅ Governance integrated (set/get visibility, owner, grant/revoke access)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Governance integration skipped: {e}")

    # Retrieval quality diagnostics (Phase G, 2026-08-05): explain quiet misses.
    try:
        from retrieval_diagnostics_tools import register_retrieval_diagnostics_tools

        register_retrieval_diagnostics_tools(app, memory_client)
        logger.info("✅ Retrieval diagnostics integrated (retrieval_diagnostics)")
    except Exception as e:
        logger.warning(f"⚠️  Retrieval diagnostics integration skipped: {e}")

    # Tier health + promotion (Phase H3, 2026-08-05).
    try:
        from tier_health_tools import register_tier_health_tools

        register_tier_health_tools(app, DB_PATH)
        logger.info(
            "✅ Tier health integrated (tier_health, promote_to_semantic/episodic)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Tier health integration skipped: {e}")

    # Knowledge assets: Wiki + CodeGraph (Phase E, 2026-08-05).
    try:
        from knowledge_wiki_tools import register_knowledge_wiki_tools
        from knowledge_codegraph_tools import register_knowledge_codegraph_tools

        register_knowledge_wiki_tools(app, DB_PATH)
        register_knowledge_codegraph_tools(app, DB_PATH)
        logger.info(
            "✅ Knowledge assets integrated (wiki_ingest/search, codegraph_index/callers/callees/impact)"
        )
    except Exception as e:
        logger.warning(f"⚠️  Knowledge assets integration skipped: {e}")

    # Memory-side injection guard (Phase H1, 2026-08-05).
    try:
        from ops.memory_injection_guard_tools import (
            register_memory_injection_guard_tools,
        )

        register_memory_injection_guard_tools(app, DB_PATH)
        logger.info("✅ Memory injection guard integrated (memory_injection_check)")
    except Exception as e:
        logger.warning(f"⚠️  Memory injection guard integration skipped: {e}")

    # Drift curation: temporal profiles backfill + contradiction surfacing (Phase H2).
    try:
        from curate_profiles_tools import register_curate_profiles_tools

        register_curate_profiles_tools(app, DB_PATH)
        logger.info("✅ Drift curation integrated (curate_profiles, profile_summary)")
    except Exception as e:
        logger.warning(f"⚠️  Drift curation integration skipped: {e}")

    # Cold-start backfill (Phase F, 2026-08-05): code + docs + transcripts.
    try:
        from backfill_tools import register_backfill_tools

        register_backfill_tools(app, DB_PATH)
        logger.info("✅ Cold-start backfill integrated (backfill)")
    except Exception as e:
        logger.warning(f"⚠️  Cold-start backfill integration skipped: {e}")

    # Run OmniMEM MAU migration (add modality + raw_data_pointer columns)
    try:
        with open_db(DB_PATH) as conn:
            cursor = conn.cursor()
            # Check if columns already exist before migrating
            cursor.execute("PRAGMA table_info(entities)")
            existing_cols = {row[1] for row in cursor.fetchall()}
            if "modality" not in existing_cols:
                migration_path = (
                    Path(__file__).parent / "migrations" / "005_omnimem_mau_fields.sql"
                )
                if migration_path.exists():
                    cursor.executescript(migration_path.read_text())
                    conn.commit()
                    logger.info(
                        "✅ OmniMEM MAU migration applied (modality + raw_data_pointer columns)"
                    )
                else:
                    logger.warning("⚠️  OmniMEM MAU migration file not found")
            else:
                logger.info("✅ OmniMEM MAU fields already present")
    except Exception as e:
        logger.warning(f"⚠️  OmniMEM MAU migration skipped: {e}")

    # (Removed 2026-11-12: a shim that wrapped app._call_tool_mcp to add
    # `anthropic/maxResultSizeChars` result meta. FastMCP 2.14.1 binds that
    # method into the low-level handler at construction, so rebinding the
    # attribute afterwards was never called; measured with an in-memory Client.
    # FastMCP's supported per-call route is returning ToolResult(meta=...)
    # from a tool; per-tool listing meta is set via tool.meta, as
    # _stamp_front_door_meta does.)

    # Phase 0 spine repair (2026-07-02): background vector sweeper. Catches
    # writers that bypass create_entities (memory_promotion.py direct sqlite,
    # consolidation jobs) and enforces the working-tier TTL. Fail-soft: an
    # import or startup failure logs and the daemon runs without it.
    try:
        from vector_write_indexer import start_sweeper

        start_sweeper()
    except Exception as _sweep_err:
        logger.warning(f"vector sweeper not started: {_sweep_err}")

    _run_transport()
