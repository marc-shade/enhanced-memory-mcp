#!/usr/bin/env python3
"""
Memory Database Service - Unix Socket Server for Concurrent Access

Provides lock-free concurrent access to the memory database for multiple
MCP servers and subagents via Unix socket.

Architecture:
- Listens on /tmp/memory-db.sock
- Handles JSON-RPC style requests
- Manages SQLite database with proper locking
- Supports create_entities, search_nodes, get_memory_status operations
"""

import asyncio
import json
import logging
import os
import signal
import sqlite3
import difflib
import sys
import hashlib
import re  # noqa: F401  — used by search_nodes FTS tokenisation
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from simhash_dedup import find_near_duplicate, near_dup_policy
import payload_codec
import write_gate
import secret_scrubber
import memory_sanitization
from typing import Dict, List, Any, Optional, Tuple

from socket_guard import SocketInUseError, claim_socket_path

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("memory-db-service")

# Configuration
SOCKET_PATH = os.environ.get("MEMORY_DB_SOCKET_PATH", "/tmp/memory-db.sock")
_DB_PATH_OVERRIDE = os.environ.get("ENHANCED_MEMORY_DB_PATH") or os.environ.get(
    "MEMORY_DB_PATH"
)
_DIR_OVERRIDE = os.environ.get("ENHANCED_MEMORY_DIR") or os.environ.get("MEMORY_DIR")
if _DB_PATH_OVERRIDE:
    DB_PATH = Path(os.path.expandvars(os.path.expanduser(_DB_PATH_OVERRIDE)))
    MEMORY_DIR = DB_PATH.parent
else:
    MEMORY_DIR = (
        Path(os.path.expandvars(os.path.expanduser(_DIR_OVERRIDE)))
        if _DIR_OVERRIDE
        else Path.home() / ".claude" / "enhanced_memories"
    )
    DB_PATH = MEMORY_DIR / "memory.db"

# Create directories
MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def _busy_timeout_ms() -> int:
    """SQLite busy timeout in ms (MEMORY_DB_BUSY_TIMEOUT_MS, default 15000)."""
    raw = os.environ.get("MEMORY_DB_BUSY_TIMEOUT_MS", "15000")
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"MEMORY_DB_BUSY_TIMEOUT_MS must be an integer, got {raw!r}")
    if value < 0:
        raise ValueError(f"MEMORY_DB_BUSY_TIMEOUT_MS must be >= 0, got {raw!r}")
    return value


def connect_db(db_path, *, set_wal: bool = False) -> sqlite3.Connection:
    """The single way this service opens the memory database.

    Other processes write the same file directly, so every connection waits on
    a lock (busy_timeout) instead of failing at once with "database is locked".
    WAL lets readers proceed during a write; the mode is stored in the file, so
    it is set once at startup (set_wal=True) rather than on every connection.
    """
    timeout_ms = _busy_timeout_ms()
    conn = sqlite3.connect(db_path, timeout=timeout_ms / 1000.0)
    conn.execute(f"PRAGMA busy_timeout = {int(timeout_ms)}")
    if set_wal:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        if str(mode).lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL")
    return conn


# Terms ignored by search_nodes(match="any"); they carry no retrieval signal
# and would otherwise make every observation a candidate.
_ANY_MATCH_STOPWORDS = frozenset(
    """a an and are as at be but by can did do does for from had has have how i if in
    into is it its me my no not of on or our should so than that the their them then
    there these they this to up was we were what when where which who why will with
    would you your""".split()
)


# What create_entities counts while it stores an entry. An entry that fails takes it back.
_OF_STORED_TEXTS = (
    "created",
    "updated",
    "observations_deduped",
    "observations_near_dup_stored",
    "observations_near_dup_skipped",
)


def _the_file_job_asks(cursor: sqlite3.Cursor, ticket: Any) -> bool:
    """Whether the job for the memory files sent this write: it puts a random ticket into the
    database file for the time of its call. A caller of the tools cannot do that."""
    known = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'file_job_tickets'"
    if not isinstance(ticket, str) or not cursor.execute(known).fetchone():
        return False
    held = cursor.execute("SELECT 1 FROM file_job_tickets WHERE ticket = ?", (ticket,))
    return held.fetchone() is not None


def _of_memory_file(entity_type: Any) -> bool:
    """Whether the job for the memory files (ops/reconcile_file_memories.py) owns this type."""
    return str(entity_type).startswith("auto_memory")


class MemoryDatabase:
    """Central memory database with concurrent access support"""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.init_database()

    def init_database(self):
        """Initialize SQLite database with all required tables"""
        # Whoever creates the file sets its mode. setup.sh no longer chmods a
        # database it did not create, so a new one has to be born 600 here
        # rather than inheriting the umask (0644 on a default macOS or Linux
        # account) and being tightened later, if anyone re-ran the installer.
        existed = os.path.exists(self.db_path)
        conn = connect_db(self.db_path, set_wal=True)
        if not existed:
            try:
                os.chmod(self.db_path, 0o600)
            except OSError as exc:
                logger.warning("could not chmod 600 %s: %s", self.db_path, exc)
        cursor = conn.cursor()

        # Entities table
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
                -- OmniMEM MAU fields. These MUST be here, not only in
                -- migrations/005: create_entities INSERTs both columns, so a
                -- database created without them rejects every write.
                modality TEXT DEFAULT 'text',
                raw_data_pointer TEXT,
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

        # Relations table. Historically only server.py created this (issue #6):
        # a database born from this class had no relations table, so the daemon
        # and any script importing MemoryDatabase directly failed with "no such
        # table" the first time relations were touched. Every creation path must
        # yield the same schema; DDL matches server.py exactly.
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

        # Create indexes for performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity_name ON entities(name)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_entity_type ON entities(entity_type)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity_tier ON entities(tier)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_entity "
            "ON observations(entity_id)"
        )

        # FTS5 index over observation content + sync triggers (issue #7). Only
        # migrations/phase0_spine_repair_2026_07.py used to create this, so a
        # database born here answered every content query with a well-formed
        # empty while name queries kept working -- indistinguishable from
        # "nothing stored" for the caller. DDL matches the phase0 migration;
        # the rebuild backfills the index when this runs against an existing
        # database that predates it.
        fts_exists = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE name='observations_fts'"
        ).fetchone()
        if not fts_exists:
            cursor.execute(
                """CREATE VIRTUAL TABLE observations_fts USING fts5(
                     content, content='observations', content_rowid='id')"""
            )
            cursor.execute(
                """CREATE TRIGGER obs_fts_ai AFTER INSERT ON observations BEGIN
                     INSERT INTO observations_fts(rowid, content) VALUES (new.id, new.content);
                   END"""
            )
            cursor.execute(
                """CREATE TRIGGER obs_fts_ad AFTER DELETE ON observations BEGIN
                     INSERT INTO observations_fts(observations_fts, rowid, content)
                     VALUES('delete', old.id, old.content);
                   END"""
            )
            cursor.execute(
                """CREATE TRIGGER obs_fts_au AFTER UPDATE ON observations BEGIN
                     INSERT INTO observations_fts(observations_fts, rowid, content)
                     VALUES('delete', old.id, old.content);
                     INSERT INTO observations_fts(rowid, content) VALUES (new.id, new.content);
                   END"""
            )
            cursor.execute(
                "INSERT INTO observations_fts(observations_fts) VALUES('rebuild')"
            )

        # Converge databases created before the OmniMEM columns were added to
        # the CREATE TABLE above. CREATE TABLE IF NOT EXISTS does nothing to an
        # existing table, so without this an older database keeps rejecting
        # every write. Previously only server.py ran this migration, which made
        # the daemon's writability depend on whether a server had ever started
        # against the same file -- and the documented start order is daemon
        # first.
        cursor.execute("PRAGMA table_info(entities)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        for column, ddl in (
            (
                "modality",
                "ALTER TABLE entities ADD COLUMN modality TEXT DEFAULT 'text'",
            ),
            (
                "raw_data_pointer",
                "ALTER TABLE entities ADD COLUMN raw_data_pointer TEXT",
            ),
        ):
            if column not in existing_cols:
                cursor.execute(ddl)
                logger.info("Added missing entities.%s column", column)

        # Converge to the full production entity schema and create the AGI and
        # versioning tables. Until 2026-08-25 a database born here had 14 of
        # the 40 entity columns and none of the AGI tables: 13 of 23 core tool
        # calls failed with "no such table/column" on a fresh install while
        # passing on any migrated store (measured through the MCP protocol).
        self._converge_entity_columns(cursor)
        self._converge_to_migration_ddl(cursor)
        self._apply_agi_migrations(cursor)
        self._ensure_version_tables(cursor)
        write_gate.ensure_tables(cursor)
        write_gate.ensure_trust_column(cursor)

        conn.commit()
        conn.close()
        self._ensure_search_log_tables()
        logger.info(f"Database initialized at {self.db_path}")

    # Columns the production store carries beyond the CREATE TABLE above, with
    # the defaults the migrations that introduced them used. Idempotent.
    _ENTITY_EXTRA_COLUMNS = (
        ("emotional_valence", "REAL DEFAULT 0.0"),
        ("arousal_level", "REAL DEFAULT 0.0"),
        ("salience_score", "REAL DEFAULT 0.5"),
        ("emotional_tags", "TEXT DEFAULT '[]'"),
        ("is_action", "BOOLEAN DEFAULT 0"),
        ("action_outcome_id", "INTEGER"),
        ("action_success", "REAL"),
        ("causally_linked_to", "INTEGER"),
        ("causal_confidence", "REAL"),
        ("l_score", "REAL DEFAULT 0.5"),
        ("reasoning_quality", "REAL DEFAULT 0.5"),
        ("source_chain", "TEXT"),
        ("derivation_depth", "INTEGER DEFAULT 0"),
        ("compaction_level", "INTEGER DEFAULT 0"),
        ("pinned", "INTEGER DEFAULT 0"),
        ("compacted_at", "TIMESTAMP"),
        ("compacted_summary", "TEXT"),
        ("integrity_signature", "TEXT"),
        ("integrity_algorithm", "TEXT"),
        ("integrity_signed_at", "TIMESTAMP"),
        ("integrity_signed_by", "TEXT"),
        ("integrity_status", "TEXT DEFAULT 'unsigned'"),
        ("integrity_verified_at", "TIMESTAMP"),
        ("archived_at", "TIMESTAMP"),
        ("vector_indexed_at", "TIMESTAMP"),
        ("valid_until", "TIMESTAMP"),
        ("superseded_by", "INTEGER"),
        ("trust_rank", "INTEGER NOT NULL DEFAULT 2"),
    )

    def _converge_entity_columns(self, cursor) -> None:
        cursor.execute("PRAGMA table_info(entities)")
        have = {row[1] for row in cursor.fetchall()}
        for column, ddl in self._ENTITY_EXTRA_COLUMNS:
            if column not in have:
                try:
                    cursor.execute(f"ALTER TABLE entities ADD COLUMN {column} {ddl}")
                    logger.info("Added missing entities.%s column", column)
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise

    _AGI_MIGRATIONS = (
        "001_agi_phase1_foundation.sql",
        "002_agi_phase2_temporal_reasoning.sql",
        "003_agi_phase3_emotional_associative.sql",
        "004_agi_phase4_metacognition.sql",
        # add_agi_tables.sql was an older duplicate of 001-004 (different
        # action_outcomes shape, a table where 004 has a view); removed 2026-08-26.
    )

    def _apply_agi_migrations(self, cursor) -> None:
        """Create the AGI tables (identity, actions, causal, emotional, metacognition).

        Statement by statement: the files mix CREATE TABLE IF NOT EXISTS with
        ALTER TABLE ADD COLUMN, and a duplicate column must not abort the
        rest. Anything already present is skipped silently; any other error
        is logged with the statement so it cannot hide.
        """
        mig_dir = Path(__file__).resolve().parent / "migrations"
        for fname in self._AGI_MIGRATIONS:
            path = mig_dir / fname
            if not path.exists():
                continue
            # Split with sqlite's own parser: trigger bodies contain "BEGIN ...
            # END;" and a naive split on ";" fed half-statements to execute()
            # (measured 2026-08-26: "incomplete input" on every node start).
            buf = ""
            for line in path.read_text().splitlines():
                if line.strip().startswith("--"):
                    continue
                buf += line + "\n"
                if not sqlite3.complete_statement(buf):
                    continue
                stmt, buf = buf.strip(), ""
                if not stmt or stmt.rstrip(";").strip().upper() in ("BEGIN", "BEGIN TRANSACTION", "COMMIT", "END TRANSACTION"):
                    continue
                try:
                    cursor.execute(stmt)
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if "duplicate column" in msg or "already exists" in msg:
                        continue
                    logger.warning("migration %s: %s -- %s", fname, exc, stmt[:80])

    def _converge_to_migration_ddl(self, cursor) -> None:
        """Add columns a migration's CREATE TABLE declares but an older table lacks.

        Tables created by earlier code with a different shape (fedora's
        reasoning_strategies, 2026-08-26: usage_count/effective_contexts
        instead of strategy_description/applicable_contexts/...) make every
        tool that follows the migration's shape fail with "no such column".
        Each CREATE TABLE IF NOT EXISTS is materialised in a scratch
        in-memory database and its PRAGMA table_info compared with the real
        table; missing columns are added with the declared type and default.
        Columns are only ever added, never dropped or retyped.
        """
        mig_dir = Path(__file__).resolve().parent / "migrations"
        scratch = sqlite3.connect(":memory:")
        try:
            for fname in self._AGI_MIGRATIONS:
                path = mig_dir / fname
                if not path.exists():
                    continue
                buf = ""
                for line in path.read_text().splitlines():
                    if line.strip().startswith("--"):
                        continue
                    buf += line + "\n"
                    if not sqlite3.complete_statement(buf):
                        continue
                    stmt, buf = buf.strip(), ""
                    if not stmt.upper().startswith("CREATE TABLE"):
                        continue
                    try:
                        scratch.execute(stmt)
                    except sqlite3.OperationalError:
                        continue
            for (name,) in scratch.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall():
                real = cursor.execute(f"PRAGMA table_info({name})").fetchall()
                if not real:
                    continue  # table absent: the migration step creates it whole
                have = {r[1] for r in real}
                for _cid, col, ctype, _nn, dflt, pk in scratch.execute(
                    f"PRAGMA table_info({name})"
                ).fetchall():
                    if col in have or pk:
                        continue
                    ddl = f'ALTER TABLE {name} ADD COLUMN "{col}" {ctype or ""}'
                    if dflt is not None:
                        ddl += f" DEFAULT {dflt}"
                    try:
                        cursor.execute(ddl)
                        logger.info("Added missing %s.%s column (migration shape)", name, col)
                    except sqlite3.OperationalError as exc:
                        logger.warning("could not add %s.%s: %s", name, col, exc)
        finally:
            scratch.close()

    def _ensure_search_log_tables(self) -> None:
        """Create the tables of the search log, so that the first search is logged too.

        Until 2026-12-31 the service left that to `ops/retrieval_log.py` and the citation job. A
        store on a node without them (music) answered searches and logged none of them.
        A search does not need its log, so a failure here is told and does not stop the start.
        It comes after the commit of the main tables: it uses a connection of its own.
        """
        try:
            from ops.retrieval_log import init_schema

            init_schema(str(self.db_path))
        except Exception as exc:
            logger.warning(
                "search log not complete (%s: %s); searches answer, but may not be logged",
                type(exc).__name__,
                exc,
            )

    def _ensure_version_tables(self, cursor) -> None:
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS memory_versions (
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
            )"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS memory_branches (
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
            )"""
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_versions_entity ON memory_versions(entity_id)"
        )

    def _record_version(self, cursor, entity_id: int, compressed: bytes, entity_data: Dict[str, Any], message: str) -> int:
        """Append a version row for this write and return its number.

        Before 2026-08-25 nothing on the write path created versions: the
        11,944 rows in the production table were all a one-off "backfill v1",
        no entity had two versions, and memory_diff could never return a diff
        (it needs two rows) while memory_branch/memory_revert reported "No
        current version". Now every create writes v1 and every content change
        writes v(n+1) with a unified diff against the previous version.
        """
        row = cursor.execute(
            "SELECT current_branch FROM entities WHERE id = ?", (entity_id,)
        ).fetchone()
        branch = (row[0] if row and row[0] else "main")
        prev = cursor.execute(
            """SELECT version_number, compressed_data FROM memory_versions
               WHERE entity_id = ? AND branch_name = ?
               ORDER BY version_number DESC LIMIT 1""",
            (entity_id, branch),
        ).fetchone()
        new_number = (prev[0] + 1) if prev else 1
        diff_text = None
        if prev:
            try:
                old_str = json.dumps(self._decompress_data(prev[1]), indent=2, default=str, sort_keys=True)
                new_str = json.dumps(entity_data, indent=2, default=str, sort_keys=True)
                diff_text = "".join(
                    difflib.unified_diff(
                        old_str.splitlines(keepends=True),
                        new_str.splitlines(keepends=True),
                        fromfile=f"v{prev[0]}",
                        tofile=f"v{new_number}",
                    )
                )
            except Exception as exc:  # a bad old blob must not block the write
                diff_text = f"(diff unavailable: {exc})"
        cursor.execute(
            "UPDATE memory_versions SET is_current = 0 WHERE entity_id = ? AND branch_name = ?",
            (entity_id, branch),
        )
        cursor.execute(
            """INSERT INTO memory_versions
               (entity_id, version_number, compressed_data, diff_from_previous,
                commit_message, author, is_current, branch_name)
               VALUES (?, ?, ?, ?, ?, 'memory-db', 1, ?)""",
            (entity_id, new_number, compressed, diff_text, message, branch),
        )
        cursor.execute(
            "UPDATE entities SET current_version = ? WHERE id = ?", (new_number, entity_id)
        )
        return new_number

    def _compress_data(self, data: Any) -> bytes:
        """Serialize as JSON, then zlib-compress (rules/security.md: JSON only
        for new data). `default=str` keeps datetime/Path/set values writable."""
        return payload_codec.encode_payload(data)

    def _decompress_data(self, compressed: bytes) -> Any:
        """Decode any historical encoding (zlib+json, gzip+json, plain text,
        NULL, and legacy zlib+pickle through a no-globals unpickler; see
        payload_codec). A pickled row raises LegacyPickleError once
        ENHANCED_MEMORY_LEGACY_PICKLE=0, never a silent empty result."""
        return payload_codec.decode_payload(compressed)

    def _calculate_checksum(self, data: bytes) -> str:
        """Calculate SHA-256 checksum"""
        return hashlib.sha256(data).hexdigest()

    def create_entities(
        self,
        entities: List[Dict[str, Any]],
        origin: Any = None,
    ) -> Dict[str, Any]:
        """Create or update entities in the database.

        origin: provenance of the write (str agent, or dict agent/session/
        channel), request-wide; an entity's own `origin` key overrides it.
        Absent origin is recorded as agent='unknown'. A NEW entity of a gated
        type (write_gate) that is a near-duplicate of a live same-family entity
        is absorbed into it, not stored; see results["absorbed"]. A different text
        shows a hidden entity again: `shown_again` says why it was hidden. A stored
        entity that search_nodes still does not show has the reason under `hidden`.

        A write adds its texts to the rows of the entity. With the key
        `replace_observations` they take the place of the former rows, in the transaction
        of the write: a write that fails or is refused leaves every row. `replaced` in the
        result counts the rows that went, and its absence tells the caller of an older
        service that none went. "always" replaces. "if_new" does not touch a hidden entity
        that had these texts before, because it can hold a newer text: the entity is then
        in results["kept"], not in results["results"]. So is an entity in quarantine, and one
        that a program gave another type than `auto_memory...`. Only the job for the memory
        files (ops/reconcile_file_memories.py) can use the key: without the job's ticket
        under `replace_ticket` the write of that entity fails.

        Opt-in source trust lock (user 3 > tool 2 > assistant 1, default OFF via
        `ENHANCED_MEMORY_TRUST_LOCK=0`): `trust_rank` is derived from
        caller-supplied `origin` and `entityType` (never from caller JSON
        `trust_rank` fields). When enabled, updates to an existing entity
        are refused if `incoming_rank < existing_rank`.
        """
        conn = connect_db(self.db_path)
        cursor = conn.cursor()
        write_gate.ensure_tables(cursor)
        write_gate.ensure_trust_column(cursor)
        gate_on = write_gate.gate_enabled()
        gate_prefixes = write_gate.gate_prefixes()
        gate_distance = write_gate.gate_max_distance()
        trust_lock_on = write_gate.trust_lock_enabled()

        # `success` is decided AFTER the loop from the failure count, never
        # assumed here. It previously stayed True even when every entity failed,
        # so a caller was told the write worked while nothing was stored.
        results = {
            "success": False,
            "created": 0,
            "updated": 0,
            "failed": 0,
            "count": 0,
            "observations_deduped": 0,
            "observations_near_dup_stored": 0,
            "observations_near_dup_skipped": 0,
            "near_duplicates": [],
            "absorbed": [],
            "absorbed_count": 0,
            "secrets_redacted_count": 0,
            "secrets_blocked_count": 0,
            "secret_redactions": [],
            "trust_lock_blocked_count": 0,
            "results": [],
            "errors": [],
        }

        try:
            # Nobody may hide an entry between the look at its marks and the write.
            conn.commit()
            cursor.execute("BEGIN IMMEDIATE")
            for entity in entities:
                counts = {key: n for key, n in results.items() if key in _OF_STORED_TEXTS}
                near_duplicates = len(results["near_duplicates"])
                cursor.execute("SAVEPOINT one_entity")
                try:
                    scrubbed_entity, secret_hits = secret_scrubber.scrub_entity(entity)
                    if secret_hits:
                        if scrubbed_entity is None:
                            write_gate.bump(cursor, "secrets_blocked")
                            results["secrets_blocked_count"] += 1
                            results["failed"] += 1
                            results["secret_redactions"].append(
                                {
                                    "name": entity.get("name"),
                                    "action": "blocked",
                                    "hits": secret_hits,
                                }
                            )
                            results["errors"].append(
                                f"Entity '{entity.get('name')}' blocked by secret_scrubber "
                                f"({', '.join(sorted({h['pattern'] for h in secret_hits}))})"
                            )
                            continue
                        write_gate.bump(cursor, "secrets_redacted")
                        results["secrets_redacted_count"] += 1
                        results["secret_redactions"].append(
                            {
                                "name": scrubbed_entity.get("name"),
                                "action": "redacted",
                                "hits": secret_hits,
                            }
                        )
                        entity = scrubbed_entity

                    name = entity.get("name")
                    entity_type = entity.get("entityType", "general")
                    observations = memory_sanitization.clean_observations(
                        entity.get("observations", [])
                    )
                    ent_origin = write_gate.normalize_origin(
                        entity.get("origin", origin)
                    )
                    incoming_trust = write_gate.resolve_trust_rank(
                        ent_origin,
                        entity_type,
                    )

                    # MAU fields (OmniMEM: modality + raw data pointer)
                    replace = entity.get("replace_observations")
                    if replace not in (None, "always", "if_new"):
                        raise ValueError(f"unknown replace_observations: {replace!r}")
                    if replace and not _the_file_job_asks(cursor, entity.get("replace_ticket")):
                        raise ValueError("replace_observations is only for the job for the memory files")
                    modality = entity.get("modality", "text")
                    raw_data_pointer = entity.get("raw_data_pointer")

                    # Compress entity data (JSON + zlib)
                    entity_data = {
                        "name": name,
                        "type": entity_type,
                        "observations": observations,
                    }
                    compressed = self._compress_data(entity_data)
                    original_size = len(json.dumps(entity_data, default=str).encode("utf-8"))
                    compressed_size = len(compressed)
                    compression_ratio = (
                        compressed_size / original_size if original_size > 0 else 1.0
                    )
                    checksum = self._calculate_checksum(compressed)

                    # Check if entity exists
                    cursor.execute(
                        "SELECT id, checksum, COALESCE(trust_rank, 2), COALESCE(entity_type, '') "
                        "FROM entities WHERE name = ?",
                        (name,),
                    )
                    existing = cursor.fetchone()
                    shown_again = None

                    # Write gate: only for a NEW entity of an auto-generated
                    # type family. An absorbed write stores nothing; the
                    # absorbing entity records the reinforcement.
                    family = (
                        write_gate.family_of(entity_type, gate_prefixes)
                        if gate_on and not existing
                        else None
                    )
                    if family is not None:
                        hit = write_gate.find_absorber(
                            cursor, family, observations, gate_distance
                        )
                        if hit is not None:
                            absorber_id, absorber_name, distance = hit
                            reinforced = write_gate.reinforce(cursor, absorber_id)
                            write_gate.bump(cursor, "gate_absorbed")
                            write_gate.record_origin(
                                cursor, absorber_id, "absorbed", ent_origin
                            )
                            results["absorbed_count"] += 1
                            results["absorbed"].append(
                                {
                                    "name": name,
                                    "absorbed_by": absorber_name,
                                    "absorbed_by_id": absorber_id,
                                    "distance": distance,
                                    "max_distance": gate_distance,
                                    "reinforcement_count": reinforced,
                                }
                            )
                            continue
                        write_gate.bump(cursor, "gate_passed")

                    if existing:
                        existing_trust = int(existing[2])
                        if trust_lock_on and not write_gate.write_rank_permits_update(
                            incoming_trust, existing_trust
                        ):
                            write_gate.bump(cursor, "trust_lock_blocks")
                            results["trust_lock_blocked_count"] += 1
                            results["failed"] += 1
                            inc_lbl = write_gate.TRUST_LABELS.get(
                                incoming_trust, str(incoming_trust)
                            )
                            ext_lbl = write_gate.TRUST_LABELS.get(
                                existing_trust, str(existing_trust)
                            )
                            results["errors"].append(
                                {
                                    "name": name,
                                    "error": (
                                        f"SourceTrustError: write refused for '{name}' "
                                        f"(incoming {inc_lbl}={incoming_trust} < "
                                        f"existing {ext_lbl}={existing_trust})"
                                    ),
                                }
                            )
                            continue

                        effective_trust = max(
                            write_gate.rank_to_keep(existing_trust, existing[3]), incoming_trust
                        )
                        shown_again = write_gate.comes_back(
                            cursor, existing[0], observations
                        )
                        keeps = None
                        if replace and not _of_memory_file(existing[3]):
                            keeps = f"its type is {existing[3]!r} now, so it is not the file's any more"
                        elif replace == "always":
                            if "in quarantine" in write_gate.hiding_marks(cursor, existing[0]):
                                keeps = "it is in quarantine"
                        elif replace and not shown_again:
                            hidden = write_gate.hidden_reason(cursor, existing[0])
                            keeps = hidden and f"{hidden}, and it had this text before"
                        if keeps:
                            results.setdefault("kept", []).append(
                                {"name": name, "id": existing[0], "reason": keeps}
                            )
                            continue
                        # Update existing entity
                        cursor.execute(
                            """
                            UPDATE entities
                            SET entity_type = ?, compressed_data = ?, original_size = ?,
                                compressed_size = ?, compression_ratio = ?, checksum = ?,
                                modality = ?, raw_data_pointer = ?, trust_rank = ?,
                                last_accessed = CURRENT_TIMESTAMP,
                                current_version = current_version + 1
                            WHERE name = ?
                        """,
                            (
                                entity_type,
                                compressed,
                                original_size,
                                compressed_size,
                                compression_ratio,
                                checksum,
                                modality,
                                raw_data_pointer,
                                effective_trust,
                                name,
                            ),
                        )
                        results["updated"] += 1
                        entity_id = existing[0]
                        write_gate.record_origin(cursor, entity_id, "update", ent_origin)
                        # observations may change below; drop the stale
                        # fingerprint so the gate recomputes it lazily
                        cursor.execute(
                            "DELETE FROM entity_fingerprint WHERE entity_id = ?",
                            (entity_id,),
                        )
                        if existing[1] != checksum:
                            self._record_version(
                                cursor, entity_id, compressed, entity_data,
                                "update via create_entities",
                            )
                    else:
                        effective_trust = incoming_trust
                        # Create new entity
                        cursor.execute(
                            """
                            INSERT INTO entities
                            (name, entity_type, compressed_data, original_size, compressed_size,
                             compression_ratio, checksum, modality, raw_data_pointer, trust_rank)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                            (
                                name,
                                entity_type,
                                compressed,
                                original_size,
                                compressed_size,
                                compression_ratio,
                                checksum,
                                modality,
                                raw_data_pointer,
                                effective_trust,
                            ),
                        )
                        results["created"] += 1
                        entity_id = cursor.lastrowid
                        self._record_version(
                            cursor, entity_id, compressed, entity_data, "create"
                        )
                        write_gate.record_origin(cursor, entity_id, "create", ent_origin)
                        if family is not None:
                            write_gate.record_fingerprint(
                                cursor, entity_id, family, observations
                            )

                    # Store observations. Exact-content duplicates are skipped
                    # (issue #8): re-importing an unchanged entity used to
                    # append its observations again, so an idempotent-looking
                    # seed import multiplied rows (measured: 3 imports of a
                    # 32-entity seed = 3 identical copies of every row) and
                    # skewed FTS relevance toward whatever was re-imported.
                    # Genuinely new observations on an existing entity still
                    # append; the check also holds within one batch because
                    # earlier inserts in this transaction are visible to it.
                    # NEAR-duplicates (re-worded re-imports) are detected via
                    # simhash against this entity's existing rows. Default
                    # policy REPORTS them and inserts anyway -- a correction
                    # is indistinguishable from a reword at this layer, and
                    # silently dropping corrections is the one behavior a
                    # memory store must never have (see simhash_dedup.py for
                    # the measured distance bands and the 62Gi precedent).
                    # ENHANCED_MEMORY_NEAR_DUP_POLICY=skip opts an import
                    # pipeline into dropping them.
                    dup_policy = near_dup_policy()
                    if replace:
                        replaced = cursor.execute(
                            "DELETE FROM observations WHERE entity_id = ?", (entity_id,)
                        ).rowcount
                    existing_texts = [
                        r[0]
                        for r in cursor.execute(
                            "SELECT content FROM observations WHERE entity_id = ?",
                            (entity_id,),
                        )
                    ]
                    for obs in observations:
                        if obs in existing_texts:
                            results["observations_deduped"] += 1
                            continue
                        near = find_near_duplicate(obs, existing_texts)
                        if near is not None:
                            detail = {
                                "entity": name,
                                "new": obs[:120],
                                "resembles": near[0][:120],
                                "distance": near[1],
                                "action": "skipped"
                                if dup_policy == "skip"
                                else "stored",
                            }
                            if len(results["near_duplicates"]) < 20:
                                results["near_duplicates"].append(detail)
                            if dup_policy == "skip":
                                results["observations_near_dup_skipped"] += 1
                                continue
                            results["observations_near_dup_stored"] += 1
                        cursor.execute(
                            """
                            INSERT INTO observations (entity_id, content)
                            VALUES (?, ?)
                        """,
                            (entity_id, obs),
                        )
                        existing_texts.append(obs)

                    stored = {
                        "name": name,
                        "id": entity_id,
                        "trust_rank": effective_trust,
                        "compression_ratio": f"{compression_ratio:.2%}",
                    }
                    if replace:
                        stored["replaced"] = replaced
                    if shown_again:
                        write_gate.show_again(cursor, entity_id)
                        stored["shown_again"] = shown_again
                    hidden = write_gate.hidden_reason(cursor, entity_id)
                    if hidden:
                        stored["hidden"] = hidden
                    results["results"].append(stored)

                except Exception as e:
                    logger.error(f"Failed to create entity: {e}")
                    if not conn.in_transaction:
                        raise  # SQLite undid the whole call, for example on a full disk
                    # Half stored, it would be an old text when it is written again.
                    cursor.execute("ROLLBACK TO one_entity")
                    results.update(counts)
                    del results["near_duplicates"][near_duplicates:]
                    results["failed"] += 1
                    results["errors"].append(
                        {"name": entity.get("name"), "error": str(e)}
                    )
                finally:
                    if conn.in_transaction:
                        cursor.execute("RELEASE one_entity")

            results["count"] = results["created"] + results["updated"]
            # A partial write is not a success. Any failure makes the whole call
            # unsuccessful so the caller cannot read `success` and move on.
            results["success"] = results["failed"] == 0
            if not results["success"]:
                results["error"] = (
                    f"{results['failed']} of {len(entities)} entities failed to store"
                )
            conn.commit()
            return results

        except Exception as e:
            conn.rollback()
            logger.error(f"Error in create_entities: {e}")
            return {
                "success": False,
                "error": str(e),
                "created": 0,
                "failed": len(entities),
                "count": 0,
            }
        finally:
            conn.close()

    def _ensure_governance_tables(self) -> None:
        """Create the entity_visibility/entity_acl sidecar tables if absent.

        Self-contained mirror of memory_federation/visibility.py so this socket
        service does not import from intelligent-agents/. The MCP server creates
        the same tables via governance_tools; the CREATE IF NOT EXISTS here makes
        the search-time ACL filter robust even if governance tools never ran.
        """
        conn = connect_db(self.db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entity_visibility (
                    entity_id  INTEGER PRIMARY KEY,
                    visibility TEXT    NOT NULL
                        CHECK (visibility IN ('private', 'cluster', 'public')),
                    owner_agent TEXT,
                    set_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    set_by     TEXT,
                    FOREIGN KEY (entity_id) REFERENCES entities(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entity_acl (
                    entity_id  INTEGER NOT NULL,
                    agent_id   TEXT    NOT NULL,
                    access     TEXT    DEFAULT 'read',
                    granted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (entity_id, agent_id),
                    FOREIGN KEY (entity_id) REFERENCES entities(id)
                )
                """
            )
            cols = {
                r[1]
                for r in conn.execute("PRAGMA table_info(entity_visibility)").fetchall()
            }
            if "owner_agent" not in cols:
                conn.execute(
                    "ALTER TABLE entity_visibility ADD COLUMN owner_agent TEXT"
                )
            conn.commit()
        finally:
            conn.close()

    def search_nodes(
        self,
        query: str,
        limit: int = 10,
        viewer_agent: Optional[str] = None,
        scope: Optional[str] = None,
        match: str = "all",
        count_access: bool = False,
        session_id: Optional[str] = None,
        session_id_source: Optional[str] = None,
        record_telemetry: bool = True,
    ) -> Dict[str, Any]:
        """Search for entities matching the query.

        match="all" (default) requires every query term in one observation.
        match="any" is for natural-language questions: stopwords and one- or
        two-letter terms are dropped and the rest are OR-ed, so bm25 ranks
        observations by how many and how rare the matched terms are. With
        "all", a full sentence matched nothing (measured 2026-11-12: 0 lexical
        hits for 8 of 8 question-style queries).

        count_access=False (default): a search hit is a read and does not touch
        access_count / last_accessed, so those columns stop mixing "was
        retrieved" with "was used". Callers that want the old behavior opt in
        per request (wire param `count_access`). Note the name/type fallback
        in this method orders by access_count, so with counting off that
        ordering reflects history only.

        viewer_agent scopes results fail-closed: a viewer sees only PUBLIC/CLUSTER
        entities plus PRIVATE ones they own or are granted. When viewer_agent is
        None, no ACL filtering is applied (orchestrator/system view).

        scope restricts results to one project (memory_scope table, populated by
        hooks/memory_promotion.py from the memory file's subdirectory). Added
        2026-08-09 alongside the folder split: 'cfgi', 'arc-agi3', 'harness',
        'hardware', 'research', 'ops', 'kre', 'business', or 'global' for
        top-level files.

        The filter is applied in SQL, inside both query branches, BEFORE LIMIT.
        Filtering the result set afterwards would have been a few lines shorter
        and wrong: asking for 10 rows and then discarding the out-of-scope ones
        returns 2 results for a small project while claiming to be a top-10, and
        the caller cannot tell a scope with little content from a scope whose
        content sorted below the cut.
        """
        conn = connect_db(self.db_path)
        cursor = conn.cursor()

        try:
            if viewer_agent:
                self._ensure_governance_tables()

            # A filter that cannot filter must say so. If scope is requested and
            # the table is absent, returning unfiltered results would look like a
            # scoped search that found everything, which is the failure mode this
            # whole store keeps hitting: a well-formed answer to a question that
            # was never asked. Error out instead.
            if scope is not None:
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scope):
                    return {
                        "success": False,
                        "error": f"invalid scope {scope!r}: expected [A-Za-z0-9_-]{{1,64}}",
                    }
                if not hasattr(self, "_has_memory_scope"):
                    self._has_memory_scope = bool(
                        cursor.execute(
                            "SELECT 1 FROM sqlite_master "
                            "WHERE type='table' AND name='memory_scope'"
                        ).fetchone()
                    )
                if not self._has_memory_scope:
                    return {
                        "success": False,
                        "error": (
                            "scope filtering requested but the memory_scope table "
                            "does not exist; run hooks/memory_promotion.py to build it"
                        ),
                    }
                # An unknown scope is a typo, not an empty project. Returning
                # zero rows for `scope='arcagi3'` is a well-formed answer to a
                # question nobody asked, and the caller reads it as "this project
                # has nothing about X" rather than "that project does not exist".
                # Cheap to distinguish, so distinguish it.
                known = {
                    r[0]
                    for r in cursor.execute("SELECT DISTINCT scope FROM memory_scope")
                }
                if scope not in known:
                    return {
                        "success": False,
                        "error": f"unknown scope {scope!r}",
                        "known_scopes": sorted(known),
                    }
            # Schema-compat: only filter archived rows when the column exists.
            # Detected once and cached on the instance, so the service still
            # runs against a DB predating the archived_at column.
            if not hasattr(self, "_has_archived_at"):
                self._has_archived_at = any(
                    r[1] == "archived_at"
                    for r in cursor.execute("PRAGMA table_info(entities)").fetchall()
                )
            # Bi-temporal filter (Phase 2.2, 2026-07-02): superseded facts are
            # history, not current state — excluded from search the same way
            # archived rows are. Same schema-compat guard pattern.
            if not hasattr(self, "_has_superseded_by"):
                self._has_superseded_by = any(
                    r[1] == "superseded_by"
                    for r in cursor.execute("PRAGMA table_info(entities)").fetchall()
                )

            # Parenthesize the OR so the AND filter binds to the whole match,
            # not just the entity_type branch (SQL AND > OR precedence).
            #
            # QUARANTINE & ARCHIVE TIERS: the benchmark-fixture-pollution
            # incident (2026-07-24) moved 1,351 fabricated "user facts" to
            # tier='quarantine' without setting archived_at; rows can also sit
            # in tier='archive' with archived_at IS NULL. Exclude both tiers in
            # every SQL branch before LIMIT so lexical recall agrees with dense
            # recall and never admits hidden tiers.
            #
            # Built with an explicit table prefix rather than a string replace:
            # the FTS branch aliases entities as `e`, and the previous
            # `.replace("archived_at", "e.archived_at")` left superseded_by
            # unqualified, which resolved correctly only by accident of the
            # subquery's column names.
            # Parameterized visibility/scope/archive/supersession search helpers.
            # Every query uses static SQL + bound named parameters (`:scope`, `:viewer`)
            # with zero string interpolation.
            has_scope = scope is not None
            has_viewer = bool(viewer_agent)
            full_cols = bool(self._has_archived_at and self._has_superseded_by)

            def _legacy_filter(
                raw_rows: List[Tuple[Any, ...]],
            ) -> List[Tuple[Any, ...]]:
                if not raw_rows or (not has_scope and not has_viewer):
                    return raw_rows
                allowed_names: Optional[set] = None
                if has_scope:
                    allowed_names = {
                        r[0]
                        for r in cursor.execute(
                            "SELECT entity_name FROM memory_scope WHERE scope = ?",
                            (scope,),
                        ).fetchall()
                    }
                allowed_ids: Optional[set] = None
                if has_viewer:
                    vis_ids = {
                        r[0]
                        for r in cursor.execute(
                            "SELECT entity_id FROM entity_visibility "
                            "WHERE visibility IN ('cluster', 'public') "
                            "OR (visibility = 'private' AND owner_agent = ?)",
                            (viewer_agent,),
                        ).fetchall()
                    }
                    acl_ids = {
                        r[0]
                        for r in cursor.execute(
                            "SELECT entity_id FROM entity_acl WHERE agent_id = ?",
                            (viewer_agent,),
                        ).fetchall()
                    }
                    allowed_ids = vis_ids | acl_ids
                out_rows = []
                for rr in raw_rows:
                    if allowed_names is not None and rr[1] not in allowed_names:
                        continue
                    if allowed_ids is not None and rr[0] not in allowed_ids:
                        continue
                    out_rows.append(rr)
                return out_rows

            def _run_fts(fts_q: str) -> List[Tuple[Any, ...]]:
                params = {
                    "q": fts_q,
                    "scope": scope,
                    "viewer": viewer_agent,
                    "limit": limit,
                }
                if full_cols:
                    if has_scope and has_viewer:
                        return cursor.execute(
                            """
                            SELECT e.id, e.name, e.entity_type, e.compressed_data,
                                   e.compression_ratio, e.access_count, e.created_at,
                                   e.last_accessed, e.tier, sub.rank
                            FROM (
                                SELECT o.entity_id AS eid,
                                       MIN(observations_fts.rank) AS rank
                                FROM observations_fts
                                JOIN observations o ON o.id = observations_fts.rowid
                                WHERE observations_fts MATCH :q
                                GROUP BY o.entity_id
                            ) sub
                            JOIN entities e ON e.id = sub.eid
                            WHERE e.archived_at IS NULL
                              AND e.superseded_by IS NULL
                              AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                              AND EXISTS (
                                  SELECT 1 FROM memory_scope ms
                                  WHERE ms.entity_name = e.name AND ms.scope = :scope
                              )
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = e.id
                                        AND ev.visibility IN ('cluster', 'public')
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = e.id
                                        AND ev.visibility = 'private'
                                        AND ev.owner_agent = :viewer
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_acl acl
                                      WHERE acl.entity_id = e.id
                                        AND acl.agent_id = :viewer
                                  )
                              )
                            ORDER BY sub.rank
                            LIMIT :limit
                            """,
                            params,
                        ).fetchall()
                    if has_scope:
                        return cursor.execute(
                            """
                            SELECT e.id, e.name, e.entity_type, e.compressed_data,
                                   e.compression_ratio, e.access_count, e.created_at,
                                   e.last_accessed, e.tier, sub.rank
                            FROM (
                                SELECT o.entity_id AS eid,
                                       MIN(observations_fts.rank) AS rank
                                FROM observations_fts
                                JOIN observations o ON o.id = observations_fts.rowid
                                WHERE observations_fts MATCH :q
                                GROUP BY o.entity_id
                            ) sub
                            JOIN entities e ON e.id = sub.eid
                            WHERE e.archived_at IS NULL
                              AND e.superseded_by IS NULL
                              AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                              AND EXISTS (
                                  SELECT 1 FROM memory_scope ms
                                  WHERE ms.entity_name = e.name AND ms.scope = :scope
                              )
                            ORDER BY sub.rank
                            LIMIT :limit
                            """,
                            params,
                        ).fetchall()
                    if has_viewer:
                        return cursor.execute(
                            """
                            SELECT e.id, e.name, e.entity_type, e.compressed_data,
                                   e.compression_ratio, e.access_count, e.created_at,
                                   e.last_accessed, e.tier, sub.rank
                            FROM (
                                SELECT o.entity_id AS eid,
                                       MIN(observations_fts.rank) AS rank
                                FROM observations_fts
                                JOIN observations o ON o.id = observations_fts.rowid
                                WHERE observations_fts MATCH :q
                                GROUP BY o.entity_id
                            ) sub
                            JOIN entities e ON e.id = sub.eid
                            WHERE e.archived_at IS NULL
                              AND e.superseded_by IS NULL
                              AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = e.id
                                        AND ev.visibility IN ('cluster', 'public')
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = e.id
                                        AND ev.visibility = 'private'
                                        AND ev.owner_agent = :viewer
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_acl acl
                                      WHERE acl.entity_id = e.id
                                        AND acl.agent_id = :viewer
                                  )
                              )
                            ORDER BY sub.rank
                            LIMIT :limit
                            """,
                            params,
                        ).fetchall()
                    return cursor.execute(
                        """
                        SELECT e.id, e.name, e.entity_type, e.compressed_data,
                               e.compression_ratio, e.access_count, e.created_at,
                               e.last_accessed, e.tier, sub.rank
                        FROM (
                            SELECT o.entity_id AS eid,
                                   MIN(observations_fts.rank) AS rank
                            FROM observations_fts
                            JOIN observations o ON o.id = observations_fts.rowid
                            WHERE observations_fts MATCH :q
                            GROUP BY o.entity_id
                        ) sub
                        JOIN entities e ON e.id = sub.eid
                        WHERE e.archived_at IS NULL
                          AND e.superseded_by IS NULL
                          AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY sub.rank
                        LIMIT :limit
                        """,
                        params,
                    ).fetchall()
                # Legacy schema fallback lacking archived_at and/or superseded_by
                if self._has_archived_at:
                    raw = cursor.execute(
                        """
                        SELECT e.id, e.name, e.entity_type, e.compressed_data,
                               e.compression_ratio, e.access_count, e.created_at,
                               e.last_accessed, e.tier, sub.rank
                        FROM (
                            SELECT o.entity_id AS eid, MIN(observations_fts.rank) AS rank
                            FROM observations_fts
                            JOIN observations o ON o.id = observations_fts.rowid
                            WHERE observations_fts MATCH ?
                            GROUP BY o.entity_id
                        ) sub
                        JOIN entities e ON e.id = sub.eid
                        WHERE e.archived_at IS NULL
                          AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY sub.rank
                        """,
                        (fts_q,),
                    ).fetchall()
                elif self._has_superseded_by:
                    raw = cursor.execute(
                        """
                        SELECT e.id, e.name, e.entity_type, e.compressed_data,
                               e.compression_ratio, e.access_count, e.created_at,
                               e.last_accessed, e.tier, sub.rank
                        FROM (
                            SELECT o.entity_id AS eid, MIN(observations_fts.rank) AS rank
                            FROM observations_fts
                            JOIN observations o ON o.id = observations_fts.rowid
                            WHERE observations_fts MATCH ?
                            GROUP BY o.entity_id
                        ) sub
                        JOIN entities e ON e.id = sub.eid
                        WHERE e.superseded_by IS NULL
                          AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY sub.rank
                        """,
                        (fts_q,),
                    ).fetchall()
                else:
                    raw = cursor.execute(
                        """
                        SELECT e.id, e.name, e.entity_type, e.compressed_data,
                               e.compression_ratio, e.access_count, e.created_at,
                               e.last_accessed, e.tier, sub.rank
                        FROM (
                            SELECT o.entity_id AS eid, MIN(observations_fts.rank) AS rank
                            FROM observations_fts
                            JOIN observations o ON o.id = observations_fts.rowid
                            WHERE observations_fts MATCH ?
                            GROUP BY o.entity_id
                        ) sub
                        JOIN entities e ON e.id = sub.eid
                        WHERE COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY sub.rank
                        """,
                        (fts_q,),
                    ).fetchall()
                return _legacy_filter(raw)[:limit]

            def _run_exact() -> Optional[Tuple[Any, ...]]:
                params = {"q": query, "scope": scope, "viewer": viewer_agent}
                if full_cols:
                    if has_scope and has_viewer:
                        return cursor.execute(
                            """
                            SELECT id, name, entity_type, compressed_data, compression_ratio,
                                   access_count, created_at, last_accessed, tier, 0 AS rank
                            FROM entities
                            WHERE name = :q
                              AND archived_at IS NULL
                              AND superseded_by IS NULL
                              AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                              AND EXISTS (
                                  SELECT 1 FROM memory_scope ms
                                  WHERE ms.entity_name = entities.name AND ms.scope = :scope
                              )
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility IN ('cluster', 'public')
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility = 'private'
                                        AND ev.owner_agent = :viewer
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_acl acl
                                      WHERE acl.entity_id = entities.id
                                        AND acl.agent_id = :viewer
                                  )
                              )
                            """,
                            params,
                        ).fetchone()
                    if has_scope:
                        return cursor.execute(
                            """
                            SELECT id, name, entity_type, compressed_data, compression_ratio,
                                   access_count, created_at, last_accessed, tier, 0 AS rank
                            FROM entities
                            WHERE name = :q
                              AND archived_at IS NULL
                              AND superseded_by IS NULL
                              AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                              AND EXISTS (
                                  SELECT 1 FROM memory_scope ms
                                  WHERE ms.entity_name = entities.name AND ms.scope = :scope
                              )
                            """,
                            params,
                        ).fetchone()
                    if has_viewer:
                        return cursor.execute(
                            """
                            SELECT id, name, entity_type, compressed_data, compression_ratio,
                                   access_count, created_at, last_accessed, tier, 0 AS rank
                            FROM entities
                            WHERE name = :q
                              AND archived_at IS NULL
                              AND superseded_by IS NULL
                              AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility IN ('cluster', 'public')
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility = 'private'
                                        AND ev.owner_agent = :viewer
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_acl acl
                                      WHERE acl.entity_id = entities.id
                                        AND acl.agent_id = :viewer
                                  )
                              )
                            """,
                            params,
                        ).fetchone()
                    return cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE name = :q
                          AND archived_at IS NULL
                          AND superseded_by IS NULL
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        """,
                        params,
                    ).fetchone()
                if self._has_archived_at:
                    raw = cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE name = ? AND archived_at IS NULL
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        """,
                        (query,),
                    ).fetchall()
                elif self._has_superseded_by:
                    raw = cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE name = ? AND superseded_by IS NULL
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        """,
                        (query,),
                    ).fetchall()
                else:
                    raw = cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE name = ? AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        """,
                        (query,),
                    ).fetchall()
                filt = _legacy_filter(raw)
                return filt[0] if filt else None

            def _run_like() -> List[Tuple[Any, ...]]:
                like_q = f"%{query}%"
                params = {
                    "like_q": like_q,
                    "scope": scope,
                    "viewer": viewer_agent,
                    "limit": limit,
                }
                if full_cols:
                    if has_scope and has_viewer:
                        return cursor.execute(
                            """
                            SELECT id, name, entity_type, compressed_data, compression_ratio,
                                   access_count, created_at, last_accessed, tier, 0 AS rank
                            FROM entities
                            WHERE (name LIKE :like_q OR entity_type LIKE :like_q)
                              AND archived_at IS NULL
                              AND superseded_by IS NULL
                              AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                              AND EXISTS (
                                  SELECT 1 FROM memory_scope ms
                                  WHERE ms.entity_name = entities.name AND ms.scope = :scope
                              )
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility IN ('cluster', 'public')
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility = 'private'
                                        AND ev.owner_agent = :viewer
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_acl acl
                                      WHERE acl.entity_id = entities.id
                                        AND acl.agent_id = :viewer
                                  )
                              )
                            ORDER BY access_count DESC, last_accessed DESC
                            LIMIT :limit
                            """,
                            params,
                        ).fetchall()
                    if has_scope:
                        return cursor.execute(
                            """
                            SELECT id, name, entity_type, compressed_data, compression_ratio,
                                   access_count, created_at, last_accessed, tier, 0 AS rank
                            FROM entities
                            WHERE (name LIKE :like_q OR entity_type LIKE :like_q)
                              AND archived_at IS NULL
                              AND superseded_by IS NULL
                              AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                              AND EXISTS (
                                  SELECT 1 FROM memory_scope ms
                                  WHERE ms.entity_name = entities.name AND ms.scope = :scope
                              )
                            ORDER BY access_count DESC, last_accessed DESC
                            LIMIT :limit
                            """,
                            params,
                        ).fetchall()
                    if has_viewer:
                        return cursor.execute(
                            """
                            SELECT id, name, entity_type, compressed_data, compression_ratio,
                                   access_count, created_at, last_accessed, tier, 0 AS rank
                            FROM entities
                            WHERE (name LIKE :like_q OR entity_type LIKE :like_q)
                              AND archived_at IS NULL
                              AND superseded_by IS NULL
                              AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                              AND (
                                  EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility IN ('cluster', 'public')
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_visibility ev
                                      WHERE ev.entity_id = entities.id
                                        AND ev.visibility = 'private'
                                        AND ev.owner_agent = :viewer
                                  )
                                  OR EXISTS (
                                      SELECT 1 FROM entity_acl acl
                                      WHERE acl.entity_id = entities.id
                                        AND acl.agent_id = :viewer
                                  )
                              )
                            ORDER BY access_count DESC, last_accessed DESC
                            LIMIT :limit
                            """,
                            params,
                        ).fetchall()
                    return cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE (name LIKE :like_q OR entity_type LIKE :like_q)
                          AND archived_at IS NULL
                          AND superseded_by IS NULL
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY access_count DESC, last_accessed DESC
                        LIMIT :limit
                        """,
                        params,
                    ).fetchall()
                if self._has_archived_at:
                    raw = cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE (name LIKE ? OR entity_type LIKE ?)
                          AND archived_at IS NULL
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY access_count DESC, last_accessed DESC
                        """,
                        (like_q, like_q),
                    ).fetchall()
                elif self._has_superseded_by:
                    raw = cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE (name LIKE ? OR entity_type LIKE ?)
                          AND superseded_by IS NULL
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY access_count DESC, last_accessed DESC
                        """,
                        (like_q, like_q),
                    ).fetchall()
                else:
                    raw = cursor.execute(
                        """
                        SELECT id, name, entity_type, compressed_data, compression_ratio,
                               access_count, created_at, last_accessed, tier, 0 AS rank
                        FROM entities
                        WHERE (name LIKE ? OR entity_type LIKE ?)
                          AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')
                        ORDER BY access_count DESC, last_accessed DESC
                        """,
                        (like_q, like_q),
                    ).fetchall()
                return _legacy_filter(raw)[:limit]

            # Phase 0 spine repair (2026-07-02): search observation TEXT via
            # FTS5, not just entity name/type. Before this, a query matching
            # only an observation returned nothing (audit: the canary
            # observation "kumquat telescopes" was unfindable). FTS matches
            # rank first (bm25), then legacy name/type matches. Falls back to
            # name/type-only when the FTS table is absent (older DB) or the
            # query breaks FTS syntax (quotes strip most operator issues).
            #
            # One snapshot for the filters and for the text of a note: a note that
            # turns private between two reads must not show its new text.
            cursor.execute("BEGIN")
            if not hasattr(self, "_has_obs_fts"):
                self._has_obs_fts = bool(
                    cursor.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='observations_fts'"
                    ).fetchone()
                )

            # A search that cannot see observation content must say so (issue
            # #7, same principle as the scope filter above): without the
            # marker, zero content recall is indistinguishable from "nothing
            # stored". Set on both degraded paths, surfaced in the response.
            degraded = None
            match_note = None
            if not self._has_obs_fts:
                degraded = "name-only (observations_fts missing)"

            rows = []
            if self._has_obs_fts:
                # Quote each TOKEN, not the whole query. Wrapping the entire
                # query in one pair of quotes makes it an FTS5 *phrase* query,
                # so any multi-word search only matched documents where the
                # words were adjacent: "permission prohibition" missed an
                # entity reading "permission-gated, not a blanket in-band
                # prohibition" (verified 2026-07-26). Per-token quoting keeps
                # the operator-injection safety that motivated the original
                # quoting (a stray -, *, NEAR or OR can no longer reach the FTS
                # parser) while restoring implicit AND across terms.
                tokens = re.findall(r"[\w']+", query)
                content = [
                    t
                    for t in tokens
                    if len(t) > 2 and t.lower() not in _ANY_MATCH_STOPWORDS
                ]

                def _quoted(terms, joiner):
                    return joiner.join('"' + t.replace('"', '""') + '"' for t in terms)

                if match == "any" and content:
                    fts_query = _quoted(content, " OR ")
                else:
                    fts_query = _quoted(tokens, " ")
                # All-terms matching needs every term inside ONE observation,
                # so a multi-word query that is not a near-phrase returned
                # nothing: "ruff premature imports" found 0 while "ruff" found
                # 5, and a held-out eval scored this tool 0.0 recall on 57
                # questions (measured 2026-11-12). When the strict query finds
                # no observation, retry once with any-term matching and SAY SO
                # in the response, so an empty result means "nothing stored".
                fallback_query = (
                    _quoted(content, " OR ")
                    if match != "any" and len(content) >= 2
                    else None
                )
                try:
                    # bm25() is not usable under GROUP BY aggregation ("unable
                    # to use function bm25 in the requested context", verified
                    # live); the FTS `rank` auxiliary column aggregated in a
                    # subquery is the working form.
                    rows = _run_fts(fts_query)
                    if not rows and fallback_query:
                        rows = _run_fts(fallback_query)
                        if rows:
                            match_note = (
                                "any-term (no single observation held every term)"
                            )
                except sqlite3.OperationalError:
                    rows = []  # FTS syntax edge case; name/type search still runs
                    degraded = "name-only (FTS query error)"

            # An exact entity name is also a lookup key. Observation matches
            # can fill the page, including mentions of that key in other rows.
            exact = _run_exact()
            if exact is not None:
                # Preserve the FTS rank when the exact row also matched by text.
                exact_match = next((row for row in rows if row[0] == exact[0]), exact)
                rows = [exact_match] + [row for row in rows if row[0] != exact[0]]

            seen_ids = {r[0] for r in rows}
            if len(rows) < limit:
                rows.extend(r for r in _run_like() if r[0] not in seen_ids)
            rows = rows[:limit]

            results = []
            for row in rows:
                (
                    entity_id,
                    name,
                    entity_type,
                    compressed_data,
                    compression_ratio,
                    access_count,
                    created_at,
                    last_accessed,
                    tier,
                    _rank,
                ) = row

                # Notes imported from another node have their text only in the
                # observations table. The packed text wins where there is one: the
                # rows also keep texts that a later write replaced.
                if compressed_data:
                    entity_data = self._decompress_data(compressed_data)
                else:
                    cursor.execute(
                        "SELECT content FROM observations WHERE entity_id = ? ORDER BY id",
                        (entity_id,),
                    )
                    entity_data = {"observations": [r[0] for r in cursor.fetchall()]}

                results.append(
                    {
                        "id": entity_id,
                        "name": name,
                        "entityType": entity_type,
                        "observations": entity_data.get("observations", []),
                        "tier": tier,
                        # 259 rows have NULL compression_ratio; formatting None
                        # raised and killed the whole search result
                        "compression_ratio": (
                            f"{compression_ratio:.2%}"
                            if compression_ratio is not None
                            else "n/a"
                        ),
                        "access_count": access_count,
                        "created_at": created_at,
                        "last_accessed": last_accessed,
                        # Retrieval-quality signal (Phase G, 2026-08-05): FTS
                        # content matches are stronger than name-substring-only
                        # matches; _rank is the FTS5 bm25 rank (<= 0), 0 for
                        # the name-branch fallback.
                        "confidence": (
                            round(min(0.95, max(0.55, 0.8 - _rank * 0.001)), 3)
                            if _rank
                            else 0.5
                        ),
                    }
                )

            conn.commit()  # ends the snapshot; a write cannot start from an old one

            if count_access:
                for entity in results:
                    cursor.execute(
                        """
                        UPDATE entities
                        SET access_count = access_count + 1, last_accessed = CURRENT_TIMESTAMP
                        WHERE id = ?
                    """,
                        (entity["id"],),
                    )
                conn.commit()

            # Append-only retrieval telemetry. Swallowed: telemetry must never
            # break a retrieval. Records both session_id and session_id_source
            # ('chat', 'connection', 'none') so connection UUIDs never mask missing chat IDs.
            # This service is shared by all chats: it logs the id the caller sent, or
            # 'unknown'/'none', and never looks for one in its own environment.
            if record_telemetry:
                try:
                    from ops.retrieval_log import log_retrieval

                    log_retrieval(
                        session_id,
                        query,
                        [r["id"] for r in results],
                        source="search_nodes",
                        db_path=str(self.db_path),
                        session_id_source=session_id_source,
                    )
                except Exception as exc:
                    logger.debug(
                        "search_nodes telemetry skipped (%s)", type(exc).__name__
                    )

            response = {
                "success": True,
                "query": query,
                "count": len(results),
                "confidence": results[0]["confidence"] if results else 0.0,
                "low_confidence": (not results) or results[0]["confidence"] <= 0.5,
                "results": results,
            }
            if degraded:
                response["degraded"] = degraded
            if match_note:
                response["match"] = match_note
            return response

        except Exception as e:
            logger.error(f"Error in search_nodes: {e}")
            # No "count": 0 / "results": [] here. A failed search and a search
            # that legitimately matched nothing must not serialize alike --
            # server.py hides this behind its own envelope, but memory_client
            # and any direct consumer of the daemon see this dict as-is.
            return {"success": False, "error": str(e), "query": query}
        finally:
            conn.close()

    def _write_path_status(self, conn) -> Dict[str, Any]:
        """Gate and origin counters. Read-only; tables may not exist on a
        database this daemon has not initialised yet."""
        try:
            c = write_gate.counters(conn)
            unknown = c.get("origin_unknown", 0)
            known = c.get("origin_known", 0)
            total = unknown + known
            return {
                "gate": {
                    "enabled": write_gate.gate_enabled(),
                    "type_prefixes": write_gate.gate_prefixes(),
                    "max_distance": write_gate.gate_max_distance(),
                    "absorbed": c.get("gate_absorbed", 0),
                    "passed": c.get("gate_passed", 0),
                },
                "origin": {
                    "unknown": unknown,
                    "known": known,
                    "unknown_share": round(unknown / total, 4) if total else None,
                },
                "secret_defense": {
                    "action": secret_scrubber.secret_action(),
                    "pattern_count": len(secret_scrubber.KNOWN_PATTERN_LABELS),
                    "redacted": c.get("secrets_redacted", 0),
                    "blocked": c.get("secrets_blocked", 0),
                },
                "trust_lock": {
                    "enabled": write_gate.trust_lock_enabled(),
                    "blocks": c.get("trust_lock_blocks", 0),
                    "protects_existing_unbackfilled": False,
                },
            }
        except sqlite3.Error as exc:
            return {"error": str(exc)}

    def get_memory_status(self) -> Dict[str, Any]:
        """Get memory system status and statistics"""
        conn = connect_db(self.db_path)
        cursor = conn.cursor()

        try:
            # Get entity count
            cursor.execute("SELECT COUNT(*) FROM entities")
            total_entities = cursor.fetchone()[0]

            # Get compression stats
            cursor.execute("""
                SELECT
                    AVG(compression_ratio) as avg_ratio,
                    SUM(original_size) as total_original,
                    SUM(compressed_size) as total_compressed
                FROM entities
            """)
            avg_ratio, total_original, total_compressed = cursor.fetchone()

            # Get tier distribution
            cursor.execute("""
                SELECT tier, COUNT(*) as count
                FROM entities
                GROUP BY tier
            """)
            tier_distribution = {row[0]: row[1] for row in cursor.fetchall()}

            write_path = self._write_path_status(conn)

            return {
                "success": True,
                "entities": {"total": total_entities},
                "write_path": write_path,
                "compression": {
                    # Savings computed from byte totals; the per-entity
                    # compression_ratio column mixes two unit conventions
                    # (fraction vs legacy percent rows) and must not be averaged.
                    "ratio": f"{(1 - total_compressed / total_original) * 100:.2f}%"
                    if total_original
                    else "N/A",
                    "total_original_kb": round(total_original / 1024, 2)
                    if total_original
                    else 0,
                    "total_compressed_kb": round(total_compressed / 1024, 2)
                    if total_compressed
                    else 0,
                },
                "tiers": tier_distribution,
                "database_path": str(self.db_path),
            }

        except Exception as e:
            logger.error(f"Error in get_memory_status: {e}")
            # No "entities": {"total": 0} here: a failed status query and an
            # empty database must not serialize to the same thing.
            return {
                "success": False,
                "error": str(e),
                "database_path": str(self.db_path),
            }
        finally:
            conn.close()


class MemoryDBServer:
    """Unix socket server for memory database"""

    def __init__(self, socket_path: str, db_path: Path):
        self.socket_path = socket_path
        self.db = MemoryDatabase(db_path)
        self.server = None
        # Only a process that bound the socket itself may remove the file.
        self._owns_socket = False
        self._write_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="memdb-write"
        )
        self._read_pool = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="memdb-read"
        )

    # Largest request accepted. A request over this is refused with an error
    # instead of being truncated into malformed JSON.
    MAX_REQUEST_BYTES = 64 * 1024 * 1024
    # Idle time allowed between request chunks before the connection is dropped.
    READ_IDLE_TIMEOUT_S = 30.0
    # Methods that only read; they run on a pool, writes on one ordered thread.
    READ_METHODS = frozenset({"search_nodes", "get_memory_status", "ping"})

    async def _read_request(self, reader: asyncio.StreamReader) -> bytes:
        """Read one request, however many chunks it arrives in.

        Framing is compatible with both client generations: a request is
        complete at EOF (new clients half-close after writing) or as soon as
        the bytes received so far parse as one JSON document (old clients
        write once and keep the connection open waiting for the answer).
        """
        buf = bytearray()
        while True:
            chunk = await asyncio.wait_for(
                reader.read(1024 * 1024), timeout=self.READ_IDLE_TIMEOUT_S
            )
            if not chunk:
                return bytes(buf)
            buf += chunk
            if len(buf) > self.MAX_REQUEST_BYTES:
                raise ValueError(
                    f"request exceeds {self.MAX_REQUEST_BYTES} bytes"
                )
            tail = bytes(buf[-8:]).rstrip()
            if tail.endswith(b"}"):
                try:
                    json.loads(bytes(buf).decode())
                except ValueError:
                    continue
                return bytes(buf)

    def _dispatch(self, method: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run one request against the database (blocking; call off-loop)."""
        if method == "create_entities":
            return self.db.create_entities(
                params.get("entities", []), origin=params.get("origin")
            )
        if method == "search_nodes":
            return self.db.search_nodes(
                params.get("query", ""),
                params.get("limit", 10),
                params.get("viewer_agent"),
                params.get("scope"),
                "any" if params.get("match") == "any" else "all",
                count_access=params.get("count_access") is True,
                session_id=params.get("session_id"),
                session_id_source=params.get("session_id_source"),
                record_telemetry=params.get("record_telemetry") is not False,
            )
        if method == "get_memory_status":
            return self.db.get_memory_status()
        if method == "ping":
            return {"success": True, "status": "ok"}
        return {"success": False, "error": f"Unknown method: {method}"}

    async def handle_request(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ):
        """Handle incoming client request"""
        try:
            request_data = await self._read_request(reader)
            if not request_data:
                return

            request = json.loads(request_data.decode())
            method = request.get("method")
            params = request.get("params") or {}

            logger.info(f"Received request: {method}")

            # Blocking sqlite work must not run on the event loop. Writes share
            # one worker thread so they commit in arrival order; reads fan out.
            loop = asyncio.get_running_loop()
            pool = self._read_pool if method in self.READ_METHODS else self._write_pool
            result = await loop.run_in_executor(pool, self._dispatch, method, params)

            writer.write(json.dumps(result).encode())
            await writer.drain()

        except Exception as e:
            logger.error(f"Error handling request: {e}")
            try:
                writer.write(
                    json.dumps({"success": False, "error": str(e)}).encode()
                )
                await writer.drain()
            except OSError:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def start(self):
        """Start the Unix socket server.

        Raises SocketInUseError rather than unlinking a socket another daemon
        is answering on -- see socket_guard for why that takeover is silent.
        """
        if claim_socket_path(self.socket_path):
            logger.warning("removed stale socket file %s", self.socket_path)

        # Start server
        # Bind under a restrictive umask so the socket is never reachable by
        # other users, not even briefly before the chmod below.
        old_umask = os.umask(0o177)
        try:
            self.server = await asyncio.start_unix_server(
                self.handle_request, path=self.socket_path
            )
        finally:
            os.umask(old_umask)
        self._owns_socket = True

        # Owner-only: the store holds private memory.
        os.chmod(self.socket_path, 0o600)

        logger.info(f"Memory-DB service listening on {self.socket_path}")

        async with self.server:
            await self.server.serve_forever()

    async def stop(self):
        """Stop the server"""
        if self.server:
            self.server.close()
            await self.server.wait_closed()

        # Never unlink a socket this process did not bind: on a refused start
        # the file belongs to the daemon that is still serving it, and removing
        # it would take that daemon's clients down instead of taking them over.
        if self._owns_socket and os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
            self._owns_socket = False

        self._write_pool.shutdown(wait=True)
        self._read_pool.shutdown(wait=True)
        logger.info("Memory-DB service stopped")


async def main():
    """Main entry point"""
    server = MemoryDBServer(SOCKET_PATH, DB_PATH)

    # Handle shutdown signals
    loop = asyncio.get_event_loop()
    stops = []

    def signal_handler():
        logger.info("Received shutdown signal")
        stops.append(asyncio.create_task(server.stop()))

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)

    try:
        await server.start()
    except SocketInUseError as exc:
        # Loud and fatal on purpose: the alternative is a silent takeover whose
        # only symptom is that somebody else's memory store reads as empty.
        logger.error("%s", exc)
        return 2
    except asyncio.CancelledError:
        # Closing the server cancels serve_forever(). After a stop signal that
        # is the normal end; without one, or when this task itself is cancelled,
        # something else ended the service. A stop that failed raises here.
        if not stops or asyncio.current_task().cancelling():
            raise
        await asyncio.gather(*stops)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    finally:
        await server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
