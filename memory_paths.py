#!/usr/bin/env python3
"""Single source of truth for where the memory database lives.

Several modules used to carry ~/.claude/enhanced_memories/memory.db inline, which
silently ignored every configuration override. That is harmless right up until
a test run or a second instance writes to the operator's real database instead
of its own -- so the resolution order lives here once and is imported rather
than retyped.

Order (highest precedence first):
    ENHANCED_MEMORY_DB_PATH / MEMORY_DB_PATH   full path to the database file
    ENHANCED_MEMORY_DIR     / MEMORY_DIR       directory holding memory.db
    ~/.claude/enhanced_memories/memory.db      default
"""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_MEMORY_DIR = Path.home() / ".claude" / "enhanced_memories"


def expand_config_path(value: str) -> Path:
    """Expand both $VARS and ~ in a configured path."""
    return Path(os.path.expandvars(os.path.expanduser(value)))


def get_memory_paths() -> tuple[Path, Path]:
    """Return (memory_dir, db_path) honouring the environment overrides."""
    db_override = os.environ.get("ENHANCED_MEMORY_DB_PATH") or os.environ.get(
        "MEMORY_DB_PATH"
    )
    if db_override:
        db_path = expand_config_path(db_override)
        return db_path.parent, db_path

    dir_override = os.environ.get("ENHANCED_MEMORY_DIR") or os.environ.get("MEMORY_DIR")
    memory_dir = (
        expand_config_path(dir_override) if dir_override else DEFAULT_MEMORY_DIR
    )
    return memory_dir, memory_dir / "memory.db"


def get_db_path() -> Path:
    """Return just the resolved database path."""
    return get_memory_paths()[1]


@contextmanager
def open_db(path: Path, timeout: float = 5.0) -> Iterator[sqlite3.Connection]:
    """A connection for one `with` block. What the block did not commit is undone.

    Every direct write belongs in such a block. A transaction that stays open keeps the
    write lock, and then every other write on this computer fails. Neither the end of a
    function nor close() alone gives the lock back: a connection that is not closed lives
    until the garbage collector runs, because its statement cache refers back to it, and
    a closed one lives on while a cursor has rows that nobody read.
    """
    conn = sqlite3.connect(path, timeout=timeout)
    try:
        yield conn
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()
