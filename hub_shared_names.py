#!/usr/bin/env python3
"""Names of memories the hub shares with this node, for search_nodes.

The hub (mac-studio) installs a read-only, names-only replica at
~/.claude/enhanced_memories/memory.db.shared once a day (~/.claude/scripts/memory_replica).
It holds entity names, types and scopes and no note text. search_nodes lists
matching names under their own key, never mixed into this node's own results,
so a session learns that a note exists and where its text lives.

The hub itself has no memory.db.shared, so nothing changes there.

Gaps / not covered:
- Matching is by word in the name only; there is no text to search.
- The replica can be a day or more old; `built_at_utc` says when it was built.
- A replica in any mode other than metadata-only is reported as an error and
  not read.
"""

import re
import sqlite3
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

SHARED_NAME = "memory.db.shared"
HUB = "mac-studio"
NOTE = f"Names only. The note text is in the memory database on {HUB}."
_WORD_RE = re.compile(r"[^\W_]+")


def shared_dir(memory_dir: Path) -> Path:
    """Where this node's replica is. The hub always installs it in
    ~/.claude/enhanced_memories; a node may keep its own database elsewhere
    (ai-lab does), so that folder is used when memory_dir holds none."""
    try:
        if (memory_dir / SHARED_NAME).is_file():
            return memory_dir
    except OSError:
        return memory_dir  # hub_shared_matches reports it
    return Path.home() / ".claude" / "enhanced_memories"


def _words(text: str) -> set[str]:
    """Lowercase words of a name or a query; camelCase is split."""
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return {w.lower() for w in _WORD_RE.findall(split) if len(w) >= 3}


def hub_shared_matches(
    memory_dir: Path,
    query: str,
    limit: int,
    scope: Optional[str] = None,
    exclude: frozenset = frozenset(),
) -> Optional[dict[str, Any]]:
    """Names in the hub's replica that share a word with the query, best first.

    None when this node has no replica or nothing matches. A replica that
    cannot be read gives {"error": ...}, so a broken copy is not mistaken for
    "nothing shared".
    """
    path = memory_dir / SHARED_NAME
    try:
        if not path.is_file():
            return None
    except OSError as e:
        return {"error": f"{SHARED_NAME} could not be read: {type(e).__name__}"}
    wanted = _words(query)
    if not wanted or limit <= 0:
        return None
    try:
        conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, timeout=2)
        try:
            meta = dict(conn.execute("SELECT key, value FROM replica_meta"))
            # before any name is read: another mode may hold text that is not for this node
            if meta.get("mode") != "metadata-only":
                return {"error": f"{SHARED_NAME} is not a names-only replica; not read"}
            rows = conn.execute(
                "SELECT e.name, e.entity_type, s.scope FROM entities e"
                " LEFT JOIN memory_scope s ON s.entity_name = e.name"
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, ValueError, TypeError) as e:
        # the type only: SQLite quotes the text of a row it cannot decode
        return {"error": f"{SHARED_NAME} could not be read: {type(e).__name__}"}
    built = meta.get("built_at_utc")
    if not all(
        type(n) is str and all(v is None or type(v) is str for v in (t, s))
        for n, t, s in [*rows, ("", built, None)]
    ):
        return {"error": f"{SHARED_NAME} holds a value that is not text; not read"}
    hits = []
    for name, entity_type, row_scope in rows:
        if name in exclude or (scope is not None and row_scope != scope):
            continue
        score = len(wanted & _words(name))
        if score:
            hits.append((-score, name, entity_type, row_scope))
    if not hits:
        return None
    hits.sort(key=lambda h: (h[0], h[1]))
    return {
        "hub": HUB,
        "note": NOTE,
        "built_at_utc": built,
        "names": [
            {"name": n, "entity_type": t, "scope": s} for _, n, t, s in hits[:limit]
        ],
    }
