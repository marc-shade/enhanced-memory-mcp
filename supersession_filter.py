"""One entry replaces another through the relation tool, and the list of hidden entries.

A `supersedes` relation hides nothing by itself. The relation tool calls `replace_entry`,
which checks the call and marks the column `entities.superseded_by`: the mark that every
search, the prompt hook's gate, the write gate and the reports read already. The rows of
this type that the nightly graph job writes therefore hide nothing.

`replace_entry` checks and writes in one transaction:
- The source is an entry that the searches show. So entries that name each other can not
  all vanish, also when two calls come at the same moment.
- The lower rank of the caller and of the source is at least the rank of the target. The
  ranks are those of write_gate.
- The target never ranks as the user's own (TRUST_USER), by its column or by any type that
  it has or had. So a memory note (`auto_memory/*`) stays protected when a write gives it
  another type. A memory file names its replacement in its frontmatter
  (ops/reconcile_file_memories.py). server.store_fact_versioned asks the same (`users_own`).
- Prompts and searches with a viewer_agent that show the target show the source too. Else they
  would show neither of the two. Nobody's right to see an entry changes here.
The relation keeps the caller. `undo_replacement` takes the mark back, and
`list_hidden_entities` names the caller. A different text shows the entry again as well
(write_gate.comes_back).

Gaps / not covered: the origin is what the caller says about itself, no proof. A rank is no
owner: a caller can replace the note of another agent of the same rank, as create_entities
lets it write over the text of that note. Whoever sees a private target, its owner or an agent
with a grant, may lose sight of it: only 'cluster' and 'public' are compared.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import write_gate
from memory_paths import open_db
from ops.recall_gate_sql import build_hook_gate_sql
from payload_codec import decode_payload

# What the relation tool reads and writes. The memory service adds missing columns of
# `entities` when it starts, and the graph tools of the server add those of `relations`
# (`created_at` was in that table from the beginning).
_COLUMNS = {
    "entities": ("trust_rank", "superseded_by", "valid_until", "vector_indexed_at"),
    "relations": ("weight", "is_causal", "context", "created_at"),
}
_USERS_OWN = (
    "is or was the user's own entry (auto_memory/*, user_*, or written by the user). A memory "
    "file names its replacement in its frontmatter (superseded_by)"
)


def _label(rank: int) -> str:
    return write_gate.TRUST_LABELS.get(rank, str(rank))


def _caller(origin: Any) -> tuple[dict[str, str], int]:
    """Who calls, and the rank that write_gate gives this writer.

    No entry type goes in: the type of the source would lend the caller its rank.
    """
    caller = write_gate.normalize_origin(origin)
    return caller, write_gate.resolve_trust_rank(caller)


def _target_rank(cursor: Any, entity_id: int, entity_type: str, stored: int) -> int:
    """The highest rank that an entry has by its column or by any type it ever had.

    Every create and every change of an entry records a version with its type. A version
    that cannot be read raises, and then nothing is replaced.
    """
    kinds = {entity_type}
    for (blob,) in cursor.execute(
        "SELECT compressed_data FROM memory_versions WHERE entity_id = ?", (entity_id,)
    ):
        payload = decode_payload(blob)
        if isinstance(payload, dict) and payload.get("type"):
            kinds.add(str(payload["type"]))
    by_kind = max(write_gate.resolve_trust_rank(None, kind) for kind in kinds)
    if by_kind == write_gate.TRUST_ASSISTANT and stored == write_gate.TRUST_TOOL:
        # The default of the column. A lesson from before the column has it too.
        return by_kind
    return max(by_kind, stored)


def users_own(cursor: Any, entity_id: int) -> str | None:
    """Why only the user may replace this entry, or None."""
    row = cursor.execute(
        "SELECT name, COALESCE(entity_type, ''), COALESCE(trust_rank, 2) FROM entities WHERE id = ?",
        (entity_id,),
    ).fetchone()
    if row and _target_rank(cursor, entity_id, row[1], row[2]) == write_gate.TRUST_USER:
        return f"'{row[0]}' {_USERS_OWN}"
    return None


def _older_form(cursor: Any) -> str | None:
    """What the tables of an older store lack for the relation tool, or None."""
    lacks = []
    for table, columns in _COLUMNS.items():
        there = {row[0] for row in cursor.execute("SELECT name FROM pragma_table_info(?)", (table,))}
        lacks += [f"{table}.{column}" for column in columns if column not in there]
    if not lacks:
        return None
    return (
        f"nothing was changed: this store has an older table form without {', '.join(lacks)}. "
        "The memory service and then the memory server add the columns when they start"
    )


def _shared(conn: sqlite3.Connection, entity_id: int) -> tuple[bool, bool]:
    """(Does a search with any viewer_agent show the entry?, Does the prompt hook show it?)

    The first is the rule for visibility that search_nodes (memory_db_service) and the hook
    have in common. For the second, the query of the hook itself answers.
    """
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entity_visibility'"
    ).fetchone():
        return False, False
    visible = conn.execute(
        "SELECT 1 FROM entity_visibility WHERE entity_id = ? AND visibility IN ('cluster', 'public')",
        (entity_id,),
    ).fetchone()
    in_prompts = conn.execute(build_hook_gate_sql(conn), (entity_id,)).fetchone()
    return visible is not None, in_prompts is not None


def replace_entry(
    db_path: Path | str,
    source_id: int,
    target_id: int,
    *,
    origin: Any = None,
    weight: float = 1.0,
    is_causal: bool = False,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Let the source replace the target, so that no search shows the target any more.

    Returns {"relationship_id": id}, or {"error": why not} and then nothing is written.
    """
    caller, caller_rank = _caller(origin)
    with open_db(Path(db_path), timeout=10.0) as conn:
        cursor = conn.cursor()
        # Check and mark under the write lock: two calls at the same moment could else
        # each see the source of the other one before it is hidden.
        cursor.execute("BEGIN IMMEDIATE")
        older = _older_form(cursor)
        if older:
            return {"error": older}
        found = {
            row[0]: row[1:]
            for row in cursor.execute(
                "SELECT id, name, COALESCE(entity_type, ''), COALESCE(trust_rank, 2), "
                "superseded_by, valid_until, "
                "COALESCE(datetime(valid_until) <= datetime('now'), 0) "
                "FROM entities WHERE id IN (?, ?)",
                (source_id, target_id),
            )
        }
        for entity_id in (source_id, target_id):
            if entity_id not in found:
                return {"error": f"entity {entity_id} not found"}
        source, source_type, source_stored, _, source_until, source_expired = found[source_id]
        target, target_type, target_stored, replaced_by, target_until, _ = found[target_id]
        if source_id == target_id:
            return {"error": f"self-supersession: '{target}' cannot supersede itself"}

        hidden = write_gate.hidden_reason(cursor, source_id)
        if source_expired and not hidden:
            hidden = f"valid until {source_until}"
        if hidden:
            return {
                "error": f"'{source}' is hidden itself ({hidden}), so it cannot supersede "
                f"'{target}': no search would show either of them"
            }
        if replaced_by is not None:
            return {
                "error": f"'{target}' is already replaced, so nothing was changed "
                f"({write_gate.hidden_reason(cursor, target_id)})"
            }

        source_rank = min(source_stored, write_gate.resolve_trust_rank(None, source_type))
        writer_rank = min(caller_rank, source_rank)
        target_rank = _target_rank(cursor, target_id, target_type, target_stored)
        if target_rank == write_gate.TRUST_USER:
            return {
                "error": f"a relation cannot supersede '{target}': it {_USERS_OWN}"
            }
        if not write_gate.write_rank_permits_update(writer_rank, target_rank):
            return {
                "error": f"the caller '{caller['agent']}' (rank {_label(caller_rank)}) with the "
                f"source '{source}' (rank {_label(source_rank)}) cannot supersede '{target}' "
                f"(rank {_label(target_rank)}): the lower of the two ranks counts"
            }

        target_visible, target_in_prompts = _shared(conn, target_id)
        source_visible, source_in_prompts = _shared(conn, source_id)
        if target_visible and not source_visible:
            return {
                "error": f"'{source}' cannot supersede '{target}': every agent may see '{target}', "
                f"but not '{source}' (private, or no visibility set), so prompts and searches with "
                "a viewer_agent would show neither of them. If every agent may see "
                f"'{source}' too, first call set_entity_visibility(entity_id={source_id}, "
                "visibility='cluster')"
            }
        if target_in_prompts and not source_in_prompts:
            return {
                "error": f"'{source}' cannot supersede '{target}': prompts show '{target}', but "
                f"never '{source}', so they would show neither of them. Prompts leave out "
                "lessons, session entries, entries without a text, and entries of an unknown or "
                "external writer. Store the new text as another entry, with create_entities and "
                f"your origin, and let that one supersede '{target}'"
            }

        # One time for both rows: it tells a mark of this call from a later one.
        now = cursor.execute("SELECT CURRENT_TIMESTAMP").fetchone()[0]
        cursor.execute(
            "UPDATE entities SET superseded_by = ?, valid_until = ? WHERE id = ?",
            (source_id, now, target_id),
        )
        record = {
            **(context or {}),
            "authorized_supersedes": True,
            "writer_rank": writer_rank,
            "caller": caller,
            "valid_until_before": target_until,
        }
        cursor.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, weight, "
            "is_causal, context, created_at) VALUES (?, ?, 'supersedes', ?, ?, ?, ?)",
            (source_id, target_id, weight, is_causal, json.dumps(record), now),
        )
        relationship_id = cursor.lastrowid
        conn.commit()
    return {"relationship_id": relationship_id}


def _calls(cursor: Any) -> dict[tuple[int, int], tuple[int, str, dict[str, Any]]]:
    """(source, target) -> relation id, time and record of the call that hides the target now.

    A server that still runs the code of 93a05b08 writes over the record when the same call comes
    again. The caller and the former `valid_until` are lost then.
    """
    if _older_form(cursor):
        return {}
    lost = {"caller": write_gate.normalize_origin(None), "valid_until_before": None}
    return {
        (source_id, target_id): (relation_id, at, {**lost, **json.loads(context)})
        for relation_id, source_id, target_id, at, context in cursor.execute(
            "SELECT r.id, r.from_entity_id, r.to_entity_id, r.created_at, r.context "
            "FROM relations r JOIN entities e ON e.id = r.to_entity_id "
            "AND e.superseded_by = r.from_entity_id AND e.valid_until = r.created_at "
            "WHERE r.relation_type = 'supersedes' "
            "AND r.context LIKE '%\"authorized_supersedes\": true%' ORDER BY r.id"
        )
    }


def undo_replacement(
    db_path: Path | str, source_id: int, target_id: int, *, origin: Any = None
) -> dict[str, Any]:
    """Take back what `replace_entry` did, and keep the trace of both calls.

    Works also when the source is hidden or gone. Returns {"relationship_id": id}, with
    `hidden` when something else still hides the entry, or {"error": why not}.
    """
    caller, caller_rank = _caller(origin)
    with open_db(Path(db_path), timeout=10.0) as conn:
        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")
        older = _older_form(cursor)
        if older:
            return {"error": older}
        call = _calls(cursor).get((source_id, target_id))
        if call is None:
            return {
                "error": f"no supersedes relation from entity {source_id} hides entity {target_id}"
            }
        relationship_id, _, record = call
        # `writer_rank` is the lower one of the caller and the source, so it can be below the
        # caller who made the change. A record that lost its caller has only `writer_rank`.
        made_by = max(record["writer_rank"], write_gate.resolve_trust_rank(record["caller"]))
        if not write_gate.write_rank_permits_update(caller_rank, made_by):
            return {
                "error": f"the caller '{caller['agent']}' (rank {_label(caller_rank)}) cannot undo "
                f"what a writer of rank {_label(made_by)} did"
            }
        cursor.execute(
            "UPDATE entities SET superseded_by = NULL, valid_until = ?, vector_indexed_at = NULL "
            "WHERE id = ?",
            (record["valid_until_before"], target_id),
        )
        cursor.execute(
            "UPDATE relations SET relation_type = 'superseded_before', context = ? WHERE id = ?",
            (json.dumps({**record, "undone_by": caller}), relationship_id),
        )
        hidden = write_gate.hidden_reason(cursor, target_id)
        conn.commit()
    return {"relationship_id": relationship_id, **({"hidden": hidden} if hidden else {})}


def list_hidden_entities(
    db_path: Path | str,
    *,
    limit: int = 100,
    offset: int = 0,
    reason_filter: str | None = None,
) -> dict[str, Any]:
    """The hidden entries, with the reasons in the words of write_gate.hidden_reason.

    Read-only. An entry that nothing hides but whose `valid_until` has passed is listed too:
    only the search by meaning leaves it out. `replaced_by` names the call of the relation tool, if it was one.
    """
    wanted = (reason_filter or "").strip().lower()
    start = max(0, int(offset))
    size = max(1, min(1000, int(limit)))
    uri = f"{Path(db_path).expanduser().resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
        cursor = conn.cursor()
        calls = _calls(cursor)
        ended = {}  # nothing ends in a store that the memory service has not brought up to date
        if "valid_until" in {row[1] for row in cursor.execute("PRAGMA table_info(entities)")}:
            ended = dict(
                cursor.execute(
                    "SELECT id, valid_until FROM entities "
                    "WHERE datetime(valid_until) <= datetime('now')"
                )
            )
        entries = []
        for entity_id, name, kind, tier, replaced_by in cursor.execute(
            "SELECT id, name, COALESCE(entity_type, ''), COALESCE(tier, ''), superseded_by "
            "FROM entities WHERE archived_at IS NOT NULL OR superseded_by IS NOT NULL "
            "OR tier IN ('archive', 'quarantine') OR id IN (SELECT value FROM json_each(?)) "
            "ORDER BY id",
            (json.dumps(list(ended)),),
        ).fetchall():
            reasons = write_gate.hiding_marks(cursor, entity_id)
            if entity_id in ended and not reasons:
                reasons.append(
                    f"expired valid_until {ended[entity_id]} (for the search by meaning)"
                )
            if wanted and not any(wanted in reason.lower() for reason in reasons):
                continue
            entry = {
                "id": entity_id,
                "name": name,
                "entity_type": kind,
                "tier": tier,
                "reasons": reasons,
            }
            call = calls.get((replaced_by, entity_id))
            if call:
                entry["replaced_by"] = {"source_id": replaced_by, "at": call[1], **call[2]["caller"]}
            entries.append(entry)
    page = entries[start : start + size]
    return {
        "success": True,
        "total_hidden": len(entries),
        "offset": start,
        "limit": size,
        "count": len(page),
        "hidden_entities": page,
    }
