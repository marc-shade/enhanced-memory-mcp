"""Authorized `supersedes` relation filtering and hidden-entity inspection.

Single source of truth imported by `semantic_vector_tools.py`, `memory_db_service.py`,
`graphrag_tools.py`, `write_gate.py`, and `server.py`.

Security and integrity guarantees (review 2026-12-30):
1. `auto_memory/*` entries are NEVER hidden by a `relations.relation_type = 'supersedes'`
   edge (neither at write time in `add_entity_relationship` nor at read time in search).
   Operator memory files are superseded only via `reconcile_file_memories.py` frontmatter.
2. Writer-authorization parity with `superseded_by`: an open graph relation write has
   at most `TRUST_TOOL` (2) authority (never `TRUST_USER` = 3), and a lower-trust source
   (`TRUST_ASSISTANT` = 1, e.g. `reasoning_lesson/*`) may never hide a higher-trust
   entry (`TRUST_TOOL` = 2 or `TRUST_USER` = 3).
3. Heuristic `context = 'graph_enrichment_nightly'` edges, self-loops, and edges whose
   superseding source entity is hidden (archived, quarantined, archive-tier, or itself
   superseded) never hide a target.
4. `list_hidden_entities()` lists every hidden entry with the exact reason(s) it is
   excluded from `search_nodes` and `semantic_recall`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import write_gate

NOISY_SUPERSEDES_CONTEXT = "graph_enrichment_nightly"

_ASSISTANT_PREFIXES = (
    "reasoning_lesson",
    "pattern_",
    "causal_pattern",
    "distilled_strategy",
    "dream_",
)

# Single static SQL query for standard production schemas (all required columns present).
_AUTHORIZED_SUPERSEDES_SQL = """
SELECT DISTINCT r.to_entity_id
FROM relations r
JOIN entities src ON src.id = r.from_entity_id
JOIN entities dst ON dst.id = r.to_entity_id
WHERE r.relation_type = 'supersedes'
  AND r.from_entity_id != r.to_entity_id
  AND COALESCE(r.context, '') != ?
  AND LOWER(COALESCE(dst.entity_type, '')) NOT LIKE 'auto_memory/%'
  AND LOWER(COALESCE(dst.entity_type, '')) NOT LIKE 'user_%'
  AND COALESCE(dst.trust_rank, 2) <= 2
  AND src.archived_at IS NULL
  AND src.superseded_by IS NULL
  AND COALESCE(src.tier, '') NOT IN ('archive', 'quarantine')
  AND (
      CASE
          WHEN LOWER(COALESCE(src.entity_type, '')) LIKE 'reasoning_lesson%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'pattern_%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'causal_pattern%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'distilled_strategy%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'dream_%'
          THEN 1
          WHEN COALESCE(src.trust_rank, 2) < 2 THEN COALESCE(src.trust_rank, 2)
          ELSE 2
      END
  ) >= (
      CASE
          WHEN LOWER(COALESCE(dst.entity_type, '')) LIKE 'reasoning_lesson%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'pattern_%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'causal_pattern%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'distilled_strategy%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'dream_%'
          THEN 1
          ELSE COALESCE(dst.trust_rank, 2)
      END
  )
"""

_AUTHORIZED_SUPERSEDES_CHUNK_SQL = """
SELECT DISTINCT r.to_entity_id
FROM relations r
JOIN entities src ON src.id = r.from_entity_id
JOIN entities dst ON dst.id = r.to_entity_id
WHERE r.relation_type = 'supersedes'
  AND r.from_entity_id != r.to_entity_id
  AND COALESCE(r.context, '') != ?
  AND LOWER(COALESCE(dst.entity_type, '')) NOT LIKE 'auto_memory/%'
  AND LOWER(COALESCE(dst.entity_type, '')) NOT LIKE 'user_%'
  AND COALESCE(dst.trust_rank, 2) <= 2
  AND src.archived_at IS NULL
  AND src.superseded_by IS NULL
  AND COALESCE(src.tier, '') NOT IN ('archive', 'quarantine')
  AND (
      CASE
          WHEN LOWER(COALESCE(src.entity_type, '')) LIKE 'reasoning_lesson%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'pattern_%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'causal_pattern%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'distilled_strategy%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'dream_%'
          THEN 1
          WHEN COALESCE(src.trust_rank, 2) < 2 THEN COALESCE(src.trust_rank, 2)
          ELSE 2
      END
  ) >= (
      CASE
          WHEN LOWER(COALESCE(dst.entity_type, '')) LIKE 'reasoning_lesson%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'pattern_%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'causal_pattern%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'distilled_strategy%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'dream_%'
          THEN 1
          ELSE COALESCE(dst.trust_rank, 2)
      END
  )
  AND r.to_entity_id IN (SELECT value FROM json_each(?))
"""

_AUTHORIZED_SUPERSEDES_BY_NAME_SQL = """
SELECT dst.name, src.id, src.name, r.context
FROM relations r
JOIN entities src ON src.id = r.from_entity_id
JOIN entities dst ON dst.id = r.to_entity_id
WHERE dst.name IN (SELECT value FROM json_each(?))
  AND r.relation_type = 'supersedes'
  AND r.from_entity_id != r.to_entity_id
  AND COALESCE(r.context, '') != ?
  AND LOWER(COALESCE(dst.entity_type, '')) NOT LIKE 'auto_memory/%'
  AND LOWER(COALESCE(dst.entity_type, '')) NOT LIKE 'user_%'
  AND COALESCE(dst.trust_rank, 2) <= 2
  AND src.archived_at IS NULL
  AND src.superseded_by IS NULL
  AND COALESCE(src.tier, '') NOT IN ('archive', 'quarantine')
  AND (
      CASE
          WHEN LOWER(COALESCE(src.entity_type, '')) LIKE 'reasoning_lesson%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'pattern_%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'causal_pattern%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'distilled_strategy%'
            OR LOWER(COALESCE(src.entity_type, '')) LIKE 'dream_%'
          THEN 1
          WHEN COALESCE(src.trust_rank, 2) < 2 THEN COALESCE(src.trust_rank, 2)
          ELSE 2
      END
  ) >= (
      CASE
          WHEN LOWER(COALESCE(dst.entity_type, '')) LIKE 'reasoning_lesson%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'pattern_%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'causal_pattern%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'distilled_strategy%'
            OR LOWER(COALESCE(dst.entity_type, '')) LIKE 'dream_%'
          THEN 1
          ELSE COALESCE(dst.trust_rank, 2)
      END
  )
ORDER BY r.id DESC
"""

_FULL_ENT_COLS = frozenset(
    {"archived_at", "superseded_by", "tier", "entity_type", "trust_rank"}
)


def is_protected_auto_memory(entity_type: str | None) -> bool:
    """True when `entity_type` is an operator `auto_memory/*` entry."""
    return (entity_type or "").strip().lower().startswith("auto_memory/")


def _effective_source_rank(entity_type: str | None, stored_rank: Any) -> int:
    inferred = write_gate.resolve_trust_rank(None, entity_type or "")
    try:
        rank_val = int(stored_rank) if stored_rank is not None else write_gate.TRUST_TOOL
    except (TypeError, ValueError):
        rank_val = write_gate.TRUST_TOOL
    # Graph relations carry no verified user origin, so source authority caps at TRUST_TOOL (2).
    return min(write_gate.TRUST_TOOL, rank_val, inferred)


def _effective_target_rank(entity_type: str | None, stored_rank: Any) -> int:
    inferred = write_gate.resolve_trust_rank(None, entity_type or "")
    try:
        rank_val = int(stored_rank) if stored_rank is not None else write_gate.TRUST_TOOL
    except (TypeError, ValueError):
        rank_val = write_gate.TRUST_TOOL
    if is_protected_auto_memory(entity_type) or (entity_type or "").strip().lower().startswith("user_"):
        return write_gate.TRUST_USER
    et = (entity_type or "").strip().lower()
    if et.startswith(_ASSISTANT_PREFIXES):
        return min(rank_val, write_gate.TRUST_ASSISTANT)
    return max(rank_val, inferred)


def _edge_authorized(
    src_rec: dict[str, Any],
    dst_rec: dict[str, Any],
    context: Any,
) -> bool:
    if str(context or "").strip() == NOISY_SUPERSEDES_CONTEXT:
        return False
    if src_rec.get("archived_at") is not None:
        return False
    if src_rec.get("superseded_by") is not None:
        return False
    if (src_rec.get("tier") or "") in ("archive", "quarantine"):
        return False
    dst_type = str(dst_rec.get("entity_type") or "")
    if is_protected_auto_memory(dst_type) or dst_type.strip().lower().startswith("user_"):
        return False
    dst_rank = _effective_target_rank(dst_type, dst_rec.get("trust_rank"))
    if dst_rank > write_gate.TRUST_TOOL:
        return False
    src_rank = _effective_source_rank(
        str(src_rec.get("entity_type") or ""), src_rec.get("trust_rank")
    )
    return write_gate.write_rank_permits_update(src_rank, dst_rank)


def authorize_supersedes_relation(
    conn: sqlite3.Connection,
    source_id: int,
    target_id: int,
    *,
    writer_origin: dict[str, str] | None = None,
) -> tuple[bool, str | None, int]:
    """Validate whether `source_id --supersedes--> target_id` may be written.

    Enforces the same writer-authorization rule as `superseded_by` (plus hard
    protection for `auto_memory/*` and `user_*` entries, live-source check, and
    no self-loops). Always fails closed regardless of `ENHANCED_MEMORY_TRUST_LOCK`.

    Returns `(allowed, refusal_reason, effective_writer_rank)`.
    """
    src_i = int(source_id)
    dst_i = int(target_id)
    if src_i == dst_i:
        return False, "self-supersession is not allowed", write_gate.TRUST_ASSISTANT

    cur = conn.cursor()
    ent_cols = {c[1].lower() for c in cur.execute("PRAGMA table_xinfo(entities)").fetchall()}
    has_tr = "trust_rank" in ent_cols
    has_arch = "archived_at" in ent_cols
    has_sup = "superseded_by" in ent_cols
    has_tier = "tier" in ent_cols

    def _fetch_ent(eid: int) -> dict[str, Any] | None:
        c = cur.execute("SELECT * FROM entities WHERE id = ?", (eid,))
        row = c.fetchone()
        if row is None:
            return None
        names = [d[0].lower() for d in (c.description or ())]
        return dict(zip(names, row))

    src = _fetch_ent(src_i)
    dst = _fetch_ent(dst_i)
    if src is None:
        return False, f"source entity {src_i} not found", write_gate.TRUST_ASSISTANT
    if dst is None:
        return False, f"target entity {dst_i} not found", write_gate.TRUST_ASSISTANT

    if (has_arch and src.get("archived_at") is not None) or (
        has_sup and src.get("superseded_by") is not None
    ) or (has_tier and (src.get("tier") or "") in ("archive", "quarantine")):
        return (
            False,
            f"source entity '{src.get('name', src_i)}' is hidden and cannot supersede a live entry",
            write_gate.TRUST_ASSISTANT,
        )

    dst_type = str(dst.get("entity_type") or "")
    dst_name = str(dst.get("name") or dst_i)
    if is_protected_auto_memory(dst_type):
        return (
            False,
            f"auto_memory entry '{dst_name}' cannot be hidden by a supersedes relation; "
            "use reconcile_file_memories frontmatter superseded_by",
            write_gate.TRUST_TOOL,
        )

    src_rank = _effective_source_rank(
        str(src.get("entity_type") or ""), src.get("trust_rank") if has_tr else None
    )
    if writer_origin is not None:
        origin_rank = write_gate.resolve_trust_rank(writer_origin, str(src.get("entity_type") or ""))
        writer_rank = min(src_rank, origin_rank)
    else:
        writer_rank = src_rank

    dst_rank = _effective_target_rank(dst_type, dst.get("trust_rank") if has_tr else None)
    if dst_rank > write_gate.TRUST_TOOL or not write_gate.write_rank_permits_update(writer_rank, dst_rank):
        inc_lbl = write_gate.TRUST_LABELS.get(writer_rank, str(writer_rank))
        ext_lbl = write_gate.TRUST_LABELS.get(dst_rank, str(dst_rank))
        return (
            False,
            f"writer rank {inc_lbl}({writer_rank}) cannot supersede '{dst_name}' "
            f"(rank {ext_lbl}({dst_rank})) via graph relation",
            writer_rank,
        )

    return True, None, writer_rank


def _schema_capabilities(cur: Any) -> tuple[bool, bool, bool]:
    """Return `(has_relations, full_schema, has_rel_context)`."""
    has_rel = bool(
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'relations'"
        ).fetchone()
    )
    if not has_rel:
        return False, False, False
    rel_cols = {c[1].lower() for c in cur.execute("PRAGMA table_xinfo(relations)").fetchall()}
    ent_cols = {c[1].lower() for c in cur.execute("PRAGMA table_xinfo(entities)").fetchall()}
    has_ctx = "context" in rel_cols
    full_schema = has_ctx and _FULL_ENT_COLS.issubset(ent_cols)
    return True, full_schema, has_ctx


def _load_entities_by_id(cur: Any, entity_ids: list[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    unique = list(dict.fromkeys(int(i) for i in entity_ids))
    for i in range(0, len(unique), 500):
        chunk = unique[i : i + 500]
        c = cur.execute(
            "SELECT * FROM entities WHERE id IN (SELECT value FROM json_each(?))",
            (json.dumps(chunk),),
        )
        names = [d[0].lower() for d in (c.description or ())]
        for row in c.fetchall():
            rec = dict(zip(names, row))
            out[int(rec["id"])] = rec
    return out


def load_authorized_superseded_ids(
    conn_or_cursor: Any,
    candidate_ids: list[int] | None = None,
) -> set[int]:
    """Return entity IDs hidden by an authorized `supersedes` relation (single SQL on prod schema)."""
    has_rel, full_schema, has_ctx = _schema_capabilities(conn_or_cursor)
    if not has_rel:
        return set()

    if full_schema:
        if candidate_ids is None:
            return {
                int(r[0])
                for r in conn_or_cursor.execute(
                    _AUTHORIZED_SUPERSEDES_SQL, (NOISY_SUPERSEDES_CONTEXT,)
                ).fetchall()
            }
        unique_ids = list(dict.fromkeys(int(i) for i in candidate_ids))
        if not unique_ids:
            return set()
        matched: set[int] = set()
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            for r in conn_or_cursor.execute(
                _AUTHORIZED_SUPERSEDES_CHUNK_SQL,
                (NOISY_SUPERSEDES_CONTEXT, json.dumps(chunk)),
            ).fetchall():
                matched.add(int(r[0]))
        return matched

    # Schema-compat fallback for minimal test DBs missing optional columns.
    if has_ctx:
        edges = [
            (int(a), int(b), ctx)
            for a, b, ctx in conn_or_cursor.execute(
                "SELECT from_entity_id, to_entity_id, context FROM relations "
                "WHERE relation_type = 'supersedes' AND from_entity_id != to_entity_id"
            ).fetchall()
        ]
    else:
        edges = [
            (int(a), int(b), None)
            for a, b in conn_or_cursor.execute(
                "SELECT from_entity_id, to_entity_id FROM relations "
                "WHERE relation_type = 'supersedes' AND from_entity_id != to_entity_id"
            ).fetchall()
        ]
    if not edges:
        return set()
    needed = {a for a, _, _ in edges} | {b for _, b, _ in edges}
    ent_map = _load_entities_by_id(conn_or_cursor, list(needed))
    sup: set[int] = set()
    for a, b, ctx in edges:
        srec, drec = ent_map.get(a), ent_map.get(b)
        if srec is not None and drec is not None and _edge_authorized(srec, drec, ctx):
            sup.add(b)
    if candidate_ids is not None:
        return sup & {int(i) for i in candidate_ids}
    return sup


def load_authorized_supersedes_by_name(
    conn_or_cursor: Any,
    names: list[str],
) -> dict[str, tuple[int, str, str | None]]:
    """Map target entity name -> (src_id, src_name, context) for authorized `supersedes` edges."""
    if not names:
        return {}
    has_rel, full_schema, has_ctx = _schema_capabilities(conn_or_cursor)
    if not has_rel:
        return {}
    unique_names = list(dict.fromkeys(names))
    out: dict[str, tuple[int, str, str | None]] = {}

    if full_schema:
        for i in range(0, len(unique_names), 500):
            chunk = unique_names[i : i + 500]
            for dst_name, src_id, src_name, ctx in conn_or_cursor.execute(
                _AUTHORIZED_SUPERSEDES_BY_NAME_SQL,
                (json.dumps(chunk), NOISY_SUPERSEDES_CONTEXT),
            ).fetchall():
                out.setdefault(str(dst_name), (int(src_id), str(src_name), ctx))
        return out

    # Schema-compat fallback
    if has_ctx:
        rows = conn_or_cursor.execute(
            "SELECT r.id, r.from_entity_id, r.to_entity_id, r.context "
            "FROM relations r WHERE r.relation_type = 'supersedes' "
            "AND r.from_entity_id != r.to_entity_id ORDER BY r.id DESC"
        ).fetchall()
    else:
        rows = [
            (rid, a, b, None)
            for rid, a, b in conn_or_cursor.execute(
                "SELECT r.id, r.from_entity_id, r.to_entity_id "
                "FROM relations r WHERE r.relation_type = 'supersedes' "
                "AND r.from_entity_id != r.to_entity_id ORDER BY r.id DESC"
            ).fetchall()
        ]
    if not rows:
        return {}
    needed = {int(a) for _, a, _, _ in rows} | {int(b) for _, _, b, _ in rows}
    ent_map = _load_entities_by_id(conn_or_cursor, list(needed))
    want = set(unique_names)
    for _, a, b, ctx in rows:
        srec, drec = ent_map.get(int(a)), ent_map.get(int(b))
        if (
            srec is not None
            and drec is not None
            and str(drec.get("name") or "") in want
            and _edge_authorized(srec, drec, ctx)
        ):
            out.setdefault(
                str(drec["name"]),
                (int(srec["id"]), str(srec.get("name") or srec["id"]), ctx),
            )
    return out


def load_authorized_supersedes_for_id(
    conn_or_cursor: Any,
    entity_id: int,
) -> tuple[int, str, str | None] | None:
    """Return `(src_id, src_name, context)` if `entity_id` is hidden by an authorized `supersedes` edge."""
    row = conn_or_cursor.execute(
        "SELECT name FROM entities WHERE id = ?", (int(entity_id),)
    ).fetchone()
    if not row or not row[0]:
        return None
    found = load_authorized_supersedes_by_name(conn_or_cursor, [str(row[0])])
    return found.get(str(row[0]))


def list_hidden_entities(
    db_or_conn: Path | str | sqlite3.Connection,
    *,
    limit: int = 100,
    offset: int = 0,
    reason_filter: str | None = None,
) -> dict[str, Any]:
    """List hidden entities together with the exact reason(s) each is excluded from search.

    Read-only. Covers archived rows, archive/quarantine tiers, direct `superseded_by`
    (integer ID or TEXT name), expired `valid_until`, and authorized `supersedes` relations.
    """
    owns_conn = not isinstance(db_or_conn, sqlite3.Connection)
    if owns_conn:
        ro_uri = f"{Path(db_or_conn).expanduser().resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
    else:
        conn = db_or_conn
    try:
        cur = conn.cursor()
        ent_cols = {c[1].lower() for c in cur.execute("PRAGMA table_xinfo(entities)").fetchall()}
        if not ent_cols:
            return {"success": True, "total_hidden": 0, "count": 0, "hidden_entities": []}

        has_arch = "archived_at" in ent_cols
        has_sup = "superseded_by" in ent_cols
        has_vu = "valid_until" in ent_cols
        has_tier = "tier" in ent_cols
        has_et = "entity_type" in ent_cols

        # Build authorized relation-supersedes lookup once.
        rel_sup_ids = load_authorized_superseded_ids(cur)
        rel_sup_names: dict[str, tuple[int, str, str | None]] = {}
        if rel_sup_ids:
            rel_ents = _load_entities_by_id(cur, list(rel_sup_ids))
            rel_sup_names = load_authorized_supersedes_by_name(
                cur, [str(e["name"]) for e in rel_ents.values() if e.get("name")]
            )

        # Resolve integer superseded_by IDs to names in one pass.
        id_to_name = {
            int(r[0]): str(r[1])
            for r in cur.execute("SELECT id, name FROM entities").fetchall()
        }

        expired_ids: set[int] = set()
        if has_vu:
            expired_ids = {
                int(r[0])
                for r in cur.execute(
                    "SELECT id FROM entities "
                    "WHERE valid_until IS NOT NULL AND datetime(valid_until) <= datetime('now')"
                ).fetchall()
            }

        c = cur.execute("SELECT * FROM entities ORDER BY id")
        col_names = [d[0].lower() for d in (c.description or ())]
        hidden: list[dict[str, Any]] = []
        rf = (reason_filter or "").strip().lower()

        for row in c.fetchall():
            rec = dict(zip(col_names, row))
            eid = int(rec["id"])
            name = str(rec.get("name") or "")
            tier = str(rec.get("tier") or "") if has_tier else ""
            reasons: list[str] = []
            if has_arch and rec.get("archived_at") is not None:
                reasons.append(f"archived at {rec['archived_at']}")
            if tier in ("archive", "quarantine"):
                reasons.append(f"in tier '{tier}'")
            if has_sup and rec.get("superseded_by") is not None:
                sb = rec["superseded_by"]
                sb_name = id_to_name.get(sb) if isinstance(sb, int) else str(sb)
                reasons.append(f"superseded_by '{sb_name or sb}'")
            if eid in expired_ids:
                reasons.append(f"expired valid_until {rec.get('valid_until')}")
            if name in rel_sup_names:
                src_id, src_name, ctx = rel_sup_names[name]
                ctx_suffix = f" (context={ctx})" if ctx else ""
                reasons.append(
                    f"superseded via relation by '{src_name}' (id={src_id}){ctx_suffix}"
                )

            if not reasons:
                continue
            if rf and not any(rf in r.lower() for r in reasons):
                continue
            hidden.append(
                {
                    "id": eid,
                    "name": name,
                    "entity_type": str(rec.get("entity_type") or "") if has_et else "",
                    "tier": tier,
                    "reasons": reasons,
                }
            )

        safe_off = max(0, int(offset))
        safe_lim = max(1, min(1000, int(limit)))
        page = hidden[safe_off : safe_off + safe_lim]
        return {
            "success": True,
            "total_hidden": len(hidden),
            "offset": safe_off,
            "limit": safe_lim,
            "count": len(page),
            "hidden_entities": page,
        }
    finally:
        if owns_conn:
            conn.close()
