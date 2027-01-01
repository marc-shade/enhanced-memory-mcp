#!/usr/bin/env python3
"""
Drift-free Living Wiki Pages over enhanced-memory SQLite storage.

Clean-room implementation of four load-bearing mechanisms:
1. `StructuredDocument` JSON v2: sections addressed by slug ID and markdown
   blocks addressed by content-hash ID (`b<8hex>`), deterministically rendered
   to markdown so unmentioned blocks remain byte-identical across edits.
2. Typed `delta_ops` (`add_section`, `remove_section`, `append_block`,
   `insert_block`, `replace_block`, `remove_block`) with non-LLM structural
   drift guards (`collapsed_tables`, `table_rows_lost`, `duplicate_block_ids`,
   `empty_sections`) and atomic revision snapshots (`living_page_revisions`).
3. Grounded retraction detection (`check_living_page_retractions`): scans each
   block's `based_on` entity references against the live `entities` table to
   flag blocks whose source memories were deleted, superseded, expired, or
   quarantined, plus watermarked delta entity discovery (`last_entity_id`).
4. Code-enforced earlier-state temporal bracket rule (`merge_temporal_claim`):
   when an older backfilled fact (`incoming_ts < current_ts`) modifies a newer
   claim, preserve the newer value and append `(YYYY-MM-DD: <older fact>)`
   instead of silently overwriting current truth.

All SQL is 100% static parameterized; all schema DDL is additive
(`CREATE TABLE IF NOT EXISTS`).
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import sqlite3
import textwrap
from pathlib import Path
from typing import Any, Optional

from memory_sanitization import strip_injected_memory
from secret_scrubber import scrub_text
from synthesis_verifier import LONGEST, check_freshness, check_grounding, guard_enabled, moment

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9/_-]{0,127}$")
_SECTION_ID_RE = re.compile(r"[^a-z0-9]+")
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")

_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS living_pages (
        slug TEXT PRIMARY KEY,
        folder TEXT NOT NULL DEFAULT '/',
        title TEXT NOT NULL,
        question TEXT NOT NULL,
        doc_json TEXT NOT NULL,
        rendered_markdown TEXT NOT NULL,
        based_on_json TEXT NOT NULL DEFAULT '[]',
        revision INTEGER NOT NULL DEFAULT 1,
        last_entity_id INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_living_pages_folder ON living_pages(folder)",
    """
    CREATE TABLE IF NOT EXISTS living_page_revisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        slug TEXT NOT NULL,
        revision INTEGER NOT NULL,
        doc_json TEXT NOT NULL,
        ops_json TEXT NOT NULL DEFAULT '[]',
        reason TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_living_page_rev_slug ON living_page_revisions(slug, revision)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS living_pages_fts USING fts5(
        slug UNINDEXED,
        title,
        question,
        rendered_markdown,
        tokenize='porter unicode61'
    )
    """,
)


def ensure_living_pages_schema(conn: sqlite3.Connection) -> None:
    """Create living_pages tables and FTS index idempotently."""
    for stmt in _DDL:
        conn.execute(stmt)
    conn.commit()


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(text: str) -> str:
    cleaned = _SECTION_ID_RE.sub("-", (text or "").strip().lower()).strip("-")
    return cleaned[:64] or "section"


def _normalize_slug(slug: str) -> str:
    s = (slug or "").strip().lower().strip("/")
    if not s or not _SLUG_RE.fullmatch(s) or ".." in s:
        raise ValueError(
            f"invalid living page slug {slug!r}: must match [a-z0-9][a-z0-9/_-]{{0,127}} with no '..'"
        )
    return s


def _normalize_folder(folder: Optional[str]) -> str:
    raw = (folder or "/").strip()
    if not raw or raw == "/":
        return "/"
    parts = [p for p in raw.strip("/").split("/") if p]
    if any(p in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", p) for p in parts):
        raise ValueError(f"invalid living page folder {folder!r}")
    return "/" + "/".join(parts)


def compute_block_id(section_id: str, markdown: str, existing_ids: Optional[set[str]] = None) -> str:
    """Deterministic content-hash block ID (`b<8hex>`), disambiguated on collision."""
    digest = hashlib.sha256(f"{section_id}:{markdown.strip()}".encode("utf-8")).hexdigest()[:8]
    base = f"b{digest}"
    if not existing_ids or base not in existing_ids:
        return base
    suffix = 2
    while f"{base}-{suffix}" in existing_ids:
        suffix += 1
    return f"{base}-{suffix}"


def _sanitize_markdown(text: str) -> str:
    stripped = strip_injected_memory(text or "")
    return scrub_text(stripped, field_path="living_page.markdown").text.strip()


def merge_temporal_claim(
    current_text: str,
    current_ts: Optional[str],
    incoming_text: str,
    incoming_ts: Optional[str],
) -> str:
    """Code-enforced earlier-state temporal bracket rule.

    When an older backfilled fact (`incoming_ts < current_ts`) arrives for an
    already-newer claim, keep `current_text` intact and append
    `(YYYY-MM-DD: <incoming_text>)` in brackets rather than overwriting newer
    truth. Idempotent if the bracketed note is already present.
    """
    cur = _sanitize_markdown(current_text)
    inc = _sanitize_markdown(incoming_text)
    if not inc:
        return cur
    if not cur:
        return inc

    def _parse_dt(val: Optional[str]) -> Optional[_dt.datetime]:
        if not val or not isinstance(val, str):
            return None
        s = val.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = _dt.datetime.fromisoformat(s)
        except ValueError:
            try:
                d = _dt.date.fromisoformat(s[:10])
                dt = _dt.datetime(d.year, d.month, d.day, tzinfo=_dt.timezone.utc)
            except ValueError:
                return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return dt

    cur_dt = _parse_dt(current_ts)
    inc_dt = _parse_dt(incoming_ts)

    if cur_dt is not None and inc_dt is not None and inc_dt < cur_dt:
        date_tag = inc_dt.strftime("%Y-%m-%d")
        bracket = f"({date_tag}: {inc})"
        if bracket in cur:
            return cur
        return f"{cur} {bracket}"

    return inc


def normalize_structured_doc(
    title: str,
    question: str,
    sections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate and canonicalize a StructuredDocument v2 payload."""
    clean_title = _sanitize_markdown(title)
    clean_question = _sanitize_markdown(question)
    if not clean_title:
        raise ValueError("living page title cannot be empty")
    if not clean_question:
        raise ValueError("living page question cannot be empty")

    seen_section_ids: set[str] = set()
    seen_block_ids: set[str] = set()
    norm_sections: list[dict[str, Any]] = []
    now_iso = _utc_now_iso()

    for idx, sec in enumerate(sections or []):
        if not isinstance(sec, dict):
            raise ValueError(f"section[{idx}] must be an object")
        heading = _sanitize_markdown(str(sec.get("heading") or ""))
        if not heading:
            raise ValueError(f"section[{idx}] heading cannot be empty")
        sec_id = _slugify(str(sec.get("id") or heading))
        base_sec_id = sec_id
        n = 2
        while sec_id in seen_section_ids:
            sec_id = f"{base_sec_id}-{n}"
            n += 1
        seen_section_ids.add(sec_id)

        norm_blocks: list[dict[str, Any]] = []
        for b_idx, blk in enumerate(sec.get("blocks") or []):
            if isinstance(blk, str):
                md = _sanitize_markdown(blk)
                based_on: list[str] = []
                b_ts = now_iso
                explicit_id = None
            elif isinstance(blk, dict):
                md = _sanitize_markdown(str(blk.get("markdown") or ""))
                raw_based = blk.get("based_on") or []
                based_on = sorted({str(x).strip() for x in raw_based if str(x).strip()})
                b_ts = str(blk.get("updated_at") or now_iso)
                explicit_id = str(blk.get("id")).strip() if blk.get("id") else None
            else:
                raise ValueError(f"section[{idx}].blocks[{b_idx}] must be string or object")
            if not md:
                continue
            bid = (
                explicit_id
                if explicit_id and explicit_id not in seen_block_ids
                else compute_block_id(sec_id, md, seen_block_ids)
            )
            seen_block_ids.add(bid)
            norm_blocks.append(
                {
                    "id": bid,
                    "markdown": md,
                    "based_on": based_on,
                    "updated_at": b_ts,
                }
            )
        norm_sections.append({"id": sec_id, "heading": heading, "blocks": norm_blocks})

    return {
        "schema_version": 2,
        "title": clean_title,
        "question": clean_question,
        "sections": norm_sections,
    }


def render_document(doc: dict[str, Any]) -> str:
    """Deterministically render a StructuredDocument v2 into clean markdown."""
    parts: list[str] = [f"# {doc['title']}"]
    for sec in doc.get("sections", []):
        parts.append(f"## {sec['heading']}")
        for blk in sec.get("blocks", []):
            md = (blk.get("markdown") or "").strip()
            if md:
                parts.append(md)
    return "\n\n".join(parts) + "\n"


def _collect_based_on(doc: dict[str, Any]) -> list[str]:
    refs: set[str] = set()
    for sec in doc.get("sections", []):
        for blk in sec.get("blocks", []):
            for ref in blk.get("based_on", []):
                if ref:
                    refs.add(str(ref))
    return sorted(refs)


def _count_table_rows(markdown: str) -> tuple[int, int]:
    """Return (table_block_count, data_row_count) for markdown tables."""
    lines = (markdown or "").splitlines()
    tables = 0
    rows = 0
    in_table = False
    for i, ln in enumerate(lines):
        if _TABLE_ROW_RE.match(ln):
            if not in_table and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
                in_table = True
                tables += 1
            elif in_table and not _TABLE_SEP_RE.match(ln):
                rows += 1
        else:
            in_table = False
    return tables, rows


def check_structural_drift(
    before_doc: dict[str, Any],
    after_doc: dict[str, Any],
    explicit_removed_sections: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Non-LLM structural integrity check between pre-delta and post-delta docs."""
    removed_ok = explicit_removed_sections or set()
    before_md = render_document(before_doc)
    after_md = render_document(after_doc)

    b_tables, b_rows = _count_table_rows(before_md)
    a_tables, a_rows = _count_table_rows(after_md)

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    empty_sections: list[str] = []
    after_sec_ids: set[str] = set()
    for sec in after_doc.get("sections", []):
        after_sec_ids.add(sec["id"])
        if not sec.get("blocks"):
            empty_sections.append(sec["id"])
        for blk in sec.get("blocks", []):
            bid = blk["id"]
            if bid in seen_ids:
                dup_ids.append(bid)
            seen_ids.add(bid)

    before_sec_ids = {sec["id"] for sec in before_doc.get("sections", [])}
    unexpected_dropped = sorted((before_sec_ids - after_sec_ids) - removed_ok)

    collapsed_tables = b_tables > 0 and a_tables < b_tables
    table_rows_lost = max(0, b_rows - a_rows)
    issues: list[str] = []
    if collapsed_tables:
        issues.append(f"collapsed_tables:{b_tables}->{a_tables}")
    if dup_ids:
        issues.append(f"duplicate_block_ids:{','.join(sorted(set(dup_ids)))}")
    if unexpected_dropped:
        issues.append(f"unexpected_dropped_sections:{','.join(unexpected_dropped)}")

    return {
        "ok": not issues,
        "issues": issues,
        "collapsed_tables": collapsed_tables,
        "table_rows_lost": table_rows_lost,
        "empty_sections": empty_sections,
        "duplicate_block_ids": sorted(set(dup_ids)),
        "unexpected_dropped_sections": unexpected_dropped,
    }


def apply_delta_ops(
    doc: dict[str, Any],
    ops: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply typed surgical delta ops to a StructuredDocument v2.

    Supported ops:
      - {"op": "add_section", "heading": str, "id"?: str, "blocks"?: [...]}
      - {"op": "remove_section", "section_id": str}
      - {"op": "append_block", "section_id": str, "markdown": str, "based_on"?: [...], "updated_at"?: str}
      - {"op": "insert_block", "section_id": str, "after_block_id": str, "markdown": str, "based_on"?: [...], "updated_at"?: str}
      - {"op": "replace_block", "block_id": str, "markdown": str, "based_on"?: [...], "incoming_ts"?: str}
      - {"op": "remove_block", "block_id": str}

    Unmentioned sections and blocks are preserved verbatim (same IDs, same bytes).
    Raises `ValueError` on any invalid op or missing target so failed deltas
    never partially mutate or advance the watermark.
    """
    if not isinstance(ops, list):
        raise ValueError("ops must be a list of delta operation dicts")

    updated = copy.deepcopy(doc)
    now_iso = _utc_now_iso()
    explicit_removed_sections: set[str] = set()

    def _all_block_ids() -> set[str]:
        return {
            blk["id"]
            for sec in updated.get("sections", [])
            for blk in sec.get("blocks", [])
        }

    def _find_section(section_id: str) -> dict[str, Any]:
        for sec in updated.get("sections", []):
            if sec["id"] == section_id:
                return sec
        raise ValueError(f"section_id not found: {section_id!r}")

    def _find_block(block_id: str) -> tuple[dict[str, Any], int]:
        for sec in updated.get("sections", []):
            for idx, blk in enumerate(sec.get("blocks", [])):
                if blk["id"] == block_id:
                    return sec, idx
        raise ValueError(f"block_id not found: {block_id!r}")

    for idx, op_obj in enumerate(ops):
        if not isinstance(op_obj, dict):
            raise ValueError(f"ops[{idx}] must be a dict")
        kind = str(op_obj.get("op") or "").strip().lower()

        if kind == "add_section":
            heading = _sanitize_markdown(str(op_obj.get("heading") or ""))
            if not heading:
                raise ValueError(f"ops[{idx}] add_section requires non-empty heading")
            sec_id = _slugify(str(op_obj.get("id") or heading))
            if any(s["id"] == sec_id for s in updated["sections"]):
                raise ValueError(f"ops[{idx}] section already exists: {sec_id!r}")
            existing_bids = _all_block_ids()
            new_blocks: list[dict[str, Any]] = []
            for raw_blk in op_obj.get("blocks") or []:
                if isinstance(raw_blk, str):
                    md, based_on = _sanitize_markdown(raw_blk), []
                elif isinstance(raw_blk, dict):
                    md = _sanitize_markdown(str(raw_blk.get("markdown") or ""))
                    based_on = sorted(
                        {str(x).strip() for x in (raw_blk.get("based_on") or []) if str(x).strip()}
                    )
                else:
                    raise ValueError(f"ops[{idx}] invalid block entry")
                if not md:
                    continue
                bid = compute_block_id(sec_id, md, existing_bids)
                existing_bids.add(bid)
                new_blocks.append(
                    {"id": bid, "markdown": md, "based_on": based_on, "updated_at": now_iso}
                )
            updated["sections"].append(
                {"id": sec_id, "heading": heading, "blocks": new_blocks}
            )

        elif kind == "remove_section":
            sec_id = str(op_obj.get("section_id") or "").strip()
            before_len = len(updated["sections"])
            updated["sections"] = [s for s in updated["sections"] if s["id"] != sec_id]
            if len(updated["sections"]) == before_len:
                raise ValueError(f"ops[{idx}] remove_section target not found: {sec_id!r}")
            explicit_removed_sections.add(sec_id)

        elif kind == "append_block":
            sec_id = str(op_obj.get("section_id") or "").strip()
            sec = _find_section(sec_id)
            md = _sanitize_markdown(str(op_obj.get("markdown") or ""))
            if not md:
                raise ValueError(f"ops[{idx}] append_block requires non-empty markdown")
            based_on = sorted(
                {str(x).strip() for x in (op_obj.get("based_on") or []) if str(x).strip()}
            )
            bid = compute_block_id(sec_id, md, _all_block_ids())
            sec["blocks"].append(
                {
                    "id": bid,
                    "markdown": md,
                    "based_on": based_on,
                    "updated_at": str(op_obj.get("updated_at") or now_iso),
                }
            )

        elif kind == "insert_block":
            sec_id = str(op_obj.get("section_id") or "").strip()
            after_id = str(op_obj.get("after_block_id") or "").strip()
            sec = _find_section(sec_id)
            md = _sanitize_markdown(str(op_obj.get("markdown") or ""))
            if not md:
                raise ValueError(f"ops[{idx}] insert_block requires non-empty markdown")
            pos = next(
                (i for i, b in enumerate(sec["blocks"]) if b["id"] == after_id),
                None,
            )
            if pos is None:
                raise ValueError(
                    f"ops[{idx}] after_block_id {after_id!r} not found in section {sec_id!r}"
                )
            based_on = sorted(
                {str(x).strip() for x in (op_obj.get("based_on") or []) if str(x).strip()}
            )
            bid = compute_block_id(sec_id, md, _all_block_ids())
            sec["blocks"].insert(
                pos + 1,
                {
                    "id": bid,
                    "markdown": md,
                    "based_on": based_on,
                    "updated_at": str(op_obj.get("updated_at") or now_iso),
                },
            )

        elif kind == "replace_block":
            block_id = str(op_obj.get("block_id") or "").strip()
            sec, b_idx = _find_block(block_id)
            existing = sec["blocks"][b_idx]
            incoming_md = _sanitize_markdown(str(op_obj.get("markdown") or ""))
            if not incoming_md:
                raise ValueError(f"ops[{idx}] replace_block requires non-empty markdown")
            incoming_ts = op_obj.get("incoming_ts")
            merged_md = merge_temporal_claim(
                existing["markdown"],
                existing.get("updated_at"),
                incoming_md,
                str(incoming_ts) if incoming_ts else None,
            )
            if "based_on" in op_obj and op_obj["based_on"] is not None:
                merged_based = sorted(
                    {
                        str(x).strip()
                        for x in (
                            list(existing.get("based_on") or []) + list(op_obj["based_on"])
                            if merged_md != incoming_md
                            else list(op_obj["based_on"])
                        )
                        if str(x).strip()
                    }
                )
            else:
                merged_based = list(existing.get("based_on") or [])

            other_ids = _all_block_ids() - {block_id}
            new_bid = compute_block_id(sec["id"], merged_md, other_ids)
            sec["blocks"][b_idx] = {
                "id": new_bid,
                "markdown": merged_md,
                "based_on": merged_based,
                "updated_at": (
                    existing.get("updated_at") or now_iso
                    if merged_md != incoming_md
                    else str(incoming_ts or now_iso)
                ),
            }

        elif kind == "remove_block":
            block_id = str(op_obj.get("block_id") or "").strip()
            sec, b_idx = _find_block(block_id)
            sec["blocks"].pop(b_idx)

        else:
            raise ValueError(f"ops[{idx}] unsupported op {kind!r}")

    drift = check_structural_drift(doc, updated, explicit_removed_sections)
    return updated, drift


def _sync_fts_row(conn: sqlite3.Connection, slug: str, title: str, question: str, rendered: str) -> None:
    conn.execute("DELETE FROM living_pages_fts WHERE slug = ?", (slug,))
    conn.execute(
        "INSERT INTO living_pages_fts (slug, title, question, rendered_markdown) VALUES (?, ?, ?, ?)",
        (slug, title, question, rendered),
    )


def _current_max_entity_id(conn: sqlite3.Connection) -> int:
    has_entities = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entities'"
    ).fetchone()
    if not has_entities:
        return 0
    row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM entities").fetchone()
    return int(row[0] or 0) if row else 0


def upsert_living_page(
    db_path: str | Path,
    slug: str,
    title: str,
    question: str,
    sections: list[dict[str, Any]],
    *,
    folder: str = "/",
    last_entity_id: Optional[int] = None,
    reason: str = "upsert",
) -> dict[str, Any]:
    """Create or replace a living page and snapshot its revision."""
    norm_slug = _normalize_slug(slug)
    norm_folder = _normalize_folder(folder)
    doc = normalize_structured_doc(title, question, sections)
    rendered = render_document(doc)
    based_on = _collect_based_on(doc)
    doc_json = json.dumps(doc, ensure_ascii=False)
    based_json = json.dumps(based_on, ensure_ascii=False)

    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        watermark = (
            int(last_entity_id) if last_entity_id is not None else _current_max_entity_id(conn)
        )
        existing = conn.execute(
            "SELECT revision FROM living_pages WHERE slug = ?", (norm_slug,)
        ).fetchone()
        if existing is None:
            rev = 1
            conn.execute(
                """
                INSERT INTO living_pages
                    (slug, folder, title, question, doc_json, rendered_markdown,
                     based_on_json, revision, last_entity_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_slug,
                    norm_folder,
                    doc["title"],
                    doc["question"],
                    doc_json,
                    rendered,
                    based_json,
                    rev,
                    watermark,
                ),
            )
        else:
            rev = int(existing[0]) + 1
            conn.execute(
                """
                UPDATE living_pages
                SET folder = ?, title = ?, question = ?, doc_json = ?,
                    rendered_markdown = ?, based_on_json = ?, revision = ?,
                    last_entity_id = ?, updated_at = CURRENT_TIMESTAMP
                WHERE slug = ?
                """,
                (
                    norm_folder,
                    doc["title"],
                    doc["question"],
                    doc_json,
                    rendered,
                    based_json,
                    rev,
                    watermark,
                    norm_slug,
                ),
            )
        conn.execute(
            """
            INSERT INTO living_page_revisions (slug, revision, doc_json, ops_json, reason)
            VALUES (?, ?, ?, '[]', ?)
            """,
            (norm_slug, rev, doc_json, str(reason or "upsert")[:200]),
        )
        _sync_fts_row(conn, norm_slug, doc["title"], doc["question"], rendered)
        conn.commit()
    finally:
        conn.close()

    return {
        "success": True,
        "slug": norm_slug,
        "folder": norm_folder,
        "revision": rev,
        "last_entity_id": watermark,
        "section_count": len(doc["sections"]),
        "block_count": sum(len(s["blocks"]) for s in doc["sections"]),
        "based_on_count": len(based_on),
        "document": doc,
    }


def apply_living_page_delta(
    db_path: str | Path,
    slug: str,
    ops: list[dict[str, Any]],
    *,
    last_entity_id: Optional[int] = None,
    allow_drift: bool = False,
    reason: str = "delta",
) -> dict[str, Any]:
    """Apply surgical `delta_ops` to an existing living page.

    Refuses to commit or advance `last_entity_id` if any op is invalid or if
    structural drift is detected (unless `allow_drift=True`).
    """
    norm_slug = _normalize_slug(slug)
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        row = conn.execute(
            "SELECT folder, doc_json, revision, last_entity_id FROM living_pages WHERE slug = ?",
            (norm_slug,),
        ).fetchone()
        if row is None:
            return {"success": False, "error": f"living page not found: {norm_slug!r}"}
        folder, raw_doc, cur_rev, cur_watermark = row
        before_doc = json.loads(raw_doc)
        after_doc, drift = apply_delta_ops(before_doc, ops)
        if not drift["ok"] and not allow_drift:
            return {
                "success": False,
                "error": "structural drift check failed; watermark not advanced",
                "drift": drift,
                "slug": norm_slug,
                "revision": int(cur_rev),
                "last_entity_id": int(cur_watermark),
            }

        rendered = render_document(after_doc)
        based_on = _collect_based_on(after_doc)
        new_rev = int(cur_rev) + 1
        new_watermark = (
            max(int(cur_watermark), int(last_entity_id))
            if last_entity_id is not None
            else max(int(cur_watermark), _current_max_entity_id(conn))
        )
        doc_json = json.dumps(after_doc, ensure_ascii=False)
        conn.execute(
            """
            UPDATE living_pages
            SET title = ?, question = ?, doc_json = ?, rendered_markdown = ?,
                based_on_json = ?, revision = ?, last_entity_id = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE slug = ?
            """,
            (
                after_doc["title"],
                after_doc["question"],
                doc_json,
                rendered,
                json.dumps(based_on, ensure_ascii=False),
                new_rev,
                new_watermark,
                norm_slug,
            ),
        )
        conn.execute(
            """
            INSERT INTO living_page_revisions (slug, revision, doc_json, ops_json, reason)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                norm_slug,
                new_rev,
                doc_json,
                json.dumps(ops, ensure_ascii=False),
                str(reason or "delta")[:200],
            ),
        )
        _sync_fts_row(conn, norm_slug, after_doc["title"], after_doc["question"], rendered)
        conn.commit()
    finally:
        conn.close()

    return {
        "success": True,
        "slug": norm_slug,
        "folder": folder,
        "revision": new_rev,
        "last_entity_id": new_watermark,
        "ops_applied": len(ops),
        "drift": drift,
        "document": after_doc,
        "rendered_markdown": rendered,
    }


def get_living_page(db_path: str | Path, slug: str) -> dict[str, Any]:
    """Fetch a living page with its StructuredDocument, block IDs, and markdown."""
    norm_slug = _normalize_slug(slug)
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        row = conn.execute(
            """
            SELECT slug, folder, title, question, doc_json, rendered_markdown,
                   based_on_json, revision, last_entity_id, created_at, updated_at
            FROM living_pages WHERE slug = ?
            """,
            (norm_slug,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return {"success": False, "error": f"living page not found: {norm_slug!r}"}
    return {
        "success": True,
        "slug": row[0],
        "folder": row[1],
        "title": row[2],
        "question": row[3],
        "document": json.loads(row[4]),
        "rendered_markdown": row[5],
        "based_on": json.loads(row[6]),
        "revision": int(row[7]),
        "last_entity_id": int(row[8]),
        "created_at": row[9],
        "updated_at": row[10],
    }


def list_living_pages(db_path: str | Path, folder: Optional[str] = None) -> dict[str, Any]:
    """List living pages (optionally filtered to a folder prefix)."""
    norm_folder = _normalize_folder(folder) if folder is not None else None
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        if norm_folder is None:
            rows = conn.execute(
                """
                SELECT slug, folder, title, question, revision, last_entity_id, updated_at
                FROM living_pages ORDER BY folder, slug
                """
            ).fetchall()
        else:
            prefix = norm_folder.rstrip("/") + "/%"
            rows = conn.execute(
                """
                SELECT slug, folder, title, question, revision, last_entity_id, updated_at
                FROM living_pages
                WHERE folder = ? OR folder LIKE ?
                ORDER BY folder, slug
                """,
                (norm_folder, prefix),
            ).fetchall()
    finally:
        conn.close()

    return {
        "success": True,
        "count": len(rows),
        "pages": [
            {
                "slug": r[0],
                "folder": r[1],
                "title": r[2],
                "question": r[3],
                "revision": int(r[4]),
                "last_entity_id": int(r[5]),
                "updated_at": r[6],
            }
            for r in rows
        ],
    }


def search_living_pages(
    db_path: str | Path,
    query: str,
    limit: int = 10,
) -> dict[str, Any]:
    """Search living pages via FTS5 with safe parameterized LIKE fallback."""
    tokens = re.findall(r"[\w']+", query or "")
    if not tokens:
        return {"success": True, "query": query, "results": []}
    fts_query = " ".join('"' + t.replace('"', '""') + '"' for t in tokens)
    lim = max(1, min(int(limit), 100))

    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        try:
            rows = conn.execute(
                """
                SELECT p.slug, p.folder, p.title, p.question, p.revision,
                       bm25(living_pages_fts) AS rank,
                       snippet(living_pages_fts, 3, '', '', '...', 24) AS snip
                FROM living_pages_fts
                JOIN living_pages p ON p.slug = living_pages_fts.slug
                WHERE living_pages_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, lim),
            ).fetchall()
        except sqlite3.OperationalError:
            like = "%" + query.replace("%", "%%") + "%"
            rows = conn.execute(
                """
                SELECT slug, folder, title, question, revision, 0.0 AS rank,
                       substr(rendered_markdown, 1, 180) AS snip
                FROM living_pages
                WHERE title LIKE ? OR question LIKE ? OR rendered_markdown LIKE ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (like, like, like, lim),
            ).fetchall()
    finally:
        conn.close()

    return {
        "success": True,
        "query": query,
        "results": [
            {
                "slug": r[0],
                "folder": r[1],
                "title": r[2],
                "question": r[3],
                "revision": int(r[4]),
                "score": 0.0 if not r[5] else round(-float(r[5]), 6),
                "snippet": r[6] or "",
            }
            for r in rows
        ],
    }


def check_living_page_retractions(
    db_path: str | Path,
    slug: Optional[str] = None,
    *,
    pending_limit: int = 25,
) -> dict[str, Any]:
    """Detect retracted/superseded/expired `based_on` sources and pending delta entities."""
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        if slug is not None:
            norm_slug = _normalize_slug(slug)
            page_rows = conn.execute(
                "SELECT slug, doc_json, last_entity_id FROM living_pages WHERE slug = ?",
                (norm_slug,),
            ).fetchall()
            if not page_rows:
                return {"success": False, "error": f"living page not found: {norm_slug!r}"}
        else:
            page_rows = conn.execute(
                "SELECT slug, doc_json, last_entity_id FROM living_pages ORDER BY slug"
            ).fetchall()

        has_entities = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entities'"
            ).fetchone()
        )
        entity_cols = (
            {r[1] for r in conn.execute("PRAGMA table_info(entities)").fetchall()}
            if has_entities
            else set()
        )
        has_tier = "tier" in entity_cols
        has_archived_at = "archived_at" in entity_cols

        # Gather all referenced entity names across inspected pages.
        all_refs: set[str] = set()
        parsed_pages: list[tuple[str, dict[str, Any], int]] = []
        for p_slug, raw_doc, wm in page_rows:
            doc = json.loads(raw_doc)
            parsed_pages.append((p_slug, doc, int(wm)))
            all_refs.update(_collect_based_on(doc))

        live_state: dict[str, dict[str, Any]] = {}
        if has_entities and all_refs:
            ref_list = sorted(all_refs)
            for i in range(0, len(ref_list), 500):
                chunk = ref_list[i : i + 500]
                if has_tier and has_archived_at:
                    sql = """
                        SELECT e.id, e.name, e.superseded_by, e.valid_until,
                               (e.valid_until IS NOT NULL AND datetime(e.valid_until) <= datetime('now')),
                               (SELECT s.name FROM entities s WHERE s.id = e.superseded_by),
                               e.tier,
                               e.archived_at
                        FROM entities e
                        WHERE e.name IN (SELECT value FROM json_each(?))
                    """
                elif has_tier:
                    sql = """
                        SELECT e.id, e.name, e.superseded_by, e.valid_until,
                               (e.valid_until IS NOT NULL AND datetime(e.valid_until) <= datetime('now')),
                               (SELECT s.name FROM entities s WHERE s.id = e.superseded_by),
                               e.tier,
                               NULL
                        FROM entities e
                        WHERE e.name IN (SELECT value FROM json_each(?))
                    """
                else:
                    sql = """
                        SELECT e.id, e.name, e.superseded_by, e.valid_until,
                               (e.valid_until IS NOT NULL AND datetime(e.valid_until) <= datetime('now')),
                               (SELECT s.name FROM entities s WHERE s.id = e.superseded_by),
                               NULL,
                               NULL
                        FROM entities e
                        WHERE e.name IN (SELECT value FROM json_each(?))
                    """
                for row in conn.execute(sql, (json.dumps(chunk),)):
                    live_state[row[1]] = {
                        "id": int(row[0]),
                        "superseded_by": row[2],
                        "valid_until": row[3],
                        "expired": bool(row[4]),
                        "superseded_by_name": row[5],
                        "tier": row[6],
                        "archived_at": row[7],
                    }

        reports: list[dict[str, Any]] = []
        for p_slug, doc, wm in parsed_pages:
            retracted_blocks: list[dict[str, Any]] = []
            for sec in doc.get("sections", []):
                for blk in sec.get("blocks", []):
                    reasons: list[dict[str, Any]] = []
                    for ref in blk.get("based_on", []):
                        st = live_state.get(ref)
                        if not has_entities:
                            continue
                        if st is None:
                            reasons.append({"source": ref, "status": "deleted"})
                        elif st.get("superseded_by") is not None:
                            reasons.append(
                                {
                                    "source": ref,
                                    "status": "superseded",
                                    "superseded_by": st.get("superseded_by_name")
                                    or st.get("superseded_by"),
                                }
                            )
                        elif st.get("expired"):
                            reasons.append(
                                {
                                    "source": ref,
                                    "status": "expired",
                                    "valid_until": st.get("valid_until"),
                                }
                            )
                        elif st.get("archived_at") is not None or st.get("tier") in ("quarantine", "archive", "archived"):
                            reasons.append(
                                {
                                    "source": ref,
                                    "status": "quarantine"
                                    if st.get("tier") == "quarantine"
                                    else "archived",
                                }
                            )
                    if reasons:
                        retracted_blocks.append(
                            {
                                "section_id": sec["id"],
                                "block_id": blk["id"],
                                "reasons": reasons,
                            }
                        )

            pending_count = 0
            pending_sample: list[dict[str, Any]] = []
            max_entity_id = wm
            if has_entities:
                max_row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM entities").fetchone()
                max_entity_id = max(wm, int(max_row[0] or 0)) if max_row else wm
                pending_count = int(
                    conn.execute(
                        """
                        SELECT COUNT(*) FROM entities
                        WHERE id > ? AND superseded_by IS NULL
                          AND entity_type NOT LIKE 'reasoning_lesson%'
                          AND entity_type NOT LIKE 'session_episode/%'
                          AND name NOT LIKE 'canary:%'
                        """,
                        (wm,),
                    ).fetchone()[0]
                    or 0
                )
                for er in conn.execute(
                    """
                    SELECT id, name, entity_type, created_at
                    FROM entities
                    WHERE id > ? AND superseded_by IS NULL
                      AND entity_type NOT LIKE 'reasoning_lesson%'
                      AND entity_type NOT LIKE 'session_episode/%'
                      AND name NOT LIKE 'canary:%'
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (wm, max(1, min(int(pending_limit), 100))),
                ):
                    pending_sample.append(
                        {
                            "id": int(er[0]),
                            "name": er[1],
                            "entity_type": er[2],
                            "created_at": er[3],
                        }
                    )

            reports.append(
                {
                    "slug": p_slug,
                    "needs_retraction": bool(retracted_blocks),
                    "retracted_blocks": retracted_blocks,
                    "last_entity_id": wm,
                    "max_entity_id": max_entity_id,
                    "pending_new_entities": pending_count,
                    "pending_sample": pending_sample,
                }
            )
    finally:
        conn.close()

    return {
        "success": True,
        "pages_checked": len(reports),
        "pages_needing_retraction": sum(1 for r in reports if r["needs_retraction"]),
        "reports": reports,
    }


def export_living_pages_markdown(
    db_path: str | Path,
    output_dir: str | Path,
    *,
    folder: Optional[str] = None,
) -> dict[str, Any]:
    """Project living pages onto disk as markdown files with YAML frontmatter (`0600`)."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    norm_folder = _normalize_folder(folder) if folder is not None else None

    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_living_pages_schema(conn)
        if norm_folder is None:
            rows = conn.execute(
                """
                SELECT slug, folder, title, question, rendered_markdown,
                       based_on_json, revision, last_entity_id, updated_at
                FROM living_pages ORDER BY folder, slug
                """
            ).fetchall()
        else:
            prefix = norm_folder.rstrip("/") + "/%"
            rows = conn.execute(
                """
                SELECT slug, folder, title, question, rendered_markdown,
                       based_on_json, revision, last_entity_id, updated_at
                FROM living_pages
                WHERE folder = ? OR folder LIKE ?
                ORDER BY folder, slug
                """,
                (norm_folder, prefix),
            ).fetchall()
    finally:
        conn.close()

    written: list[str] = []
    for slug, p_folder, title, question, md, based_json, rev, wm, updated_at in rows:
        rel_dir = Path(p_folder.lstrip("/")) if p_folder != "/" else Path(".")
        fname = slug.replace("/", "__") + ".md"
        dest = (out_root / rel_dir / fname).resolve()
        # Reject any path traversal escaping out_root
        if out_root not in dest.parents:
            raise ValueError(f"refusing export path outside output_dir: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        based_on = json.loads(based_json)
        frontmatter = (
            "---\n"
            f"slug: {json.dumps(slug)}\n"
            f"folder: {json.dumps(p_folder)}\n"
            f"title: {json.dumps(title)}\n"
            f"question: {json.dumps(question)}\n"
            f"revision: {int(rev)}\n"
            f"last_entity_id: {int(wm)}\n"
            f"based_on_count: {len(based_on)}\n"
            f"updated_at: {json.dumps(updated_at or '')}\n"
            "---\n\n"
        )
        fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (frontmatter + md).encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(dest, 0o600)
        written.append(str(dest))

    return {
        "success": True,
        "output_dir": str(out_root),
        "exported_count": len(written),
        "files": written,
    }


_REFRESH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "from", "are", "was", "were",
        "not", "but", "have", "has", "had", "all", "any", "can", "will", "how",
        "what", "when", "where", "why", "who", "into", "onto", "over", "under",
        "about", "more", "most", "some", "such", "only", "also", "then", "than",
        "very", "just", "does", "did", "should", "would", "could", "each", "other",
        "their", "there", "here", "these", "those", "been", "being", "your", "our",
        "its", "after", "before", "between", "through", "during", "without", "within",
        "across", "using", "used", "use", "via", "per", "may", "must", "still",
    }
)
_REFRESH_CFGI_RE = re.compile(r"\bcfgi\b", re.IGNORECASE)
_REFRESH_EXCLUDED_TYPES = ("reasoning_lesson", "session_episode/")


def _refresh_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", (text or "").lower())
        if tok not in _REFRESH_STOPWORDS and not tok.isdigit()
    }


def _block_has_table(markdown: str) -> bool:
    return any(_TABLE_ROW_RE.match(ln) for ln in (markdown or "").splitlines())


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _validated_ollama_base(url: Optional[str]) -> Optional[str]:
    import urllib.parse

    raw = (
        url
        or os.environ.get("EM_DISTILL_OLLAMA_URL")
        or os.environ.get("MEMORY_OLLAMA_URL")
        or "http://127.0.0.1:11434"
    ).strip()
    if not raw:
        return None
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        return None
    return raw.rstrip("/")


def _ollama_post_json(
    base_url: str, path: str, payload: dict[str, Any], timeout: float
) -> Optional[dict[str, Any]]:
    import urllib.error
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise urllib.error.HTTPError(newurl, code, "redirect refused", headers, fp)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(2 * 1024 * 1024)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot / (na * nb))


def _ollama_embed_texts(
    texts: list[str],
    *,
    ollama_url: Optional[str] = None,
    model: str = "embeddinggemma",
    timeout: float = 6.0,
) -> Optional[list[list[float]]]:
    if not texts:
        return []
    base = _validated_ollama_base(ollama_url)
    if not base:
        return None
    data = _ollama_post_json(
        base, "/api/embed", {"model": model, "input": texts}, timeout=timeout
    )
    if not data:
        return None
    embs = data.get("embeddings")
    if isinstance(embs, list) and len(embs) == len(texts):
        return [[float(v) for v in row] for row in embs if isinstance(row, list)]
    return None


def _ollama_synthesize_delta_bullet(
    page_title: str,
    page_question: str,
    ent: dict[str, Any],
    today: str,
    *,
    ollama_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 20.0,
) -> Optional[str]:
    base = _validated_ollama_base(ollama_url)
    if not base:
        return None
    llm = (model or os.environ.get("EM_DISTILL_MODEL") or "gemma4:e4b-it-q8_0").strip()
    ent_name = _sanitize_markdown(str(ent.get("name") or ""))
    ent_summary = _sanitize_markdown(str(ent.get("summary") or ""))
    if not ent_name or _REFRESH_CFGI_RE.search(f"{ent_name} {ent_summary}"):
        return None
    prompt = (
        f"Wiki page: {page_title}\n"
        f"Question: {page_question}\n"
        f"New entity: {ent_name}\n"
        f"Source note: {ent_summary}\n\n"
        "Write ONE concise factual sentence (under 180 characters, no preamble, no em dashes, "
        "plain ASCII) summarizing only what the source note adds to this wiki page."
    )
    data = _ollama_post_json(
        base,
        "/api/chat",
        {
            "model": llm,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1, "num_predict": 96},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    if not data:
        return None
    msg = data.get("message")
    content = str((msg or {}).get("content") or "").strip() if isinstance(msg, dict) else ""
    if not content:
        return None
    clean = _sanitize_markdown(content.splitlines()[0].lstrip("-*• ").strip())
    if not clean or _REFRESH_CFGI_RE.search(clean):
        return None
    clean = clean.replace("\u2014", " - ")[:220]
    return f"- **{ent_name}** ({today}): {clean}"


def _moment(stamp: Any) -> Optional[float]:
    try:
        return moment(stamp)
    except (ValueError, OverflowError):
        return None


def _day(stamp: Optional[float]) -> str:
    return _dt.datetime.fromtimestamp(stamp, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M") if stamp is not None else ""


def _first_line(text: str) -> str:
    """The first line, cut between words: half a number would be a wrong one."""
    return textwrap.shorten(next(iter(text.splitlines()), ""), 240, placeholder=" ...")


def _cut_to_fit(texts: list[str], space: int) -> list[str]:
    """As much of the texts as `space` characters hold, cut between words."""
    fitting = []
    for text in texts:
        fitting.append(text if len(text) <= space else text[: max(space, 0)].rpartition(" ")[0])
        space -= len(fitting[-1])
    return fitting


def _checked_line(
    text: str, page_title: str, page_question: str, ent: dict[str, Any]
) -> tuple[str, Optional[str]]:
    """What the page says about an entity, and why the model's sentence was refused (None when it was not).

    The model saw only the first observation, so its sentence is checked against that one. The title and the
    question of the page and the name of the entity give it names, but no values; when they are too long for the
    check, it gets the beginning of them, because that is no fault of the sentence. When the check refuses it, or
    there is none, the observation's own first line stands there. Whether a later observation replaced any of it
    is not judged: unless the line says what the newest one says, it gets its date, and the newest observation
    stands beside it. Without an observation the line is empty: a summary can only be a "[Context: ...]" line then.
    """
    if not ent["history"]:
        return "", "there is no observation to check it against" if text else None
    (record, written), *others = ent["history"]
    names = _cut_to_fit([ent["name"], page_title, page_question], LONGEST - len(text) - len(record))
    verdict = check_grounding(text, [record], names) if text else None
    line = text if verdict and verdict.ok else _first_line(record)
    reason = verdict.reason if verdict else None
    since = _moment(written)
    dated = [(_moment(stamp), other) for other, stamp in others]
    later = [(when, other) for when, other in dated if None in (when, since) or when > since]  # no date: may be later
    dates = [when for when, _ in later]
    if not later or (  # the newest one counts; without the date of each, nobody knows which one that is
        None not in dates
        and check_freshness(line, [(record, min(dates) - 1), *((other, when) for when, other in later)]).ok
    ):
        return line, reason
    when, newest = max(enumerate(later), key=lambda n: (n[1][0] is not None, n[1][0] or 0.0, n[0]))[1]
    count = "newer note" if len(later) == 1 else f"{len(later)} newer notes, the last"
    of_day = f" of {_day(when)}" if when is not None else ", undated"
    as_of = f"as of {_day(since)}" if since is not None else "undated"
    return f"{line} ({as_of}; {count}{of_day}: {_first_line(newest)})", reason


def refresh_living_pages(
    db_path: str | Path,
    *,
    slug: Optional[str] = None,
    dry_run: bool = False,
    max_new_entities_per_page: int = 5,
    min_match_score: float = 0.45,
    pending_limit: int = 50,
    use_semantic: bool = True,
    min_semantic_score: float = 0.36,
    use_llm: bool = False,
    ollama_url: Optional[str] = None,
    embed_model: str = "embeddinggemma",
    llm_model: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministically refresh Living Wiki Pages from retracted sources and curated deltas.

    1. Resolves blocks flagged by `check_living_page_retractions`:
       - `superseded` with a visible live replacement entity: swaps `based_on` to the live
         replacement and appends a timestamped supersession note (preserving markdown tables
         and prior claim history).
       - `deleted`, `expired`, `archived`, or `quarantine` (or unreplaced supersession):
         marks the block `[RETRACTED YYYY-MM-DD: ...]` and prunes the stale `based_on` tag
         so subsequent audits do not re-flag the same block while `living_page_revisions`
         retains the full audit trail.
    2. Scans new entities past `last_entity_id` that pass visibility (`cluster`/`public`),
       non-CFGI, non-archived, non-superseded, non-canary, and non-lesson/episode filters.
       Matches via lexical anchor overlap and (when `use_semantic=True`) local loopback
       `embeddinggemma` cosine similarity. High-precision matches are appended to
       `Recent Updates` via typed `delta_ops` (with optional bounded local Ollama bullet
       synthesis when `use_llm=True`), passing secret scrubbing and drift guards.
    3. Advances `last_entity_id` to the highest scanned entity ID when `dry_run=False`,
       except when `use_semantic=True` failed transiently with unscored pending entities
       and 0 ops planned (watermark preserved so entities are not silently skipped).

    While EM_SYNTHESIS_GUARD is on (see synthesis_verifier), a bullet that the model wrote is
    published only if its values and negations agree with the observation it was written from;
    otherwise that observation's first line takes its place. When the entity has later
    observations that say something else, the bullet gets its date, and the newest observation
    stands beside it. The result lists refused bullets under `llm_bullets_rejected`.
    """
    guard = use_llm and not dry_run and guard_enabled()
    audit = check_living_page_retractions(db_path, slug=slug, pending_limit=pending_limit)
    if not audit.get("success"):
        return audit

    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    max_new = max(0, min(20, int(max_new_entities_per_page)))
    threshold = max(0.2, min(1.0, float(min_match_score)))
    sem_threshold = max(0.3, min(0.99, float(min_semantic_score)))

    # Load helper lookup maps from SQLite read-only before applying any delta ops.
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        has_entities = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entities'"
            ).fetchone()
        )
        has_obs = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'"
            ).fetchone()
        )
        has_vis = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_visibility'"
            ).fetchone()
        )
        has_scope = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_scope'"
            ).fetchone()
        )
        ent_cols = (
            {r[1] for r in conn.execute("PRAGMA table_info(entities)").fetchall()}
            if has_entities
            else set()
        )
        has_tier = "tier" in ent_cols
        has_archived_at = "archived_at" in ent_cols
        has_valid_until = "valid_until" in ent_cols

        def _fetch_live_entity_info(names: list[str]) -> dict[str, dict[str, Any]]:
            info: dict[str, dict[str, Any]] = {}
            uniq = sorted({n for n in names if n})
            if not has_entities or not uniq:
                return info
            for i in range(0, len(uniq), 200):
                chunk_json = json.dumps(uniq[i : i + 200])
                if has_tier and has_archived_at and has_valid_until:
                    ent_rows = conn.execute(
                        """
                        SELECT e.id, e.name, e.entity_type
                        FROM entities e
                        WHERE e.name IN (SELECT value FROM json_each(?))
                          AND e.superseded_by IS NULL
                          AND COALESCE(e.tier, '') NOT IN ('archive', 'archived', 'quarantine')
                          AND e.archived_at IS NULL
                          AND (e.valid_until IS NULL OR datetime(e.valid_until) > datetime('now'))
                        """,
                        (chunk_json,),
                    ).fetchall()
                elif has_valid_until:
                    ent_rows = conn.execute(
                        """
                        SELECT e.id, e.name, e.entity_type
                        FROM entities e
                        WHERE e.name IN (SELECT value FROM json_each(?))
                          AND e.superseded_by IS NULL
                          AND (e.valid_until IS NULL OR datetime(e.valid_until) > datetime('now'))
                        """,
                        (chunk_json,),
                    ).fetchall()
                else:
                    ent_rows = conn.execute(
                        """
                        SELECT e.id, e.name, e.entity_type
                        FROM entities e
                        WHERE e.name IN (SELECT value FROM json_each(?))
                          AND e.superseded_by IS NULL
                        """,
                        (chunk_json,),
                    ).fetchall()
                if not ent_rows:
                    continue

                cand_ids = [int(r[0]) for r in ent_rows]
                cand_names = [str(r[1]) for r in ent_rows]
                ids_json = json.dumps(cand_ids)
                names_json = json.dumps(cand_names)

                allowed_ids: set[int] | None = None
                if has_vis:
                    allowed_ids = {
                        int(r[0])
                        for r in conn.execute(
                            """
                            SELECT entity_id FROM entity_visibility
                            WHERE entity_id IN (SELECT value FROM json_each(?))
                              AND visibility IN ('cluster', 'public')
                            """,
                            (ids_json,),
                        ).fetchall()
                    }

                cfgi_names: set[str] = set()
                if has_scope:
                    cfgi_names = {
                        str(r[0])
                        for r in conn.execute(
                            """
                            SELECT entity_name FROM memory_scope
                            WHERE entity_name IN (SELECT value FROM json_each(?))
                              AND LOWER(COALESCE(scope, '')) = 'cfgi'
                            """,
                            (names_json,),
                        ).fetchall()
                    }

                obs_by_id: dict[int, str] = {}
                if has_obs:
                    for oid, content in conn.execute(
                        """
                        SELECT o.entity_id, o.content
                        FROM observations o
                        WHERE o.entity_id IN (SELECT value FROM json_each(?))
                        ORDER BY o.id ASC
                        """,
                        (ids_json,),
                    ).fetchall():
                        oid_i = int(oid)
                        if oid_i not in obs_by_id and isinstance(content, str):
                            obs_by_id[oid_i] = content

                histories: dict[int, list[tuple[str, Any]]] = {}
                if has_obs and guard:
                    cur = conn.execute(
                        """
                        SELECT * FROM observations
                        WHERE entity_id IN (SELECT value FROM json_each(?))
                        ORDER BY id ASC
                        """,
                        (ids_json,),
                    )
                    columns = [d[0] for d in cur.description]
                    for values in cur:
                        row = dict(zip(columns, values))
                        # A "[Context: ...]" line was written by a model as well, so it proves nothing.
                        if isinstance(row["content"], str) and not row["content"].lstrip().startswith("[Context:"):
                            histories.setdefault(int(row["entity_id"]), []).append(
                                (_sanitize_markdown(row["content"]), row.get("created_at"))
                            )

                for eid, ename, etype in ent_rows:
                    eid_i = int(eid)
                    ename_s = str(ename)
                    if allowed_ids is not None and eid_i not in allowed_ids:
                        continue
                    if ename_s in cfgi_names:
                        continue
                    obs = obs_by_id.get(eid_i, "")
                    history = histories.get(eid_i, [])
                    if any(_REFRESH_CFGI_RE.search(t) for t in (f"{ename_s} {obs}", *(t for t, _ in history))):
                        continue
                    cleaned_obs = _sanitize_markdown(obs)
                    info[ename_s] = {
                        "id": eid_i,
                        "name": ename_s,
                        "entity_type": str(etype or ""),
                        "summary": cleaned_obs.splitlines()[0][:240] if cleaned_obs else "",
                        "history": history,
                    }
            return info

        # Pre-fetch all replacement entity names referenced by superseded reasons and pending samples.
        lookup_names: list[str] = []
        for rep in audit.get("reports") or []:
            for rb in rep.get("retracted_blocks") or []:
                for rsn in rb.get("reasons") or []:
                    rep_name = rsn.get("superseded_by")
                    if isinstance(rep_name, str) and rep_name.strip():
                        lookup_names.append(rep_name.strip())
            for pend in rep.get("pending_sample") or []:
                pname = str(pend.get("name") or "")
                ptype = str(pend.get("entity_type") or "").lower()
                if not pname or pname.startswith("canary:"):
                    continue
                if any(ptype.startswith(ex) for ex in _REFRESH_EXCLUDED_TYPES):
                    continue
                lookup_names.append(pname)

        live_info = _fetch_live_entity_info(lookup_names)
    finally:
        conn.close()

    # Load full pages once and optionally compute batched semantic embeddings for
    # pages + candidate pending entities.
    loaded_pages: dict[str, dict[str, Any]] = {}
    for rep in audit.get("reports") or []:
        p_slug = rep["slug"]
        pg = get_living_page(db_path, p_slug)
        if pg.get("success"):
            loaded_pages[p_slug] = pg

    semantic_used = False
    semantic_failed = False
    page_vecs: dict[str, list[float]] = {}
    ent_vecs: dict[str, list[float]] = {}
    if use_semantic and max_new > 0 and live_info and loaded_pages:
        p_keys = sorted(loaded_pages.keys())
        e_keys = sorted(live_info.keys())
        embed_inputs: list[str] = []
        for pk in p_keys:
            pdoc = loaded_pages[pk]["document"]
            headings = " ".join(s.get("heading", "") for s in pdoc.get("sections") or [])
            embed_inputs.append(
                f"{pk} {pdoc.get('title', '')}: {pdoc.get('question', '')} {headings}".strip()
            )
        for ek in e_keys:
            e = live_info[ek]
            embed_inputs.append(f"{ek} ({e['entity_type']}): {e['summary']}".strip())
        vecs = _ollama_embed_texts(
            embed_inputs, ollama_url=ollama_url, model=embed_model
        )
        if vecs is not None and len(vecs) == len(embed_inputs):
            semantic_used = True
            for idx, pk in enumerate(p_keys):
                page_vecs[pk] = vecs[idx]
            offset = len(p_keys)
            for idx, ek in enumerate(e_keys):
                ent_vecs[ek] = vecs[offset + idx]
        else:
            semantic_failed = True

    page_results: list[dict[str, Any]] = []
    pages_updated = 0
    total_ops_applied = 0
    total_retracted_planned = 0
    total_new_planned = 0
    llm_bullets_used = 0
    llm_bullets_rejected: list[dict[str, Any]] = []

    for rep in audit.get("reports") or []:
        p_slug = rep["slug"]
        page = loaded_pages.get(p_slug)
        if page is None:
            page_results.append({"slug": p_slug, "status": "error", "error": "living page not found"})
            continue

        doc = page["document"]
        cur_wm = int(page["last_entity_id"])
        existing_based_on = set(page.get("based_on") or [])
        sec_ids = {s["id"] for s in doc.get("sections") or []}
        block_map: dict[str, dict[str, Any]] = {
            b["id"]: b
            for s in doc.get("sections") or []
            for b in s.get("blocks") or []
        }

        ops: list[dict[str, Any]] = []
        retracted_ops_count = 0
        new_ops_count = 0

        # 1. Deterministic retraction & supersession updates.
        for rb in rep.get("retracted_blocks") or []:
            bid = rb["block_id"]
            blk = block_map.get(bid)
            if blk is None:
                continue
            cur_md = str(blk.get("markdown") or "")
            cur_based = list(blk.get("based_on") or [])
            stale_sources: set[str] = set()
            replacement_sources: list[str] = []
            notes: list[str] = []

            for rsn in rb.get("reasons") or []:
                src = str(rsn.get("source") or "").strip()
                status = str(rsn.get("status") or "retracted")
                if src:
                    stale_sources.add(src)
                if status == "superseded":
                    rep_name = rsn.get("superseded_by")
                    if isinstance(rep_name, str) and rep_name in live_info:
                        replacement_sources.append(rep_name)
                        summary = live_info[rep_name]["summary"]
                        note = (
                            f"[UPDATED {today}: `{src}` superseded by `{rep_name}`"
                            + (f" ({summary})" if summary else "")
                            + "]"
                        )
                        notes.append(note)
                        continue
                notes.append(f"[RETRACTED {today}: source `{src}` {status}]")

            new_based = sorted((set(cur_based) - stale_sources) | set(replacement_sources))
            note_block = " ".join(notes)
            if _block_has_table(cur_md):
                new_md = f"{cur_md.rstrip()}\n\n{note_block}"
            else:
                new_md = f"{note_block}\n{cur_md}" if notes else cur_md

            ops.append(
                {
                    "op": "replace_block",
                    "block_id": bid,
                    "markdown": new_md,
                    "based_on": new_based,
                }
            )
            retracted_ops_count += 1

        # 2. High-precision curated pending-entity ingestion past watermark.
        page_anchor_text = " ".join(
            [
                p_slug.replace("/", " ").replace("-", " "),
                str(doc.get("title") or ""),
                str(doc.get("question") or ""),
                " ".join(b.replace("-", " ").replace("_", " ") for b in existing_based_on),
            ]
        )
        page_toks = _refresh_tokens(page_anchor_text)
        pending_sample = rep.get("pending_sample") or []
        highest_scanned_id = max(
            [cur_wm, int(rep.get("max_entity_id") or cur_wm)]
            + [int(p.get("id") or 0) for p in pending_sample]
        )

        # Best-page semantic routing: if multiple pages exist, an entity only matches
        # via semantics on its highest-scoring page so cross-topic noise stays out.
        best_sem_page: dict[str, str] = {}
        if semantic_used and len(page_vecs) > 1:
            for ename, evec in ent_vecs.items():
                best_slug = max(page_vecs.keys(), key=lambda pk: _cosine_sim(page_vecs[pk], evec))
                best_sem_page[ename] = best_slug

        matched_new: list[tuple[float, dict[str, Any]]] = []
        eligible_pending_count = 0
        pvec = page_vecs.get(p_slug)
        if max_new > 0 and (page_toks or pvec):
            for pend in pending_sample:
                pname = str(pend.get("name") or "")
                if not pname or pname in existing_based_on or pname not in live_info:
                    continue
                eligible_pending_count += 1
                ent = live_info[pname]
                ent_toks = _refresh_tokens(
                    f"{pname.replace('-', ' ').replace('_', ' ')} {ent['entity_type']} {ent['summary']}"
                )
                overlap = page_toks & ent_toks
                lex_score = (
                    len(overlap) / max(1, min(len(page_toks), len(ent_toks)))
                    if len(overlap) >= 2 and page_toks and ent_toks
                    else 0.0
                )
                sem_score = (
                    _cosine_sim(pvec, ent_vecs[pname])
                    if (pvec is not None and pname in ent_vecs)
                    else 0.0
                )
                sem_winner = (not best_sem_page) or (best_sem_page.get(pname) == p_slug)
                qualified = (lex_score >= threshold) or (sem_winner and sem_score >= sem_threshold)
                if qualified:
                    matched_new.append((max(lex_score, sem_score), ent))

        matched_new.sort(key=lambda kv: (-kv[0], kv[1]["id"]))
        selected_new = [ent for _, ent in matched_new[:max_new]]

        if selected_new:
            if "recent-updates" not in sec_ids:
                ops.append(
                    {
                        "op": "add_section",
                        "heading": "Recent Updates",
                        "id": "recent-updates",
                        "blocks": [],
                    }
                )
                sec_ids.add("recent-updates")
            for ent in selected_new:
                bullet = None
                if use_llm and not dry_run:
                    bullet = _ollama_synthesize_delta_bullet(
                        str(doc.get("title") or p_slug),
                        str(doc.get("question") or ""),
                        ent,
                        today,
                        ollama_url=ollama_url,
                        model=llm_model,
                    )
                    if bullet:
                        llm_bullets_used += 1
                    if guard:
                        text = bullet.partition(f"({today}): ")[2] if bullet else ""
                        line, reason = _checked_line(
                            text, str(doc.get("title") or p_slug), str(doc.get("question") or ""), ent
                        )
                        if reason:
                            llm_bullets_used -= 1
                            llm_bullets_rejected.append(
                                {"slug": p_slug, "entity": ent["name"], "text": text, "reason": reason}
                            )
                        bullet, ent = None, {**ent, "summary": line}
                if not bullet:
                    bullet = (
                        f"- **{ent['name']}** ({today}): {ent['summary']}"
                        if ent["summary"]
                        else f"- **{ent['name']}** ({today})"
                    )
                ops.append(
                    {
                        "op": "append_block",
                        "section_id": "recent-updates",
                        "markdown": bullet,
                        "based_on": [ent["name"]],
                    }
                )
                new_ops_count += 1

        total_retracted_planned += retracted_ops_count
        total_new_planned += new_ops_count

        if dry_run:
            page_results.append(
                {
                    "slug": p_slug,
                    "status": "planned" if ops else "unchanged",
                    "ops_planned": len(ops),
                    "retracted_ops_planned": retracted_ops_count,
                    "new_entity_ops_planned": new_ops_count,
                    "watermark_before": cur_wm,
                    "watermark_target": highest_scanned_id,
                }
            )
            continue

        if ops:
            applied = apply_living_page_delta(
                db_path,
                p_slug,
                ops,
                last_entity_id=highest_scanned_id,
                allow_drift=False,
                reason="automated_refresh",
            )
            if applied.get("success"):
                pages_updated += 1
                total_ops_applied += len(ops)
                page_results.append(
                    {
                        "slug": p_slug,
                        "status": "updated",
                        "revision": applied["revision"],
                        "ops_applied": len(ops),
                        "retracted_ops": retracted_ops_count,
                        "new_entity_ops": new_ops_count,
                        "last_entity_id": applied["last_entity_id"],
                    }
                )
            else:
                page_results.append(
                    {
                        "slug": p_slug,
                        "status": "rejected",
                        "error": applied.get("error"),
                        "drift": applied.get("drift"),
                    }
                )
        elif highest_scanned_id > cur_wm and semantic_failed and eligible_pending_count > 0:
            # Semantic backend was unreachable while unscored entities exist: keep watermark intact.
            page_results.append(
                {
                    "slug": p_slug,
                    "status": "deferred_semantic_unavailable",
                    "last_entity_id": cur_wm,
                    "deferred_entities": eligible_pending_count,
                }
            )
        elif highest_scanned_id > cur_wm:
            # No content changes needed; advance watermark past already-inspected entities.
            wconn = sqlite3.connect(str(db_path), timeout=30)
            try:
                wconn.execute("PRAGMA busy_timeout = 30000")
                wconn.execute(
                    "UPDATE living_pages SET last_entity_id = ? WHERE slug = ? AND last_entity_id < ?",
                    (highest_scanned_id, p_slug, highest_scanned_id),
                )
                wconn.commit()
            finally:
                wconn.close()
            page_results.append(
                {
                    "slug": p_slug,
                    "status": "watermark_advanced",
                    "last_entity_id": highest_scanned_id,
                }
            )
        else:
            page_results.append({"slug": p_slug, "status": "unchanged", "last_entity_id": cur_wm})

    candidates = total_retracted_planned + total_new_planned
    result = {
        "success": True,
        "dry_run": bool(dry_run),
        "pages_checked": len(page_results),
        "pages_updated": pages_updated,
        "ops_applied": total_ops_applied,
        "candidates": candidates,
        "retracted_ops_planned": total_retracted_planned,
        "new_entity_ops_planned": total_new_planned,
        "semantic_used": semantic_used,
        "semantic_unavailable": semantic_failed,
        "llm_bullets_used": llm_bullets_used,
        "pages": page_results,
    }
    if guard:
        result["llm_bullets_rejected"] = llm_bullets_rejected
    return result
