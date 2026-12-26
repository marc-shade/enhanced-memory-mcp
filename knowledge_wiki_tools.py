#!/usr/bin/env python3
"""
Knowledge Wiki MCP tools: ingest and query the markdown wiki asset.

Registration follows the feature-module pattern used elsewhere in this
directory: export `register_knowledge_wiki_tools(app, db_path)` where `app` is
a FastMCP-like object with an `@app.tool()` decorator, and storage is direct
sqlite3 against `db_path` (schema created idempotently inside wiki_indexer).

Tools:
  wiki_ingest(dir)      - ingest (or re-ingest) a markdown tree
  wiki_search(query)    - FTS5 over title + sections (LIKE fallback)
  wiki_get_page(id)     - one page with its parsed sections
  wiki_link_graph(id)   - outbound/inbound neighbors + edge labels

Default ingest target when `dir` is omitted: `$STORAGE_BASE/docs`, else the
`sibling-of-repo/docs` directory (the agentic-system docs dir).
"""

import json
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

from wiki_indexer import _ensure_schema, ingest_wiki

logger = logging.getLogger("knowledge_wiki")


def _default_wiki_dir() -> str:
    base = os.environ.get("STORAGE_BASE")
    if base:
        return os.path.join(base, "docs")
    # Sibling docs dir of the agentic-system repo containing this module.
    return str(Path(__file__).resolve().parents[2] / "docs")


def register_knowledge_wiki_tools(app, db_path: str):
    """Register the knowledge-wiki MCP tools."""

    def _connect() -> sqlite3.Connection:
        conn = sqlite3.connect(db_path, timeout=30)
        conn.execute("PRAGMA busy_timeout = 30000")
        _ensure_schema(conn)
        return conn

    @app.tool()
    async def wiki_ingest(dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Ingest a tree of markdown files into the wiki asset (idempotent).

        Unchanged files are skipped (content_hash), changed files updated,
        stale files deleted, and the page-to-page link graph rebuilt.

        Args:
            dir: Directory to scan for .md files. Omitted -> $STORAGE_BASE/docs,
                 else the agentic-system docs/ dir.

        Returns:
            Dict with success, files_scanned, new, updated, unchanged,
            deleted, links, dir
        """
        target = dir or _default_wiki_dir()
        try:
            stats = ingest_wiki(db_path, target)
        except FileNotFoundError as e:
            return {"success": False, "error": str(e)}
        except Exception as e:  # surface, never crash the MCP call
            logger.exception("wiki_ingest failed")
            return {"success": False, "error": f"{type(e).__name__}: {e}"}
        stats["success"] = True
        return stats

    @app.tool()
    async def wiki_search(query: str, limit: int = 20) -> Dict[str, Any]:
        """
        Search wiki pages by title + section text (FTS5, per-token AND).

        Falls back to a LIKE scan if the query breaks FTS syntax.

        Args:
            query: Search terms
            limit: Max results (default 20)

        Returns:
            Dict with results: [{id, title, path, score}]; score = -bm25 (higher is better; magnitudes are tiny on small corpora, so 6 decimals; 0.0 only from the LIKE fallback)
        """
        tokens = re.findall(r"[\w']+", query)
        if not tokens:
            return {"success": True, "query": query, "results": []}
        fts_query = " ".join('"' + t.replace('"', '""') + '"' for t in tokens)

        conn = _connect()
        try:
            try:
                rows = conn.execute(
                    """
                    SELECT p.id, p.title, p.path, MIN(s.rank) AS rank
                    FROM (
                        SELECT rowid, bm25(wiki_pages_fts) AS rank
                        FROM wiki_pages_fts
                        WHERE wiki_pages_fts MATCH ?
                    ) s
                    JOIN wiki_pages p ON p.id = s.rowid
                    GROUP BY p.id
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, limit),
                ).fetchall()
            except sqlite3.OperationalError as e:
                logger.warning("wiki FTS search failed (%s); LIKE fallback", e)
                like = "%" + query.replace("%", "%%") + "%"
                rows = conn.execute(
                    """
                    SELECT id, title, path, 0.0 AS rank
                    FROM wiki_pages
                    WHERE title LIKE ? OR sections_json LIKE ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
        finally:
            conn.close()

        return {
            "success": True,
            "query": query,
            "results": [
                {"id": r[0], "title": r[1], "path": r[2], "score": (0.0 if not r[3] else round(-float(r[3]), 6))}
                for r in rows
            ],
        }

    @app.tool()
    async def wiki_get_page(page_id: int) -> Dict[str, Any]:
        """
        Get one wiki page with its parsed sections.

        Args:
            page_id: Page id from wiki_search / wiki_link_graph

        Returns:
            Dict with id, title, path, sections (list of {heading, content}),
            updated_at
        """
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT id, title, path, sections_json, updated_at "
                "FROM wiki_pages WHERE id = ?",
                (page_id,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return {"success": False, "error": f"page {page_id} not found"}

        try:
            sections = json.loads(row[3])
        except (ValueError, TypeError):
            sections = []

        return {
            "success": True,
            "id": row[0],
            "title": row[1],
            "path": row[2],
            "sections": sections,
            "updated_at": row[4],
        }

    @app.tool()
    async def wiki_link_graph(page_id: int) -> Dict[str, Any]:
        """
        Return a page's neighbors in the wiki link graph with edge labels.

        Args:
            page_id: Page id

        Returns:
            Dict with the page, outbound links, and inbound links
        """
        conn = _connect()
        try:
            page = conn.execute(
                "SELECT id, title, path FROM wiki_pages WHERE id = ?",
                (page_id,),
            ).fetchone()
            if page is None:
                return {"success": False, "error": f"page {page_id} not found"}
            outbound = conn.execute(
                """
                SELECT l.to_page_id, p.title, p.path, l.label
                FROM wiki_links l
                JOIN wiki_pages p ON p.id = l.to_page_id
                WHERE l.from_page_id = ?
                ORDER BY p.title
                """,
                (page_id,),
            ).fetchall()
            inbound = conn.execute(
                """
                SELECT l.from_page_id, p.title, p.path, l.label
                FROM wiki_links l
                JOIN wiki_pages p ON p.id = l.from_page_id
                WHERE l.to_page_id = ?
                ORDER BY p.title
                """,
                (page_id,),
            ).fetchall()
        finally:
            conn.close()

        return {
            "success": True,
            "page": {"id": page[0], "title": page[1], "path": page[2]},
            "outbound": [
                {
                    "page_id": r[0],
                    "title": r[1],
                    "path": r[2],
                    "label": r[3],
                }
                for r in outbound
            ],
            "inbound": [
                {
                    "page_id": r[0],
                    "title": r[1],
                    "path": r[2],
                    "label": r[3],
                }
                for r in inbound
            ],
        }

    # Living Wiki Pages: StructuredDocument (content-hash blocks b<8hex>),
    # typed delta_ops, structural drift guards, grounded retraction detection,
    # and code-enforced earlier-state temporal brackets.
    from mcp.types import ToolAnnotations
    from living_pages import (
        apply_living_page_delta,
        check_living_page_retractions,
        export_living_pages_markdown,
        get_living_page,
        list_living_pages,
        refresh_living_pages,
        search_living_pages,
        upsert_living_page,
    )

    _RO_ANN = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    _WRITE_ANN = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    @app.tool(annotations=_WRITE_ANN)
    async def living_page_upsert(
        slug: str,
        title: str,
        question: str,
        sections: list[dict[str, Any]],
        folder: str = "/",
        last_entity_id: Optional[int] = None,
        reason: str = "upsert",
    ) -> Dict[str, Any]:
        """Create or update a drift-free Living Wiki Page (StructuredDocument v2).

        Each block is assigned a content-hash ID (`b<8hex>`) and tracks `based_on`
        entity names for automatic retraction detection.

        Args:
            slug: Canonical page slug (e.g. 'architecture/memory-stack')
            title: Human-readable page title
            question: Standing question this page answers
            sections: List of {heading, id?, blocks: [{markdown, based_on?, updated_at?} | str]}
            folder: Virtual wiki folder (default '/')
            last_entity_id: Optional watermark entity ID (defaults to current max entity id)
            reason: Short revision note
        """
        try:
            return upsert_living_page(
                db_path,
                slug,
                title,
                question,
                sections,
                folder=folder,
                last_entity_id=last_entity_id,
                reason=reason,
            )
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_WRITE_ANN)
    async def living_page_apply_delta(
        slug: str,
        ops: list[dict[str, Any]],
        last_entity_id: Optional[int] = None,
        allow_drift: bool = False,
        reason: str = "delta",
    ) -> Dict[str, Any]:
        """Apply surgical typed delta_ops to a Living Wiki Page.

        Unmentioned sections and blocks stay byte-identical. Rejects structural
        drift (collapsed tables, duplicate block IDs, unexpected dropped sections)
        and refuses to advance the entity watermark when an op fails.

        Supported ops: add_section, remove_section, append_block, insert_block,
        replace_block (with earlier-state temporal bracket preservation), remove_block.
        """
        try:
            return apply_living_page_delta(
                db_path,
                slug,
                ops,
                last_entity_id=last_entity_id,
                allow_drift=allow_drift,
                reason=reason,
            )
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_RO_ANN)
    async def living_page_get(slug: str) -> Dict[str, Any]:
        """Fetch a Living Wiki Page with its StructuredDocument, block IDs, and rendered markdown."""
        try:
            return get_living_page(db_path, slug)
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_RO_ANN)
    async def living_page_list(folder: Optional[str] = None) -> Dict[str, Any]:
        """List all Living Wiki Pages, optionally filtered to a folder subtree."""
        try:
            return list_living_pages(db_path, folder=folder)
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_RO_ANN)
    async def living_page_search(query: str, limit: int = 10) -> Dict[str, Any]:
        """Search Living Wiki Pages by title, question, and rendered markdown (FTS5)."""
        try:
            return search_living_pages(db_path, query, limit=limit)
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_RO_ANN)
    async def living_page_check_retractions(
        slug: Optional[str] = None,
        pending_limit: int = 25,
    ) -> Dict[str, Any]:
        """Check Living Wiki Pages for deleted/superseded/expired `based_on` sources and new entities past watermark."""
        try:
            return check_living_page_retractions(
                db_path, slug=slug, pending_limit=pending_limit
            )
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_WRITE_ANN)
    async def living_page_export_markdown(
        output_dir: str,
        folder: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Project Living Wiki Pages onto disk as markdown files with YAML frontmatter (mode 0600)."""
        try:
            return export_living_pages_markdown(db_path, output_dir, folder=folder)
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_WRITE_ANN)
    async def living_page_refresh(
        slug: Optional[str] = None,
        dry_run: bool = False,
        max_new_entities_per_page: int = 5,
        use_semantic: bool = True,
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        """Refresh Living Wiki Pages from retracted/superseded sources and curated semantic/lexical deltas."""
        try:
            return refresh_living_pages(
                db_path,
                slug=slug,
                dry_run=dry_run,
                max_new_entities_per_page=max_new_entities_per_page,
                use_semantic=use_semantic,
                use_llm=use_llm,
            )
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    from goal_outcomes import list_goal_outcomes, record_goal_outcome

    @app.tool(annotations=_WRITE_ANN)
    async def record_goal_outcome_tool(
        goal_id: str,
        title: str,
        status: str,
        score: float,
        evidence: str = "",
        linked_entities: Optional[list[str]] = None,
        linked_strategy_keys: Optional[list[str]] = None,
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
        external_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a downstream goal-level outcome (succeeded/recovered/partial/failed/reverted) and propagate bounded feedback to action_outcomes and Layer 2 strategies."""
        try:
            return record_goal_outcome(
                db_path,
                goal_id=goal_id,
                title=title,
                status=status,
                score=score,
                evidence=evidence,
                source="mcp_tool",
                external_key=external_key,
                linked_entities=linked_entities,
                linked_strategy_keys=linked_strategy_keys,
                session_id=session_id,
                domain=domain,
            )
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    @app.tool(annotations=_RO_ANN)
    async def get_goal_outcomes(
        goal_id: Optional[str] = None,
        domain: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """List recorded goal-level downstream outcomes filtered by goal_id, domain, or status."""
        try:
            return list_goal_outcomes(
                db_path,
                goal_id=goal_id,
                domain=domain,
                status=status,
                limit=limit,
            )
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}

    logger.info("Registered 4 knowledge-wiki + 8 living-page + 2 goal-outcome MCP tools")
    return True
