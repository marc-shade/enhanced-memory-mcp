#!/usr/bin/env python3
"""
Neural Memory Fabric MCP Tools
Exposes NMF functionality as MCP tools
"""

import logging
from typing import Dict, List, Any, Optional
from fastmcp import FastMCP

from neural_memory_fabric import get_nmf

logger = logging.getLogger("nmf-tools")


def register_nmf_tools(app: FastMCP):
    """Register all NMF tools with the FastMCP app"""

    @app.tool()
    async def nmf_remember(
        content: str,
        agent_id: str = "default",
        tags: List[str] = None,
        metadata: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Insert a memory into the Neural Memory Fabric (NMF) store.

        NMF keeps its own SQLite file (NMF_SQLITE_PATH, default nmf.db), separate from
        the entities and observations that search_nodes and the per-prompt recall read.
        Keywords, summary and importance come from a Gemini call only when
        GOOGLE_API_KEY is set; otherwise heuristics are used (first 5 long words,
        first 200 characters, importance 0.5 plus small bumps, or metadata.importance
        if given). An embedding is written to Qdrant, and a graph node to Neo4j, only
        if those backends are configured. Similar memories are auto-linked when an
        embedding exists. Not implemented: file-system storage.

        Args:
            content: The memory content to store
            agent_id: The agent ID (default: "default")
            tags: Optional list of tags
            metadata: Optional additional metadata

        Returns:
            Result dictionary with memory_id and status
        """
        nmf = await get_nmf()

        # Merge tags into metadata
        if metadata is None:
            metadata = {}
        if tags:
            metadata["tags"] = tags

        result = await nmf.remember(content, metadata, agent_id)
        return result

    @app.tool()
    async def nmf_recall(
        query: str,
        mode: str = "hybrid",
        agent_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Search the NMF store (not the main memory graph).

        semantic: Qdrant vector search when configured. graph and temporal: there is
        no graph traversal and no time logic; both run a plain substring LIKE on
        content, ordered by stored importance then timestamp. hybrid: vector hits and
        substring hits merged with fixed weights (0.7 x similarity, 0.3 x importance).
        SQLite substring search is also the fallback when the vector search returns
        nothing. No reranking is performed. Each returned memory has its access_count
        incremented. Query results are cached in Redis when it is configured.

        Args:
            query: Search query string
            mode: Retrieval mode - "semantic", "graph", "temporal", or "hybrid"
            agent_id: Optional filter by agent ID
            limit: Maximum number of results (default: 10)

        Returns:
            List of memory dictionaries
        """
        nmf = await get_nmf()
        results = await nmf.recall(query, mode, agent_id, limit)
        return results

    @app.tool()
    async def nmf_open_block(agent_id: str, block_name: str) -> Dict[str, Any]:
        """
        Read a named block (caller-written text) from the NMF store and mark it open.

        Sets an is_open flag in the NMF SQLite file; it does not inject anything into
        any model context. Fails if the block was never created with nmf_edit_block.

        Args:
            agent_id: The agent ID
            block_name: Name of the memory block (e.g., "identity", "context", "knowledge")

        Returns:
            Memory block content and metadata
        """
        nmf = await get_nmf()
        result = await nmf.open_block(agent_id, block_name)
        return result

    @app.tool()
    async def nmf_edit_block(
        agent_id: str, block_name: str, new_value: str
    ) -> Dict[str, Any]:
        """
        Create or overwrite a named block of text for an agent in the NMF store.

        Stores new_value as given and increments the block version. No merging,
        validation or size limit is applied.

        Args:
            agent_id: The agent ID
            block_name: Name of the memory block
            new_value: New content for the block

        Returns:
            Update confirmation
        """
        nmf = await get_nmf()
        result = await nmf.edit_block(agent_id, block_name, new_value)
        return result

    @app.tool()
    async def nmf_close_block(agent_id: str, block_name: str) -> Dict[str, Any]:
        """
        Set the block's is_open flag to 0 and stamp closed_at.

        A status flag in the NMF SQLite file only; it removes nothing from any context.
        Fails if the block does not exist.

        Args:
            agent_id: The agent ID
            block_name: Name of the memory block

        Returns:
            Confirmation
        """
        nmf = await get_nmf()
        result = await nmf.close_block(agent_id, block_name)
        return result

    @app.tool()
    async def nmf_get_status() -> Dict[str, Any]:
        """
        Return row counts from the NMF store.

        Reports total memories, total links, memories per tier, and whether the
        SQLite, vector, graph and Redis backends are connected. It is not a health
        check of retrieval quality.

        Returns:
            System statistics and health information
        """
        nmf = await get_nmf()
        status = await nmf.get_status()
        return status

    @app.tool()
    async def nmf_list_blocks(agent_id: str) -> List[Dict[str, Any]]:
        """
        List an agent's NMF blocks with a 100-character preview of each value.

        A direct SQLite read of the NMF block table; includes version, is_open and
        timestamps.

        Args:
            agent_id: The agent ID

        Returns:
            List of memory blocks
        """
        nmf = await get_nmf()

        # Query SQLite for agent's blocks
        cursor = nmf.sqlite_conn.cursor()
        cursor.execute(
            """
            SELECT block_name, block_value, version, last_updated, persistence,
                   is_open, closed_at
            FROM nmf_memory_blocks
            WHERE agent_id = ?
        """,
            (agent_id,),
        )

        blocks = []
        for row in cursor.fetchall():
            blocks.append(
                {
                    "block_name": row[0],
                    "value_preview": row[1][:100] + "..."
                    if len(row[1]) > 100
                    else row[1],
                    "version": row[2],
                    "last_updated": row[3],
                    "persistence": row[4],
                    "is_open": bool(row[5]),
                    "closed_at": row[6],
                }
            )

        return blocks

    logger.info("NMF tools registered")
