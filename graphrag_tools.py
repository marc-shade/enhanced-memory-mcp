#!/usr/bin/env python3
"""
GraphRAG MCP Tools

Provides graph-enhanced retrieval tools for enhanced-memory MCP server.
Integrates Microsoft GraphRAG patterns with existing memory system.

Features:
- Graph-enhanced search (vector + graph traversal)
- Entity relationship management
- Neighbor exploration with depth control
- Graph statistics and analytics

Research basis:
- Microsoft GraphRAG: Knowledge graph-based retrieval
- "You're Doing Memory All Wrong" (Zapai): Graph traversal patterns
- Anthropic Contextual Retrieval: Context-aware chunk enhancement
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any
from memory_paths import get_db_path

logger = logging.getLogger(__name__)

# Get agentic system path from environment. Expand variables before the blank
# check so an unset/empty variable does not resolve to the working directory.
_ENV_AGENTIC_ROOT = os.path.expandvars(
    os.environ.get("AGENTIC_SYSTEM_PATH", "")
).strip()
AGENTIC_SYSTEM_PATH = str(
    Path(_ENV_AGENTIC_ROOT).expanduser().resolve()
    if _ENV_AGENTIC_ROOT
    else Path(__file__).resolve().parent.parent.parent
)


def register_graphrag_tools(app, db_path: Path = None):
    """
    Register GraphRAG tools with the FastMCP app.

    Args:
        app: FastMCP application instance
        db_path: Path to SQLite database (defaults to enhanced-memory DB)
    """
    # GraphRAG is an OPTIONAL EXTERNAL INTEGRATION. Its implementation
    # (scripts/graph-rag.py) is not part of this repository and is not shipped
    # with it. Without it this group registers no tools -- that is expected, not
    # a broken install.
    #
    # Check for the script explicitly so the failure names what is missing.
    # Previously the importlib call below just raised on a None spec, producing
    # "'NoneType' object has no attribute 'loader'", which tells an operator
    # nothing about the environment variable they were supposed to set.
    _script = os.path.join(AGENTIC_SYSTEM_PATH, "scripts", "graph-rag.py")
    if not os.path.isfile(_script):
        raise FileNotFoundError(
            f"GraphRAG is an optional external integration and is not installed. "
            f"Its implementation is not shipped with this repository; it was "
            f"looked for at {_script}. Point AGENTIC_SYSTEM_PATH at a checkout "
            f"containing scripts/graph-rag.py to enable the 7 GraphRAG tools, or "
            f"ignore this -- every other tool group is unaffected. "
            f"(AGENTIC_SYSTEM_PATH is currently "
            f"{os.environ.get('AGENTIC_SYSTEM_PATH', 'unset, defaulting to ' + AGENTIC_SYSTEM_PATH)}.)"
        )

    # Import GraphRAG implementation from scripts
    sys.path.insert(0, os.path.join(AGENTIC_SYSTEM_PATH, "scripts"))

    # Import using importlib to handle hyphenated filename
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "graph_rag", os.path.join(AGENTIC_SYSTEM_PATH, "scripts", "graph-rag.py")
    )
    graph_rag_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_rag_module)
    GraphRAG = graph_rag_module.GraphRAG

    # Initialize GraphRAG instance
    if db_path is None:
        db_path = get_db_path()

    rag = GraphRAG(db_path=db_path)
    logger.info(f"✅ GraphRAG initialized with database: {db_path}")

    @app.tool()
    async def graph_enhanced_search(
        query: str,
        depth: int = 2,
        limit: int = 10,
        include_neighbors: bool = True,
        vector_weight: float = 0.6,
        graph_weight: float = 0.4,
    ) -> dict[str, Any]:
        """
        Search memories with graph relationship expansion.

        Combines vector similarity with graph centrality for richer results.
        Each result includes connected neighbors for context.

        Process:
        1. Vector search in Qdrant for initial results
        2. Expand context via graph traversal
        3. Re-rank by combined vector + graph centrality scores

        Args:
            query: Search query
            depth: How many hops to traverse (1-3, default: 2)
            limit: Max results to return (default: 10)
            include_neighbors: Include neighbor entities in results (default: True)
            vector_weight: Weight for vector similarity 0.0-1.0 (default: 0.6)
            graph_weight: Weight for graph centrality 0.0-1.0 (default: 0.4)

        Returns:
            Results with vector scores, graph scores, and neighbor context

        Example:
            results = await graph_enhanced_search(
                query="TRAP framework",
                depth=2,
                include_neighbors=True
            )
        """
        try:
            # Validate inputs
            depth = max(1, min(3, depth))  # Clamp to 1-3
            vector_weight = max(0.0, min(1.0, vector_weight))
            graph_weight = max(0.0, min(1.0, graph_weight))

            # Normalize weights if they don't sum to 1.0
            total_weight = vector_weight + graph_weight
            if total_weight > 0:
                vector_weight /= total_weight
                graph_weight /= total_weight

            # Execute graph-enhanced search
            results = rag.graph_enhanced_search(
                query=query,
                include_neighbors=include_neighbors,
                depth=depth,
                vector_weight=vector_weight,
                graph_weight=graph_weight,
                limit=limit,
            )

            # Format results for MCP
            formatted_results = []
            for result in results:
                formatted_results.append(
                    {
                        "entity_id": result.entity_id,
                        "entity_name": result.entity_name,
                        "entity_type": result.entity_type,
                        "content": result.content,
                        "vector_score": round(result.vector_score, 3),
                        "graph_score": round(result.graph_score, 3),
                        "combined_score": round(result.combined_score, 3),
                        "neighbors": result.neighbors if include_neighbors else [],
                        "neighbor_count": len(result.neighbors)
                        if result.neighbors
                        else 0,
                    }
                )

            top_score = (
                max(r["combined_score"] for r in formatted_results)
                if formatted_results
                else 0.0
            )
            return {
                "success": True,
                "query": query,
                "result_count": len(formatted_results),
                "confidence": round(top_score, 3),
                "low_confidence": top_score < 0.45,
                "results": formatted_results,
                "search_params": {
                    "depth": depth,
                    "vector_weight": vector_weight,
                    "graph_weight": graph_weight,
                    "include_neighbors": include_neighbors,
                },
            }

        except Exception as e:
            logger.error(f"Graph-enhanced search failed: {e}", exc_info=True)
            return {"success": False, "error": str(e), "query": query}

    @app.tool()
    async def get_entity_neighbors(
        entity_id: int,
        relation_type: str | None = None,
        direction: str = "both",
        depth: int = 1,
        limit: int = 50,
        min_weight: float = 0.0,
    ) -> dict[str, Any]:
        """
        Get entities connected to a given entity through relationships.

        Args:
            entity_id: Source entity ID
            relation_type: Filter by relationship type (optional)
                         Options: relates_to, causes, part_of, implements, extends, uses, depends_on
            direction: Traversal direction (default: "both")
                      Options: "outbound" (entity -> others), "inbound" (others -> entity), "both"
            depth: Traversal depth 1-3 (default: 1)
            limit: Max neighbors to return (default: 50)
            min_weight: Minimum relationship weight 0.0-1.0 (default: 0.0)

        Returns:
            List of connected entities with relationship metadata

        Example:
            neighbors = await get_entity_neighbors(
                entity_id=42,
                relation_type="causes",
                direction="outbound"
            )
        """
        try:
            # Validate inputs
            depth = max(1, min(3, depth))
            min_weight = max(0.0, min(1.0, min_weight))

            if direction not in ["outbound", "inbound", "both"]:
                direction = "both"

            if depth == 1:
                # Simple neighbor query
                neighbors = rag.get_neighbors(
                    entity_id=entity_id,
                    rel_type=relation_type,
                    direction=direction,
                    min_weight=min_weight,
                )
                neighbors = neighbors[:limit]

            else:
                # Multi-hop traversal
                context_map = rag.expand_graph_context(
                    entity_ids=[entity_id], depth=depth, min_weight=min_weight
                )
                neighbors = context_map.get(entity_id, [])

                # Filter by relation type if specified
                if relation_type:
                    neighbors = [
                        n for n in neighbors if n.get("relation") == relation_type
                    ]

                neighbors = neighbors[:limit]

            return {
                "success": True,
                "entity_id": entity_id,
                "neighbor_count": len(neighbors),
                "neighbors": neighbors,
                "search_params": {
                    "relation_type": relation_type,
                    "direction": direction,
                    "depth": depth,
                    "min_weight": min_weight,
                },
            }

        except Exception as e:
            logger.error(f"Get entity neighbors failed: {e}", exc_info=True)
            return {"success": False, "error": str(e), "entity_id": entity_id}

    @app.tool()
    async def add_entity_relationship(
        source_id: int,
        target_id: int,
        relation_type: str,
        weight: float = 1.0,
        is_causal: bool = False,
        context: dict[str, Any] | None = None,
        origin: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Create a relationship between two entities.

        `supersedes` hides: the source replaces the target, and no search and no prompt
        shows the target any more. Refused, with the reason in `error`, when the source is
        hidden itself, when the target is already replaced, when the target is the user's
        own entry (auto_memory/*, user_*), when the caller or the source ranks lower than
        the target, or when prompts and other agents see the target but would not see the
        source (set_entity_visibility). undo_supersedes takes it back.

        Args:
            source_id: Source entity ID
            target_id: Target entity ID
            relation_type: Relationship type
                         Options: relates_to, causes, part_of, implements, extends, uses, depends_on,
                         supersedes
            weight: Relationship strength 0.0-1.0 (default: 1.0)
            is_causal: Whether this is a causal relationship (default: False)
            context: Additional context metadata (optional)
            origin: Who is calling, as in create_entities: an agent/hook name, or {"agent",
                "session", "channel"}. Used for `supersedes` only: it gives the caller's rank
                and is kept with the relation. Omitted: agent "unknown", rank "tool".

        Returns:
            Relationship ID and confirmation

        Example:
            rel = await add_entity_relationship(
                source_id=1,
                target_id=2,
                relation_type="causes",
                weight=0.8,
                is_causal=True,
                context={"discovered_by": "pattern_extraction"}
            )
        """
        try:
            # Validate weight
            weight = max(0.0, min(1.0, weight))

            relation_type = (relation_type or "").strip()
            if relation_type.lower() == "supersedes":
                import supersession_filter

                relation_type = "supersedes"
                outcome = supersession_filter.replace_entry(
                    db_path,
                    source_id,
                    target_id,
                    origin=origin,
                    weight=weight,
                    is_causal=is_causal,
                    context=context,
                )
                if "error" in outcome:
                    return {
                        "success": False,
                        "error": outcome["error"],
                        "source_id": source_id,
                        "target_id": target_id,
                        "relation_type": relation_type,
                    }
                rel_id = outcome["relationship_id"]
            else:
                rel_id = rag.add_relationship(
                    source_id=source_id,
                    target_id=target_id,
                    rel_type=relation_type,
                    weight=weight,
                    is_causal=is_causal,
                    context=context,
                )

            return {
                "success": True,
                "relationship_id": rel_id,
                "source_id": source_id,
                "target_id": target_id,
                "relation_type": relation_type,
                "weight": weight,
                "is_causal": is_causal,
            }

        except Exception as e:
            logger.error(f"Add entity relationship failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "source_id": source_id,
                "target_id": target_id,
            }

    @app.tool()
    async def undo_supersedes(
        source_id: int, target_id: int, origin: str | dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Show an entry again that add_entity_relationship(..., "supersedes") replaced.

        list_hidden_entities gives the source and the caller (`replaced_by`). The relation
        stays as "superseded_before", with both callers. Refused when the caller ranks lower
        than the one who replaced the entry.

        Args:
            source_id: The entity that replaced the target
            target_id: The entity to show again
            origin: Who is calling, as in add_entity_relationship

        Returns:
            Confirmation, with `hidden` if something else still hides the entry, or `error`
        """
        try:
            import supersession_filter

            outcome = supersession_filter.undo_replacement(
                db_path, source_id, target_id, origin=origin
            )
        except Exception as e:
            logger.error(f"Undo supersedes failed: {e}", exc_info=True)
            outcome = {"error": str(e)}
        return {
            "success": "error" not in outcome,
            **outcome,
            "source_id": source_id,
            "target_id": target_id,
        }

    @app.tool()
    async def get_graph_statistics() -> dict[str, Any]:
        """
        Get knowledge graph statistics.

        Returns:
            Entity count, relationship count, relationship type distribution,
            average connections per entity, graph density, Qdrant status

        Example:
            stats = await get_graph_statistics()
            print(f"Graph has {stats['entities']} entities and {stats['relationships']} relationships")
        """
        try:
            stats = rag.get_statistics()

            return {
                "success": True,
                "statistics": stats,
                "health": {
                    "entities": stats["entities"],
                    "relationships": stats["relationships"],
                    "avg_relationships_per_entity": stats[
                        "avg_relationships_per_entity"
                    ],
                    "causal_relationships": stats["causal_relationships"],
                    "qdrant_status": "connected"
                    if stats["qdrant_connected"]
                    else "disconnected",
                },
            }

        except Exception as e:
            logger.error(f"Get graph statistics failed: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    @app.tool()
    async def extract_entity_relationships(entity_id: int) -> dict[str, Any]:
        """
        Extract and store relationships from an entity's observations.

        Automatically discovers relationships by analyzing observation text for patterns like:
        - "X causes Y"
        - "X implements Y"
        - "X relates to Y"
        - "X is part of Y"
        - "X extends Y"

        Args:
            entity_id: Entity ID to process

        Returns:
            Number of relationships extracted and stored

        Example:
            result = await extract_entity_relationships(entity_id=42)
            print(f"Extracted {result['relationships_found']} relationships")
        """
        try:
            count = rag.extract_relationships_from_entity(entity_id)

            return {
                "success": True,
                "entity_id": entity_id,
                "relationships_found": count,
            }

        except Exception as e:
            logger.error(f"Extract entity relationships failed: {e}", exc_info=True)
            return {"success": False, "error": str(e), "entity_id": entity_id}

    @app.tool()
    async def extract_all_relationships(limit: int | None = None) -> dict[str, Any]:
        """
        Extract relationships from all entities that haven't been processed yet.

        Runs automatic relationship extraction across the entire knowledge base.
        This can take time for large databases.

        Args:
            limit: Maximum entities to process (None = all unprocessed entities)

        Returns:
            Statistics about extraction process

        Example:
            result = await extract_all_relationships(limit=100)
            print(f"Processed {result['total_processed']} entities")
            print(f"Found {result['total_relationships']} relationships")
        """
        try:
            stats = rag.extract_all_relationships(limit=limit)

            return {
                "success": True,
                "statistics": stats,
                "summary": f"Processed {stats['total_processed']} entities, "
                f"found {stats['total_relationships']} relationships in "
                f"{stats['entities_with_relationships']} entities",
            }

        except Exception as e:
            logger.error(f"Extract all relationships failed: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    @app.tool()
    async def build_local_graph(entity_ids: list[int]) -> dict[str, Any]:
        """
        Build a subgraph for a set of entities.

        Returns nodes and edges for visualization or analysis.
        Useful for understanding relationship structure around specific entities.

        Args:
            entity_ids: List of entity IDs to include in subgraph

        Returns:
            Graph structure with nodes and edges

        Example:
            graph = await build_local_graph(entity_ids=[1, 2, 3, 4, 5])
            print(f"Subgraph has {graph['node_count']} nodes and {graph['edge_count']} edges")
        """
        try:
            graph = rag.build_local_graph(entity_ids)

            return {
                "success": True,
                "graph": graph,
                "node_count": graph["node_count"],
                "edge_count": graph["edge_count"],
            }

        except Exception as e:
            logger.error(f"Build local graph failed: {e}", exc_info=True)
            return {"success": False, "error": str(e), "entity_ids": entity_ids}

    logger.info("✅ GraphRAG tools registered successfully")
    return rag  # Return instance for potential reuse


# Example usage and documentation
__doc__ += """

Usage Examples
--------------

1. Graph-Enhanced Search:
   Search with graph expansion for richer context:

   results = await graph_enhanced_search(
       query="TRAP framework",
       depth=2,
       include_neighbors=True
   )

2. Explore Relationships:
   Find what an entity is connected to:

   neighbors = await get_entity_neighbors(
       entity_id=42,
       relation_type="causes",
       direction="outbound"
   )

3. Add Manual Relationships:
   Create explicit connections:

   rel = await add_entity_relationship(
       source_id=1,
       target_id=2,
       relation_type="implements",
       weight=0.9
   )

4. Auto-Extract Relationships:
   Discover relationships from text:

   stats = await extract_all_relationships(limit=100)

5. Graph Analytics:
   Get overview statistics:

   stats = await get_graph_statistics()

Relationship Types
------------------
- relates_to: General association
- causes: Causal relationship (A causes B)
- part_of: Hierarchical (A is part of B)
- implements: Implementation (A implements B)
- extends: Extension (A extends B)
- uses: Dependency (A uses B)
- depends_on: Strong dependency (A depends on B)

Performance Notes
-----------------
- Graph traversal depth: Keep ≤ 3 for performance
- Large extractions: Use limit parameter to batch
- Weight filtering: Use min_weight to reduce noise
- Qdrant integration: Vector search when available, text fallback otherwise
"""
