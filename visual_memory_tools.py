#!/usr/bin/env python3
"""
Visual Memory MCP Tools

Provides MCP tools for visual embedding storage and similarity search.
Implements Phase 2 of the Latent Visual Reasoning (LVR) integration.

Features:
- Store visual episodes with TPU embeddings
- Find similar visual experiences via cosine similarity
- Cluster visual memories for manifold compression
- Get visual memory statistics

Research basis:
- Latent Visual Reasoning (LVR) - arxiv:2509.24251
- Manifold hypothesis for visual concept organization
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Add perception module to path. The default root is the checkout this file is
# in (<root>/mcp-servers/enhanced-memory-mcp/visual_memory_tools.py), so no node
# needs a hardcoded path; AGENTIC_SYSTEM_PATH still overrides it. An empty or
# blank value counts as unset (a blank one used to give a path relative to the
# working directory, which then went first on sys.path), and an override is
# made absolute for the same reason.
_ENV_AGENTIC_ROOT = os.environ.get("AGENTIC_SYSTEM_PATH", "").strip()
_AGENTIC_ROOT = (
    Path(_ENV_AGENTIC_ROOT).expanduser().resolve() if _ENV_AGENTIC_ROOT else Path(__file__).resolve().parents[2]
)
PERCEPTION_PATH = _AGENTIC_ROOT / "intelligent-agents" / "perception"
sys.path.insert(0, str(PERCEPTION_PATH))


def register_visual_memory_tools(app, use_tpu: bool = True):
    """
    Register visual memory tools with the FastMCP app.

    Args:
        app: FastMCP application instance
        use_tpu: Whether to use TPU for embedding extraction
    """
    # Lazy import to avoid loading TPU if not needed
    visual_memory = None

    def get_visual_memory():
        nonlocal visual_memory
        if visual_memory is None:
            try:
                from visual_memory import VisualMemory

                visual_memory = VisualMemory(use_tpu=use_tpu)
                logger.info("Visual memory initialized")
            except Exception as e:
                logger.error(f"Failed to initialize visual memory: {e}")
                return None
        return visual_memory

    @app.tool()
    async def store_visual_episode(
        image_path: str,
        context: str = "",
        significance: float = 0.5,
        activity: str = "",
        person_present: bool = False,
    ) -> dict[str, Any]:
        """
        Insert an image episode into the visual_memories SQLite store.

        Dedupes by image hash. An embedding is computed only when an Edge TPU is
        available; without one the row is saved with no embedding and can never be
        found by visual similarity. Significance gets +0.3 when a face is detected.
        Does not touch memory.db or Qdrant, and no other recall tool reads this store. Needs the perception module under AGENTIC_SYSTEM_PATH (default: the checkout this server runs from); if it cannot be imported the tool returns success false.

        Args:
            image_path: Path to image file
            context: Text description of what's happening
            significance: Importance score 0.0-1.0 (default 0.5)
            activity: What activity is occurring (e.g., "coding", "meeting")
            person_present: Whether a person is in the image

        Returns:
            Dict with episode_id and extraction metadata

        Example:
            result = await store_visual_episode(
                image_path="/path/to/webcam.jpg",
                context="Working at main desk",
                significance=0.7,
                activity="coding"
            )
        """
        vm = get_visual_memory()
        if vm is None:
            return {"error": "Visual memory not available", "success": False}

        try:
            metadata = {}
            if activity:
                metadata["activity"] = activity
            if person_present:
                metadata["person_present"] = person_present

            episode_id = vm.store_visual_episode(
                image_path=image_path,
                context=context,
                significance=significance,
                metadata=metadata if metadata else None,
            )

            if episode_id:
                return {
                    "success": True,
                    "episode_id": episode_id,
                    "message": f"Stored visual episode {episode_id}",
                    "image_path": image_path,
                }
            else:
                return {"success": False, "error": "Failed to store visual episode"}

        except Exception as e:
            logger.error(f"store_visual_episode error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def find_similar_visual(
        query_image_path: str,
        k: int = 5,
        min_significance: float = 0.0,
        require_person: bool | None = None,
    ) -> dict[str, Any]:
        """
        Cosine-similarity search over stored TPU embeddings for an image.

        Only episodes stored with a TPU embedding are searchable, and the query image
        also needs the TPU. With no TPU or an empty store the result is empty. Needs the perception module under AGENTIC_SYSTEM_PATH (default: the checkout this server runs from); if it cannot be imported the tool returns success false.

        Args:
            query_image_path: Path to query image
            k: Number of similar episodes to return (default 5)
            min_significance: Minimum significance threshold (default 0.0)
            require_person: If set, filter by person presence

        Returns:
            List of similar episodes with similarity scores

        Example:
            results = await find_similar_visual(
                query_image_path="/path/to/current.jpg",
                k=10,
                require_person=True
            )
        """
        vm = get_visual_memory()
        if vm is None:
            return {"error": "Visual memory not available", "success": False}

        try:
            results = vm.find_similar_visual(
                query_image_path=query_image_path,
                k=k,
                min_significance=min_significance,
                require_person=require_person,
            )

            return {
                "success": True,
                "query_image": query_image_path,
                "similar_episodes": results,
                "count": len(results),
            }

        except Exception as e:
            logger.error(f"find_similar_visual error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def get_recent_visual_episodes(hours: int = 24, limit: int = 50) -> dict[str, Any]:
        """
        List visual episodes stored within the last N hours.

        A SQLite read of the visual_memories store; no similarity or ranking.

        Args:
            hours: Lookback period in hours (default 24)
            limit: Maximum episodes to return (default 50)

        Returns:
            List of recent visual episodes with metadata

        Example:
            episodes = await get_recent_visual_episodes(hours=4, limit=20)
        """
        vm = get_visual_memory()
        if vm is None:
            return {"error": "Visual memory not available", "success": False}

        try:
            episodes = vm.get_recent_visual_episodes(hours=hours, limit=limit)

            return {
                "success": True,
                "episodes": episodes,
                "count": len(episodes),
                "lookback_hours": hours,
            }

        except Exception as e:
            logger.error(f"get_recent_visual_episodes error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def get_visual_memory_stats() -> dict[str, Any]:
        """
        Return counts from the visual_memories store and whether a TPU is available.

        Statistics only; an empty store reports zero episodes. Requires the perception
        module (see store_visual_episode).

        Returns:
            Statistics including episode counts, embedding coverage,
            scene distribution, and TPU availability

        Example:
            stats = await get_visual_memory_stats()
            print(f"Total episodes: {stats['total_episodes']}")
        """
        vm = get_visual_memory()
        if vm is None:
            return {"error": "Visual memory not available", "success": False}

        try:
            stats = vm.get_visual_memory_stats()
            stats["success"] = True
            return stats

        except Exception as e:
            logger.error(f"get_visual_memory_stats error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def cluster_visual_memories(n_clusters: int = 10) -> dict[str, Any]:
        """
        Run k-means over stored TPU embeddings and save cluster assignments.

        Operates only on episodes that have an embedding; the cluster labels are not
        used by any search tool here. Returns an error entry if too few embeddings
        exist.

        Args:
            n_clusters: Number of clusters to create (default 10)

        Returns:
            Clustering results with cluster assignments

        Example:
            result = await cluster_visual_memories(n_clusters=5)
            print(f"Created {result['clusters_created']} clusters")
        """
        vm = get_visual_memory()
        if vm is None:
            return {"error": "Visual memory not available", "success": False}

        try:
            result = vm.cluster_visual_memories(n_clusters=n_clusters)
            result["success"] = "error" not in result
            return result

        except Exception as e:
            logger.error(f"cluster_visual_memories error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def hybrid_visual_search(
        text_query: str = "",
        query_image_path: str = "",
        k: int = 10,
        text_weight: float = 0.5,
        visual_weight: float = 0.5,
        min_significance: float = 0.0,
    ) -> dict[str, Any]:
        """
        Combine substring text matching with TPU-embedding similarity over visual episodes.

        Text score is a match on the context, activity and scene fields, not a
        semantic embedding. The visual score exists only when query_image_path is
        given, a TPU is available, and episodes carry embeddings. The weights are
        applied as supplied. Does not touch memory.db or Qdrant, and no other recall tool reads this store.

        Args:
            text_query: Text to search in context/metadata
            query_image_path: Optional image path for visual similarity
            k: Number of results to return (default 10)
            text_weight: Weight for text relevance (default 0.5)
            visual_weight: Weight for visual similarity (default 0.5)
            min_significance: Minimum significance threshold (default 0.0)

        Returns:
            Results with combined_score, text_score, and visual_score

        Example:
            # Text-only search
            results = await hybrid_visual_search(
                text_query="coding at desk",
                k=5
            )

            # Visual-only search
            results = await hybrid_visual_search(
                query_image_path="/path/to/current.jpg",
                k=5
            )

            # Hybrid search (best for context-aware recall)
            results = await hybrid_visual_search(
                text_query="working",
                query_image_path="/path/to/current.jpg",
                text_weight=0.4,
                visual_weight=0.6,
                k=10
            )
        """
        vm = get_visual_memory()
        if vm is None:
            return {"error": "Visual memory not available", "success": False}

        try:
            results = vm.hybrid_search(
                text_query=text_query,
                query_image_path=query_image_path if query_image_path else None,
                k=k,
                text_weight=text_weight,
                visual_weight=visual_weight,
                min_significance=min_significance,
            )

            # Summarize search mode distribution
            modes = {}
            for r in results:
                mode = r.get("search_mode", "unknown")
                modes[mode] = modes.get(mode, 0) + 1

            return {
                "success": True,
                "text_query": text_query,
                "query_image": query_image_path if query_image_path else None,
                "results": results,
                "count": len(results),
                "mode_distribution": modes,
                "weights": {"text": text_weight, "visual": visual_weight},
            }

        except Exception as e:
            logger.error(f"hybrid_visual_search error: {e}")
            return {"error": str(e), "success": False}

    # Adapted visual memory tools (Phase 3)
    adapted_memory = None

    def get_adapted_visual_memory():
        nonlocal adapted_memory
        if adapted_memory is None:
            try:
                from adapted_visual_memory import AdaptedVisualMemory

                adapted_memory = AdaptedVisualMemory(use_tpu=use_tpu)
                logger.info("Adapted visual memory initialized")
            except Exception as e:
                logger.error(f"Failed to initialize adapted visual memory: {e}")
                return None
        return adapted_memory

    @app.tool()
    async def find_similar_adapted(
        query_image_path: str, k: int = 5, min_significance: float = 0.0, use_adapted: bool = True
    ) -> dict[str, Any]:
        """
        Cosine search on 256-dim embeddings produced by a small linear adapter applied to 1001-dim TPU outputs.

        Needs a trained adapter weights file (visual_adapter.npz) and episodes that
        were re-encoded with it (reencode_visual_episodes); the adapter is a numpy
        projection, not a vision-language model. Use get_adapted_visual_stats to see
        whether it is trained and how many episodes have adapted embeddings.

        Args:
            query_image_path: Path to query image
            k: Number of similar episodes to return (default 5)
            min_significance: Minimum significance threshold (default 0.0)
            use_adapted: Use adapted embeddings (default True)

        Returns:
            List of similar episodes with similarity scores

        Example:
            results = await find_similar_adapted(
                query_image_path="/path/to/current.jpg",
                k=10,
                use_adapted=True
            )
        """
        avm = get_adapted_visual_memory()
        if avm is None:
            return {"error": "Adapted visual memory not available", "success": False}

        try:
            results = avm.find_similar_visual(
                query_image_path=query_image_path,
                k=k,
                min_significance=min_significance,
                use_adapted=use_adapted,
            )

            return {
                "success": True,
                "query_image": query_image_path,
                "similar_episodes": results,
                "count": len(results),
                "embedding_type": "adapted" if use_adapted else "raw",
            }

        except Exception as e:
            logger.error(f"find_similar_adapted error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def reencode_visual_episodes() -> dict[str, Any]:
        """
        Recompute adapted embeddings for every stored episode that has a raw embedding.

        Rewrites the adapted-embedding column in the visual store; episodes without a
        raw TPU embedding are skipped. It does not train the adapter.

        Returns:
            Statistics about re-encoding process

        Example:
            result = await reencode_visual_episodes()
            print(f"Updated {result['updated']} episodes")
        """
        avm = get_adapted_visual_memory()
        if avm is None:
            return {"error": "Adapted visual memory not available", "success": False}

        try:
            result = avm.reencode_all_episodes()
            return result

        except Exception as e:
            logger.error(f"reencode_visual_episodes error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def compare_visual_similarity_methods(
        query_image_path: str, k: int = 10
    ) -> dict[str, Any]:
        """
        Run the same query through raw and adapted embedding search and return both rankings.

        A diagnostic comparison of average similarity values; it does not measure
        retrieval accuracy against any labels.

        Args:
            query_image_path: Path to query image
            k: Number of results per method (default 10)

        Returns:
            Comparison results with both rankings and statistics

        Example:
            result = await compare_visual_similarity_methods(
                query_image_path="/path/to/query.jpg",
                k=5
            )
            print(f"Improvement: {result['avg_adapted_similarity'] - result['avg_raw_similarity']:.3f}")
        """
        avm = get_adapted_visual_memory()
        if avm is None:
            return {"error": "Adapted visual memory not available", "success": False}

        try:
            result = avm.compare_similarity_methods(query_image_path, k)
            result["success"] = True
            return result

        except Exception as e:
            logger.error(f"compare_visual_similarity_methods error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def get_adapted_visual_stats() -> dict[str, Any]:
        """
        Return the adapter configuration (including whether it is trained) and how many episodes have raw and adapted embeddings.

        Read-only statistics.

        Returns:
            Comprehensive statistics about the adapted visual memory

        Example:
            stats = await get_adapted_visual_stats()
            print(f"Adapter trained: {stats['adapter_config']['trained']}")
        """
        avm = get_adapted_visual_memory()
        if avm is None:
            return {"error": "Adapted visual memory not available", "success": False}

        try:
            stats = avm.get_adapted_memory_stats()
            stats["success"] = True
            return stats

        except Exception as e:
            logger.error(f"get_adapted_visual_stats error: {e}")
            return {"error": str(e), "success": False}

    # GPU Visual Feature Extraction tools (Phase 3+)
    gpu_extractor = None

    def get_gpu_extractor():
        nonlocal gpu_extractor
        if gpu_extractor is None:
            try:
                from gpu_visual_features import GPUVisualFeatureExtractor

                gpu_extractor = GPUVisualFeatureExtractor()
                logger.info("GPU visual feature extractor initialized")
            except Exception as e:
                logger.error(f"Failed to initialize GPU extractor: {e}")
                return None
        return gpu_extractor

    @app.tool()
    async def gpu_describe_image(
        image_path: str,
        prompt: str = "Describe this image in detail, including objects, scene, actions, and any text visible.",
    ) -> dict[str, Any]:
        """
        Send an image to a vision model (moondream) on the GPU node and return its text description.

        A live remote model call, not a memory lookup; nothing is stored. Returns an
        error if the GPU node is unreachable.

        Args:
            image_path: Path to image file
            prompt: Optional custom description prompt

        Returns:
            Dict with description, model, and latency

        Example:
            result = await gpu_describe_image(
                image_path="/path/to/image.jpg"
            )
            print(result["description"])
        """
        extractor = get_gpu_extractor()
        if extractor is None:
            return {"error": "GPU extractor not available", "success": False}

        if not extractor.is_available:
            return {"error": "GPU node not reachable", "success": False}

        try:
            result = extractor.describe_image(image_path, prompt)
            if result:
                result["success"] = True
                return result
            return {"error": "Failed to describe image", "success": False}

        except Exception as e:
            logger.error(f"gpu_describe_image error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def gpu_extract_visual_features(
        image_path: str, include_description: bool = True
    ) -> dict[str, Any]:
        """
        Ask the GPU-node vision model for objects, scene and an optional description of an image.

        Output is model-generated text parsed into fields; the confidence value comes
        from the extractor, not from calibration against labels. Nothing is stored.

        Args:
            image_path: Path to image file
            include_description: Include text description (default True)

        Returns:
            Dict with objects, scene, description, and latency

        Example:
            result = await gpu_extract_visual_features(
                image_path="/path/to/image.jpg"
            )
            print(f"Scene: {result['scene']}")
            print(f"Objects: {result['objects']}")
        """
        extractor = get_gpu_extractor()
        if extractor is None:
            return {"error": "GPU extractor not available", "success": False}

        if not extractor.is_available:
            return {"error": "GPU node not reachable", "success": False}

        try:
            features = extractor.extract_features(image_path, include_description)
            if features:
                return {
                    "success": True,
                    "description": features.description,
                    "objects": features.objects,
                    "scene": features.scene,
                    "confidence": features.confidence,
                    "latency_ms": features.latency_ms,
                    "model": features.model,
                    "image_path": image_path,
                }
            return {"error": "Failed to extract features", "success": False}

        except Exception as e:
            logger.error(f"gpu_extract_visual_features error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def gpu_create_cross_modal_embedding(image_path: str) -> dict[str, Any]:
        """
        Describe an image with the GPU-node vision model, then embed that description text (1024 dims).

        The vector represents the generated description, not the pixels. It is returned
        in the response only; nothing is stored (use add_crossmodal_to_episode to
        persist one).

        Args:
            image_path: Path to image file

        Returns:
            Dict with description, embedding, and dimensions

        Example:
            result = await gpu_create_cross_modal_embedding(
                image_path="/path/to/image.jpg"
            )
            embedding = result["embedding"]  # 1024-dim numpy array
        """
        extractor = get_gpu_extractor()
        if extractor is None:
            return {"error": "GPU extractor not available", "success": False}

        if not extractor.is_available:
            return {"error": "GPU node not reachable", "success": False}

        try:
            result = extractor.create_cross_modal_embedding(image_path)
            if result:
                # Convert numpy array to list for JSON serialization
                embedding_list = (
                    result["embedding"].tolist()
                    if hasattr(result["embedding"], "tolist")
                    else result["embedding"]
                )
                return {
                    "success": True,
                    "image_path": result["image_path"],
                    "description": result["description"],
                    "embedding": embedding_list,
                    "embedding_dim": result["embedding_dim"],
                    "model_vision": result["model_vision"],
                    "model_embed": result["model_embed"],
                }
            return {"error": "Failed to create cross-modal embedding", "success": False}

        except Exception as e:
            logger.error(f"gpu_create_cross_modal_embedding error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def check_gpu_visual_status() -> dict[str, Any]:
        """
        Report whether the GPU vision node answers, plus its host, port and configured model names.

        Connectivity and configuration only.

        Returns:
            Dict with availability status and configuration

        Example:
            status = await check_gpu_visual_status()
            if status["available"]:
                print(f"Vision model: {status['vision_model']}")
        """
        extractor = get_gpu_extractor()
        if extractor is None:
            return {"success": False, "available": False, "error": "GPU extractor not initialized"}

        try:
            return {
                "success": True,
                "available": extractor.is_available,
                "host": extractor.host,
                "port": extractor.port,
                "vision_model": extractor.vision_model,
                "embed_model": extractor.embed_model,
                "api_base": extractor.api_base,
            }

        except Exception as e:
            logger.error(f"check_gpu_visual_status error: {e}")
            return {"error": str(e), "success": False, "available": False}

    # ==================== Cross-Modal Search Tools ====================

    @app.tool()
    async def find_visual_by_text(
        text_query: str, k: int = 10, min_significance: float = 0.0
    ) -> dict[str, Any]:
        """
        Embed the text query and rank episodes by similarity to their stored description embeddings.

        Only episodes that already have a cross-modal embedding (see
        add_crossmodal_to_episode, get_crossmodal_coverage) can match; others are
        invisible to it. Matching is against a model-written description, not pixels.

        Args:
            text_query: Natural language query (e.g., "working at desk")
            k: Number of results to return (default 10)
            min_significance: Minimum significance threshold (default 0.0)

        Returns:
            List of matching episodes with similarity scores

        Example:
            results = await find_visual_by_text(
                text_query="coding on laptop",
                k=5
            )
            for r in results["results"]:
                print(f"{r['context']}: {r['similarity']:.3f}")
        """
        memory = get_adapted_visual_memory()
        if memory is None:
            return {"error": "Adapted visual memory not initialized", "success": False}

        try:
            results = memory.find_by_text(
                text_query=text_query, k=k, min_significance=min_significance
            )

            return {
                "success": True,
                "query": text_query,
                "result_count": len(results),
                "results": results,
            }

        except Exception as e:
            logger.error(f"find_visual_by_text error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def multimodal_visual_search(
        text_query: str = "",
        image_path: str = None,
        k: int = 10,
        text_weight: float = 0.5,
        visual_weight: float = 0.5,
        min_significance: float = 0.0,
    ) -> dict[str, Any]:
        """
        Weighted combination of text-to-description similarity and adapted-image similarity.

        Text matches need cross-modal embeddings on the episodes; the image part needs
        the adapter and TPU. Missing signals contribute nothing. min_significance is
        applied after ranking.

        Args:
            text_query: Text description to search for
            image_path: Optional image for visual similarity
            k: Number of results to return (default 10)
            text_weight: Weight for text similarity (default 0.5)
            visual_weight: Weight for visual similarity (default 0.5)
            min_significance: Minimum significance threshold

        Returns:
            Results with combined_score, text_score, and visual_score

        Example:
            # Text-only search
            results = await multimodal_visual_search(
                text_query="meeting room",
                k=5
            )

            # Hybrid search (text + visual)
            results = await multimodal_visual_search(
                text_query="working",
                image_path="/path/to/reference.jpg",
                text_weight=0.4,
                visual_weight=0.6,
                k=10
            )
        """
        memory = get_adapted_visual_memory()
        if memory is None:
            return {"error": "Adapted visual memory not initialized", "success": False}

        try:
            results = memory.multimodal_search(
                text_query=text_query,
                image_path=image_path,
                k=k,
                text_weight=text_weight,
                visual_weight=visual_weight,
            )

            # Filter by min_significance if specified
            if min_significance > 0:
                results = [r for r in results if r.get("significance", 0) >= min_significance]

            return {
                "success": True,
                "text_query": text_query,
                "image_path": image_path,
                "weights": {"text": text_weight, "visual": visual_weight},
                "result_count": len(results),
                "results": results,
            }

        except Exception as e:
            logger.error(f"multimodal_visual_search error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def add_crossmodal_to_episode(episode_id: int) -> dict[str, Any]:
        """
        Generate a description of one stored episode's image on the GPU node, embed it, and save the vector on the episode row.

        Requires the GPU node and the image file to still exist at its stored path.

        Args:
            episode_id: ID of the visual episode to process

        Returns:
            Processing result with embedding dimensions

        Example:
            result = await add_crossmodal_to_episode(episode_id=42)
            if result["success"]:
                print(f"Added {result['crossmodal_dim']}-dim embedding")
        """
        memory = get_adapted_visual_memory()
        if memory is None:
            return {"error": "Adapted visual memory not initialized", "success": False}

        try:
            result = memory.add_crossmodal_embedding(episode_id)
            return result

        except Exception as e:
            logger.error(f"add_crossmodal_to_episode error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def batch_add_crossmodal(
        episode_ids: list[int] = None, limit: int = 50
    ) -> dict[str, Any]:
        """
        Run add_crossmodal_to_episode over a list of episodes, or the first `limit` episodes that lack one.

        Each episode costs one remote vision-model call. Returns processed and failed
        counts.

        Args:
            episode_ids: Specific episodes to process (optional)
            limit: Maximum episodes to process if no IDs given (default 50)

        Returns:
            Processing statistics

        Example:
            # Process up to 100 episodes without crossmodal embeddings
            result = await batch_add_crossmodal(limit=100)
            print(f"Processed: {result['processed']}, Failed: {result['failed']}")
        """
        memory = get_adapted_visual_memory()
        if memory is None:
            return {"error": "Adapted visual memory not initialized", "success": False}

        try:
            result = memory.batch_add_crossmodal_embeddings(episode_ids=episode_ids, limit=limit)
            return result

        except Exception as e:
            logger.error(f"batch_add_crossmodal error: {e}")
            return {"error": str(e), "success": False}

    @app.tool()
    async def get_crossmodal_coverage() -> dict[str, Any]:
        """
        Return how many episodes have a cross-modal embedding and the coverage percentage.

        Read-only statistics; a low value means find_visual_by_text sees few episodes.

        Returns:
            Coverage statistics and recommendations

        Example:
            stats = await get_crossmodal_coverage()
            print(f"Coverage: {stats['coverage_percent']:.1f}%")
            print(f"Episodes with crossmodal: {stats['with_crossmodal']}")
        """
        memory = get_adapted_visual_memory()
        if memory is None:
            return {"error": "Adapted visual memory not initialized", "success": False}

        try:
            stats = memory.get_crossmodal_stats()
            return {"success": True, **stats}

        except Exception as e:
            logger.error(f"get_crossmodal_coverage error: {e}")
            return {"error": str(e), "success": False}

    logger.info("Registered 19 visual memory tools (LVR Phase 2+3 + Adapter + GPU + CrossModal)")
