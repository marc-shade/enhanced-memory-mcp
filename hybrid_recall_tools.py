"""hybrid_recall: Reciprocal Rank Fusion of the two existing retrieval paths.

`search_nodes` ranks lexically (FTS5 bm25 over observations, then name/type
substring). `semantic_recall` ranks densely (Qdrant, cosine). Neither sees what
the other finds. This tool runs both and fuses the two ranked lists with RRF:

    score(d) = sum over rankings r containing d of 1 / (k + rank_r(d)),  k = 60

rank is 1-based. No weights, no score normalisation (the two score scales are
incomparable, which is the reason to fuse on rank). No re-indexing, no schema
change: it only reads what the two paths already return.

Honesty contract: the response carries `mode`. "hybrid" is reported only when
BOTH paths answered. If one path failed, the response says "lexical-only" or
"dense-only" and carries `degraded` with the reason. If both failed it is an
error, never an empty "hybrid" result.

Side effects are those of the two underlying paths (search_nodes bumps
access_count/last_accessed; both append retrieval telemetry). hybrid_recall
adds none of its own.

Gaps / not covered: ranks are fused by entity NAME (the dense path exposes
names, not ids); names are unique per live entity in the store, but a store
with duplicate live names would merge them. The eval that justifies this tool
is evals/hybrid_recall/run_eval.py; its result is a measurement on one query
set, not a guarantee.
"""

import json
import logging
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("enhanced-memory")

RRF_K = 60  # Cormack, Clarke, Buettcher 2009 standard constant
POOL = 50  # candidates drawn from each path before fusion


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked lists of keys. Returns [(key, score)] best first.

    Rank is 1-based. A key repeated within one ranking counts once, at its
    best rank. Ties on score break by (earliest ranking index, earliest rank)
    so the result is deterministic.
    """
    score: dict[str, float] = {}
    first_seen: dict[str, tuple[int, int]] = {}
    for ri, ranking in enumerate(rankings):
        seen: set[str] = set()
        rank = 0
        for key in ranking:
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            score[key] = score.get(key, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(key, (ri, rank))
    return sorted(score.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


# A path function returns (ordered names, error-or-None, detail-by-name).
PathResult = tuple[list[str], Optional[str], dict[str, dict[str, Any]]]
PathFn = Callable[[str, int], Awaitable[PathResult]]


async def hybrid_search(
    query: str,
    limit: int,
    lexical: PathFn,
    dense: PathFn,
    pool: int = POOL,
    k: int = RRF_K,
    include_detail: bool = False,
) -> dict[str, Any]:
    """Run both paths, fuse, and report which paths actually contributed."""
    lex_names, lex_err, lex_detail = await lexical(query, pool)
    den_names, den_err, den_detail = await dense(query, pool)

    if lex_err and den_err:
        return {
            "query": query,
            "error": "both retrieval paths failed",
            "lexical_error": lex_err,
            "dense_error": den_err,
            "results": [],
        }

    if lex_err:
        mode, rankings, degraded = (
            "dense-only",
            [den_names],
            f"lexical failed: {lex_err}",
        )
    elif den_err:
        mode, rankings, degraded = (
            "lexical-only",
            [lex_names],
            f"dense failed: {den_err}",
        )
    else:
        mode, rankings, degraded = "hybrid", [lex_names, den_names], None

    lex_rank = {n: i + 1 for i, n in enumerate(lex_names)} if not lex_err else {}
    den_rank = {n: i + 1 for i, n in enumerate(den_names)} if not den_err else {}

    fused = rrf_fuse(rankings, k=k)[: max(0, limit)]
    results = []
    for name, sc in fused:
        detail = {
            **lex_detail.get(name, {}),
            **{k: v for k, v in den_detail.get(name, {}).items() if v is not None},
        }
        item = {
            "name": name,
            "entity_type": detail.get("entity_type"),
            "rrf_score": round(sc, 6),
            "lexical_rank": lex_rank.get(name),
            "dense_rank": den_rank.get(name),
        }
        if include_detail:
            item["detail"] = detail
        results.append(item)
    out: dict[str, Any] = {
        "query": query,
        "mode": mode,
        "fusion": f"rrf(k={k})",
        "count": len(results),
        "results": results,
    }
    if degraded:
        out["degraded"] = degraded
    return out


def make_lexical_path(
    search_nodes_fn, viewer_agent=None, scope=None, match=None
) -> PathFn:
    """Adapt an async search_nodes(query, limit, viewer_agent, scope) -> dict.

    `match`, when given, is passed as a fifth argument ("any" = OR the content
    terms, for question-style queries); without it the call keeps the
    four-argument form every existing search_nodes_fn accepts.
    """

    async def path(query: str, pool: int) -> PathResult:
        try:
            if match:
                resp = await search_nodes_fn(query, pool, viewer_agent, scope, match)
            else:
                resp = await search_nodes_fn(query, pool, viewer_agent, scope)
        except Exception as e:
            return [], f"{type(e).__name__}: {e}", {}
        if not resp.get("success"):
            return [], str(resp.get("error", "search_nodes failed")), {}
        names, detail = [], {}
        for r in resp.get("results", resp.get("entities", [])):
            n = r.get("name")
            if n:
                names.append(n)
                detail[n] = {"entity_type": r.get("entityType")}
        return names, None, detail

    return path


def make_dense_path(semantic_json_fn, viewer_agent=None, scope=None) -> PathFn:
    """Adapt an async semantic_recall_json(query, limit, viewer, scope) -> str."""

    async def path(query: str, pool: int) -> PathResult:
        try:
            raw = await semantic_json_fn(query, pool, viewer_agent, scope)
            resp = json.loads(raw)
        except Exception as e:
            return [], f"{type(e).__name__}: {e}", {}
        if resp.get("error"):
            return [], str(resp["error"]), {}
        names, detail = [], {}
        for r in resp.get("results", []):
            n = r.get("name")
            if n:
                names.append(n)
                detail[n] = {
                    "entity_type": r.get("entity_type"),
                    "score": r.get("score"),
                }
        return names, None, detail

    return path


def register_hybrid_recall_tools(app, db_path, search_nodes_fn):
    """Register `hybrid_recall`. `search_nodes_fn` is the same awaitable
    server.py's search_nodes delegates to (memory_client.search_nodes)."""

    @app.tool()
    async def hybrid_recall(
        query: str,
        limit: int = 5,
        viewer_agent: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Lexical + semantic search fused by Reciprocal Rank Fusion (k=60).

        Runs `search_nodes` (FTS5/bm25 + name match) and `semantic_recall`
        (Qdrant dense) and fuses the two rankings by rank. Use when you do not
        know whether the memory shares your words (lexical wins) or only your
        meaning (dense wins). The response `mode` is "hybrid" only when both
        paths answered; otherwise "lexical-only" / "dense-only" plus a
        `degraded` reason, and an error if both failed.

        Args:
            query: Natural-language or exact-term query.
            limit: Max fused results (default 5).
            viewer_agent: Optional scoped viewer (same fail-closed ACL as the
                two underlying tools).
            scope: Optional project filter, same values as search_nodes.

        Returns:
            {query, mode, fusion, count, results: [{name, entity_type,
            rrf_score, lexical_rank, dense_rank}], degraded?}
        """
        from semantic_vector_tools import semantic_recall_json

        async def _dense(q, n, v, s):
            return await semantic_recall_json(db_path, q, n, v, s)

        return await hybrid_search(
            query,
            limit,
            make_lexical_path(search_nodes_fn, viewer_agent, scope),
            make_dense_path(_dense, viewer_agent, scope),
        )
