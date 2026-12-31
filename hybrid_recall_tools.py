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

import asyncio
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import memrl_utility
from ops.retrieval_log import resolve_session_identity, session_kwargs_for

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


async def _invoke_path_safely(path_fn: PathFn, query: str, pool: int) -> PathResult:
    """Invoke a retrieval path, turning raised Exceptions into failure tuples while preserving cancellation."""
    try:
        res = await path_fn(query, pool)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        return [], f"{type(e).__name__}: {e}", {}
    if not isinstance(res, tuple) or len(res) != 3:
        return [], f"invalid path result shape: {type(res).__name__}", {}
    names, err, detail = res
    if err is not None:
        return [], str(err), {}
    if not isinstance(names, list) or not isinstance(detail, dict):
        return [], "invalid path result payload types", {}
    return names, None, detail


def _load_visible_names(
    db_path: str | Path,
    names: list[str],
    *,
    include_superseded: bool = False,
) -> set[str]:
    """Return candidate entity names currently visible in SQLite (fail closed).

    Excludes entities that are missing (deleted), archived (`archived_at IS NOT NULL`),
    in hidden tiers (`archive`, `quarantine`), or superseded (unless
    `include_superseded=True`). Uses static SQL only.
    """
    if not names:
        return set()
    unique_names = list(dict.fromkeys(names))
    ro_uri = f"{Path(db_path).expanduser().resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(ro_uri, uri=True, timeout=1.0)
    try:
        have = {col[1].lower() for col in con.execute("PRAGMA table_xinfo(entities)")}
        if not have:
            # No entities table (a file with Q values only): there is no visibility to check.
            return set(unique_names)
        if "name" not in have:
            raise sqlite3.OperationalError("entities table missing name column")
        has_archived = "archived_at" in have
        has_tier = "tier" in have
        has_sup = "superseded_by" in have

        if has_archived and has_tier and (include_superseded or has_sup):
            sql = (
                "SELECT name FROM entities "
                "WHERE name IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL "
                "AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')"
                if include_superseded
                else "SELECT name FROM entities "
                "WHERE name IN (SELECT value FROM json_each(?)) "
                "AND archived_at IS NULL "
                "AND superseded_by IS NULL "
                "AND COALESCE(tier, '') NOT IN ('archive', 'quarantine')"
            )
            visible: set[str] = set()
            for i in range(0, len(unique_names), 500):
                chunk_json = json.dumps(unique_names[i : i + 500])
                for (name,) in con.execute(sql, (chunk_json,)):
                    visible.add(str(name))
            return visible

        existing: set[str] = set()
        hidden: set[str] = set()
        for i in range(0, len(unique_names), 500):
            chunk_json = json.dumps(unique_names[i : i + 500])
            for (name,) in con.execute(
                "SELECT name FROM entities WHERE name IN (SELECT value FROM json_each(?))",
                (chunk_json,),
            ):
                existing.add(str(name))
            if has_archived:
                for (name,) in con.execute(
                    "SELECT name FROM entities "
                    "WHERE name IN (SELECT value FROM json_each(?)) "
                    "AND archived_at IS NOT NULL",
                    (chunk_json,),
                ):
                    hidden.add(str(name))
            if has_tier:
                for (name,) in con.execute(
                    "SELECT name FROM entities "
                    "WHERE name IN (SELECT value FROM json_each(?)) "
                    "AND COALESCE(tier, '') IN ('archive', 'quarantine')",
                    (chunk_json,),
                ):
                    hidden.add(str(name))
            if not include_superseded and has_sup:
                for (name,) in con.execute(
                    "SELECT name FROM entities "
                    "WHERE name IN (SELECT value FROM json_each(?)) "
                    "AND superseded_by IS NOT NULL",
                    (chunk_json,),
                ):
                    hidden.add(str(name))
        return existing - hidden
    finally:
        con.close()


async def hybrid_search(
    query: str,
    limit: int,
    lexical: PathFn,
    dense: PathFn,
    pool: int = POOL,
    k: int = RRF_K,
    include_detail: bool = False,
    *,
    use_memrl: Optional[bool] = None,
    db_path: str | Path | None = None,
    include_superseded: bool = False,
    domain: Optional[str] = None,
    memrl_lambda: Optional[float] = None,
    sim_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Run both paths concurrently, fuse, and report which paths actually contributed.

    When `db_path` is given, every fused name is checked against the current SQLite
    visibility before any ranking or truncation (fail closed).

    When `use_memrl` is True (or `use_memrl is None` and
    `ENHANCED_MEMORY_MEMRL_PHASE_B=1`) and `db_path` is provided, applies
    MemRL Phase-A semantic trust-region gating and Phase-B value-aware
    selection (`(1 - lambda) * zscore(sim) + lambda * zscore(Q)`) over the
    fused candidate pool before truncating to `limit`.
    """
    (lex_names, lex_err, lex_detail), (den_names, den_err, den_detail) = (
        await asyncio.gather(
            _invoke_path_safely(lexical, query, pool),
            _invoke_path_safely(dense, query, pool),
        )
    )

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

    eff_limit = max(0, limit)
    eff_memrl = (
        bool(use_memrl) if use_memrl is not None else memrl_utility.phase_b_enabled()
    ) and db_path is not None

    fused_all = rrf_fuse(rankings, k=k)
    if db_path is not None and fused_all:
        try:
            visible = await asyncio.to_thread(
                _load_visible_names,
                db_path,
                [name for name, _ in fused_all],
                include_superseded=include_superseded,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "query": query,
                "error": f"visibility check failed: {type(exc).__name__}: {exc}",
                "results": [],
            }
        fused_all = [(name, sc) for name, sc in fused_all if name in visible]

    def _build_items(pairs: list[tuple[str, float]], *, include_dense_score: bool) -> list[dict[str, Any]]:
        built: list[dict[str, Any]] = []
        for name, sc in pairs:
            detail = {
                **lex_detail.get(name, {}),
                **{dk: dv for dk, dv in den_detail.get(name, {}).items() if dv is not None},
            }
            item: dict[str, Any] = {
                "name": name,
                "entity_type": detail.get("entity_type"),
                "rrf_score": round(sc, 6),
                "lexical_rank": lex_rank.get(name),
                "dense_rank": den_rank.get(name),
            }
            if include_dense_score and "score" in detail and detail["score"] is not None:
                item["dense_score"] = detail["score"]
            if include_detail:
                item["detail"] = detail
            built.append(item)
        return built

    # Always preserve the original limited RRF response as the fail-open fallback.
    plain_results = _build_items(fused_all[:eff_limit], include_dense_score=False)
    results = plain_results
    fusion_label = f"rrf(k={k})"
    memrl_meta: Optional[dict[str, Any]] = None
    if eff_memrl:
        pool_cut = max(eff_limit * 3, 10)
        memrl_pool = _build_items(fused_all[:pool_cut], include_dense_score=True)
        try:
            eff_lam = memrl_utility.configured_lambda(memrl_lambda)
            eff_gate = (
                memrl_utility.configured_sim_gate()
                if sim_threshold is None
                else sim_threshold
            )
            eff_db_timeout = memrl_utility.configured_db_timeout_s()
            q_map = await asyncio.wait_for(
                asyncio.to_thread(
                    memrl_utility.load_q_map,
                    db_path,
                    [r["name"] for r in memrl_pool],
                    domain=domain,
                    timeout_s=eff_db_timeout,
                ),
                timeout=eff_db_timeout,
            )
            reranked, memrl_meta = memrl_utility.phase_b_rerank(
                memrl_pool,
                q_map,
                limit=eff_limit,
                lam=eff_lam,
                sim_threshold=eff_gate,
            )
            results = reranked
            fusion_label = f"rrf(k={k})+memrl(lambda={eff_lam:g})"
        except Exception as exc:
            logger.warning(
                "MemRL optional ranking failed; returning plain RRF results: %s", exc
            )
            results = plain_results
            fusion_label = f"rrf(k={k})"
            memrl_meta = None

    out: dict[str, Any] = {
        "query": query,
        "mode": mode,
        "fusion": fusion_label,
        "count": len(results),
        "results": results,
    }
    if memrl_meta is not None:
        out["memrl"] = memrl_meta
    if degraded:
        out["degraded"] = degraded
    return out


def make_lexical_path(
    search_nodes_fn,
    viewer_agent=None,
    scope=None,
    match=None,
    session_id=None,
    session_id_source=None,
    record_telemetry: bool = True,
) -> PathFn:
    """Adapt an async search_nodes(query, limit, viewer_agent, scope) -> dict.

    `match`, when given, is passed as a fifth argument ("any" = OR the content
    terms, for question-style queries); without it the call keeps the
    four-argument form every existing search_nodes_fn accepts. When `session_id`
    or `record_telemetry=False` is set, `session_kwargs_for()` forwards accepted
    telemetry kwargs once using a cached signature probe.
    """
    kwargs = session_kwargs_for(
        search_nodes_fn,
        session_id,
        session_id_source,
        record_telemetry=record_telemetry,
    )

    async def path(query: str, pool: int) -> PathResult:
        try:
            if match:
                resp = await search_nodes_fn(
                    query, pool, viewer_agent, scope, match, **kwargs
                )
            else:
                resp = await search_nodes_fn(
                    query, pool, viewer_agent, scope, **kwargs
                )
            if not isinstance(resp, dict):
                return [], f"invalid lexical response type: {type(resp).__name__}", {}
            if not resp.get("success"):
                return [], str(resp.get("error", "search_nodes failed")), {}
            rows = resp["results"] if "results" in resp else resp.get("entities", [])
            if not isinstance(rows, list):
                return [], f"invalid lexical results type: {type(rows).__name__}", {}
            names, detail = [], {}
            for r in rows:
                if not isinstance(r, dict):
                    return [], f"invalid lexical result item: {type(r).__name__}", {}
                if (r.get("tier") or "") in ("archive", "quarantine"):
                    continue
                n = r.get("name")
                if n:
                    names.append(n)
                    detail[n] = {"entity_type": r.get("entityType")}
            return names, None, detail
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return [], f"{type(e).__name__}: {e}", {}

    return path


def make_dense_path(semantic_json_fn, viewer_agent=None, scope=None) -> PathFn:
    """Adapt an async semantic_recall_json(query, limit, viewer, scope) -> str."""

    async def path(query: str, pool: int) -> PathResult:
        try:
            raw = await semantic_json_fn(query, pool, viewer_agent, scope)
            resp = json.loads(raw)
            if not isinstance(resp, dict):
                return [], f"invalid dense response type: {type(resp).__name__}", {}
            if resp.get("error"):
                return [], str(resp["error"]), {}
            rows = resp.get("results", [])
            if not isinstance(rows, list):
                return [], f"invalid dense results type: {type(rows).__name__}", {}
            names, detail = [], {}
            for r in rows:
                if not isinstance(r, dict):
                    return [], f"invalid dense result item: {type(r).__name__}", {}
                n = r.get("name")
                if n:
                    names.append(n)
                    detail[n] = {
                        "entity_type": r.get("entity_type"),
                        "score": r.get("score"),
                    }
            return names, None, detail
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return [], f"{type(e).__name__}: {e}", {}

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
        use_memrl: bool | None = None,
        domain: str | None = None,
        record_telemetry: bool = True,
    ) -> dict[str, Any]:
        """Lexical + semantic search fused by Reciprocal Rank Fusion (k=60).

        Runs `search_nodes` (FTS5/bm25 + name match) and `semantic_recall`
        (Qdrant dense) and fuses the two rankings by rank. Use when you do not
        know whether the memory shares your words (lexical wins) or only your
        meaning (dense wins). The response `mode` is "hybrid" only when both
        paths answered; otherwise "lexical-only" / "dense-only" plus a
        `degraded` reason, and an error if both failed. When `use_memrl=True`
        (or `ENHANCED_MEMORY_MEMRL_PHASE_B=1`), applies MemRL Phase-A semantic
        gating and Phase-B Q-utility reranking over settled `entity_q_utility`
        scores.

        Args:
            query: Natural-language or exact-term query.
            limit: Max fused results (default 5).
            viewer_agent: Optional scoped viewer (same fail-closed ACL as the
                two underlying tools).
            scope: Optional project filter, same values as search_nodes.
            use_memrl: Optional override to enable/disable MemRL Phase-B
                Q-utility reranking (default follows
                ENHANCED_MEMORY_MEMRL_PHASE_B, which defaults off).
            domain: Optional domain hint for domain-scoped Q-utility lookup.
            record_telemetry: Append returned entity IDs to retrieval_log
                (default True). Set False for offline/blind evaluations so
                benchmark queries do not pollute live retrieval telemetry.

        Returns:
            {query, mode, fusion, count, results: [{name, entity_type,
            rrf_score, lexical_rank, dense_rank, q_value?, q_updates?,
            memrl_score?}], memrl?, degraded?}
        """
        from semantic_vector_tools import semantic_recall_json

        sid, sid_src = resolve_session_identity()
        sid_arg = None if sid == "unknown" else sid
        src_arg = None if sid == "unknown" else sid_src

        async def _dense(q, n, v, s):
            dense_kw = session_kwargs_for(
                semantic_recall_json,
                sid_arg,
                src_arg,
                record_telemetry=record_telemetry,
            )
            return await semantic_recall_json(db_path, q, n, v, s, **dense_kw)

        return await hybrid_search(
            query,
            limit,
            make_lexical_path(
                search_nodes_fn,
                viewer_agent,
                scope,
                session_id=sid_arg,
                session_id_source=src_arg,
                record_telemetry=record_telemetry,
            ),
            make_dense_path(_dense, viewer_agent, scope),
            use_memrl=use_memrl,
            db_path=db_path,
            domain=domain,
        )
