"""Native vector (semantic) search MCP tool for enhanced-memory.

Adds `semantic_recall`: FUSED retrieval (dense + lexical, RRF k=60) by default.
The dense half embeds the query with `local_semantic_recall.DEFAULT_MODEL`
(embeddinggemma 768d; nomic-embed-text before 2026-07-02) through
`embedding_providers.embed_with_fallback` (local ollama first, then the LAN
host) and searches `collection_for(DEFAULT_MODEL)`, i.e. the Qdrant
`enhanced_memory__embeddinggemma` collection. `semantic_recall_json` stays the
DENSE-only function (hybrid_recall and the eval harness import it);
`fused_recall_json` is what the `semantic_recall` tool calls. The bare `enhanced_memory`
collection is the frozen legacy nomic index and is NOT what this tool reads
(a stale version of this docstring said otherwise and cost an hour on
2026-08-23: measuring the legacy collection produced a false "index is blind"
finding). Returns top matches by MEANING, complementing `search_nodes`.

The indexer uses the same helper and model name, so query and document vectors
never come from different models (no doc-vs-query drift). Fail-soft: returns a
JSON error rather than raising, so a degraded embedding backend never breaks the
MCP server.
"""

import asyncio
import json
import logging
import os
import sqlite3

logger = logging.getLogger("enhanced-memory")


def _make_can_view(db_path):
    """Return the visibility ACL checker bound to this database.

    visibility.py ships in this repository so viewer-scoped filtering works
    standalone without walking outside the tree.
    """

    def can_view(entity_id, viewer):
        from visibility import can_view as _cv

        return _cv(str(db_path), entity_id, viewer)

    return can_view


async def semantic_recall_json(
    db_path,
    query: str,
    limit: int = 5,
    viewer_agent: str | None = None,
    scope: str | None = None,
    include_superseded: bool = False,
) -> str:
    """DENSE-only recall (Qdrant cosine), importable so other tools (hybrid_recall,
    the fused semantic_recall) reuse the exact dense path (suppression set, scope
    filter, ACL, telemetry) instead of copying it. Returns a JSON string.

    The query is embedded by embedding_providers.embed_with_fallback (local ollama
    first, then the LAN host); the answering backend is reported as `embedder`.
    `include_superseded=True` stops excluding superseded entities (archived and
    quarantined ones stay excluded); only entities still present in the index can
    be returned, since the indexer evicts superseded points."""
    try:
        from embedding_providers import embed_with_fallback
        from local_semantic_recall import (
            QDRANT,
            DEFAULT_MODEL,
            collection_for,
        )
        from qdrant_client import QdrantClient
        from retrieval_quality import vector_low_confidence

        conditions = []
        must_not = []

        # Suppression parity with search_nodes (added 2026-08-09).
        #
        # memory_db_service._visibility() excludes archived_at, superseded_by
        # and tier='quarantine' from every SQL search. This path honoured
        # NONE of them, so a fact retired in SQLite stayed fully recallable
        # by meaning -- and this is the path _proactive_recall uses to inject
        # memories into prompts, so it is the one that matters most.
        #
        # Demonstrated the same day: eleven April-2026 ARC score reports were
        # marked superseded, disappeared from search_nodes immediately, and
        # "what is the current leaderboard score" still returned the April
        # snapshot as the TOP semantic hit. This is the identical shape as
        # the 2026-07-24 quarantine incident, where search_nodes and the
        # indexer honoured tier='quarantine' and the injection path did not.
        #
        # Excluded by id rather than payload, because suppression lives in
        # SQLite and is not mirrored into the Qdrant payload.
        try:
            _c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                if include_superseded:
                    _sup_sql = (
                        "SELECT id FROM entities "
                        "WHERE archived_at IS NOT NULL OR tier = 'quarantine'"
                    )
                else:
                    _sup_sql = (
                        "SELECT id FROM entities "
                        "WHERE archived_at IS NOT NULL "
                        "OR superseded_by IS NOT NULL "
                        "OR tier = 'quarantine'"
                    )
                suppressed = [r[0] for r in _c.execute(_sup_sql)]
            finally:
                _c.close()
        except Exception as exc:  # reported, never silently skipped
            logging.getLogger(__name__).warning(
                "semantic_recall: could not load suppression set (%s); "
                "results may include retired memories",
                exc,
            )
            suppressed = []

        # Only the suppressed entities that are actually INDEXED matter.
        # Taking the whole SQLite suppression set produced 9,962 ids, blew
        # the cap, and disabled the filter entirely -- while just 11 of them
        # existed as points. Intersecting with the collection is what makes
        # the payload small enough to send.
        #
        # The scroll costs one id-only request against a ~2k-point
        # collection, which is nothing beside the embedding call this
        # function already makes over the network.
        SUPPRESS_CAP = 4000
        if suppressed:
            from qdrant_client.models import HasIdCondition

            try:
                _client = QdrantClient(url=QDRANT)
                _pts, _ = _client.scroll(
                    collection_name=collection_for(DEFAULT_MODEL),
                    limit=100000,
                    with_payload=False,
                    with_vectors=False,
                )
                indexed = {p.id for p in _pts}
                suppressed = [i for i in suppressed if i in indexed]
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "semantic_recall: could not read the point set (%s); "
                    "falling back to the unintersected suppression list",
                    exc,
                )

            if len(suppressed) > SUPPRESS_CAP:
                # Say so rather than quietly dropping the filter: an
                # unfiltered result that looks filtered is the exact failure
                # this block exists to prevent.
                logging.getLogger(__name__).warning(
                    "semantic_recall: %d indexed suppressed entities exceeds "
                    "the %d cap; retired memories may be returned",
                    len(suppressed),
                    SUPPRESS_CAP,
                )
            elif suppressed:
                must_not.append(HasIdCondition(has_id=suppressed))

        qfilter = None
        if scope is not None:
            # Scope lives in SQLite, not in the Qdrant payload, so it cannot
            # be expressed as a payload condition. Qdrant point ids ARE the
            # entities-table ids (local_semantic_recall backfill), so the
            # scope resolves to an id set and filters SERVER-SIDE via
            # HasIdCondition.
            #
            # Deliberately not "fetch limit, then drop out-of-scope hits":
            # that is how the ACL filter below works and it is a known wart,
            # because asking for 5 and discarding 4 returns 1 while looking
            # like a top-5. Filtering before the limit gives the real top-k
            # within the project. Scope sets here are small (largest folder
            # is ~113 entities), so the id list is cheap.
            import re as _re

            if not _re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scope):
                return json.dumps(
                    {"error": f"invalid scope {scope!r}", "count": 0, "results": []}
                )
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                has_tbl = con.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='memory_scope'"
                ).fetchone()
                if not has_tbl:
                    return json.dumps(
                        {
                            "error": "memory_scope table missing; run memory_promotion.py",
                            "count": 0,
                            "results": [],
                        }
                    )
                known = {
                    r[0]
                    for r in con.execute("SELECT DISTINCT scope FROM memory_scope")
                }
                if scope not in known:
                    return json.dumps(
                        {
                            "error": f"unknown scope {scope!r}",
                            "known_scopes": sorted(known),
                            "count": 0,
                            "results": [],
                        }
                    )
                ids = [
                    r[0]
                    for r in con.execute(
                        "SELECT e.id FROM memory_scope ms "
                        "JOIN entities e ON e.name = ms.entity_name "
                        "WHERE ms.scope = ?",
                        (scope,),
                    )
                ]
            finally:
                con.close()
            from qdrant_client.models import HasIdCondition

            conditions.append(HasIdCondition(has_id=ids))

        if conditions or must_not:
            from qdrant_client.models import Filter

            qfilter = Filter(must=conditions or None, must_not=must_not or None)

        outcome = await asyncio.to_thread(embed_with_fallback, [query], DEFAULT_MODEL)
        qv = outcome.vectors[0]
        client = QdrantClient(url=QDRANT)
        hits = client.query_points(
            collection_for(DEFAULT_MODEL),
            query=qv,
            limit=limit,
            query_filter=qfilter,
        ).points
        # Fail-closed ACL scoping for scoped viewers (Phase D, 2026-08-05).
        can_view = _make_can_view(db_path) if viewer_agent else None
        results = [
            {
                "name": (h.payload or {}).get("name"),
                "entity_type": (h.payload or {}).get("entity_type"),
                "score": round(float(h.score), 4),
            }
            for h in hits
            if not can_view or can_view(int(h.id), viewer_agent)
        ]
        # Retrieval-quality signal (Phase G, 2026-08-05): the top cosine score
        # is the confidence, and a weak top match (or no match) flags a quiet
        # miss so the caller knows to broaden scope or fall back to raw text.
        top_score = results[0]["score"] if results else 0.0
        low_confidence = vector_low_confidence(top_score)
        # Append-only retrieval telemetry for the vector path. Qdrant point
        # ids are the entities-table ids (local_semantic_recall backfill).
        # Swallowed: telemetry must never break a retrieval. session_id is
        # not carried here today, so it logs "unknown" (see proposal caveat).
        try:
            from ops.retrieval_log import log_retrieval

            log_retrieval(
                "unknown", query, [h.id for h in hits], source="semantic_recall"
            )
        except Exception:
            pass
        return json.dumps(
            {
                "query": query,
                "count": len(results),
                "confidence": round(top_score, 4),
                "low_confidence": low_confidence,
                "embedder": outcome.backend,
                "results": results,
            }
        )
    except Exception as e:
        logger.warning(f"semantic_recall failed: {type(e).__name__}: {e}")
        return json.dumps(
            {"query": query, "error": f"{type(e).__name__}: {e}", "results": []}
        )


# --------------------------------------------------------------------------- #
# Fused recall (the `semantic_recall` tool)
# --------------------------------------------------------------------------- #
#
# Env:
#   MEMORY_CURATED_BOOST           default 0.10. Multiplier (1 + boost) applied to the
#                                  RRF score of curated entities. RRF scores of
#                                  neighbouring ranks differ by ~1.6%, so 0.10 is
#                                  worth roughly five ranks near the top: a tie-break
#                                  at equal relevance, not a filter. 0 disables it.
#   MEMORY_CURATED_TYPE_PREFIXES   default "auto_memory/". Comma separated
#                                  entity_type prefixes counted as curated. Measured
#                                  2026-11-12: reasoning_lesson/* (auto-generated)
#                                  was 55% of the live store, auto_memory/* ~5%.


def _curated_boost() -> tuple[float, tuple[str, ...]]:
    try:
        boost = float(os.environ.get("MEMORY_CURATED_BOOST", "0.10"))
    except ValueError:
        boost = 0.10
    prefixes = tuple(
        p.strip()
        for p in os.environ.get("MEMORY_CURATED_TYPE_PREFIXES", "auto_memory/").split(",")
        if p.strip()
    )
    return max(0.0, boost), prefixes


def _auto_type_weight() -> tuple[float, tuple[str, ...]]:
    """Multiplier (0..1] for auto-generated entity types.

    MEMORY_AUTO_TYPE_WEIGHT    default 0.6. Applied to the fused score of
                               entities whose type starts with one of
                               MEMORY_AUTO_TYPE_PREFIXES. 1 disables it.
    MEMORY_AUTO_TYPE_PREFIXES  default "reasoning_lesson".

    Why: once the lexical path matched question-style queries, lessons that
    share common words (hook, tool, call) appeared in BOTH rankings and pushed
    a dense rank-1 curated memory out of the top five (measured 2026-11-12 on a
    staging copy, 1 of 8 queries). The per-prompt hook already bars lessons
    from injection after measuring them 7% useful / 11% misleading there
    (2026-08-13). They stay retrievable, just ranked below equally relevant
    non-lesson memories. The 0.6 is NOT tuned on a held-out set.
    """
    try:
        weight = float(os.environ.get("MEMORY_AUTO_TYPE_WEIGHT", "0.6"))
    except ValueError:
        weight = 0.6
    prefixes = tuple(
        p.strip()
        for p in os.environ.get("MEMORY_AUTO_TYPE_PREFIXES", "reasoning_lesson").split(",")
        if p.strip()
    )
    return min(1.0, max(0.05, weight)), prefixes


def _validity_by_name(db_path, names: list[str]) -> dict[str, dict]:
    """superseded_by / valid_until / expired / created_at for each name (read-only SQL).

    The two dates are optional columns: a database without one simply has no such
    dates, and that must not switch off the superseded filter. `superseded_by` is
    required, so a database without it still raises.
    """
    from pathlib import Path

    out: dict[str, dict] = {}
    if not names:
        return out
    ro_uri = f"{Path(db_path).expanduser().resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(ro_uri, uri=True, timeout=1.0)
    try:
        # table_xinfo also lists generated columns; SQL column names ignore letter case.
        have = {col[1].lower() for col in con.execute("PRAGMA table_xinfo(entities)")}
        has_vu = "valid_until" in have
        has_ca = "created_at" in have
        if has_vu and has_ca:
            sql = (
                "SELECT v.name, v.superseded_by, v.valid_until, "
                "(v.valid_until IS NOT NULL AND datetime(v.valid_until) <= datetime('now')), "
                "(SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "v.created_at "
                "FROM (SELECT e.name, e.superseded_by, e.valid_until, e.created_at "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        elif has_vu:
            sql = (
                "SELECT v.name, v.superseded_by, v.valid_until, "
                "(v.valid_until IS NOT NULL AND datetime(v.valid_until) <= datetime('now')), "
                "(SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "NULL "
                "FROM (SELECT e.name, e.superseded_by, e.valid_until "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        elif has_ca:
            sql = (
                "SELECT v.name, v.superseded_by, NULL, 0, "
                "(SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "v.created_at "
                "FROM (SELECT e.name, e.superseded_by, e.created_at "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        else:
            sql = (
                "SELECT v.name, v.superseded_by, NULL, 0, "
                "(SELECT s.name FROM entities s WHERE s.id = v.superseded_by), "
                "NULL "
                "FROM (SELECT e.name, e.superseded_by "
                "FROM entities e WHERE e.name IN (SELECT value FROM json_each(?))) v"
            )
        for i in range(0, len(names), 500):
            chunk = names[i : i + 500]
            for row in con.execute(sql, (json.dumps(chunk),)):
                out[row[0]] = {
                    "superseded_by": row[1],
                    "valid_until": row[2],
                    "expired": bool(row[3]),
                    "superseded_by_name": row[4],
                    "created_at": row[5],
                }
    finally:
        con.close()
    return out


def _zero_inject_tau_gate() -> float:
    """Optional global epistemic zero-inject gate (env MEMORY_ZERO_INJECT_TAU_GATE, default 0.0)."""
    raw = os.environ.get("MEMORY_ZERO_INJECT_TAU_GATE")
    if raw is None:
        return 0.0
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.0


def _ring0_candidate_context(
    db_path, names: list[str]
) -> tuple[dict[str, str], dict[str, int]]:
    """Fetch short observation snippets and trust_rank for Ring-0 selection (fail-soft)."""
    if not names:
        return {}, {}
    snippets: dict[str, str] = {}
    trust_ranks: dict[str, int] = {}
    try:
        con = sqlite3.connect(str(db_path), timeout=5.0)
    except sqlite3.Error:
        return {}, {}
    try:
        cols = {
            r[1].lower()
            for r in con.execute("PRAGMA table_xinfo(entities)").fetchall()
        }
        has_trust = "trust_rank" in cols
        has_obs = bool(
            con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'"
            ).fetchone()
        )
        chunk_json = json.dumps(names[:200])
        if has_trust:
            ent_rows = con.execute(
                "SELECT id, name, trust_rank FROM entities "
                "WHERE name IN (SELECT value FROM json_each(?))",
                (chunk_json,),
            ).fetchall()
        else:
            ent_rows = [
                (r[0], r[1], None)
                for r in con.execute(
                    "SELECT id, name FROM entities "
                    "WHERE name IN (SELECT value FROM json_each(?))",
                    (chunk_json,),
                ).fetchall()
            ]
        id_to_name: dict[int, str] = {}
        for eid, ename, tr in ent_rows:
            id_to_name[int(eid)] = str(ename)
            if tr is not None:
                trust_ranks[str(ename)] = int(tr)
        if has_obs and id_to_name:
            ids_json = json.dumps(list(id_to_name.keys()))
            for eid, content in con.execute(
                "SELECT entity_id, content FROM observations "
                "WHERE entity_id IN (SELECT value FROM json_each(?)) ORDER BY id ASC",
                (ids_json,),
            ).fetchall():
                nm = id_to_name.get(int(eid))
                if not nm or not isinstance(content, str):
                    continue
                prev = snippets.get(nm, "")
                if len(prev) < 400:
                    snippets[nm] = (f"{prev} {content}".strip())[:400]
    except sqlite3.Error:
        pass
    finally:
        con.close()
    return snippets, trust_ranks


async def fused_recall_json(
    db_path,
    query: str,
    limit: int = 5,
    viewer_agent: str | None = None,
    scope: str | None = None,
    search_nodes_fn=None,
    include_superseded: bool = False,
    deep_rerank: bool = False,
    token_budget: int | None = None,
    zero_inject_threshold: float | None = None,
    diversify: bool = True,
) -> str:
    """Dense + lexical retrieval fused by RRF, with a curated-type prior and
    validity filtering. Degrades to whichever path works and says so.

    Return shape is the old semantic_recall shape plus additive fields:
    {query, count, confidence, low_confidence, results: [{name, entity_type,
    score, rrf_score, lexical_rank, dense_rank, (superseded_by, valid_until)}],
    mode, fusion, embedder?, degraded?, excluded_invalid}. `score` is the dense
    cosine, or null for a hit only the lexical path found. `confidence` is the
    top dense cosine (0.0 when the dense path did not answer). `degraded` is the
    reason string and is present iff `mode` is not "hybrid".
    """
    from hybrid_recall_tools import (
        POOL,
        hybrid_search,
        make_dense_path,
        make_lexical_path,
    )

    seen: dict[str, str] = {}

    async def _dense(q, n, v, s):
        raw = await semantic_recall_json(
            db_path, q, n, v, s, include_superseded=include_superseded
        )
        try:
            seen["embedder"] = json.loads(raw).get("embedder", "")
        except Exception:
            pass
        return raw

    async def _no_lexical(q, n, v, s, m=None):
        return {"success": False, "error": "lexical path not configured"}

    pool = max(POOL, limit * 4)
    fused = await hybrid_search(
        query,
        pool,
        make_lexical_path(search_nodes_fn or _no_lexical, viewer_agent, scope, "any"),
        make_dense_path(_dense, viewer_agent, scope),
        pool=pool,
        include_detail=True,
    )
    if fused.get("error"):
        return json.dumps(
            {
                "query": query,
                "error": f"{fused['error']}: lexical={fused.get('lexical_error')}; "
                f"dense={fused.get('dense_error')}",
                "mode": "failed",
                "results": [],
            }
        )

    rows = fused["results"]
    try:
        validity = _validity_by_name(db_path, [r["name"] for r in rows])
    except Exception as exc:
        logger.warning("semantic_recall: validity lookup failed (%s)", exc)
        validity = {}
        fused.setdefault("degraded", f"validity lookup failed: {exc}")

    dense_scores = [
        r["detail"]["score"]
        for r in rows
        if r["dense_rank"] is not None and r["detail"].get("score") is not None
    ]
    boost, prefixes = _curated_boost()
    auto_weight, auto_prefixes = _auto_type_weight()
    temporal_ranges: list[dict] = []
    temporal_boost = 0.0
    try:
        from temporal_query import (
            parse_temporal_ranges,
            temporal_boost_weight,
            temporal_overlap_score,
        )

        temporal_ranges = parse_temporal_ranges(query)
        temporal_boost = temporal_boost_weight() if temporal_ranges else 0.0
    except Exception:
        temporal_overlap_score = None  # type: ignore[assignment]
        temporal_ranges = []
        temporal_boost = 0.0

    kept, excluded = [], 0
    for rank, r in enumerate(rows):
        v = validity.get(r["name"], {})
        invalid = v.get("superseded_by") is not None or v.get("expired")
        if invalid and not include_superseded:
            excluded += 1
            continue
        detail = r.pop("detail", {})
        etype = r.get("entity_type") or ""
        weight = 1.0 + (boost if prefixes and etype.startswith(prefixes) else 0.0)
        if auto_prefixes and etype.startswith(auto_prefixes):
            weight *= auto_weight
        t_overlap = 0.0
        if temporal_ranges and temporal_boost > 0.0 and temporal_overlap_score is not None:
            t_overlap = temporal_overlap_score(v, temporal_ranges)
            if t_overlap > 0.0:
                weight *= 1.0 + (temporal_boost * t_overlap)
        item = {
            "name": r["name"],
            "entity_type": r["entity_type"],
            "score": detail.get("score"),
            "rrf_score": round(r["rrf_score"] * weight, 6),
            "lexical_rank": r["lexical_rank"],
            "dense_rank": r["dense_rank"],
        }
        if t_overlap > 0.0:
            item["temporal_match"] = round(t_overlap, 2)
        if invalid:
            item["superseded_by"] = v.get("superseded_by")
            item["superseded_by_name"] = v.get("superseded_by_name")
            item["valid_until"] = v.get("valid_until")
        kept.append((-item["rrf_score"], rank, item))
    kept.sort(key=lambda t: (t[0], t[1]))
    pool_limit = max(0, max(limit * 3, 15)) if limit > 0 else 0
    candidate_pool = [t[2] for t in kept[:pool_limit]]

    # Layer 1 (gated Head B OWM reranking + Head A S3 1-hop graph expansion) + Layer 2
    # (strict k=1 distilled_strategy) + Ring-0 (Woodbury Log-Det diversification +
    # Epistemic Facility Location / token budgeting). Strictly post-gate (runs after ACL,
    # scope, suppression, and validity filters). Preserves `rrf_score` verbatim; fail-open.
    neural_routing: dict = {"rerank_active": False, "reason": "not_run"}
    deep_rerank_meta: dict | None = None
    ring0_selection: dict | None = None
    distilled_strategy: dict | None = None
    living_pages_hits: list[dict] = []
    graph_neighbors: list[dict] = []
    reranked_pool = list(candidate_pool)
    try:
        from neural_controller.live_serving import (
            _fetch_snippets_by_name,
            expand_graph_neighbors,
            lookup_mcp_living_pages,
            lookup_top1_strategy,
            record_substrate_outcome,
            rerank_mcp_candidates,
        )

        reranked_pool, neural_routing = await asyncio.to_thread(
            rerank_mcp_candidates, db_path, query, candidate_pool
        )
        if deep_rerank:
            from neural_controller.systemone_client import rerank_candidates_systemone

            pool_for_deep = reranked_pool[: min(len(reranked_pool), 10)]
            deep_snips = await asyncio.to_thread(
                _fetch_snippets_by_name,
                db_path,
                [str(it.get("name") or "") for it in pool_for_deep],
            )
            deep_reordered, deep_rerank_meta = await asyncio.to_thread(
                rerank_candidates_systemone,
                query,
                pool_for_deep,
                deep_snips,
                max_candidates=10,
            )
            reranked_pool = deep_reordered + reranked_pool[len(pool_for_deep) :]

        # Ring-0 selection: Woodbury Log-Det diversification + Epistemic Facility Location.
        eff_zero_gate = (
            float(zero_inject_threshold)
            if zero_inject_threshold is not None
            else _zero_inject_tau_gate()
        )
        try:
            from ring0_selector import select_recall_candidates

            pool_names = [str(it.get("name") or "") for it in reranked_pool]
            r0_snips, r0_trust = await asyncio.to_thread(
                _ring0_candidate_context, db_path, pool_names
            )
            created_map = {
                nm: validity.get(nm, {}).get("created_at") for nm in pool_names
            }
            results, ring0_selection = await asyncio.to_thread(
                select_recall_candidates,
                reranked_pool,
                limit=limit,
                snippets=r0_snips,
                trust_ranks_by_name=r0_trust,
                created_at_by_name=created_map,
                diversify=diversify,
                token_budget=token_budget,
                zero_inject_threshold=eff_zero_gate,
            )
        except Exception as _r0_exc:
            logger.warning("semantic_recall: ring0 selection skipped (%s)", _r0_exc)
            results = reranked_pool[: max(0, limit)]

        if viewer_agent is None and not (ring0_selection and ring0_selection.get("zero_inject")):
            distilled_strategy = await asyncio.to_thread(
                lookup_top1_strategy, db_path, query, scope=scope
            )
            if not scope:
                living_pages_hits = await asyncio.to_thread(
                    lookup_mcp_living_pages, db_path, query, limit=2
                )
        selected_subs = neural_routing.get("selected_substrates") or []
        if results and "S3_graph_expanded" in selected_subs:
            can_view_graph = _make_can_view(db_path) if viewer_agent else None
            graph_neighbors = await asyncio.to_thread(
                expand_graph_neighbors,
                db_path,
                [r["name"] for r in results[:3]],
                viewer_agent=viewer_agent,
                scope=scope,
                can_view_fn=can_view_graph,
                limit=3,
            )
        s1_hits = sum(1 for r in results if r.get("lexical_rank") is not None)
        s2_hits = len(results)
        top_rrf = float(results[0].get("rrf_score", 0.0)) if results else 0.0
        await asyncio.to_thread(
            record_substrate_outcome,
            query,
            neural_routing,
            s1_hits=s1_hits,
            s2_hits=s2_hits,
            s3_hits=len(graph_neighbors),
            s4_hit=distilled_strategy is not None,
            top_rrf=top_rrf,
        )
    except Exception as exc:
        logger.warning("semantic_recall: neural live serving skipped (%s)", exc)
        neural_routing = {
            "rerank_active": False,
            "reason": f"error:{type(exc).__name__}",
        }
        results = [t[2] for t in kept[: max(0, limit)]]

    dense_ok = fused["mode"] in ("hybrid", "dense-only")
    confidence = round(max(dense_scores), 4) if dense_scores else 0.0
    if dense_ok:
        from retrieval_quality import vector_low_confidence

        low = vector_low_confidence(confidence)
    else:
        low = not results
    out = {
        "query": query,
        "count": len(results),
        "confidence": confidence,
        "low_confidence": low,
        "mode": fused["mode"],
        "fusion": fused["fusion"],
        "excluded_invalid": excluded,
        "neural_routing": neural_routing,
        "results": results,
    }
    if deep_rerank_meta is not None:
        out["deep_rerank"] = deep_rerank_meta
    if ring0_selection is not None:
        out["ring0_selection"] = ring0_selection
    if graph_neighbors:
        out["graph_neighbors"] = graph_neighbors
    if distilled_strategy is not None:
        out["distilled_strategy"] = distilled_strategy
    if living_pages_hits:
        out["living_pages"] = living_pages_hits
    if temporal_ranges:
        out["temporal_ranges"] = temporal_ranges
    if seen.get("embedder"):
        out["embedder"] = seen["embedder"]
    if fused.get("degraded"):
        out["degraded"] = fused["degraded"]
    return json.dumps(out)


def register_semantic_vector_tools(app, db_path, search_nodes_fn=None):
    @app.tool()
    async def semantic_recall(
        query: str,
        limit: int = 5,
        viewer_agent: str | None = None,
        scope: str | None = None,
        include_superseded: bool = False,
        deep_rerank: bool = False,
        token_budget: int | None = None,
        zero_inject_threshold: float | None = None,
        diversify: bool = True,
    ) -> str:
        """Memory recall by meaning AND wording: dense vector search fused with
        lexical (FTS5) search by Reciprocal Rank Fusion (k=60), followed by
        Ring-0 Woodbury Log-Det diversification and optional Epistemic Facility
        Location token-budget selection.

        Dense half: the query is embedded with the cluster embedding model
        (embeddinggemma, 768d; local ollama first, then the LAN host) and matched
        against the Qdrant collection `enhanced_memory__embeddinggemma`. Lexical
        half: the same FTS5/bm25 search `search_nodes` runs. If one half is
        unavailable the other answers alone and the result says so (`mode`,
        `degraded`).

        Ranking: curated `auto_memory/*` entities get a modest score multiplier
        over auto-generated lessons (env MEMORY_CURATED_BOOST, default 0.10).
        Superseded or expired entities are excluded unless include_superseded is
        true, in which case they are returned marked with `superseded_by` /
        `valid_until`.

        Args:
            query: Natural-language query.
            limit: Max results (default 5).
            viewer_agent: Optional scoped viewer. When set, results are filtered
                fail-closed: only PUBLIC/CLUSTER entities plus PRIVATE ones this
                agent owns or is granted.
            scope: Optional project filter ('cfgi', 'arc-agi3', 'harness',
                'hardware', 'research', 'ops', 'kre', 'business', 'global'),
                matching search_nodes. An unknown scope errors with the valid
                list rather than returning an empty result set.
            include_superseded: Also return superseded/expired entities (marked).
            deep_rerank: Optional single-pass SystemOne neural reranking (default
                False; uses local `nemotron-3.5-decision:latest` `/v1/systemone`
                when installed, fail-soft otherwise).
            token_budget: Optional token cap for Ring-0 density-normalized
                Facility Location selection (e.g. 640). None disables token cap.
            zero_inject_threshold: Optional Stage-1 epistemic abstention gate on
                calibrated [0, 1] similarity (e.g. 0.15). Returns empty results
                with `ring0_selection.zero_inject=true` when top-1 similarity is
                below threshold. Defaults to env MEMORY_ZERO_INJECT_TAU_GATE (0.0).
            diversify: Enable Ring-0 Woodbury Log-Det diversification when the
                candidate pool exceeds `limit` (default True).

        Returns:
            JSON string: {query, count, confidence, low_confidence, mode, fusion,
                          embedder?, degraded?, excluded_invalid, deep_rerank?,
                          ring0_selection?, results: [{name, entity_type, score,
                          rrf_score, lexical_rank, dense_rank, deep_rerank_p?,
                          superseded_by?, valid_until?}]}
        """
        return await fused_recall_json(
            db_path,
            query,
            limit,
            viewer_agent,
            scope,
            search_nodes_fn=search_nodes_fn,
            include_superseded=include_superseded,
            deep_rerank=deep_rerank,
            token_budget=token_budget,
            zero_inject_threshold=zero_inject_threshold,
            diversify=diversify,
        )
