"""Run one system over a query list and aggregate."""

from __future__ import annotations

from typing import Any

from .metrics import Retrieval, aggregate, calibrate_floor, score_query
from .queries import Query
from .systems import System


async def evaluate(
    system: System, queries: list[Query], k: int, pool: int, floor: float | None,
    n_boot: int, ci: float, seed: int,
) -> dict[str, Any]:
    rows, scores, top_scores = [], {}, {}
    for q in queries:
        r: Retrieval = await system.retrieve(q.text, pool)
        scores[q.id] = score_query(q, r, k, floor)
        top_scores[q.id] = r.top_score
        rows.append({
            "id": q.id, "category": q.category, "query": q.text,
            "relevant": list(q.relevant), "stale": list(q.stale),
            "returned": list(r.ids[:pool]), "top_score": round(r.top_score, 4),
            **{kk: vv for kk, vv in scores[q.id].items() if vv is not None},
        })
    abstain = [top_scores[q.id] for q in queries if q.category == "abstention"]
    answerable = [top_scores[q.id] for q in queries if q.category != "abstention"]
    return {
        "system": system.name, "k": k, "pool": pool, "floor": floor,
        "n_queries": len(queries),
        "summary": aggregate(queries, scores, n_boot, ci, seed),
        "dev_floor_candidates": (abstain, answerable),
        "rows": rows,
    }


def suggest_floor(result: dict[str, Any]) -> float | None:
    abstain, answerable = result["dev_floor_candidates"]
    if not abstain or not answerable:
        return None
    return calibrate_floor(abstain, answerable)
