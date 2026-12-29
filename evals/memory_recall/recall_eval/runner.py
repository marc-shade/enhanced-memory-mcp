"""Run one system over a query list and aggregate quality metrics + latency traces."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

from .metrics import Retrieval, aggregate, calibrate_floor, score_query
from .queries import Query
from .systems import System


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 2)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(float(sorted_vals[lo]), 2)
    frac = rank - lo
    return round(float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])), 2)


def _latency_summary(latencies: list[float]) -> dict[str, Any]:
    clean = sorted(float(x) for x in latencies if math.isfinite(float(x)) and float(x) >= 0.0)
    if not clean:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(sum(clean) / len(clean), 2),
        "p50": _percentile(clean, 50.0),
        "p95": _percentile(clean, 95.0),
        "p99": _percentile(clean, 99.0),
        "max": round(clean[-1], 2),
    }


async def evaluate(
    system: System, queries: list[Query], k: int, pool: int, floor: float | None,
    n_boot: int, ci: float, seed: int,
) -> dict[str, Any]:
    rows, traces, scores, top_scores, latencies = [], [], {}, {}, []
    empty_count = 0
    for q in queries:
        t0 = time.perf_counter()
        r: Retrieval = await system.retrieve(q.text, pool)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        latencies.append(lat_ms)
        if not r.ids:
            empty_count += 1
        scores[q.id] = score_query(q, r, k, floor)
        top_scores[q.id] = r.top_score
        row = {
            "id": q.id, "category": q.category, "query": q.text,
            "relevant": list(q.relevant), "stale": list(q.stale),
            "returned": list(r.ids[:pool]), "top_score": round(r.top_score, 4),
            "latency_ms": lat_ms,
            **{kk: vv for kk, vv in scores[q.id].items() if vv is not None},
        }
        rows.append(row)
        traces.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "system": system.name,
            "query_id": q.id,
            "category": q.category,
            "latency_ms": lat_ms,
            "status": "ok" if r.ids else "empty",
            "returned_count": len(r.ids[:pool]),
            "top_score": round(r.top_score, 4),
            "recall_at_k": scores[q.id].get("recall"),
            "mrr": scores[q.id].get("mrr"),
            "update_ok": scores[q.id].get("update_ok"),
            "abstain_ok": scores[q.id].get("abstain_ok"),
        })
    abstain = [top_scores[q.id] for q in queries if q.category == "abstention"]
    answerable = [top_scores[q.id] for q in queries if q.category != "abstention"]
    n_q = len(queries)
    return {
        "system": system.name, "k": k, "pool": pool, "floor": floor,
        "n_queries": n_q,
        "empty_rate": round(empty_count / n_q, 4) if n_q else 0.0,
        "latency_ms": _latency_summary(latencies),
        "summary": aggregate(queries, scores, n_boot, ci, seed),
        "dev_floor_candidates": (abstain, answerable),
        "rows": rows,
        "traces": traces,
    }


def suggest_floor(result: dict[str, Any]) -> float | None:
    abstain, answerable = result["dev_floor_candidates"]
    if not abstain or not answerable:
        return None
    return calibrate_floor(abstain, answerable)
