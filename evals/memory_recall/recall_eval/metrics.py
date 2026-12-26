"""Per-query scoring and bootstrap aggregation. Pure python, deterministic.

Definitions (k is the cutoff, `ids` the ranked ids a system returned):
  recall@k            |relevant in ids[:k]| / |relevant|
  MRR                 1 / rank of the first relevant id in the full list, else 0
  stale_in_topk       1 if any stale id is in ids[:k] (queries with stale ids)
  update_accuracy     knowledge_update: a relevant id is in ids[:k], no stale id
                      is in ids[:k], and the first relevant ranks above every
                      stale id
  abstention_accuracy abstention: the system's top confidence is below the floor
  answerable_confident_rate
                      answerable queries whose top confidence is at or above the
                      floor (the complement is how often the floor would wrongly
                      silence a real answer)

Confidence intervals are percentile bootstrap over queries (resample with
replacement), seeded so a rerun is identical.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .queries import Query


@dataclass(frozen=True)
class Retrieval:
    ids: tuple[str, ...]
    top_score: float


def score_query(q: Query, r: Retrieval, k: int, floor: float | None) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "recall": None, "mrr": None, "stale_in_topk": None,
        "update_ok": None, "abstain_ok": None, "confident": None,
    }
    ids = list(r.ids)
    top = ids[:k]
    if q.category == "abstention":
        out["abstain_ok"] = None if floor is None else float(r.top_score < floor)
        return out
    rel = set(q.relevant)
    out["recall"] = len(rel & set(top)) / len(rel)
    ranks = [i for i, x in enumerate(ids) if x in rel]
    out["mrr"] = 1.0 / (ranks[0] + 1) if ranks else 0.0
    if floor is not None:
        out["confident"] = float(r.top_score >= floor)
    if q.stale:
        stale = set(q.stale)
        in_top = bool(stale & set(top))
        out["stale_in_topk"] = float(in_top)
        if q.category == "knowledge_update":
            stale_ranks = [i for i, x in enumerate(ids) if x in stale]
            above = bool(ranks) and (not stale_ranks or ranks[0] < stale_ranks[0])
            out["update_ok"] = float(bool(rel & set(top)) and not in_top and above)
    return out


def bootstrap_mean(values: list[float], n_boot: int, ci: float, seed: int) -> dict[str, float | int]:
    n = len(values)
    mean = sum(values) / n
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(((1 - ci) / 2) * (n_boot - 1))]
    hi = means[int((1 - (1 - ci) / 2) * (n_boot - 1))]
    return {"n": n, "mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


_METRIC_FIELDS = {
    "recall@k": "recall",
    "mrr": "mrr",
    "stale_in_topk_rate": "stale_in_topk",
    "update_accuracy": "update_ok",
    "abstention_accuracy": "abstain_ok",
    "answerable_confident_rate": "confident",
}


def aggregate(
    queries: Iterable[Query], scores: dict[str, dict[str, float | None]],
    n_boot: int, ci: float, seed: int,
) -> dict[str, dict[str, dict]]:
    """{scope: {metric: {n, mean, ci_low, ci_high}}} for each category and 'all'."""
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for q in queries:
        for scope in (q.category, "all"):
            for metric, key in _METRIC_FIELDS.items():
                v = scores[q.id][key]
                if v is not None:
                    buckets[scope][metric].append(v)
    return {
        scope: {m: bootstrap_mean(v, n_boot, ci, seed) for m, v in sorted(ms.items())}
        for scope, ms in sorted(buckets.items())
    }


def calibrate_floor(top_scores_abstain: list[float], top_scores_answerable: list[float]) -> float:
    """Floor that maximises (abstain accuracy + answerable-confident rate) / 2 on
    the DEV rows handed in. Candidates are the observed scores; ties go to the
    lower floor. Call it only with dev data."""
    cands = sorted(set(top_scores_abstain + top_scores_answerable))
    if not cands:
        raise ValueError("no scores to calibrate on")
    best, best_val = cands[0], -1.0
    for c in cands + [cands[-1] + 1e-9]:
        a = sum(s < c for s in top_scores_abstain) / max(1, len(top_scores_abstain))
        b = sum(s >= c for s in top_scores_answerable) / max(1, len(top_scores_answerable))
        if (a + b) / 2 > best_val + 1e-12:
            best, best_val = c, (a + b) / 2
    return best
