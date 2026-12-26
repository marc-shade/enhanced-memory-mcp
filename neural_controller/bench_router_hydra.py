#!/usr/bin/env python3
"""Hydra benchmark for Layer 2: 4-Substrate Portfolio & Head A OWM+CDP Binary Router.

Evaluates the 4 real memory substrates on the SEALED `dev` split of `evals/memory_recall`:
  - S1_bm25:           SQLite FTS5 BM25 + entity name lexical match (fast, ~1-3 ms)
  - S2_fused_hybrid:   Qdrant `embeddinggemma` dense + S1_bm25 RRF fusion
  - S3_graph_expanded: 1-hop `relations` graph expansion over top-3 S2 seeds
  - S4_distilled_top1: Top-1 high-precision / distilled_strategies (k=1) substrate

Trains and evaluates Head A (4 independent per-substrate binary OWM+CDP outcome
predictors from NeuralMemoryController, grounded in Huang et al. arXiv:2608.15008
Tables 12-14) via 5-fold stratified CV on the `dev` split, reporting:
  - Per-category & overall metrics per substrate, always-all fusion, oracle, and Head A
  - Oracle gap closed and mean latency/substrate savings vs always-all
  - Mandatory shuffled-label negative control

SAFETY INVARIANT: Physically enforces `split == "dev"` and `confirm_test=False` via
`evals/memory_recall/recall_eval/queries.py:load_queries`. The 70-query held-out
`test` split is NEVER loaded or touched.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVAL_ROOT = ROOT / "evals" / "memory_recall"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from neural_controller.controller import (  # noqa: E402
    build_context_vector,
    classify_regime,
)
from neural_controller.owm_cdp import CDPRotator, OWMLinearHead  # noqa: E402
from neural_controller.rlm_distiller import (  # noqa: E402
    _NoRedirectHandler,
    _validate_loopback_url,
    retrieve_top1_strategy,
)
from ops.recall_gate_sql import build_hook_gate_sql  # noqa: E402
from recall_eval.queries import Query, load_queries  # noqa: E402

# Entity-ID recall arms benchmarked on evals/memory_recall (dev split).
# Note: the 4th arm is explicitly named `S2_high_conf_top1_gate` (strict k=1 dense
# confidence / abstention gate over S2) rather than `S4_distilled_top1`, because
# procedural `distilled_strategies` do not return markdown entity IDs.
BENCH_ARMS = ("S1_bm25", "S2_fused_hybrid", "S3_graph_expanded", "S2_high_conf_top1_gate")

_TOK_RE = re.compile(r"[a-z0-9]{3,}")
_STOP = frozenset(
    "the and for are was were with that this from have has had not but you your our "
    "what when where which who whom how why does did can could would should will "
    "into about than then them they their there here been being also any all its".split()
)


@dataclass
class SubstrateResult:
    substrate: str
    ids: list[str]
    entity_ids: list[int]
    top_score: float
    abstained: bool
    latency_ms: float
    extra: dict[str, Any]


def _query_tokens(text: str) -> list[str]:
    seen: list[str] = []
    for w in _TOK_RE.findall((text or "").lower()):
        if w not in _STOP and w not in seen:
            seen.append(w)
    return seen


def _default_embed(ollama_url: str, model: str, text: str, timeout: float = 10.0) -> list[float]:
    base = _validate_loopback_url(ollama_url)
    req = urllib.request.Request(
        f"{base}/api/embeddings",
        data=json.dumps({"model": model, "prompt": text[:2000]}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:  # nosec B310 (loopback + no-redirect enforced)
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    vec = body.get("embedding")
    if not isinstance(vec, list) or not vec:
        raise ValueError(f"Ollama returned no embedding vector for {model!r}")
    return [float(v) for v in vec]


def _default_qdrant_query(
    qdrant_url: str, collection: str, vec: list[float], limit: int, timeout: float = 10.0
) -> list[tuple[int, float]]:
    base = _validate_loopback_url(qdrant_url)
    req = urllib.request.Request(
        f"{base}/collections/{collection}/points/query",
        data=json.dumps({"query": vec, "limit": int(limit), "with_payload": False}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:  # nosec B310 (loopback + no-redirect enforced)
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    pts = ((body or {}).get("result") or {}).get("points") or []
    out: list[tuple[int, float]] = []
    for p in pts:
        pid = p.get("id")
        if isinstance(pid, int) and not isinstance(pid, bool):
            out.append((pid, float(p.get("score") or 0.0)))
    return out


class PortfolioSubstrates:
    """Read-only evaluator for all 4 real substrates over SQLite + Qdrant + Ollama."""

    def __init__(
        self,
        db_path: Path,
        *,
        aliases: dict[str, str] | None = None,
        ollama_url: str = "http://127.0.0.1:11434",
        embed_model: str = "embeddinggemma",
        qdrant_url: str = "http://127.0.0.1:6333",
        qdrant_collection: str = "enhanced_memory__embeddinggemma",
        abstention_bm25_floor: float = 0.35,
        abstention_dense_floor: float = 0.50,
        abstention_strategy_floor: float = 0.30,
        embed_fn: Callable[[str], list[float]] | None = None,
        qdrant_fn: Callable[[list[float], int], list[tuple[int, float]]] | None = None,
    ):
        self.db_path = Path(db_path)
        self.aliases = dict(aliases or {})
        self.ollama_url = ollama_url
        self.embed_model = embed_model
        self.qdrant_url = qdrant_url
        self.qdrant_collection = qdrant_collection
        self.abstention_bm25_floor = float(abstention_bm25_floor)
        self.abstention_dense_floor = float(abstention_dense_floor)
        self.abstention_strategy_floor = float(abstention_strategy_floor)
        self._embed_fn = embed_fn or (lambda t: _default_embed(ollama_url, embed_model, t))
        self._qdrant_fn = qdrant_fn or (lambda v, lim: _default_qdrant_query(qdrant_url, qdrant_collection, v, lim))

        self.conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=15)
        self._gate_sql = build_hook_gate_sql(self.conn, include_name=True)
        self._has_fts = (
            self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='observations_fts'"
            ).fetchone()
            is not None
        )
        self._has_rels = (
            self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='relations'"
            ).fetchone()
            is not None
        )
        self._eligible_cache: dict[int, tuple[str, str] | None] = {}

    def close(self) -> None:
        self.conn.close()

    def _alias(self, name: str) -> str:
        return self.aliases.get(name, name)

    def _check_eligible(self, entity_id: int) -> tuple[str, str] | None:
        if entity_id not in self._eligible_cache:
            row = self.conn.execute(self._gate_sql, (int(entity_id),)).fetchone()
            self._eligible_cache[entity_id] = (str(row[1]), str(row[0])) if row is not None else None
        return self._eligible_cache[entity_id]

    def run_s1_bm25(self, query: str, *, pool: int = 20) -> SubstrateResult:
        t0 = time.perf_counter()
        toks = _query_tokens(query)
        if not toks or not self._has_fts:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            return SubstrateResult("S1_bm25", [], [], 0.0, True, dt, {"tokens": len(toks)})

        fts_expr = " OR ".join(f'"{t}"' for t in toks[:16])
        raw_rows = self.conn.execute(
            "SELECT o.entity_id, bm25(observations_fts) AS bm_score, substr(o.content, 1, 240) "
            "FROM observations_fts "
            "JOIN observations o ON o.id = observations_fts.rowid "
            "WHERE observations_fts MATCH ? "
            "ORDER BY bm_score ASC LIMIT ?",
            (fts_expr, max(pool * 10, 200)),
        ).fetchall()

        per_ent: dict[int, tuple[float, list[str]]] = {}
        for eid_raw, bm_val, snip in raw_rows:
            eid = int(eid_raw)
            b = float(bm_val or 0.0)
            if eid not in per_ent:
                per_ent[eid] = (b, [str(snip or "")])
            else:
                best_b, snips = per_ent[eid]
                if b < best_b:
                    best_b = b
                if len(snips) < 3:
                    snips.append(str(snip or ""))
                per_ent[eid] = (best_b, snips)

        scored: list[tuple[float, int, str]] = []
        tok_set = set(toks)
        for eid, (bm25_val, snips) in per_ent.items():
            elig = self._check_eligible(eid)
            if elig is None:
                continue
            ename, first_obs = elig
            blob = f"{ename} {first_obs[:300]} {' '.join(snips)}".lower()
            cov = sum(1 for t in tok_set if t in blob) / max(1, len(tok_set))
            name_hits = sum(1 for t in tok_set if t in ename.lower()) / max(1, len(tok_set))
            # bm25() in SQLite FTS5 is negative (more negative = stronger match)
            bm_strength = 1.0 - math.exp(-abs(bm25_val) / 5.0)
            conf = round(min(1.0, 0.55 * cov + 0.25 * bm_strength + 0.20 * name_hits), 4)
            scored.append((conf, eid, self._alias(ename)))

        scored.sort(key=lambda x: (-x[0], x[2]))
        scored = scored[:pool]
        top_score = scored[0][0] if scored else 0.0
        abstained = (not scored) or (top_score < self.abstention_bm25_floor)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        top2_score = scored[1][0] if len(scored) > 1 else 0.0
        mean_top5 = float(np.mean([s[0] for s in scored[:5]])) if scored else 0.0
        return SubstrateResult(
            "S1_bm25",
            [] if abstained else [s[2] for s in scored],
            [] if abstained else [s[1] for s in scored],
            top_score,
            abstained,
            dt,
            {
                "raw_hits": len(scored),
                "top2_score": round(top2_score, 4),
                "score_gap": round(max(0.0, top_score - top2_score), 4),
                "mean_top5": round(mean_top5, 4),
                "raw_ids": [s[2] for s in scored],
                "raw_eids": [s[1] for s in scored],
            },
        )

    def run_s2_fused_hybrid(
        self, query: str, s1: SubstrateResult, *, pool: int = 20
    ) -> tuple[SubstrateResult, dict[int, float]]:
        t0 = time.perf_counter()
        vec = self._embed_fn(query)
        pts = self._qdrant_fn(vec, max(pool * 2, 30))

        dense_ranked: list[tuple[int, str, float]] = []
        for pid, sim in pts:
            elig = self._check_eligible(pid)
            if elig is None:
                continue
            dense_ranked.append((pid, self._alias(elig[0]), float(sim)))
        top_dense = dense_ranked[0][2] if dense_ranked else 0.0

        rrf_scores: dict[int, float] = {}
        eid_to_alias: dict[int, str] = {}
        for r_idx, (eid, alias, _) in enumerate(dense_ranked):
            rrf_scores[eid] = rrf_scores.get(eid, 0.0) + 1.0 / (60.0 + r_idx + 1)
            eid_to_alias[eid] = alias
        for r_idx, (eid, alias) in enumerate(zip(s1.extra.get("raw_eids") or [], s1.extra.get("raw_ids") or [])):
            rrf_scores[eid] = rrf_scores.get(eid, 0.0) + 1.0 / (60.0 + r_idx + 1)
            eid_to_alias[eid] = alias

        ordered = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], eid_to_alias[kv[0]]))[:pool]
        top_score = round(max(top_dense, s1.top_score), 4)
        abstained = (not ordered) or (top_dense < self.abstention_dense_floor and s1.top_score < self.abstention_bm25_floor)
        dense_marginal_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        dt = round(dense_marginal_ms + s1.latency_ms, 3)
        res = SubstrateResult(
            "S2_fused_hybrid",
            [] if abstained else [eid_to_alias[eid] for eid, _ in ordered],
            [] if abstained else [eid for eid, _ in ordered],
            top_score,
            abstained,
            dt,
            {
                "top_dense": round(top_dense, 4),
                "marginal_ms": dense_marginal_ms,
                "raw_ids": [eid_to_alias[eid] for eid, _ in ordered],
                "raw_eids": [eid for eid, _ in ordered],
            },
        )
        return res, rrf_scores

    def run_s3_graph_expanded(
        self, s2: SubstrateResult, rrf_scores: dict[int, float], *, pool: int = 20
    ) -> SubstrateResult:
        t0 = time.perf_counter()
        raw_eids = list(s2.extra.get("raw_eids") or [])
        raw_ids = list(s2.extra.get("raw_ids") or [])
        merged: dict[int, float] = {eid: rrf_scores[eid] for eid in raw_eids if eid in rrf_scores}
        eid_to_alias: dict[int, str] = {eid: alias for eid, alias in zip(raw_eids, raw_ids)}
        seeds = raw_eids[:3]
        neighbors_added = 0
        if self._has_rels and not s2.abstained and seeds:
            for seed_id in seeds:
                seed_score = merged.get(seed_id, 0.015)
                rels = self.conn.execute(
                    "SELECT CASE WHEN from_entity_id = ? THEN to_entity_id ELSE from_entity_id END AS nbr, "
                    "       COALESCE(weight, 1.0), COALESCE(is_causal, 0) "
                    "FROM relations WHERE from_entity_id = ? OR to_entity_id = ? LIMIT 15",
                    (seed_id, seed_id, seed_id),
                ).fetchall()
                for nbr_id, weight, is_causal in rels:
                    if nbr_id is None:
                        continue
                    nid = int(nbr_id)
                    elig = self._check_eligible(nid)
                    if elig is None:
                        continue
                    bonus = seed_score * (0.45 + 0.15 * float(is_causal)) * min(2.0, max(0.2, float(weight)))
                    if nid not in merged:
                        neighbors_added += 1
                    merged[nid] = merged.get(nid, 0.0) + bonus
                    eid_to_alias[nid] = self._alias(elig[0])

        ordered = sorted(merged.items(), key=lambda kv: (-kv[1], eid_to_alias[kv[0]]))[:pool]
        abstained = s2.abstained
        graph_marginal_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        dt = round(graph_marginal_ms + s2.latency_ms, 3)
        return SubstrateResult(
            "S3_graph_expanded",
            [] if abstained else [eid_to_alias[eid] for eid, _ in ordered],
            [] if abstained else [eid for eid, _ in ordered],
            s2.top_score,
            abstained,
            dt,
            {"neighbors_added": neighbors_added, "marginal_ms": graph_marginal_ms},
        )

    def run_s2_high_conf_top1_gate(self, query: str, s2: SubstrateResult) -> SubstrateResult:
        """Strict k=1 dense-confidence / abstention gate over S2 (`top_dense >= 0.54`).

        Deliberately separated from procedural `S4_distilled_top1` (`distilled_strategies`),
        whose hit count is measured as an independent diagnostic telemetry counter.
        """
        t0 = time.perf_counter()
        top_dense = float(s2.extra.get("top_dense") or 0.0)
        raw_ids = s2.extra.get("raw_ids") or []
        raw_eids = s2.extra.get("raw_eids") or []
        high_conf_hit = bool(raw_ids) and (top_dense >= 0.54)
        abstained = not high_conf_hit
        gate_marginal_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        dt = round(gate_marginal_ms + s2.latency_ms, 3)
        return SubstrateResult(
            "S2_high_conf_top1_gate",
            [raw_ids[0]] if high_conf_hit else [],
            [raw_eids[0]] if high_conf_hit else [],
            round(top_dense, 4),
            abstained,
            dt,
            {"marginal_ms": gate_marginal_ms},
        )

    def probe_procedural_s4_diagnostic(self, query: str) -> dict[str, Any] | None:
        """Read-only diagnostic lookup against `distilled_strategies` (never scored as entity recall)."""
        return retrieve_top1_strategy(self.conn, query, min_score=self.abstention_strategy_floor)


def score_retrieval_outcome(q: Query, ranked_ids: list[str], abstained: bool, k: int) -> dict[str, Any]:
    """Score one query retrieval on recall@k, MRR, stale pollution, and binary success."""
    top_k = ranked_ids[:k]
    rel = set(q.relevant)
    stale = set(q.stale)

    if q.category == "abstention":
        ok = bool(abstained or len(top_k) == 0)
        return {
            "success": 1.0 if ok else 0.0,
            "recall_at_k": None,
            "mrr": None,
            "stale_in_top_k": 0.0,
            "abstention_correct": 1.0 if ok else 0.0,
        }

    hit_ranks = [i + 1 for i, doc_id in enumerate(top_k) if doc_id in rel]
    stale_ranks = [i + 1 for i, doc_id in enumerate(top_k) if doc_id in stale]
    recall_k = len(set(top_k) & rel) / max(1, len(rel))
    mrr = (1.0 / hit_ranks[0]) if hit_ranks else 0.0
    stale_hit = 1.0 if stale_ranks else 0.0
    if q.category == "knowledge_update":
        # Current memory must appear in top-k AND stale memory must NOT appear in top-k.
        success = 1.0 if (bool(hit_ranks) and not stale_ranks) else 0.0
    else:
        success = 1.0 if (bool(hit_ranks) and not stale_ranks) else 0.0
    return {
        "success": success,
        "recall_at_k": recall_k,
        "mrr": mrr,
        "stale_in_top_k": stale_hit,
        "abstention_correct": None,
    }


def _deduplicated_wall_latency_ms(
    sub_results: dict[str, SubstrateResult],
    selected: list[str],
    *,
    probe_mode: str = "none",
) -> float:
    """Estimate stage wall-clock latency charging each shared retrieval stage at most ONCE."""
    need_s1 = (
        probe_mode in ("lexical_probe", "hybrid_probe")
        or any(s in selected for s in ("S1_bm25", "S2_fused_hybrid", "S3_graph_expanded", "S2_high_conf_top1_gate"))
    )
    need_dense = (
        probe_mode == "hybrid_probe"
        or any(s in selected for s in ("S2_fused_hybrid", "S3_graph_expanded", "S2_high_conf_top1_gate"))
    )
    need_graph = "S3_graph_expanded" in selected
    need_gate = "S2_high_conf_top1_gate" in selected

    total = 0.0
    if need_s1:
        total += float(sub_results["S1_bm25"].latency_ms)
    if need_dense:
        total += float(sub_results["S2_fused_hybrid"].extra.get("marginal_ms", sub_results["S2_fused_hybrid"].latency_ms))
    if need_graph:
        total += float(sub_results["S3_graph_expanded"].extra.get("marginal_ms", 0.0))
    if need_gate:
        total += float(sub_results["S2_high_conf_top1_gate"].extra.get("marginal_ms", 0.0))
    return round(total, 3)


def _fuse_selected_substrates(
    sub_results: dict[str, SubstrateResult],
    selected: list[str],
    probs: dict[str, float],
    k: int,
    *,
    probe_mode: str = "none",
) -> tuple[list[str], bool, float]:
    """Fuse ONLY the arms chosen by Head A and return deduplicated stage-cost estimate."""
    wall_ms = _deduplicated_wall_latency_ms(sub_results, selected, probe_mode=probe_mode)
    if not selected:
        return [], True, wall_ms
    if selected == ["S2_high_conf_top1_gate"]:
        r = sub_results["S2_high_conf_top1_gate"]
        return r.ids[:1], r.abstained, wall_ms

    scores: dict[str, float] = {}
    all_abstained = True
    for s in selected:
        r = sub_results[s]
        if not r.abstained and r.ids:
            all_abstained = False
            w = max(0.1, float(probs.get(s, 0.5)))
            for rank_idx, doc_id in enumerate(r.ids[: max(k, 10)]):
                scores[doc_id] = scores.get(doc_id, 0.0) + w / (30.0 + rank_idx + 1)
    if all_abstained or not scores:
        return [], True, wall_ms
    ordered = [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ordered[:k], False, wall_ms


def _extract_router_probe_features(
    query: str,
    s1: SubstrateResult,
    s2: SubstrateResult | None = None,
    *,
    bow_dim: int = 16,
    probe_mode: str = "hybrid_probe",
) -> np.ndarray:
    """Query + cheap observable retrieval-probe features (ZERO ground-truth leakage).

    - `lexical_probe`: uses only `S1_bm25` (~5.7 ms) + query shape before dense lookup.
    - `hybrid_probe`: also includes `S2` top dense cosine & dense-vs-BM25 agreement
      (~16.7 ms) before deciding `S1` vs `S2` vs `S3` graph expansion vs `S4` k=1/abstain.
    """
    from neural_controller.controller import _hashed_bow

    low = (query or "").lower()
    q_bow = _hashed_bow(query, bow_dim)
    raw_hits = int(s1.extra.get("raw_hits") or 0)
    top1 = float(s1.top_score)
    top2 = float(s1.extra.get("top2_score") or 0.0)
    gap = float(s1.extra.get("score_gap") or 0.0)
    mean5 = float(s1.extra.get("mean_top5") or 0.0)
    has_temporal = 1.0 if any(w in low for w in ("when", "date", "latest", "recent", "history", "2025", "2026", "before", "after", "month", "week")) else 0.0
    has_update = 1.0 if any(w in low for w in ("current", "now", "instead", "replace", "updated", "changed", "new", "still", "policy", "rule")) else 0.0
    has_code = 1.0 if any(k in low for k in ("/", ".py", "pytest", "--", "`", "sql", "hook", "port", "ssh")) else 0.0
    toks = _query_tokens(query)

    top_dense = 0.0
    dense_over_54 = 0.0
    dense_bm25_agree = 0.0
    if probe_mode == "hybrid_probe" and s2 is not None:
        top_dense = float(s2.extra.get("top_dense") or 0.0)
        dense_over_54 = 1.0 if top_dense >= 0.54 else 0.0
        s1_top = (s1.extra.get("raw_ids") or [None])[0]
        s2_top = (s2.extra.get("raw_ids") or [None])[0]
        dense_bm25_agree = 1.0 if (s1_top is not None and s1_top == s2_top) else 0.0

    probe = np.array(
        [
            top1,
            top2,
            gap,
            mean5,
            1.0 if s1.abstained else 0.0,
            min(1.0, math.log1p(raw_hits) / 4.0),
            min(1.0, len(toks) / 12.0),
            math.log1p(len(query or "")) / 8.0,
            has_temporal,
            has_update,
            has_code,
            top_dense,
            top_dense * top_dense,
            dense_over_54,
            dense_bm25_agree,
        ],
        dtype=np.float32,
    )
    return np.concatenate([probe, q_bow], axis=0).astype(np.float32)


def _mean_or_none(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(clean)), 4) if clean else None


def evaluate_portfolio_and_router(
    queries: list[Query],
    substrates: PortfolioSubstrates,
    *,
    k: int = 5,
    pool: int = 20,
    bow_dim: int = 16,
    ctx_dim: int = 16,
    hidden_dim: int = 32,
    owm_alpha: float = 1.0,
    owm_beta: float = 1.0,
    forget_lambda: float = 1.0,
    l2_reg: float = 0.05,
    lr: float = 0.12,
    epochs: int = 40,
    max_substrates: int = 2,
    threshold: float = 0.45,
    probe_mode: str = "hybrid_probe",
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 4 substrates on dev queries and benchmark Head A OWM+CDP router via CV.

    Hard seal: refuses any query whose `split != 'dev'` BEFORE issuing any retrieval call.
    """
    non_dev = [q.id for q in queries if q.split != "dev"]
    if non_dev:
        raise ValueError(
            f"Refusing non-dev queries ({len(non_dev)} rows, first={non_dev[0]!r}): "
            "held-out test split is sealed."
        )
    per_query_subs: list[dict[str, SubstrateResult]] = []
    per_query_scores: list[dict[str, dict[str, Any]]] = []
    y_matrix = np.zeros((len(queries), len(BENCH_ARMS)), dtype=np.float32)
    strategy_hits_count = 0

    for qi, q in enumerate(queries):
        s1 = substrates.run_s1_bm25(q.text, pool=pool)
        s2, rrf = substrates.run_s2_fused_hybrid(q.text, s1, pool=pool)
        s3 = substrates.run_s3_graph_expanded(s2, rrf, pool=pool)
        s2_gate = substrates.run_s2_high_conf_top1_gate(q.text, s2)
        if substrates.probe_procedural_s4_diagnostic(q.text) is not None:
            strategy_hits_count += 1
        smap = {
            "S1_bm25": s1,
            "S2_fused_hybrid": s2,
            "S3_graph_expanded": s3,
            "S2_high_conf_top1_gate": s2_gate,
        }
        per_query_subs.append(smap)
        q_sc: dict[str, dict[str, Any]] = {}
        for si, sname in enumerate(BENCH_ARMS):
            sc = score_retrieval_outcome(q, smap[sname].ids, smap[sname].abstained, k)
            q_sc[sname] = sc
            y_matrix[qi, si] = float(sc["success"])
        per_query_scores.append(q_sc)

    # Summarize each single arm + always-all + single-best-arm oracle
    def _agg_metrics(outcomes: list[dict[str, Any]], latencies: list[float]) -> dict[str, Any]:
        return {
            "success_rate": _mean_or_none([o["success"] for o in outcomes]),
            "recall_at_k": _mean_or_none([o["recall_at_k"] for o in outcomes]),
            "mrr": _mean_or_none([o["mrr"] for o in outcomes]),
            "stale_in_top_k": _mean_or_none([o["stale_in_top_k"] for o in outcomes]),
            "abstention_accuracy": _mean_or_none([o["abstention_correct"] for o in outcomes]),
            "stage_latency_estimate_ms": _mean_or_none(latencies),
        }

    substrate_summary: dict[str, Any] = {}
    per_category_substrate: dict[str, dict[str, float | None]] = {}
    categories = sorted({q.category for q in queries})
    for cat in categories:
        per_category_substrate[cat] = {}
    for sname in BENCH_ARMS:
        outs = [per_query_scores[i][sname] for i in range(len(queries))]
        lats = [per_query_subs[i][sname].latency_ms for i in range(len(queries))]
        substrate_summary[sname] = _agg_metrics(outs, lats)
        for cat in categories:
            cat_outs = [per_query_scores[i][sname]["success"] for i, q in enumerate(queries) if q.category == cat]
            per_category_substrate[cat][sname] = _mean_or_none(cat_outs)

    # Always-all fusion baseline
    all_outs, all_lats = [], []
    for i, q in enumerate(queries):
        ids, abst, lat = _fuse_selected_substrates(
            per_query_subs[i], list(BENCH_ARMS), {s: 1.0 for s in BENCH_ARMS}, k
        )
        all_outs.append(score_retrieval_outcome(q, ids, abst, k))
        all_lats.append(lat)
    always_all_summary = _agg_metrics(all_outs, all_lats)

    # Oracle upper bound (best single substrate per query)
    oracle_success = [float(np.max(y_matrix[i])) for i in range(len(queries))]
    oracle_rate = round(float(np.mean(oracle_success)), 4) if oracle_success else None
    best_single_rate = max(
        (v["success_rate"] for v in substrate_summary.values() if v["success_rate"] is not None),
        default=0.0,
    )

    # Precompute query + cheap retrieval-probe features once for all dev queries (zero leakage!)
    x_probe = np.stack(
        [
            _extract_router_probe_features(
                queries[i].text,
                per_query_subs[i]["S1_bm25"],
                per_query_subs[i]["S2_fused_hybrid"],
                bow_dim=bow_dim,
                probe_mode=probe_mode,
            )
            for i in range(len(queries))
        ],
        axis=0,
    )
    c_probe = np.stack(
        [build_context_vector(client="claude", regime=classify_regime(queries[i].text), ctx_dim=ctx_dim) for i in range(len(queries))],
        axis=0,
    )
    n_probe_scalars = 15

    # Stratified K-Fold CV for Head A CDP+Linear Per-Substrate Binary Portfolio Router.
    # When `shuffle_train_seed` is set, shuffles WHOLE outcome rows strictly inside each
    # training fold `tr` while evaluating BOTH routed success and per-substrate AUROC on
    # untouched real validation outcomes `y_matrix[va]` using the exact same folds/seeds.
    def _run_head_a_cv(y_mat: np.ndarray, *, shuffle_train_seed: int | None = None) -> dict[str, Any]:
        cat_labels = np.array([q.category for q in queries])
        min_cat = min(int(np.sum(cat_labels == c)) for c in categories)
        actual_folds = min(n_folds, max(2, min_cat))
        skf = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=seed)

        oof_probs = np.zeros_like(y_mat)
        routed_outs: list[dict[str, Any]] = [{} for _ in range(len(queries))]
        routed_lats: list[float] = [0.0 for _ in range(len(queries))]
        router_overhead_lats: list[float] = [0.0 for _ in range(len(queries))]
        subs_called_counts: list[int] = []
        sub_selection_freq: dict[str, int] = {s: 0 for s in BENCH_ARMS}

        for fold_idx, (tr, va) in enumerate(skf.split(np.zeros(len(queries)), cat_labels)):
            # Fit scalar standardization strictly on the training fold (zero test/val leakage).
            sc_tr = x_probe[tr, :n_probe_scalars]
            sc_mean = np.mean(sc_tr, axis=0, keepdims=True)
            sc_std = np.std(sc_tr, axis=0, keepdims=True) + 1e-6
            sc_norm = np.clip((x_probe[:, :n_probe_scalars] - sc_mean) / sc_std, -4.0, 4.0)

            rot = CDPRotator(x_probe.shape[1], ctx_dim, hidden_dim, seed=seed + fold_idx)
            # Scale RMSNorm output by 1/sqrt(hidden_dim) so the CDP branch has unit norm
            # and does not drown out the standardized probe scalars by sqrt(d).
            cdp_unit = rot.forward(x_probe, c_probe) / math.sqrt(max(1, hidden_dim))
            h_all = np.concatenate([cdp_unit, sc_norm], axis=1).astype(np.float32)
            heads = {
                sname: OWMLinearHead(
                    h_all.shape[1],
                    1,
                    alpha=owm_alpha,
                    beta=owm_beta,
                    forget_lambda=forget_lambda,
                    l2_reg=l2_reg,
                    seed=seed + 10 + si + fold_idx,
                )
                for si, sname in enumerate(BENCH_ARMS)
            }
            if shuffle_train_seed is not None:
                rng_s = np.random.default_rng(shuffle_train_seed + fold_idx)
                y_tr_fold = y_mat[tr][rng_s.permutation(len(tr))]
            else:
                y_tr_fold = y_mat[tr]

            rng_f = np.random.default_rng(seed + fold_idx)
            for si, sname in enumerate(BENCH_ARMS):
                head = heads[sname]
                y_col = y_tr_fold[:, si : si + 1]
                for _ in range(epochs):
                    perm = rng_f.permutation(len(tr))
                    head.step(h_all[tr][perm], y_col[perm], lr=lr, loss_type="bce", use_owm=True)
                head.consolidate_task_subspace(h_all[tr], batch_size=4)

            for i in va:
                # Time the COMPLETE online router path: feature extraction + CDP + heads + selection + fusion.
                t_r = time.perf_counter()
                xi = _extract_router_probe_features(
                    queries[i].text,
                    per_query_subs[i]["S1_bm25"],
                    per_query_subs[i]["S2_fused_hybrid"],
                    bow_dim=bow_dim,
                    probe_mode=probe_mode,
                )[None, :]
                ci = build_context_vector(
                    client="claude", regime=classify_regime(queries[i].text), ctx_dim=ctx_dim
                )[None, :]
                sci = np.clip((xi[:, :n_probe_scalars] - sc_mean) / sc_std, -4.0, 4.0)
                hi = np.concatenate(
                    [rot.forward(xi, ci) / math.sqrt(max(1, hidden_dim)), sci], axis=1
                ).astype(np.float32)
                probs = {
                    sname: round(float(heads[sname].predict_proba(hi).item()), 4)
                    for sname in BENCH_ARMS
                }
                for si, sname in enumerate(BENCH_ARMS):
                    oof_probs[i, si] = probs[sname]
                ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
                if ranked[0][0] == "S2_high_conf_top1_gate":
                    sel = ["S2_high_conf_top1_gate"]
                elif len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) >= 0.12:
                    sel = [ranked[0][0]]
                else:
                    sel = [name for name, pr in ranked if pr >= threshold][:max_substrates]
                    if not sel:
                        sel = [ranked[0][0]]
                    if len(sel) > 1 and "S2_high_conf_top1_gate" in sel:
                        sel = [s for s in sel if s != "S2_high_conf_top1_gate"]

                subs_called_counts.append(len(sel))
                for s in sel:
                    sub_selection_freq[s] += 1
                ids, abst, stage_est_ms = _fuse_selected_substrates(
                    per_query_subs[i], sel, probs, k, probe_mode=probe_mode
                )
                r_total_ms = (time.perf_counter() - t_r) * 1000.0
                routed_outs[i] = score_retrieval_outcome(queries[i], ids, abst, k)
                router_overhead_lats[i] = round(r_total_ms, 3)
                routed_lats[i] = round(stage_est_ms + r_total_ms, 3)

        # Always evaluate predictor AUROC against untouched REAL validation labels `y_mat`.
        head_a_auroc: dict[str, float | None] = {}
        for si, sname in enumerate(BENCH_ARMS):
            if len(np.unique(y_mat[:, si])) >= 2:
                head_a_auroc[sname] = round(float(roc_auc_score(y_mat[:, si], oof_probs[:, si])), 4)
            else:
                head_a_auroc[sname] = None

        agg = _agg_metrics(routed_outs, routed_lats)
        routed_rate = agg["success_rate"] or 0.0
        gap_closed = None
        if oracle_rate is not None and oracle_rate > best_single_rate + 1e-9:
            gap_closed = round((routed_rate - best_single_rate) / (oracle_rate - best_single_rate), 4)
        return {
            **agg,
            "router_full_path_overhead_ms": _mean_or_none(router_overhead_lats),
            "oracle_gap_closed": gap_closed,
            "avg_substrates_called": round(float(np.mean(subs_called_counts)), 3) if subs_called_counts else None,
            "selection_counts": sub_selection_freq,
            "per_substrate_predictor_auroc": head_a_auroc,
        }

    head_a_real = _run_head_a_cv(y_matrix, shuffle_train_seed=None)

    # Mandatory within-fold whole-row shuffled-label negative control (5 permutations).
    # Keeps folds & seeds identical to real CV and evaluates against untouched real validation labels.
    shuf_rates: list[float] = []
    shuf_aucs_by_sub: dict[str, list[float]] = {s: [] for s in BENCH_ARMS}
    for t_idx in range(5):
        res_s = _run_head_a_cv(y_matrix, shuffle_train_seed=seed + 777 + t_idx * 31)
        if res_s["success_rate"] is not None:
            shuf_rates.append(float(res_s["success_rate"]))
        for sname in BENCH_ARMS:
            val = res_s["per_substrate_predictor_auroc"].get(sname)
            if val is not None:
                shuf_aucs_by_sub[sname].append(float(val))

    return {
        "router_variant": "experimental_probe_cdp_linear_cv",
        "queries_evaluated": len(queries),
        "probe_mode": probe_mode,
        "categories": {cat: int(sum(1 for q in queries if q.category == cat)) for cat in categories},
        "procedural_s4_strategy_hits_diagnostic": strategy_hits_count,
        "arms_note": (
            "Entity-ID recall arms are S1_bm25, S2_fused_hybrid, S3_graph_expanded, and "
            "S2_high_conf_top1_gate (dense top_dense >= 0.54 k=1 gate). Procedural "
            "distilled_strategies (S4) are NOT scored as entity-ID recall and are reported "
            "separately as diagnostic hit counts."
        ),
        "deployment_parity_note": (
            "This experimental CV router uses retrieval probes, unit-scaled CDP, and fold-standardized "
            "scalars, which differ from NeuralMemoryController.route_query (query-only) and do not "
            "directly validate the deployed query-only router."
        ),
        "cv_note": (
            "Single-task 5-fold CV measures CDP+linear routing quality (OWM projector P=I during fit); "
            "sequential continual-learning OWM anti-forgetting is benchmarked separately in bench_hydra.py."
        ),
        "substrates_standalone": substrate_summary,
        "per_category_substrate_success": per_category_substrate,
        "always_all_fusion": always_all_summary,
        "oracle_single_best_rate": oracle_rate,
        "best_single_substrate_rate": best_single_rate,
        "head_a_experimental_router": head_a_real,
        "shuffled_label_control": {
            "n_permutations": 5,
            "method": "within_fold_whole_row_train_shuffle_evaluated_on_real_val",
            "success_rate_mean": _mean_or_none(shuf_rates),
            "per_substrate_predictor_auroc_mean": {
                s: _mean_or_none(vals) for s, vals in shuf_aucs_by_sub.items()
            },
        },
    }


def run_from_config(cfg: Any, out_dir: Path) -> dict[str, Any]:
    """Execute the sealed dev-split router benchmark from a Hydra DictConfig."""
    # HARD SEAL: NEVER allow held-out test split in router tuning/benchmarking!
    if str(cfg.data.split) != "dev":
        raise ValueError(f"Refusing non-dev split {cfg.data.split!r}: held-out test split is sealed.")

    queries = load_queries(Path(cfg.data.queries_jsonl), split="dev", confirm_test=False)
    aliases: dict[str, str] = {}
    if cfg.data.get("aliases_json") and Path(cfg.data.aliases_json).is_file():
        aliases = json.loads(Path(cfg.data.aliases_json).read_text(encoding="utf-8"))

    subs = PortfolioSubstrates(
        Path(cfg.data.db_path),
        aliases=aliases,
        ollama_url=cfg.retrieval.ollama_url,
        embed_model=cfg.retrieval.embed_model,
        qdrant_url=cfg.retrieval.qdrant_url,
        qdrant_collection=cfg.retrieval.qdrant_collection,
        abstention_bm25_floor=cfg.retrieval.abstention_bm25_floor,
        abstention_dense_floor=cfg.retrieval.abstention_dense_floor,
        abstention_strategy_floor=cfg.retrieval.abstention_strategy_floor,
    )
    try:
        res = evaluate_portfolio_and_router(
            queries,
            subs,
            k=cfg.retrieval.k,
            pool=cfg.retrieval.pool,
            bow_dim=cfg.router.bow_dim,
            ctx_dim=cfg.router.ctx_dim,
            hidden_dim=cfg.router.hidden_dim,
            owm_alpha=cfg.router.owm_alpha,
            owm_beta=cfg.router.owm_beta,
            forget_lambda=cfg.router.forget_lambda,
            l2_reg=cfg.router.get("l2_reg", 0.05),
            lr=cfg.router.lr,
            epochs=cfg.router.epochs,
            max_substrates=cfg.router.max_substrates,
            threshold=cfg.router.threshold,
            probe_mode=cfg.router.get("probe_mode", "hybrid_probe"),
            n_folds=cfg.router.n_folds,
            seed=cfg.router.seed,
        )
    finally:
        subs.close()

    summary = {
        "hydra_run_dir": str(out_dir),
        "split": "dev",
        "held_out_test_rows_scored": 0,
        **res,
    }
    txt = json.dumps(summary, indent=2, allow_nan=False)
    (out_dir / "summary.json").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return summary


if __name__ == "__main__":
    import hydra
    from omegaconf import DictConfig

    @hydra.main(version_base=None, config_path="conf", config_name="router")
    def main(cfg: DictConfig) -> None:
        out_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        run_from_config(cfg, out_dir)

    main()
