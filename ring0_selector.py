#!/usr/bin/env python3
"""
Ring-0 Recall Selection: Exact Woodbury Greedy Log-Det + Epistemic Facility Location.

Clean-room Python/NumPy implementation inspired by MemKernel (MIT License),
adapted for enhanced-memory-mcp's hybrid dense+FTS5+neural recall pipeline with
two explicit mathematical fixes over the upstream reference:
1. Query-conditioned entity diffusion normalizes transition probabilities
   strictly over OTHER neighbors (m != b) so zero diffusion mass leaks back onto
   the already-selected item.
2. Stage-1 epistemic zero-inject gate always computes `eff_gate = max(tau_rel, tau_gate)`
   so passing a lower per-item floor never bypasses the configured abstention gate.

Zero mandatory extra dependencies: uses NumPy when installed and falls back to
pure-Python exact float64 arithmetic otherwise.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - pure-Python fallback
    _np = None  # type: ignore[assignment]

from literal_provenance import extract_hard_literals

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{1,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "from", "are", "was", "were",
        "not", "but", "have", "has", "had", "all", "any", "can", "will", "how",
        "what", "when", "where", "why", "who", "into", "onto", "over", "under",
        "about", "more", "most", "some", "such", "only", "also", "then", "than",
        "very", "just", "does", "did", "should", "would", "could", "each", "other",
        "their", "there", "here", "these", "those", "been", "being", "your", "our",
        "its", "after", "before", "between", "through", "during", "without", "within",
    }
)


@dataclass
class LogDetResult:
    """Result of greedy Woodbury Log-Det candidate diversification."""

    selected_indices: list[int]
    hop_boosts: list[float]
    final_weights: list[float]
    marginal_gains: list[float]
    total_logdet: float


@dataclass
class FacilityLocationResult:
    """Result of Stage-1 Epistemic Gate + Stage-2A Bridge + Stage-2B Facility Location."""

    selected_indices: list[int]
    zero_inject: bool
    top1_score: float
    effective_gate: float
    used_tokens: int
    bridged_indices: list[int] = field(default_factory=list)
    effective_values: list[float] = field(default_factory=list)


def _normalize_vec(vec: Optional[Sequence[float]]) -> Optional[list[float]]:
    if vec is None:
        return None
    vals = [float(x) for x in vec]
    if not vals:
        return None
    norm = math.sqrt(sum(x * x for x in vals))
    if norm <= 1e-12:
        return None
    inv = 1.0 / norm
    return [x * inv for x in vals]


def _dot_py(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def estimate_tokens(text: str, *, min_tokens: int = 1) -> int:
    """Deterministic lightweight token estimate (~4 chars/token) for budgeting."""
    if not text:
        return max(1, min_tokens)
    words = len(text.split())
    char_est = (len(text) + 3) // 4
    return max(min_tokens, words, char_est)


def build_lexical_unit_vectors(texts: Sequence[str], *, dim: int = 128) -> list[list[float]]:
    """Build deterministic L2-normalized hashed feature vectors for text candidates.

    Used when dense embeddings are not loaded in memory so Log-Det and Facility
    Location still diversify near-duplicate snippets cleanly with zero I/O.
    """
    if dim < 16:
        raise ValueError("dim must be >= 16")
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        low = (text or "").lower()
        tokens = [t for t in _TOKEN_RE.findall(low) if t not in _STOPWORDS]
        literals = [lit.lower() for lit in extract_hard_literals(text or "")]

        def _add_feat(feat: str, weight: float) -> None:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        for tok in tokens:
            _add_feat(f"w:{tok}", 1.0)
            if len(tok) >= 4:
                for i in range(0, min(len(tok) - 3, 12)):
                    _add_feat(f"c:{tok[i:i + 4]}", 0.35)
        for lit in literals:
            _add_feat(f"l:{lit}", 1.5)

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-12:
            inv = 1.0 / norm
            out.append([x * inv for x in vec])
        else:
            out.append([0.0] * dim)
    return out


def extract_candidate_tags(name: str, entity_type: str = "", text: str = "") -> list[str]:
    """Extract canonical entity/literal tags for graph diffusion & rare-entity bridging."""
    tags: set[str] = set()
    for lit in extract_hard_literals(f"{name} {text}"):
        low = lit.lower()
        if len(low) >= 3:
            tags.add(f"lit:{low}")
    name_norm = re.sub(r"[^a-z0-9]+", " ", (name or "").lower())
    for tok in name_norm.split():
        if len(tok) >= 4 and tok not in _STOPWORDS and not tok.isdigit():
            tags.add(f"tok:{tok}")
    if entity_type:
        et = entity_type.strip().lower()
        if et and et not in ("general", "memory", "entity"):
            tags.add(f"type:{et}")
    return sorted(tags)


def woodbury_logdet_select(
    scores: Sequence[float],
    vectors: Optional[Sequence[Optional[Sequence[float]]]] = None,
    *,
    entity_sets: Optional[Sequence[Sequence[str]]] = None,
    trust_ranks: Optional[Sequence[int]] = None,
    created_order: Optional[Sequence[float]] = None,
    k: int = 10,
    tau: float = 0.10,
    gamma: float = 6.0,
    beta: float = 0.35,
    low_trust_max_rank: int = 1,
) -> LogDetResult:
    """Exact rank-1 Woodbury / Gram-Schmidt greedy Log-Det candidate selection.

    Maximizes `log det(I + V_S^T diag(w_S) V_S)` incrementally using exact rank-1
    Sherman-Morrison-Woodbury updates:
      - `a_j = exp(clamp((s_j - s_max) / tau, -40, 0))`
      - `w_j = gamma * a_j`
      - `d2[p] = v_p^T M_t^{-1} v_p` (1.0 initially for unit vectors, 0.5 when vector absent)
      - Step gain: `log1p(w_cur[p] * d2[p])`
      - Rank-1 update: `r = v_b - sum_{m<t} (u_m . v_b) u_m`,
        `u_t = sqrt(w_b / (1 + w_b * d2[b])) * r`, `d2[p] = max(0, d2[p] - (v_p . u_t)^2)`
      - Entity diffusion (when `beta > 0` and `entity_sets` given): distributes
        `(gamma * beta * a_rel[b] / |ents(b)|) * P(m | c, q, m != b)` across
        unselected neighbors sharing entity `c` (excluding self-mass on `b`).
      - Low-trust anti-crowding cap: candidates with `trust_rank <= low_trust_max_rank`
        are capped at `max(1, K // 3)` slots while higher-trust candidates remain.
    """
    n = len(scores)
    if n == 0 or k <= 0:
        return LogDetResult([], [], [], [], 0.0)

    k_eff = min(int(k), n)
    tau_ld = max(1e-3, float(tau))
    gamma_ld = max(1e-2, float(gamma))
    beta_ld = max(0.0, float(beta))

    s_comb = [float(s) for s in scores]
    s_max = max(s_comb)

    a_rel = [math.exp(max(-40.0, min(0.0, (sc - s_max) / tau_ld))) for sc in s_comb]
    w_cur = [gamma_ld * a for a in a_rel]
    hop_boost = [0.0] * n

    norm_vecs: list[Optional[list[float]]] = [None] * n
    dim = 0
    if vectors is not None:
        if len(vectors) != n:
            raise ValueError(f"vectors length ({len(vectors)}) must match scores length ({n})")
        for idx, raw_v in enumerate(vectors):
            nv = _normalize_vec(raw_v)
            if nv is not None:
                if dim == 0:
                    dim = len(nv)
                elif len(nv) != dim:
                    raise ValueError(f"inconsistent vector dimensions: expected {dim}, got {len(nv)}")
                norm_vecs[idx] = nv

    has_vec = [v is not None for v in norm_vecs]
    d2 = [1.0 if hv else 0.5 for hv in has_vec]

    # Build entity cluster adjacency for query-conditioned forward diffusion.
    pos_to_ents: list[list[str]] = [[] for _ in range(n)]
    ent_to_pos: dict[str, list[int]] = {}
    if beta_ld > 0.0 and entity_sets is not None:
        if len(entity_sets) != n:
            raise ValueError(
                f"entity_sets length ({len(entity_sets)}) must match scores length ({n})"
            )
        for p, ents in enumerate(entity_sets):
            uniq = sorted({str(e) for e in (ents or ()) if e})
            pos_to_ents[p] = uniq
            for cid in uniq:
                ent_to_pos.setdefault(cid, []).append(p)

    # Low-trust anti-crowding cap (e.g. ASSISTANT=1 capped at max(1, K//3)).
    ranks: Optional[list[int]] = None
    max_low_slots = max(1, k_eff // 3)
    low_taken = 0
    high_remaining = 0
    if trust_ranks is not None:
        if len(trust_ranks) != n:
            raise ValueError(
                f"trust_ranks length ({len(trust_ranks)}) must match scores length ({n})"
            )
        ranks = [int(r) for r in trust_ranks]
        high_remaining = sum(1 for r in ranks if r > low_trust_max_rank)

    created = (
        [float(c) for c in created_order]
        if created_order is not None and len(created_order) == n
        else [float(-i) for i in range(n)]
    )

    use_np = _np is not None and dim > 0
    v_mat = None
    if use_np:
        v_mat = _np.zeros((n, dim), dtype=_np.float64)
        for idx, nv in enumerate(norm_vecs):
            if nv is not None:
                v_mat[idx] = nv
    u_basis_np: list[Any] = []
    u_basis_py: list[list[float]] = []

    chosen = [False] * n
    selected: list[int] = []
    marginal_gains: list[float] = []

    for _step in range(k_eff):
        defer_low = ranks is not None and low_taken >= max_low_slots and high_remaining > 0
        best = -1
        best_gain = -1.0

        for p in range(n):
            if chosen[p]:
                continue
            if defer_low and ranks is not None and ranks[p] <= low_trust_max_rank:
                continue
            gain = math.log1p(max(0.0, w_cur[p] * max(0.0, d2[p])))
            better = best < 0 or gain > best_gain + 1e-12
            if not better and abs(gain - best_gain) <= 1e-12:
                if s_comb[p] != s_comb[best]:
                    better = s_comb[p] > s_comb[best]
                else:
                    better = created[p] > created[best]
            if better:
                best = p
                best_gain = gain

        if best < 0:
            break

        chosen[best] = True
        selected.append(best)
        marginal_gains.append(best_gain)
        if ranks is not None:
            if ranks[best] <= low_trust_max_rank:
                low_taken += 1
            elif high_remaining > 0:
                high_remaining -= 1

        # Exact rank-1 Woodbury update: M_{t+1}^{-1} = M_t^{-1} - u_t u_t^T.
        if has_vec[best]:
            wb = w_cur[best]
            denom = 1.0 + wb * max(0.0, d2[best])
            if wb > 0.0 and denom > 1e-12:
                scale = math.sqrt(wb / denom)
                if use_np and v_mat is not None:
                    vb = v_mat[best]
                    r_vec = vb.copy()
                    for um in u_basis_np:
                        r_vec -= float(_np.dot(um, vb)) * um
                    ut = scale * r_vec
                    u_basis_np.append(ut)
                    proj = _np.sum(v_mat * ut, axis=1)
                    for p in range(n):
                        if not chosen[p] and has_vec[p]:
                            d2[p] = max(0.0, d2[p] - float(proj[p]) * float(proj[p]))
                else:
                    vb_py = norm_vecs[best]
                    assert vb_py is not None
                    r_py = list(vb_py)
                    for um_py in u_basis_py:
                        dot = _dot_py(um_py, vb_py)
                        for d_i in range(dim):
                            r_py[d_i] -= dot * um_py[d_i]
                    ut_py = [scale * x for x in r_py]
                    u_basis_py.append(ut_py)
                    for p in range(n):
                        if not chosen[p] and has_vec[p]:
                            vp_py = norm_vecs[p]
                            assert vp_py is not None
                            vu = _dot_py(vp_py, ut_py)
                            d2[p] = max(0.0, d2[p] - vu * vu)

        # Query-conditioned entity diffusion normalized strictly over neighbors (m != best).
        if beta_ld > 0.0 and pos_to_ents[best]:
            coeff = gamma_ld * beta_ld * a_rel[best] / float(len(pos_to_ents[best]))
            for cid in pos_to_ents[best]:
                others = [m for m in ent_to_pos.get(cid, ()) if m != best]
                if not others:
                    continue
                c_max = max(s_comb[m] for m in others)
                exps = [
                    (m, math.exp(max(-40.0, min(0.0, (s_comb[m] - c_max) / (2.0 * tau_ld)))))
                    for m in others
                ]
                sum_e = sum(ex for _, ex in exps) + 1e-12
                for m, ex in exps:
                    if not chosen[m]:
                        inc = coeff * (ex / sum_e)
                        w_cur[m] += inc
                        hop_boost[m] += inc / gamma_ld

    return LogDetResult(
        selected_indices=selected,
        hop_boosts=hop_boost,
        final_weights=w_cur,
        marginal_gains=marginal_gains,
        total_logdet=sum(marginal_gains),
    )


def epistemic_facility_location_select(
    scores: Sequence[float],
    vectors: Optional[Sequence[Optional[Sequence[float]]]] = None,
    *,
    token_counts: Optional[Sequence[int]] = None,
    entity_sets: Optional[Sequence[Sequence[str]]] = None,
    entity_degrees: Optional[Mapping[str, int]] = None,
    days: Optional[Sequence[Optional[float]]] = None,
    max_items: int = 5,
    token_budget: int = 640,
    tau_rel: float = 0.0,
    tau_gate: float = 0.0,
    bridge_alpha: float = 0.20,
    lam_e: float = 0.30,
    lam_t: float = 0.15,
    sigma_w: float = 0.15,
    enable_bridge: bool = True,
) -> FacilityLocationResult:
    """Stage-1 Epistemic Zero-Inject Gate + Stage-2A Bridge + Stage-2B Facility Location.

    - Stage 1: Computes `eff_gate = max(tau_rel, tau_gate)`. If `max(scores) < eff_gate`,
      returns empty selection with `zero_inject=True`.
    - Stage 2A: For low-scoring candidates (`v_j < 0.50`) sharing a rare entity with an
      anchor (`r_i >= 0.40`), borrows `bridge_alpha * r_i * (1/sqrt(deg(c))) * (0.6 + 0.4 * kt)`.
    - Stage 2B: Density-normalized Facility Location maximizing semantic, entity, and
      temporal coverage gain per `(tokens + 8.0)` under strict `token_budget` and `max_items`.
      Normalizing `W[i, k]` by `W_den[k] = sum_i W[i, k]` makes the objective invariant to
      duplicate cluster density (10x near-duplicates carry the same weight as 1 unique memory).
    """
    n = len(scores)
    eff_gate = max(float(tau_rel), float(tau_gate))
    if n == 0 or max_items <= 0:
        return FacilityLocationResult(
            selected_indices=[],
            zero_inject=True,
            top1_score=0.0,
            effective_gate=eff_gate,
            used_tokens=0,
            bridged_indices=[],
            effective_values=[],
        )

    rr_raw = [float(s) for s in scores]
    top1 = max(rr_raw)
    if top1 < eff_gate:
        return FacilityLocationResult(
            selected_indices=[],
            zero_inject=True,
            top1_score=top1,
            effective_gate=eff_gate,
            used_tokens=0,
            bridged_indices=[],
            effective_values=list(rr_raw),
        )

    toks = (
        [max(1, int(t)) for t in token_counts]
        if token_counts is not None
        else [48] * n
    )
    if len(toks) != n:
        raise ValueError(f"token_counts length ({len(toks)}) must match scores length ({n})")

    ent_lists: list[set[str]] = [set() for _ in range(n)]
    pool_deg: dict[str, int] = {}
    if entity_sets is not None:
        if len(entity_sets) != n:
            raise ValueError(
                f"entity_sets length ({len(entity_sets)}) must match scores length ({n})"
            )
        for idx, ents in enumerate(entity_sets):
            s_ents = {str(e) for e in (ents or ()) if e}
            ent_lists[idx] = s_ents
            for e in s_ents:
                pool_deg[e] = pool_deg.get(e, 0) + 1

    def _deg(cid: str) -> int:
        if entity_degrees is not None and cid in entity_degrees:
            return max(1, int(entity_degrees[cid]))
        return max(1, pool_deg.get(cid, 1))

    has_days = days is not None and len(days) == n and any(d is not None for d in days)
    day_vals = [float(d) if (has_days and days is not None and d is not None) else 0.0 for d in (days or [None] * n)]

    # Stage 2A: 1-step max bridge borrowing along rare entities & temporal proximity.
    v_val = list(rr_raw)
    bridged: list[int] = []
    if enable_bridge and bridge_alpha > 0.0 and entity_sets is not None:
        for j in range(n):
            if v_val[j] >= 0.50 or not ent_lists[j]:
                continue
            best_borrow = 0.0
            for i in range(n):
                if i == j or rr_raw[i] < 0.40 or not ent_lists[i]:
                    continue
                shared = ent_lists[j] & ent_lists[i]
                if not shared:
                    continue
                w_sh = max(1.0 / math.sqrt(float(_deg(c))) for c in shared)
                if has_days:
                    kt = math.exp(-abs(day_vals[i] - day_vals[j]) / 3.0)
                    t_factor = 0.6 + 0.4 * kt
                else:
                    t_factor = 1.0
                br = float(bridge_alpha) * rr_raw[i] * w_sh * t_factor
                if br > best_borrow:
                    best_borrow = br
            if best_borrow > v_val[j]:
                v_val[j] = best_borrow
                bridged.append(j)

    # Normalize candidate vectors for Stage-2B semantic kernel.
    norm_vecs: list[Optional[list[float]]] = [None] * n
    dim = 0
    if vectors is not None:
        if len(vectors) != n:
            raise ValueError(f"vectors length ({len(vectors)}) must match scores length ({n})")
        for idx, raw_v in enumerate(vectors):
            nv = _normalize_vec(raw_v)
            if nv is not None:
                if dim == 0:
                    dim = len(nv)
                elif len(nv) != dim:
                    raise ValueError(f"inconsistent vector dimensions: expected {dim}, got {len(nv)}")
                norm_vecs[idx] = nv

    sig = max(1e-3, float(sigma_w))
    w_mat: list[list[float]] = [[0.0] * n for _ in range(n)]
    w_den = [1e-12] * n
    kt_mat: list[list[float]] = [[0.0] * n for _ in range(n)]
    kt_den = [1e-12] * n

    for i in range(n):
        vi = norm_vecs[i]
        for k_idx in range(n):
            if i == k_idx:
                sim = 1.0
            elif vi is not None and norm_vecs[k_idx] is not None:
                vk = norm_vecs[k_idx]
                assert vk is not None
                sim = max(0.0, min(1.0, _dot_py(vi, vk)))
            else:
                sim = 0.0
            wik = math.exp((sim - 1.0) / sig)
            w_mat[i][k_idx] = wik
            w_den[k_idx] += wik

            if has_days:
                ktik = math.exp(-abs(day_vals[i] - day_vals[k_idx]) / 2.0)
                kt_mat[i][k_idx] = ktik
                kt_den[k_idx] += ktik

    ent_w: dict[str, float] = {}
    cov_ent: dict[str, float] = {}
    for ents in ent_lists:
        for cid in ents:
            if cid not in ent_w:
                ent_w[cid] = 1.0 / math.sqrt(float(_deg(cid)))
                cov_ent[cid] = 0.0

    cov_sem = [0.0] * n
    cov_time = [0.0] * n
    used = [False] * n
    kept: list[int] = []
    used_tok = 0
    budget = int(token_budget)
    lam_t_eff = float(lam_t) if has_days else 0.0
    lam_e_eff = float(lam_e)

    for _step in range(min(int(max_items), n)):
        best_i = -1
        best_ratio = 0.0
        for i in range(n):
            if used[i] or v_val[i] < float(tau_rel):
                continue
            nt = toks[i]
            if budget > 0 and kept and used_tok + nt > budget:
                continue

            g_sem = 0.0
            g_time = 0.0
            vi_val = v_val[i]
            wi_row = w_mat[i]
            kti_row = kt_mat[i]
            for k_idx in range(n):
                ms = vi_val * wi_row[k_idx] - cov_sem[k_idx]
                if ms > 0.0:
                    g_sem += ms / w_den[k_idx]
                if lam_t_eff > 0.0:
                    mt = vi_val * kti_row[k_idx] - cov_time[k_idx]
                    if mt > 0.0:
                        g_time += mt / kt_den[k_idx]

            g_ent = 0.0
            if lam_e_eff > 0.0:
                for cid in ent_lists[i]:
                    me = vi_val - cov_ent[cid]
                    if me > 0.0:
                        g_ent += ent_w[cid] * me

            gain = g_sem + lam_e_eff * g_ent + lam_t_eff * g_time
            ratio = gain / (float(nt) + 8.0)
            if ratio > best_ratio + 1e-12 or (
                best_i >= 0 and abs(ratio - best_ratio) <= 1e-12 and vi_val > v_val[best_i]
            ):
                best_ratio = ratio
                best_i = i

        if best_i < 0:
            break

        used[best_i] = True
        kept.append(best_i)
        used_tok += toks[best_i]
        vb = v_val[best_i]
        for k_idx in range(n):
            cov_sem[k_idx] = max(cov_sem[k_idx], vb * w_mat[best_i][k_idx])
            if lam_t_eff > 0.0:
                cov_time[k_idx] = max(cov_time[k_idx], vb * kt_mat[best_i][k_idx])
        for cid in ent_lists[best_i]:
            cov_ent[cid] = max(cov_ent[cid], vb)

    return FacilityLocationResult(
        selected_indices=kept,
        zero_inject=len(kept) == 0,
        top1_score=top1,
        effective_gate=eff_gate,
        used_tokens=used_tok,
        bridged_indices=bridged,
        effective_values=v_val,
    )


def _iso_to_day(ts: Optional[str]) -> Optional[float]:
    if not ts or not isinstance(ts, str):
        return None
    import datetime as _dt

    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(s)
    except ValueError:
        try:
            d = _dt.date.fromisoformat(s[:10])
            dt = _dt.datetime(d.year, d.month, d.day, tzinfo=_dt.timezone.utc)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp() / 86400.0


def _default_trust_rank_for_type(entity_type: str) -> int:
    et = (entity_type or "").strip().lower()
    if et.startswith(("auto_memory/", "user_", "preference", "decision")):
        return 3
    if et.startswith(("reasoning_lesson", "pattern_", "causal_pattern", "distilled_strategy")):
        return 1
    return 2


def select_recall_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    limit: int = 5,
    snippets: Optional[Mapping[str, str]] = None,
    trust_ranks_by_name: Optional[Mapping[str, int]] = None,
    created_at_by_name: Optional[Mapping[str, Optional[str]]] = None,
    vectors: Optional[Sequence[Optional[Sequence[float]]]] = None,
    diversify: bool = True,
    token_budget: Optional[int] = None,
    zero_inject_threshold: Optional[float] = None,
    tau_logdet: float = 0.10,
    gamma_logdet: float = 6.0,
    beta_logdet: float = 0.35,
    bridge_alpha: float = 0.20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Ring-0 Log-Det diversification + Epistemic Facility Location over recall candidates.

    Preserves exact candidate ordering when the pool already fits within `limit`
    and neither `token_budget` nor an active calibrated `zero_inject_threshold`
    constrains selection.
    """
    n = len(candidates)
    lim = max(0, int(limit))
    if n == 0 or lim == 0:
        return [], {
            "logdet_applied": False,
            "facility_location_applied": False,
            "zero_inject": n == 0,
            "used_tokens": 0,
            "bridged_count": 0,
            "pool_size": n,
        }

    snips = snippets or {}
    trust_map = trust_ranks_by_name or {}
    created_map = created_at_by_name or {}

    # Compute calibrated [0, 1] score when dense cosine or deep_rerank_p is present.
    calibrated_scores: list[Optional[float]] = []
    raw_scores: list[float] = []
    for idx, item in enumerate(candidates):
        dr_p = item.get("deep_rerank_p")
        dense_s = item.get("score")
        rrf_s = item.get("rrf_score")
        if isinstance(dr_p, (int, float)):
            cal: Optional[float] = max(0.0, min(1.0, float(dr_p)))
        elif isinstance(dense_s, (int, float)):
            cal = max(0.0, min(1.0, float(dense_s)))
        else:
            cal = None
        calibrated_scores.append(cal)
        if isinstance(dr_p, (int, float)):
            raw_scores.append(float(dr_p))
        elif isinstance(rrf_s, (int, float)):
            raw_scores.append(float(rrf_s))
        elif isinstance(dense_s, (int, float)):
            raw_scores.append(float(dense_s))
        else:
            raw_scores.append(1.0 / float(idx + 1))

    has_calibrated = any(c is not None for c in calibrated_scores)
    eff_gate = max(0.0, float(zero_inject_threshold or 0.0))

    # Stage-1 epistemic zero-inject gate ONLY applies to calibrated [0, 1] similarity
    # (never to raw ~0.016 RRF scores from lexical-only mode).
    if eff_gate > 0.0 and has_calibrated:
        top1_cal = max(c for c in calibrated_scores if c is not None)
        if top1_cal < eff_gate:
            return [], {
                "logdet_applied": False,
                "facility_location_applied": True,
                "zero_inject": True,
                "top1_calibrated": round(top1_cal, 4),
                "effective_gate": round(eff_gate, 4),
                "used_tokens": 0,
                "bridged_count": 0,
                "pool_size": n,
            }

    needs_logdet = bool(diversify) and n > lim
    needs_facloc = (token_budget is not None and int(token_budget) > 0) or (
        bool(diversify) and n > lim and has_calibrated
    )

    if not needs_logdet and not needs_facloc:
        chosen = list(candidates[:lim])
        used_tok = sum(
            estimate_tokens(f"{c.get('name', '')} {snips.get(str(c.get('name', '')), '')}")
            for c in chosen
        )
        return chosen, {
            "logdet_applied": False,
            "facility_location_applied": False,
            "zero_inject": False,
            "used_tokens": used_tok,
            "bridged_count": 0,
            "pool_size": n,
        }

    texts: list[str] = []
    entity_sets: list[list[str]] = []
    trust_ranks: list[int] = []
    token_counts: list[int] = []
    days: list[Optional[float]] = []

    for item in candidates:
        nm = str(item.get("name") or "")
        et = str(item.get("entity_type") or "")
        sn = str(snips.get(nm) or "")
        full_txt = f"{nm} {et} {sn}".strip()
        texts.append(full_txt)
        entity_sets.append(extract_candidate_tags(nm, et, sn))
        tr = trust_map.get(nm)
        trust_ranks.append(int(tr) if tr is not None else _default_trust_rank_for_type(et))
        token_counts.append(estimate_tokens(full_txt))
        days.append(_iso_to_day(created_map.get(nm)))

    vecs = list(vectors) if vectors is not None else build_lexical_unit_vectors(texts)

    # Normalize raw scores into [0, 1] for Log-Det scale invariance when raw RRF is tiny (~0.016).
    s_min = min(raw_scores)
    s_max = max(raw_scores)
    span = s_max - s_min
    norm_scores = [
        (s - s_min) / span if span > 1e-12 else 1.0
        for s in raw_scores
    ]

    # Step 1: Woodbury Log-Det candidate pool diversification.
    logdet_applied = False
    if needs_logdet:
        k_cand = min(n, max(lim * 2, lim + 4)) if needs_facloc else lim
        ld_res = woodbury_logdet_select(
            norm_scores,
            vecs,
            entity_sets=entity_sets,
            trust_ranks=trust_ranks,
            k=k_cand,
            tau=tau_logdet,
            gamma=gamma_logdet,
            beta=beta_logdet,
        )
        pool_indices = ld_res.selected_indices
        logdet_applied = True
    else:
        pool_indices = list(range(n))

    # Step 2: Density-normalized Facility Location + token budget packing.
    facloc_applied = False
    bridged_count = 0
    zero_inject = False
    if needs_facloc and pool_indices:
        fl_scores = [
            float(calibrated_scores[i]) if calibrated_scores[i] is not None else norm_scores[i]
            for i in pool_indices
        ]
        fl_vecs = [vecs[i] for i in pool_indices]
        fl_toks = [token_counts[i] for i in pool_indices]
        fl_ents = [entity_sets[i] for i in pool_indices]
        fl_days = [days[i] for i in pool_indices]
        fl_res = epistemic_facility_location_select(
            fl_scores,
            fl_vecs,
            token_counts=fl_toks,
            entity_sets=fl_ents,
            days=fl_days,
            max_items=lim,
            token_budget=int(token_budget) if (token_budget is not None and int(token_budget) > 0) else 0,
            tau_rel=0.0,
            tau_gate=eff_gate if has_calibrated else 0.0,
            bridge_alpha=bridge_alpha,
        )
        final_indices = [pool_indices[j] for j in fl_res.selected_indices]
        facloc_applied = True
        bridged_count = len(fl_res.bridged_indices)
        zero_inject = fl_res.zero_inject
        used_tokens = fl_res.used_tokens
    else:
        final_indices = pool_indices[:lim]
        used_tokens = sum(token_counts[i] for i in final_indices)

    selected = [candidates[i] for i in final_indices]
    return selected, {
        "logdet_applied": logdet_applied,
        "facility_location_applied": facloc_applied,
        "zero_inject": zero_inject,
        "used_tokens": used_tokens,
        "bridged_count": bridged_count,
        "pool_size": n,
    }

