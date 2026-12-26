#!/usr/bin/env python3
"""NeuralMemoryController: Layer 1 model-agnostic neural control plane for enhanced-memory-mcp.

Works identically across closed frontier CLIs (Claude Code, Codex, Antigravity) and local
open-weights nodes because it operates over frozen embeddings + structured metadata rather
than requiring host-LLM hidden-state hooks.

Three OWM+CDP heads:
- Head A (substrate_router): Per-substrate binary outcome predictors over
  (S1_bm25, S2_fused_hybrid, S3_graph_expanded, S4_distilled_top1) plus regime-capped k
  (Huang et al. arXiv:2608.15008 Tables 12-14 & Figs. 4-5).
- Head B (utility_gate): Fast neural read/inject utility predictor replacing the static
  0.50 cosine floor (bootstrapped from autotrust-jev:9b shadow scores, refined online via
  OWM from retrieval_log.cited / retrieval_utility).
- Head C (write_surprise): Online novelty + prototype distance + OWM utility prior replacing
  unwired surprise_memory.py / FuzzyART.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .owm_cdp import CDPRotator, OWMLinearHead, OWMUpdateStats

SUBSTRATES = ("S1_bm25", "S2_fused_hybrid", "S3_graph_expanded", "S4_distilled_top1")
REGIMES = ("factual_qa", "code_edit", "sequential_ops", "planning")
CLIENTS = ("claude", "codex", "antigravity", "unknown")

REGIME_K_CAP: dict[str, int] = {
    "sequential_ops": 2,
    "code_edit": 3,
    "factual_qa": 5,
    "planning": 5,
}

_WORD_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_STOP = frozenset(
    "the and for that this with from have has had are was were not but you your our can "
    "will would should could what when where which who how why all any its into than then "
    "them they there here been being about also just more most some such only over under "
    "after before does did done use used using make made need needs please let run get see".split()
)
_CODE_HINTS = (
    "fix", "bug", "error", "traceback", "pytest", "test", "commit", "diff", "refactor",
    "function", "class", "import", "compile", "build", "lint", "patch", "syntax", "file",
)
_OPS_HINTS = (
    "restart", "deploy", "launchd", "systemd", "ssh", "port", "daemon", "status",
    "backup", "sync", "canary", "rollback", "kill", "pid", "disk", "vram", "gpu",
)
_PLAN_HINTS = (
    "plan", "design", "architecture", "roadmap", "gap", "audit", "evaluate", "compare",
    "strategy", "integrate", "propose", "tradeoff", "benchmark", "research",
)


def classify_regime(prompt: str) -> str:
    """Cheap deterministic observable regime label (zero LLM calls)."""
    low = (prompt or "").lower()
    words = set(_WORD_RE.findall(low))
    c_score = sum(1 for h in _CODE_HINTS if h in words or h in low)
    o_score = sum(1 for h in _OPS_HINTS if h in words or h in low)
    p_score = sum(1 for h in _PLAN_HINTS if h in words or h in low)
    if p_score >= 2 and p_score >= max(c_score, o_score):
        return "planning"
    if o_score >= 2 and o_score > c_score:
        return "sequential_ops"
    if c_score >= 2:
        return "code_edit"
    if o_score == 1 and c_score == 0:
        return "sequential_ops"
    if c_score == 1:
        return "code_edit"
    return "factual_qa"


def _terms(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOP}


def _hashed_bow(text: str, dim: int) -> np.ndarray:
    """Deterministic signed feature-hashing vector (L2-normalized, zero external deps)."""
    vec = np.zeros((dim,), dtype=np.float32)
    toks = _WORD_RE.findall((text or "").lower())
    for tok in toks[:256]:
        if tok in _STOP:
            continue
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[h_int % dim] += sign
        # Character 4-grams for subword/slug overlap
        if len(tok) >= 5:
            for j in range(0, min(len(tok) - 3, 12), 2):
                gram = tok[j : j + 4]
                gd = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                gi = int.from_bytes(gd[:4], "little")
                gs = 1.0 if (gd[4] & 1) else -1.0
                vec[gi % dim] += 0.35 * gs
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def build_context_vector(
    *,
    client: str = "unknown",
    regime: str = "factual_qa",
    workspace: str = "",
    ctx_dim: int = 32,
) -> np.ndarray:
    """Encode (client, task_regime, workspace) into a compact fixed-size context vector."""
    v = np.zeros((ctx_dim,), dtype=np.float32)
    c_key = client if client in CLIENTS else "unknown"
    r_key = regime if regime in REGIMES else "factual_qa"
    v[CLIENTS.index(c_key)] = 1.0
    v[4 + REGIMES.index(r_key)] = 1.0
    if workspace and ctx_dim > 8:
        ws_vec = _hashed_bow(workspace, ctx_dim - 8)
        v[8:] = ws_vec
    return v


def extract_candidate_features(
    prompt: str,
    candidate: dict[str, Any],
    *,
    bow_dim: int = 64,
    query_vec: np.ndarray | None = None,
    cand_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Extract fixed-width feature vector for one (prompt, memory candidate) pair.

    Combines structured retrieval signals (cosine, rank, lexical overlap, memory type,
    length, recency) with hashed query/candidate representations and elementwise interaction.
    """
    p_text = (prompt or "")[:1500]
    name = str(candidate.get("name") or "")
    c_text = str(candidate.get("text") or "")[:1000]
    p_terms = _terms(p_text)
    c_terms = _terms(f"{name} {c_text}")
    n_terms = _terms(name.replace("-", " ").replace("_", " "))
    shared = len(p_terms & c_terms)
    shared_name = len(p_terms & n_terms)
    jacc = shared / max(1, len(p_terms | c_terms))
    p_cov = shared / max(1, len(p_terms))
    name_cov = shared_name / max(1, len(n_terms))

    cosine = float(candidate.get("cosine", 0.0) or 0.0)
    raw_rank = candidate.get("rank", 0)
    if isinstance(raw_rank, bool):
        rank = 0
    else:
        try:
            rank = int(raw_rank or 0)
        except (TypeError, ValueError):
            rank = 0
    rank_recip = 1.0 / (1.0 + max(0, rank))
    bm25_norm = float(candidate.get("bm25_norm", 0.0) or 0.0)
    incumbent = 1.0 if candidate.get("incumbent") else 0.0

    lname = name.lower()
    is_ref = 1.0 if ("reference" in lname or lname.startswith("ref")) else 0.0
    is_proj = 1.0 if "project" in lname else 0.0
    is_fb = 1.0 if "feedback" in lname else 0.0
    is_thm = 1.0 if "theorem" in lname else 0.0
    is_curated = 1.0 if (is_ref or is_proj or is_fb or candidate.get("is_curated")) else 0.0
    is_old_jun_jul = 1.0 if ("2026_06" in lname or "2026-06" in lname or "2026_07" in lname or "2026-07" in lname) else 0.0
    is_question = 1.0 if "?" in p_text else 0.0

    p_len_log = math.log1p(len(p_text)) / 8.0
    c_len_log = math.log1p(len(c_text)) / 8.0
    has_code_tok = 1.0 if any(ch in p_text for ch in ("/", ".py", ".md", "`", "()", "--")) else 0.0

    scalar = np.array(
        [
            cosine,
            cosine * cosine,
            max(0.0, cosine - 0.50),
            rank_recip,
            bm25_norm,
            incumbent,
            min(1.0, shared / 8.0),
            jacc,
            p_cov,
            name_cov,
            is_curated,
            is_ref,
            is_proj,
            is_fb,
            is_thm,
            is_old_jun_jul,
            is_question,
            p_len_log,
            c_len_log,
            has_code_tok,
        ],
        dtype=np.float32,
    )

    if query_vec is not None and cand_vec is not None:
        q_proj = np.asarray(query_vec, dtype=np.float32)[:bow_dim]
        c_proj = np.asarray(cand_vec, dtype=np.float32)[:bow_dim]
        if q_proj.shape[0] < bow_dim:
            q_proj = np.pad(q_proj, (0, bow_dim - q_proj.shape[0]))
        if c_proj.shape[0] < bow_dim:
            c_proj = np.pad(c_proj, (0, bow_dim - c_proj.shape[0]))
    else:
        q_proj = _hashed_bow(p_text, bow_dim)
        c_proj = _hashed_bow(f"{name} {c_text}", bow_dim)

    inter = q_proj * c_proj
    return np.concatenate([scalar, q_proj, c_proj, inter], axis=0).astype(np.float32)


@dataclass
class RouteDecision:
    regime: str
    k_cap: int
    substrate_probs: dict[str, float]
    selected_substrates: list[str]
    latency_ms: float


class NeuralMemoryController:
    """Compact OWM+CDP neural controller with 3 specialized heads + prototype surprise gate."""

    def __init__(
        self,
        *,
        bow_dim: int = 64,
        ctx_dim: int = 32,
        hidden_dim: int = 192,
        owm_alpha: float = 1.0,
        owm_beta: float = 1.0,
        forget_lambda: float = 1.0,
        utility_threshold: float = 0.50,
        seed: int = 42,
    ):
        self.bow_dim = int(bow_dim)
        self.ctx_dim = int(ctx_dim)
        self.hidden_dim = int(hidden_dim)
        self.owm_alpha = float(owm_alpha)
        self.owm_beta = float(owm_beta)
        self.forget_lambda = float(forget_lambda)
        self.feat_dim = 20 + 3 * self.bow_dim
        self.utility_threshold = float(utility_threshold)

        # Shared CDP rotator for Head B (candidate utility) and Head A (query routing)
        self.cand_cdp = CDPRotator(self.feat_dim, self.ctx_dim, self.hidden_dim, seed=seed)
        self.query_cdp = CDPRotator(self.bow_dim + 4, self.ctx_dim, self.hidden_dim // 2, seed=seed + 1)

        # Head A: 4 independent per-substrate binary outcome predictors (arXiv:2608.15008 Table 12)
        self.head_a_routers: dict[str, OWMLinearHead] = {
            name: OWMLinearHead(
                self.hidden_dim // 2,
                1,
                alpha=owm_alpha,
                beta=owm_beta,
                forget_lambda=forget_lambda,
                seed=seed + 10 + i,
            )
            for i, name in enumerate(SUBSTRATES)
        }

        # Head B: Utility gate / reranker (concatenates rotated hidden h + raw scalar features
        # via a direct residual skip so crisp calibration features like cosine & overlap stay linear)
        self.head_b_utility = OWMLinearHead(
            self.hidden_dim + 20,
            1,
            alpha=owm_alpha,
            beta=owm_beta,
            forget_lambda=forget_lambda,
            seed=seed + 20,
        )

        # Head C: Write-time surprise & utility prior + online cosine prototypes
        self.head_c_write = OWMLinearHead(
            self.bow_dim + 4,
            1,
            alpha=owm_alpha,
            beta=owm_beta,
            forget_lambda=forget_lambda,
            seed=seed + 30,
        )
        self.prototypes: list[np.ndarray] = []
        self.prototype_counts: list[int] = []
        self.max_prototypes = 128

    def _utility_input(
        self,
        x_feat: np.ndarray,
        ctx_vec: np.ndarray,
        *,
        wss_scale: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        x2 = np.asarray(x_feat, dtype=np.float32)
        c2 = np.asarray(ctx_vec, dtype=np.float32)
        if x2.ndim == 1:
            x2 = x2[None, :]
        if c2.ndim == 1:
            c2 = c2[None, :]
        h = self.cand_cdp.forward(x2, c2, wss_scale=wss_scale, rng=rng)
        return np.concatenate([h, x2[:, :20]], axis=1).astype(np.float32)

    def score_candidates_batch(
        self,
        x_feat: np.ndarray,
        ctx_vec: np.ndarray,
        *,
        wss_scale: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Predict p_useful in (0, 1) for a batch of candidate feature vectors."""
        u_in = self._utility_input(x_feat, ctx_vec, wss_scale=wss_scale, rng=rng)
        return self.head_b_utility.predict_proba(u_in).reshape(-1)

    def fit_utility_batch(
        self,
        x_feat: np.ndarray,
        ctx_vec: np.ndarray,
        y: np.ndarray,
        *,
        lr: float = 0.05,
        epochs: int = 8,
        batch_size: int = 64,
        use_owm: bool = True,
        consolidate_after: bool = True,
        seed: int = 0,
    ) -> list[OWMUpdateStats]:
        """Train Head B on a batch of labeled candidates (shadow or citation labels)."""
        u_in = self._utility_input(x_feat, ctx_vec)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        rng = np.random.default_rng(seed)
        history: list[OWMUpdateStats] = []
        n = len(u_in)
        for _ in range(epochs):
            idx = rng.permutation(n)
            for i in range(0, n, batch_size):
                sl = idx[i : i + batch_size]
                st = self.head_b_utility.step(
                    u_in[sl], y_arr[sl], lr=lr, loss_type="bce", use_owm=use_owm
                )
                history.append(st)
        if use_owm and consolidate_after and n > 0:
            self.head_b_utility.consolidate_task_subspace(u_in, batch_size=min(4, batch_size))
        return history

    def _query_input(self, prompt: str, regime: str, client: str, workspace: str = "") -> tuple[np.ndarray, np.ndarray]:
        q_bow = _hashed_bow(prompt, self.bow_dim)
        p_len = math.log1p(len(prompt or "")) / 8.0
        has_q = 1.0 if "?" in (prompt or "") else 0.0
        has_code = 1.0 if any(k in (prompt or "") for k in ("/", ".py", "pytest", "--", "`")) else 0.0
        is_multi = 1.0 if any(k in (prompt or "").lower() for k in ("compare", "history", "change", "replace", "supersede", "why")) else 0.0
        qx = np.concatenate([q_bow, np.array([p_len, has_q, has_code, is_multi], dtype=np.float32)])[None, :]
        ctx = build_context_vector(client=client, regime=regime, workspace=workspace, ctx_dim=self.ctx_dim)[None, :]
        # Scale RMSNorm output by 1/sqrt(hidden_dim // 2) so ||qh|| ~ 1.0 and single online
        # OWM updates do not collapse the projector along the observed query direction.
        qh = (self.query_cdp.forward(qx, ctx) / math.sqrt(max(1, self.hidden_dim // 2))).astype(np.float32)
        return qh, ctx

    def route_query(
        self,
        prompt: str,
        *,
        client: str = "unknown",
        workspace: str = "",
        regime: str | None = None,
        threshold: float = 0.45,
        max_substrates: int = 2,
    ) -> RouteDecision:
        """Head A: predict per-substrate binary probabilities + regime-capped k."""
        t0 = time.perf_counter()
        reg = regime or classify_regime(prompt)
        k_cap = REGIME_K_CAP.get(reg, 3)
        qh, _ = self._query_input(prompt, reg, client, workspace)

        # Observable regime priors (arXiv:2608.15008) blended smoothly before OWM updates accrue
        prior_bias: dict[str, float] = {
            "S1_bm25": 0.35 if reg == "code_edit" else 0.0,
            "S2_fused_hybrid": 0.40 if reg in ("factual_qa", "planning") else 0.15,
            "S3_graph_expanded": 0.25 if reg in ("factual_qa", "planning") else -0.35,
            "S4_distilled_top1": 0.45 if reg == "sequential_ops" else -0.10,
        }
        probs: dict[str, float] = {}
        for name, head in self.head_a_routers.items():
            raw_logit = float(head.logits(qh).item())
            # Decay prior smoothly as real OWM updates accumulate on this head
            prior_w = 1.0 / (1.0 + 0.1 * head.updates)
            z = raw_logit + prior_w * prior_bias[name]
            probs[name] = round(float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))), 4)

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        selected = [name for name, p in ranked if p >= threshold][:max_substrates]
        if not selected:
            selected = [ranked[0][0]]
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RouteDecision(
            regime=reg,
            k_cap=k_cap,
            substrate_probs=probs,
            selected_substrates=selected,
            latency_ms=dt_ms,
        )

    def update_substrate_outcome(
        self,
        prompt: str,
        substrate: str,
        success: float,
        *,
        client: str = "unknown",
        workspace: str = "",
        regime: str | None = None,
        lr: float = 0.08,
        consolidate_projector: bool = True,
        projector_alpha: float | None = None,
    ) -> OWMUpdateStats:
        """Online OWM binary outcome update for one substrate (arXiv:2608.15008 Table 12).

        Uses a conservative per-sample `projector_alpha` (default `max(owm_alpha, 10.0)`)
        so a single online observation cannot freeze that query direction against future
        contrary labels while still accumulating subspace protection over repeated tasks.
        """
        if substrate not in self.head_a_routers:
            raise ValueError(f"Unknown substrate: {substrate}")
        reg = regime or classify_regime(prompt)
        qh, _ = self._query_input(prompt, reg, client, workspace)
        head = self.head_a_routers[substrate]
        stats = head.step(
            qh,
            np.array([[float(success)]], dtype=np.float32),
            lr=lr,
            loss_type="bce",
            use_owm=True,
            consolidate_projector=False,
        )
        if consolidate_projector:
            eff_alpha = float(projector_alpha) if projector_alpha is not None else max(self.owm_alpha, 20.0)
            head.update_projector(qh, alpha=eff_alpha)
        return stats

    def evaluate_write_surprise(
        self,
        text: str,
        *,
        nearest_neighbor_sim: float | None = None,
        update_prototypes: bool = True,
        vigilance: float = 0.85,
    ) -> dict[str, Any]:
        """Head C: online write-time novelty & prototype gate (replaces unwired surprise_memory/FuzzyART)."""
        vec = _hashed_bow(text, self.bow_dim)
        proto_sim = 0.0
        best_idx = -1
        for idx, proto in enumerate(self.prototypes):
            sim = float(np.dot(vec, proto))
            if sim > proto_sim:
                proto_sim = sim
                best_idx = idx
        nn_sim = proto_sim if nearest_neighbor_sim is None else float(nearest_neighbor_sim)
        novelty = max(0.0, min(1.0, 1.0 - max(proto_sim, nn_sim)))
        feats = np.concatenate(
            [vec, np.array([novelty, proto_sim, nn_sim, math.log1p(len(text)) / 8.0], dtype=np.float32)]
        )[None, :]
        prior_prob = float(self.head_c_write.predict_proba(feats).item())
        combined = round(0.65 * novelty + 0.35 * prior_prob, 4)

        action = "store" if combined >= 0.35 else ("merge" if max(proto_sim, nn_sim) >= vigilance else "skip")
        if update_prototypes and float(np.linalg.norm(vec)) > 1e-6:
            if best_idx >= 0 and proto_sim >= vigilance:
                n = self.prototype_counts[best_idx]
                merged = (self.prototypes[best_idx] * n + vec) / (n + 1)
                mnorm = float(np.linalg.norm(merged))
                if mnorm > 1e-8:
                    self.prototypes[best_idx] = (merged / mnorm).astype(np.float32)
                self.prototype_counts[best_idx] = n + 1
            elif len(self.prototypes) < self.max_prototypes:
                self.prototypes.append(vec.copy())
                self.prototype_counts.append(1)

        return {
            "action": action,
            "surprise_score": combined,
            "novelty": round(novelty, 4),
            "prototype_sim": round(proto_sim, 4),
            "prior_utility": round(prior_prob, 4),
            "prototypes_tracked": len(self.prototypes),
        }

    def health_telemetry(self) -> dict[str, Any]:
        """Capacity & parameter telemetry (exposes OWM spare rank_tot per head)."""
        router_ranks = {k: round(h.spare_rank_ratio(), 4) for k, h in self.head_a_routers.items()}
        router_updates = {k: h.updates for k, h in self.head_a_routers.items()}
        param_count = (
            self.cand_cdp.w_in.size
            + self.cand_cdp.w_ctx.size
            + self.cand_cdp.norm.gain.size
            + self.query_cdp.w_in.size
            + self.query_cdp.w_ctx.size
            + self.query_cdp.norm.gain.size
            + self.head_b_utility.w.size
            + self.head_c_write.w.size
            + sum(h.w.size for h in self.head_a_routers.values())
        )
        return {
            "param_count": int(param_count),
            "head_b_spare_rank_tot": round(self.head_b_utility.spare_rank_ratio(), 4),
            "head_b_updates": self.head_b_utility.updates,
            "head_a_spare_rank_tot": router_ranks,
            "head_a_updates": router_updates,
            "head_c_spare_rank_tot": round(self.head_c_write.spare_rank_ratio(), 4),
            "head_c_prototypes": len(self.prototypes),
        }

    def save(self, directory: Path, *, extra_meta: dict[str, Any] | None = None) -> Path:
        """Atomically persist weights, projectors, and metadata as ONE single .npz generation."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "format_version": 2,
            "bow_dim": self.bow_dim,
            "ctx_dim": self.ctx_dim,
            "hidden_dim": self.hidden_dim,
            "owm_alpha": self.owm_alpha,
            "owm_beta": self.owm_beta,
            "forget_lambda": self.forget_lambda,
            "utility_threshold": self.utility_threshold,
            "telemetry": self.health_telemetry(),
        }
        if extra_meta is not None:
            meta["extra_meta"] = extra_meta
        arrays: dict[str, np.ndarray] = {
            "__meta_json__": np.frombuffer(json.dumps(meta, allow_nan=False).encode("utf-8"), dtype=np.uint8)
        }
        for k, v in self.cand_cdp.state_dict().items():
            arrays[f"cand_cdp__{k}"] = v
        for k, v in self.query_cdp.state_dict().items():
            arrays[f"query_cdp__{k}"] = v
        for k, v in self.head_b_utility.state_dict().items():
            arrays[f"head_b__{k}"] = v
        for k, v in self.head_c_write.state_dict().items():
            arrays[f"head_c__{k}"] = v
        for sub, head in self.head_a_routers.items():
            for k, v in head.state_dict().items():
                arrays[f"head_a_{sub}__{k}"] = v
        if self.prototypes:
            arrays["prototypes"] = np.stack(self.prototypes, axis=0)
            arrays["prototype_counts"] = np.array(self.prototype_counts, dtype=np.int64)

        npz_path = directory / "controller_checkpoint.npz"
        fd_npz, tmp_npz_str = tempfile.mkstemp(
            dir=directory, prefix="controller_checkpoint.", suffix=".tmp.npz"
        )
        tmp_npz = Path(tmp_npz_str)
        try:
            os.fchmod(fd_npz, 0o600)
            with os.fdopen(fd_npz, "wb") as fh:
                np.savez_compressed(fh, **arrays)
                fh.flush()
            os.replace(tmp_npz, npz_path)
        except BaseException:
            tmp_npz.unlink(missing_ok=True)
            raise

        # Informational human-readable summary sidecar (load() reads only the atomic .npz)
        meta_path = directory / "controller_meta.json"
        fd_meta, tmp_meta_str = tempfile.mkstemp(
            dir=directory, prefix="controller_meta.", suffix=".tmp.json"
        )
        tmp_meta = Path(tmp_meta_str)
        try:
            os.fchmod(fd_meta, 0o600)
            with os.fdopen(fd_meta, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(meta, indent=2, allow_nan=False))
                fh.flush()
            os.replace(tmp_meta, meta_path)
        except BaseException:
            tmp_meta.unlink(missing_ok=True)
            raise
        return npz_path

    @classmethod
    def load_with_meta(cls, directory: Path) -> tuple["NeuralMemoryController", dict[str, Any]]:
        directory = Path(directory)
        ckpt_path = directory / "controller_checkpoint.npz"
        with np.load(ckpt_path, allow_pickle=False) as data:
            meta = json.loads(bytes(data["__meta_json__"].tolist()).decode("utf-8"))
            ctrl = cls(
                bow_dim=meta["bow_dim"],
                ctx_dim=meta["ctx_dim"],
                hidden_dim=meta["hidden_dim"],
                owm_alpha=meta.get("owm_alpha", 1.0),
                owm_beta=meta.get("owm_beta", 1.0),
                forget_lambda=meta.get("forget_lambda", 1.0),
                utility_threshold=meta.get("utility_threshold", 0.50),
            )
            ctrl.cand_cdp.load_state_dict({k: data[f"cand_cdp__{k}"] for k in ("w_in", "w_ctx", "norm_gain")})
            ctrl.query_cdp.load_state_dict({k: data[f"query_cdp__{k}"] for k in ("w_in", "w_ctx", "norm_gain")})
            head_keys = ("w", "p", "meta", "hparams")
            ctrl.head_b_utility.load_state_dict({k: data[f"head_b__{k}"] for k in head_keys if f"head_b__{k}" in data})
            ctrl.head_c_write.load_state_dict({k: data[f"head_c__{k}"] for k in head_keys if f"head_c__{k}" in data})
            for sub, head in ctrl.head_a_routers.items():
                head.load_state_dict({k: data[f"head_a_{sub}__{k}"] for k in head_keys if f"head_a_{sub}__{k}" in data})
            if "prototypes" in data:
                ctrl.prototypes = [row.copy() for row in data["prototypes"]]
                ctrl.prototype_counts = [int(c) for c in data["prototype_counts"]]
        return ctrl, meta

    @classmethod
    def load(cls, directory: Path) -> "NeuralMemoryController":
        ctrl, _ = cls.load_with_meta(directory)
        return ctrl
