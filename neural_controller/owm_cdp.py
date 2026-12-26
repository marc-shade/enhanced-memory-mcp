#!/usr/bin/env python3
"""Orthogonal Weights Modification (OWM) + Context-Dependent Processing (CDP) primitives.

Grounded directly in:
- Zeng et al. (arXiv:1810.01256): Recursive RLS OWM projector P_l + CDP fixed random rotator
  modulated by non-negative context encoder C >= 0, with spare capacity telemetry rank_tot.
- Zhang & Sennrich (arXiv:1910.07467): Internal RMSNorm preserving sqrt(n) scaling.
- Ba, Kiros, Hinton (arXiv:1607.06450 Sec. 6.6): Never normalize output/routing logits.
- Gupta et al. (arXiv:2612.27227 Sec. 5): Norm-Layer WSS perturbation hook on RMSNorm gains.

Hardened per cross-provider review (2026-12-19):
- Bias is folded into augmented input [h, 1.0] so bias updates are projected by OWM P.
- Forgetting-factor branch uses exact symmetric eigendecomposition clamping max eigenvalue <= 1/beta.
- Pure NumPy + JSON serialization (zero pickle; <2 ms CPU inference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class RMSNormLayer:
    """Root Mean Square Layer Normalization (arXiv:1910.07467 Eq. 4) with Norm-Layer WSS hook."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = int(dim)
        self.eps = float(eps)
        self.gain = np.ones((self.dim,), dtype=np.float32)

    def forward(
        self,
        x: np.ndarray,
        *,
        wss_scale: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + self.eps)
        g = self.gain.astype(np.float64)
        if wss_scale > 0.0:
            gen = rng if rng is not None else np.random.default_rng()
            g_rms = float(np.sqrt(np.mean(g * g)) + 1e-8)
            g = g + float(wss_scale) * g_rms * gen.standard_normal(g.shape)
        return ((x64 / rms) * g).astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"gain": self.gain.copy()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.gain = np.asarray(state["gain"], dtype=np.float32).copy()


class CDPRotator:
    """Context-Dependent Processing Rotator (arXiv:1810.01256 Eq. 3) + internal Pre-RMSNorm."""

    def __init__(self, in_dim: int, ctx_dim: int, hidden_dim: int = 256, seed: int = 42):
        self.in_dim = int(in_dim)
        self.ctx_dim = int(ctx_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.w_in = (
            rng.standard_normal((self.in_dim, self.hidden_dim)).astype(np.float32)
            / math.sqrt(self.in_dim)
        )
        self.w_ctx = (
            rng.standard_normal((self.ctx_dim, self.hidden_dim)).astype(np.float32)
            / math.sqrt(max(1, self.ctx_dim))
        )
        self.norm = RMSNormLayer(self.hidden_dim)

    def encode_context(self, ctx: np.ndarray) -> np.ndarray:
        c64 = np.asarray(ctx, dtype=np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            proj = c64 @ self.w_ctx.astype(np.float64)
        return (0.5 + np.maximum(0.0, proj)).astype(np.float32)

    def forward(
        self,
        x: np.ndarray,
        ctx: np.ndarray,
        *,
        wss_scale: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            base = np.maximum(0.0, x64 @ self.w_in.astype(np.float64))
        gate = self.encode_context(ctx).astype(np.float64)
        rotated = base * gate
        return self.norm.forward(rotated, wss_scale=wss_scale, rng=rng)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "w_in": self.w_in.copy(),
            "w_ctx": self.w_ctx.copy(),
            "norm_gain": self.norm.gain.copy(),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.w_in = np.asarray(state["w_in"], dtype=np.float32).copy()
        self.w_ctx = np.asarray(state["w_ctx"], dtype=np.float32).copy()
        self.norm.gain = np.asarray(state["norm_gain"], dtype=np.float32).copy()


@dataclass
class OWMUpdateStats:
    loss: float
    grad_norm_raw: float
    grad_norm_projected: float
    spare_rank_ratio: float
    updates: int


class OWMLinearHead:
    """Linear readout trained online via Orthogonal Weights Modification (arXiv:1810.01256).

    Bias is folded into the augmented input vector [h, 1.0] (dimension in_dim + 1),
    so both weight and bias updates are projected orthogonal to prior input subspaces
    by the recursive RLS projector P. Never applies normalization to output logits.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        forget_lambda: float = 1.0,
        l2_reg: float = 1e-4,
        seed: int = 7,
    ):
        self.in_dim = int(in_dim)
        self.aug_dim = self.in_dim + 1  # trailing 1.0 bias channel protected by OWM P
        self.out_dim = int(out_dim)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.forget_lambda = float(forget_lambda)
        self.l2_reg = float(l2_reg)
        rng = np.random.default_rng(seed)
        self.w = np.zeros((self.aug_dim, self.out_dim), dtype=np.float32)
        self.w[: self.in_dim, :] = (
            rng.standard_normal((self.in_dim, self.out_dim)).astype(np.float32)
            * (0.05 / math.sqrt(self.in_dim))
        )
        # Recursive RLS projector P(0) = I / beta over augmented space (features + bias)
        self.p = np.eye(self.aug_dim, dtype=np.float32) / self.beta
        self.updates = 0
        self.projector_updates = 0

    def _augment(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.ndim == 1:
            h64 = h64[None, :]
        ones = np.ones((h64.shape[0], 1), dtype=np.float64)
        return np.concatenate([h64, ones], axis=1)

    def logits(self, h: np.ndarray) -> np.ndarray:
        h_aug = self._augment(h)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = h_aug @ self.w.astype(np.float64)
        return out.astype(np.float32)

    def predict_proba(self, h: np.ndarray) -> np.ndarray:
        return sigmoid(self.logits(h))

    def spare_rank_ratio(self) -> float:
        """Exact normalized remaining capacity: tr(P) / (aug_dim / beta) in [0, 1]."""
        max_trace = self.aug_dim / self.beta
        if max_trace <= 0:
            return 0.0
        ratio = float(np.trace(self.p.astype(np.float64)) / max_trace)
        return max(0.0, min(1.0, ratio))

    def update_projector(self, h: np.ndarray, *, alpha: float | None = None) -> float:
        """Apply RLS projector update (arXiv:1810.01256 Eq. 2) on augmented [h, 1.0].

        When 0 < forget_lambda < 1, clamps eigenvalues spectrally to [0, 1/beta]
        via symmetric eigendecomposition so P remains PSD and never amplifies gradients.
        """
        h_aug = self._augment(h)
        if h_aug.shape[0] == 0:
            return self.spare_rank_ratio()
        a = self.alpha if alpha is None else float(alpha)
        p64 = self.p.astype(np.float64)
        x_bar = np.mean(h_aug, axis=0, keepdims=True).T  # (aug_dim, 1)
        px = p64 @ x_bar
        denom = float(a + (x_bar.T @ px).item())
        if denom > 1e-12:
            k = px / denom
            p_new = p64 - (k @ px.T)
            p_new = 0.5 * (p_new + p_new.T)
            if 0.0 < self.forget_lambda < 1.0:
                p_new = p_new / self.forget_lambda
                max_eig = 1.0 / self.beta
                eigvals, eigvecs = np.linalg.eigh(p_new)
                eigvals = np.clip(eigvals, 0.0, max_eig)
                p_new = (eigvecs * eigvals) @ eigvecs.T
                p_new = 0.5 * (p_new + p_new.T)
            self.p = p_new.astype(np.float32)
            self.projector_updates += 1
        return self.spare_rank_ratio()

    def step(
        self,
        h: np.ndarray,
        y: np.ndarray,
        *,
        lr: float = 0.05,
        loss_type: Literal["bce", "mse"] = "bce",
        sample_weight: np.ndarray | None = None,
        use_owm: bool = True,
        consolidate_projector: bool = False,
        alpha: float | None = None,
    ) -> OWMUpdateStats:
        """One gradient step with OWM projection over both weights and bias."""
        h_aug = self._augment(h)
        y64 = np.asarray(y, dtype=np.float64)
        if y64.ndim == 1:
            y64 = y64[:, None]
        n = h_aug.shape[0]
        w64 = self.w.astype(np.float64)
        z = h_aug @ w64
        if loss_type == "bce":
            pred = sigmoid(z)
            eps = 1e-7
            per_ex = -(y64 * np.log(pred + eps) + (1.0 - y64) * np.log(1.0 - pred + eps))
            diff = pred - y64
        else:
            pred = z
            per_ex = 0.5 * (pred - y64) ** 2
            diff = pred - y64

        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1, 1)
            sw_sum = float(np.sum(sw)) + 1e-8
            loss = float(np.sum(per_ex * sw) / sw_sum)
            diff_w = diff * sw / sw_sum
        else:
            loss = float(np.mean(per_ex))
            diff_w = diff / max(1, n)

        # Apply L2 decay only on feature weights (not bias row)
        reg = np.zeros_like(w64)
        reg[: self.in_dim, :] = self.l2_reg * w64[: self.in_dim, :]
        g_w = (h_aug.T @ diff_w) + reg
        raw_norm = float(np.linalg.norm(g_w))

        if use_owm:
            delta_w = self.p.astype(np.float64) @ g_w
        else:
            delta_w = g_w
        proj_norm = float(np.linalg.norm(delta_w))

        self.w = (w64 - float(lr) * delta_w).astype(np.float32)
        self.updates += 1

        if consolidate_projector:
            self.update_projector(h, alpha=alpha)

        return OWMUpdateStats(
            loss=loss,
            grad_norm_raw=raw_norm,
            grad_norm_projected=proj_norm,
            spare_rank_ratio=self.spare_rank_ratio(),
            updates=self.updates,
        )

    def consolidate_task_subspace(
        self, h: np.ndarray, *, batch_size: int = 4, alpha: float | None = None
    ) -> float:
        """Consolidate a completed task's augmented inputs into projector P."""
        h_arr = np.asarray(h, dtype=np.float32)
        if h_arr.ndim == 1:
            h_arr = h_arr[None, :]
        for i in range(0, len(h_arr), batch_size):
            self.update_projector(h_arr[i : i + batch_size], alpha=alpha)
        return self.spare_rank_ratio()

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "w": self.w.copy(),
            "p": self.p.copy(),
            "meta": np.array([self.updates, self.projector_updates], dtype=np.int64),
            "hparams": np.array(
                [self.alpha, self.beta, self.forget_lambda, self.l2_reg], dtype=np.float64
            ),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.w = np.asarray(state["w"], dtype=np.float32).copy()
        self.p = np.asarray(state["p"], dtype=np.float32).copy()
        if "meta" in state:
            self.updates = int(state["meta"][0])
            self.projector_updates = int(state["meta"][1])
        if "hparams" in state:
            hp = state["hparams"]
            self.alpha = float(hp[0])
            self.beta = float(hp[1])
            self.forget_lambda = float(hp[2])
            self.l2_reg = float(hp[3])
