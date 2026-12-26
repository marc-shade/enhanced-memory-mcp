#!/usr/bin/env python3
"""Hydra-managed benchmark for Layer 1 OWM+CDP NeuralMemoryController.

Evaluates on real logged shadow prompts (~/.local/state/decider/recall_shadow.jsonl)
with autotrust-jev:9b-mxfp8 labels:
  1. 5-fold prompt-grouped CV: Head B (OWM+CDP) vs static cosine baseline (AUROC, PR-AUC,
     noise rejection at p_useful < 0.30, CPU latency ms/prompt).
  2. Mandatory shuffled-label negative control (must collapse to AUROC ~0.50).
  3. Sequential continual-learning benchmark across 3 real client slices (claude -> codex
     -> unknown): OWM vs plain SGD forgetting delta + monotonic spare rank_tot telemetry.
  4. CDP context-rotation check + Norm-Layer WSS reproducibility check.

Run with miniconda python (has hydra-core 1.3.4):
  /opt/homebrew/Caskroom/miniconda/base/bin/python neural_controller/bench_hydra.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_controller.controller import (  # noqa: E402
    NeuralMemoryController,
    build_context_vector,
    classify_regime,
    extract_candidate_features,
)


def load_shadow_dataset(
    path: Path,
    *,
    bow_dim: int,
    ctx_dim: int,
    useful_threshold: float,
    max_rows: int,
    model_filter: str | None = None,
) -> dict[str, Any]:
    """Load real (prompt, candidate) pairs from recall_shadow.jsonl, optionally filtered by labeler."""
    x_list, c_list, y_bin, y_raw, cosines, incumbents, groups, clients, entities = (
        [], [], [], [], [], [], [], [], []
    )
    models_seen: dict[str, int] = {}
    prompts_seen = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("status") != "ok":
                continue
            cands = d.get("candidates") or []
            if not cands:
                continue
            model_name = str(d.get("model") or "unknown")
            models_seen[model_name] = models_seen.get(model_name, 0) + 1
            if prompts_seen >= max_rows:
                continue
            if model_filter and model_name != model_filter:
                continue
            prompt = str(d.get("prompt") or "")
            client = str(d.get("client") or "unknown")
            psha = str(d.get("prompt_sha") or f"p{prompts_seen}")
            regime = classify_regime(prompt)
            ctx = build_context_vector(client=client, regime=regime, ctx_dim=ctx_dim)
            added_any = False
            for cand in cands:
                p_u = cand.get("p_useful")
                cos = cand.get("cosine")
                if p_u is None or cos is None:
                    continue
                x_list.append(extract_candidate_features(prompt, cand, bow_dim=bow_dim))
                c_list.append(ctx)
                y_raw.append(float(p_u))
                y_bin.append(1.0 if float(p_u) >= useful_threshold else 0.0)
                cosines.append(float(cos))
                incumbents.append(1 if cand.get("incumbent") else 0)
                groups.append(psha)
                clients.append(client)
                entities.append(str(cand.get("name") or ""))
                added_any = True
            if added_any:
                prompts_seen += 1

    feat_dim = 20 + 3 * bow_dim
    return {
        "X": np.stack(x_list, axis=0) if x_list else np.empty((0, feat_dim), dtype=np.float32),
        "C": np.stack(c_list, axis=0) if c_list else np.empty((0, ctx_dim), dtype=np.float32),
        "y_bin": np.array(y_bin, dtype=np.float32),
        "y_raw": np.array(y_raw, dtype=np.float32),
        "cosine": np.array(cosines, dtype=np.float32),
        "incumbent": np.array(incumbents, dtype=np.int32),
        "groups": np.array(groups),
        "clients": np.array(clients),
        "entities": np.array(entities),
        "prompts": prompts_seen,
        "models_seen": models_seen,
        "model_filter": model_filter,
    }


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _nan_stat(vals: list[float], fn) -> float | None:
    finite = [float(v) for v in vals if np.isfinite(v)]
    if not finite:
        return None
    return round(float(fn(finite)), 4)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    ds = load_shadow_dataset(
        Path(cfg.data.shadow_jsonl),
        bow_dim=cfg.model.bow_dim,
        ctx_dim=cfg.model.ctx_dim,
        useful_threshold=cfg.data.useful_threshold,
        max_rows=cfg.data.max_rows,
        model_filter=cfg.data.get("model_filter") or None,
    )
    X, C, y_bin, y_raw, cos = ds["X"], ds["C"], ds["y_bin"], ds["y_raw"], ds["cosine"]
    inc, groups, clients, entities = ds["incumbent"], ds["groups"], ds["clients"], ds["entities"]

    slice_names = ["claude", "codex", "unknown"]
    if len(X) == 0:
        summary = {
            "hydra_run_dir": str(out_dir),
            "empty_dataset": True,
            "dataset": {
                "model_filter": ds["model_filter"],
                "all_models_seen_in_log": ds["models_seen"],
                "prompts_with_candidates": 0,
                "total_candidates": 0,
                "positive_rate": None,
                "clients_counts": {sn: 0 for sn in slice_names},
                "sequential_split_prompt_overlap": 0,
            },
        }
        payload_txt = json.dumps(summary, indent=2, allow_nan=False)
        (out_dir / "summary.json").write_text(payload_txt, encoding="utf-8")
        print(payload_txt)
        return

    # 1. Prompt-grouped CV: OWM+CDP Head B vs raw cosine baseline
    oof_preds = np.zeros_like(y_bin)
    fold_aucs, cos_aucs, fold_aps, cos_aps = [], [], [], []
    n_unique_groups = len(np.unique(groups))
    if n_unique_groups >= 2:
        gkf = GroupKFold(n_splits=min(cfg.eval.n_folds, n_unique_groups))
        for fold_idx, (tr, va) in enumerate(gkf.split(X, y_bin, groups)):
            ctrl = NeuralMemoryController(
                bow_dim=cfg.model.bow_dim,
                ctx_dim=cfg.model.ctx_dim,
                hidden_dim=cfg.model.hidden_dim,
                owm_alpha=cfg.model.owm_alpha,
                owm_beta=cfg.model.owm_beta,
                forget_lambda=cfg.model.forget_lambda,
                seed=cfg.model.seed + fold_idx,
            )
            ctrl.fit_utility_batch(
                X[tr], C[tr], y_bin[tr],
                lr=cfg.model.lr,
                epochs=cfg.model.epochs,
                batch_size=cfg.model.batch_size,
                use_owm=True,
                consolidate_after=True,
                seed=cfg.model.seed + fold_idx,
            )
            preds = ctrl.score_candidates_batch(X[va], C[va])
            oof_preds[va] = preds
            fold_aucs.append(_safe_auc(y_bin[va], preds))
            cos_aucs.append(_safe_auc(y_bin[va], cos[va]))
            fold_aps.append(_safe_ap(y_bin[va], preds))
            cos_aps.append(_safe_ap(y_bin[va], cos[va]))

    # Measure incumbent noise reduction at matched 80% useful-recall operating point
    inc_mask = inc == 1
    inc_noise_mask = inc_mask & (y_raw < cfg.data.noise_threshold)
    inc_useful_mask = inc_mask & (y_raw >= cfg.data.useful_threshold)
    inc_useful_scores = oof_preds[inc_useful_mask]
    thr_r80 = float(np.quantile(inc_useful_scores, 0.20)) if len(inc_useful_scores) else 0.20
    inc_noise_rejected_r80 = int(np.sum(inc_noise_mask & (oof_preds < thr_r80)))
    inc_noise_total = int(np.sum(inc_noise_mask))
    inc_useful_kept_r80 = int(np.sum(inc_useful_mask & (oof_preds >= thr_r80)))
    inc_useful_total = int(np.sum(inc_useful_mask))

    # 1b. Entity-grouped CV (strictly UNSEEN memory entities — rules out entity-ID memorization!)
    ent_aucs = []
    n_unique_entities = len(np.unique(entities))
    if n_unique_entities >= 2:
        gkf_e = GroupKFold(n_splits=min(cfg.eval.n_folds, n_unique_entities))
        for fold_idx, (tr, va) in enumerate(gkf_e.split(X, y_bin, entities)):
            ctrl_e = NeuralMemoryController(
                bow_dim=cfg.model.bow_dim,
                ctx_dim=cfg.model.ctx_dim,
                hidden_dim=cfg.model.hidden_dim,
                owm_alpha=cfg.model.owm_alpha,
                owm_beta=cfg.model.owm_beta,
                forget_lambda=cfg.model.forget_lambda,
                seed=cfg.model.seed + 50 + fold_idx,
            )
            ctrl_e.fit_utility_batch(
                X[tr], C[tr], y_bin[tr],
                lr=cfg.model.lr,
                epochs=cfg.model.epochs,
                batch_size=cfg.model.batch_size,
                use_owm=True,
                consolidate_after=False,
                seed=cfg.model.seed + fold_idx,
            )
            ent_aucs.append(_safe_auc(y_bin[va], ctrl_e.score_candidates_batch(X[va], C[va])))

    # 2. Mandatory shuffled-label negative control (must collapse to ~0.50)
    shuf_aucs = []
    if n_unique_groups >= 2:
        rng_shuf = np.random.default_rng(cfg.model.seed + 999)
        y_shuf = rng_shuf.permutation(y_bin)
        gkf_s = GroupKFold(n_splits=min(cfg.eval.n_folds, n_unique_groups))
        for fold_idx, (tr, va) in enumerate(gkf_s.split(X, y_shuf, groups)):
            ctrl_s = NeuralMemoryController(
                bow_dim=cfg.model.bow_dim,
                ctx_dim=cfg.model.ctx_dim,
                hidden_dim=cfg.model.hidden_dim,
                owm_alpha=cfg.model.owm_alpha,
                owm_beta=cfg.model.owm_beta,
                forget_lambda=cfg.model.forget_lambda,
                seed=cfg.model.seed + 100 + fold_idx,
            )
            ctrl_s.fit_utility_batch(
                X[tr], C[tr], y_shuf[tr],
                lr=cfg.model.lr,
                epochs=cfg.model.epochs,
                batch_size=cfg.model.batch_size,
                use_owm=True,
                consolidate_after=False,
                seed=cfg.model.seed + fold_idx,
            )
            shuf_aucs.append(_safe_auc(y_shuf[va], ctrl_s.score_candidates_batch(X[va], C[va])))

    # 3. Sequential continual-learning benchmark across real client slices.
    # Assign EVERY unique prompt_sha to a single global partition (80/20 temporal by first
    # appearance within each prompt's primary client, with global disjointness enforced)
    # so NO prompt can appear in train of one client and validation of another!
    global_prompt_split: dict[str, str] = {}
    for sn in slice_names:
        idx = np.where(clients == sn)[0]
        unassigned: list[str] = []
        seen_local: set[str] = set()
        for i in idx:
            g = str(groups[i])
            if g not in global_prompt_split and g not in seen_local:
                seen_local.add(g)
                unassigned.append(g)
        if not unassigned:
            continue
        cut_p = max(1, int(0.8 * len(unassigned)))
        for g in unassigned[:cut_p]:
            global_prompt_split[g] = "train"
        for g in unassigned[cut_p:]:
            global_prompt_split[g] = "val"

    slices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_tr_prompts: set[str] = set()
    all_va_prompts: set[str] = set()
    for sn in slice_names:
        idx = np.where(clients == sn)[0]
        if len(idx) < 40:
            continue
        tr_i = np.array([i for i in idx if global_prompt_split.get(str(groups[i])) == "train"], dtype=np.int64)
        va_i = np.array([i for i in idx if global_prompt_split.get(str(groups[i])) == "val"], dtype=np.int64)
        if len(tr_i) >= 20 and len(va_i) >= 10:
            slices[sn] = (tr_i, va_i)
            all_tr_prompts.update(str(groups[i]) for i in tr_i)
            all_va_prompts.update(str(groups[i]) for i in va_i)
    prompt_leak_count = len(all_tr_prompts & all_va_prompts)

    seq_results: dict[str, Any] = {}
    for mode_name, use_owm in (("owm", True), ("sgd", False)):
        ctrl_m = NeuralMemoryController(
            bow_dim=cfg.model.bow_dim,
            ctx_dim=cfg.model.ctx_dim,
            hidden_dim=cfg.model.hidden_dim,
            owm_alpha=cfg.model.owm_alpha,
            owm_beta=cfg.model.owm_beta,
            forget_lambda=cfg.model.forget_lambda,
            seed=cfg.model.seed,
        )
        stage_matrix: dict[str, dict[str, float | None]] = {}
        rank_trace: list[float] = [round(ctrl_m.head_b_utility.spare_rank_ratio(), 4)]
        for sn, (tr_i, _) in slices.items():
            ctrl_m.fit_utility_batch(
                X[tr_i], C[tr_i], y_bin[tr_i],
                lr=cfg.model.lr,
                epochs=cfg.model.epochs,
                batch_size=cfg.model.batch_size,
                use_owm=use_owm,
                consolidate_after=use_owm,
                seed=cfg.model.seed,
            )
            rank_trace.append(round(ctrl_m.head_b_utility.spare_rank_ratio(), 4))
            stage_matrix[f"after_{sn}"] = {
                ev_sn: _nan_stat([_safe_auc(y_bin[va_i], ctrl_m.score_candidates_batch(X[va_i], C[va_i]))], np.mean)
                for ev_sn, (_, va_i) in slices.items()
            }
        # Forgetting on earlier slices: after_own - after_all (only when both are finite)
        forgetting: dict[str, float] = {}
        keys = list(stage_matrix.keys())
        if keys:
            final_k = keys[-1]
            for sn in list(slices.keys())[:-1]:
                after_own = stage_matrix[f"after_{sn}"][sn]
                after_all = stage_matrix[final_k][sn]
                if after_own is not None and after_all is not None:
                    forgetting[sn] = round(after_own - after_all, 4)
        seq_results[mode_name] = {
            "stage_auroc": stage_matrix,
            "forgetting_delta": forgetting,
            "mean_forgetting": _nan_stat(list(forgetting.values()), np.mean),
            "spare_rank_trace": rank_trace,
        }

    # 4. Latency + CDP context rotation + Norm-Layer WSS check on full-fitted model
    full_ctrl = NeuralMemoryController(
        bow_dim=cfg.model.bow_dim,
        ctx_dim=cfg.model.ctx_dim,
        hidden_dim=cfg.model.hidden_dim,
        owm_alpha=cfg.model.owm_alpha,
        owm_beta=cfg.model.owm_beta,
        forget_lambda=cfg.model.forget_lambda,
        seed=cfg.model.seed,
    )
    full_ctrl.fit_utility_batch(
        X, C, y_bin, lr=cfg.model.lr, epochs=cfg.model.epochs, batch_size=cfg.model.batch_size, use_owm=True
    )
    sample_x = X[:5]
    sample_c = C[:5]
    lat_ms = []
    for _ in range(cfg.eval.latency_repeats):
        t0 = time.perf_counter()
        _ = full_ctrl.score_candidates_batch(sample_x, sample_c)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_ms.sort()

    # CDP separation: same candidate features X[:n_sample], swapped context
    n_sample = min(50, len(X))
    c_a = np.repeat(build_context_vector(client="claude", regime="code_edit", ctx_dim=cfg.model.ctx_dim)[None, :], n_sample, axis=0)
    c_b = np.repeat(build_context_vector(client="codex", regime="factual_qa", ctx_dim=cfg.model.ctx_dim)[None, :], n_sample, axis=0)
    p_a = full_ctrl.score_candidates_batch(X[:n_sample], c_a)
    p_b = full_ctrl.score_candidates_batch(X[:n_sample], c_b)
    cdp_mean_abs_shift = round(float(np.mean(np.abs(p_a - p_b))), 4)

    # Norm-Layer WSS check
    p_det = full_ctrl.score_candidates_batch(X[:n_sample], C[:n_sample], wss_scale=0.0)
    p_wss = full_ctrl.score_candidates_batch(
        X[:n_sample], C[:n_sample], wss_scale=cfg.eval.wss_scale, rng=np.random.default_rng(123)
    )
    wss_mean_abs_shift = round(float(np.mean(np.abs(p_det - p_wss))), 4)

    # Save checkpoint into run output dir to verify atomic single-file roundtrip
    ckpt_dir = out_dir / "checkpoint"
    ckpt_path = full_ctrl.save(ckpt_dir)
    reloaded = NeuralMemoryController.load(ckpt_dir)
    roundtrip_err = float(np.max(np.abs(p_det - reloaded.score_candidates_batch(X[:n_sample], C[:n_sample]))))

    owm_auc_m = _nan_stat(fold_aucs, np.mean)
    cos_auc_m = _nan_stat(cos_aucs, np.mean)
    shuf_auc_m = _nan_stat(shuf_aucs, np.mean)
    summary = {
        "hydra_run_dir": str(out_dir),
        "dataset": {
            "model_filter": ds["model_filter"],
            "all_models_seen_in_log": ds["models_seen"],
            "prompts_with_candidates": ds["prompts"],
            "total_candidates": int(len(X)),
            "positive_rate": round(float(np.mean(y_bin)), 4),
            "clients_counts": {sn: int(np.sum(clients == sn)) for sn in slice_names},
            "sequential_split_prompt_overlap": prompt_leak_count,
        },
        "cv_5fold_prompt_grouped": {
            "owm_cdp_auroc_mean": owm_auc_m,
            "owm_cdp_auroc_std": _nan_stat(fold_aucs, np.std),
            "cosine_auroc_mean": cos_auc_m,
            "auroc_lift_over_cosine": round(owm_auc_m - cos_auc_m, 4) if (owm_auc_m is not None and cos_auc_m is not None) else None,
            "owm_cdp_prauc_mean": _nan_stat(fold_aps, np.mean),
            "cosine_prauc_mean": _nan_stat(cos_aps, np.mean),
            "calibrated_threshold_for_80pct_useful_recall": round(thr_r80, 4),
            "incumbent_noise_lt_0_30_rejected_at_r80": f"{inc_noise_rejected_r80}/{inc_noise_total} ({100*inc_noise_rejected_r80/max(1,inc_noise_total):.1f}%)",
            "incumbent_useful_ge_0_50_kept_at_r80": f"{inc_useful_kept_r80}/{inc_useful_total} ({100*inc_useful_kept_r80/max(1,inc_useful_total):.1f}%)",
        },
        "cv_5fold_unseen_entities": {
            "owm_cdp_auroc_mean": _nan_stat(ent_aucs, np.mean),
            "owm_cdp_auroc_std": _nan_stat(ent_aucs, np.std),
        },
        "shuffled_label_control": {
            "auroc_mean": shuf_auc_m,
            "passed_near_chance": (abs(shuf_auc_m - 0.50) < 0.05) if shuf_auc_m is not None else None,
        },
        "sequential_continual_learning": seq_results,
        "runtime_and_geometry": {
            "latency_5_cands_p50_ms": round(lat_ms[len(lat_ms) // 2], 4),
            "latency_5_cands_p95_ms": round(lat_ms[int(len(lat_ms) * 0.95)], 4),
            "cdp_context_mean_abs_shift": cdp_mean_abs_shift,
            "norm_layer_wss_mean_abs_shift": wss_mean_abs_shift,
            "checkpoint_bytes": ckpt_path.stat().st_size,
            "checkpoint_roundtrip_max_err": roundtrip_err,
            "telemetry": full_ctrl.health_telemetry(),
        },
    }
    payload_txt = json.dumps(summary, indent=2, allow_nan=False)
    (out_dir / "summary.json").write_text(payload_txt, encoding="utf-8")
    print(payload_txt)


if __name__ == "__main__":
    main()
