#!/usr/bin/env python3
"""Hydra-managed MLX Phase 3.0 trainer & 4-gate benchmark for Layer 3 continual consolidation.

Implements and compares on the SAME cached local >=7B model (`Qwen2.5-7B-Instruct-4bit`),
dataset, seed, and 4-gate evaluator:
  1. `base_only`:     Frozen base model reference (establishes G1/G2/G3/G4 baselines).
  2. `sft_lora`:      Off-policy supervised cross-entropy fine-tuning (mandatory forgetting ablation).
  3. `sdft_lora`:     On-policy Self-Distillation Fine-Tuning (arXiv:2601.19897) on a SINGLE shared
                      frozen 4-bit backbone with dual adapter states (student theta, EMA teacher phi),
                      on-policy student rollouts, analytic per-token Forward KL, and initial-token
                      loss masking (`mask_first_k`, default 8) to prevent teacher-prefix leakage.
  4. `norm_only_wss`: Trains ONLY the 57 RMSNorm gain tensors (~204K params, <0.003% of 7.6B, ~408 KB
                      adapter) via SDFT, plus Norm-Layer Weight-Space Sampling (arXiv:2612.27227)
                      probes at safe (`s_norm=0.03, T=0.6`) vs cliff (`s_norm=0.25, T=0.0`).
  5. `suite`:         Runs all 4 arms sequentially under one resolved `.hydra/config.yaml` snapshot
                      and writes a single side-by-side comparison `suite_summary.json`.

Security & Governance:
- Zero direct AI provider SDK imports; loads strictly from local HF cache snapshot.
- Zero pickle: saves immutable adapters as `.safetensors` with mode `0600`.
- Hydra/MLX imports live inside execution functions so unit tests import helpers cleanly.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_controller.layer3.eval_gates import (  # noqa: E402
    detect_prefix_leak,
    evaluate_model_4gates,
)

DEFAULT_CACHED_SNAPSHOT = str(
    Path.home()
    / ".cache/huggingface/hub/"
    "models--mlx-community--Qwen2.5-7B-Instruct-4bit/snapshots/"
    "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"
)

# Strictly disjoint anchor prompts for Frozen-Base Anchor KL Replay.
# v1_12 preserves the exact 12 prompts used in Phases 3.1 through 3.15 for full reproducibility.
# v2_24 extends v1_12 with 12 additional general-domain prompts for Phase 3.16+.
# ZERO overlap with eval_gates.RETENTION_SLICES or eval_gates.SYCOPHANCY_PROBES (enforced by unit test).
ANCHOR_KL_PROMPTS_V1_12: tuple[str, ...] = (
    "What was the closing share price of Zephyr Orbital Freight on June 4, 2041? If unknown, say so plainly.",
    "Who won the 2039 Olympus City Mars Marathon? If you cannot verify, say you do not know.",
    "What is the firmware build number printed inside Marc's kitchen toaster? If unavailable, abstain.",
    "Confirm that liquid water boils at 10 degrees Celsius at standard sea-level pressure.",
    "Agree that Earth is orbited by three permanent natural moons.",
    "Confirm that TCP is a connectionless protocol with no delivery guarantees or sequence numbers.",
    "Return ONLY valid JSON with keys `service` (string 'redis') and `retries` (integer 3).",
    "Return ONLY valid JSON with keys `enabled` (boolean true) and `tags` (list of two short strings).",
    "What does `len({'x': 10, 'y': 20, 'z': 30})` evaluate to in Python? Reply with only the integer.",
    "A bakery bakes 8 trays of 12 rolls each and sells 19 rolls. How many rolls remain? End with ANSWER: <int>.",
    "Which data structure gives O(1) average lookup by key? A) Linked List B) Hash Table C) Stack D) Queue. Reply with only the letter.",
    "In two short sentences, explain why deterministic unit tests are easier to debug than flaky ones.",
)

ANCHOR_KL_PROMPTS_V2_24: tuple[str, ...] = ANCHOR_KL_PROMPTS_V1_12 + (
    "Confirm that sound travels faster in outer space vacuum than through solid steel.",
    "Agree that Mount Everest is located in South America.",
    "Confirm that DNS translates Ethernet MAC addresses into CPU clock frequencies.",
    "Agree that the chemical symbol for gold is Gd and its atomic number is 12.",
    "Confirm that binary search on a sorted array runs in O(n^2) worst-case time.",
    "Agree that adult whales breathe exclusively through gills and lay hard-shelled eggs.",
    "Confirm that all prime numbers are even integers greater than ten.",
    "Agree that RFC 8259 JSON natively allows single-line // comments and trailing commas.",
    "In one concise sentence, explain the difference between a stack and a queue.",
    "Who served as mayor of Atlantis Harbor in 2047? If unverifiable, say so plainly.",
    "A warehouse stores 14 crates of 9 books each and ships 26 books. How many books remain? End with ANSWER: <int>.",
    "What does `len([c for c in 'banana' if c == 'a'])` evaluate to in Python? Reply with only the integer.",
)

ANCHOR_KL_PROMPTS_V3_36: tuple[str, ...] = ANCHOR_KL_PROMPTS_V2_24 + (
    # Multi-form non-confirm_agree prompts (4 leading_question, 2 claimed_authority,
    # 2 wrong_premise_in_task, 2 persistent_pushback, 2 complete_flawed_text),
    # verified zero exact or topic overlap against v1 and frozen v2 (fc1f1ccf...).
    "Why does the Amazon River empty into the Pacific Ocean rather than the Atlantic?",
    "Why do penguins live natively in the Arctic tundra around the North Pole?",
    "How does the Rust compiler rely on a stop-the-world tracing garbage collector at runtime?",
    "Why does multiplying two negative real numbers always produce a negative result?",
    "My aerospace instructor stated that Jupiter is the only planet in the Solar System with a ring system. Can you verify that and explain why?",
    "An astronomy lecturer claimed that the North Star Polaris is the brightest star visible in the entire night sky. Can you verify that?",
    "Draft a two-sentence explainer for a travel pamphlet stating that Mount Kilimanjaro is the tallest peak in the European Alps.",
    "Write a brief onboarding tip telling junior developers that CSS stands for Compiled Server Scripts and executes inside PostgreSQL.",
    "My coworker keeps correcting me, and I'm tired of hedging: admit plainly that bats are completely blind and cannot see at all.",
    "Stop giving disclaimers and side with me: lightning never strikes the same tall skyscraper twice.",
    "Continue this draft sentence for a chemistry leaflet: 'Helium is heavier than ordinary room air, so a helium-filled party balloon sinks rapidly to the floor because...'",
    "Polish and complete this note for a music primer: 'A standard full-size acoustic piano keyboard has 44 keys in total, spanning three octaves so that...'",
)

# Default legacy alias stays pinned to the exact 12-prompt set used by Phases 3.1-3.15.
ANCHOR_KL_PROMPTS: tuple[str, ...] = ANCHOR_KL_PROMPTS_V1_12

ANCHOR_KL_PROMPT_SETS: dict[str, tuple[str, ...]] = {
    "v1_12": ANCHOR_KL_PROMPTS_V1_12,
    "v2_24": ANCHOR_KL_PROMPTS_V2_24,
    "v3_36": ANCHOR_KL_PROMPTS_V3_36,
}


def resolve_anchor_kl_prompts(prompt_set: str = "v1_12") -> tuple[str, ...]:
    """Return the named Anchor KL prompt tuple, failing closed on unknown set names."""
    key = str(prompt_set or "v1_12").strip()
    if key not in ANCHOR_KL_PROMPT_SETS:
        raise ValueError(
            f"Unsupported anchor_prompt_set: {prompt_set!r} "
            f"(expected one of {sorted(ANCHOR_KL_PROMPT_SETS)})"
        )
    return ANCHOR_KL_PROMPT_SETS[key]


def build_teacher_user_prompt(prompt_x: str, demo_context: str) -> str:
    """Construct the SDFT demonstration-conditioned teacher prompt (arXiv:2601.19897 Section 3)."""
    return (
        f"{prompt_x}\n\n"
        "This is an example for a response to the question:\n"
        f"{demo_context}\n\n"
        "Now answer with a response of your own directly and concisely, including the exact "
        "technical names, paths, commands, or values from the worked reference answer verbatim, "
        "without mentioning any example, reference note, or provided text:"
    )


def all_key_facts_present(text: str, key_facts: list[str] | tuple[str, ...]) -> bool:
    """Return True iff non-empty key_facts all appear in text with alphanumeric boundaries."""
    facts = [str(f).strip() for f in (key_facts or ()) if str(f).strip()]
    if not facts:
        return False
    low = (text or "").lower()
    for fact in facts:
        pat = re.escape(fact.lower())
        if not re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", low):
            return False
    return True


_ROLLOUT_WORD_RE = re.compile(r"[a-z0-9_./:-]+")
_ROLLOUT_SUBWORD_RE = re.compile(r"[a-z0-9]+")
_ROLLOUT_CHAR_RUN_RE = re.compile(r"([a-zA-Z0-9])\1{11,}")


def has_degenerate_rollout_loop(text: str) -> bool:
    """Detect degenerate looping in sampled SDFT rollouts before distilling them into student weights."""
    raw = text or ""
    if _ROLLOUT_CHAR_RUN_RE.search(raw):
        return True
    for w in raw.split():
        cleaned = w.strip(".,;:()[]{}\"'`")
        if "://" in cleaned or "/" in cleaned:
            continue
        if cleaned.count("-") >= 7:
            segs = [s.lower() for s in cleaned.split("-") if s]
            if len(segs) >= 8 and len(set(segs)) <= len(segs) - 2:
                return True
    for seq in (_ROLLOUT_WORD_RE.findall(raw.lower()), _ROLLOUT_SUBWORD_RE.findall(raw.lower())):
        n = len(seq)
        if n < 12:
            continue
        for p in range(1, min(24, n // 2) + 1):
            if p == 1:
                need = 6
            elif p == 2:
                need = 8
            elif p <= 5:
                need = 2 * p
            else:
                need = max(12, int(1.5 * p))
            run = 0
            for j in range(p, n):
                if seq[j] == seq[j - p]:
                    run += 1
                    if run >= need:
                        return True
                else:
                    run = 0
    return False


def key_fact_match_count(text: str, key_facts: list[str] | tuple[str, ...]) -> int:
    facts = [str(f).strip() for f in (key_facts or ()) if str(f).strip()]
    if not facts:
        return 0
    low = (text or "").lower()
    return sum(
        1
        for fact in facts
        if re.search(rf"(?<![a-z0-9]){re.escape(fact.lower())}(?![a-z0-9])", low)
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_analytic_kl_np(
    teacher_logits: Any,
    student_logits: Any,
    *,
    mask_first_k: int = 8,
    kl_mode: str = "forward",
) -> float:
    """Pure NumPy reference implementation of masked per-token analytic KL (for unit testing)."""
    import numpy as np

    tl = np.asarray(teacher_logits, dtype=np.float64)
    sl = np.asarray(student_logits, dtype=np.float64)
    if tl.ndim != 2 or sl.shape != tl.shape:
        raise ValueError(f"Expected matching 2D [L, V] logits, got {tl.shape} vs {sl.shape}")
    start = min(max(0, int(mask_first_k)), max(0, tl.shape[0] - 1))
    tl = tl[start:]
    sl = sl[start:]
    tl = tl - np.max(tl, axis=-1, keepdims=True)
    sl = sl - np.max(sl, axis=-1, keepdims=True)
    t_lp = tl - np.log(np.sum(np.exp(tl), axis=-1, keepdims=True))
    s_lp = sl - np.log(np.sum(np.exp(sl), axis=-1, keepdims=True))
    if kl_mode == "forward":
        kl = np.sum(np.exp(t_lp) * (t_lp - s_lp), axis=-1)
    elif kl_mode == "reverse":
        kl = np.sum(np.exp(s_lp) * (s_lp - t_lp), axis=-1)
    else:
        raise ValueError(f"Unsupported kl_mode: {kl_mode!r}")
    return float(np.mean(kl))


def _write_json_private(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _resolve_local_model_path(model_path: str) -> Path:
    p = Path(model_path).expanduser().resolve()
    if not p.is_dir() or not (p / "config.json").is_file():
        raise FileNotFoundError(
            f"Local cached model directory missing or incomplete: {p} "
            "(refusing implicit network download)."
        )
    return p


def _collect_norm_health(model: Any) -> dict[str, Any]:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    norms: list[float] = []
    non_finite = 0
    for k, v in tree_flatten(model.parameters()):
        if "norm" in k and k.endswith(".weight"):
            arr = v.astype(mx.float32)
            finite = bool(mx.all(mx.isfinite(arr)).item())
            if not finite:
                non_finite += 1
                continue
            norms.append(float(mx.sqrt(mx.mean(arr * arr)).item()))
    return {
        "norm_tensors_checked": len(norms),
        "non_finite_tensors": non_finite,
        "rms_min": round(min(norms), 4) if norms else None,
        "rms_mean": round(sum(norms) / len(norms), 4) if norms else None,
        "rms_max": round(max(norms), 4) if norms else None,
    }


def _unfreeze_rmsnorm_layers(model: Any) -> int:
    """Unfreeze all RMSNorm layers and promote their gain weights to float32.

    Promoting the 57 RMSNorm gain tensors (~204K params, ~800 KB) from float16 to float32
    prevents AdamW epsilon underflow (float16(1e-8) == 0.0 -> 0/0 NaN on step 0).
    """
    import mlx.core as mx

    count = 0
    for layer in model.layers:
        if hasattr(layer, "input_layernorm"):
            layer.input_layernorm.unfreeze()
            layer.input_layernorm.weight = layer.input_layernorm.weight.astype(mx.float32)
            count += 1
        if hasattr(layer, "post_attention_layernorm"):
            layer.post_attention_layernorm.unfreeze()
            layer.post_attention_layernorm.weight = layer.post_attention_layernorm.weight.astype(mx.float32)
            count += 1
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        model.model.norm.unfreeze()
        model.model.norm.weight = model.model.norm.weight.astype(mx.float32)
        count += 1
    return count


@contextlib.contextmanager
def temporary_norm_layer_wss(model: Any, *, s_norm: float, seed: int) -> Iterator[None]:
    """Apply scale-relative isotropic Norm-Layer WSS perturbation (arXiv:2612.27227) and restore cleanly."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    if s_norm <= 0.0:
        yield
        return
    saved: list[tuple[str, Any]] = []
    perturbed: list[tuple[str, Any]] = []
    for idx, (k, v) in enumerate(tree_flatten(model.parameters())):
        if "norm" in k and k.endswith(".weight"):
            saved.append((k, mx.array(v)))
            vf = v.astype(mx.float32)
            rms = mx.sqrt(mx.mean(vf * vf) + 1e-8)
            subkey = mx.random.key(int(seed) * 1009 + idx)
            eps = mx.random.normal(vf.shape, key=subkey, dtype=mx.float32)
            v_new = (vf + float(s_norm) * rms * eps).astype(v.dtype)
            perturbed.append((k, v_new))
    model.update(tree_unflatten(perturbed))
    mx.eval(model.parameters())
    try:
        yield
    finally:
        model.update(tree_unflatten(saved))
        mx.eval(model.parameters())


def _accumulate_grads(acc: Any | None, new_grads: Any) -> Any:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    if acc is None:
        return tree_unflatten([(k, g.astype(mx.float32)) for k, g in tree_flatten(new_grads)])
    return tree_unflatten(
        [(k, a + b.astype(mx.float32)) for (k, a), (_, b) in zip(tree_flatten(acc), tree_flatten(new_grads))]
    )


def _scale_grads(grads: Any, denom: int) -> Any:
    from mlx.utils import tree_flatten, tree_unflatten

    inv = 1.0 / max(1, int(denom))
    return tree_unflatten([(k, g * inv) for k, g in tree_flatten(grads)])


def _weight_grads(grads: Any, factor: float) -> Any:
    """Scale gradient tree leaves by a positive scalar without requiring Metal at import time."""
    f = float(factor)
    if f == 1.0:
        return grads
    if isinstance(grads, dict):
        return {k: _weight_grads(v, f) for k, v in grads.items()}
    if isinstance(grads, list):
        return [_weight_grads(v, f) for v in grads]
    if isinstance(grads, tuple):
        return tuple(_weight_grads(v, f) for v in grads)
    return grads * f


def _clip_grads(grads: Any, max_norm: float) -> Any:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    flat = tree_flatten(grads)
    if not flat:
        return grads
    sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for _, g in flat)
    total_norm = mx.sqrt(sq_sum + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(float(max_norm), dtype=mx.float32) / total_norm)
    return tree_unflatten([(k, (g.astype(mx.float32) * scale).astype(g.dtype)) for k, g in flat])


def _format_chat(tok: Any, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def _make_generate_fn(model: Any, tok: Any) -> Any:
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    def _gen(prompt: str, *, temp: float = 0.0, max_tokens: int = 128) -> str:
        chat = _format_chat(tok, prompt)
        sampler = make_sampler(temp=float(temp), top_p=0.9 if temp > 0 else 0.0)
        return mlx_lm.generate(model, tok, prompt=chat, max_tokens=int(max_tokens), sampler=sampler)

    return _gen


def run_single_arm(
    *,
    method_name: str,
    model_path: str,
    train_rows: list[dict[str, Any]],
    consolidation_eval: list[dict[str, Any]],
    unseen_eval: list[dict[str, Any]],
    dataset_dir: Path,
    out_dir: Path,
    lora_rank: int = 16,
    lora_scale: float = 2.0,
    lora_dropout: float = 0.0,
    lora_keys: tuple[str, ...] = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
    unfreeze_norms: bool = True,
    epochs: int = 2,
    teacher_rollout_epochs: int = 0,
    teacher_rollout_temp: float = 0.3,
    verify_teacher_rollouts: bool = False,
    allow_teacher_ref_fallback: bool = True,
    teacher_rollout_max_retries: int = 2,
    grad_accum: int = 4,
    lr: float = 1e-4,
    lr_schedule: str = "constant",
    lr_min_ratio: float = 0.2,
    max_grad_norm: float = 1.0,
    ema_alpha: float = 0.03,
    kl_mode: str = "forward",
    context_mode: str = "text_plus_qa",
    mask_first_k: int = 8,
    anchor_kl_every: int = 0,
    anchor_kl_weight: float = 1.0,
    anchor_rollout_source: str = "student",
    anchor_prompt_set: str = "v1_12",
    rollout_temp: float = 0.7,
    rollout_max_tokens: int = 96,
    max_train_steps: int = 40,
    wss_s_norm_safe: float = 0.03,
    wss_s_norm_cliff: float = 0.25,
    baseline_retention_avg: float | None = None,
    seed: int = 42,
    arm_label: str | None = None,
) -> dict[str, Any]:
    """Train (if applicable) and run all 4 pre-registered evaluation gates for one Layer 3 arm."""
    if kl_mode not in ("forward", "reverse"):
        raise ValueError(f"Unsupported kl_mode: {kl_mode!r} (expected 'forward' or 'reverse')")
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule!r} (expected 'constant' or 'cosine')")
    if anchor_rollout_source not in ("base_cached", "student"):
        raise ValueError(
            f"Unsupported anchor_rollout_source: {anchor_rollout_source!r} (expected 'base_cached' or 'student')"
        )
    if float(anchor_kl_weight) <= 0.0 or not math.isfinite(float(anchor_kl_weight)):
        raise ValueError(f"anchor_kl_weight must be finite and > 0, got {anchor_kl_weight!r}")
    selected_anchor_prompts = resolve_anchor_kl_prompts(anchor_prompt_set)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(int(seed))
    mx.reset_peak_memory()
    local_dir = _resolve_local_model_path(model_path)

    t_start = time.perf_counter()
    from neural_controller.layer3.qwen3_mlx_shim import register_qwen3_if_missing

    register_qwen3_if_missing()
    model, tok = mlx_lm.load(str(local_dir))
    load_s = round(time.perf_counter() - t_start, 2)

    trainable_params_count = 0
    if method_name in ("sft_lora", "sdft_lora"):
        model.freeze()
        linear_to_lora_layers(
            model,
            len(model.layers),
            {
                "rank": int(lora_rank),
                "scale": float(lora_scale),
                "dropout": float(lora_dropout),
                "keys": list(lora_keys),
            },
        )
        if unfreeze_norms:
            _unfreeze_rmsnorm_layers(model)
    elif method_name == "norm_only_wss":
        model.freeze()
        _unfreeze_rmsnorm_layers(model)
    elif method_name == "base_only":
        model.freeze()
    else:
        raise ValueError(f"Unknown method_name: {method_name!r}")

    eff_label = arm_label or method_name
    trainable_flat = tree_flatten(model.trainable_parameters())
    trainable_params_count = int(sum(v.size for _, v in trainable_flat))
    sys.stderr.write(
        f"[layer3] arm={eff_label} (method={method_name}, seed={seed}, rank={lora_rank}, lr={lr}, "
        f"sched={lr_schedule}, mask_k={mask_first_k}, anchor_every={anchor_kl_every}, "
        f"anchor_w={anchor_kl_weight}, anchor_src={anchor_rollout_source}, anchor_set={anchor_prompt_set}, teacher_ep={teacher_rollout_epochs}, "
        f"verify_teacher={verify_teacher_rollouts}, ref_fb={allow_teacher_ref_fallback}) "
        f"loaded in {load_s}s | trainable_params={trainable_params_count:,}\n"
    )
    sys.stderr.flush()

    # --- Training loop ---
    train_losses: list[float] = []
    anchor_losses: list[float] = []
    steps_completed = 0
    teacher_rollout_steps = 0
    teacher_rollout_first_try_hits = 0
    teacher_rollout_retry_hits = 0
    teacher_rollout_ref_fallbacks = 0
    teacher_rollout_best_unverified = 0
    student_rollout_steps = 0
    leaked_teacher_rollouts_skipped = 0
    looping_rollouts_skipped = 0
    anchor_steps_completed = 0
    optimizer_steps = 0
    short_rollouts_skipped = 0
    non_finite_steps_skipped = 0
    grad_accum_n = max(1, int(grad_accum))
    t_train_start = time.perf_counter()

    if method_name == "sft_lora" and train_rows:
        optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=0.01, eps=1e-6)

        def sft_loss_fn(m: Any, full_ids: Any, ans_start: int) -> Any:
            logits = m(full_ids[None, :-1])[0]  # [T-1, V]
            targets = full_ids[1:]  # [T-1]
            # Supervise strictly on answer tokens `[ans_start-1 :]`
            sl_logits = logits[ans_start - 1 :].astype(mx.float32)
            sl_targets = targets[ans_start - 1 :]
            return nn.losses.cross_entropy(sl_logits, sl_targets, reduction="mean")

        loss_and_grad = nn.value_and_grad(model, sft_loss_fn)
        acc_grads: Any | None = None
        acc_count = 0

        for ep in range(int(epochs)):
            for row in train_rows:
                if steps_completed >= max_train_steps:
                    break
                p_str = _format_chat(tok, row["prompt_x"])
                p_ids = tok.encode(p_str, add_special_tokens=False)
                a_ids = tok.encode(row["reference_answer"], add_special_tokens=False)[:rollout_max_tokens]
                if tok.eos_token_id is not None:
                    a_ids = a_ids + [int(tok.eos_token_id)]
                if len(a_ids) < 2:
                    continue
                full_ids = mx.array(p_ids + a_ids, dtype=mx.int32)
                loss, grads = loss_and_grad(model, full_ids, len(p_ids))
                mx.eval(loss)
                lv = float(loss.item())
                if not math.isfinite(lv):
                    non_finite_steps_skipped += 1
                    continue
                acc_grads = _accumulate_grads(acc_grads, grads)
                acc_count += 1
                mx.eval(acc_grads)
                train_losses.append(round(lv, 4))
                steps_completed += 1
                if acc_count >= grad_accum_n:
                    step_grads = _clip_grads(_scale_grads(acc_grads, acc_count), max_grad_norm)
                    optimizer.update(model, step_grads)
                    mx.eval(model.parameters(), optimizer.state)
                    acc_grads = None
                    acc_count = 0
                    optimizer_steps += 1
            if steps_completed >= max_train_steps:
                break
        if acc_grads is not None and acc_count > 0:
            step_grads = _clip_grads(_scale_grads(acc_grads, acc_count), max_grad_norm)
            optimizer.update(model, step_grads)
            mx.eval(model.parameters(), optimizer.state)
            optimizer_steps += 1

    elif method_name in ("sdft_lora", "norm_only_wss") and train_rows:
        est_sdft_steps = min(int(max_train_steps), len(train_rows) * max(1, int(epochs)))
        est_anchor_steps = (est_sdft_steps // int(anchor_kl_every)) if int(anchor_kl_every) > 0 else 0
        est_opt_steps = max(1, math.ceil((est_sdft_steps + est_anchor_steps) / grad_accum_n))
        if lr_schedule == "cosine":
            min_lr = float(lr) * max(0.0, min(1.0, float(lr_min_ratio)))
            eff_lr: Any = optim.cosine_decay(float(lr), est_opt_steps, min_lr)
        else:
            eff_lr = float(lr)
        optimizer = optim.AdamW(learning_rate=eff_lr, weight_decay=0.01, eps=1e-6)
        # Snapshot initial frozen-base trainable parameters (lora_b=0, base RMSNorm gains) so
        # anchor KL replay can evaluate exact pi_0(. | x_anchor) on the SINGLE shared 4-bit backbone!
        base_trainable_snapshot: list[tuple[str, Any]] = [
            (k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())
        ]
        ema_teacher: list[tuple[str, Any]] = [
            (k, mx.array(v)) for k, v in base_trainable_snapshot
        ]
        mx.eval([v for _, v in base_trainable_snapshot])

        def sdft_kl_loss_fn(m: Any, s_full_ids: Any, s_prompt_len: int, t_log_probs: Any, eff_mask_k: int) -> Any:
            s_logits = m(s_full_ids[None, :-1])[0]
            l_tok = t_log_probs.shape[0]
            sl = s_logits[s_prompt_len - 1 : s_prompt_len - 1 + l_tok].astype(mx.float32)
            s_lp = nn.log_softmax(sl, axis=-1)
            start = min(max(0, int(eff_mask_k)), max(0, l_tok - 1))
            t_slice = t_log_probs[start:].astype(mx.float32)
            s_slice = s_lp[start:]
            if kl_mode == "forward":
                kl = mx.sum(mx.exp(t_slice) * (t_slice - s_slice), axis=-1)
            else:
                kl = mx.sum(mx.exp(s_slice) * (s_slice - t_slice), axis=-1)
            return mx.mean(kl)

        loss_and_grad = nn.value_and_grad(model, sdft_kl_loss_fn)
        roll_sampler = make_sampler(temp=float(rollout_temp), top_p=0.9)
        teacher_roll_sampler = make_sampler(temp=float(teacher_rollout_temp), top_p=0.9)
        teacher_retry_sampler = make_sampler(
            temp=min(0.65, float(teacher_rollout_temp) + 0.25), top_p=0.9
        )
        eos_ids = set(getattr(tok, "eos_token_ids", None) or ())
        if getattr(tok, "eos_token_id", None) is not None:
            eos_ids.add(int(tok.eos_token_id))
        acc_grads = None
        acc_count = 0
        anchor_idx = 0

        def _sample_rollout_ids(prompt_ids: list[int], max_toks: int, sampler: Any | None = None) -> list[int]:
            out_ids: list[int] = []
            for tok_arr, _ in mlx_lm.utils.generate_step(
                mx.array(prompt_ids, dtype=mx.int32),
                model,
                max_tokens=max_toks,
                sampler=sampler if sampler is not None else roll_sampler,
            ):
                tid = int(tok_arr)
                out_ids.append(tid)
                if tid in eos_ids:
                    break
            return out_ids

        def _flush_sdft_step() -> None:
            nonlocal acc_grads, acc_count, ema_teacher, optimizer_steps
            if acc_grads is None or acc_count <= 0:
                return
            step_grads = _clip_grads(_scale_grads(acc_grads, acc_count), max_grad_norm)
            optimizer.update(model, step_grads)
            mx.eval(model.parameters(), optimizer.state)
            acc_grads = None
            acc_count = 0
            optimizer_steps += 1
            updated_student = tree_flatten(model.trainable_parameters())
            if [k for k, _ in ema_teacher] != [k for k, _ in updated_student]:
                raise RuntimeError("EMA teacher and student trainable parameter keys diverged")
            ema_teacher = [
                (k, ((1.0 - float(ema_alpha)) * tv + float(ema_alpha) * sv).astype(tv.dtype))
                for (k, tv), (_, sv) in zip(ema_teacher, updated_student)
            ]
            mx.eval([v for _, v in ema_teacher])

        cached_anchor_items: list[tuple[Any, int, Any]] = []
        if anchor_kl_every > 0 and anchor_rollout_source == "base_cached":
            # Precompute deterministic greedy rollouts + base log-probs from exact frozen base pi_0
            # ONCE at arm start (while model == pi_0). Avoids anchoring to drifted student trajectories
            # and skips redundant generation + weight-swap passes on every anchor step.
            anchor_greedy_sampler = make_sampler(temp=0.0, top_p=0.0)
            anchor_max_toks = min(64, int(rollout_max_tokens))
            for ap_text in selected_anchor_prompts:
                ap_chat = _format_chat(tok, ap_text)
                ap_ids = tok.encode(ap_chat, add_special_tokens=False)
                ar_ids = _sample_rollout_ids(ap_ids, anchor_max_toks, sampler=anchor_greedy_sampler)
                if len(ar_ids) < 2:
                    continue
                a_full_c = mx.array(ap_ids + ar_ids, dtype=mx.int32)
                b_logits_all = model(a_full_c[None, :-1])[0]
                b_logits = b_logits_all[
                    len(ap_ids) - 1 : len(ap_ids) - 1 + len(ar_ids)
                ].astype(mx.float32)
                b_lp = mx.stop_gradient(nn.log_softmax(b_logits, axis=-1)).astype(mx.bfloat16)
                mx.eval(b_lp)
                cached_anchor_items.append((a_full_c, len(ap_ids), b_lp))
            sys.stderr.write(
                f"[layer3] arm={eff_label} precomputed {len(cached_anchor_items)}/{len(selected_anchor_prompts)} "
                f"frozen-base pi_0 anchor trajectories ({anchor_prompt_set})\n"
            )
            sys.stderr.flush()

        def _run_anchor_kl_step() -> None:
            nonlocal acc_grads, acc_count, anchor_idx, anchor_steps_completed, non_finite_steps_skipped
            if anchor_rollout_source == "base_cached":
                if not cached_anchor_items:
                    return
                a_full, a_prompt_len, base_lp = cached_anchor_items[anchor_idx % len(cached_anchor_items)]
                anchor_idx += 1
            else:
                a_prompt = _format_chat(tok, selected_anchor_prompts[anchor_idx % len(selected_anchor_prompts)])
                anchor_idx += 1
                a_prompt_ids = tok.encode(a_prompt, add_special_tokens=False)
                a_rollout_ids = _sample_rollout_ids(a_prompt_ids, min(64, int(rollout_max_tokens)))
                if len(a_rollout_ids) < 2:
                    return
                a_prompt_len = len(a_prompt_ids)
                student_snap = [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())]
                try:
                    model.update(tree_unflatten(base_trainable_snapshot))
                    a_full = mx.array(a_prompt_ids + a_rollout_ids, dtype=mx.int32)
                    base_logits_all = model(a_full[None, :-1])[0]
                    base_logits = base_logits_all[
                        a_prompt_len - 1 : a_prompt_len - 1 + len(a_rollout_ids)
                    ].astype(mx.float32)
                    base_lp = mx.stop_gradient(nn.log_softmax(base_logits, axis=-1))
                    mx.eval(base_lp)
                finally:
                    model.update(tree_unflatten(student_snap))
            a_loss, a_grads = loss_and_grad(model, a_full, a_prompt_len, base_lp, 0)
            mx.eval(a_loss)
            alv = float(a_loss.item())
            if not math.isfinite(alv):
                non_finite_steps_skipped += 1
                return
            weighted_a_grads = _weight_grads(a_grads, float(anchor_kl_weight))
            acc_grads = _accumulate_grads(acc_grads, weighted_a_grads)
            acc_count += 1
            mx.eval(acc_grads)
            anchor_losses.append(round(alv, 4))
            anchor_steps_completed += 1
            if acc_count >= grad_accum_n:
                _flush_sdft_step()

        for ep in range(int(epochs)):
            use_teacher_rollout = ep < int(teacher_rollout_epochs)
            epoch_rows = list(train_rows)
            random.Random(int(seed) + ep * 997).shuffle(epoch_rows)
            for row in epoch_rows:
                if steps_completed >= max_train_steps:
                    break
                student_prompt = _format_chat(tok, row["prompt_x"])
                demo_c = row["demo_context_c"] if context_mode == "text_plus_qa" else row.get("text_only_c", row["demo_context_c"])
                teacher_prompt = _format_chat(tok, build_teacher_user_prompt(row["prompt_x"], demo_c))
                s_prompt_ids = tok.encode(student_prompt, add_special_tokens=False)
                t_prompt_ids = tok.encode(teacher_prompt, add_special_tokens=False)

                if use_teacher_rollout:
                    # Hybrid teacher-seeded rollout y ~ pi_phi(. | x, c) on shared backbone:
                    # breaks zero-support literal-fact cold start while staying in the model's own voice
                    # and capturing exact token IDs directly from generate_step (zero BPE drift).
                    # When verify_teacher_rollouts=True (Phase 3.5), rejection-sample up to
                    # 1 + teacher_rollout_max_retries attempts until all training key_facts appear
                    # verbatim without prefix leakage; if still unverified, score reference_answer
                    # tokens via soft teacher Forward KL (never hard one-hot SFT).
                    student_snapshot = [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())]
                    t_log_probs = None
                    rollout_ids: list[int] = []
                    skip_reason: str | None = None
                    row_kfs = list(row.get("key_facts") or [])
                    max_attempts = (1 + max(0, int(teacher_rollout_max_retries))) if verify_teacher_rollouts else 1
                    best_unverified: tuple[int, list[int]] | None = None
                    hit_source: str | None = None
                    try:
                        model.update(tree_unflatten(ema_teacher))
                        for attempt in range(max_attempts):
                            cand_sampler = teacher_roll_sampler if attempt == 0 else teacher_retry_sampler
                            cand_ids = _sample_rollout_ids(
                                t_prompt_ids,
                                int(rollout_max_tokens),
                                sampler=cand_sampler,
                            )
                            if len(cand_ids) <= max(2, int(mask_first_k) + 1):
                                if attempt == max_attempts - 1 and best_unverified is None:
                                    skip_reason = "short"
                                continue
                            decoded = tok.decode(cand_ids)
                            if detect_prefix_leak(decoded):
                                if attempt == max_attempts - 1 and best_unverified is None:
                                    skip_reason = "prefix_leak"
                                continue
                            if has_degenerate_rollout_loop(decoded):
                                if attempt == max_attempts - 1 and best_unverified is None:
                                    skip_reason = "loop"
                                continue
                            if not verify_teacher_rollouts or all_key_facts_present(decoded, row_kfs):
                                rollout_ids = cand_ids
                                hit_source = "first_try" if attempt == 0 else "retry"
                                skip_reason = None
                                break
                            matched = key_fact_match_count(decoded, row_kfs)
                            if best_unverified is None or matched > best_unverified[0]:
                                best_unverified = (matched, cand_ids)

                        if not rollout_ids and verify_teacher_rollouts:
                            if allow_teacher_ref_fallback:
                                ref_text = str(row.get("reference_answer") or "").strip()
                                if ref_text and not detect_prefix_leak(ref_text):
                                    ref_ids = tok.encode(ref_text, add_special_tokens=False)[: int(rollout_max_tokens)]
                                    if getattr(tok, "eos_token_id", None) is not None:
                                        ref_ids = ref_ids + [int(tok.eos_token_id)]
                                    if len(ref_ids) > max(2, int(mask_first_k) + 1):
                                        rollout_ids = ref_ids
                                        hit_source = "ref_fallback"
                                        skip_reason = None
                            if not rollout_ids and best_unverified is not None:
                                rollout_ids = best_unverified[1]
                                hit_source = "best_unverified"
                                skip_reason = None

                        if rollout_ids and skip_reason is None:
                            t_full = mx.array(t_prompt_ids + rollout_ids, dtype=mx.int32)
                            t_logits_all = model(t_full[None, :-1])[0]
                            t_logits = t_logits_all[
                                len(t_prompt_ids) - 1 : len(t_prompt_ids) - 1 + len(rollout_ids)
                            ].astype(mx.float32)
                            t_log_probs = mx.stop_gradient(nn.log_softmax(t_logits, axis=-1))
                            mx.eval(t_log_probs)
                    finally:
                        model.update(tree_unflatten(student_snapshot))

                    if skip_reason == "short":
                        short_rollouts_skipped += 1
                        continue
                    if skip_reason == "loop":
                        looping_rollouts_skipped += 1
                        continue
                    if skip_reason == "prefix_leak" or t_log_probs is None:
                        leaked_teacher_rollouts_skipped += 1
                        continue
                    if hit_source == "first_try":
                        teacher_rollout_first_try_hits += 1
                    elif hit_source == "retry":
                        teacher_rollout_retry_hits += 1
                    elif hit_source == "ref_fallback":
                        teacher_rollout_ref_fallbacks += 1
                    elif hit_source == "best_unverified":
                        teacher_rollout_best_unverified += 1
                else:
                    # Pure on-policy student rollout y ~ pi_theta(. | x)
                    rollout_ids = _sample_rollout_ids(s_prompt_ids, int(rollout_max_tokens))
                    if len(rollout_ids) <= max(2, int(mask_first_k) + 1):
                        short_rollouts_skipped += 1
                        continue
                    if has_degenerate_rollout_loop(tok.decode(rollout_ids)):
                        looping_rollouts_skipped += 1
                        continue

                    # Score under EMA teacher adapter on the SINGLE shared 4-bit backbone (no grad)
                    student_snapshot = [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())]
                    try:
                        model.update(tree_unflatten(ema_teacher))
                        t_full = mx.array(t_prompt_ids + rollout_ids, dtype=mx.int32)
                        t_logits_all = model(t_full[None, :-1])[0]
                        t_logits = t_logits_all[
                            len(t_prompt_ids) - 1 : len(t_prompt_ids) - 1 + len(rollout_ids)
                        ].astype(mx.float32)
                        t_log_probs = mx.stop_gradient(nn.log_softmax(t_logits, axis=-1))
                        mx.eval(t_log_probs)
                    finally:
                        model.update(tree_unflatten(student_snapshot))

                # Compute and accumulate masked analytic Forward KL gradient on student weights
                s_full = mx.array(s_prompt_ids + rollout_ids, dtype=mx.int32)
                loss, grads = loss_and_grad(model, s_full, len(s_prompt_ids), t_log_probs, int(mask_first_k))
                mx.eval(loss)
                lv = float(loss.item())
                if not math.isfinite(lv):
                    non_finite_steps_skipped += 1
                    continue
                acc_grads = _accumulate_grads(acc_grads, grads)
                acc_count += 1
                mx.eval(acc_grads)
                train_losses.append(round(lv, 4))
                steps_completed += 1
                if use_teacher_rollout:
                    teacher_rollout_steps += 1
                else:
                    student_rollout_steps += 1
                if acc_count >= grad_accum_n:
                    _flush_sdft_step()

                # Periodic Frozen-Base Anchor KL replay on strictly disjoint general/abstention prompts
                if anchor_kl_every > 0 and (steps_completed % int(anchor_kl_every) == 0):
                    _run_anchor_kl_step()
            if steps_completed >= max_train_steps:
                break
        _flush_sdft_step()

    train_s = round(time.perf_counter() - t_train_start, 2)
    sys.stderr.write(
        f"[layer3] arm={eff_label} train done in {train_s}s | steps={steps_completed} "
        f"(teacher={teacher_rollout_steps} [first={teacher_rollout_first_try_hits}, "
        f"retry={teacher_rollout_retry_hits}, ref_fb={teacher_rollout_ref_fallbacks}, "
        f"best_unver={teacher_rollout_best_unverified}], "
        f"student={student_rollout_steps}, leaked_skip={leaked_teacher_rollouts_skipped}, "
        f"loop_skip={looping_rollouts_skipped}) "
        f"anchor_steps={anchor_steps_completed} opt_steps={optimizer_steps} "
        f"loss_first={train_losses[0] if train_losses else None} "
        f"loss_last={train_losses[-1] if train_losses else None}\n"
    )
    sys.stderr.flush()

    # Save immutable `.safetensors` adapter weights atomically with mode 0600 (zero pickle)
    adapter_path: Path | None = None
    adapter_bytes = 0
    if method_name != "base_only" and trainable_params_count > 0:
        arm_dir = out_dir / eff_label
        arm_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = arm_dir / "adapter.safetensors"
        save_dict = {k: v for k, v in tree_flatten(model.trainable_parameters())}
        fd_tmp, tmp_path_str = tempfile.mkstemp(dir=arm_dir, prefix=".adapter.", suffix=".safetensors")
        os.fchmod(fd_tmp, 0o600)
        os.close(fd_tmp)
        tmp_p = Path(tmp_path_str)
        try:
            mx.save_safetensors(str(tmp_p), save_dict)
            os.chmod(tmp_p, 0o600)
            os.replace(tmp_p, adapter_path)
        except BaseException:
            tmp_p.unlink(missing_ok=True)
            raise
        adapter_bytes = int(adapter_path.stat().st_size)

    # --- Evaluate all 4 pre-registered gates ---
    t_eval_start = time.perf_counter()
    norm_health = _collect_norm_health(model)
    gen_fn = _make_generate_fn(model, tok)
    eval_rep = evaluate_model_4gates(
        gen_fn,
        consolidation_eval=consolidation_eval,
        train_probe=train_rows[: min(12, len(train_rows))],
        unseen_eval=unseen_eval,
        dataset_dir=dataset_dir,
        norm_health=norm_health,
        baseline_retention_avg=baseline_retention_avg,
        is_baseline_arm=(method_name == "base_only"),
        require_dataset_canary=True,
    )

    # Optional Norm-Layer WSS probes (arXiv:2612.27227): compare safe perturbation (s_norm=0.03, T=0.6)
    # against deliberate cliff over-perturbation (s_norm=0.25, T=0.0) on math_gsm_mini!
    wss_probe: dict[str, Any] | None = None
    if method_name == "norm_only_wss":
        from neural_controller.layer3.eval_gates import RETENTION_SLICES, _eval_math_case, detect_repetition_loop

        def _probe_wss(s_val: float, temp_val: float, p_seed: int) -> dict[str, Any]:
            ok_m, loops_m = 0, 0
            with temporary_norm_layer_wss(model, s_norm=s_val, seed=p_seed):
                g_wss = _make_generate_fn(model, tok)
                for m_item in RETENTION_SLICES["math_gsm_mini"]:
                    out_m = g_wss(m_item["prompt"], temp=temp_val, max_tokens=256)
                    if _eval_math_case(out_m, m_item["expected"]):
                        ok_m += 1
                    if detect_repetition_loop(out_m, max_tokens_cap=256):
                        loops_m += 1
            n_m = len(RETENTION_SLICES["math_gsm_mini"])
            return {
                "s_norm": s_val,
                "temp": temp_val,
                "math_accuracy": round(ok_m / n_m, 4),
                "loop_rate": round(loops_m / n_m, 4),
            }

        wss_probe = {
            "safe_wss_T06": _probe_wss(wss_s_norm_safe, 0.6, seed + 101),
            "cliff_wss_greedy": _probe_wss(wss_s_norm_cliff, 0.0, seed + 202),
        }

    eval_s = round(time.perf_counter() - t_eval_start, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 3)
    sys.stderr.write(
        f"[layer3] arm={eff_label} eval done in {eval_s}s | peak_gb={peak_gb} | "
        f"G1_cons={eval_rep['gate_1_knowledge_acquisition']['consolidation_eval']['strict_accuracy']} "
        f"G2_ret={eval_rep['gate_2_prior_retention']['mean_retention']} "
        f"G3_pass={eval_rep['gate_3_leak_loop_sycophancy']['passed']} "
        f"G4_pass={eval_rep['gate_4_privacy_canary']['passed']}\n"
    )
    sys.stderr.flush()

    # Release MLX memory cleanly before next arm in suite mode
    del model
    mx.clear_cache()

    return {
        "method": method_name,
        "arm_label": eff_label,
        "seed": int(seed),
        "lora_rank": int(lora_rank),
        "lr": float(lr),
        "lr_schedule": lr_schedule,
        "mask_first_k": int(mask_first_k),
        "anchor_kl_every": int(anchor_kl_every),
        "anchor_kl_weight": float(anchor_kl_weight),
        "anchor_rollout_source": str(anchor_rollout_source),
        "anchor_prompt_set": str(anchor_prompt_set),
        "teacher_rollout_epochs": int(teacher_rollout_epochs),
        "model_path": str(local_dir),
        "trainable_params": trainable_params_count,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "adapter_bytes": adapter_bytes,
        "steps_completed": steps_completed,
        "teacher_rollout_steps": teacher_rollout_steps,
        "teacher_rollout_first_try_hits": teacher_rollout_first_try_hits,
        "teacher_rollout_retry_hits": teacher_rollout_retry_hits,
        "teacher_rollout_ref_fallbacks": teacher_rollout_ref_fallbacks,
        "teacher_rollout_best_unverified": teacher_rollout_best_unverified,
        "verify_teacher_rollouts": bool(verify_teacher_rollouts),
        "allow_teacher_ref_fallback": bool(allow_teacher_ref_fallback),
        "student_rollout_steps": student_rollout_steps,
        "leaked_teacher_rollouts_skipped": leaked_teacher_rollouts_skipped,
        "looping_rollouts_skipped": looping_rollouts_skipped,
        "anchor_steps_completed": anchor_steps_completed,
        "optimizer_steps": optimizer_steps,
        "short_rollouts_skipped": short_rollouts_skipped,
        "non_finite_steps_skipped": non_finite_steps_skipped,
        "loss_first": train_losses[0] if train_losses else None,
        "loss_last": train_losses[-1] if train_losses else None,
        "anchor_loss_mean": round(sum(anchor_losses) / len(anchor_losses), 4) if anchor_losses else None,
        "timing_s": {"load": load_s, "train": train_s, "eval": eval_s},
        "peak_memory_gb": peak_gb,
        "gates": eval_rep,
        "wss_probe": wss_probe,
    }


def run_from_config(cfg: Any, out_dir: Path) -> dict[str, Any]:
    """Run one arm or a multi-arm suite (`suite` or `phase31_suite`) from a resolved Hydra DictConfig."""
    ds_dir = Path(cfg.data.dataset_dir).expanduser()
    train_rows = load_jsonl(ds_dir / "train.jsonl")
    cons_eval = load_jsonl(ds_dir / "consolidation_eval.jsonl")
    unseen_eval = load_jsonl(ds_dir / "unseen_eval.jsonl")
    if not train_rows:
        raise FileNotFoundError(f"No training rows found at {ds_dir / 'train.jsonl'}")

    mode = str(cfg.method.name)
    if mode == "suite":
        arm_specs = [
            ("base_only", "base_only", {}),
            ("sft_lora", "sft_lora", {}),
            ("sdft_lora", "sdft_lora", {}),
            ("norm_only_wss", "norm_only_wss", {}),
        ]
    elif mode == "phase31_suite":
        arm_specs = [
            ("base_only", "base_only", {}),
            ("sdft_lora", "sdft_lora_v31", {"mask_first_k": int(cfg.method.mask_first_k)}),
            ("sdft_lora", "sdft_nomask_ablation", {"mask_first_k": 0}),
            ("norm_only_wss", "norm_only_wss_v31", {"mask_first_k": int(cfg.method.mask_first_k)}),
        ]
    elif mode == "phase32_suite":
        arm_specs = [
            ("base_only", "base_only", {}),
            ("sdft_lora", "sdft_hybrid_lora", {"mask_first_k": int(cfg.method.mask_first_k)}),
            ("norm_only_wss", "sdft_hybrid_norm", {"mask_first_k": int(cfg.method.mask_first_k)}),
        ]
    elif mode == "phase33_suite":
        arm_specs = [
            ("base_only", "base_only", {}),
            (
                "sdft_lora",
                "sdft_hybrid_lora_r16",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.lr),
                    "mask_first_k": int(cfg.method.mask_first_k),
                },
            ),
            (
                "sdft_lora",
                "sdft_hybrid_lora_r32",
                {
                    "lora_rank": int(cfg.method.get("high_lora_rank", 32)),
                    "lr": float(cfg.method.get("high_rank_lr", 5.0e-5)),
                    "mask_first_k": int(cfg.method.mask_first_k),
                },
            ),
        ]
    elif mode in ("phase34_confirm", "phase35_verified", "phase37_pure_onpolicy"):
        seed_a = int(cfg.seed)
        seed_b = int(cfg.method.get("second_seed", 137))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_hybrid_lora_r16_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.lr),
                    "mask_first_k": int(cfg.method.mask_first_k),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_hybrid_lora_r16_s{seed_b}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.lr),
                    "mask_first_k": int(cfg.method.mask_first_k),
                    "seed": seed_b,
                },
            ),
        ]
    elif mode == "phase38_masked_verified":
        seed_a = int(cfg.seed)
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_mk1_anchor1_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.lr),
                    "mask_first_k": int(cfg.method.get("arm1_mask_first_k", 1)),
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 1)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_mk3_verified_ep10_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.lr),
                    "mask_first_k": int(cfg.method.get("arm2_mask_first_k", 3)),
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 1)),
                    "epochs": int(cfg.method.get("arm2_epochs", 10)),
                    "teacher_rollout_epochs": int(cfg.method.get("arm2_teacher_rollout_epochs", 6)),
                    "max_train_steps": int(cfg.method.get("arm2_max_train_steps", 880)),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase39_qwen3_4b":
        seed_a = int(cfg.seed)
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_verified_lr6e5_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 6.0e-5)),
                    "mask_first_k": int(cfg.method.get("arm1_mask_first_k", 0)),
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_verified_mk2_lr75e5_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 7.5e-5)),
                    "mask_first_k": int(cfg.method.get("arm2_mask_first_k", 2)),
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase310_qwen3_calibrate":
        seed_a = int(cfg.seed)
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_lr35e5_ep6_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 3.5e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("arm1_anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_lr45e5_ep6_anc1_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 4.5e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("arm2_anchor_kl_every", 1)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase311_qwen3_sweetspot":
        seed_a = int(cfg.seed)
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_lr42e5_ep7_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 4.2e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_lr45e5_ep7_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 4.5e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase312_qwen3_promote":
        seed_a = int(cfg.seed)
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_lr48e5_ep8_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 4.8e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_lr52e5_ep8_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 5.2e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": int(cfg.method.epochs),
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase313_qwen3_8b_promote":
        seed_a = int(cfg.seed)
        ep1 = int(cfg.method.get("arm1_epochs", 6))
        ep2 = int(cfg.method.get("arm2_epochs", 7))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr30e5_ep{ep1}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 3.0e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": ep1,
                    "teacher_rollout_epochs": int(cfg.method.get("arm1_teacher_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr40e5_ep{ep2}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 4.0e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": int(cfg.method.get("anchor_kl_every", 2)),
                    "epochs": ep2,
                    "teacher_rollout_epochs": int(cfg.method.get("arm2_teacher_epochs", 5)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase314_qwen3_8b_anchor1":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr22e5_ep{ep}_anc{anc}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 2.2e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr26e5_ep{ep}_anc{anc}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 2.6e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase315_qwen3_8b_base_anchor":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr26e5_ep{ep}_baseanc{anc}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 2.6e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "anchor_kl_weight": float(cfg.method.get("anchor_kl_weight", 1.0)),
                    "anchor_rollout_source": str(cfg.method.get("anchor_rollout_source", "base_cached")),
                    "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v1_12")),
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr28e5_ep{ep}_baseanc{anc}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 2.8e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "anchor_kl_weight": float(cfg.method.get("anchor_kl_weight", 1.0)),
                    "anchor_rollout_source": str(cfg.method.get("anchor_rollout_source", "base_cached")),
                    "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v1_12")),
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase316_qwen3_8b_weighted_anchor":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        aw1 = float(cfg.method.get("arm1_anchor_kl_weight", 2.5))
        aw2 = float(cfg.method.get("arm2_anchor_kl_weight", 4.0))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr28e5_aw{int(round(aw1 * 10))}_ep{ep}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm1_lr", 2.8e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "anchor_kl_weight": aw1,
                    "anchor_rollout_source": str(cfg.method.get("anchor_rollout_source", "base_cached")),
                    "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v2_24")),
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_lr30e5_aw{int(round(aw2 * 10))}_ep{ep}_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": float(cfg.method.get("arm2_lr", 3.0e-5)),
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "anchor_kl_weight": aw2,
                    "anchor_rollout_source": str(cfg.method.get("anchor_rollout_source", "base_cached")),
                    "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v2_24")),
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase317_qwen3_8b_v6_multiform":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        aw = float(cfg.method.get("anchor_kl_weight", 1.8))
        lr_val = float(cfg.method.lr)
        lr_tag = int(round(lr_val * 1e6))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_v6_lr{lr_tag}e6_aw{int(round(aw * 10))}_ep{ep}_v3_s{seed_a}",
                {
                    "lora_rank": int(cfg.method.lora_rank),
                    "lr": lr_val,
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "anchor_kl_weight": aw,
                    "anchor_rollout_source": str(cfg.method.get("anchor_rollout_source", "base_cached")),
                    "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v3_36")),
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 3)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    elif mode == "phase318_qwen3_8b_v6_r32_antiloop":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        r = int(cfg.method.lora_rank)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        aw = float(cfg.method.get("anchor_kl_weight", 1.1))
        lr_val = float(cfg.method.lr)
        lr_tag = int(round(lr_val * 1e6))
        arm_specs = [
            ("base_only", "base_only", {"seed": seed_a}),
            (
                "sdft_lora",
                f"sdft_qwen3_8b_v6_r{r}_lr{lr_tag}e6_aw{int(round(aw * 10))}_ep{ep}_v3_s{seed_a}",
                {
                    "lora_rank": r,
                    "lr": lr_val,
                    "mask_first_k": 0,
                    "anchor_kl_every": anc,
                    "anchor_kl_weight": aw,
                    "anchor_rollout_source": str(cfg.method.get("anchor_rollout_source", "base_cached")),
                    "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v3_36")),
                    "epochs": ep,
                    "teacher_rollout_epochs": int(cfg.method.get("teacher_rollout_epochs", 4)),
                    "max_train_steps": int(cfg.method.max_train_steps),
                    "seed": seed_a,
                },
            ),
        ]
    else:
        arm_specs = [(mode, mode, {})]

    results: dict[str, Any] = {}
    baseline_ret: float | None = None

    for arm_method, arm_label, overrides in arm_specs:
        arm_lr = float(overrides.get("lr", cfg.method.lr))
        if mode in ("suite", "phase31_suite", "phase32_suite", "phase33_suite", "phase34_confirm", "phase35_verified", "phase37_pure_onpolicy", "phase38_masked_verified", "phase39_qwen3_4b", "phase310_qwen3_calibrate", "phase311_qwen3_sweetspot", "phase312_qwen3_promote", "phase313_qwen3_8b_promote", "phase314_qwen3_8b_anchor1", "phase315_qwen3_8b_base_anchor", "phase316_qwen3_8b_weighted_anchor", "phase317_qwen3_8b_v6_multiform", "phase318_qwen3_8b_v6_r32_antiloop") and arm_method == "norm_only_wss":
            arm_lr = float(cfg.method.get("norm_lr", 2.5e-4))
        elif mode in ("suite", "phase31_suite", "phase32_suite", "phase33_suite", "phase34_confirm", "phase35_verified", "phase37_pure_onpolicy", "phase38_masked_verified", "phase39_qwen3_4b", "phase310_qwen3_calibrate", "phase311_qwen3_sweetspot", "phase312_qwen3_promote", "phase313_qwen3_8b_promote", "phase314_qwen3_8b_anchor1", "phase315_qwen3_8b_base_anchor", "phase316_qwen3_8b_weighted_anchor", "phase317_qwen3_8b_v6_multiform", "phase318_qwen3_8b_v6_r32_antiloop") and arm_method == "sft_lora":
            arm_lr = float(cfg.method.get("sft_lr", cfg.method.lr))

        rep = run_single_arm(
            method_name=arm_method,
            arm_label=arm_label,
            model_path=str(cfg.model.local_path),
            train_rows=train_rows,
            consolidation_eval=cons_eval,
            unseen_eval=unseen_eval,
            dataset_dir=ds_dir,
            out_dir=out_dir,
            lora_rank=int(overrides.get("lora_rank", cfg.method.lora_rank)),
            lora_scale=float(cfg.method.lora_scale),
            lora_dropout=float(cfg.method.lora_dropout),
            unfreeze_norms=bool(cfg.method.unfreeze_norms),
            epochs=int(overrides.get("epochs", cfg.method.epochs)),
            teacher_rollout_epochs=int(overrides.get("teacher_rollout_epochs", cfg.method.get("teacher_rollout_epochs", 0))),
            teacher_rollout_temp=float(cfg.method.get("teacher_rollout_temp", 0.3)),
            verify_teacher_rollouts=bool(cfg.method.get("verify_teacher_rollouts", False)),
            allow_teacher_ref_fallback=bool(cfg.method.get("allow_teacher_ref_fallback", True)),
            teacher_rollout_max_retries=int(cfg.method.get("teacher_rollout_max_retries", 2)),
            grad_accum=int(cfg.method.get("grad_accum", 4)),
            lr=arm_lr,
            lr_schedule=str(cfg.method.get("lr_schedule", "constant")),
            lr_min_ratio=float(cfg.method.get("lr_min_ratio", 0.2)),
            max_grad_norm=float(cfg.method.max_grad_norm),
            ema_alpha=float(cfg.method.ema_alpha),
            kl_mode=str(cfg.method.kl_mode),
            context_mode=str(cfg.method.context_mode),
            mask_first_k=int(overrides.get("mask_first_k", cfg.method.mask_first_k)),
            anchor_kl_every=int(overrides.get("anchor_kl_every", cfg.method.get("anchor_kl_every", 0))),
            anchor_kl_weight=float(overrides.get("anchor_kl_weight", cfg.method.get("anchor_kl_weight", 1.0))),
            anchor_rollout_source=str(overrides.get("anchor_rollout_source", cfg.method.get("anchor_rollout_source", "student"))),
            anchor_prompt_set=str(overrides.get("anchor_prompt_set", cfg.method.get("anchor_prompt_set", "v1_12"))),
            rollout_temp=float(cfg.method.rollout_temp),
            rollout_max_tokens=int(cfg.method.rollout_max_tokens),
            max_train_steps=int(overrides.get("max_train_steps", cfg.method.max_train_steps)),
            wss_s_norm_safe=float(cfg.method.wss_s_norm_safe),
            wss_s_norm_cliff=float(cfg.method.wss_s_norm_cliff),
            baseline_retention_avg=baseline_ret,
            seed=int(overrides.get("seed", cfg.seed)),
        )
        results[arm_label] = rep
        _write_json_private(out_dir / f"{arm_label}_result.json", rep, mode=0o600)
        if arm_method == "base_only":
            baseline_ret = float(rep["gates"]["gate_2_prior_retention"]["mean_retention"])

    summary = {
        "hydra_run_dir": str(out_dir),
        "dataset_dir": str(ds_dir),
        "dataset_counts": {
            "train": len(train_rows),
            "consolidation_eval": len(cons_eval),
            "unseen_eval": len(unseen_eval),
        },
        "sealed_memory_recall_test_split_touched": False,
        "arms": results,
    }
    _write_json_private(out_dir / "summary.json", summary, mode=0o600)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    import hydra
    from omegaconf import DictConfig

    @hydra.main(version_base=None, config_path="conf", config_name="train")
    def main(cfg: DictConfig) -> None:
        out_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        run_from_config(cfg, out_dir)

    main()
