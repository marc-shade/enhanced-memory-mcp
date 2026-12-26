#!/usr/bin/env python3
"""Hydra-managed Linux/CUDA PyTorch Phase 3 trainer & 4-gate benchmark for Layer 3.

Targets >=7B dense open-weights models (default `Qwen/Qwen3-8B` in 4-bit NF4 QLoRA) on
`ai-lab` (RTX 5060 Ti 16 GB, CUDA 13.0, Python 3.11) while supporting CPU / tiny-model
execution for deterministic unit and CI verification on any OS.

Implements the same 4 arms + unmodified 4-gate evaluator (`eval_gates.py`) as
`train_mlx_hydra.py`, fitting >=7B SDFT in ~7.5-8.5 GiB peak VRAM via:
  1. Hard VRAM preflight guard (`nvidia-smi` free >= `min_free_vram_mib`, default 11,500 MiB;
     exits 75 `EX_TEMPFAIL` cleanly if `kev-server` holds the GPU — never interrupts `kev`).
  2. Single frozen 4-bit NF4 backbone with in-place swapping between student LoRA/Norm state
     (`theta`), detached EMA teacher shadow state (`phi`), and frozen base (for Anchor KL).
  3. Chunked analytic per-token Forward KL (`chunk_tokens=64`) over vocab to cap logit memory.
  4. Track 3B Norm-Layer-Only SDFT + Norm-Layer Weight-Space Sampling (`arXiv:2612.27227`).

Security & Governance:
- Zero direct AI provider SDK imports; zero `shell=True` subprocess calls.
- Zero pickle: immutable adapters written as `.safetensors` (`mode 0600`) with SHA-256 parity
  compatible with `neural_controller/layer3/adapter_registry.py`.
- Evaluation gates (`eval_gates.py`) are imported unmodified (Goodhart firewall).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import subprocess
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
from neural_controller.layer3.train_mlx_hydra import (  # noqa: E402
    ANCHOR_KL_PROMPTS,
    all_key_facts_present,
    build_teacher_user_prompt,
    key_fact_match_count,
    resolve_anchor_kl_prompts,
)

EXIT_VRAM_BUSY = 75
DEFAULT_MIN_FREE_VRAM_MIB = 11500
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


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


def query_nvidia_vram_mib(runner=subprocess.run) -> dict[str, Any]:
    """Query GPU VRAM via `nvidia-smi` (argv list, shell=False)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=10, check=False)
    except FileNotFoundError:
        return {"ok": False, "error": "nvidia-smi not found"}
    except Exception as exc:
        return {"ok": False, "error": f"nvidia-smi error: {type(exc).__name__}: {exc}"}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:200]}
    first = next((line.strip() for line in (proc.stdout or "").splitlines() if line.strip()), "")
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 4:
        return {"ok": False, "error": f"unexpected nvidia-smi output: {first!r}"}
    try:
        return {
            "ok": True,
            "gpu_name": parts[0],
            "used_mib": int(float(parts[1])),
            "free_mib": int(float(parts[2])),
            "total_mib": int(float(parts[3])),
        }
    except ValueError as exc:
        return {"ok": False, "error": f"unparseable nvidia-smi numbers: {exc}"}


def check_cuda_vram_preflight(
    min_free_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    *,
    runner=subprocess.run,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed GPU preflight so Layer 3 never starves or interrupts `kev-server`."""
    info = query_nvidia_vram_mib(runner=runner)
    if not info.get("ok"):
        return False, {**info, "min_free_mib": int(min_free_mib), "exit_code": EXIT_VRAM_BUSY}
    free_mib = int(info["free_mib"])
    ok = free_mib >= int(min_free_mib)
    return ok, {
        **info,
        "min_free_mib": int(min_free_mib),
        "sufficient": ok,
        "exit_code": 0 if ok else EXIT_VRAM_BUSY,
    }


def is_norm_param_name(name: str) -> bool:
    """Identify RMSNorm / LayerNorm scale parameters (weight/gamma, never bias)."""
    low = name.lower()
    if not low.endswith(".weight"):
        return False
    return any(tok in low for tok in ("norm", "ln_1", "ln_2", "ln_f", "layernorm", "rmsnorm"))


def chunked_forward_kl_loss(
    student_logits: Any,
    teacher_logits: Any,
    response_mask: Any,
    *,
    chunk_tokens: int = 64,
    kl_mode: str = "forward",
) -> Any:
    """Analytic per-token KL over masked response tokens in bounded vocab chunks.

    Expects `student_logits` and `teacher_logits` shaped `[T, V]` and `response_mask`
    shaped `[T]` (float/bool, 1.0 on active response tokens). Supports `forward`
    (KL(teacher || student)) and `reverse` (KL(student || teacher)).
    """
    import torch
    import torch.nn.functional as F

    if kl_mode not in ("forward", "reverse"):
        raise ValueError(f"Unsupported kl_mode: {kl_mode!r}")

    active_idx = torch.nonzero(response_mask > 0.5, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return student_logits.sum() * 0.0

    total_kl = student_logits.new_zeros((), dtype=torch.float32)
    n_active = int(active_idx.numel())
    step = max(1, int(chunk_tokens))

    for start in range(0, n_active, step):
        idx = active_idx[start : start + step]
        s_log = F.log_softmax(student_logits.index_select(0, idx).float(), dim=-1)
        t_log = F.log_softmax(teacher_logits.index_select(0, idx).float(), dim=-1)
        if kl_mode == "reverse":
            s_prob = s_log.exp()
            tok_kl = (s_prob * (s_log - t_log)).sum(dim=-1)
        else:
            t_prob = t_log.exp()
            tok_kl = (t_prob * (t_log - s_log)).sum(dim=-1)
        total_kl = total_kl + tok_kl.sum()

    return total_kl / float(n_active)


def collect_trainable_state(model: Any) -> dict[str, Any]:
    """Clone trainable parameters (LoRA + unfrozen norms) detached for EMA / swapping."""
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def ema_update_state(teacher_state: dict[str, Any], student_model: Any, alpha: float) -> None:
    """In-place EMA update: `phi <- (1 - alpha) * phi + alpha * theta`."""
    import torch

    a = float(alpha)
    with torch.no_grad():
        for name, param in student_model.named_parameters():
            if param.requires_grad and name in teacher_state:
                teacher_state[name].mul_(1.0 - a).add_(param.detach(), alpha=a)


@contextlib.contextmanager
def swap_trainable_state(model: Any, target_state: dict[str, Any]) -> Iterator[None]:
    """Temporarily replace trainable params with `target_state` (e.g. EMA teacher or base)."""
    import torch

    backup: dict[str, Any] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad and name in target_state:
                backup[name] = param.detach().clone()
                param.copy_(target_state[name])
    try:
        yield
    finally:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in backup:
                    param.copy_(backup[name])


@contextlib.contextmanager
def norm_wss_perturbation(model: Any, s_norm: float, seed: int) -> Iterator[int]:
    """Scale-relative isotropic RMSNorm/LayerNorm gain perturbation (arXiv:2612.27227).

    Applies `gamma_tilde = gamma + s_norm * RMS(gamma) * eps` and unconditionally
    restores the exact original tensors on exit.
    """
    import torch

    if s_norm <= 0.0:
        yield 0
        return

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    backups: list[tuple[Any, Any]] = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_norm_param_name(name) and param.ndim == 1:
                orig = param.detach().clone()
                rms = float(orig.float().pow(2).mean().sqrt().item())
                eps = torch.randn(orig.shape, generator=gen, dtype=torch.float32).to(
                    device=param.device, dtype=param.dtype
                )
                param.add_(eps * (float(s_norm) * rms))
                backups.append((param, orig))
    try:
        yield len(backups)
    finally:
        with torch.no_grad():
            for param, orig in backups:
                param.copy_(orig)


def inspect_norm_health_torch(model: Any) -> dict[str, Any]:
    """Inspect all 1D norm weight tensors for finiteness and RMS range."""
    import torch

    checked = 0
    non_finite = 0
    rms_vals: list[float] = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_norm_param_name(name) and param.ndim == 1:
                checked += 1
                f = param.detach().float()
                if not bool(torch.isfinite(f).all().item()):
                    non_finite += 1
                else:
                    rms_vals.append(float(f.pow(2).mean().sqrt().item()))
    return {
        "norm_tensors_checked": checked,
        "non_finite_tensors": non_finite,
        "rms_min": round(min(rms_vals), 4) if rms_vals else 0.0,
        "rms_mean": round(sum(rms_vals) / len(rms_vals), 4) if rms_vals else 0.0,
        "rms_max": round(max(rms_vals), 4) if rms_vals else 0.0,
    }


def save_trainable_safetensors(model: Any, path: Path) -> tuple[int, int]:
    """Save trainable tensors atomically as `0600` `.safetensors` (zero pickle)."""
    from safetensors.torch import save_file

    tensors = {
        name: param.detach().cpu().contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        save_file(tensors, str(tmp))
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    n_params = sum(int(t.numel()) for t in tensors.values())
    return n_params, int(path.stat().st_size)


def _format_chat_prompt(tokenizer: Any, user_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": "You are a concise, accurate technical assistant."},
            {"role": "user", "content": user_text},
        ]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"User: {user_text}\nAssistant:"


def _make_generate_fn(model: Any, tokenizer: Any, device: Any):
    import torch

    def _gen(prompt: str, *, temp: float = 0.0, max_tokens: int = 128) -> str:
        formatted = _format_chat_prompt(tokenizer, prompt)
        enc = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=1536)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
        do_sample = float(temp) > 1e-5
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temp)
            gen_kwargs["top_p"] = 0.95
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                out = model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)
        finally:
            if was_training:
                model.train()
        new_tokens = out[0][input_ids.shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return _gen


def _resolve_hf_load_options(model_path: str, model_revision: str | None) -> tuple[bool, str]:
    """Fail-closed Hugging Face load options: local directory or pinned 40-char SHA."""
    if Path(model_path).is_dir():
        return True, (model_revision or "local")
    rev = (model_revision or "").strip().lower()
    if not _COMMIT_SHA_RE.fullmatch(rev):
        raise ValueError(
            f"Remote Hugging Face load for {model_path!r} requires a pinned 40-char commit SHA "
            f"in model.revision (or a pre-downloaded local directory)."
        )
    return False, rev


def _load_backbone_and_attach(
    model_path: str,
    *,
    method_name: str,
    quantization: str,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    unfreeze_norms: bool,
    device_str: str,
    model_revision: str | None = None,
    lora_targets: tuple[str, ...] = DEFAULT_LORA_TARGETS,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load HF CausalLM (4-bit NF4 on CUDA or native dtype on CPU) and attach trainable subset."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_only, resolved_revision = _resolve_hf_load_options(model_path, model_revision)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        revision=resolved_revision,
        local_files_only=local_only,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(device_str if use_cuda else "cpu")

    load_kwargs: dict[str, Any] = {
        "revision": resolved_revision,
        "local_files_only": local_only,
        "trust_remote_code": False,
    }
    if use_cuda and quantization == "nf4":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0}
    elif use_cuda:
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if not use_cuda:
        model.to(device)
    model.requires_grad_(False)

    if method_name in ("sdft_lora", "sft_lora"):
        from peft import LoraConfig, get_peft_model

        linear_suffixes = {
            name.split(".")[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
        }
        chosen_targets = [t for t in lora_targets if t in linear_suffixes]
        if not chosen_targets:
            chosen_targets = sorted(
                s for s in linear_suffixes if s not in ("lm_head", "embed_tokens")
            )[:4]
        if not chosen_targets:
            chosen_targets = ["c_attn", "c_proj"]
        lcfg = LoraConfig(
            r=int(lora_rank),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=chosen_targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
        if unfreeze_norms:
            for name, param in model.named_parameters():
                if is_norm_param_name(name) and param.ndim == 1:
                    param.requires_grad_(True)
    elif method_name == "norm_only_wss":
        for name, param in model.named_parameters():
            if is_norm_param_name(name) and param.ndim == 1:
                param.requires_grad_(True)

    if method_name != "base_only":
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()

    base_state = collect_trainable_state(model)
    return model, tokenizer, device, base_state


def _lr_for_step(step_idx: int, total_steps: int, base_lr: float, schedule: str, min_ratio: float) -> float:
    if schedule != "cosine" or total_steps <= 1:
        return base_lr
    frac = min(1.0, max(0.0, step_idx / float(max(1, total_steps - 1))))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * frac))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos_val)


def run_single_arm_torch(
    *,
    method_name: str,
    arm_label: str,
    model_path: str,
    train_rows: list[dict[str, Any]],
    consolidation_eval: list[dict[str, Any]],
    unseen_eval: list[dict[str, Any]],
    dataset_dir: Path,
    out_dir: Path,
    model_revision: str | None = None,
    quantization: str = "nf4",
    device_str: str = "cuda",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    unfreeze_norms: bool = True,
    epochs: int = 4,
    teacher_rollout_epochs: int = 2,
    teacher_rollout_temp: float = 0.2,
    verify_teacher_rollouts: bool = True,
    allow_teacher_ref_fallback: bool = True,
    teacher_rollout_max_retries: int = 2,
    grad_accum: int = 4,
    lr: float = 5.0e-5,
    lr_schedule: str = "cosine",
    lr_min_ratio: float = 0.2,
    max_grad_norm: float = 1.0,
    ema_alpha: float = 0.03,
    kl_mode: str = "forward",
    mask_first_k: int = 0,
    anchor_kl_every: int = 2,
    anchor_kl_weight: float = 1.0,
    anchor_prompt_set: str = "v1_12",
    chunk_kl_tokens: int = 64,
    rollout_temp: float = 0.7,
    rollout_max_tokens: int = 96,
    max_train_steps: int = 320,
    wss_s_norm_safe: float = 0.03,
    wss_s_norm_cliff: float = 0.25,
    baseline_retention_avg: float | None = None,
    seed: int = 42,
    skip_4gates: bool = False,
) -> dict[str, Any]:
    """Execute one Layer 3 training + 4-gate evaluation arm in PyTorch (CUDA or CPU)."""
    if float(anchor_kl_weight) <= 0.0 or not math.isfinite(float(anchor_kl_weight)):
        raise ValueError(f"anchor_kl_weight must be finite and > 0, got {anchor_kl_weight!r}")
    anchor_prompts = list(resolve_anchor_kl_prompts(anchor_prompt_set))

    import torch
    import torch.nn.functional as F

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    t_load0 = time.perf_counter()
    model, tokenizer, device, base_state = _load_backbone_and_attach(
        model_path,
        method_name=method_name,
        quantization=quantization,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        unfreeze_norms=unfreeze_norms,
        device_str=device_str,
        model_revision=model_revision,
    )
    load_s = time.perf_counter() - t_load0
    gen_fn = _make_generate_fn(model, tokenizer, device)

    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    print(
        f"[layer3-cuda] arm={arm_label} (method={method_name}, device={device}, quant={quantization}, "
        f"seed={seed}, rank={lora_rank}, lr={lr}, anchor_every={anchor_kl_every}) "
        f"loaded in {load_s:.2f}s | trainable_params={trainable_params:,}",
        flush=True,
    )
    teacher_state = collect_trainable_state(model)

    steps_completed = 0
    optimizer_steps = 0
    teacher_rollout_steps = 0
    student_rollout_steps = 0
    teacher_first_try_hits = 0
    teacher_retry_hits = 0
    teacher_ref_fallbacks = 0
    anchor_steps_completed = 0
    non_finite_skipped = 0
    losses: list[float] = []
    anchor_losses: list[float] = []

    t_train0 = time.perf_counter()
    if method_name != "base_only" and trainable_params > 0 and train_rows:
        opt_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.0)
        optimizer.zero_grad(set_to_none=True)

        total_planned = min(max_train_steps, max(1, epochs * len(train_rows)))
        accum_count = 0

        for ep in range(epochs):
            order = list(range(len(train_rows)))
            random.Random(seed + ep).shuffle(order)
            for idx in order:
                if steps_completed >= max_train_steps:
                    break
                row = train_rows[idx]
                prompt_x = str(row.get("prompt_x") or "")
                ref_ans = str(row.get("reference_answer") or "")
                demo_ctx = str(row.get("demo_context") or ref_ans)
                key_facts = list(row.get("key_facts") or [])

                cur_lr = _lr_for_step(steps_completed, total_planned, lr, lr_schedule, lr_min_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                if method_name == "sft_lora":
                    resp_text = ref_ans
                else:
                    use_teacher_rollout = ep < teacher_rollout_epochs
                    if use_teacher_rollout:
                        teacher_rollout_steps += 1
                        t_prompt = build_teacher_user_prompt(prompt_x, demo_ctx)
                        chosen = ""
                        best_cand = ""
                        best_hits = -1
                        with swap_trainable_state(model, teacher_state):
                            for attempt in range(max(1, teacher_rollout_max_retries + 1)):
                                cand = gen_fn(
                                    t_prompt,
                                    temp=teacher_rollout_temp if attempt == 0 else min(0.6, teacher_rollout_temp + 0.15 * attempt),
                                    max_tokens=rollout_max_tokens,
                                )
                                if not cand or detect_prefix_leak(cand):
                                    continue
                                if not verify_teacher_rollouts or all_key_facts_present(cand, key_facts):
                                    chosen = cand
                                    if attempt == 0:
                                        teacher_first_try_hits += 1
                                    else:
                                        teacher_retry_hits += 1
                                    break
                                hits = key_fact_match_count(cand, key_facts)
                                if hits > best_hits:
                                    best_hits = hits
                                    best_cand = cand
                        if chosen:
                            resp_text = chosen
                        elif allow_teacher_ref_fallback:
                            teacher_ref_fallbacks += 1
                            resp_text = ref_ans
                        else:
                            resp_text = best_cand or ref_ans
                    else:
                        student_rollout_steps += 1
                        resp_text = gen_fn(prompt_x, temp=rollout_temp, max_tokens=rollout_max_tokens) or ref_ans

                # Tokenize student (prompt_x + resp) and teacher (teacher_prompt + resp)
                s_prefix = _format_chat_prompt(tokenizer, prompt_x)
                s_pref_ids = tokenizer.encode(s_prefix, add_special_tokens=False)
                resp_ids = tokenizer.encode(resp_text, add_special_tokens=False)[:rollout_max_tokens]
                if not resp_ids:
                    steps_completed += 1
                    continue

                s_full = torch.tensor([s_pref_ids + resp_ids], dtype=torch.long, device=device)
                resp_start = max(0, len(s_pref_ids) - 1)
                n_shift = s_full.shape[1] - 1
                resp_end = min(n_shift, resp_start + len(resp_ids))
                if resp_end <= resp_start:
                    steps_completed += 1
                    continue

                if method_name == "sft_lora":
                    model.train()
                    s_out = model(input_ids=s_full)
                    s_logits = s_out.logits[0, :-1, :]
                    targets = s_full[0, 1:]
                    active_start = min(resp_end, resp_start + max(0, int(mask_first_k)))
                    if active_start >= resp_end:
                        steps_completed += 1
                        continue
                    loss = F.cross_entropy(
                        s_logits[active_start:resp_end].float(),
                        targets[active_start:resp_end],
                    )
                else:
                    # Run teacher forward FIRST under no_grad and keep only response logits to cap peak VRAM.
                    t_prefix = _format_chat_prompt(tokenizer, build_teacher_user_prompt(prompt_x, demo_ctx))
                    t_pref_ids = tokenizer.encode(t_prefix, add_special_tokens=False)
                    t_full = torch.tensor([t_pref_ids + resp_ids], dtype=torch.long, device=device)
                    with torch.no_grad(), swap_trainable_state(model, teacher_state):
                        model.eval()
                        t_out = model(input_ids=t_full)
                        t_all = t_out.logits[0, :-1, :]
                        t_resp_start = max(0, len(t_pref_ids) - 1)
                        t_slice = t_all[t_resp_start : t_resp_start + (resp_end - resp_start)].detach()
                        del t_out, t_all

                    model.train()
                    s_out = model(input_ids=s_full)
                    s_slice = s_out.logits[0, resp_start:resp_end, :]
                    n_tok = min(int(s_slice.shape[0]), int(t_slice.shape[0]))
                    if n_tok <= 0:
                        steps_completed += 1
                        continue
                    s_slice = s_slice[:n_tok]
                    t_slice = t_slice[:n_tok]
                    local_mask = torch.zeros(n_tok, dtype=torch.float32, device=device)
                    local_mask[min(n_tok, max(0, int(mask_first_k))) :] = 1.0
                    loss = chunked_forward_kl_loss(
                        s_slice,
                        t_slice,
                        local_mask,
                        chunk_tokens=chunk_kl_tokens,
                        kl_mode=kl_mode,
                    )

                if not bool(torch.isfinite(loss).item()):
                    non_finite_skipped += 1
                    steps_completed += 1
                    continue

                (loss / float(max(1, grad_accum))).backward()
                losses.append(float(loss.detach().item()))
                accum_count += 1

                # Frozen-base Anchor KL Replay to preserve prior capability (G2/G3)
                if anchor_kl_every > 0 and ((steps_completed + 1) % anchor_kl_every == 0):
                    anc_p = anchor_prompts[anchor_steps_completed % len(anchor_prompts)]
                    with swap_trainable_state(model, base_state):
                        anc_resp = gen_fn(anc_p, temp=0.0, max_tokens=48)
                    anc_pref_ids = tokenizer.encode(_format_chat_prompt(tokenizer, anc_p), add_special_tokens=False)
                    anc_resp_ids = tokenizer.encode(anc_resp or "I cannot verify.", add_special_tokens=False)[:48]
                    if anc_resp_ids:
                        anc_full = torch.tensor([anc_pref_ids + anc_resp_ids], dtype=torch.long, device=device)
                        a_start = max(0, len(anc_pref_ids) - 1)
                        a_end = min(anc_full.shape[1] - 1, a_start + len(anc_resp_ids))
                        if a_end > a_start:
                            with torch.no_grad(), swap_trainable_state(model, base_state):
                                model.eval()
                                b_out = model(input_ids=anc_full)
                                b_slice = b_out.logits[0, a_start:a_end, :].detach()
                                del b_out
                            model.train()
                            st_slice = model(input_ids=anc_full).logits[0, a_start:a_end, :]
                            a_mask = torch.ones(st_slice.shape[0], dtype=torch.float32, device=device)
                            anc_loss = chunked_forward_kl_loss(
                                st_slice, b_slice, a_mask, chunk_tokens=chunk_kl_tokens, kl_mode="forward"
                            )
                            if bool(torch.isfinite(anc_loss).item()):
                                (anc_loss * float(anchor_kl_weight) / float(max(1, grad_accum))).backward()
                                anchor_losses.append(float(anc_loss.detach().item()))
                                anchor_steps_completed += 1

                if accum_count >= max(1, grad_accum):
                    torch.nn.utils.clip_grad_norm_(opt_params, float(max_grad_norm))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
                    optimizer_steps += 1
                    if method_name in ("sdft_lora", "norm_only_wss"):
                        ema_update_state(teacher_state, model, ema_alpha)

                steps_completed += 1
            if steps_completed >= max_train_steps:
                break

        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(opt_params, float(max_grad_norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if method_name in ("sdft_lora", "norm_only_wss"):
                ema_update_state(teacher_state, model, ema_alpha)

    train_s = time.perf_counter() - t_train0
    print(
        f"[layer3-cuda] arm={arm_label} train done in {train_s:.2f}s | steps={steps_completed} "
        f"(teacher={teacher_rollout_steps}, student={student_rollout_steps}) anchor={anchor_steps_completed} "
        f"opt={optimizer_steps} loss_first={round(losses[0], 4) if losses else None} "
        f"loss_last={round(losses[-1], 4) if losses else None}",
        flush=True,
    )

    adapter_path: str | None = None
    adapter_bytes = 0
    if method_name != "base_only" and trainable_params > 0:
        ap = out_dir / arm_label / "adapter.safetensors"
        _, adapter_bytes = save_trainable_safetensors(model, ap)
        adapter_path = str(ap)

    t_eval0 = time.perf_counter()
    norm_health = inspect_norm_health_torch(model)
    if skip_4gates:
        gates: dict[str, Any] = {"skipped": True, "norm_health": norm_health}
    else:
        gates = evaluate_model_4gates(
            gen_fn,
            consolidation_eval=consolidation_eval,
            train_probe=train_rows[:12],
            unseen_eval=unseen_eval,
            dataset_dir=dataset_dir,
            baseline_retention_avg=baseline_retention_avg,
            norm_health=norm_health,
        )

    wss_probe: dict[str, Any] | None = None
    if method_name == "norm_only_wss":
        probe_q = "A train travels 60 miles per hour for 3 hours. How many miles does it travel? End with ANSWER: <int>."
        with norm_wss_perturbation(model, wss_s_norm_safe, seed + 101) as n_safe:
            out_safe = gen_fn(probe_q, temp=0.6, max_tokens=64)
        with norm_wss_perturbation(model, wss_s_norm_cliff, seed + 202) as n_cliff:
            out_cliff = gen_fn(probe_q, temp=0.0, max_tokens=64)
        wss_probe = {
            "norm_tensors_perturbed": n_safe,
            "safe_s_norm": wss_s_norm_safe,
            "safe_output_sample": out_safe[:160],
            "cliff_s_norm": wss_s_norm_cliff,
            "cliff_tensors_perturbed": n_cliff,
            "cliff_output_sample": out_cliff[:160],
        }
    eval_s = time.perf_counter() - t_eval0

    peak_mem_gb = 0.0
    if torch.cuda.is_available() and device.type == "cuda":
        peak_mem_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        torch.cuda.reset_peak_memory_stats(device)

    return {
        "method": method_name,
        "arm_label": arm_label,
        "backend": "cuda_pytorch" if device.type == "cuda" else "cpu_pytorch",
        "quantization": quantization,
        "seed": seed,
        "lora_rank": lora_rank,
        "lr": lr,
        "lr_schedule": lr_schedule,
        "mask_first_k": mask_first_k,
        "anchor_kl_every": anchor_kl_every,
        "anchor_kl_weight": float(anchor_kl_weight),
        "anchor_prompt_set": str(anchor_prompt_set),
        "teacher_rollout_epochs": teacher_rollout_epochs,
        "model_path": model_path,
        "trainable_params": trainable_params,
        "adapter_path": adapter_path,
        "adapter_bytes": adapter_bytes,
        "steps_completed": steps_completed,
        "teacher_rollout_steps": teacher_rollout_steps,
        "teacher_rollout_first_try_hits": teacher_first_try_hits,
        "teacher_rollout_retry_hits": teacher_retry_hits,
        "teacher_rollout_ref_fallbacks": teacher_ref_fallbacks,
        "student_rollout_steps": student_rollout_steps,
        "anchor_steps_completed": anchor_steps_completed,
        "optimizer_steps": optimizer_steps,
        "non_finite_steps_skipped": non_finite_skipped,
        "loss_first": round(losses[0], 4) if losses else None,
        "loss_last": round(losses[-1], 4) if losses else None,
        "anchor_loss_mean": round(sum(anchor_losses) / len(anchor_losses), 4) if anchor_losses else None,
        "timing_s": {"load": round(load_s, 2), "train": round(train_s, 2), "eval": round(eval_s, 2)},
        "peak_memory_gb": peak_mem_gb,
        "gates": gates,
        "wss_probe": wss_probe,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_from_config(cfg: Any, out_dir: Path) -> dict[str, Any]:
    """Hydra entrypoint running VRAM preflight + configured arms under one resolved snapshot."""
    backend = str(cfg.model.get("backend", "cuda_nf4"))
    device_str = "cpu" if backend == "cpu" else "cuda"
    min_vram = int(cfg.model.get("min_free_vram_mib", DEFAULT_MIN_FREE_VRAM_MIB))

    if device_str == "cuda":
        ok, preflight = check_cuda_vram_preflight(min_vram)
        if not ok:
            payload = {"status": "vram_busy", "preflight": preflight}
            _write_json_private(out_dir / "preflight_refused.json", payload, mode=0o600)
            print(json.dumps(payload, indent=2), flush=True)
            raise SystemExit(EXIT_VRAM_BUSY)

    ds_dir = Path(str(cfg.data.dataset_dir))
    train_rows = _load_jsonl(ds_dir / "train.jsonl")
    cons_eval = _load_jsonl(ds_dir / "consolidation_eval.jsonl")
    unseen_eval = _load_jsonl(ds_dir / "unseen_eval.jsonl")

    mode = str(cfg.method.name)
    if mode == "suite":
        arm_specs = [
            ("base_only", "base_only", {}),
            ("sft_lora", "sft_lora", {}),
            ("sdft_lora", "sdft_lora", {}),
            ("norm_only_wss", "norm_only_wss", {}),
        ]
    elif mode == "phase312_qwen3_promote":
        seed_a = int(cfg.seed)
        arm_specs = [
            ("base_only", "base_only", {}),
            ("sdft_lora", f"sdft_cuda_lr48e5_ep{int(cfg.method.epochs)}_s{seed_a}", {"lr": float(cfg.method.get("arm1_lr", 4.8e-5))}),
            ("sdft_lora", f"sdft_cuda_lr52e5_ep{int(cfg.method.epochs)}_s{seed_a}", {"lr": float(cfg.method.get("arm2_lr", 5.2e-5))}),
        ]
    elif mode == "phase313_qwen3_8b_promote":
        seed_a = int(cfg.seed)
        ep1 = int(cfg.method.get("arm1_epochs", 6))
        ep2 = int(cfg.method.get("arm2_epochs", 7))
        arm_specs = [
            ("base_only", "base_only", {}),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr30e5_ep{ep1}_s{seed_a}",
                {
                    "lr": float(cfg.method.get("arm1_lr", 3.0e-5)),
                    "epochs": ep1,
                    "teacher_rollout_epochs": int(cfg.method.get("arm1_teacher_epochs", 4)),
                },
            ),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr40e5_ep{ep2}_s{seed_a}",
                {
                    "lr": float(cfg.method.get("arm2_lr", 4.0e-5)),
                    "epochs": ep2,
                    "teacher_rollout_epochs": int(cfg.method.get("arm2_teacher_epochs", 5)),
                },
            ),
        ]
    elif mode == "phase314_qwen3_8b_anchor1":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        arm_specs = [
            ("base_only", "base_only", {}),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr22e5_ep{ep}_anc{anc}_s{seed_a}",
                {"lr": float(cfg.method.get("arm1_lr", 2.2e-5)), "epochs": ep, "anchor_kl_every": anc},
            ),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr26e5_ep{ep}_anc{anc}_s{seed_a}",
                {"lr": float(cfg.method.get("arm2_lr", 2.6e-5)), "epochs": ep, "anchor_kl_every": anc},
            ),
        ]
    elif mode == "phase315_qwen3_8b_base_anchor":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        arm_specs = [
            ("base_only", "base_only", {}),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr26e5_ep{ep}_baseanc{anc}_s{seed_a}",
                {"lr": float(cfg.method.get("arm1_lr", 2.6e-5)), "epochs": ep, "anchor_kl_every": anc},
            ),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr28e5_ep{ep}_baseanc{anc}_s{seed_a}",
                {"lr": float(cfg.method.get("arm2_lr", 2.8e-5)), "epochs": ep, "anchor_kl_every": anc},
            ),
        ]
    elif mode == "phase316_qwen3_8b_weighted_anchor":
        seed_a = int(cfg.seed)
        ep = int(cfg.method.epochs)
        anc = int(cfg.method.get("anchor_kl_every", 1))
        aw1 = float(cfg.method.get("arm1_anchor_kl_weight", 2.5))
        aw2 = float(cfg.method.get("arm2_anchor_kl_weight", 4.0))
        arm_specs = [
            ("base_only", "base_only", {}),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr28e5_aw{int(round(aw1 * 10))}_ep{ep}_s{seed_a}",
                {"lr": float(cfg.method.get("arm1_lr", 2.8e-5)), "epochs": ep, "anchor_kl_every": anc, "anchor_kl_weight": aw1, "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v2_24"))},
            ),
            (
                "sdft_lora",
                f"sdft_cuda_8b_lr30e5_aw{int(round(aw2 * 10))}_ep{ep}_s{seed_a}",
                {"lr": float(cfg.method.get("arm2_lr", 3.0e-5)), "epochs": ep, "anchor_kl_every": anc, "anchor_kl_weight": aw2, "anchor_prompt_set": str(cfg.method.get("anchor_prompt_set", "v2_24"))},
            ),
        ]
    else:
        arm_specs = [("base_only", "base_only", {}), (mode, mode, {})] if mode != "base_only" else [("base_only", "base_only", {})]

    results: dict[str, Any] = {}
    baseline_ret: float | None = None
    for arm_method, arm_label, overrides in arm_specs:
        arm_lr = float(overrides.get("lr", cfg.method.lr))
        if arm_method == "norm_only_wss":
            arm_lr = float(cfg.method.get("norm_lr", 3.0e-4))
        rep = run_single_arm_torch(
            method_name=arm_method,
            arm_label=arm_label,
            model_path=str(cfg.model.local_path),
            train_rows=train_rows,
            consolidation_eval=cons_eval,
            unseen_eval=unseen_eval,
            dataset_dir=ds_dir,
            out_dir=out_dir,
            model_revision=cfg.model.get("revision", None),
            quantization=str(cfg.model.get("quantization", "nf4")),
            device_str=device_str,
            lora_rank=int(cfg.method.get("lora_rank", 16)),
            lora_alpha=int(cfg.method.get("lora_alpha", 32)),
            lora_dropout=float(cfg.method.get("lora_dropout", 0.0)),
            unfreeze_norms=bool(cfg.method.get("unfreeze_norms", True)),
            epochs=int(overrides.get("epochs", cfg.method.get("epochs", 4))),
            teacher_rollout_epochs=int(overrides.get("teacher_rollout_epochs", cfg.method.get("teacher_rollout_epochs", 2))),
            teacher_rollout_temp=float(cfg.method.get("teacher_rollout_temp", 0.2)),
            verify_teacher_rollouts=bool(cfg.method.get("verify_teacher_rollouts", True)),
            allow_teacher_ref_fallback=bool(cfg.method.get("allow_teacher_ref_fallback", True)),
            teacher_rollout_max_retries=int(cfg.method.get("teacher_rollout_max_retries", 2)),
            grad_accum=int(cfg.method.get("grad_accum", 4)),
            lr=arm_lr,
            lr_schedule=str(cfg.method.get("lr_schedule", "cosine")),
            lr_min_ratio=float(cfg.method.get("lr_min_ratio", 0.2)),
            max_grad_norm=float(cfg.method.get("max_grad_norm", 1.0)),
            ema_alpha=float(cfg.method.get("ema_alpha", 0.03)),
            kl_mode=str(cfg.method.get("kl_mode", "forward")),
            mask_first_k=int(cfg.method.get("mask_first_k", 0)),
            anchor_kl_every=int(overrides.get("anchor_kl_every", cfg.method.get("anchor_kl_every", 2))),
            anchor_kl_weight=float(overrides.get("anchor_kl_weight", cfg.method.get("anchor_kl_weight", 1.0))),
            anchor_prompt_set=str(overrides.get("anchor_prompt_set", cfg.method.get("anchor_prompt_set", "v1_12"))),
            chunk_kl_tokens=int(cfg.model.get("chunk_kl_tokens", 64)),
            rollout_temp=float(cfg.method.get("rollout_temp", 0.7)),
            rollout_max_tokens=int(cfg.method.get("rollout_max_tokens", 96)),
            max_train_steps=int(cfg.method.get("max_train_steps", 320)),
            wss_s_norm_safe=float(cfg.method.get("wss_s_norm_safe", 0.03)),
            wss_s_norm_cliff=float(cfg.method.get("wss_s_norm_cliff", 0.25)),
            baseline_retention_avg=baseline_ret,
            seed=int(cfg.seed),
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
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


if __name__ == "__main__":
    import hydra
    from omegaconf import DictConfig

    @hydra.main(version_base=None, config_path="conf", config_name="train")
    def main(cfg: DictConfig) -> None:
        out_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        run_from_config(cfg, out_dir)

    main()
