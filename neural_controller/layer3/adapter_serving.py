#!/usr/bin/env python3
"""Fail-closed inference loader and CLI for promoted Layer 3 `.safetensors` adapters.

Serves ONLY an adapter currently marked `active_adapter_id` in `layer3_registry.json`
after independently verifying:
  1. Neither global Fleet HALT nor the `LAYER3_DISABLE` kill switch is active.
  2. The active candidate has `eligible_for_promotion == True` and `all_gates_passed == True`.
  3. The `.safetensors` file exists on disk and its live SHA-256 matches `adapter_sha256`.
  4. The run's resolved `.hydra/config.yaml` exists and supplies model/LoRA architecture.
  5. Every loaded tensor key matches the reconstructed trainable parameter set (zero missing,
     zero unexpected) and all loaded norm weights remain finite.

Security: zero pickle, zero direct AI provider SDK imports, zero `shell=True`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_controller.layer3.adapter_registry import (  # noqa: E402
    REGISTRY_FILENAME,
    _load_registry,
    _resolve_state_dir,
    _sha256_file,
    is_entry_gate_eligible,
)

DEFAULT_LORA_KEYS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _fleet_halt_path() -> Path:
    env = os.environ.get("PHOENIX_FLEET_HALT_FILE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "state" / "phoenix" / "HALT"


def is_layer3_serving_disabled(*, state_dir: Path | str | None = None) -> tuple[bool, str | None]:
    """Fail-closed check for global Fleet HALT or Layer 3 kill switch."""
    if os.environ.get("EM_LAYER3_DISABLE", "").strip().lower() in ("1", "true", "yes", "on"):
        return True, "env:EM_LAYER3_DISABLE"
    halt_file = _fleet_halt_path()
    if halt_file.exists():
        return True, f"fleet_halt:{halt_file}"
    sdir = _resolve_state_dir(state_dir)
    if (sdir / "LAYER3_DISABLE").exists():
        return True, f"kill_switch:{sdir / 'LAYER3_DISABLE'}"
    return False, None


def _load_hydra_snapshot(path_raw: str | None) -> dict[str, Any] | None:
    if not path_raw:
        return None
    p = Path(path_raw).expanduser()
    if not p.is_file():
        return None
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def resolve_active_adapter(
    *,
    state_dir: Path | str | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Resolve and independently verify the currently promoted Layer 3 adapter."""
    disabled, why = is_layer3_serving_disabled(state_dir=state_dir)
    if disabled:
        return {"ready": False, "reason": why, "active_adapter_id": None}

    sdir = _resolve_state_dir(state_dir)
    reg_path = sdir / REGISTRY_FILENAME
    if not reg_path.is_file():
        return {"ready": False, "reason": "registry_missing", "active_adapter_id": None}
    try:
        reg = _load_registry(sdir)
    except Exception as exc:
        return {"ready": False, "reason": f"registry_corrupt:{type(exc).__name__}", "active_adapter_id": None}

    active_id = reg.get("active_adapter_id")
    if not active_id:
        return {"ready": False, "reason": "no_active_adapter", "active_adapter_id": None}

    entry = (reg.get("candidates") or {}).get(active_id)
    if not isinstance(entry, dict):
        return {"ready": False, "reason": "active_candidate_not_found", "active_adapter_id": active_id}

    v2 = entry.get("v2_evaluation")
    metrics = (v2.get("metrics") if isinstance(v2, dict) else entry.get("metrics")) or {}
    if not is_entry_gate_eligible(entry):
        fail_reasons = (
            v2.get("v2_gate_fail_reasons")
            if isinstance(v2, dict)
            else (entry.get("gate_fail_reasons") or [])
        )
        return {
            "ready": False,
            "reason": "active_candidate_not_gate_eligible",
            "active_adapter_id": active_id,
            "gate_fail_reasons": fail_reasons,
        }

    adapter_raw = entry.get("adapter_path")
    adapter_path = Path(str(adapter_raw or "")).expanduser()
    if not adapter_path.is_file() or adapter_path.suffix != ".safetensors":
        return {"ready": False, "reason": "adapter_file_missing", "active_adapter_id": active_id}

    expected_sha = str(entry.get("adapter_sha256") or "")
    if verify_sha256:
        actual_sha = _sha256_file(adapter_path)
        if not expected_sha or actual_sha != expected_sha:
            return {
                "ready": False,
                "reason": "adapter_sha256_mismatch",
                "active_adapter_id": active_id,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
            }

    hydra_cfg = _load_hydra_snapshot(entry.get("hydra_config_path"))
    if hydra_cfg is None:
        return {"ready": False, "reason": "hydra_config_missing", "active_adapter_id": active_id}

    model_cfg = hydra_cfg.get("model") or {}
    method_cfg = hydra_cfg.get("method") or {}
    model_path = str(model_cfg.get("local_path") or "").strip()
    if not model_path:
        return {"ready": False, "reason": "hydra_model_path_missing", "active_adapter_id": active_id}

    lora_rank = int(entry.get("lora_rank") or method_cfg.get("lora_rank") or 16)
    lora_scale = float(method_cfg.get("lora_scale", 2.0))
    lora_alpha = int(method_cfg.get("lora_alpha", max(1, int(round(lora_rank * lora_scale)))))

    return {
        "ready": True,
        "reason": "verified",
        "active_adapter_id": active_id,
        "adapter_path": str(adapter_path),
        "adapter_sha256": expected_sha,
        "hydra_config_path": entry.get("hydra_config_path"),
        "backend": str(model_cfg.get("backend") or "mlx"),
        "quantization": str(model_cfg.get("quantization") or "none"),
        "model_path": model_path,
        "model_revision": model_cfg.get("revision"),
        "method": str(entry.get("method") or "sdft_lora"),
        "lora_rank": lora_rank,
        "lora_scale": lora_scale,
        "lora_alpha": lora_alpha,
        "unfreeze_norms": bool(method_cfg.get("unfreeze_norms", True)),
        "metrics": metrics,
    }


def load_active_torch_model(
    *,
    state_dir: Path | str | None = None,
    device_str: str = "auto",
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load frozen PyTorch backbone + SHA-256-verified `.safetensors` Layer 3 adapter."""
    import torch
    from safetensors.torch import load_file

    from neural_controller.layer3.train_cuda_hydra import (
        _load_backbone_and_attach,
        _make_generate_fn,
        inspect_norm_health_torch,
    )

    resolved = resolve_active_adapter(state_dir=state_dir, verify_sha256=True)
    if not resolved.get("ready"):
        raise RuntimeError(f"Layer 3 adapter serving refused (fail-closed): {resolved.get('reason')}")

    eff_device = ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    model, tokenizer, device, _ = _load_backbone_and_attach(
        resolved["model_path"],
        method_name=resolved["method"],
        quantization=resolved["quantization"],
        lora_rank=resolved["lora_rank"],
        lora_alpha=resolved["lora_alpha"],
        lora_dropout=0.0,
        unfreeze_norms=resolved["unfreeze_norms"],
        device_str=eff_device,
        model_revision=resolved.get("model_revision"),
    )

    tensors = load_file(resolved["adapter_path"], device="cpu")
    trainable_map = {n: p for n, p in model.named_parameters() if p.requires_grad}
    missing = sorted(set(trainable_map) - set(tensors))
    unexpected = sorted(set(tensors) - set(trainable_map))
    if missing or unexpected:
        raise ValueError(
            f"Adapter tensor key mismatch for {resolved['active_adapter_id']}: "
            f"missing={len(missing)} ({missing[:3]}), unexpected={len(unexpected)} ({unexpected[:3]})"
        )

    with torch.no_grad():
        for name, param in trainable_map.items():
            src = tensors[name]
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(
                    f"Adapter tensor shape mismatch on {name}: expected {tuple(param.shape)}, got {tuple(src.shape)}"
                )
            param.copy_(src.to(device=param.device, dtype=param.dtype))

    health = inspect_norm_health_torch(model)
    if int(health.get("non_finite_tensors", 0)) != 0:
        raise ValueError(f"Loaded adapter failed norm finiteness check: {health}")

    model.eval()
    gen_fn = _make_generate_fn(model, tokenizer, device)
    resolved["norm_health"] = health
    resolved["loaded_tensors"] = len(tensors)
    return model, tokenizer, gen_fn, resolved


def load_active_mlx_model(
    *,
    state_dir: Path | str | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load frozen MLX backbone + SHA-256-verified `.safetensors` Layer 3 adapter."""
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from neural_controller.layer3.qwen3_mlx_shim import register_qwen3_if_missing
    from neural_controller.layer3.train_mlx_hydra import (
        _collect_norm_health,
        _make_generate_fn,
        _resolve_local_model_path,
        _unfreeze_rmsnorm_layers,
    )

    resolved = resolve_active_adapter(state_dir=state_dir, verify_sha256=True)
    if not resolved.get("ready"):
        raise RuntimeError(f"Layer 3 adapter serving refused (fail-closed): {resolved.get('reason')}")

    local_dir = _resolve_local_model_path(resolved["model_path"])
    register_qwen3_if_missing()
    model, tok = mlx_lm.load(str(local_dir))
    model.freeze()

    method = resolved["method"]
    if method in ("sdft_lora", "sft_lora"):
        linear_to_lora_layers(
            model,
            len(model.layers),
            {
                "rank": int(resolved["lora_rank"]),
                "scale": float(resolved["lora_scale"]),
                "dropout": 0.0,
                "keys": list(DEFAULT_LORA_KEYS),
            },
        )
        if resolved["unfreeze_norms"]:
            _unfreeze_rmsnorm_layers(model)
    elif method == "norm_only_wss":
        _unfreeze_rmsnorm_layers(model)
    else:
        raise ValueError(f"Unsupported Layer 3 serving method: {method!r}")

    loaded = mx.load(resolved["adapter_path"])
    expected_map = {k: v for k, v in tree_flatten(model.trainable_parameters())}
    missing = sorted(set(expected_map) - set(loaded))
    unexpected = sorted(set(loaded) - set(expected_map))
    if missing or unexpected:
        raise ValueError(
            f"MLX adapter tensor key mismatch for {resolved['active_adapter_id']}: "
            f"missing={len(missing)} ({missing[:3]}), unexpected={len(unexpected)} ({unexpected[:3]})"
        )

    updates = []
    for k, target in expected_map.items():
        arr = loaded[k]
        if tuple(arr.shape) != tuple(target.shape):
            raise ValueError(f"MLX tensor shape mismatch on {k}: expected {target.shape}, got {arr.shape}")
        updates.append((k, arr.astype(target.dtype)))
    model.update(tree_unflatten(updates))
    mx.eval(model.parameters())

    health = _collect_norm_health(model)
    if int(health.get("non_finite_tensors", 0)) != 0:
        raise ValueError(f"Loaded MLX adapter failed norm finiteness check: {health}")

    gen_fn = _make_generate_fn(model, tok)
    resolved["norm_health"] = health
    resolved["loaded_tensors"] = len(loaded)
    return model, tok, gen_fn, resolved


def generate_with_active_adapter(
    prompt: str,
    *,
    state_dir: Path | str | None = None,
    temp: float = 0.0,
    max_tokens: int = 128,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Run one inference call through the verified active Layer 3 adapter."""
    resolved = resolve_active_adapter(state_dir=state_dir, verify_sha256=True)
    if not resolved.get("ready"):
        return {"ok": False, "reason": resolved.get("reason"), "active_adapter_id": resolved.get("active_adapter_id")}

    backend = str(resolved.get("backend") or "mlx").lower()
    if backend == "mlx":
        _, _, gen_fn, meta = load_active_mlx_model(state_dir=state_dir)
    else:
        _, _, gen_fn, meta = load_active_torch_model(state_dir=state_dir, device_str=device_str)

    text = gen_fn(prompt, temp=float(temp), max_tokens=int(max_tokens))
    return {
        "ok": True,
        "active_adapter_id": meta["active_adapter_id"],
        "adapter_sha256": meta["adapter_sha256"],
        "backend": backend,
        "loaded_tensors": meta["loaded_tensors"],
        "response": text,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("verify")
    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--temp", type=float, default=0.0)
    p_gen.add_argument("--max-tokens", type=int, default=128)
    p_gen.add_argument("--device", default="auto")

    args = ap.parse_args(argv)
    if args.cmd == "status":
        out = resolve_active_adapter(state_dir=args.state_dir, verify_sha256=False)
    elif args.cmd == "verify":
        out = resolve_active_adapter(state_dir=args.state_dir, verify_sha256=True)
    else:
        out = generate_with_active_adapter(
            args.prompt,
            state_dir=args.state_dir,
            temp=args.temp,
            max_tokens=args.max_tokens,
            device_str=args.device,
        )
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out.get("ready") or out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
