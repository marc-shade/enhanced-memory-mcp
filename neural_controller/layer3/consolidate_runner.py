#!/usr/bin/env python3
"""End-to-end fail-closed runner for scheduled or manual Layer 3 continual consolidation.

Orchestrates:
  1. Global Fleet HALT (`~/.local/state/phoenix/HALT`) and Layer 3 kill-switch (`LAYER3_DISABLE`) checks.
  2. CUDA GPU VRAM preflight (`check_cuda_vram_preflight`, exits `75` if `kev-server` holds VRAM).
  3. Hydra-managed training via `train_mlx_hydra.py` or `train_cuda_hydra.py` using an explicit
     Python interpreter (never bare `python3`, per Multi-Python Policy).
  4. Automatic `adapter_registry.register_all_run_arms()` recording every candidate with SHA-256
     and 4-gate verification, plus optional `--auto-promote` (fail-closed: only promotes if all 4
     pre-registered gates pass).
  5. Optional cluster sync via `ops/sync_neural_cluster.py --push`.

Security: zero `shell=True`, zero pickle, zero direct AI provider SDK imports.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_controller.layer3.adapter_registry import register_all_run_arms  # noqa: E402
from neural_controller.layer3.adapter_serving import is_layer3_serving_disabled  # noqa: E402
from neural_controller.layer3.train_cuda_hydra import (  # noqa: E402
    DEFAULT_MIN_FREE_VRAM_MIB,
    EXIT_VRAM_BUSY,
    check_cuda_vram_preflight,
)


def build_trainer_argv(
    *,
    python_bin: str,
    backend: str,
    model_cfg: str,
    method_cfg: str,
    dataset_dir: Path,
    run_dir: Path,
    seed: int,
    extra_overrides: list[str] | None = None,
) -> list[str]:
    """Construct exact shell=False argv for MLX or CUDA Hydra trainer."""
    if backend == "mlx":
        trainer = ROOT / "neural_controller" / "layer3" / "train_mlx_hydra.py"
    elif backend in ("cuda", "cpu"):
        trainer = ROOT / "neural_controller" / "layer3" / "train_cuda_hydra.py"
    else:
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'mlx', 'cuda', or 'cpu')")

    argv = [
        str(python_bin),
        str(trainer),
        f"model={model_cfg}",
        f"method={method_cfg}",
        f"seed={int(seed)}",
        f"data.dataset_dir={dataset_dir}",
        f"hydra.run.dir={run_dir}",
    ]
    if backend == "cpu":
        argv.append("model.backend=cpu")
    for ov in extra_overrides or []:
        if ov.strip():
            argv.append(ov.strip())
    return argv


def run_consolidation_pipeline(
    *,
    backend: str,
    python_bin: str,
    model_cfg: str,
    method_cfg: str,
    dataset_dir: Path,
    out_root: Path,
    seed: int = 137,
    min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
    auto_promote: bool = False,
    sync_cluster: bool = False,
    sync_peers: str = "mac-studio,ai-lab,fedora",
    dry_run: bool = False,
    state_dir: Path | str | None = None,
    extra_overrides: list[str] | None = None,
    runner=subprocess.run,
    vram_checker=check_cuda_vram_preflight,
) -> tuple[int, dict[str, Any]]:
    """Run fail-closed preflight, training, candidate registration, and optional promotion/sync."""
    disabled, why = is_layer3_serving_disabled(state_dir=state_dir)
    if disabled:
        return 0, {"status": "halted_or_disabled", "reason": why}

    vram_info: dict[str, Any] | None = None
    if backend == "cuda":
        ok, vram_info = vram_checker(int(min_free_vram_mib))
        if not ok:
            return EXIT_VRAM_BUSY, {"status": "vram_busy", "preflight": vram_info}

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = out_root / f"run_{stamp}_{backend}_{method_cfg}"
    argv = build_trainer_argv(
        python_bin=python_bin,
        backend=backend,
        model_cfg=model_cfg,
        method_cfg=method_cfg,
        dataset_dir=dataset_dir,
        run_dir=run_dir,
        seed=seed,
        extra_overrides=extra_overrides,
    )

    if dry_run:
        return 0, {
            "status": "dry_run_ready",
            "backend": backend,
            "run_dir": str(run_dir),
            "argv": argv,
            "vram_preflight": vram_info,
            "auto_promote": bool(auto_promote),
            "sync_cluster": bool(sync_cluster),
        }

    if not dataset_dir.is_dir():
        return 2, {"status": "missing_dataset_dir", "dataset_dir": str(dataset_dir)}

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = runner(argv, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        return int(proc.returncode), {
            "status": "trainer_failed",
            "returncode": int(proc.returncode),
            "run_dir": str(run_dir),
            "argv": argv,
        }

    reg_summary = register_all_run_arms(
        run_dir,
        auto_promote=bool(auto_promote),
        state_dir=state_dir,
    )

    sync_result: dict[str, Any] | None = None
    if sync_cluster:
        sync_script = ROOT / "ops" / "sync_neural_cluster.py"
        if sync_script.is_file():
            sproc = runner(
                [sys.executable, str(sync_script), "--sync-peers", str(sync_peers)],
                cwd=str(ROOT),
                check=False,
            )
            sync_result = {"returncode": int(sproc.returncode), "peers": str(sync_peers)}
        else:
            sync_result = {"skipped": "sync_neural_cluster.py_not_found"}

    return 0, {
        "status": "completed",
        "backend": backend,
        "run_dir": str(run_dir),
        "vram_preflight": vram_info,
        "registration": reg_summary,
        "cluster_sync": sync_result,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("mlx", "cuda", "cpu"), required=True)
    ap.add_argument("--python-bin", required=True, help="Explicit interpreter path (e.g. /data/venvs/em-layer3/bin/python)")
    ap.add_argument("--model", required=True, help="Hydra model config name (e.g. qwen3_4b_bf16 or qwen3_8b_nf4)")
    ap.add_argument("--method", required=True, help="Hydra method config name (e.g. phase312_qwen3_promote)")
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=137)
    ap.add_argument("--min-free-vram-mib", type=int, default=DEFAULT_MIN_FREE_VRAM_MIB)
    ap.add_argument("--auto-promote", action="store_true")
    ap.add_argument("--sync-cluster", action="store_true")
    ap.add_argument("--sync-peers", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--override", action="append", default=[], help="Additional Hydra override (repeatable)")

    args = ap.parse_args(argv)
    rc, payload = run_consolidation_pipeline(
        backend=args.backend,
        python_bin=args.python_bin,
        model_cfg=args.model,
        method_cfg=args.method,
        dataset_dir=Path(args.dataset_dir).expanduser(),
        out_root=Path(args.out_root).expanduser(),
        seed=args.seed,
        min_free_vram_mib=args.min_free_vram_mib,
        auto_promote=bool(args.auto_promote),
        sync_cluster=bool(args.sync_cluster),
        sync_peers=str(args.sync_peers),
        dry_run=bool(args.dry_run),
        state_dir=args.state_dir,
        extra_overrides=list(args.override or []),
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
