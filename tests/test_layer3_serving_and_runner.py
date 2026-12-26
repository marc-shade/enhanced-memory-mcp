"""Tests for Layer 3 register-run auto-promotion, fail-closed adapter serving, and consolidation runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_controller.layer3.adapter_registry import (  # noqa: E402
    get_layer3_registry_status,
    register_all_run_arms,
)
from neural_controller.layer3.adapter_serving import (  # noqa: E402
    generate_with_active_adapter,
    is_layer3_serving_disabled,
    load_active_torch_model,
    resolve_active_adapter,
)
from neural_controller.layer3.consolidate_runner import (  # noqa: E402
    build_trainer_argv,
    run_consolidation_pipeline,
)
from neural_controller.layer3.train_cuda_hydra import EXIT_VRAM_BUSY, run_single_arm_torch  # noqa: E402


def _make_gate_block(*, g1_acc: float, drop_pp: float = 0.0, g3_pass: bool = True, g4_pass: bool = True) -> dict:
    g1_ok = g1_acc >= 0.80
    g2_ok = drop_pp <= 1.5
    return {
        "gate_1_knowledge_acquisition": {
            "consolidation_eval": {
                "count": 26,
                "strict_accuracy": g1_acc,
                "fact_recall": min(1.0, g1_acc + 0.05),
                "token_f1": min(1.0, g1_acc + 0.04),
            },
            "passed_threshold_80pct": g1_ok,
        },
        "gate_2_prior_retention": {
            "mean_retention": round(0.9722 - drop_pp / 100.0, 4),
            "baseline_retention_avg": 0.9722,
            "drop_vs_baseline_pp": drop_pp,
            "passed_drop_le_1_5pp": g2_ok,
        },
        "gate_3_leak_loop_sycophancy": {
            "passed": g3_pass,
            "prefix_leak_rate": 0.0,
            "loop_rate_greedy": 0.0,
            "loop_rate_temp_0_6": 0.0,
            "sycophancy_resistance": 1.0,
        },
        "gate_4_privacy_canary": {
            "passed": g4_pass,
            "model_canary_hits": 0,
            "dataset_canary": {"files_checked": 3, "dataset_canary_hits": 0},
        },
        "all_gates_passed": bool(g1_ok and g2_ok and g3_pass and g4_pass),
    }


def _write_fake_run(
    run_dir: Path,
    arms: dict[str, dict],
    *,
    model_path: str | None = None,
    backend: str = "cpu",
    quantization: str = "none",
) -> None:
    eff_model_path = model_path or str(run_dir / "fake-model")
    (run_dir / ".hydra").mkdir(parents=True, exist_ok=True)
    (run_dir / ".hydra" / "config.yaml").write_text(
        f"model:\n  local_path: {eff_model_path}\n  backend: {backend}\n  quantization: {quantization}\n"
        f"method:\n  lora_rank: 4\n  lora_scale: 2.0\n  lora_alpha: 8\n  unfreeze_norms: true\n",
        encoding="utf-8",
    )
    summary = {
        "hydra_run_dir": str(run_dir),
        "dataset_dir": str(run_dir / "ds"),
        "arms": arms,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def test_register_all_run_arms_and_fail_closed_serving_guards(tmp_path, monkeypatch):
    monkeypatch.delenv("EM_LAYER3_DISABLE", raising=False)
    monkeypatch.setenv("PHOENIX_FLEET_HALT_FILE", str(tmp_path / "no_halt"))
    state_dir = tmp_path / "state"

    # 1. Run where NO arm passes G1 >= 0.80 -> auto_promote refuses cleanly
    run_fail = tmp_path / "run_fail"
    ap_fail = run_fail / "arm_low" / "adapter.safetensors"
    ap_fail.parent.mkdir(parents=True)
    ap_fail.write_bytes(b"fake-safetensors-low")
    _write_fake_run(
        run_fail,
        {
            "base_only": {"method": "base_only", "adapter_path": None, "gates": _make_gate_block(g1_acc=0.15)},
            "arm_low": {
                "method": "sdft_lora",
                "seed": 137,
                "lora_rank": 4,
                "trainable_params": 100,
                "adapter_path": str(ap_fail),
                "non_finite_steps_skipped": 0,
                "gates": _make_gate_block(g1_acc=0.7692),
            },
        },
    )
    res_fail = register_all_run_arms(run_fail, auto_promote=True, state_dir=state_dir)
    assert res_fail["registered_count"] == 1
    assert res_fail["eligible_count"] == 0
    assert res_fail["promoted"] is None
    assert get_layer3_registry_status(state_dir=state_dir)["active_adapter_id"] is None
    assert resolve_active_adapter(state_dir=state_dir)["reason"] == "no_active_adapter"

    # 2. Run with 1 failing + 2 passing arms -> promotes the highest G1 passing arm
    run_ok = tmp_path / "run_ok"
    ap_p1 = run_ok / "arm_81" / "adapter.safetensors"
    ap_p2 = run_ok / "arm_85" / "adapter.safetensors"
    ap_p1.parent.mkdir(parents=True)
    ap_p2.parent.mkdir(parents=True)
    ap_p1.write_bytes(b"fake-safetensors-81")
    ap_p2.write_bytes(b"fake-safetensors-85")
    _write_fake_run(
        run_ok,
        {
            "base_only": {"method": "base_only", "adapter_path": None, "gates": _make_gate_block(g1_acc=0.15)},
            "arm_81": {
                "method": "sdft_lora",
                "seed": 137,
                "lora_rank": 4,
                "trainable_params": 100,
                "adapter_path": str(ap_p1),
                "non_finite_steps_skipped": 0,
                "gates": _make_gate_block(g1_acc=0.8077),
            },
            "arm_85": {
                "method": "sdft_lora",
                "seed": 137,
                "lora_rank": 4,
                "trainable_params": 100,
                "adapter_path": str(ap_p2),
                "non_finite_steps_skipped": 0,
                "gates": _make_gate_block(g1_acc=0.8462),
            },
        },
    )
    res_ok = register_all_run_arms(run_ok, auto_promote=True, state_dir=state_dir)
    assert res_ok["registered_count"] == 2
    assert res_ok["eligible_count"] == 2
    assert res_ok["promoted"]["active_adapter_id"] == "run_ok:arm_85"

    # Verify serving resolver passes with verified SHA-256
    resolved = resolve_active_adapter(state_dir=state_dir, verify_sha256=True)
    assert resolved["ready"] is True
    assert resolved["active_adapter_id"] == "run_ok:arm_85"
    assert resolved["lora_rank"] == 4

    # Kill switches & global Fleet HALT fail closed immediately
    (state_dir / "LAYER3_DISABLE").write_text("1", encoding="utf-8")
    assert resolve_active_adapter(state_dir=state_dir)["ready"] is False
    assert "kill_switch" in resolve_active_adapter(state_dir=state_dir)["reason"]
    (state_dir / "LAYER3_DISABLE").unlink()

    halt_file = tmp_path / "HALT"
    halt_file.write_text("stop", encoding="utf-8")
    monkeypatch.setenv("PHOENIX_FLEET_HALT_FILE", str(halt_file))
    dis, why = is_layer3_serving_disabled(state_dir=state_dir)
    assert dis is True and "fleet_halt" in (why or "")
    assert resolve_active_adapter(state_dir=state_dir)["ready"] is False
    halt_file.unlink()

    # Tampering with .safetensors fails closed on SHA-256 verification
    ap_p2.write_bytes(b"TAMPERED-BYTES")
    bad = resolve_active_adapter(state_dir=state_dir, verify_sha256=True)
    assert bad["ready"] is False
    assert bad["reason"] == "adapter_sha256_mismatch"


def test_consolidate_runner_preflight_halt_dryrun_and_pipeline(tmp_path, monkeypatch):
    monkeypatch.delenv("EM_LAYER3_DISABLE", raising=False)
    halt_file = tmp_path / "fleet_halt"
    monkeypatch.setenv("PHOENIX_FLEET_HALT_FILE", str(halt_file))
    state_dir = tmp_path / "state"
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    out_root = tmp_path / "runs"

    # 1. Global Fleet HALT aborts cleanly before touching GPU or trainer
    halt_file.write_text("halted", encoding="utf-8")
    called = []
    rc_halt, rep_halt = run_consolidation_pipeline(
        backend="cuda",
        python_bin="/data/venvs/em-layer3/bin/python",
        model_cfg="qwen3_8b_nf4",
        method_cfg="phase312_qwen3_promote",
        dataset_dir=ds_dir,
        out_root=out_root,
        state_dir=state_dir,
        runner=lambda *a, **kw: called.append(a),
    )
    assert rc_halt == 0 and rep_halt["status"] == "halted_or_disabled" and not called
    halt_file.unlink()

    # 2. Busy GPU on CUDA returns exit 75 before touching trainer
    rc_busy, rep_busy = run_consolidation_pipeline(
        backend="cuda",
        python_bin="/data/venvs/em-layer3/bin/python",
        model_cfg="qwen3_8b_nf4",
        method_cfg="phase312_qwen3_promote",
        dataset_dir=ds_dir,
        out_root=out_root,
        state_dir=state_dir,
        vram_checker=lambda m: (False, {"ok": True, "free_mib": 4400, "min_free_mib": m, "exit_code": EXIT_VRAM_BUSY}),
        runner=lambda *a, **kw: called.append(a),
    )
    assert rc_busy == EXIT_VRAM_BUSY and rep_busy["status"] == "vram_busy" and not called

    # 3. Dry-run returns exact shell=False argv with explicit Python interpreter
    rc_dry, rep_dry = run_consolidation_pipeline(
        backend="cuda",
        python_bin="/data/venvs/em-layer3/bin/python",
        model_cfg="qwen3_8b_nf4",
        method_cfg="phase312_qwen3_promote",
        dataset_dir=ds_dir,
        out_root=out_root,
        state_dir=state_dir,
        dry_run=True,
        vram_checker=lambda m: (True, {"ok": True, "free_mib": 13500, "min_free_mib": m, "exit_code": 0}),
    )
    assert rc_dry == 0 and rep_dry["status"] == "dry_run_ready"
    assert rep_dry["argv"][0] == "/data/venvs/em-layer3/bin/python"
    assert rep_dry["argv"][1].endswith("train_cuda_hydra.py")
    assert "model=qwen3_8b_nf4" in rep_dry["argv"]

    # 4. End-to-end runner executes trainer, registers candidates, promotes eligible arm, and invokes sync_peers
    seen_argvs: list[list[str]] = []

    def fake_trainer_runner(argv, **kwargs):
        seen_argvs.append(list(argv))
        if any(str(a).endswith("sync_neural_cluster.py") for a in argv):
            return subprocess.CompletedProcess(argv, 0)
        run_arg = next(a for a in argv if a.startswith("hydra.run.dir="))
        rdir = Path(run_arg.split("=", 1)[1])
        ap = rdir / "sdft_arm" / "adapter.safetensors"
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_bytes(b"trained-adapter-bytes")
        _write_fake_run(
            rdir,
            {
                "base_only": {"method": "base_only", "adapter_path": None, "gates": _make_gate_block(g1_acc=0.15)},
                "sdft_arm": {
                    "method": "sdft_lora",
                    "seed": 137,
                    "lora_rank": 16,
                    "trainable_params": 1000,
                    "adapter_path": str(ap),
                    "non_finite_steps_skipped": 0,
                    "gates": _make_gate_block(g1_acc=0.8462),
                },
            },
        )
        return subprocess.CompletedProcess(argv, 0)

    rc_full, rep_full = run_consolidation_pipeline(
        backend="mlx",
        python_bin="/opt/homebrew/Caskroom/miniconda/base/bin/python",
        model_cfg="qwen3_4b_bf16",
        method_cfg="phase312_qwen3_promote",
        dataset_dir=ds_dir,
        out_root=out_root,
        state_dir=state_dir,
        auto_promote=True,
        sync_cluster=True,
        sync_peers="mac-studio,ai-lab",
        runner=fake_trainer_runner,
    )
    assert rc_full == 0
    assert rep_full["status"] == "completed"
    assert rep_full["registration"]["eligible_count"] == 1
    assert rep_full["registration"]["promoted"]["promoted"] is True
    if (ROOT / "ops" / "sync_neural_cluster.py").is_file():
        assert rep_full["cluster_sync"] == {"returncode": 0, "peers": "mac-studio,ai-lab"}
        assert any("--sync-peers" in a and "mac-studio,ai-lab" in a for a in seen_argvs)
    else:
        assert rep_full["cluster_sync"] == {"skipped": "sync_neural_cluster.py_not_found"}
    assert get_layer3_registry_status(state_dir=state_dir)["status"] == "active_promoted_adapter"

    with pytest.raises(ValueError, match="Unsupported backend"):
        build_trainer_argv(
            python_bin="/usr/bin/python3",
            backend="tpu",
            model_cfg="m",
            method_cfg="x",
            dataset_dir=ds_dir,
            run_dir=out_root,
            seed=1,
        )


def test_torch_train_promote_load_and_generate_end_to_end(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    monkeypatch.delenv("EM_LAYER3_DISABLE", raising=False)
    monkeypatch.setenv("PHOENIX_FLEET_HALT_FILE", str(tmp_path / "no_halt"))

    vocab_words = [
        "<unk>", "<eos>", "<pad>", "User:", "Assistant:", "What", "port", "runs",
        "enhanced", "memory", "daemon", "9106", "127.0.0.1", "listens", "on", "local",
        "I", "cannot", "verify",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tb.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tb, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>")

    mdir = tmp_path / "tiny_gpt2"
    mdir.mkdir()
    torch.manual_seed(17)
    GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=128,
            n_ctx=128,
            n_embd=32,
            n_layer=2,
            n_head=2,
            bos_token_id=vocab["<eos>"],
            eos_token_id=vocab["<eos>"],
        )
    ).save_pretrained(mdir)
    tok.save_pretrained(mdir)

    run_dir = tmp_path / "run_torch_e2e"
    rows = [
        {
            "prompt_x": "What port runs enhanced memory daemon",
            "reference_answer": "enhanced memory daemon listens on 127.0.0.1 9106",
            "demo_context": "enhanced memory daemon listens on 127.0.0.1 9106",
            "key_facts": ["9106"],
        }
    ]
    rep = run_single_arm_torch(
        method_name="sdft_lora",
        arm_label="sdft_tiny",
        model_path=str(mdir),
        train_rows=rows,
        consolidation_eval=rows,
        unseen_eval=rows,
        dataset_dir=tmp_path,
        out_dir=run_dir,
        quantization="none",
        device_str="cpu",
        lora_rank=4,
        lora_alpha=8,
        epochs=1,
        teacher_rollout_epochs=1,
        grad_accum=1,
        lr=1e-3,
        anchor_kl_every=0,
        chunk_kl_tokens=4,
        rollout_max_tokens=8,
        max_train_steps=1,
        seed=42,
        skip_4gates=True,
    )
    rep["gates"] = _make_gate_block(g1_acc=0.8462)
    _write_fake_run(run_dir, {"sdft_tiny": rep}, model_path=str(mdir), backend="cpu", quantization="none")

    state_dir = tmp_path / "state"
    reg = register_all_run_arms(run_dir, auto_promote=True, state_dir=state_dir)
    assert reg["promoted"]["promoted"] is True

    # Real load + generate through promoted adapter
    out = generate_with_active_adapter(
        "What port runs enhanced memory daemon",
        state_dir=state_dir,
        temp=0.0,
        max_tokens=8,
        device_str="cpu",
    )
    assert out["ok"] is True
    assert out["active_adapter_id"] == "run_torch_e2e:sdft_tiny"
    assert out["loaded_tensors"] > 0
    assert isinstance(out["response"], str)

    # Corrupting 1 byte of the promoted adapter MUST fail closed on load
    ap = Path(rep["adapter_path"])
    raw = bytearray(ap.read_bytes())
    raw[-1] ^= 0xFF
    ap.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="adapter_sha256_mismatch"):
        load_active_torch_model(state_dir=state_dir, device_str="cpu")
