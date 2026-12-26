"""Unit and end-to-end PyTorch tests for Layer 3 Linux/CUDA SDFT + Norm-WSS trainer."""

from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_controller.layer3.train_cuda_hydra import (  # noqa: E402
    EXIT_VRAM_BUSY,
    _resolve_hf_load_options,
    check_cuda_vram_preflight,
    chunked_forward_kl_loss,
    collect_trainable_state,
    ema_update_state,
    inspect_norm_health_torch,
    is_norm_param_name,
    norm_wss_perturbation,
    query_nvidia_vram_mib,
    run_single_arm_torch,
    swap_trainable_state,
)


def _fake_runner(stdout: str = "", stderr: str = "", returncode: int = 0, exc: Exception | None = None):
    def _run(cmd, **kwargs):
        if exc is not None:
            raise exc
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

    return _run


def test_cuda_vram_preflight_passes_refuses_and_fails_closed():
    # Healthy free VRAM (>= 11500 MiB) passes
    ok, info = check_cuda_vram_preflight(
        11500,
        runner=_fake_runner(stdout="NVIDIA GeForce RTX 5060 Ti, 2168, 13771, 16311\n", returncode=0),
    )
    assert ok is True
    assert info["sufficient"] is True
    assert info["exit_code"] == 0
    assert info["free_mib"] == 13771
    assert info["gpu_name"] == "NVIDIA GeForce RTX 5060 Ti"

    # Busy GPU (e.g. kev-server active, 4849 MiB free < 11500 MiB) refuses cleanly with exit 75
    ok_busy, info_busy = check_cuda_vram_preflight(
        11500,
        runner=_fake_runner(stdout="NVIDIA GeForce RTX 5060 Ti, 11462, 4849, 16311\n", returncode=0),
    )
    assert ok_busy is False
    assert info_busy["sufficient"] is False
    assert info_busy["exit_code"] == EXIT_VRAM_BUSY

    # Missing nvidia-smi binary fails closed with exit 75
    ok_missing, info_missing = check_cuda_vram_preflight(
        11500,
        runner=_fake_runner(exc=FileNotFoundError("nvidia-smi")),
    )
    assert ok_missing is False
    assert info_missing["exit_code"] == EXIT_VRAM_BUSY
    assert "not found" in info_missing["error"]

    # Non-zero exit or malformed stdout fails closed
    bad_info = query_nvidia_vram_mib(runner=_fake_runner(stdout="garbage", returncode=0))
    assert bad_info["ok"] is False


def test_run_from_config_refuses_with_exit_75_when_vram_busy(tmp_path, monkeypatch):
    from neural_controller.layer3 import train_cuda_hydra as mod

    monkeypatch.setattr(
        mod,
        "check_cuda_vram_preflight",
        lambda min_free: (
            False,
            {"ok": True, "gpu_name": "RTX 5060 Ti", "used_mib": 11331, "free_mib": 4608, "total_mib": 16311, "min_free_mib": min_free, "sufficient": False, "exit_code": EXIT_VRAM_BUSY},
        ),
    )

    class _Cfg(dict):
        def __getattr__(self, item):
            return self[item]

    cfg = _Cfg(
        model=_Cfg(backend="cuda_nf4", min_free_vram_mib=11500),
        data=_Cfg(dataset_dir=str(tmp_path)),
        method=_Cfg(name="sdft_lora"),
        seed=42,
    )
    out_dir = tmp_path / "run_refused"
    with pytest.raises(SystemExit) as exc_info:
        mod.run_from_config(cfg, out_dir)
    assert exc_info.value.code == EXIT_VRAM_BUSY
    refused = out_dir / "preflight_refused.json"
    assert refused.is_file()
    assert stat.S_IMODE(refused.stat().st_mode) == 0o600
    assert '"status": "vram_busy"' in refused.read_text(encoding="utf-8")


def test_hf_revision_pinning_fail_closed_and_yaml_configs(tmp_path):
    # Existing local directory uses local_files_only=True
    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    local_only, rev = _resolve_hf_load_options(str(local_dir), None)
    assert local_only is True
    assert rev == "local"

    # Remote Hub ID without a 40-char commit SHA fails closed
    with pytest.raises(ValueError, match="pinned 40-char commit SHA"):
        _resolve_hf_load_options("Qwen/Qwen3-8B", None)
    with pytest.raises(ValueError, match="pinned 40-char commit SHA"):
        _resolve_hf_load_options("Qwen/Qwen3-8B", "main")

    # Valid 40-char SHA succeeds for remote Hub load
    sha = "a" * 40
    local_only_hub, rev_hub = _resolve_hf_load_options("Qwen/Qwen3-8B", sha)
    assert local_only_hub is False
    assert rev_hub == sha

    # Verify new Hydra config YAMLs parse cleanly with expected values
    yaml_mod = pytest.importorskip("yaml")
    l3_conf = ROOT / "neural_controller" / "layer3" / "conf"
    p312 = yaml_mod.safe_load((l3_conf / "method" / "phase312_qwen3_promote.yaml").read_text(encoding="utf-8"))
    assert p312["name"] == "phase312_qwen3_promote"
    assert p312["epochs"] == 8
    assert p312["teacher_rollout_epochs"] == 5
    assert p312["anchor_kl_every"] == 2
    assert p312["arm1_lr"] == pytest.approx(4.8e-5)
    assert p312["arm2_lr"] == pytest.approx(5.2e-5)

    q8b = yaml_mod.safe_load((l3_conf / "model" / "qwen3_8b_nf4.yaml").read_text(encoding="utf-8"))
    assert q8b["name"] == "qwen3_8b_nf4"
    assert q8b["quantization"] == "nf4"
    assert q8b["min_free_vram_mib"] == 11500
    assert q8b["chunk_kl_tokens"] == 64

    q8b_mlx = yaml_mod.safe_load((l3_conf / "model" / "qwen3_8b_bf16.yaml").read_text(encoding="utf-8"))
    assert q8b_mlx["name"] == "qwen3_8b_bf16"
    assert q8b_mlx["backend"] == "mlx"
    assert len(q8b_mlx["revision"]) == 40

    p313 = yaml_mod.safe_load((l3_conf / "method" / "phase313_qwen3_8b_promote.yaml").read_text(encoding="utf-8"))
    assert p313["name"] == "phase313_qwen3_8b_promote"
    assert p313["arm1_epochs"] == 6 and p313["arm2_epochs"] == 7
    assert p313["arm1_lr"] == pytest.approx(3.0e-5) and p313["arm2_lr"] == pytest.approx(4.0e-5)

    p314 = yaml_mod.safe_load((l3_conf / "method" / "phase314_qwen3_8b_anchor1.yaml").read_text(encoding="utf-8"))
    assert p314["name"] == "phase314_qwen3_8b_anchor1"
    assert p314["epochs"] == 6 and p314["teacher_rollout_epochs"] == 4
    assert p314["anchor_kl_every"] == 1
    assert p314["arm1_lr"] == pytest.approx(2.2e-5) and p314["arm2_lr"] == pytest.approx(2.6e-5)

    p315 = yaml_mod.safe_load((l3_conf / "method" / "phase315_qwen3_8b_base_anchor.yaml").read_text(encoding="utf-8"))
    assert p315["name"] == "phase315_qwen3_8b_base_anchor"
    assert p315["epochs"] == 6 and p315["teacher_rollout_epochs"] == 4
    assert p315["anchor_kl_every"] == 1
    assert p315["anchor_rollout_source"] == "base_cached"
    assert p315["arm1_lr"] == pytest.approx(2.6e-5) and p315["arm2_lr"] == pytest.approx(2.8e-5)

    # Verify ai-lab Layer 3 systemd templates carry SuccessExitStatus=75 and VRAM preflight floor
    svc_tpl = (ROOT / "ops" / "systemd" / "em-layer3-consolidate.service.in").read_text(encoding="utf-8")
    tmr_tpl = (ROOT / "ops" / "systemd" / "em-layer3-consolidate.timer.in").read_text(encoding="utf-8")
    assert "SuccessExitStatus=75" in svc_tpl
    assert "--min-free-vram-mib 11500" in svc_tpl
    assert "Persistent=false" in tmr_tpl

    # Verify MLX _format_chat passes enable_thinking=False and falls back cleanly on older tokenizers
    from neural_controller.layer3.train_mlx_hydra import _format_chat

    class _ThinkingTok:
        def __init__(self):
            self.seen_enable_thinking = None

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            self.seen_enable_thinking = enable_thinking
            return f"thinking={enable_thinking}:{msgs[0]['content']}"

    class _LegacyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return f"legacy:{msgs[0]['content']}"

    t_new = _ThinkingTok()
    assert _format_chat(t_new, "hello") == "thinking=False:hello"
    assert t_new.seen_enable_thinking is False
    assert _format_chat(_LegacyTok(), "hello") == "legacy:hello"


def test_chunked_kl_ema_swap_and_norm_wss_math():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(11)
    s_logits = torch.randn(10, 32, requires_grad=True)
    t_logits = torch.randn(10, 32)
    mask = torch.tensor([0, 0, 1, 1, 1, 1, 1, 0, 1, 1], dtype=torch.float32)

    # Chunked forward KL (chunk=2) matches exact unchunked KL to <1e-5
    chunked_fwd = chunked_forward_kl_loss(s_logits, t_logits, mask, chunk_tokens=2, kl_mode="forward")
    active = mask > 0.5
    s_log = F.log_softmax(s_logits[active], dim=-1)
    t_log = F.log_softmax(t_logits[active], dim=-1)
    exact_fwd = (t_log.exp() * (t_log - s_log)).sum(dim=-1).mean()
    assert torch.allclose(chunked_fwd, exact_fwd, atol=1e-5)
    chunked_fwd.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
    # Masked prefix tokens must receive exactly zero gradient!
    assert torch.all(s_logits.grad[:2] == 0.0)

    # Reverse KL matches exact reverse KL and invalid kl_mode raises ValueError
    chunked_rev = chunked_forward_kl_loss(s_logits.detach(), t_logits, mask, chunk_tokens=3, kl_mode="reverse")
    exact_rev = (s_log.exp() * (s_log - t_log)).sum(dim=-1).mean()
    assert torch.allclose(chunked_rev, exact_rev, atol=1e-5)
    with pytest.raises(ValueError, match="Unsupported kl_mode"):
        chunked_forward_kl_loss(s_logits.detach(), t_logits, mask, kl_mode="invalid")

    # EMA update, state swap, and Norm-WSS perturbation + bitwise-exact restore
    class _ToyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln_1 = torch.nn.LayerNorm(8)
            self.proj = torch.nn.Linear(8, 8, bias=False)

    net = _ToyNet()
    assert is_norm_param_name("ln_1.weight") is True
    assert is_norm_param_name("ln_1.bias") is False
    assert is_norm_param_name("proj.weight") is False

    teacher_state = collect_trainable_state(net)
    orig_ln = net.ln_1.weight.detach().clone()
    with torch.no_grad():
        net.ln_1.weight.fill_(2.0)
    ema_update_state(teacher_state, net, alpha=0.25)
    expected = 0.75 * orig_ln + 0.25 * 2.0
    assert torch.allclose(teacher_state["ln_1.weight"], expected, atol=1e-6)

    # swap_trainable_state swaps in teacher and restores student on exit
    with swap_trainable_state(net, teacher_state):
        assert torch.allclose(net.ln_1.weight, expected, atol=1e-6)
    assert torch.allclose(net.ln_1.weight, torch.full_like(orig_ln, 2.0))

    # norm_wss_perturbation perturbs 1D norm weight and restores bitwise-identically
    before = net.ln_1.weight.detach().clone()
    with norm_wss_perturbation(net, s_norm=0.05, seed=99) as n_pert:
        assert n_pert == 1
        assert not torch.equal(net.ln_1.weight, before)
    assert torch.equal(net.ln_1.weight, before)

    health = inspect_norm_health_torch(net)
    assert health["norm_tensors_checked"] == 1
    assert health["non_finite_tensors"] == 0


def test_run_single_arm_torch_end_to_end_tiny_causal_lm(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    tokenizers_mod = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    # Build a deterministic tiny local CausalLM + tokenizer on disk (zero network!)
    vocab_words = [
        "<unk>", "<eos>", "<pad>", "User:", "Assistant:", "What", "port", "runs",
        "enhanced", "memory", "daemon", "9106", "127.0.0.1", "listens", "on", "local",
        "I", "cannot", "verify", "answer", "the", "question", "based", "fact", "is",
        "A", "train", "travels", "60", "miles", "3", "hours", "ANSWER:", "180",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
    )

    model_dir = tmp_path / "tiny_gpt2"
    model_dir.mkdir()
    torch.manual_seed(7)
    cfg = GPT2Config(
        vocab_size=len(vocab),
        n_positions=256,
        n_ctx=256,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=vocab["<eos>"],
        eos_token_id=vocab["<eos>"],
    )
    GPT2LMHeadModel(cfg).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    train_rows = [
        {
            "prompt_x": "What port runs enhanced memory daemon",
            "reference_answer": "enhanced memory daemon listens on 127.0.0.1 9106",
            "demo_context": "enhanced memory daemon listens on 127.0.0.1 9106",
            "key_facts": ["9106"],
        },
        {
            "prompt_x": "What local port runs memory",
            "reference_answer": "local memory listens on 9106",
            "demo_context": "local memory listens on 9106",
            "key_facts": ["9106"],
        },
    ]

    for method in ("sft_lora", "sdft_lora", "norm_only_wss"):
        out_dir = tmp_path / f"out_{method}"
        rep = run_single_arm_torch(
            method_name=method,
            arm_label=method,
            model_path=str(model_dir),
            train_rows=train_rows,
            consolidation_eval=train_rows,
            unseen_eval=train_rows[:1],
            dataset_dir=tmp_path,
            out_dir=out_dir,
            quantization="none",
            device_str="cpu",
            lora_rank=4,
            lora_alpha=8,
            epochs=1,
            teacher_rollout_epochs=1,
            grad_accum=1,
            lr=1e-3,
            anchor_kl_every=1,
            chunk_kl_tokens=4,
            rollout_max_tokens=12,
            max_train_steps=2,
            seed=42,
            skip_4gates=True,
        )
        assert rep["backend"] == "cpu_pytorch"
        assert rep["trainable_params"] > 0
        assert rep["steps_completed"] == 2
        assert rep["optimizer_steps"] == 2
        assert rep["non_finite_steps_skipped"] == 0
        assert rep["loss_first"] is not None and rep["loss_last"] is not None
        assert rep["anchor_steps_completed"] >= 1
        assert rep["gates"]["norm_health"]["non_finite_tensors"] == 0
        ap = Path(rep["adapter_path"])
        assert ap.is_file() and rep["adapter_bytes"] > 0
        assert stat.S_IMODE(ap.stat().st_mode) == 0o600
        if method == "norm_only_wss":
            assert rep["wss_probe"] is not None
            assert rep["wss_probe"]["norm_tensors_perturbed"] >= 1
