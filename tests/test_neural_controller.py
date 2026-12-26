"""Unit and falsification tests for Layer 1 OWM+CDP NeuralMemoryController."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_controller.controller import (  # noqa: E402
    SUBSTRATES,
    NeuralMemoryController,
    build_context_vector,
    classify_regime,
    extract_candidate_features,
)
from neural_controller.owm_cdp import CDPRotator, OWMLinearHead, RMSNormLayer  # noqa: E402


def test_rmsnorm_preserves_sqrt_d_scale_and_wss_is_reproducible():
    norm = RMSNormLayer(64)
    x = np.arange(64, dtype=np.float32)[None, :] + 1.0
    y = norm.forward(x)
    # RMS of normalized output with unit gain must be ~1.0 (L2 norm ~ sqrt(64) = 8)
    assert abs(float(np.sqrt(np.mean(y * y))) - 1.0) < 1e-4
    assert abs(float(np.linalg.norm(y)) - 8.0) < 1e-3

    y1 = norm.forward(x, wss_scale=0.05, rng=np.random.default_rng(7))
    y2 = norm.forward(x, wss_scale=0.05, rng=np.random.default_rng(7))
    assert np.allclose(y1, y2)
    assert not np.allclose(y, y1)


def test_owm_projector_rank_decreases_monotonically_and_reduces_forgetting():
    rng = np.random.default_rng(11)
    dim = 32
    # Two orthogonal input subspaces for Task 1 and Task 2
    x1 = np.zeros((80, dim), dtype=np.float32)
    x1[:, :16] = rng.standard_normal((80, 16))
    w1_true = np.zeros((dim, 1), dtype=np.float32)
    w1_true[:16] = rng.standard_normal((16, 1))
    y1 = (x1 @ w1_true > 0).astype(np.float32)

    x2 = np.zeros((80, dim), dtype=np.float32)
    x2[:, 16:] = rng.standard_normal((80, 16))
    w2_true = np.zeros((dim, 1), dtype=np.float32)
    w2_true[16:] = rng.standard_normal((16, 1))
    y2 = (x2 @ w2_true > 0).astype(np.float32)

    head = OWMLinearHead(dim, 1, alpha=0.5, beta=1.0, seed=3)
    r0 = head.spare_rank_ratio()
    assert abs(r0 - 1.0) < 1e-6

    for _ in range(20):
        head.step(x1, y1, lr=0.2, use_owm=True)
    acc1_before = float(np.mean((head.predict_proba(x1) >= 0.5) == (y1 >= 0.5)))
    r1 = head.consolidate_task_subspace(x1, batch_size=8)
    assert r1 < r0

    for _ in range(20):
        head.step(x2, y2, lr=0.2, use_owm=True)
    r2 = head.consolidate_task_subspace(x2, batch_size=8)
    assert r2 < r1

    acc1_after = float(np.mean((head.predict_proba(x1) >= 0.5) == (y1 >= 0.5)))
    acc2_after = float(np.mean((head.predict_proba(x2) >= 0.5) == (y2 >= 0.5)))
    assert acc1_before >= 0.90
    assert acc1_after >= acc1_before - 0.05  # near-zero forgetting on Task 1
    assert acc2_after >= 0.90


def test_cdp_rotator_separates_identical_inputs_under_different_contexts():
    rot = CDPRotator(in_dim=32, ctx_dim=16, hidden_dim=64, seed=9)
    x = np.ones((4, 32), dtype=np.float32)
    c1 = build_context_vector(client="claude", regime="code_edit", workspace="agentic-system", ctx_dim=16)
    c2 = build_context_vector(client="codex", regime="factual_qa", workspace="DataAgentBench", ctx_dim=16)
    h1 = rot.forward(x, np.repeat(c1[None, :], 4, axis=0))
    h2 = rot.forward(x, np.repeat(c2[None, :], 4, axis=0))
    cos = float(np.dot(h1[0], h2[0]) / (np.linalg.norm(h1[0]) * np.linalg.norm(h2[0])))
    assert cos < 0.99


def test_controller_heads_routing_surprise_and_checkpoint_roundtrip(tmp_path):
    ctrl = NeuralMemoryController(bow_dim=32, ctx_dim=16, hidden_dim=64, seed=5)
    assert classify_regime("fix pytest bug in memory_db_service.py") == "code_edit"
    assert classify_regime("restart launchd daemon and check ssh port") == "sequential_ops"
    assert classify_regime("design architecture gap analysis and benchmark plan") == "planning"

    # Head A routing + regime k cap
    dec_ops = ctrl.route_query("restart launchd daemon on port 9106", client="claude")
    assert dec_ops.k_cap == 2
    assert set(dec_ops.substrate_probs.keys()) == set(SUBSTRATES)
    assert len(dec_ops.selected_substrates) >= 1

    # Online OWM substrate update moves probability in right direction
    before = ctrl.route_query("fix pytest failure in server.py", client="codex").substrate_probs["S1_bm25"]
    for _ in range(5):
        ctrl.update_substrate_outcome("fix pytest failure in server.py", "S1_bm25", 1.0, client="codex", lr=0.25)
    after = ctrl.route_query("fix pytest failure in server.py", client="codex").substrate_probs["S1_bm25"]
    assert after > before

    # Head C surprise gate absorbs duplicates
    first = ctrl.evaluate_write_surprise("Thunderbolt bridge 10.99.0.1 links mbp-max and mac-studio.")
    dup = ctrl.evaluate_write_surprise("Thunderbolt bridge 10.99.0.1 links mbp-max and mac-studio.")
    assert first["novelty"] > dup["novelty"]
    assert dup["prototype_sim"] > 0.95

    # Head B + checkpoint roundtrip (zero pickle)
    feat = extract_candidate_features(
        "how does memory visibility work?",
        {"name": "reference-memory-visibility", "text": "entity_visibility controls recall", "cosine": 0.62, "rank": 0},
        bow_dim=32,
    )
    ctx = build_context_vector(client="claude", regime="factual_qa", ctx_dim=16)
    p0 = ctrl.score_candidates_batch(feat[None, :], ctx[None, :])
    ctrl.save(tmp_path / "ckpt")
    loaded = NeuralMemoryController.load(tmp_path / "ckpt")
    p1 = loaded.score_candidates_batch(feat[None, :], ctx[None, :])
    assert np.allclose(p0, p1)
    tel = loaded.health_telemetry()
    assert tel["param_count"] > 0
    assert 0.0 <= tel["head_b_spare_rank_tot"] <= 1.0


def test_owm_interfering_tasks_fails_under_no_projection_ablation():
    """Falsifiable OWM check: Task 2 overlaps Task 1's active subspace with inverted labels,
    plus an orthogonal Task 2 discriminant. OWM must retain Task 1 while plain SGD forgets it."""
    rng = np.random.default_rng(21)
    dim = 32
    # Shared conflicting subspace in dims [0..7]; Task 2 also carries clean signal in dims [8..15].
    u_shared = rng.standard_normal((8, 1)).astype(np.float32)
    u_t2 = rng.standard_normal((8, 1)).astype(np.float32)

    x1 = np.zeros((160, dim), dtype=np.float32)
    x1[:, :8] = rng.standard_normal((160, 8))
    y1 = (x1[:, :8] @ u_shared > 0).astype(np.float32)

    # Task 2 has conflicting anti-aligned signal on dims [0..7] AND a clean orthogonal cue on dims [8..15].
    x2 = np.zeros((160, dim), dtype=np.float32)
    z2 = rng.standard_normal((160, 8)).astype(np.float32)
    y2 = (z2 @ u_t2 > 0).astype(np.float32)
    # Drive dims [0..7] anti-aligned with Task 1's hyperplane for every Task 2 label:
    sign_y2 = 2.0 * y2 - 1.0
    x2[:, :8] = (-1.2 * sign_y2) * (u_shared.T / (np.linalg.norm(u_shared) + 1e-6)) + 0.10 * rng.standard_normal((160, 8))
    x2[:, 8:16] = 2.0 * z2

    head_owm = OWMLinearHead(dim, 1, alpha=0.05, beta=1.0, seed=5)
    head_sgd = OWMLinearHead(dim, 1, alpha=0.05, beta=1.0, seed=5)

    for _ in range(30):
        head_owm.step(x1, y1, lr=0.25, use_owm=True)
        head_sgd.step(x1, y1, lr=0.25, use_owm=False)
    acc1_init = float(np.mean((head_owm.predict_proba(x1) >= 0.5) == (y1 >= 0.5)))
    assert acc1_init >= 0.90

    # Consolidate Task 1 subspace into OWM projector.
    head_owm.consolidate_task_subspace(x1, batch_size=2, alpha=0.01)

    for _ in range(120):
        head_owm.step(x2, y2, lr=0.25, use_owm=True)
        head_sgd.step(x2, y2, lr=0.25, use_owm=False)

    acc1_owm = float(np.mean((head_owm.predict_proba(x1) >= 0.5) == (y1 >= 0.5)))
    acc2_owm = float(np.mean((head_owm.predict_proba(x2) >= 0.5) == (y2 >= 0.5)))
    acc1_sgd = float(np.mean((head_sgd.predict_proba(x1) >= 0.5) == (y1 >= 0.5)))

    assert acc1_owm >= 0.85, f"OWM forgot Task 1: {acc1_owm}"
    assert acc2_owm >= 0.85, f"OWM failed to learn Task 2: {acc2_owm}"
    assert acc1_sgd < 0.65, f"Ablation did not forget Task 1 ({acc1_sgd}); test is not falsifiable"
    assert acc1_owm - acc1_sgd >= 0.25


def test_owm_bias_protected_from_orthogonal_negative_drift():
    """Exact reproduction of Codex finding: training on all-negative orthogonal inputs must
    not collapse a consolidated positive example's probability through an unprojected bias."""
    dim = 16
    head = OWMLinearHead(dim, 1, alpha=0.05, beta=1.0, seed=7)
    x_pos = np.zeros((1, dim), dtype=np.float32)
    x_pos[0, 0] = 1.0
    for _ in range(25):
        head.step(x_pos, np.array([[1.0]], dtype=np.float32), lr=0.2, use_owm=True)
    p_before = float(head.predict_proba(x_pos).item())
    assert p_before > 0.80

    head.consolidate_task_subspace(x_pos, batch_size=1, alpha=0.01)

    # Now train heavily on an orthogonal subspace with label=0.
    x_orth = np.zeros((1, dim), dtype=np.float32)
    x_orth[0, 8] = 1.0
    for _ in range(40):
        head.step(x_orth, np.array([[0.0]], dtype=np.float32), lr=0.2, use_owm=True)
    p_after = float(head.predict_proba(x_pos).item())
    assert p_after > 0.70, f"Consolidated positive collapsed from {p_before:.3f} to {p_after:.3f}"


def test_owm_forgetting_factor_spectral_eigenvalue_cap():
    """Exact Codex Z3 counterexample: beta=1, forget_lambda=0.5, x=[1,1] must never produce
    an eigenvalue above 1/beta."""
    for beta in (1.0, 4.0):
        head = OWMLinearHead(2, 1, alpha=1.0, beta=beta, forget_lambda=0.5, seed=1)
        x = np.array([[1.0, 1.0]], dtype=np.float32)
        for _ in range(5):
            head.update_projector(x)
            eigs = np.linalg.eigvalsh(head.p.astype(np.float64))
            assert float(np.min(eigs)) >= -1e-6
            assert float(np.max(eigs)) <= (1.0 / beta) + 1e-5


def test_checkpoint_preserves_hparams_and_atomic_single_file_load(tmp_path):
    ctrl = NeuralMemoryController(
        bow_dim=32,
        ctx_dim=16,
        hidden_dim=64,
        owm_alpha=0.25,
        owm_beta=4.0,
        forget_lambda=0.9,
        seed=17,
    )
    rng = np.random.default_rng(17)
    x = rng.standard_normal((16, ctrl.feat_dim)).astype(np.float32)
    c = rng.standard_normal((16, ctrl.ctx_dim)).astype(np.float32)
    y = (rng.random(16) > 0.5).astype(np.float32)
    ctrl.fit_utility_batch(x, c, y, lr=0.1, epochs=3, batch_size=8, use_owm=True, consolidate_after=True)
    rank_before = ctrl.head_b_utility.spare_rank_ratio()

    ckpt_dir = tmp_path / "ckpt"
    ctrl.save(ckpt_dir)
    # Remove sidecar JSON to prove load() uses only the single atomic .npz generation.
    (ckpt_dir / "controller_meta.json").unlink()

    loaded = NeuralMemoryController.load(ckpt_dir)
    assert loaded.owm_alpha == 0.25
    assert loaded.owm_beta == 4.0
    assert loaded.forget_lambda == 0.9
    assert loaded.head_b_utility.alpha == 0.25
    assert loaded.head_b_utility.beta == 4.0
    assert loaded.head_b_utility.forget_lambda == 0.9
    assert abs(loaded.head_b_utility.spare_rank_ratio() - rank_before) < 1e-5

    probe_h = rng.standard_normal((4, ctrl.head_b_utility.in_dim)).astype(np.float32)
    r_orig = ctrl.head_b_utility.update_projector(probe_h)
    r_load = loaded.head_b_utility.update_projector(probe_h)
    assert abs(r_orig - r_load) < 1e-6
    assert np.allclose(ctrl.head_b_utility.p, loaded.head_b_utility.p, atol=1e-6)


def test_checkpoint_concurrent_same_process_saves_never_corrupt(tmp_path):
    import threading

    ctrl = NeuralMemoryController(bow_dim=32, ctx_dim=16, hidden_dim=64, seed=23)
    ckpt_dir = tmp_path / "concurrent_ckpt"
    barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def saver():
        try:
            barrier.wait()
            for _ in range(3):
                ctrl.save(ckpt_dir)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=saver) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"Concurrent saves failed: {errors}"
    loaded = NeuralMemoryController.load(ckpt_dir)
    assert loaded.hidden_dim == 64


def test_head_a_online_update_adapts_under_label_reversal():
    """Falsification test for Codex M7: one positive observation must NOT freeze out
    subsequent contrary negative labels on the same query."""
    ctrl = NeuralMemoryController(bow_dim=32, ctx_dim=16, hidden_dim=64, seed=42)
    q = "check thunderbolt bridge status on mac-studio"
    ctrl.update_substrate_outcome(q, "S2_fused_hybrid", 1.0, client="claude", lr=0.10)
    p_after_pos = ctrl.route_query(q, client="claude").substrate_probs["S2_fused_hybrid"]
    for _ in range(25):
        ctrl.update_substrate_outcome(q, "S2_fused_hybrid", 0.0, client="claude", lr=0.10)
    p_after_negs = ctrl.route_query(q, client="claude").substrate_probs["S2_fused_hybrid"]
    assert p_after_negs < 0.35, f"Head A failed to adapt under label reversal: {p_after_pos} -> {p_after_negs}"
