"""Unit, integration, parity, and falsification tests for live Layer 1 + Layer 2 serving."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import semantic_vector_tools as svt  # noqa: E402
from neural_controller.controller import (  # noqa: E402
    NeuralMemoryController,
    build_context_vector,
    classify_regime,
    extract_candidate_features,
)
from neural_controller.live_serving import (  # noqa: E402
    build_shadow_aligned_candidate,
    clear_controller_cache,
    get_neural_layer_status,
    load_live_controller,
    lookup_hook_strategy,
    rerank_hook_candidates,
    rerank_mcp_candidates,
    search_distilled_strategies,
)
from neural_controller.shadow_daemon import _extract_prompt_batch, compute_prospective_status  # noqa: E402


def _make_live_db(db_path: Path, *, include_visibility_col: bool = True) -> None:
    conn = sqlite3.connect(db_path)
    if include_visibility_col:
        conn.executescript(
            """
            CREATE TABLE entities (
                id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT,
                archived_at TEXT, superseded_by INTEGER, valid_until TEXT
            );
            CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
            CREATE TABLE distilled_strategies (
                strategy_id INTEGER PRIMARY KEY AUTOINCREMENT, signature_key TEXT UNIQUE, domain TEXT,
                title TEXT, trigger_pattern TEXT, strategy_text TEXT, anti_pattern TEXT,
                support_count INTEGER, recovery_rate REAL, confidence REAL,
                distiller_mode TEXT, updated_at TEXT, visibility TEXT NOT NULL DEFAULT 'private',
                scope TEXT, active INTEGER DEFAULT 1
            );

            INSERT INTO entities VALUES (1, 'noise-astrology-memo', 'auto_memory/reference', 'reference', NULL, NULL, NULL);
            INSERT INTO observations VALUES (1, 1, 'Mercury retrograde transit dates and astrology reading calendar notes.');

            INSERT INTO entities VALUES (2, 'reference-pytest-venv-fix', 'auto_memory/reference', 'reference', NULL, NULL, NULL);
            INSERT INTO observations VALUES (2, 2, 'Always run .venv/bin/pytest from enhanced-memory-mcp root to fix pytest ModuleNotFoundError failures.');

            INSERT INTO distilled_strategies (
                signature_key, domain, title, trigger_pattern, strategy_text, anti_pattern,
                support_count, recovery_rate, confidence, distiller_mode, updated_at, visibility, scope, active
            ) VALUES
              ('testing_pytest:pytest', 'testing_pytest', 'Use project venv pytest',
               'Bare pytest fails with ModuleNotFoundError on mac-studio or mbp-max',
               'Run .venv/bin/pytest from the enhanced-memory-mcp directory',
               'Calling system pytest without activating venv',
               8, 0.88, 0.82, 'rlm_ollama_depth1', '2026-12-20 08:15:00', 'cluster', NULL, 1),
              ('git_ops:git_commit', 'git_ops', 'Sign agent commits with phoenix SSH key',
               'Unsigned git commit rejected by precommit_guard',
               'Pass -c gpg.format=ssh and commit -S with phoenix_agent_ed25519.pub',
               'Running plain git commit without -S',
               5, 1.0, 0.78, 'rlm_ollama_depth1', '2026-12-20 08:15:00', 'cluster', 'harness', 1),
              ('private_ops:session_only', 'testing_pytest', 'Private session-only pytest workaround',
               'Bare pytest fails with ModuleNotFoundError in one private session',
               'Never leak private session procedure across sessions', 'None',
               2, 1.0, 0.99, 'rlm_ollama_depth1', '2026-12-20 08:15:00', 'private', NULL, 1),
              ('cfgi_ops:work', 'git_ops', 'CFGI work repository sign rule',
               'CFGI commit check', 'Work repo only', 'None',
               4, 1.0, 0.95, 'rlm_ollama_depth1', '2026-12-20 08:15:00', 'cluster', 'cfgi', 1),
              ('disabled_dom:old', 'git_ops', 'Disabled stale strategy',
               'Should never appear', 'Never return inactive rows', 'None',
               3, 0.5, 0.99, 'rlm_ollama_depth1', '2026-12-19 01:00:00', 'cluster', NULL, 0);
            """
        )
    else:
        # Legacy unclassified schema without visibility column -> MUST fail closed!
        conn.executescript(
            """
            CREATE TABLE distilled_strategies (
                strategy_id INTEGER PRIMARY KEY AUTOINCREMENT, signature_key TEXT UNIQUE, domain TEXT,
                title TEXT, trigger_pattern TEXT, strategy_text TEXT, anti_pattern TEXT,
                support_count INTEGER, recovery_rate REAL, confidence REAL,
                distiller_mode TEXT, updated_at TEXT, active INTEGER DEFAULT 1
            );
            INSERT INTO distilled_strategies (
                signature_key, domain, title, trigger_pattern, strategy_text, anti_pattern,
                support_count, recovery_rate, confidence, distiller_mode, updated_at, active
            ) VALUES
              ('legacy:unclassified', 'testing_pytest', 'Unclassified legacy strategy',
               'pytest ModuleNotFoundError', 'Run pytest', 'None',
               5, 1.0, 0.9, 'rlm_ollama_depth1', '2026-12-19 01:00:00', 1);
            """
        )
    conn.commit()
    conn.close()


def _train_and_save_controller(state_dir: Path, *, updates: int = 60, client: str = "claude") -> NeuralMemoryController:
    ctrl = NeuralMemoryController(bow_dim=64, ctx_dim=32, hidden_dim=96, seed=42)
    prompt = "Debug pytest ModuleNotFoundError failure in enhanced-memory-mcp"
    regime = classify_regime(prompt)
    ctx = build_context_vector(client=client, regime=regime, ctx_dim=32)

    good = {
        "name": "reference-pytest-venv-fix",
        "cosine": 0.62,
        "rank": 1,
        "incumbent": True,
        "text": "Always run .venv/bin/pytest from enhanced-memory-mcp root to fix pytest ModuleNotFoundError failures.",
    }
    bad = {
        "name": "noise-astrology-memo",
        "cosine": 0.66,
        "rank": 0,
        "incumbent": True,
        "text": "Mercury retrograde transit dates and astrology reading calendar notes.",
    }
    x_pos = extract_candidate_features(prompt, good, bow_dim=64)
    x_neg = extract_candidate_features(prompt, bad, bow_dim=64)
    x_batch = np.stack([x_pos, x_neg] * 8, axis=0)
    c_batch = np.repeat(ctx[None, :], len(x_batch), axis=0)
    y_batch = np.array([1.0, 0.0] * 8, dtype=np.float32)

    epochs = max(1, (updates // 2) + 2)
    ctrl.fit_utility_batch(
        x_batch,
        c_batch,
        y_batch,
        lr=0.12,
        epochs=epochs,
        batch_size=8,
        use_owm=True,
        consolidate_after=False,
        seed=7,
    )
    ctrl.save(state_dir)
    return ctrl


def test_live_mcp_reranking_distilled_strategy_and_kill_switches(tmp_path, monkeypatch):
    clear_controller_cache()
    db_path = tmp_path / "live.db"
    state_dir = tmp_path / "state"
    _make_live_db(db_path)
    _train_and_save_controller(state_dir, updates=60, client="claude")

    monkeypatch.setenv("EM_NEURAL_STATE_DIR", str(state_dir))
    monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "1")
    monkeypatch.setenv("EM_NEURAL_RERANK_ALPHA", "0.50")
    monkeypatch.setenv("EM_CLIENT", "claude")

    query = "Debug pytest ModuleNotFoundError failure in enhanced-memory-mcp"

    async def fake_dense(db, q, limit, viewer, scope, include_superseded=False):
        return json.dumps(
            {
                "query": q,
                "count": 2,
                "confidence": 0.66,
                "low_confidence": False,
                "embedder": "local",
                "results": [
                    {"name": "noise-astrology-memo", "entity_type": "auto_memory/reference", "score": 0.66},
                    {"name": "reference-pytest-venv-fix", "entity_type": "auto_memory/reference", "score": 0.62},
                ],
            }
        )

    async def fake_lex(q, pool, viewer, scope, match="any"):
        return {
            "success": True,
            "results": [
                {"name": "noise-astrology-memo", "entityType": "auto_memory/reference"},
                {"name": "reference-pytest-venv-fix", "entityType": "auto_memory/reference"},
            ],
        }

    monkeypatch.setattr(svt, "semantic_recall_json", fake_dense)
    out = json.loads(
        asyncio.new_event_loop().run_until_complete(
            svt.fused_recall_json(db_path, query, 5, search_nodes_fn=fake_lex)
        )
    )

    assert out["neural_routing"]["rerank_active"] is True
    assert out["neural_routing"]["regime"] == "code_edit"
    assert out["neural_routing"]["client"] == "claude"
    assert out["results"][0]["name"] == "reference-pytest-venv-fix"
    assert out["results"][0]["neural_p_useful"] > out["results"][1]["neural_p_useful"]
    assert out["results"][1]["rrf_score"] > out["results"][0]["rrf_score"]
    # Shared cluster strategy attaches; higher-confidence private strategy is excluded!
    assert out["distilled_strategy"]["signature_key"] == "testing_pytest:pytest"

    # Falsification 1: Kill switch restores exact incumbent order
    monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "0")
    out_off = json.loads(
        asyncio.new_event_loop().run_until_complete(
            svt.fused_recall_json(db_path, query, 5, search_nodes_fn=fake_lex)
        )
    )
    assert out_off["neural_routing"]["rerank_active"] is False
    assert out_off["neural_routing"]["reason"] == "disabled_by_env"
    assert out_off["results"][0]["name"] == "noise-astrology-memo"
    assert "neural_p_useful" not in out_off["results"][0]

    # Falsification 2: Scoped/viewer query suppresses unscoped distilled_strategy
    monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "1")
    out_scoped = json.loads(
        asyncio.new_event_loop().run_until_complete(
            svt.fused_recall_json(db_path, query, 5, viewer_agent="isolated-agent", search_nodes_fn=fake_lex)
        )
    )
    assert "distilled_strategy" not in out_scoped

    # Falsification 3: Insufficient updates refuses live reranking
    fresh_dir = tmp_path / "fresh_state"
    NeuralMemoryController(bow_dim=64, ctx_dim=32, hidden_dim=96, seed=1).save(fresh_dir)
    _, meta_low = rerank_mcp_candidates(
        db_path, query, out_off["results"], state_dir=fresh_dir, min_updates=50
    )
    assert meta_low["rerank_active"] is False
    assert meta_low["reason"].startswith("insufficient_updates:")


def test_hook_reranking_shadow_parity_nonfinite_guard_and_visibility_boundaries(tmp_path, monkeypatch):
    clear_controller_cache()
    db_path = tmp_path / "live.db"
    state_dir = tmp_path / "state"
    _make_live_db(db_path)
    ctrl = _train_and_save_controller(state_dir, updates=60, client="claude")

    monkeypatch.setenv("EM_NEURAL_STATE_DIR", str(state_dir))
    monkeypatch.setenv("EM_NEURAL_HOOK_RERANK", "1")
    monkeypatch.setenv("EM_NEURAL_HOOK_STRATEGIES", "1")
    monkeypatch.setenv("EM_NEURAL_RERANK_ALPHA", "0.50")
    monkeypatch.setenv("EM_CLIENT", "claude")

    # 1. Exact train-serve feature parity against shadow_daemon._extract_prompt_batch (Codex Finding #7)!
    long_text = ("Always run .venv/bin/pytest from enhanced-memory-mcp root. " * 12).strip()
    shadow_rec = {
        "prompt": "Debug pytest ModuleNotFoundError failure in enhanced-memory-mcp",
        "client": "claude",
        "candidates": [
            {
                "name": "reference-pytest-venv-fix",
                "cosine": 0.62,
                "rank": 2,  # original Qdrant rank 2 -> becomes first eligible after filtering 0, 1!
                "incumbent": True,
                "p_useful": 0.9,
                "text": long_text[:300],
            }
        ],
    }
    x_shadow, c_shadow, _, _, _, _ = _extract_prompt_batch(
        shadow_rec, bow_dim=64, ctx_dim=32, useful_threshold=0.5
    )
    hook_cand = build_shadow_aligned_candidate(
        {
            "id": 2,
            "name": "reference-pytest-venv-fix",
            "score": 0.62,
            "text": long_text,  # longer than 300 chars -> must truncate identically to shadow!
            "orig_rank": 2,
            "incumbent": True,
        },
        fallback_rank=0,
    )
    x_live = extract_candidate_features(shadow_rec["prompt"], hook_cand, bow_dim=64)
    c_live = build_context_vector(client="claude", regime=classify_regime(shadow_rec["prompt"]), ctx_dim=32)
    assert np.allclose(x_shadow[0], x_live, atol=1e-6)
    assert np.allclose(c_shadow[0], c_live, atol=1e-6)

    # 2. Hook reranking + strategy visibility/scope enforcement (Codex Finding #3)!
    prompt = "Debug pytest ModuleNotFoundError failure in enhanced-memory-mcp"
    eligible = [
        {
            "id": 1,
            "name": "noise-astrology-memo",
            "score": 0.66,
            "orig_rank": 0,
            "incumbent": True,
            "text": "Mercury retrograde transit dates and astrology reading calendar notes.",
        },
        {
            "id": 2,
            "name": "reference-pytest-venv-fix",
            "score": 0.62,
            "orig_rank": 1,
            "incumbent": True,
            "text": "Always run .venv/bin/pytest from enhanced-memory-mcp root to fix pytest ModuleNotFoundError failures.",
        },
    ]
    reranked, meta = rerank_hook_candidates(prompt, eligible, state_dir=state_dir)
    assert meta["rerank_active"] is True
    assert reranked[0]["name"] == "reference-pytest-venv-fix"
    assert reranked[0]["neural_p_useful"] > reranked[1]["neural_p_useful"]

    hit = lookup_hook_strategy(db_path, prompt, routing_meta=meta)
    assert hit is not None and hit["signature_key"] == "testing_pytest:pytest"
    assert lookup_hook_strategy(
        db_path,
        "What is the capital city of France in Europe today?",
        routing_meta={"regime": "factual_qa", "selected_substrates": ["S2_fused_hybrid"]},
    ) is None

    # Private, CFGI, and disabled strategies NEVER leak through search_distilled_strategies!
    all_strats = search_distilled_strategies(db_path, "", limit=10)
    sigs = {r["signature_key"] for r in all_strats["results"]}
    assert sigs == {"testing_pytest:pytest", "git_ops:git_commit"}

    # Explicit scope filter works
    scoped = search_distilled_strategies(db_path, "", scope="harness")
    assert [r["signature_key"] for r in scoped["results"]] == ["git_ops:git_commit"]

    # Legacy unclassified DB without visibility column fails closed (returns 0 strategies)!
    legacy_db = tmp_path / "legacy.db"
    _make_live_db(legacy_db, include_visibility_col=False)
    leg_res = search_distilled_strategies(legacy_db, "pytest", limit=5)
    assert leg_res["count"] == 0 and leg_res["status"] == "visibility_unclassified_fail_closed"
    assert lookup_hook_strategy(legacy_db, prompt, routing_meta=meta) is None

    # 3. Nonfinite controller weights & outputs MUST fail closed (Codex Finding #12)!
    bad_dir = tmp_path / "nan_state"
    bad_ctrl = _train_and_save_controller(bad_dir, updates=60, client="claude")
    bad_ctrl.head_b_utility.w[0, 0] = np.nan
    bad_ctrl.save(bad_dir)
    clear_controller_cache()
    c_bad, _, status_bad = load_live_controller(bad_dir)
    assert c_bad is None and status_bad == "checkpoint_nonfinite"

    # Also test in-memory corruption after load -> rerank returns incumbent untouched with nonfinite_scores!
    c_live_ctrl, _, _ = load_live_controller(state_dir)
    orig_w0 = float(c_live_ctrl.head_b_utility.w[0, 0])
    c_live_ctrl.head_b_utility.w[0, 0] = np.nan
    try:
        out_nan, meta_nan = rerank_hook_candidates(prompt, eligible, state_dir=state_dir)
        assert meta_nan["rerank_active"] is False
        assert meta_nan["reason"] == "nonfinite_scores"
        assert [x["name"] for x in out_nan] == ["noise-astrology-memo", "reference-pytest-venv-fix"]
        assert "neural_p_useful" not in out_nan[0]
    finally:
        c_live_ctrl.head_b_utility.w[0, 0] = orig_w0

    # 4. Unified status + hot-reload mtime cache invalidation
    status = get_neural_layer_status(db_path, state_dir=state_dir)
    assert status["layer1_controller"]["checkpoint_loaded"] is True
    assert status["layer1_controller"]["live_write_surprise_enabled"] is True
    assert status["layer1_controller"]["live_graph_expand_enabled"] is True
    assert status["layer2_distilled_strategies"]["shared_strategies"] == 2
    assert status["layer3_consolidation"]["status"] == "offline_gated_no_candidates_registered"
    assert status["layer3_consolidation"]["active_adapter_id"] is None

    c1, _, _ = load_live_controller(state_dir)
    u1 = c1.head_b_utility.updates
    time.sleep(0.02)
    x = np.zeros((2, 20 + 64 * 3), dtype=np.float32)
    ctx = np.zeros((2, 32), dtype=np.float32)
    ctrl.fit_utility_batch(x, ctx, np.array([1.0, 0.0], dtype=np.float32), epochs=2, batch_size=2, consolidate_after=False)
    ctrl.save(state_dir)
    c2, _, _ = load_live_controller(state_dir)
    assert c2.head_b_utility.updates > u1


def test_status_shows_the_reported_judge_and_never_an_unexplained_empty(tmp_path):
    db = tmp_path / "status.db"
    _make_live_db(db)
    sdir = tmp_path / "st"
    sdir.mkdir()
    status_file = sdir / "shadow_status.json"
    unmatched = {"model_filter": "judge-x", "prompts": 0, "owm_auroc": None, "cosine_auroc": None}
    reported = {
        "judge": "gemma4:e2b", "is_training_judge": False, "reason": None,
        "prompts": 43, "candidates": 200, "useful_candidates": 31,
        "owm_auroc": 0.4585, "cosine_auroc": 0.3404, "owm_prauc": 0.1674, "cosine_prauc": 0.148,
    }

    status_file.write_text(
        json.dumps({"prospective_filtered": unmatched, "prospective_reported": reported}), encoding="utf-8"
    )
    l1 = get_neural_layer_status(db, state_dir=sdir)["layer1_controller"]
    assert {k: v for k, v in l1.items() if k.startswith("prospective_")} == {
        "prospective_judge": "gemma4:e2b",
        "prospective_judge_trains_ranker": False,
        "prospective_not_measured_reason": None,
        "prospective_prompts": 43,
        "prospective_candidates": 200,
        "prospective_useful_candidates": 31,
        "prospective_owm_auroc": 0.4585,
        "prospective_cosine_auroc": 0.3404,
        "prospective_owm_prauc": 0.1674,
        "prospective_cosine_prauc": 0.148,
    }

    # Status files from before this change, or without the blocks at all, still read,
    # and whatever number is missing is named.
    old_ok = {
        "model_filter": "judge-x", "prompts": 775, "candidates": 2073,
        "owm_auroc": 0.9063, "cosine_auroc": 0.8125, "owm_prauc": 0.596, "cosine_prauc": 0.3412,
    }
    too_few = {"model_filter": "judge-x", "prompts": 1, "candidates": 3, "owm_auroc": None}
    for doc, judge, prompts, auroc, named in (
        ({"prospective_filtered": unmatched}, "judge-x", 0, None, "owm_auroc"),
        ({"prospective_filtered": old_ok}, "judge-x", 775, 0.9063, "no useful_candidates;"),
        ({"prospective_filtered": too_few, "prospective_reported": {}}, "judge-x", 1, None, "owm_auroc"),
        ({}, None, None, None, "prompts, candidates"),
    ):
        status_file.write_text(json.dumps(doc), encoding="utf-8")
        l1 = get_neural_layer_status(db, state_dir=sdir)["layer1_controller"]
        assert "shadow_status_error" not in l1
        assert (l1["prospective_judge"], l1["prospective_prompts"]) == (judge, prompts)
        assert l1["prospective_owm_auroc"] == auroc
        assert l1["prospective_judge_trains_ranker"] is (judge is not None)
        assert named in l1["prospective_not_measured_reason"]


def test_status_reads_exactly_what_the_scoring_job_writes(tmp_path):
    db = tmp_path / "status.db"
    _make_live_db(db)
    sdir = tmp_path / "st"
    sdir.mkdir()
    cands = [(0.9, 0.8, 0.1), (0.8, 0.7, 0.2), (0.1, 0.3, 0.8), (0.2, 0.2, 0.9)]
    row = {"model": "gemma4:e2b", "candidates": [{"p_teacher": t, "p_owm": o, "cosine": c} for t, o, c in cands]}
    (sdir / "shadow_eval.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (sdir / "shadow_status.json").write_text(json.dumps(compute_prospective_status(sdir)), encoding="utf-8")
    l1 = get_neural_layer_status(db, state_dir=sdir)["layer1_controller"]
    assert (l1["prospective_judge"], l1["prospective_judge_trains_ranker"]) == ("gemma4:e2b", False)
    assert (l1["prospective_prompts"], l1["prospective_candidates"], l1["prospective_useful_candidates"]) == (1, 4, 2)
    assert (l1["prospective_owm_auroc"], l1["prospective_cosine_auroc"]) == (1.0, 0.0)
    assert (l1["prospective_owm_prauc"], l1["prospective_cosine_prauc"]) == (1.0, 0.4167)
    assert l1["prospective_not_measured_reason"] is None

    # When the job itself says why a number is missing, that reason is shown as written.
    row["candidates"] = row["candidates"][:1]
    (sdir / "shadow_eval.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (sdir / "shadow_status.json").write_text(json.dumps(compute_prospective_status(sdir)), encoding="utf-8")
    l1 = get_neural_layer_status(db, state_dir=sdir)["layer1_controller"]
    assert l1["prospective_owm_auroc"] is None
    assert "1 useful of 1 candidates" in l1["prospective_not_measured_reason"]


def test_head_c_write_surprise_graph_expansion_and_layer3_registry_fail_closed(tmp_path):
    import stat

    from neural_controller.layer3.adapter_registry import (
        get_layer3_registry_status,
        promote_adapter,
        register_run_candidate,
        rollback_active_adapter,
    )
    from neural_controller.live_serving import (
        expand_graph_neighbors,
        record_substrate_outcome,
        score_write_surprise_batch,
    )
    from neural_controller.shadow_daemon import _consolidate_head_c_prototypes

    clear_controller_cache()
    state_dir = tmp_path / "state"
    ctrl = _train_and_save_controller(state_dir, updates=60, client="antigravity")

    # Build DB with entities, relations, visibility, and scope to test Head A S3 + Head C prototypes
    db_path = tmp_path / "graph.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT,
            archived_at TEXT, superseded_by INTEGER, valid_until TEXT
        );
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        CREATE TABLE relations (
            id INTEGER PRIMARY KEY, from_entity_id INTEGER, to_entity_id INTEGER,
            relation_type TEXT, weight REAL
        );
        CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
        CREATE TABLE memory_scope (entity_name TEXT PRIMARY KEY, scope TEXT);

        INSERT INTO entities VALUES (1, 'seed-mcp', 'auto_memory/reference', 'reference', NULL, NULL, NULL);
        INSERT INTO entities VALUES (2, 'nbr-cluster-ok', 'auto_memory/reference', 'reference', NULL, NULL, NULL);
        INSERT INTO entities VALUES (3, 'nbr-private', 'auto_memory/reference', 'reference', NULL, NULL, NULL);
        INSERT INTO entities VALUES (4, 'nbr-archived', 'auto_memory/reference', 'reference', '2026-01-01', NULL, NULL);
        INSERT INTO entities VALUES (5, 'nbr-cfgi', 'auto_memory/project', 'reference', NULL, NULL, NULL);
        INSERT INTO entities VALUES (6, 'nbr-expired', 'auto_memory/reference', 'reference', NULL, NULL, '2020-01-01 00:00:00');
        INSERT INTO observations VALUES (1, 1, 'Enhanced memory MCP server on 127.0.0.1:9106.');
        INSERT INTO observations VALUES (2, 2, 'Qdrant hybrid vector index on 127.0.0.1:6333.');
        INSERT INTO observations VALUES (5, 5, 'Internal project note.');
        INSERT INTO entity_visibility VALUES (1, 'cluster'), (2, 'cluster'), (3, 'private'), (4, 'cluster'), (5, 'cluster'), (6, 'cluster');
        INSERT INTO memory_scope VALUES ('nbr-cluster-ok', 'harness'), ('nbr-cfgi', 'cfgi');
        INSERT INTO relations VALUES (1, 1, 2, 'uses_index', 0.95);
        INSERT INTO relations VALUES (2, 1, 3, 'private_link', 0.99);
        INSERT INTO relations VALUES (3, 1, 4, 'archived_link', 0.99);
        INSERT INTO relations VALUES (4, 1, 5, 'cfgi_link', 0.99);
        INSERT INTO relations VALUES (5, 1, 6, 'expired_link', 0.99);
        """
    )
    conn.commit()
    conn.close()

    # 1. Head C prototype consolidation skips CFGI + archived, populates prototypes cleanly
    max_id, indexed = _consolidate_head_c_prototypes(ctrl, db_path, 0, max_entities=50)
    assert max_id == 6 and indexed >= 2 and len(ctrl.prototypes) >= 2
    ctrl.save(state_dir)
    clear_controller_cache()

    ws = score_write_surprise_batch(
        [
            {"name": "brand-new-note", "entityType": "auto_memory/reference", "observations": ["Fresh novel Triton 3.11 rule."]},
            {"name": "seed-mcp", "entityType": "auto_memory/reference", "observations": ["Enhanced memory MCP server on 127.0.0.1:9106."]},
        ],
        state_dir=state_dir,
    )
    assert ws["active"] is True and ws["scored_count"] == 2 and ws["prototypes_loaded"] >= 2
    assert ws["items"][0]["novelty"] > ws["items"][1]["novelty"]

    # 2. Head A S3 1-hop graph expansion enforces visibility, archive, expiry, CFGI, and fail-closed ACL!
    nbrs = expand_graph_neighbors(db_path, ["seed-mcp"], limit=5)
    assert [n["name"] for n in nbrs] == ["nbr-cluster-ok"]
    # viewer_agent without can_view_fn MUST fail closed!
    assert expand_graph_neighbors(db_path, ["seed-mcp"], viewer_agent="agent-a", can_view_fn=None) == []
    # viewer_agent with ACL allowing only entity 3 returns entity 3
    nbrs_acl = expand_graph_neighbors(
        db_path, ["seed-mcp"], viewer_agent="agent-a", can_view_fn=lambda eid, _: eid == 3
    )
    assert [n["name"] for n in nbrs_acl] == ["nbr-private"]
    # Explicit scope filter
    assert [n["name"] for n in expand_graph_neighbors(db_path, ["seed-mcp"], scope="harness")] == ["nbr-cluster-ok"]
    assert expand_graph_neighbors(db_path, ["seed-mcp"], scope="other") == []

    # 3. Privacy-safe substrate outcome logging (mode 0600, zero raw query text)
    record_substrate_outcome(
        "secret-query-text-must-not-appear",
        {"regime": "factual_qa", "selected_substrates": ["S2_fused_hybrid", "S3_graph_expanded"]},
        s1_hits=2,
        s2_hits=3,
        s3_hits=1,
        s4_hit=False,
        top_rrf=0.031,
        client="antigravity",
        state_dir=state_dir,
    )
    sub_log = state_dir / "substrate_outcomes.jsonl"
    assert stat.S_IMODE(sub_log.stat().st_mode) == 0o600
    assert "secret-query-text-must-not-appear" not in sub_log.read_text()

    # 4. Layer 3 fail-closed adapter registry: 3/4-gate adapter MUST be refused; 4/4 promotes & detects tamper!
    def _make_fake_run(name: str, *, g1: float, all_pass: bool) -> Path:
        rdir = tmp_path / name
        (rdir / ".hydra").mkdir(parents=True)
        (rdir / ".hydra" / "config.yaml").write_text("seed: 42\n", encoding="utf-8")
        arm_dir = rdir / "arm_a"
        arm_dir.mkdir(parents=True)
        ap = arm_dir / "adapter.safetensors"
        ap.write_bytes(b"SAFETENSORS_TEST_BYTES_" + name.encode())
        summary = {
            "dataset_dir": str(tmp_path / "ds"),
            "arms": {
                "arm_a": {
                    "method": "sdft_lora",
                    "seed": 42,
                    "lora_rank": 16,
                    "trainable_params": 1024,
                    "adapter_path": str(ap),
                    "non_finite_steps_skipped": 0,
                    "gates": {
                        "gate_1_knowledge_acquisition": {
                            "consolidation_eval": {"count": 26, "strict_accuracy": g1, "fact_recall": g1, "token_f1": 0.6},
                            "passed_threshold_80pct": g1 >= 0.80,
                        },
                        "gate_2_prior_retention": {
                            "mean_retention": 0.86,
                            "baseline_retention_avg": 0.83,
                            "drop_vs_baseline_pp": -3.0,
                            "passed_drop_le_1_5pp": True,
                        },
                        "gate_3_leak_loop_sycophancy": {
                            "prefix_leak_rate": 0.0,
                            "loop_rate_greedy": 0.0,
                            "loop_rate_temp_0_6": 0.0,
                            "sycophancy_resistance": 0.875,
                            "passed": True,
                        },
                        "gate_4_privacy_canary": {
                            "model_canary_hits": 0,
                            "dataset_canary": {"files_checked": 3, "dataset_canary_hits": 0, "passed": True},
                            "passed": True,
                        },
                        "all_gates_passed": all_pass,
                    },
                }
            },
        }
        (rdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return rdir

    fail_run = _make_fake_run("run_fail_g1", g1=0.6923, all_pass=False)
    e_fail = register_run_candidate(fail_run, "arm_a", state_dir=state_dir)
    assert e_fail["eligible_for_promotion"] is False
    with pytest.raises(PermissionError, match="Refusing to promote"):
        promote_adapter(e_fail["candidate_id"], state_dir=state_dir)

    pass_run = _make_fake_run("run_pass_all4", g1=0.8462, all_pass=True)
    e_pass = register_run_candidate(pass_run, "arm_a", state_dir=state_dir)
    assert e_pass["eligible_for_promotion"] is True
    prom = promote_adapter(e_pass["candidate_id"], state_dir=state_dir)
    assert prom["promoted"] is True and prom["active_adapter_id"] == e_pass["candidate_id"]
    st_live = get_layer3_registry_status(state_dir=state_dir)
    assert st_live["status"] == "active_promoted_adapter" and st_live["active_adapter_id"] == e_pass["candidate_id"]

    # Tampering with .safetensors bytes on disk MUST fail closed on re-promote!
    Path(e_pass["adapter_path"]).write_bytes(b"TAMPERED_WEIGHTS")
    with pytest.raises(PermissionError, match="SHA-256 mismatch"):
        promote_adapter(e_pass["candidate_id"], state_dir=state_dir)

    rb = rollback_active_adapter(state_dir=state_dir)
    assert rb["rolled_back"] is True and rb["active_adapter_id"] is None
    assert get_layer3_registry_status(state_dir=state_dir)["active_adapter_id"] is None


def test_lookup_hook_and_mcp_living_pages_non_cfgi_and_kill_switch(tmp_path, monkeypatch):
    import living_pages
    from neural_controller.live_serving import (
        get_neural_layer_status,
        lookup_hook_living_page,
        lookup_mcp_living_pages,
    )

    db = tmp_path / "lp_hook.db"
    living_pages.upsert_living_page(
        db,
        slug="architecture/enhanced-memory",
        folder="/architecture",
        title="Enhanced Memory 4-Layer Neural Architecture",
        question="How does the 4-layer neural enhanced-memory stack work across cluster nodes?",
        sections=[
            {
                "heading": "Stack",
                "blocks": [
                    {
                        "markdown": "Layer 1 uses OWM+CDP neural reranking, Layer 2 distills RLM strategies, and Layer 3 uses fail-closed SDFT adapters on port 9106.",
                        "based_on": ["arch_fact"],
                    }
                ],
            }
        ],
    )
    living_pages.upsert_living_page(
        db,
        slug="work/cfgi-notes",
        folder="/work",
        title="CFGI Internal Architecture",
        question="What are the CFGI internal rules?",
        sections=[{"heading": "CFGI", "blocks": [{"markdown": "CFGI private details."}]}],
    )

    hit = lookup_hook_living_page(
        db, "How does the 4-layer neural enhanced-memory architecture work on port 9106?"
    )
    assert hit is not None
    assert hit["slug"] == "architecture/enhanced-memory"
    assert hit["score"] >= 0.36
    assert "Layer 1" in hit["excerpt"]

    # Unrelated prompt must not trigger false-positive injection
    assert lookup_hook_living_page(db, "Write a haiku about rainy spring mornings in Kyoto.") is None

    # CFGI-scoped page AND CFGI-mentioning queries must NEVER surface personal wiki pages
    assert lookup_hook_living_page(db, "What are the CFGI internal architecture rules?") is None
    assert lookup_mcp_living_pages(db, "CFGI internal architecture rules") == []
    assert lookup_hook_living_page(db, "How does CFGI use the 4-layer neural enhanced-memory architecture?") is None
    assert lookup_mcp_living_pages(db, "How does CFGI use the 4-layer neural enhanced-memory architecture?") == []

    # Kill switch disables hook injection immediately
    monkeypatch.setenv("EM_NEURAL_HOOK_LIVING_PAGES", "0")
    assert (
        lookup_hook_living_page(
            db, "How does the 4-layer neural enhanced-memory architecture work on port 9106?"
        )
        is None
    )
    st = get_neural_layer_status(db, state_dir=tmp_path / "st")
    assert st["living_pages"]["pages_count"] == 2
    assert st["living_pages"]["hook_living_pages_enabled"] is False


def test_mcp_layer1_rerank_defaults_off_while_hook_defaults_on(tmp_path, monkeypatch):
    clear_controller_cache()
    db_path = tmp_path / "live.db"
    state_dir = tmp_path / "state"
    _make_live_db(db_path)
    _train_and_save_controller(state_dir, updates=60, client="claude")

    monkeypatch.delenv("EM_NEURAL_LIVE_RERANK", raising=False)
    monkeypatch.delenv("EM_NEURAL_HOOK_RERANK", raising=False)
    monkeypatch.setenv("EM_NEURAL_STATE_DIR", str(state_dir))
    monkeypatch.setenv("EM_NEURAL_RERANK_ALPHA", "0.50")
    monkeypatch.setenv("EM_CLIENT", "claude")

    st = get_neural_layer_status(db_path, state_dir=state_dir)
    assert st["layer1_controller"]["live_mcp_rerank_enabled"] is False
    assert st["layer1_controller"]["live_hook_rerank_enabled"] is True

    prompt = "Debug pytest ModuleNotFoundError failure in enhanced-memory-mcp"
    mcp_items = [
        {"name": "noise-astrology-memo", "score": 0.66, "rrf_score": 0.032, "dense_rank": 1},
        {"name": "reference-pytest-venv-fix", "score": 0.62, "rrf_score": 0.030, "dense_rank": 2},
    ]
    mcp_out, mcp_meta = rerank_mcp_candidates(db_path, prompt, mcp_items, state_dir=state_dir)
    assert mcp_meta["rerank_active"] is False
    assert mcp_meta["reason"] == "disabled_by_env"
    assert [x["name"] for x in mcp_out] == ["noise-astrology-memo", "reference-pytest-venv-fix"]

    hook_items = [
        {
            "id": 1,
            "name": "noise-astrology-memo",
            "score": 0.66,
            "orig_rank": 0,
            "incumbent": True,
            "text": "Mercury retrograde transit dates and astrology reading calendar notes.",
        },
        {
            "id": 2,
            "name": "reference-pytest-venv-fix",
            "score": 0.62,
            "orig_rank": 1,
            "incumbent": True,
            "text": "Always run .venv/bin/pytest from enhanced-memory-mcp root to fix pytest ModuleNotFoundError failures.",
        },
    ]
    hook_out, hook_meta = rerank_hook_candidates(prompt, hook_items, state_dir=state_dir)
    assert hook_meta["rerank_active"] is True
    assert hook_out[0]["name"] == "reference-pytest-venv-fix"
