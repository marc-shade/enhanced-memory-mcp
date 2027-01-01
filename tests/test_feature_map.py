"""Unit and regression tests for FEATURE_MAP.json and ops/verify_feature_map.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import verify_feature_map as vfm  # noqa: E402


def test_repo_feature_map_structure_is_valid() -> None:
    rep = vfm.verify_structure(ROOT)
    assert rep["ok"] is True, rep
    assert rep["feature_count"] >= 10
    assert rep["backing_files_checked"] >= 20
    assert rep["entry_tools_checked"] >= 15
    assert rep["missing_files"] == []
    assert rep["missing_tools"] == []
    assert rep["traversal_files"] == []
    assert rep["missing_proof_ids"] == []
    assert rep["unknown_proof_ids"] == []
    assert "frontdoor_mcp_crud_daemon_roundtrip" in rep["mapped_proof_ids"]
    assert "hybrid_recall_rrf_ranking" in rep["mapped_proof_ids"]
    assert "layer1_neural_controller_rerank" in rep["mapped_proof_ids"]
    assert "layer3_eval_gates_4gate_check" in rep["mapped_proof_ids"]
    assert "memrl_q_utility_phase_ab" in rep["mapped_proof_ids"]


def test_feature_map_verifier_requires_real_mcp_tool_registration_and_known_proof_id(
    tmp_path: Path,
) -> None:
    """Round 2 #3 & Round 1 #6: entry_tools must match actual @*.tool() registrations; unknown proof_id fails."""
    real_mod = tmp_path / "real_mod.py"
    real_mod.write_text(
        "def plain_helper():\n"
        "    return {'ok': True}\n\n"
        "@app.tool()\n"
        "async def real_tool():\n"
        "    return {'ok': True}\n\n"
        "@app.tool(name='aliased_tool')\n"
        "async def _internal_impl():\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )

    # 1. Decorated tools (default name and explicit name= override) pass.
    good_map = tmp_path / "good.json"
    good_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["real_mod.py"],
                        "entry_tools": ["real_tool", "aliased_tool"],
                        "proof_id": "storage_and_fts_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert vfm.verify_structure(tmp_path, good_map)["ok"] is True

    # 2. Un-decorated plain Python helper MUST be rejected as an entry_tool (Round 2 #3).
    helper_map = tmp_path / "helper_tool.json"
    helper_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["real_mod.py"],
                        "entry_tools": ["plain_helper"],
                        "proof_id": "storage_and_fts_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_helper = vfm.verify_structure(tmp_path, helper_map)
    assert rep_helper["ok"] is False
    assert {"feature": "demo", "tool": "plain_helper"} in rep_helper["missing_tools"]

    # 3. Missing proof_id -> MUST fail closed.
    missing_proof_map = tmp_path / "missing_proof.json"
    missing_proof_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {"id": "demo", "backing_files": ["real_mod.py"], "entry_tools": ["real_tool"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_mp = vfm.verify_structure(tmp_path, missing_proof_map)
    assert rep_mp["ok"] is False
    assert "demo" in rep_mp["missing_proof_ids"]

    # 4. Unknown/misspelled proof_id -> MUST fail closed.
    unknown_proof_map = tmp_path / "unknown_proof.json"
    unknown_proof_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["real_mod.py"],
                        "entry_tools": ["real_tool"],
                        "proof_id": "nonexistent_proof_xyz",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_up = vfm.verify_structure(tmp_path, unknown_proof_map)
    assert rep_up["ok"] is False
    assert "demo:nonexistent_proof_xyz" in rep_up["unknown_proof_ids"]

    # 5. Broken backing file and path traversal still fail closed.
    bad_file_map = tmp_path / "bad_file.json"
    bad_file_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["nonexistent_mod.py"],
                        "entry_tools": [],
                        "proof_id": "storage_and_fts_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert "demo:nonexistent_mod.py" in vfm.verify_structure(tmp_path, bad_file_map)["missing_files"]

    bad_trav_map = tmp_path / "bad_trav.json"
    bad_trav_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["../etc/passwd"],
                        "entry_tools": [],
                        "proof_id": "storage_and_fts_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert "demo:../etc/passwd" in vfm.verify_structure(tmp_path, bad_trav_map)["traversal_files"]


def test_user_proofs_exercise_real_frontdoor_daemon_layer3_promotion_and_fail_when_broken(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 2 #8 & #9 + Round 1 #5 & #6: real front-door MCP daemon, Layer 3 promotion refusals, no skipped-as-passed."""
    has_numpy = importlib.util.find_spec("numpy") is not None
    if has_numpy:
        rep = vfm.run_user_proofs(ROOT, include_socket_probes=False)
        assert rep["ok"] is True, rep
        assert rep["checks_unavailable"] == 0
        assert rep["checks_failed"] == 0
        assert rep["skipped_optional_checks"] == {}
        assert rep["checks"]["layer1_neural_controller_rerank"]["passed"] is True
    else:
        # Without optional numpy, default run_user_proofs MUST fail closed (never count unavailable as passed).
        strict_rep = vfm.run_user_proofs(ROOT, include_socket_probes=False)
        assert strict_rep["ok"] is False
        assert strict_rep["checks_unavailable"] == 1
        assert strict_rep["checks"]["layer1_neural_controller_rerank"]["passed"] is False
        assert strict_rep["checks"]["layer1_neural_controller_rerank"]["unavailable"] is True

        rep = vfm.run_user_proofs(ROOT, include_socket_probes=False, core_only=True)
        assert rep["ok"] is True, rep
        assert rep["checks_unavailable"] == 0
        assert rep["checks_failed"] == 0
        assert "layer1_neural_controller_rerank" in rep["skipped_optional_checks"]
        assert "layer1_neural_controller_rerank" not in rep["checks"]

    fd = rep["checks"]["frontdoor_mcp_crud_daemon_roundtrip"]
    assert fd["passed"] is True
    assert fd["daemon_down_failed_honestly"] is True

    l3 = rep["checks"]["layer3_eval_gates_4gate_check"]
    assert l3["passed"] is True
    assert l3["all_clean_gates_passed"] is True
    assert l3["negative_control_caught"] is True
    assert l3["promotion_refused_by_gate"] == {
        "fail_g1": True,
        "fail_g2": True,
        "fail_g3": True,
        "fail_g4": True,
    }
    assert l3["tamper_refused"] is True
    assert l3["clean_promoted"] is True
    assert rep["checks"]["memrl_q_utility_phase_ab"]["passed"] is True

    # Breaking MemRL phase_b_rerank MUST fail memrl_q_utility_phase_ab.
    import memrl_utility as mu

    def _broken_rerank(cands, q_map, *, limit, **kwargs):
        return [dict(c) for c in cands[:limit]], {"broken": True}

    memrl_map = tmp_path / "memrl_only.json"
    memrl_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "memrl_q_utility",
                        "backing_files": ["memrl_utility.py", "knowledge_wiki_tools.py"],
                        "entry_tools": ["record_goal_outcome_tool"],
                        "proof_id": "memrl_q_utility_phase_ab",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(mu, "phase_b_rerank", _broken_rerank)
    broken_memrl = vfm.run_user_proofs(ROOT, memrl_map, include_socket_probes=False)
    assert list(broken_memrl["checks"].keys()) == ["memrl_q_utility_phase_ab"]
    assert broken_memrl["ok"] is False
    assert broken_memrl["checks"]["memrl_q_utility_phase_ab"]["passed"] is False
    monkeypatch.undo()

    # Breaking server.create_entities MUST fail frontdoor_mcp_crud_daemon_roundtrip (Round 2 #8).
    import server

    fd_map = tmp_path / "fd_only.json"
    fd_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "frontdoor_crud_search",
                        "backing_files": ["server.py"],
                        "entry_tools": ["create_entities"],
                        "proof_id": "frontdoor_mcp_crud_daemon_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    async def _broken_create(*args, **kwargs):
        return {"success": False, "error": "injected create failure"}

    orig_create = server.create_entities
    monkeypatch.setattr(server, "create_entities", _broken_create)
    broken_fd = vfm.run_user_proofs(ROOT, fd_map, include_socket_probes=False)
    assert broken_fd["ok"] is False
    assert broken_fd["checks"]["frontdoor_mcp_crud_daemon_roundtrip"]["passed"] is False
    monkeypatch.setattr(server, "create_entities", orig_create)

    # Breaking adapter_registry.promote_adapter so it skips gate refusal MUST fail Layer 3 proof (Round 2 #9).
    from neural_controller.layer3 import adapter_registry as ar

    l3_map = tmp_path / "l3_only.json"
    l3_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "layer3_sdft_consolidation_fail_closed",
                        "backing_files": ["neural_controller/layer3/adapter_registry.py"],
                        "entry_tools": [],
                        "proof_id": "layer3_eval_gates_4gate_check",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _permissive_promote(candidate_id, *, state_dir=None, reason="broken"):
        sdir = ar._resolve_state_dir(state_dir)
        reg = ar._load_registry(sdir)
        reg["active_adapter_id"] = candidate_id
        ar._atomic_write_json(sdir / ar.REGISTRY_FILENAME, reg, mode=0o600)
        return {"promoted": True}

    monkeypatch.setattr(ar, "promote_adapter", _permissive_promote)
    broken_l3 = vfm.run_user_proofs(ROOT, l3_map, include_socket_probes=False)
    assert broken_l3["ok"] is False
    assert broken_l3["checks"]["layer3_eval_gates_4gate_check"]["passed"] is False
    monkeypatch.undo()

    # Breaking hybrid_search MUST fail hybrid_recall_rrf_ranking.
    import hybrid_recall_tools as hrt

    async def _broken_hybrid(*args, **kwargs):
        return {"mode": "hybrid", "results": [{"name": "wrong_item"}]}

    single_map = tmp_path / "hybrid_only.json"
    single_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "hybrid_semantic_recall",
                        "backing_files": ["hybrid_recall_tools.py"],
                        "entry_tools": [],
                        "proof_id": "hybrid_recall_rrf_ranking",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(hrt, "hybrid_search", _broken_hybrid)
    broken_rep = vfm.run_user_proofs(ROOT, single_map, include_socket_probes=False)
    assert list(broken_rep["checks"].keys()) == ["hybrid_recall_rrf_ranking"]
    assert broken_rep["ok"] is False
    assert broken_rep["checks"]["hybrid_recall_rrf_ranking"]["passed"] is False
    monkeypatch.undo()

    # Missing ctags MUST report unavailable=True and ok=False (NEVER passed=True).
    cg_map = tmp_path / "cg_only.json"
    cg_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "codegraph_symbol_index",
                        "backing_files": ["codegraph_indexer.py"],
                        "entry_tools": [],
                        "proof_id": "codegraph_fresh_index_health",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CTAGS_BIN", "/nonexistent/ctags/binary")
    unavail_rep = vfm.run_user_proofs(ROOT, cg_map, include_socket_probes=False)
    assert unavail_rep["ok"] is False
    assert unavail_rep["checks_unavailable"] == 1
    assert unavail_rep["checks_passed"] == 0
    assert unavail_rep["checks"]["codegraph_fresh_index_health"]["passed"] is False
    assert unavail_rep["checks"]["codegraph_fresh_index_health"]["unavailable"] is True
