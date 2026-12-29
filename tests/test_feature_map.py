"""Unit and regression tests for FEATURE_MAP.json and ops/verify_feature_map.py."""

from __future__ import annotations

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
    assert "hybrid_recall_rrf_ranking" in rep["mapped_proof_ids"]
    assert "layer1_neural_controller_rerank" in rep["mapped_proof_ids"]
    assert "layer3_eval_gates_4gate_check" in rep["mapped_proof_ids"]
    assert "memrl_q_utility_phase_ab" in rep["mapped_proof_ids"]


def test_feature_map_verifier_falsifies_missing_file_tool_traversal_and_unknown_proof_id(
    tmp_path: Path,
) -> None:
    """Finding #6: missing or unknown proof_id MUST fail structural verification."""
    real_mod = tmp_path / "real_mod.py"
    real_mod.write_text("async def real_tool():\n    return {'ok': True}\n", encoding="utf-8")

    # 1. Valid minimal map with known allowlisted proof_id passes.
    good_map = tmp_path / "good.json"
    good_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["real_mod.py"],
                        "entry_tools": ["real_tool"],
                        "proof_id": "storage_and_fts_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert vfm.verify_structure(tmp_path, good_map)["ok"] is True

    # 2. Missing proof_id -> MUST fail closed.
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

    # 3. Unknown/misspelled proof_id -> MUST fail closed.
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

    # 4. Broken backing file, missing tool, and path traversal still fail closed.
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

    bad_tool_map = tmp_path / "bad_tool.json"
    bad_tool_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "features": [
                    {
                        "id": "demo",
                        "backing_files": ["real_mod.py"],
                        "entry_tools": ["phantom_tool"],
                        "proof_id": "storage_and_fts_roundtrip",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert {"feature": "demo", "tool": "phantom_tool"} in vfm.verify_structure(tmp_path, bad_tool_map)["missing_tools"]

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


def test_user_proofs_dispatch_from_map_exercise_shipped_layer3_and_never_pass_skipped(
    tmp_path: Path, monkeypatch
) -> None:
    """Findings #5, #6, #13: real map-driven proofs, shipped eval_gates.py, no skipped-as-passed, no fake_tok."""
    # Verify no fake_tok identifier remains in ops/verify_feature_map.py (Finding #13).
    src = (ROOT / "ops" / "verify_feature_map.py").read_text(encoding="utf-8")
    assert "fake_tok" not in src

    # Run full map-driven user proofs on the real repository FEATURE_MAP.json.
    rep = vfm.run_user_proofs(ROOT, include_socket_probes=False)
    assert rep["ok"] is True, rep
    assert rep["checks_unavailable"] == 0
    assert rep["checks_failed"] == 0
    assert rep["checks"]["layer3_eval_gates_4gate_check"]["passed"] is True
    assert rep["checks"]["layer3_eval_gates_4gate_check"]["all_clean_gates_passed"] is True
    assert rep["checks"]["layer3_eval_gates_4gate_check"]["clean_g3_passed"] is True
    assert rep["checks"]["layer3_eval_gates_4gate_check"]["negative_control_caught"] is True
    assert not rep["checks"]["layer3_eval_gates_4gate_check"].get("skipped")
    assert rep["checks"]["hybrid_recall_rrf_ranking"]["passed"] is True
    assert rep["checks"]["layer1_neural_controller_rerank"]["passed"] is True
    assert rep["checks"]["layer2_distiller_and_deep_scan"]["passed"] is True
    assert rep["checks"]["memrl_q_utility_phase_ab"]["passed"] is True

    # Breaking MemRL phase_b_rerank MUST fail memrl_q_utility_phase_ab (Finding #6).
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
                        "backing_files": ["memrl_utility.py"],
                        "entry_tools": [],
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

    # Breaking hybrid_search MUST fail hybrid_recall_rrf_ranking (Finding #6).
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

    # Missing ctags MUST report unavailable=True and ok=False (NEVER passed=True, Finding #5).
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
