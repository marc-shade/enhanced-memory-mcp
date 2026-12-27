"""Unit and falsification tests for FEATURE_MAP.json and ops/verify_feature_map.py."""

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


def test_feature_map_verifier_falsifies_missing_file_missing_tool_and_traversal(
    tmp_path: Path,
) -> None:
    """Break FEATURE_MAP.json on purpose and confirm the verifier fails closed on every fault."""
    real_mod = tmp_path / "real_mod.py"
    real_mod.write_text("async def real_tool():\n    return {'ok': True}\n", encoding="utf-8")

    # 1. Valid minimal map passes.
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
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert vfm.verify_structure(tmp_path, good_map)["ok"] is True

    # 2. Broken backing file -> MUST fail closed.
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
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_bf = vfm.verify_structure(tmp_path, bad_file_map)
    assert rep_bf["ok"] is False
    assert "demo:nonexistent_mod.py" in rep_bf["missing_files"]

    # 3. Missing entry tool symbol -> MUST fail closed.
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
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_bt = vfm.verify_structure(tmp_path, bad_tool_map)
    assert rep_bt["ok"] is False
    assert {"feature": "demo", "tool": "phantom_tool"} in rep_bt["missing_tools"]

    # 4. Path traversal outside repo_root -> MUST fail closed.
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
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_tr = vfm.verify_structure(tmp_path, bad_trav_map)
    assert rep_tr["ok"] is False
    assert "demo:../etc/passwd" in rep_tr["traversal_files"]


def test_user_proofs_run_end_to_end_in_isolated_sandbox() -> None:
    rep = vfm.run_user_proofs(ROOT, include_socket_probes=False)
    assert rep["ok"] is True, rep
    assert rep["checks"]["storage_and_fts_roundtrip"]["passed"] is True
    assert rep["checks"]["living_page_lifecycle"]["passed"] is True
    assert rep["checks"]["check_graduation_falsification_gate"]["passed"] is True
    assert rep["checks"]["codegraph_fresh_index_health"]["passed"] is True
