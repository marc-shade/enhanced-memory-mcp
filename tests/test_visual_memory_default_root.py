"""The visual memory tools find the perception module without a hardcoded root.

Until 2026-11-13 the macOS default was a path on a network share that no longer
exists on the main node, so the import failed unless AGENTIC_SYSTEM_PATH was set.

Gaps / not covered: these tests check where the module looks, not that the
perception module imports or that a TPU is reachable.
"""

import importlib
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVER_DIR.parents[1]


@pytest.fixture
def load_module(monkeypatch):
    """Import visual_memory_tools fresh and undo its sys.path change afterwards."""
    monkeypatch.syspath_prepend(str(SERVER_DIR))
    saved_path = list(sys.path)

    def _load():
        sys.modules.pop("visual_memory_tools", None)
        return importlib.import_module("visual_memory_tools")

    yield _load
    sys.modules.pop("visual_memory_tools", None)
    sys.path[:] = saved_path


def test_default_root_is_the_checkout_the_file_lives_in(load_module, monkeypatch):
    monkeypatch.delenv("AGENTIC_SYSTEM_PATH", raising=False)
    module = load_module()
    assert module.PERCEPTION_PATH == REPO_ROOT / "intelligent-agents" / "perception"
    if (REPO_ROOT / "intelligent-agents").is_dir():
        assert module.PERCEPTION_PATH.is_dir()
    assert sys.path[0] == str(module.PERCEPTION_PATH)


def test_environment_variable_overrides_the_default(load_module, monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTIC_SYSTEM_PATH", str(tmp_path))
    module = load_module()
    assert module.PERCEPTION_PATH == tmp_path / "intelligent-agents" / "perception"


def test_no_network_share_path_is_left_in_the_module():
    source = (SERVER_DIR / "visual_memory_tools.py").read_text(encoding="utf-8")
    assert "/Volumes/" not in source
