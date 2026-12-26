"""Faults a second-provider review found in three memory-server files (2026-11-13).

- visual_memory_tools: a blank AGENTIC_SYSTEM_PATH gave a path relative to the
  working directory and put it first on sys.path; the earlier tests also
  passed if the root were hardcoded to this machine's checkout or taken from
  the working directory, because they imported the module in place.
- agi/consolidation: a failed schema repair was logged as a settings warning
  and the engine carried on with a table every scheduled job fails on.
- ops/systemd: the lifecycle unit always named the live vector collection, so
  a unit rendered for a copy of the store would delete live vectors.

Gaps / not covered: the perception module is never imported and no TPU is
contacted; no scheduled job is executed, only scheduled; systemd itself is a
stand-in (`systemd-analyze` that accepts anything), so the rendered unit's
syntax is not checked here.
"""

import importlib.util
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]

# --- visual_memory_tools ------------------------------------------------------


@pytest.fixture
def load_copy(tmp_path, monkeypatch):
    """Load a COPY of the module from a throwaway tree, from another working directory."""
    tree = tmp_path / "checkout"
    target = tree / "mcp-servers" / "enhanced-memory-mcp" / "visual_memory_tools.py"
    target.parent.mkdir(parents=True)
    shutil.copy(SERVER_DIR / "visual_memory_tools.py", target)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    saved = list(sys.path)

    def _load():
        spec = importlib.util.spec_from_file_location("vmt_copy", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    yield _load, tree.resolve(), elsewhere.resolve()
    sys.path[:] = saved


def test_the_default_root_follows_the_file_not_this_machine_or_the_working_directory(load_copy, monkeypatch):
    load, tree, _ = load_copy
    monkeypatch.delenv("AGENTIC_SYSTEM_PATH", raising=False)
    module = load()
    assert module.PERCEPTION_PATH == tree / "intelligent-agents" / "perception"
    assert sys.path[0] == str(module.PERCEPTION_PATH)


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_override_counts_as_unset(load_copy, monkeypatch, blank):
    load, tree, _ = load_copy
    monkeypatch.setenv("AGENTIC_SYSTEM_PATH", blank)
    module = load()
    assert module.PERCEPTION_PATH == tree / "intelligent-agents" / "perception"
    assert module.PERCEPTION_PATH.is_absolute()


def test_a_relative_override_is_made_absolute_before_it_goes_on_the_import_path(load_copy, monkeypatch):
    load, _, elsewhere = load_copy
    monkeypatch.setenv("AGENTIC_SYSTEM_PATH", "some/root")
    module = load()
    assert module.PERCEPTION_PATH == elsewhere / "some" / "root" / "intelligent-agents" / "perception"
    assert sys.path[0] == str(module.PERCEPTION_PATH) and os.path.isabs(sys.path[0])


def test_no_machine_specific_root_is_left_in_the_module():
    source = (SERVER_DIR / "visual_memory_tools.py").read_text(encoding="utf-8")
    for fragment in ("/Volumes/", "/Users/", "/home/"):
        assert fragment not in source


# --- agi/consolidation --------------------------------------------------------


def _jobs_table_from_the_migration():
    sql = (SERVER_DIR / "migrations" / "002_agi_phase2_temporal_reasoning.sql").read_text(encoding="utf-8")
    match = re.search(r"CREATE TABLE IF NOT EXISTS consolidation_jobs \(.*?\n\);", sql, re.S)
    assert match, "the migration no longer creates consolidation_jobs"
    return match.group(0)


@pytest.fixture
def migration_store(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    with closing(sqlite3.connect(path)) as c:
        c.execute("CREATE TABLE entities (id INTEGER PRIMARY KEY, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        c.execute(_jobs_table_from_the_migration())
        c.commit()
    import agi.consolidation as mod

    monkeypatch.setattr(mod, "DB_PATH", str(path))
    return mod, path


def test_a_job_can_be_scheduled_on_the_table_the_migration_file_creates(migration_store):
    mod, path = migration_store
    job_id = mod.ConsolidationEngine().schedule_consolidation("causal_discovery", 24)
    with closing(sqlite3.connect(path)) as c:
        row = c.execute("SELECT job_type, status, agent_id FROM consolidation_jobs WHERE job_id = ?", (job_id,)).fetchone()
    assert row == ("causal_discovery", "pending", "system-consolidation")


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a file the process cannot write")
def test_a_schema_repair_that_fails_is_raised_not_logged_away(migration_store):
    mod, path = migration_store
    path.chmod(0o444)
    path.parent.chmod(0o555)
    try:
        with pytest.raises(sqlite3.OperationalError):
            mod.ConsolidationEngine()
    finally:
        path.parent.chmod(0o755)
        path.chmod(0o644)


# --- ops/systemd lifecycle unit -----------------------------------------------

INSTALL = SERVER_DIR / "ops" / "systemd" / "install.sh"
LIVE = "enhanced_memory__embeddinggemma"


def _render(tmp_path, **env):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    stand_in = bindir / "systemd-analyze"
    stand_in.write_text("#!/bin/sh\nexit 0\n")
    stand_in.chmod(0o755)
    out = tmp_path / "units"
    full = {k: v for k, v in os.environ.items() if not k.startswith("EM_")}
    full.update({"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "USER": "tester", **env})
    proc = subprocess.run(["/bin/bash", str(INSTALL), "--render-only", str(out)], capture_output=True, text=True, env=full, timeout=30)
    unit = out / "em-lifecycle.service"
    line = next((ln for ln in unit.read_text().splitlines() if ln.startswith("ExecStart=")), "") if unit.exists() else ""
    return proc, line


def test_a_unit_for_the_default_store_names_no_collection(tmp_path):
    proc, line = _render(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "--qdrant-collection" not in line and "@" not in line
    assert f"--db {tmp_path}/home/.claude/enhanced_memories/memory.db --mcp-url" in line


def test_a_unit_for_a_copy_of_the_store_cannot_reach_the_live_collection(tmp_path):
    proc, line = _render(tmp_path, EM_DB=str(tmp_path / "copy.db"))
    assert proc.returncode == 0, proc.stderr
    assert "--qdrant-collection" not in line and LIVE not in line
    assert "EM_QDRANT_COLLECTION is not set" in proc.stderr


def test_the_unit_drops_an_inherited_collection_variable(tmp_path):
    # lifecycle_run.py takes --qdrant-collection's default from this variable, so an
    # inherited value would name the live collection for a copy of the store.
    proc, _ = _render(tmp_path, EM_DB=str(tmp_path / "copy.db"))
    assert proc.returncode == 0, proc.stderr
    unit = (tmp_path / "units" / "em-lifecycle.service").read_text().splitlines()
    assert "UnsetEnvironment=MEMORY_QDRANT_COLLECTION" in unit
    runner = (SERVER_DIR / "ops" / "lifecycle_run.py").read_text(encoding="utf-8")
    assert 'env("MEMORY_QDRANT_COLLECTION")' in runner, "the runner no longer reads this variable; revisit the unit"


def test_the_collection_is_named_only_when_the_installer_is_told_it(tmp_path):
    proc, line = _render(tmp_path, EM_DB="/data/store/memory.db", EM_QDRANT_COLLECTION=LIVE)
    assert proc.returncode == 0, proc.stderr
    assert f"--db /data/store/memory.db --qdrant-collection {LIVE} --mcp-url" in line


@pytest.mark.parametrize("bad", ["a b", "x;id", "$(id)", "-x"])
def test_a_collection_name_that_is_not_a_plain_name_is_refused(tmp_path, bad):
    proc, line = _render(tmp_path, EM_QDRANT_COLLECTION=bad)
    assert proc.returncode == 1 and "bad collection name" in proc.stderr and line == ""
