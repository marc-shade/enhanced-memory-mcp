"""A codegraph miss must say WHY it missed.

Regression test for the defect measured 2026-09-08: `codegraph_search("classify_prompt")`
returned `{"success": true, "results": []}` for a symbol that plainly exists in the repo,
because the index covered only `mcp-servers/` (247 files against 1,427 tracked Python
files) and 145 of those 247 files no longer existed on disk. A well-formed empty was
indistinguishable from a real negative, so the honest answer "I have not indexed that"
was delivered as the confident answer "that does not exist".

Every response therefore carries an `index` block with coverage and staleness, and a
miss is labelled `resolved: False`. These tests build their own tiny index in a temp DB
so they assert on the contract rather than on whatever the live index happens to hold.

Gaps / not covered: this does not test `codegraph_index` itself (it shells out to
Universal Ctags and does a full clear), nor the accuracy of recorded line numbers.
"""

import asyncio
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_codegraph_tools import (  # noqa: E402
    register_knowledge_codegraph_tools,
)


class _MockApp:
    """Minimal stand-in for the FastMCP app: collects @app.tool() registrations."""

    def __init__(self):
        self.tools = {}

    def tool(self):
        def deco(fn):
            self.tools[fn.__name__] = fn
            return fn

        return deco


def _seeded_db(tmpdir: str, present_file: str, missing_file: str) -> str:
    """An index holding two symbols: one whose file exists, one whose file does not."""
    db = os.path.join(tmpdir, "cg.db")
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE code_symbols (
            id INTEGER PRIMARY KEY, name TEXT, file TEXT, line INTEGER,
            kind TEXT, language TEXT
        );
        CREATE TABLE code_edges (
            id INTEGER PRIMARY KEY, from_symbol_id INTEGER, to_symbol_id INTEGER,
            edge_kind TEXT, ambiguous INTEGER
        );
        """
    )
    conn.execute(
        "INSERT INTO code_symbols (id, name, file, line, kind, language) "
        "VALUES (1, 'indexed_symbol', ?, 10, 'function', 'Python')",
        (present_file,),
    )
    conn.execute(
        "INSERT INTO code_symbols (id, name, file, line, kind, language) "
        "VALUES (2, 'ghost_symbol', ?, 20, 'function', 'Python')",
        (missing_file,),
    )
    conn.commit()
    conn.close()
    return db


@pytest.fixture()
def tools():
    """Register the codegraph tools against a seeded temp index."""
    import knowledge_codegraph_tools as kct

    with tempfile.TemporaryDirectory() as tmpdir:
        present = os.path.join(tmpdir, "real_module.py")
        Path(present).write_text("def indexed_symbol():\n    pass\n")
        missing = os.path.join(tmpdir, "deleted_module.py")  # never created
        db = _seeded_db(tmpdir, present, missing)
        kct._HEALTH_CACHE = None  # health is process-cached; isolate each test
        app = _MockApp()
        register_knowledge_codegraph_tools(app, db)
        yield app.tools
        kct._HEALTH_CACHE = None


def test_miss_reports_coverage_not_just_emptiness(tools):
    """A symbol outside the index returns an index block explaining the miss."""
    r = asyncio.run(tools["codegraph_search"]("definitely_not_indexed"))
    assert r["results"] == []
    assert "index" in r, (
        "an empty result must carry coverage; otherwise it reads as absence"
    )
    assert r["index"]["note"], "the index block must explain how to read the miss"


def test_miss_on_symbol_lookup_is_labelled_unresolved(tools):
    """callers/callees/impact mark a miss `resolved: False` rather than returning a bare []."""
    for tool in ("codegraph_callers", "codegraph_callees", "codegraph_impact"):
        r = asyncio.run(tools[tool]("definitely_not_indexed"))
        assert r["match_count"] == 0
        assert r.get("resolved") is False, f"{tool} did not label the miss unresolved"
        assert r.get("index"), f"{tool} miss carried no coverage block"


def test_staleness_is_reported_when_indexed_files_are_gone(tools):
    """The index block counts indexed files that no longer exist on disk."""
    r = asyncio.run(tools["codegraph_search"]("indexed_symbol"))
    health = r["index"]
    assert health["files"] == 2
    assert health["files_missing_on_disk"] == 1, (
        "a file recorded in the index but absent from disk must be counted; "
        "silent staleness is how wrong line numbers get believed"
    )
    assert "no longer exist" in health["note"]


def test_hit_still_resolves_and_carries_coverage(tools):
    """The fix must not suppress real answers: an in-scope symbol still resolves."""
    r = asyncio.run(tools["codegraph_callers"]("indexed_symbol"))
    assert r["match_count"] == 1
    assert r.get("resolved") is True
    assert r["matches"][0]["file"].endswith("real_module.py")
    assert r.get("index"), (
        "a hit must carry coverage too; its line may still have drifted"
    )
