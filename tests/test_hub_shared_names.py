"""search_nodes lists names from the hub's names-only replica (memory.db.shared).

Gaps / not covered: the replica's own build and screening are tested in
~/.claude/scripts/memory_replica/tests; here it is a small hand-made database
with the same tables.
"""

import asyncio
import sqlite3

import pytest

import server
from hub_shared_names import SHARED_NAME, hub_shared_matches

ROWS = [
    (1, "Process hygiene", "system_rule", "ops"),
    (2, "Check for orphan processes on cluster nodes", "reference", "ops"),
    (3, "spectral_graph_theory", "theorem", "research"),
    (4, "graph_neural_network_pattern", "algorithm", None),
    (5, "PhoenixCortexArchitecture", "architecture", "harness"),
]


def _replica(folder, rows=ROWS, mode="metadata-only"):
    conn = sqlite3.connect(folder / SHARED_NAME)
    conn.execute("CREATE TABLE replica_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT, entity_type TEXT)"
    )
    conn.execute("CREATE TABLE memory_scope (entity_name TEXT PRIMARY KEY, scope TEXT)")
    conn.executemany(
        "INSERT INTO replica_meta VALUES (?, ?)",
        [("mode", mode), ("built_at_utc", "2026-12-19 20:20:00")],
    )
    for eid, name, etype, scope in rows:
        conn.execute("INSERT INTO entities VALUES (?, ?, ?)", (eid, name, etype))
        if scope:
            conn.execute("INSERT INTO memory_scope VALUES (?, ?)", (name, scope))
    conn.commit()
    conn.close()


def _names(found):
    return [n["name"] for n in found["names"]]


def test_no_replica_means_no_key(tmp_path):
    assert hub_shared_matches(tmp_path, "graph", 10) is None
    assert list(tmp_path.iterdir()) == []  # looking never creates the file


def test_best_match_first_with_type_scope_and_age(tmp_path):
    _replica(tmp_path)
    found = hub_shared_matches(tmp_path, "spectral graph", 10)
    assert found["names"] == [
        {
            "name": "spectral_graph_theory",
            "entity_type": "theorem",
            "scope": "research",
        },
        {
            "name": "graph_neural_network_pattern",
            "entity_type": "algorithm",
            "scope": None,
        },
    ]
    assert found["hub"] == "mac-studio"
    assert found["built_at_utc"] == "2026-12-19 20:20:00"


def test_whole_words_only_and_camel_case_split(tmp_path):
    _replica(tmp_path)
    assert hub_shared_matches(tmp_path, "grap", 10) is None
    assert _names(hub_shared_matches(tmp_path, "cortex", 10)) == [
        "PhoenixCortexArchitecture"
    ]


def test_limit_scope_and_names_already_found(tmp_path):
    _replica(tmp_path)
    assert len(_names(hub_shared_matches(tmp_path, "graph", 1))) == 1
    assert _names(hub_shared_matches(tmp_path, "graph", 10, scope="research")) == [
        "spectral_graph_theory"
    ]
    only = hub_shared_matches(
        tmp_path, "graph", 10, exclude=frozenset({"spectral_graph_theory"})
    )
    assert _names(only) == ["graph_neural_network_pattern"]


def test_an_unreadable_replica_is_an_error_not_an_empty_answer(tmp_path):
    (tmp_path / SHARED_NAME).write_bytes(b"not a database at all" * 100)
    assert "could not be read" in hub_shared_matches(tmp_path, "graph", 10)["error"]


@pytest.mark.parametrize("mode", ["full", "", "other"])
def test_another_mode_is_not_read(tmp_path, mode):
    _replica(tmp_path, mode=mode)
    found = hub_shared_matches(tmp_path, "graph", 10)
    assert set(found) == {"error"}


def _break_name(folder, value):
    conn = sqlite3.connect(folder / SHARED_NAME)
    conn.execute(f"UPDATE entities SET name = {value} WHERE id = 1")
    conn.commit()
    conn.close()


NOT_UTF8 = "CAST(x'70726976617465207469746c6520ff' AS TEXT)"  # "private title " + 0xff


@pytest.mark.parametrize("mode", ["metadata-only", "full"])
def test_an_error_never_quotes_a_stored_name(tmp_path, mode):
    _replica(tmp_path, mode=mode)
    _break_name(tmp_path, NOT_UTF8)
    found = hub_shared_matches(tmp_path, "graph", 10)
    assert set(found) == {"error"} and "private" not in found["error"]
    assert ("names-only" in found["error"]) == (mode == "full")  # mode is judged first


@pytest.mark.parametrize("value", ["x'00ff'", "NULL", NOT_UTF8])
def test_a_malformed_name_does_not_cost_the_local_results(tmp_path, monkeypatch, value):
    _replica(tmp_path)
    _break_name(tmp_path, value)
    own = [{"name": "local note"}]
    out = _search(monkeypatch, tmp_path, {"success": True, "results": own})
    assert out["results"] == own
    assert set(out["shared_from_hub"]) == {"error"}


def test_an_unreadable_folder_does_not_cost_the_local_results(tmp_path, monkeypatch):
    # some Python versions raise PermissionError from is_file() on a folder without access (agy 2026-12-20)
    _replica(tmp_path)

    def denied(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(type(tmp_path), "is_file", denied)
    own = [{"name": "local note"}]
    out = _search(monkeypatch, tmp_path, {"success": True, "results": own})
    assert out["results"] == own and set(out["shared_from_hub"]) == {"error"}


def _search(monkeypatch, folder, response, **kw):
    async def fake(query, limit, viewer_agent, scope):
        return response

    monkeypatch.setattr(server.memory_client, "search_nodes", fake)
    monkeypatch.setattr(server, "MEMORY_DIR", folder)
    tool = getattr(server.search_nodes, "fn", server.search_nodes)
    return asyncio.run(tool(query="graph", **kw))


def test_search_nodes_keeps_own_results_apart(tmp_path, monkeypatch):
    _replica(tmp_path)
    own = [{"name": "spectral_graph_theory"}]
    out = _search(monkeypatch, tmp_path, {"success": True, "results": own})
    assert out["results"] == own and out["count"] == 1
    assert _names(out["shared_from_hub"]) == ["graph_neural_network_pattern"]


def test_search_nodes_finds_the_replica_when_the_database_is_elsewhere(
    tmp_path, monkeypatch
):
    # ai-lab keeps its database under /data; the hub installs in ~/.claude
    home, data = tmp_path / "home", tmp_path / "data"
    installed = home / ".claude" / "enhanced_memories"
    installed.mkdir(parents=True)
    data.mkdir()
    _replica(installed)
    monkeypatch.setenv("HOME", str(home))
    out = _search(monkeypatch, data, {"success": True, "results": []})
    assert "spectral_graph_theory" in _names(out["shared_from_hub"])


def test_search_nodes_without_a_replica_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    out = _search(monkeypatch, tmp_path, {"success": True, "results": []})
    assert set(out) == {"query", "count", "confidence", "low_confidence", "results"}


def test_search_nodes_passes_scope_through(tmp_path, monkeypatch):
    _replica(tmp_path)
    out = _search(
        monkeypatch, tmp_path, {"success": True, "results": []}, scope="research"
    )
    assert _names(out["shared_from_hub"]) == ["spectral_graph_theory"]
