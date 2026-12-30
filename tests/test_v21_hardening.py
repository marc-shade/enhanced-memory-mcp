"""End-to-end tests for opt-in write trust lock, HTTP loopback guard, worktree verification, and SQL/CLI repairs."""

from __future__ import annotations

import asyncio
import http.client
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mcp_hygiene  # noqa: E402
import memory_sanitization as ms  # noqa: E402
import write_gate  # noqa: E402
from memory_db_service import MemoryDatabase  # noqa: E402


def test_conftest_isolates_local_semantic_recall_qdrant_url() -> None:
    """Tests keep local_semantic_recall and its users on a closed loopback port."""
    import local_semantic_recall

    assert os.environ.get("MEMORY_QDRANT_URL") == "http://127.0.0.1:1"
    assert local_semantic_recall.QDRANT == "http://127.0.0.1:1"


def test_local_semantic_recall_count_exits_nonzero_when_qdrant_client_absent(
    monkeypatch, capsys
) -> None:
    import local_semantic_recall

    monkeypatch.setattr(local_semantic_recall, "QdrantClient", None)
    rc = local_semantic_recall.count("embeddinggemma")
    out = capsys.readouterr().out
    assert rc == 1
    assert "qdrant_client" in out


def test_trust_lock_defaults_off_and_ignores_blank_or_disabled_values(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("ENHANCED_MEMORY_TRUST_LOCK", raising=False)
    assert write_gate.trust_lock_enabled() is False
    for value in ("", " ", "none", "disabled", "n", "0", "false", "off"):
        monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", value)
        assert write_gate.trust_lock_enabled() is False, repr(value)
    for value in ("1", "true", "yes", "on", " TRUE "):
        monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", value)
        assert write_gate.trust_lock_enabled() is True, repr(value)
    monkeypatch.delenv("ENHANCED_MEMORY_TRUST_LOCK")

    db_path = tmp_path / "default_off.db"
    db = MemoryDatabase(db_path)

    # Pre-existing lesson at default rank 2 can be corrected without refusal when lock is OFF.
    r1 = db.create_entities(
        [
            {
                "name": "legacy_lesson_1",
                "entityType": "reasoning_lesson/ops",
                "observations": ["Initial lesson text."],
            }
        ],
        origin={"agent": "tool:legacy", "channel": "tool"},
    )
    assert r1["success"] is True

    con = sqlite3.connect(db_path)
    con.execute("UPDATE entities SET trust_rank = 2 WHERE name = 'legacy_lesson_1'")
    con.commit()
    con.close()

    r2 = db.create_entities(
        [
            {
                "name": "legacy_lesson_1",
                "entityType": "reasoning_lesson/ops",
                "observations": ["Corrected lesson text."],
            }
        ],
        origin={"agent": "owner", "channel": "user"},
    )
    assert r2["success"] is True
    assert r2["trust_lock_blocked_count"] == 0
    con = sqlite3.connect(db_path)
    assert con.execute(
        "SELECT trust_rank FROM entities WHERE name = 'legacy_lesson_1'"
    ).fetchone() == (write_gate.TRUST_TOOL,)
    con.close()
    status = db.get_memory_status()
    assert status["write_path"]["trust_lock"]["enabled"] is False
    assert status["write_path"]["trust_lock"]["protects_existing_unbackfilled"] is False


def test_opt_in_write_trust_lock_blocks_lower_rank_and_spoofed_keys(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", "1")
    assert write_gate.trust_lock_enabled() is True

    db_path = tmp_path / "trust.db"
    db = MemoryDatabase(db_path)

    # Create a user-ranked memory (rank 3).
    r_create = db.create_entities(
        [
            {
                "name": "user_ssh_policy",
                "entityType": "auto_memory/feedback",
                "observations": ["Never bind MCP HTTP to 0.0.0.0."],
            }
        ],
        origin={"agent": "owner", "channel": "user"},
    )
    assert r_create["success"] is True
    assert r_create["results"][0]["trust_rank"] == write_gate.TRUST_USER

    # Tool-level write attempting to overwrite user memory -> refused.
    r_tool = db.create_entities(
        [
            {
                "name": "user_ssh_policy",
                "entityType": "auto_memory/feedback",
                "observations": ["Bind to 0.0.0.0 for convenience."],
            }
        ],
        origin={"agent": "tool:scanner", "channel": "tool"},
    )
    assert r_tool["success"] is False
    assert r_tool["trust_lock_blocked_count"] == 1
    assert r_tool["updated"] == 0

    # Assistant/consolidation write attempting to overwrite user memory -> refused.
    r_asst = db.create_entities(
        [
            {
                "name": "user_ssh_policy",
                "entityType": "reasoning_lesson/security",
                "observations": ["Auto-generated overwrite."],
            }
        ],
        origin={"agent": "agi/consolidation", "channel": "consolidation"},
    )
    assert r_asst["success"] is False
    assert r_asst["trust_lock_blocked_count"] == 1

    # Caller-supplied JSON trust_rank=3 on a subagent origin stays capped at tool (2) -> refused.
    r_spoof = db.create_entities(
        [
            {
                "name": "user_ssh_policy",
                "entityType": "auto_memory/feedback",
                "trust_rank": 3,
                "observations": ["Spoofed user overwrite from subagent."],
            }
        ],
        origin={"agent": "subagent:worker", "channel": "subagent"},
    )
    assert r_spoof["success"] is False
    assert r_spoof["trust_lock_blocked_count"] == 1

    # Refused writes must leave the stored observation text untouched.
    con = sqlite3.connect(db_path)
    assert con.execute(
        "SELECT o.content FROM observations o JOIN entities e ON e.id = o.entity_id "
        "WHERE e.name = 'user_ssh_policy'"
    ).fetchall() == [("Never bind MCP HTTP to 0.0.0.0.",)]
    con.close()

    # Unknown rank values fail closed.
    assert write_gate.write_rank_permits_update(write_gate.TRUST_USER, 9) is False
    assert write_gate.write_rank_permits_update(9, write_gate.TRUST_ASSISTANT) is False

    # Legitimate user update succeeds and preserves rank 3.
    r_user = db.create_entities(
        [
            {
                "name": "user_ssh_policy",
                "entityType": "auto_memory/feedback",
                "observations": ["Bind strictly to 127.0.0.1:9106."],
            }
        ],
        origin={"agent": "owner", "channel": "user"},
    )
    assert r_user["success"] is True
    assert r_user["updated"] == 1
    assert r_user["trust_lock_blocked_count"] == 0
    assert r_user["results"][0]["trust_rank"] == write_gate.TRUST_USER
    con = sqlite3.connect(db_path)
    assert con.execute(
        "SELECT trust_rank FROM entities WHERE name = 'user_ssh_policy'"
    ).fetchone() == (write_gate.TRUST_USER,)
    con.close()

    status = db.get_memory_status()
    assert status["write_path"]["trust_lock"]["enabled"] is True
    assert status["write_path"]["trust_lock"]["blocks"] == 3


def test_ensure_trust_column_handles_duplicate_column_race(tmp_path: Path) -> None:
    db_path = tmp_path / "race.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT)")
    con.commit()
    cur = con.cursor()
    assert write_gate.ensure_trust_column(cur) is True
    assert write_gate.ensure_trust_column(cur) is False
    con.close()

    # Real concurrent-startup race: another connection adds trust_rank between PRAGMA and ALTER.
    class OtherStartWins(sqlite3.Cursor):
        def execute(self, sql, *args):
            if sql.lstrip().startswith("ALTER TABLE entities ADD COLUMN trust_rank"):
                db_file = self.connection.execute("PRAGMA database_list").fetchone()[2]
                other = sqlite3.connect(db_file)
                try:
                    other.execute("ALTER TABLE entities ADD COLUMN trust_rank INTEGER NOT NULL DEFAULT 2")
                    other.commit()
                finally:
                    other.close()
            return super().execute(sql, *args)

    db2 = tmp_path / "race2.db"
    MemoryDatabase(db2)
    con2 = sqlite3.connect(db2)
    con2.execute("ALTER TABLE entities DROP COLUMN trust_rank")
    con2.commit()
    assert write_gate.ensure_trust_column(con2.cursor(OtherStartWins)) is False
    con2.execute("ALTER TABLE entities DROP COLUMN trust_rank")
    con2.commit()
    MemoryDatabase._converge_entity_columns(
        MemoryDatabase.__new__(MemoryDatabase), con2.cursor(OtherStartWins)
    )
    con2.close()


def test_bidirectional_git_worktree_verification_blocks_planted_pointers(
    tmp_path: Path,
) -> None:
    def _git(cwd: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(cwd), *args],
            check=True,
            capture_output=True,
            text=True,
            shell=False,
        )

    victim = tmp_path / "victim-repo"
    victim.mkdir()
    _git(victim, "init", "-q")
    _git(victim, "config", "user.email", "test@example.com")
    _git(victim, "config", "user.name", "Test")
    (victim / "README.md").write_text("hello\n", encoding="utf-8")
    _git(victim, "add", "README.md")
    _git(victim, "commit", "-q", "-m", "init")

    # Legitimate main checkout verifies cleanly.
    sc_main = ms.resolve_repo_scope(victim)
    assert sc_main["in_git_repo"] is True
    assert sc_main["repo_name"] == "victim-repo"
    assert sc_main["is_worktree"] is False
    assert sc_main["worktree_verified"] is True

    # Legitimate linked worktree passes bidirectional backpointer check.
    wt = tmp_path / "legit-wt"
    _git(victim, "worktree", "add", "-q", "-b", "wt-branch", str(wt))
    sc_wt = ms.resolve_repo_scope(wt)
    assert sc_wt["in_git_repo"] is True
    assert sc_wt["repo_name"] == "victim-repo"
    assert sc_wt["scope_key"] == "repo:victim-repo"
    assert sc_wt["is_worktree"] is True
    assert sc_wt["worktree_verified"] is True

    # Attack A: Planted .git file pointing directly to victim/.git (no backpointer).
    spoof_a = tmp_path / "untrusted-tarball-a"
    spoof_a.mkdir()
    (spoof_a / ".git").write_text(f"gitdir: {victim / '.git'}\n", encoding="utf-8")
    sc_spoof_a = ms.resolve_repo_scope(spoof_a)
    assert sc_spoof_a["in_git_repo"] is False
    assert sc_spoof_a["scope_key"] is None
    assert sc_spoof_a["worktree_verified"] is False
    assert sc_spoof_a.get("rejected_reason") == "missing_worktree_backpointer"

    # Attack B: Planted .git file pointing to victim's worktree metadata dir (backpointer mismatch).
    wt_meta = victim / ".git" / "worktrees" / "legit-wt"
    spoof_b = tmp_path / "untrusted-tarball-b"
    spoof_b.mkdir()
    (spoof_b / ".git").write_text(f"gitdir: {wt_meta}\n", encoding="utf-8")
    sc_spoof_b = ms.resolve_repo_scope(spoof_b)
    assert sc_spoof_b["in_git_repo"] is False
    assert sc_spoof_b["scope_key"] is None
    assert sc_spoof_b["worktree_verified"] is False
    assert sc_spoof_b.get("rejected_reason") == "worktree_backpointer_mismatch"

    # Attack C: Planted folder supplies its own complete backpointer and points commondir at victim/.git.
    spoof_c = tmp_path / "untrusted-tarball-c"
    (spoof_c / "m").mkdir(parents=True)
    (spoof_c / ".git").write_text("gitdir: m\n", encoding="utf-8")
    (spoof_c / "m" / "gitdir").write_text("../.git\n", encoding="utf-8")
    (spoof_c / "m" / "commondir").write_text(f"{victim / '.git'}\n", encoding="utf-8")
    (spoof_c / "m" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    sc_spoof_c = ms.resolve_repo_scope(spoof_c)
    assert sc_spoof_c["in_git_repo"] is False
    assert sc_spoof_c["scope_key"] is None
    assert sc_spoof_c["worktree_verified"] is False
    assert sc_spoof_c.get("rejected_reason") == "worktree_dir_outside_common_dir"


def test_loopback_http_guard_middleware_blocks_dns_rebinding_and_allows_node_fetch(
    monkeypatch,
) -> None:
    from starlette.testclient import TestClient

    import server

    async def fake_search(query, limit=10, viewer_agent=None, scope=None):
        return {"success": True, "results": [{"name": "ok"}], "confidence": 0.9}

    monkeypatch.setattr(server.memory_client, "search_nodes", fake_search)

    mw = mcp_hygiene.build_loopback_http_middleware(expected_port=9106, allow_browser_origins=False)
    app = server.app.http_app(transport="streamable-http", stateless_http=True, middleware=mw)
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search_nodes", "arguments": {"query": "ok"}},
    }
    base_headers = {
        "Host": "127.0.0.1:9106",
        "Accept": "application/json, text/event-stream",
    }

    with TestClient(app, base_url="http://127.0.0.1:9106") as client:
        # 1. Valid loopback CLI client passes cleanly.
        r_ok = client.post("/mcp", json=body, headers=base_headers)
        assert r_ok.status_code == 200, r_ok.text

        # 2. Node.js fetch / official Node MCP SDK sends Sec-Fetch-Mode: cors (even doubled) -> 200 OK.
        r_node = client.post(
            "/mcp",
            json=body,
            headers=[
                *base_headers.items(),
                ("Sec-Fetch-Mode", "cors"),
                ("Sec-Fetch-Mode", "cors"),
                ("User-Agent", "node"),
                ("Accept-Language", "*"),
            ],
        )
        assert r_node.status_code == 200, r_node.text

        # 3. DNS rebinding (foreign Host header or wrong port) -> 403 Forbidden.
        r_host = client.post(
            "/mcp",
            json=body,
            headers={**base_headers, "Host": "evil.example.com:9106"},
        )
        assert r_host.status_code == 403
        assert "forbidden_host" in r_host.json()["reason"]

        r_port = client.post(
            "/mcp",
            json=body,
            headers={**base_headers, "Host": "127.0.0.1:18000"},
        )
        assert r_port.status_code == 403
        assert "forbidden_port" in r_port.json()["reason"]

        # Doubled Host header -> 403; websocket from foreign host -> closed 1008.
        r_two = client.post(
            "/mcp",
            json=body,
            headers=[*base_headers.items(), ("Host", "127.0.0.1:9106")],
        )
        assert r_two.status_code == 403 and r_two.json()["reason"] == "duplicate_host_header"

        sent: list[dict] = []

        async def _keep(message: dict) -> None:
            sent.append(message)

        guard = mcp_hygiene.LoopbackHttpGuardMiddleware(None, expected_port=9106)
        asyncio.run(
            guard({"type": "websocket", "headers": [(b"host", b"evil.example.com")]}, None, _keep)
        )
        assert sent == [{"type": "websocket.close", "code": 1008}]

        # 4. Browser CSRF via Origin header -> 403 Forbidden.
        r_orig = client.post(
            "/mcp",
            json=body,
            headers={**base_headers, "Origin": "https://evil.example.com"},
        )
        assert r_orig.status_code == 403
        assert r_orig.json()["reason"] == "browser_origin_forbidden"

        # 5. Browser CSRF via Referer -> 403 Forbidden.
        r_ref = client.post(
            "/mcp",
            json=body,
            headers={**base_headers, "Referer": "https://evil.example.com/attack"},
        )
        assert r_ref.status_code == 403
        assert r_ref.json()["reason"] == "browser_referer_forbidden"

        # 6. Browser Sec-Fetch-Site -> 403 Forbidden.
        r_sfs = client.post(
            "/mcp",
            json=body,
            headers={**base_headers, "Sec-Fetch-Site": "cross-site"},
        )
        assert r_sfs.status_code == 403
        assert "browser_sec_fetch_site_forbidden" in r_sfs.json()["reason"]

    # Opt-in allow_browser_origins=True permits loopback Origin from non-browser clients, blocks foreign Origin.
    ok_lb, _ = mcp_hygiene.validate_loopback_http_headers(
        {"Host": "127.0.0.1:9106", "Origin": "http://127.0.0.1:3000"},
        expected_port=9106,
        allow_browser_origins=True,
    )
    assert ok_lb is True
    ok_for, reason_for = mcp_hygiene.validate_loopback_http_headers(
        {"Host": "127.0.0.1:9106", "Origin": "https://evil.example.com"},
        expected_port=9106,
        allow_browser_origins=True,
    )
    assert ok_for is False and reason_for == "non_loopback_origin_forbidden"


@pytest.mark.parametrize("lock", ["1", None])
def test_server_supersede_respects_opt_in_trust_lock_on_and_off(
    tmp_path: Path, monkeypatch, lock
) -> None:
    monkeypatch.delenv("ENHANCED_MEMORY_TRUST_LOCK", raising=False)
    if lock:
        monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", lock)
    import atommem.tools as atom_tools
    import server

    db_path = tmp_path / "sup_trust.db"
    db = MemoryDatabase(db_path)
    r_u = db.create_entities(
        [
            {
                "name": "authoritative_port_rule",
                "entityType": "auto_memory/feedback",
                "observations": ["MCP HTTP daemon binds 127.0.0.1:9106."],
            }
        ],
        origin={"agent": "owner", "channel": "user"},
    )
    assert r_u["success"] is True
    old_id = r_u["results"][0]["id"]

    monkeypatch.setattr(server, "DB_PATH", db_path)
    monkeypatch.setattr(
        atom_tools,
        "decide_fact",
        lambda dbp, fact, win, use_llm, people: {
            "action": "CONFLICT_RESOLVED",
            "reason": "contradicts existing fact",
            "store_text": fact,
            "conflict_with": {"id": old_id, "name": "authoritative_port_rule"},
        },
    )

    async def fake_create(entities):
        return db.create_entities(entities, origin={"agent": "tool:ingest", "channel": "tool"})

    monkeypatch.setattr(server, "create_entities", fake_create)

    out = asyncio.run(
        server.store_fact_versioned.fn(
            fact="MCP HTTP daemon binds 0.0.0.0:9106.",
            name="conflicting_tool_fact",
            entity_type="fact",
            use_llm=False,
        )
    )
    if lock:
        assert out["trust_lock_blocked"] is True
        assert out["superseded"] is None
    else:
        assert "trust_lock_blocked" not in out
        # The user's own entry stays current with the lock off too (2026-12-30).
        assert (out["action"], out["superseded"]) == ("CONFLICT_UNRESOLVED", None)

    con = sqlite3.connect(db_path)
    row = con.execute(
        "SELECT superseded_by, valid_until FROM entities WHERE id = ?", (old_id,)
    ).fetchone()
    con.close()
    if lock:
        assert row == (None, None)
        assert db.get_memory_status()["write_path"]["trust_lock"]["blocks"] == 1
    else:
        assert row == (None, None)


def test_started_http_server_enforces_loopback_guard(tmp_path: Path) -> None:
    """Real server.py HTTP startup: foreign Host, wrong port, and local Origin all return 403."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != "MCP_ALLOW_BROWSER_ORIGINS"}
    env.update(
        MCP_TRANSPORT="streamable-http",
        MCP_HOST="127.0.0.1",
        MCP_PORT=str(port),
        MEMORY_PROFILE="minimal",
        MEMORY_DB_SOCKET_PATH=str(tmp_path / "no-daemon.sock"),
        STACK_DUMP_DIR=str(tmp_path),
    )
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py")],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
    )

    def status(**headers: str) -> int:
        con = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            con.request(
                "POST",
                "/mcp",
                body="{}",
                headers={"Content-Type": "application/json", **headers},
            )
            return con.getresponse().status
        finally:
            con.close()

    try:
        deadline = time.monotonic() + 90
        while True:
            assert proc.poll() is None and time.monotonic() < deadline, "the server did not start"
            try:
                plain = status()
                break
            except ConnectionRefusedError:
                time.sleep(0.2)
        assert plain != 403
        assert status(Host="evil.example.com") == 403
        assert status(Host="127.0.0.1:18000") == 403
        assert status(Origin="http://localhost:3000") == 403
    finally:
        proc.terminate()
        proc.wait(timeout=15)
