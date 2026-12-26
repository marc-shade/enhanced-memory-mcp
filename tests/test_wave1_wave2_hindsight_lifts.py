#!/usr/bin/env python3
"""
Unit and integration tests for Wave 1 & Wave 2 clean-room lifts:
  1. `temporal_query`: multi-range natural-language date parsing (`text2date`)
     + soft temporal overlap scoring + fused_recall integration.
  2. `secret_scrubber`: default-on 46-pattern write-time redaction/blocking
     across ALL entity fields (observations, context, metadata, nested dicts),
     Luhn validation, ASCII boundaries, and `memory_db_service.create_entities`.
  3. `memory_sanitization`: `strip_injected_memory` feedback-loop prevention
     and worktree-aware `resolve_repo_scope`.
  4. `living_pages`: StructuredDocument v2 content-hash blocks (`b<8hex>`),
     typed `delta_ops`, structural drift guards, grounded retraction detection,
     earlier-state temporal bracket rule, FTS5 search, and safe 0600 export.
  5. `mcp_hygiene`: FastMCP 2.x `ToolAnnotations` classification +
     `ToolToleranceMiddleware` argument normalization.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest

import living_pages
import mcp_hygiene
import memory_sanitization
import secret_scrubber
import temporal_query


# --------------------------------------------------------------------------- #
# 1. Temporal Query (text2date / hs-date-1)
# --------------------------------------------------------------------------- #


def test_temporal_query_multi_range_and_traps() -> None:
    pytest.importorskip("text2date")
    assert temporal_query.temporal_backend_available() is True
    ref = dt.date(2026, 12, 21)

    r_week = temporal_query.parse_temporal_ranges("what did I decide last week?", ref)
    assert r_week == [{"start": "2026-12-14", "end": "2026-12-20"}]

    # Multi-range preservation (unlike wrappers that drop the second range)
    r_multi = temporal_query.parse_temporal_ranges("compare May 2025 and June 2026", ref)
    assert len(r_multi) == 2
    assert r_multi[0] == {"start": "2025-05-01", "end": "2025-05-31"}
    assert r_multi[1] == {"start": "2026-06-01", "end": "2026-06-30"}

    # Non-date traps must return empty list
    assert temporal_query.parse_temporal_ranges("remind me that April is allergic", ref) == []
    assert temporal_query.parse_temporal_ranges("she may have been right about Office 2019", ref) == []
    assert temporal_query.parse_temporal_ranges("how do we deploy on ai-lab?", ref) == []


def test_temporal_overlap_score_in_near_and_outside() -> None:
    ranges = [{"start": "2026-12-14", "end": "2026-12-20"}]
    assert temporal_query.temporal_overlap_score({"created_at": "2026-12-17 09:00:00"}, ranges) == 1.0
    assert temporal_query.temporal_overlap_score({"created_at": "2026-12-10 09:00:00"}, ranges) == 0.5
    assert temporal_query.temporal_overlap_score({"created_at": "2025-01-01 09:00:00"}, ranges) == 0.0
    # Reading an old memory today (last_accessed only) must NOT score as overlapping
    assert temporal_query.temporal_overlap_score({"last_accessed": "2026-12-17 09:00:00"}, ranges) == 0.0


def test_fused_recall_applies_temporal_boost_and_emits_ranges(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("text2date")
    import semantic_vector_tools as svt

    db = tmp_path / "temporal.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            superseded_by INTEGER,
            valid_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO entities (name, entity_type, created_at)
        VALUES
            ('old_decision', 'decision', '2025-02-10 12:00:00'),
            ('march_decision', 'decision', '2026-03-15 12:00:00');
        """
    )
    con.commit()
    con.close()

    async def fake_search_nodes(query, limit, viewer, scope, match=None):
        return {
            "success": True,
            "results": [
                {"name": "old_decision", "entityType": "decision"},
                {"name": "march_decision", "entityType": "decision"},
            ],
        }

    async def fake_semantic_recall_json(*args, **kwargs):
        return json.dumps({"error": "dense offline for unit test", "results": []})

    monkeypatch.setattr(svt, "semantic_recall_json", fake_semantic_recall_json)
    monkeypatch.setenv("MEMORY_TEMPORAL_BOOST", "0.20")
    monkeypatch.setenv("ENHANCED_MEMORY_NEURAL_MCP_RERANK", "0")

    raw = asyncio.run(
        svt.fused_recall_json(
            db,
            "what happened in March 2026?",
            limit=5,
            search_nodes_fn=fake_search_nodes,
        )
    )
    data = json.loads(raw)
    assert data["temporal_ranges"] == [{"start": "2026-03-01", "end": "2026-03-31"}]
    # march_decision was rank 2 lexically, but temporal boost lifts it above rank 1 old_decision
    assert data["results"][0]["name"] == "march_decision"
    assert data["results"][0]["temporal_match"] == 1.0


# --------------------------------------------------------------------------- #
# 2. Default-On Write-Time Secret/PII Scrubber
# --------------------------------------------------------------------------- #


def _luhn_number(prefix15: str) -> str:
    """Compute valid 16-digit Luhn check digit for synthetic test data."""
    total = 0
    for idx, ch in enumerate(prefix15[::-1]):
        n = int(ch)
        if idx % 2 == 0:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    check = (10 - (total % 10)) % 10
    return prefix15 + str(check)


def test_secret_scrubber_patterns_luhn_and_all_fields() -> None:
    assert len(secret_scrubber.KNOWN_PATTERN_LABELS) >= 45
    assert secret_scrubber.secret_action() == "redact"

    # Synthetic tokens constructed dynamically to avoid static literal triggers
    tok_ant = "sk-" + "ant-" + "A" * 24
    tok_gh = "ghp_" + "B" * 36
    tok_pg = "postgresql://" + "svc_user:Sup3rS3cret@" + "10.0.0.5:5432/appdb"
    tok_pem = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAtestholder\n"
        "-----END " + "RSA PRIVATE KEY-----"
    )
    tok_card = _luhn_number("453201511283036")
    tok_bad_card = tok_card[:-1] + str((int(tok_card[-1]) + 1) % 10)

    entity = {
        "name": "deploy_note",
        "entityType": "note",
        "observations": [
            f"Anthropic token {tok_ant} and card {tok_card}",
            f"Invalid Luhn {tok_bad_card} stays untouched",
            f"PEM block:\n{tok_pem}",
        ],
        "context": f"DB url is {tok_pg}",
        "metadata": {"nested": {"pat": f"CJK前{tok_gh}後"}},
    }

    cleaned, hits = secret_scrubber.scrub_entity(entity, action="redact")
    assert cleaned is not None
    assert tok_ant not in json.dumps(cleaned)
    assert tok_gh not in json.dumps(cleaned)
    assert "Sup3rS3cret" not in json.dumps(cleaned)
    assert "MIIEowIBAAKCAQEAtestholder" not in json.dumps(cleaned)
    assert tok_card not in json.dumps(cleaned)
    # Invalid Luhn checksum must NOT be redacted
    assert tok_bad_card in cleaned["observations"][1]
    # All fields (context + nested metadata + CJK adjacency) were scrubbed
    assert "[REDACTED:db_url_postgres]" in cleaned["context"]
    assert "[REDACTED:github_token]" in cleaned["metadata"]["nested"]["pat"]
    assert "[REDACTED:anthropic_key]" in cleaned["observations"][0]
    assert "[REDACTED:credit_card]" in cleaned["observations"][0]
    assert "[REDACTED:private_key_pem]" in cleaned["observations"][2]

    # Fingerprints never leak raw secret
    for h in hits:
        assert tok_ant not in h["fingerprint"]
        assert tok_gh not in h["fingerprint"]

    # Block mode drops the entity entirely
    blocked, b_hits = secret_scrubber.scrub_entity(entity, action="block")
    assert blocked is None
    assert len(b_hits) >= 5


def test_memory_db_service_scrubs_secrets_and_strips_recall_on_write(tmp_path: Path, monkeypatch) -> None:
    import memory_db_service

    db = tmp_path / "em.db"
    svc = memory_db_service.MemoryDatabase(db_path=db)

    tok_gh = "ghp_" + "Z" * 36
    injected = (
        "Real observation about node setup with key "
        + tok_gh
        + "\n[memory-recall] Possibly relevant stored memories:\n- old_mem (sim 0.8): stale"
    )
    resp = svc.create_entities(
        [{"name": "scrub_test_ent", "entityType": "note", "observations": [injected]}],
        origin="pytest",
    )
    assert resp["success"] is True
    assert resp["secrets_redacted_count"] == 1
    assert resp["secret_redactions"][0]["action"] == "redacted"

    con = sqlite3.connect(db)
    obs_rows = [r[0] for r in con.execute("SELECT content FROM observations").fetchall()]
    con.close()
    assert obs_rows, "scrubbed observation must be stored"
    assert tok_gh not in obs_rows[0]
    assert "[REDACTED:github_token]" in obs_rows[0]
    assert "[memory-recall]" not in obs_rows[0]
    assert "old_mem" not in obs_rows[0]

    status = svc.get_memory_status()
    assert status["write_path"]["secret_defense"]["action"] == "redact"
    assert status["write_path"]["secret_defense"]["redacted"] >= 1

    # Block mode refuses write and bumps blocked counter
    monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "block")
    resp_blk = svc.create_entities(
        [{"name": "blocked_ent", "entityType": "note", "observations": [f"token {tok_gh}"]}],
        origin="pytest",
    )
    assert resp_blk["secrets_blocked_count"] == 1
    assert resp_blk["created"] == 0


# --------------------------------------------------------------------------- #
# 3. Memory Sanitization & Worktree-Aware Repo Scoping
# --------------------------------------------------------------------------- #


def test_strip_injected_memory_removes_hook_and_xml_blocks() -> None:
    sample = (
        "Fix the OWM checkpoint lock.\n\n"
        "[memory-recall] Possibly relevant stored memories (verify before relying):\n"
        "- entity_a (sim 0.72, p 0.88): old fact\n"
        "- entity_b (sim 0.65, p 0.81): another fact\n\n"
        "<recalled_memory>\ninjected context block\n</recalled_memory>\n"
        "<hindsight_page_refresh>stale hint</hindsight_page_refresh>\n"
        "[distilled-strategy] use uv sync\n"
        "Keep this final requirement intact."
    )
    cleaned = memory_sanitization.strip_injected_memory(sample)
    assert "Fix the OWM checkpoint lock." in cleaned
    assert "Keep this final requirement intact." in cleaned
    assert "entity_a" not in cleaned
    assert "injected context block" not in cleaned
    assert "stale hint" not in cleaned
    assert "[distilled-strategy]" not in cleaned


def test_resolve_repo_scope_handles_worktrees(tmp_path: Path, monkeypatch) -> None:
    # Run against current repo (this test file sits inside a git checkout or worktree)
    here = Path(__file__).resolve().parent
    info = memory_sanitization.resolve_repo_scope(here)
    assert info["in_git_repo"] is True
    assert info["repo_name"] in {"enhanced-memory-mcp", "agentic-system"}
    assert info["scope_key"] == f"repo:{info['repo_name']}"
    # Non-git directory returns clean False. The temp folder can itself sit inside a
    # checkout (TMPDIR on mac-studio does), so git is told not to look above it.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.resolve().parent))
    non_git = memory_sanitization.resolve_repo_scope(tmp_path)
    assert non_git["in_git_repo"] is False
    assert non_git["scope_key"] is None


# --------------------------------------------------------------------------- #
# 4. Living Wiki Pages (StructuredDocument, delta_ops, retractions, brackets)
# --------------------------------------------------------------------------- #


def test_living_pages_end_to_end_delta_drift_retraction_and_export(tmp_path: Path) -> None:
    db = tmp_path / "living.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            superseded_by INTEGER,
            valid_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO entities (name, entity_type) VALUES ('fact_current', 'fact');
        INSERT INTO entities (name, entity_type) VALUES ('fact_will_supersede', 'fact');
        INSERT INTO entities (name, entity_type) VALUES ('fact_replacement', 'fact');
        """
    )
    con.commit()
    con.close()

    # 1. Upsert structured page with a markdown table + grounded claims
    created = living_pages.upsert_living_page(
        db,
        slug="architecture/memory-stack",
        folder="/architecture",
        title="Memory Stack",
        question="How does enhanced-memory work across the cluster?",
        sections=[
            {
                "heading": "Nodes",
                "blocks": [
                    {
                        "markdown": "| Node | Role |\n|---|---|\n| mbp-max | Primary |\n| ai-lab | GPU |",
                        "based_on": ["fact_current"],
                        "updated_at": "2026-12-20T12:00:00Z",
                    }
                ],
            },
            {
                "heading": "Decisions",
                "blocks": [
                    {
                        "markdown": "We use SQLite + Qdrant on all four nodes.",
                        "based_on": ["fact_will_supersede"],
                        "updated_at": "2026-12-20T12:00:00Z",
                    }
                ],
            },
        ],
    )
    assert created["success"] is True
    assert created["revision"] == 1
    nodes_block = created["document"]["sections"][0]["blocks"][0]
    dec_block = created["document"]["sections"][1]["blocks"][0]
    assert nodes_block["id"].startswith("b") and len(nodes_block["id"]) == 9

    # 2. Earlier-state temporal bracket rule: older fact must NOT overwrite newer claim
    delta_old = living_pages.apply_living_page_delta(
        db,
        "architecture/memory-stack",
        ops=[
            {
                "op": "replace_block",
                "block_id": dec_block["id"],
                "markdown": "Previously evaluated single-node SQLite only.",
                "incoming_ts": "2026-11-01T00:00:00Z",
                "based_on": ["fact_current"],
            }
        ],
    )
    assert delta_old["success"] is True
    assert delta_old["revision"] == 2
    # Unmentioned Nodes block stayed byte-identical with exact same ID
    assert delta_old["document"]["sections"][0]["blocks"][0]["id"] == nodes_block["id"]
    updated_dec = delta_old["document"]["sections"][1]["blocks"][0]
    assert updated_dec["markdown"].startswith("We use SQLite + Qdrant on all four nodes.")
    assert "(2026-11-01: Previously evaluated single-node SQLite only.)" in updated_dec["markdown"]

    # 3. Structural drift guard blocks collapsing a table into plain prose
    drift_attempt = living_pages.apply_living_page_delta(
        db,
        "architecture/memory-stack",
        ops=[
            {
                "op": "replace_block",
                "block_id": nodes_block["id"],
                "markdown": "Nodes are mbp-max and ai-lab.",
            }
        ],
    )
    assert drift_attempt["success"] is False
    assert drift_attempt["drift"]["collapsed_tables"] is True
    # Revision did NOT advance on rejected drift
    assert living_pages.get_living_page(db, "architecture/memory-stack")["revision"] == 2

    # 4. Retraction detection flags superseded/deleted sources + new entities past watermark
    con = sqlite3.connect(db)
    con.execute(
        "UPDATE entities SET superseded_by = (SELECT id FROM entities WHERE name = 'fact_replacement') "
        "WHERE name = 'fact_will_supersede'"
    )
    con.execute("INSERT INTO entities (name, entity_type) VALUES ('brand_new_fact', 'fact')")
    con.commit()
    con.close()

    retract = living_pages.check_living_page_retractions(db, slug="architecture/memory-stack")
    assert retract["pages_needing_retraction"] == 1
    rep = retract["reports"][0]
    assert rep["needs_retraction"] is True
    assert rep["retracted_blocks"][0]["reasons"][0]["status"] == "superseded"
    assert rep["retracted_blocks"][0]["reasons"][0]["superseded_by"] == "fact_replacement"
    assert rep["pending_new_entities"] == 1
    assert rep["pending_sample"][0]["name"] == "brand_new_fact"

    # 5. FTS5 search finds the living page
    found = living_pages.search_living_pages(db, "Qdrant cluster")
    assert found["results"] and found["results"][0]["slug"] == "architecture/memory-stack"

    # 6. Markdown export projects YAML frontmatter with 0600 permissions
    export_dir = tmp_path / "exported_wiki"
    exp = living_pages.export_living_pages_markdown(db, export_dir)
    assert exp["exported_count"] == 1
    out_file = Path(exp["files"][0])
    assert out_file.exists()
    mode = stat.S_IMODE(out_file.stat().st_mode)
    assert mode == 0o600
    body = out_file.read_text(encoding="utf-8")
    assert "slug: \"architecture/memory-stack\"" in body
    assert "# Memory Stack" in body


def test_living_pages_retraction_production_schema_quarantine_and_archive(tmp_path: Path) -> None:
    """Regression: production memory.db stores tier/archived_at on entities, visibility on entity_visibility."""
    db = tmp_path / "prod_shape.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working',
            archived_at TIMESTAMP,
            superseded_by INTEGER,
            valid_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE entity_visibility (
            entity_id INTEGER PRIMARY KEY,
            visibility TEXT NOT NULL
        );
        INSERT INTO entities (name, entity_type, tier) VALUES ('live_fact', 'fact', 'semantic');
        INSERT INTO entities (name, entity_type, tier) VALUES ('quar_fact', 'fact', 'quarantine');
        INSERT INTO entities (name, entity_type, tier, archived_at)
            VALUES ('arch_fact', 'fact', 'archive', '2026-12-20 00:00:00');
        INSERT INTO entity_visibility (entity_id, visibility) VALUES (1, 'cluster'), (2, 'private'), (3, 'cluster');
        """
    )
    con.commit()
    con.close()

    living_pages.upsert_living_page(
        db,
        slug="ops/prod-schema-test",
        folder="/ops",
        title="Prod Schema Test",
        question="Does retraction detect quarantine and archive on entities?",
        sections=[
            {
                "heading": "Checks",
                "blocks": [
                    {"markdown": "Live block.", "based_on": ["live_fact"]},
                    {"markdown": "Quarantined block.", "based_on": ["quar_fact"]},
                    {"markdown": "Archived block.", "based_on": ["arch_fact"]},
                ],
            }
        ],
    )
    res = living_pages.check_living_page_retractions(db, slug="ops/prod-schema-test")
    assert res["success"] is True
    assert res["pages_needing_retraction"] == 1
    statuses = sorted(
        r["status"]
        for b in res["reports"][0]["retracted_blocks"]
        for r in b["reasons"]
    )
    assert statuses == ["archived", "quarantine"]


# --------------------------------------------------------------------------- #
# 5. MCP Hygiene (ToolAnnotations + Argument Tolerance Middleware)
# --------------------------------------------------------------------------- #


def test_mcp_hygiene_normalizes_args_and_classifies_annotations() -> None:
    schema = {
        "type": "object",
        "properties": {
            "entities": {"type": "array"},
            "limit": {"type": "integer"},
            "include_superseded": {"type": "boolean"},
            "metadata": {"anyOf": [{"type": "object"}, {"type": "null"}]},
            "query": {"type": "string"},
        },
    }
    raw_args = {
        "entities": '[{"name": "x"}]',
        "limit": "10",
        "include_superseded": "true",
        "metadata": '{"k": 1}',
        "query": "hello",
        "explanation": "LLM hallucinated meta arg",
        "unknown_typo": "must_not_be_silently_dropped",
    }
    norm = mcp_hygiene.normalize_tool_arguments(raw_args, schema)
    assert norm["entities"] == [{"name": "x"}]
    assert norm["limit"] == 10
    assert norm["include_superseded"] is True
    assert norm["metadata"] == {"k": 1}
    assert norm["query"] == "hello"
    assert "explanation" not in norm
    assert norm["unknown_typo"] == "must_not_be_silently_dropped"

    # Classification checks
    ann_ro = mcp_hygiene.classify_tool_annotations("semantic_recall")
    assert ann_ro.readOnlyHint is True and ann_ro.destructiveHint is False

    ann_del = mcp_hygiene.classify_tool_annotations("delete_entities")
    assert ann_del.readOnlyHint is False and ann_del.destructiveHint is True

    ann_exec = mcp_hygiene.classify_tool_annotations("execute_code")
    assert ann_exec.destructiveHint is True

    ann_wr = mcp_hygiene.classify_tool_annotations("create_entities")
    assert ann_wr.readOnlyHint is False and ann_wr.destructiveHint is False


def test_mcp_hygiene_installs_on_real_fastmcp_app() -> None:
    from fastmcp import Client, FastMCP

    probe_app = FastMCP("hygiene-probe")

    @probe_app.tool()
    async def search_nodes(query: str, limit: int = 5, tags: list[str] | None = None) -> dict[str, Any]:
        return {"query": query, "limit": limit, "tags": tags}

    @probe_app.tool()
    async def delete_entities(names: list[str]) -> dict[str, Any]:
        return {"deleted": names}

    stats = mcp_hygiene.install_mcp_hygiene(probe_app)
    assert stats["annotated"] == 2
    assert stats["readonly"] == 1
    assert stats["destructive"] == 1
    assert probe_app._tool_manager._tools["search_nodes"].annotations.readOnlyHint is True
    assert probe_app._tool_manager._tools["delete_entities"].annotations.destructiveHint is True

    # End-to-end call through real FastMCP middleware: stringified JSON list + int + hallucinated kwarg
    async def _run() -> dict[str, Any]:
        async with Client(probe_app) as client:
            res = await client.call_tool(
                "search_nodes",
                {
                    "query": "alpha",
                    "limit": "7",
                    "tags": '["a", "b"]',
                    "explanation": "model hallucinated meta field",
                },
            )
            return json.loads(res.content[0].text)

    out = asyncio.run(_run())
    assert out == {"query": "alpha", "limit": 7, "tags": ["a", "b"]}


def test_refresh_living_pages_resolves_supersession_preserves_tables_and_ingests_deltas(tmp_path: Path) -> None:
    db = tmp_path / "refresh_test.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            entity_type TEXT NOT NULL,
            tier TEXT DEFAULT 'working',
            archived_at TIMESTAMP,
            superseded_by INTEGER,
            valid_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER NOT NULL,
            content TEXT NOT NULL
        );
        CREATE TABLE entity_visibility (
            entity_id INTEGER PRIMARY KEY,
            visibility TEXT NOT NULL
        );
        CREATE TABLE memory_scope (
            entity_name TEXT PRIMARY KEY,
            scope TEXT NOT NULL
        );
        INSERT INTO entities (name, entity_type, tier) VALUES ('old_cluster_fact', 'architecture', 'semantic');
        INSERT INTO entities (name, entity_type, tier) VALUES ('new_cluster_fact', 'architecture', 'semantic');
        INSERT INTO entities (name, entity_type, tier, archived_at)
            VALUES ('archived_fact', 'architecture', 'archive', '2026-12-20 00:00:00');
        INSERT INTO observations (entity_id, content) VALUES (1, 'Cluster uses port 9105.');
        INSERT INTO observations (entity_id, content) VALUES (2, 'Cluster uses port 9106 on loopback 127.0.0.1.');
        INSERT INTO observations (entity_id, content) VALUES (3, 'Retired old setting.');
        INSERT INTO entity_visibility (entity_id, visibility) VALUES (1, 'cluster'), (2, 'cluster'), (3, 'cluster');
        """
    )
    con.commit()
    con.close()

    living_pages.upsert_living_page(
        db,
        slug="cluster/node-fabric",
        folder="/cluster",
        title="Cluster Node Fabric Architecture",
        question="How are cluster nodes and enhanced-memory services configured?",
        sections=[
            {
                "heading": "Topology",
                "blocks": [
                    {
                        "markdown": "| Node | Port |\n|---|---|\n| mbp-max | 9106 |",
                        "based_on": ["old_cluster_fact"],
                    },
                    {
                        "markdown": "Legacy setting active.",
                        "based_on": ["archived_fact"],
                    },
                ],
            }
        ],
    )

    # Supersede old_cluster_fact -> new_cluster_fact, add a matching curated delta entity + a CFGI entity
    con = sqlite3.connect(db)
    con.execute("UPDATE entities SET superseded_by = 2 WHERE id = 1")
    con.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('cluster-node-fabric-services-sync', 'architecture', 'semantic')"
    )
    new_eid = con.execute("SELECT last_insert_rowid()").fetchone()[0]
    con.execute(
        "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
        (new_eid, "Cluster nodes sync enhanced-memory neural checkpoints over SSH."),
    )
    con.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (new_eid,))

    con.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('cfgi-cluster-node-fabric', 'architecture', 'semantic')"
    )
    cfgi_eid = con.execute("SELECT last_insert_rowid()").fetchone()[0]
    con.execute(
        "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
        (cfgi_eid, "CFGI cluster nodes secret details."),
    )
    con.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (cfgi_eid,))
    con.execute("INSERT INTO memory_scope (entity_name, scope) VALUES ('cfgi-cluster-node-fabric', 'cfgi')")
    con.commit()
    con.close()

    # Dry run writes nothing
    before = db.read_bytes()
    dry = living_pages.refresh_living_pages(db, dry_run=True)
    assert dry["success"] is True
    assert dry["retracted_ops_planned"] == 2
    assert dry["new_entity_ops_planned"] == 1
    assert db.read_bytes() == before

    # Apply resolves both retractions (preserving markdown table!), ingests curated delta, excludes CFGI
    applied = living_pages.refresh_living_pages(db, dry_run=False)
    assert applied["success"] is True
    assert applied["pages_updated"] == 1

    page = living_pages.get_living_page(db, "cluster/node-fabric")
    md = page["rendered_markdown"]
    assert "| mbp-max | 9106 |" in md
    assert "new_cluster_fact" in md
    assert "[RETRACTED " in md
    assert "cluster-node-fabric-services-sync" in md
    assert "cfgi-cluster-node-fabric" not in md
    assert "new_cluster_fact" in page["based_on"]
    assert "old_cluster_fact" not in page["based_on"]
    assert "archived_fact" not in page["based_on"]

    # Re-running retraction audit reports 0 pages needing retraction
    after_audit = living_pages.check_living_page_retractions(db)
    assert after_audit["pages_needing_retraction"] == 0
