"""Unit, security, and call-cap tests for Layer 2 `memory_deep_scan` (RLM depth=1 escape hatch)."""

from __future__ import annotations

import ast
import sqlite3
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_controller.deep_scan import (  # noqa: E402
    HARD_MAX_SUBCALLS,
    load_scoped_corpus,
    run_memory_deep_scan,
)


def _make_scan_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT,
            archived_at TEXT, superseded_by INTEGER, valid_until TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
        CREATE TABLE memory_scope (entity_name TEXT PRIMARY KEY, scope TEXT);
        CREATE TABLE entity_origin (entity_id INTEGER PRIMARY KEY, agent TEXT, channel TEXT);

        -- Eligible cluster/public entities (1..3)
        INSERT INTO entities (id, name, entity_type, tier) VALUES
            (1, 'ref-port-9106', 'auto_memory/reference', 'reference'),
            (2, 'ref-work-tmp', 'auto_memory/reference', 'reference'),
            (3, 'ref-secret-bearing', 'auto_memory/reference', 'reference');
        INSERT INTO observations VALUES
            (1, 1, 'Enhanced-memory MCP runs on 127.0.0.1:9106 across all four nodes.'),
            (2, 2, 'Use ~/work-tmp for build logs rather than Library/Caches.'),
            (3, 3, 'Never expose sk-secret-token-abcdefghijklmnop in logs; use env vars.');
        INSERT INTO entity_visibility VALUES (1, 'cluster'), (2, 'public'), (3, 'cluster');

        -- Excluded: private (4), untagged (5), CFGI text (6), CFGI scope (7), external origin (8), archived (9), expired (10)
        INSERT INTO entities (id, name, entity_type, tier, archived_at, valid_until) VALUES
            (4, 'private-vault', 'auto_memory/reference', 'reference', NULL, NULL),
            (5, 'untagged-note', 'auto_memory/reference', 'reference', NULL, NULL),
            (6, 'cfgi-text-note', 'auto_memory/project', 'reference', NULL, NULL),
            (7, 'neutral-cfgi-scope', 'auto_memory/project', 'reference', NULL, NULL),
            (8, 'external-scrape', 'auto_memory/reference', 'reference', NULL, NULL),
            (9, 'archived-note', 'auto_memory/reference', 'reference', '2026-01-01 00:00:00', NULL),
            (10, 'expired-note', 'auto_memory/reference', 'reference', NULL, '2020-01-01 00:00:00');
        INSERT INTO observations VALUES
            (4, 4, 'Private canary secret zebra-9941 must never enter deep scan.'),
            (5, 5, 'Untagged note without entity_visibility row must be excluded.'),
            (6, 6, 'CFGI work checklist belongs only on the work laptop.'),
            (7, 7, 'Neutral body scoped to work laptop via memory_scope table.'),
            (8, 8, 'External untrusted web content scraped from outside.'),
            (9, 9, 'Archived old note no longer active.'),
            (10, 10, 'Expired note from 2020.');
        INSERT INTO entity_visibility VALUES
            (4, 'private'), (6, 'cluster'), (7, 'cluster'), (8, 'cluster'), (9, 'cluster'), (10, 'cluster');
        INSERT INTO memory_scope VALUES ('neutral-cfgi-scope', 'cfgi');
        INSERT INTO entity_origin VALUES (8, 'web', 'external:web');
        """
    )
    conn.commit()
    conn.close()


def test_deep_scan_enforces_visibility_cfgi_origin_redaction_and_0600_export(tmp_path):
    db_path = tmp_path / "scan.db"
    _make_scan_db(db_path)

    recs, audit = load_scoped_corpus(db_path, entity_type_prefix="auto_memory/")
    assert {r["name"] for r in recs} == {"ref-port-9106", "ref-work-tmp", "ref-secret-bearing"}
    assert audit["skipped_visibility"] == 2  # private + untagged
    assert audit["skipped_cfgi"] == 2  # text + memory_scope
    assert audit["skipped_external_origin"] == 1

    # Secret must be redacted before corpus export or LLM prompt
    sec_rec = next(r for r in recs if r["name"] == "ref-secret-bearing")
    assert "sk-secret-token" not in sec_rec["content"]
    assert "REDACTED" in sec_rec["content"]

    out = run_memory_deep_scan(
        db_path,
        "What port runs enhanced-memory MCP?",
        use_llm=False,
        scan_root=tmp_path / "artifacts",
    )
    assert out["ok"] is True
    assert out["mode"] == "programmatic_depth0"
    assert out["entities_scanned"] == 3
    assert "ref-port-9106" in out["cited_entities"]
    assert "private-vault" not in str(out)
    assert "zebra-9941" not in str(out)
    art_dir = Path(out["artifact_dir"])
    for fn in ("corpus.jsonl", "chunk_00.json", "result.json"):
        p = art_dir / fn
        assert p.is_file()
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert "sk-secret-token" not in (art_dir / "corpus.jsonl").read_text(encoding="utf-8")


def test_deep_scan_enforces_hard_subcall_budget_and_strips_hallucinated_citations(tmp_path):
    db_path = tmp_path / "many.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT,
            archived_at TEXT, superseded_by INTEGER, valid_until TEXT);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
        """
    )
    for idx in range(1, 13):
        conn.execute("INSERT INTO entities (id, name, entity_type, tier) VALUES (?, ?, 'auto_memory/reference', 'reference')", (idx, f"mem-item-{idx:02d}"))
        conn.execute("INSERT INTO observations VALUES (?, ?, ?)", (idx, idx, f"Operational memory item {idx:02d}: " + ("port 9106 cluster sync detail " * 18)))
        conn.execute("INSERT INTO entity_visibility VALUES (?, 'cluster')", (idx,))
    conn.commit()
    conn.close()

    calls: list[str] = []

    def fake_subcall(url: str, model: str, sys_prompt: str, user_prompt: str) -> dict:
        calls.append(user_prompt[:40])
        if "Chunk " in user_prompt:
            return {
                "relevant_findings": [
                    {"entity_name": "mem-item-12", "claim": "Uses port 9106", "evidence": "port 9106"},
                    # Hallucinated entity NOT in corpus must be dropped!
                    {"entity_name": "invented-ghost-entity", "claim": "Fake", "evidence": "none"},
                ],
                "contradictions": [{"entity_a": "mem-item-12", "entity_b": "mem-item-11", "detail": "Port delta"}],
                "chunk_summary": "Found port 9106 notes.",
            }
        return {
            "synthesis": "Cluster nodes synchronize over port 9106.",
            "top_contradictions": [{"entity_a": "mem-item-12", "entity_b": "mem-item-11", "detail": "Port delta"}],
        }

    # Budget = 3 -> 2 map chunks + 1 reduce = exactly 3 subcalls; remaining chunks truncated explicitly!
    out = run_memory_deep_scan(
        db_path,
        "Audit port 9106 cluster sync contradictions",
        max_subcalls=3,
        chunk_chars=800,
        use_llm=True,
        scan_root=tmp_path / "artifacts",
        subcall_fn=fake_subcall,
    )
    assert out["ok"] is True
    assert out["mode"] == "rlm_depth1_ollama"
    assert out["subcalls_used"] == 3
    assert len(calls) == 3
    assert out["chunks_scanned"] == 2
    assert out["chunks_total"] > 2
    assert out["truncated"] is True
    assert "mem-item-12" in out["cited_entities"]
    assert "invented-ghost-entity" not in out["cited_entities"]
    assert "port 9106" in out["synthesis"].lower()

    # Excessive subcall request is clamped to HARD_MAX_SUBCALLS (20) and empty query fails cleanly
    out_clamp = run_memory_deep_scan(
        db_path,
        "port 9106",
        max_subcalls=999,
        use_llm=False,
        scan_root=tmp_path / "artifacts2",
    )
    assert out_clamp["subcall_budget"] == HARD_MAX_SUBCALLS
    assert run_memory_deep_scan(db_path, "   ", use_llm=False)["ok"] is False


def test_deep_scan_ast_security_and_server_registration():
    src = (ROOT / "neural_controller" / "deep_scan.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned_imports = {"anthropic", "openai", "google", "pickle", "dill"}
    banned_calls = {"exec", "eval", "compile"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_imports
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned_imports
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in banned_calls

    srv_src = (ROOT / "server.py").read_text(encoding="utf-8")
    assert "async def memory_deep_scan(" in srv_src
