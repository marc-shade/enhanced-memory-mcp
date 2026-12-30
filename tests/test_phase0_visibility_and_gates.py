"""Falsifiable tests for Phase 0 fixes: visibility parity, canary gate, Qdrant
hook_eligible stamping, canary retrieval_log isolation, and citation feedback."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops"))

import citation_feedback as cf  # noqa: E402
import memory_canary as mc  # noqa: E402
import recall_gate_sql as rgs  # noqa: E402
import reconcile_file_memories as rfm  # noqa: E402
import retrieval_log as rl  # noqa: E402


def _make_full_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            entity_type TEXT,
            tier TEXT DEFAULT 'reference',
            archived_at TEXT,
            superseded_by INTEGER,
            valid_until TEXT,
            vector_indexed_at TEXT
        );
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER,
            content TEXT
        );
        CREATE TABLE entity_visibility (
            entity_id INTEGER PRIMARY KEY,
            visibility TEXT NOT NULL CHECK (visibility IN ('private', 'cluster', 'public')),
            set_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            set_by TEXT DEFAULT 'system',
            owner_agent TEXT
        );
        CREATE TABLE entity_origin (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER,
            action TEXT,
            agent TEXT,
            session TEXT,
            channel TEXT,
            written_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()
    conn.close()


def test_canonical_hook_gate_negative_self_check():
    ok, detail = rgs.verify_gate_rejects_ineligible()
    assert ok, detail


def test_hook_eligible_entity_type_rules():
    assert rgs.is_hook_eligible_entity_type("auto_memory/reference", "reference") is True
    assert rgs.is_hook_eligible_entity_type("canary_probe", "working") is True
    assert rgs.is_hook_eligible_entity_type("reasoning_lesson/success", "reference") is False
    assert rgs.is_hook_eligible_entity_type("reasoning_lesson/failure", "reference") is False
    assert rgs.is_hook_eligible_entity_type("session_episode/finding", "episodic") is False
    assert rgs.is_hook_eligible_entity_type("auto_memory/reference", "archive") is False
    assert rgs.is_hook_eligible_entity_type("auto_memory/reference", "quarantine") is False


def test_reconcile_sets_cluster_and_private_visibility_and_backfills(tmp_path):
    mem_root = tmp_path / "memory"
    mem_root.mkdir()
    (mem_root / "public_note.md").write_text(
        "---\nname: public-note\ntype: reference\ndescription: Shared fact\n---\nBody text.\n",
        encoding="utf-8",
    )
    (mem_root / "secret_note.md").write_text(
        "---\nname: secret-note\ntype: reference\nvisibility: private\ndescription: Private fact\n---\nKeep private.\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)

    # Pre-seed public-note WITHOUT entity_visibility (exact post-July-2 bug shape).
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('public-note', 'auto_memory/reference', 'reference')"
    )
    eid = conn.execute("SELECT id FROM entities WHERE name='public-note'").fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Shared fact')", (eid,))
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Body text.')", (eid,))
    conn.commit()
    assert rgs.count_untagged_curated(conn) == 1
    conn.close()

    class LocalWriter:
        async def create_entities(self, entities):
            c = sqlite3.connect(db_path)
            results = []
            for e in entities:
                c.execute(
                    "INSERT OR IGNORE INTO entities (name, entity_type, tier) VALUES (?, ?, 'reference')",
                    (e["name"], e["entityType"]),
                )
                row_id = c.execute("SELECT id FROM entities WHERE name=?", (e["name"],)).fetchone()[0]
                for o in e["observations"]:
                    c.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (row_id, o))
                results.append({"name": e["name"], "id": row_id})
            c.commit()
            c.close()
            return {"created": len(results), "failed": 0, "results": results}

    # Dry-run sees the missing visibility row for public-note.
    dry, code = rfm.run(mem_root, db_path, apply=False, state_dir=tmp_path / "state")
    assert code == 0
    assert dry["counts"]["visibility_update"] == 1
    assert dry["visibility_update"] == [["public-note", "cluster"]]

    # Apply backfills public-note -> cluster and writes secret-note -> private.
    applied, code = rfm.run(
        mem_root, db_path, apply=True, state_dir=tmp_path / "state", writer=LocalWriter()
    )
    assert code == 0
    assert applied["applied"]["visibility_updated"] == 2

    conn = sqlite3.connect(db_path)
    assert rgs.count_untagged_curated(conn) == 0
    gate = rgs.build_hook_gate_sql(conn)
    pub_id = conn.execute("SELECT id FROM entities WHERE name='public-note'").fetchone()[0]
    priv_id = conn.execute("SELECT id FROM entities WHERE name='secret-note'").fetchone()[0]
    assert conn.execute(gate, (pub_id,)).fetchone() is not None
    assert conn.execute(gate, (priv_id,)).fetchone() is None
    conn.close()

    # Second pass is a strict no-op.
    second, code2 = rfm.run(
        mem_root, db_path, apply=True, state_dir=tmp_path / "state", writer=LocalWriter()
    )
    assert code2 == 0
    assert second["counts"]["visibility_update"] == 0
    assert second["applied"]["visibility_updated"] == 0


def test_canary_hook_query_fails_on_untagged_curated_or_private_probe(tmp_path):
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES (?, ?, 'working')",
        (mc.CANARY_NAME, mc.CANARY_TYPE),
    )
    cid = conn.execute("SELECT id FROM entities WHERE name=?", (mc.CANARY_NAME,)).fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (cid, mc.CANARY_FACT))
    conn.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (cid,))
    # Insert an untagged curated entity — canary MUST fail!
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('post-july-curated', 'auto_memory/reference', 'reference')"
    )
    conn.commit()
    conn.close()

    def fake_http(method, url, body, timeout):
        return 200, {"result": {"points": [{"id": cid, "score": 0.62, "payload": {"name": mc.CANARY_NAME}}]}}

    cfg = mc.Config("fake://mcp", db_path, "http://o", "http://q", "c", "m", live=True)
    ctx = {"vec": [0.1, 0.2], "entity_id": cid}

    try:
        mc.stage_hook_query(cfg, fake_http, ctx)
        assert False, "expected StageFailure when curated entity lacks entity_visibility"
    except mc.StageFailure as exc:
        assert "lack entity_visibility" in str(exc)

    # Now tag the curated entity -> canary passes.
    conn = sqlite3.connect(db_path)
    uid = conn.execute("SELECT id FROM entities WHERE name='post-july-curated'").fetchone()[0]
    conn.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (uid,))
    conn.commit()
    conn.close()
    res = mc.stage_hook_query(cfg, fake_http, ctx)
    assert "hook would inject it" in res

    # Flip canary probe to private -> canary MUST fail.
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE entity_visibility SET visibility='private' WHERE entity_id=?", (cid,))
    conn.commit()
    conn.close()
    try:
        mc.stage_hook_query(cfg, fake_http, ctx)
        assert False, "expected StageFailure when probe visibility is private"
    except mc.StageFailure as exc:
        assert "SQL gate drops it" in str(exc)


def test_retrieval_log_skips_canary_and_records_citation_feedback(tmp_path, monkeypatch):
    # One pair is too few to be told apart from chance; that check has its own tests.
    monkeypatch.setattr(cf, "told_apart", lambda *_counts: True)
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    rl.init_schema(str(db_path))

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('reference-thunderbolt-bridge', 'auto_memory/hardware', 'reference')"
    )
    eid = conn.execute("SELECT id FROM entities WHERE name='reference-thunderbolt-bridge'").fetchone()[0]
    conn.execute(
        "INSERT INTO observations (entity_id, content) VALUES (?, 'Thunderbolt Bridge uses 10.99.0.1 and 10.99.0.2 between mbp-max and mac-studio.')",
        (eid,),
    )
    conn.commit()
    conn.close()

    # Canary probe query is skipped by default.
    assert rl.log_retrieval("s1", mc.CANARY_PARAPHRASE, [eid], "semantic_recall", str(db_path)) == 0
    # Real query is logged.
    assert rl.log_retrieval("sess-abc", "thunderbolt bridge ip", [eid], "semantic_recall", str(db_path)) == 1

    # Write fake recall-gate ledger + session transcript citing the memory (with valid timestamps).
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({
            "ts": "2026-12-19T12:00:00Z",
            "decision": "inject",
            "session_id": "sess-abc",
            "name": "reference-thunderbolt-bridge",
            "score": 0.71,
        }) + "\n",
        encoding="utf-8",
    )
    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    (tdir / "sess-abc.jsonl").write_text(
        json.dumps({
            "timestamp": "2026-12-19T12:01:00Z",
            "role": "assistant",
            "content": "Checking reference-thunderbolt-bridge on 10.99.0.1 for mac-studio.",
        }) + "\n",
        encoding="utf-8",
    )

    rep = cf.evaluate_ledger(
        db_path=db_path, ledger_path=ledger, transcript_roots=(tdir,), apply=True
    )
    assert rep["ok"] is True
    assert rep["evaluated"] == 1
    assert rep["cited"] == 1
    assert rep["retrieval_log_updated"] == 1

    st = rl.status(str(db_path))
    assert st["real_rows"] == 1
    assert st["canary_rows"] == 0
    assert st["cited"] == 1
    assert st["citation_rate"] == 1.0


def test_reconcile_preserves_operator_private_yaml_comments_and_invalid_fails_closed(tmp_path):
    mem_root = tmp_path / "memory"
    mem_root.mkdir()
    # Omitted visibility field MUST preserve an existing operator-set 'private' tag.
    (mem_root / "op_priv.md").write_text(
        "---\nname: op-priv\ntype: reference\ndescription: Sensitive\n---\nKeep restricted.\n",
        encoding="utf-8",
    )
    # Valid YAML inline comment after private.
    (mem_root / "comment_priv.md").write_text(
        "---\nname: comment-priv\ntype: reference\nvisibility: private # local only\ndescription: Local\n---\nLocal only.\n",
        encoding="utf-8",
    )
    # Invalid visibility value MUST fail closed to private and be surfaced in report.
    (mem_root / "bad_vis.md").write_text(
        "---\nname: bad-vis\ntype: reference\nvisibility: bogus_scope\ndescription: Bad\n---\nRestricted.\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('op-priv', 'auto_memory/reference', 'reference')"
    )
    op_id = conn.execute("SELECT id FROM entities WHERE name='op-priv'").fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Sensitive')", (op_id,))
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Keep restricted.')", (op_id,))
    conn.execute("INSERT INTO entity_visibility (entity_id, visibility, set_by) VALUES (?, 'private', 'operator')", (op_id,))
    conn.commit()
    conn.close()

    class LocalWriter:
        async def create_entities(self, entities):
            c = sqlite3.connect(db_path)
            results = []
            for e in entities:
                c.execute(
                    "INSERT OR IGNORE INTO entities (name, entity_type, tier) VALUES (?, ?, 'reference')",
                    (e["name"], e["entityType"]),
                )
                row_id = c.execute("SELECT id FROM entities WHERE name=?", (e["name"],)).fetchone()[0]
                for o in e["observations"]:
                    c.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (row_id, o))
                results.append({"name": e["name"], "id": row_id})
            c.commit()
            c.close()
            return {"created": len(results), "failed": 0, "results": results}

    dry, code = rfm.run(mem_root, db_path, apply=False, state_dir=tmp_path / "state")
    assert code == 0
    assert ["op-priv", "cluster"] not in dry["visibility_update"]
    assert ["bad-vis", "bogus_scope"] in dry["invalid_visibility"]

    rep, code2 = rfm.run(mem_root, db_path, apply=True, state_dir=tmp_path / "state", writer=LocalWriter())
    assert code2 == 0

    conn = sqlite3.connect(db_path)
    gate = rgs.build_hook_gate_sql(conn)
    for name in ("op-priv", "comment-priv", "bad-vis"):
        eid = conn.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()[0]
        vis = conn.execute("SELECT visibility FROM entity_visibility WHERE entity_id=?", (eid,)).fetchone()[0]
        assert vis == "private", f"{name} got visibility={vis}"
        assert conn.execute(gate, (eid,)).fetchone() is None, f"{name} leaked through hook gate"
    conn.close()


def test_reconcile_restricts_visibility_before_replacing_body(tmp_path):
    mem_root = tmp_path / "memory"
    mem_root.mkdir()
    (mem_root / "flip.md").write_text(
        "---\nname: flip-note\ntype: reference\nvisibility: private\ndescription: Secret\n---\nSecret new body.\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('flip-note', 'auto_memory/reference', 'reference')"
    )
    eid = conn.execute("SELECT id FROM entities WHERE name='flip-note'").fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Old shared body.')", (eid,))
    conn.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (eid,))
    conn.commit()
    conn.close()

    observed_during_write: dict[str, object] = {}

    class InspectingWriter:
        async def create_entities(self, entities):
            # Independent reader connection BEFORE the new private body is committed:
            # visibility MUST already be 'private' and gate MUST already reject.
            probe = sqlite3.connect(db_path)
            observed_during_write["vis"] = probe.execute(
                "SELECT visibility FROM entity_visibility WHERE entity_id=?", (eid,)
            ).fetchone()[0]
            observed_during_write["gate_hit"] = probe.execute(
                rgs.build_hook_gate_sql(probe), (eid,)
            ).fetchone()
            probe.close()

            c = sqlite3.connect(db_path)
            for e in entities:
                for o in e["observations"]:
                    c.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (eid, o))
            c.commit()
            c.close()
            return {"created": 1, "failed": 0, "results": [{"name": "flip-note", "id": eid}]}

    _, code = rfm.run(mem_root, db_path, apply=True, state_dir=tmp_path / "state", writer=InspectingWriter())
    assert code == 0
    assert observed_during_write["vis"] == "private"
    assert observed_during_write["gate_hit"] is None


def test_first_run_visibility_migration_tags_unchanged_and_bare_auto_memory(tmp_path):
    mem_root = tmp_path / "memory"
    mem_root.mkdir()
    # Bare default type -> entity_type='auto_memory'
    (mem_root / "bare.md").write_text("---\nname: bare-mem\n---\nBare content.\n", encoding="utf-8")
    (mem_root / "typed.md").write_text("---\nname: typed-mem\ntype: reference\n---\nTyped content.\n", encoding="utf-8")

    # Legacy DB WITHOUT entity_visibility table.
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE,
            entity_type TEXT, tier TEXT DEFAULT 'reference', archived_at TEXT,
            superseded_by INTEGER, valid_until TEXT, vector_indexed_at TEXT);
        CREATE TABLE observations (id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id INTEGER, content TEXT);
        INSERT INTO entities (name, entity_type, tier) VALUES ('bare-mem', 'auto_memory', 'reference');
        INSERT INTO observations (entity_id, content) VALUES (1, 'Bare content.');
        INSERT INTO entities (name, entity_type, tier) VALUES ('typed-mem', 'auto_memory/reference', 'reference');
        INSERT INTO observations (entity_id, content) VALUES (2, 'Typed content.');
        """
    )
    conn.commit()
    # Fail-closed checks when table is missing:
    assert rgs.count_untagged_curated(conn) == 2
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(rgs.build_hook_gate_sql(conn), (1,)).fetchone()
    conn.close()

    rep, code = rfm.run(mem_root, db_path, apply=True, state_dir=tmp_path / "state", writer=None)
    assert code == 0
    assert rep["counts"]["visibility_update"] == 2
    assert rep["applied"]["visibility_updated"] == 2

    conn = sqlite3.connect(db_path)
    assert rgs.count_untagged_curated(conn) == 0
    gate = rgs.build_hook_gate_sql(conn)
    assert conn.execute(gate, (1,)).fetchone() is not None
    assert conn.execute(gate, (2,)).fetchone() is not None
    conn.close()


def test_qdrant_and_sqlite_eligibility_agree_on_case_and_literal_underscore(tmp_path):
    db_path = tmp_path / "parity.db"
    _make_full_db(db_path)
    cases = [
        ("Reasoning_Lesson/v1", "reference", False),
        ("SESSION_EPISODE/abc", "episodic", False),
        ("sessionXepisode/abc", "reference", True),
        ("reasoningXlesson/v1", "reference", True),
        ("auto_memory", "reference", True),
    ]
    conn = sqlite3.connect(db_path)
    gate = rgs.build_hook_gate_sql(conn)
    for idx, (etype, tier, expected) in enumerate(cases, start=1):
        assert rgs.is_hook_eligible_entity_type(etype, tier) is expected, etype
        conn.execute(
            "INSERT INTO entities (id, name, entity_type, tier) VALUES (?, ?, ?, ?)",
            (idx, f"e-{idx}", etype, tier),
        )
        conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'body')", (idx,))
        conn.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (idx,))
        sql_admitted = conn.execute(gate, (idx,)).fetchone() is not None
        assert sql_admitted is expected, f"SQL/Python mismatch for {etype}"
    conn.close()


def test_citation_feedback_timestamp_filter_and_truncation_guard(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    rl.init_schema(str(db_path))
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('reference-thunderbolt-bridge', 'auto_memory/hardware', 'reference')"
    )
    eid = conn.execute("SELECT id FROM entities WHERE name='reference-thunderbolt-bridge'").fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Uses 10.99.0.1.')", (eid,))
    conn.commit()
    conn.close()

    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    # Session A mentions the memory BEFORE injection, unrelated reply AFTER injection -> NOT cited.
    (tdir / "sess-pre.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-19T11:55:00Z", "role": "assistant", "content": "Early mention reference-thunderbolt-bridge."}) + "\n"
        + json.dumps({"timestamp": "2026-12-19T12:05:00Z", "role": "assistant", "content": "Unrelated later answer."}) + "\n",
        encoding="utf-8",
    )
    # Session B mentions the memory AFTER injection -> cited.
    (tdir / "sess-post.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-19T12:05:00Z", "role": "assistant", "content": "Using reference-thunderbolt-bridge now."}) + "\n",
        encoding="utf-8",
    )
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"ts": "2026-12-19T12:00:00Z", "decision": "inject", "session_id": "sess-pre", "name": "reference-thunderbolt-bridge"}) + "\n"
        + json.dumps({"ts": "2026-12-19T12:00:00Z", "decision": "inject", "session_id": "sess-post", "name": "reference-thunderbolt-bridge"}) + "\n",
        encoding="utf-8",
    )

    rep = cf.evaluate_ledger(db_path=db_path, ledger_path=ledger, transcript_roots=(tdir,), apply=True)
    assert rep["evaluated"] == 2
    assert rep["cited"] == 1

    # Truncated transcript without a hit before cutoff MUST be skipped (not recorded as false negative).
    orig_reader = cf._assistant_turns_from_jsonl
    monkeypatch.setattr(cf, "_assistant_turns_from_jsonl", lambda p: orig_reader(p, max_bytes=40))
    rep_trunc = cf.evaluate_ledger(db_path=db_path, ledger_path=ledger, transcript_roots=(tdir,), apply=False)
    assert rep_trunc["truncated_skipped"] == 2
    assert rep_trunc["evaluated"] == 0


def test_retrieval_log_idempotent_replay_and_bounded_canary_rate(tmp_path):
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    rl.init_schema(str(db_path))

    rl.log_retrieval("sess-1", "real query one", [1], "semantic_recall", str(db_path))
    rl.log_retrieval("unknown", "real query two", [1], "semantic_recall", str(db_path))
    rl.log_retrieval("unknown", "real query three", [1], "semantic_recall", str(db_path))

    # Replay same citation 3 times: must update ONLY sess-1 once, never touch 'unknown' rows.
    r1 = rl.record_utility("sess-1", 1, entity_name="m1", cited=True, utility_score=1.0, db_path=str(db_path))
    r2 = rl.record_utility("sess-1", 1, entity_name="m1", cited=True, utility_score=1.0, db_path=str(db_path))
    r3 = rl.record_utility("sess-1", 1, entity_name="m1", cited=True, utility_score=1.0, db_path=str(db_path))
    assert r1["retrieval_log_updated"] == 1
    assert r2["retrieval_log_updated"] == 0
    assert r3["retrieval_log_updated"] == 0

    conn = sqlite3.connect(db_path)
    unknown_cited = conn.execute("SELECT COUNT(*) FROM retrieval_log WHERE session_id='unknown' AND cited=1").fetchone()[0]
    assert unknown_cited == 0
    # Inject historical canary rows with cited=1 to prove status() excludes them from numerator too.
    for i in range(3):
        conn.execute(
            "INSERT INTO retrieval_log (session_id, query, entity_id, rank, source, retrieved_at, cited) "
            "VALUES ('canary', ?, 99, 0, 'semantic_recall', '2026-12-01T00:00:00Z', 1)",
            (mc.CANARY_PARAPHRASE,),
        )
    conn.commit()
    conn.close()

    st = rl.status(str(db_path))
    assert st["real_rows"] == 3
    assert st["canary_rows"] == 3
    assert st["cited"] == 1
    assert st["cited_all"] == 4
    assert 0.0 <= st["citation_rate"] <= 1.0
    assert st["citation_rate"] == round(1 / 3, 4)


def test_visibility_parsing_strict_fail_closed_and_concurrent_operator_private(tmp_path):
    mem_root = tmp_path / "memory"
    mem_root.mkdir()
    (mem_root / "quoted_key.md").write_text(
        '---\nname: quoted-key\ntype: reference\n"visibility": private\n---\nSecret.\n',
        encoding="utf-8",
    )
    (mem_root / "empty_vis.md").write_text(
        "---\nname: empty-vis\ntype: reference\nvisibility:\n---\nEmpty vis.\n",
        encoding="utf-8",
    )
    (mem_root / "quoted_hash.md").write_text(
        '---\nname: quoted-hash\ntype: reference\nvisibility: "cluster # local"\n---\nQuoted hash.\n',
        encoding="utf-8",
    )
    (mem_root / "raced_note.md").write_text(
        "---\nname: raced-note\ntype: reference\n---\nUpdated body text.\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('raced-note', 'auto_memory/reference', 'reference')"
    )
    raced_id = conn.execute("SELECT id FROM entities WHERE name='raced-note'").fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Old body.')", (raced_id,))
    conn.execute("INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", (raced_id,))
    conn.commit()
    conn.close()

    class OperatorRaceWriter:
        async def create_entities(self, entities):
            c = sqlite3.connect(db_path)
            results = []
            for e in entities:
                c.execute(
                    "INSERT OR IGNORE INTO entities (name, entity_type, tier) VALUES (?, ?, 'reference')",
                    (e["name"], e["entityType"]),
                )
                row_id = c.execute("SELECT id FROM entities WHERE name=?", (e["name"],)).fetchone()[0]
                for o in e["observations"]:
                    c.execute("INSERT INTO observations (entity_id, content) VALUES (?, ?)", (row_id, o))
                results.append({"name": e["name"], "id": row_id})
                if e["name"] == "raced-note":
                    # Simulate concurrent operator setting 'private' mid-update!
                    c.execute(
                        "UPDATE entity_visibility SET visibility='private', set_by='operator' WHERE entity_id=?",
                        (row_id,),
                    )
            c.commit()
            c.close()
            return {"created": len(results), "failed": 0, "results": results}

    rep, code = rfm.run(mem_root, db_path, apply=True, state_dir=tmp_path / "state", writer=OperatorRaceWriter())
    assert code == 0
    bad_names = {n for n, _ in rep["invalid_visibility"]}
    assert "empty-vis" in bad_names
    assert "quoted-hash" in bad_names
    assert "quoted-key" not in bad_names

    conn = sqlite3.connect(db_path)
    gate = rgs.build_hook_gate_sql(conn)
    for name in ("quoted-key", "empty-vis", "quoted-hash", "raced-note"):
        eid = conn.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()[0]
        vis = conn.execute("SELECT visibility FROM entity_visibility WHERE entity_id=?", (eid,)).fetchone()[0]
        assert vis == "private", f"{name} expected private, got {vis}"
        assert conn.execute(gate, (eid,)).fetchone() is None
    conn.close()


def test_citation_feedback_strict_timing_undated_and_mid_record_truncation(tmp_path):
    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    rl.init_schema(str(db_path))
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES ('reference-thunderbolt-bridge', 'auto_memory/hardware', 'reference')"
    )
    eid = conn.execute("SELECT id FROM entities WHERE name='reference-thunderbolt-bridge'").fetchone()[0]
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?, 'Uses 10.99.0.1.')", (eid,))
    conn.commit()
    conn.close()

    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    # 500ms BEFORE injection -> MUST NOT be credited.
    (tdir / "sess-500ms.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-19T11:59:59.500Z", "role": "assistant", "content": "reference-thunderbolt-bridge"}) + "\n"
        + json.dumps({"timestamp": "2026-12-19T12:00:05Z", "role": "assistant", "content": "Unrelated."}) + "\n",
        encoding="utf-8",
    )
    # Undated turn only -> MUST be skipped as untimed, not credited or penalized.
    (tdir / "sess-undated.jsonl").write_text(
        json.dumps({"role": "assistant", "content": "reference-thunderbolt-bridge"}) + "\n",
        encoding="utf-8",
    )
    # Missing ledger timestamp -> MUST be skipped as untimed.
    (tdir / "sess-nots.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-19T10:00:00Z", "role": "assistant", "content": "reference-thunderbolt-bridge"}) + "\n",
        encoding="utf-8",
    )
    # Transcript ending mid-record -> MUST be skipped as truncated_skipped, not cited=0.
    (tdir / "sess-partial.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-19T12:00:05Z", "role": "assistant", "content": "No match yet."}) + "\n"
        + '{"timestamp": "2026-12-19T12:00:10Z", "role": "assistant", "content": "cut off mid',
        encoding="utf-8",
    )

    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"ts": "2026-12-19T12:00:00Z", "decision": "inject", "session_id": "sess-500ms", "name": "reference-thunderbolt-bridge"}) + "\n"
        + json.dumps({"ts": "2026-12-19T12:00:00Z", "decision": "inject", "session_id": "sess-undated", "name": "reference-thunderbolt-bridge"}) + "\n"
        + json.dumps({"decision": "inject", "session_id": "sess-nots", "name": "reference-thunderbolt-bridge"}) + "\n"
        + json.dumps({"ts": "2026-12-19T12:00:00Z", "decision": "inject", "session_id": "sess-partial", "name": "reference-thunderbolt-bridge"}) + "\n",
        encoding="utf-8",
    )

    rep = cf.evaluate_ledger(db_path=db_path, ledger_path=ledger, transcript_roots=(tdir,), apply=True)
    assert rep["cited"] == 0
    assert rep["evaluated"] == 1  # only sess-500ms (timed miss)
    assert rep["untimed_skipped"] == 2  # sess-undated + sess-nots
    assert rep["truncated_skipped"] == 1  # sess-partial


def test_retrieval_log_concurrent_replay_sentinel_unknown_and_canary_parity(tmp_path):
    import threading

    db_path = tmp_path / "memory.db"
    _make_full_db(db_path)
    rl.init_schema(str(db_path))

    # Two rows for sess-race and one for sentinel 'unknown', plus non-canary copper kettle query.
    rl.log_retrieval("sess-race", "query a", [1], "semantic_recall", str(db_path))
    rl.log_retrieval("sess-race", "query b", [1], "semantic_recall", str(db_path))
    rl.log_retrieval("unknown", "query c", [1], "semantic_recall", str(db_path))
    assert rl.log_retrieval("sess-k", "history of the copper kettle in the lighthouse annex", [2], "semantic_recall", str(db_path)) == 1

    # Sentinel 'unknown' MUST NOT update retrieval_log.
    res_u = rl.record_utility("unknown", 1, cited=True, utility_score=1.0, db_path=str(db_path))
    assert res_u["retrieval_log_updated"] == 0

    # Concurrent threads replaying identical citation must update at most ONE row in retrieval_log.
    barrier = threading.Barrier(4)
    results: list[int] = []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        r = rl.record_utility("sess-race", 1, cited=True, utility_score=1.0, db_path=str(db_path))
        with lock:
            results.append(r["retrieval_log_updated"])

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(results) == 1
    st = rl.status(str(db_path))
    assert st["canary_rows"] == 0  # 'history of the copper kettle...' counted as real, matching log_retrieval()
    assert st["real_rows"] == 4
    assert st["cited"] == 1
