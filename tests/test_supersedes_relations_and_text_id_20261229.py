"""Tests for TEXT superseded_by resolution and curated `supersedes` relation filtering (2026-12-29).

Verifies:
1. `_validity_by_name` resolves `superseded_by_name` when `entities.superseded_by` holds
   either an integer entity ID or a string entity name (12 live rows use string names).
2. Explicit curated `relations.relation_type = 'supersedes'` edges (excluding noisy
   `context = 'graph_enrichment_nightly'` heuristics, self-loops, and dead sources)
   suppress the superseded target across lexical (`search_nodes`) and vector/hybrid
   (`_load_suppression_set`, `_load_live_among_ids`, `semantic_recall_json`) paths,
   without stealing `limit` slots.
3. `include_superseded=True` surfaces `superseded_by` and `superseded_by_name` for
   curated `supersedes` relations and TEXT `superseded_by` columns.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import graphrag_tools as grt  # noqa: E402
import memory_db_service as mds  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402
import supersession_filter as sf  # noqa: E402
import write_gate as wg  # noqa: E402


def _build_db(tmp_path: Path) -> tuple[Path, dict[str, int]]:
    db_path = tmp_path / "mem.db"
    mdb = mds.MemoryDatabase(db_path)
    created = mdb.create_entities(
        [
            {"name": "rule-v1-curated", "entityType": "feedback", "observations": ["zebra-policy old curated rule"]},
            {"name": "rule-v2-curated", "entityType": "feedback", "observations": ["zebra-policy new curated rule"]},
            {"name": "rule-v3-extra", "entityType": "feedback", "observations": ["zebra-policy extra live rule"]},
            {"name": "ref-fedora-live", "entityType": "reference", "observations": ["zebra-policy fedora node details"]},
            {"name": "nightly-guess-src", "entityType": "reference", "observations": ["unrelated hydra note"]},
            {"name": "target-dead-src", "entityType": "reference", "observations": ["zebra-policy target of archived src"]},
            {"name": "archived-src", "entityType": "reference", "observations": ["old archived entity"]},
            {"name": "self-loop-live", "entityType": "reference", "observations": ["zebra-policy self loop entity"]},
            {"name": "legacy-text-sup", "entityType": "reference", "observations": ["old snapshot replaced by text name"]},
        ]
    )
    ids = {r["name"]: r["id"] for r in created["results"]}
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("ALTER TABLE relations ADD COLUMN context TEXT")
        # 1. Explicit curated supersedes edge (context NULL)
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', NULL)",
            (ids["rule-v2-curated"], ids["rule-v1-curated"]),
        )
        # 2. Noisy graph_enrichment_nightly heuristic edge: must NOT suppress ref-fedora-live
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'graph_enrichment_nightly')",
            (ids["nightly-guess-src"], ids["ref-fedora-live"]),
        )
        # 3. Dead/archived source entity: must NOT suppress target-dead-src
        con.execute(
            "UPDATE entities SET archived_at = '2026-12-01 00:00:00' WHERE id = ?",
            (ids["archived-src"],),
        )
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'operator')",
            (ids["archived-src"], ids["target-dead-src"]),
        )
        # 4. Self-loop: must NOT suppress self-loop-live
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'operator')",
            (ids["self-loop-live"], ids["self-loop-live"]),
        )
        # 5. Legacy TEXT superseded_by value
        con.execute(
            "UPDATE entities SET superseded_by = ? WHERE id = ?",
            ("reference-arc-agi-3-published-scores", ids["legacy-text-sup"]),
        )
        con.commit()
    finally:
        con.close()
    return db_path, ids


def test_text_superseded_by_and_curated_supersedes_validity_resolution(tmp_path: Path) -> None:
    db_path, ids = _build_db(tmp_path)
    validity = svt._validity_by_name(
        db_path,
        [
            "legacy-text-sup",
            "rule-v1-curated",
            "rule-v2-curated",
            "ref-fedora-live",
            "target-dead-src",
            "self-loop-live",
        ],
    )
    assert validity["legacy-text-sup"]["superseded_by"] == "reference-arc-agi-3-published-scores"
    assert validity["legacy-text-sup"]["superseded_by_name"] == "reference-arc-agi-3-published-scores"

    assert validity["rule-v1-curated"]["superseded_by"] == ids["rule-v2-curated"]
    assert validity["rule-v1-curated"]["superseded_by_name"] == "rule-v2-curated"

    # Unsuperseded / noisy nightly / dead source / self-loop stay unsuperseded.
    for live_name in ("rule-v2-curated", "ref-fedora-live", "target-dead-src", "self-loop-live"):
        assert validity[live_name]["superseded_by"] is None
        assert validity[live_name]["superseded_by_name"] is None


def test_suppression_set_and_live_recheck_honor_curated_and_ignore_nightly(tmp_path: Path) -> None:
    db_path, ids = _build_db(tmp_path)

    sup_default = svt._load_suppression_set(db_path, include_superseded=False)
    assert ids["rule-v1-curated"] in sup_default
    assert ids["legacy-text-sup"] in sup_default
    assert ids["archived-src"] in sup_default
    assert ids["ref-fedora-live"] not in sup_default
    assert ids["target-dead-src"] not in sup_default
    assert ids["self-loop-live"] not in sup_default
    assert ids["rule-v2-curated"] not in sup_default

    sup_inc = svt._load_suppression_set(db_path, include_superseded=True)
    assert ids["rule-v1-curated"] not in sup_inc
    assert ids["legacy-text-sup"] not in sup_inc
    assert ids["archived-src"] in sup_inc

    all_ids = list(ids.values())
    live_default = svt._load_live_among_ids(db_path, all_ids, include_superseded=False)
    assert ids["rule-v1-curated"] not in live_default
    assert ids["legacy-text-sup"] not in live_default
    assert ids["ref-fedora-live"] in live_default
    assert ids["target-dead-src"] in live_default
    assert ids["self-loop-live"] in live_default

    live_inc = svt._load_live_among_ids(db_path, all_ids, include_superseded=True)
    assert ids["rule-v1-curated"] in live_inc
    assert ids["legacy-text-sup"] in live_inc
    assert ids["archived-src"] not in live_inc


def test_lexical_search_nodes_excludes_curated_supersedes_without_stealing_limit_slots(tmp_path: Path) -> None:
    db_path, _ = _build_db(tmp_path)
    mdb = mds.MemoryDatabase(db_path)

    # FTS search with tight limit=4: curated superseded row must be excluded and must not steal a slot.
    res = mdb.search_nodes("zebra-policy", limit=4)
    names = [r["name"] for r in res["results"]]
    assert "rule-v1-curated" not in names
    assert len(names) == 4
    assert "rule-v2-curated" in names

    # Exact lookup by name must also exclude curated-superseded row.
    exact = mdb.search_nodes("rule-v1-curated", limit=5)
    assert "rule-v1-curated" not in [r["name"] for r in exact["results"]]

    # Unique-name curated-superseded entity returns empty on exact lookup.
    unique_res = mdb.create_entities(
        [
            {"name": "xylophone-old-unique", "entityType": "feedback", "observations": ["quasar-unique-body-old"]},
            {"name": "xylophone-new-unique", "entityType": "feedback", "observations": ["different-body-replacement"]},
        ]
    )
    uids = {r["name"]: r["id"] for r in unique_res["results"]}
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'operator')",
            (uids["xylophone-new-unique"], uids["xylophone-old-unique"]),
        )
        con.commit()
    finally:
        con.close()
    assert mdb.search_nodes("xylophone-old-unique", limit=5)["results"] == []

    # Noisy graph_enrichment_nightly target, dead-source target, and self-loop remain searchable.
    for live_name in ("ref-fedora-live", "target-dead-src", "self-loop-live"):
        found = mdb.search_nodes(live_name, limit=5)
        assert live_name in [r["name"] for r in found["results"]]


def test_fused_recall_json_excludes_curated_supersedes_and_labels_when_included(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    db_path, ids = _build_db(tmp_path)

    async def fake_dense(db, q, limit, viewer, scope, include_superseded=False):
        return json.dumps(
            {
                "query": q,
                "count": 4,
                "confidence": 0.91,
                "low_confidence": False,
                "embedder": "local",
                "results": [
                    {"name": "rule-v1-curated", "entityType": "feedback", "score": 0.91},
                    {"name": "rule-v2-curated", "entityType": "feedback", "score": 0.89},
                    {"name": "ref-fedora-live", "entityType": "reference", "score": 0.85},
                    {"name": "legacy-text-sup", "entityType": "reference", "score": 0.80},
                ],
            }
        )

    async def fake_lex(q, n, v=None, s=None, match=None):
        return {"success": True, "results": []}

    monkeypatch.setattr(svt, "semantic_recall_json", fake_dense)

    out_default = json.loads(
        asyncio.run(
            svt.fused_recall_json(
                db_path,
                "zebra-policy",
                limit=10,
                search_nodes_fn=fake_lex,
                include_superseded=False,
            )
        )
    )
    default_names = [r["name"] for r in out_default["results"]]
    assert "rule-v1-curated" not in default_names
    assert "legacy-text-sup" not in default_names
    assert "rule-v2-curated" in default_names
    assert "ref-fedora-live" in default_names

    out_inc = json.loads(
        asyncio.run(
            svt.fused_recall_json(
                db_path,
                "zebra-policy",
                limit=10,
                search_nodes_fn=fake_lex,
                include_superseded=True,
            )
        )
    )
    by_name = {r["name"]: r for r in out_inc["results"]}
    assert by_name["rule-v1-curated"]["superseded_by"] == ids["rule-v2-curated"]
    assert by_name["rule-v1-curated"]["superseded_by_name"] == "rule-v2-curated"
    assert by_name["legacy-text-sup"]["superseded_by_name"] == "reference-arc-agi-3-published-scores"
    assert "superseded_by" not in by_name["ref-fedora-live"]


def test_add_entity_relationship_enforces_supersedes_authorization(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    db_path = tmp_path / "auth.db"
    # Standalone repo does not ship optional scripts/graph-rag.py; provide a minimal
    # SQLite-backed GraphRAG fixture in tmp_path when the external script is absent.
    if not os.path.isfile(os.path.join(grt.AGENTIC_SYSTEM_PATH, "scripts", "graph-rag.py")):
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        (scripts_dir / "graph-rag.py").write_text(
            "import json, sqlite3\n"
            "class GraphRAG:\n"
            "    def __init__(self, db_path):\n"
            "        self.db_path = str(db_path)\n"
            "    def add_relationship(self, source_id, target_id, rel_type, weight=1.0, is_causal=False, context=None):\n"
            "        con = sqlite3.connect(self.db_path)\n"
            "        try:\n"
            "            cur = con.execute(\n"
            "                'INSERT INTO relations (from_entity_id, to_entity_id, relation_type, weight, is_causal, context) VALUES (?, ?, ?, ?, ?, ?)',\n"
            "                (source_id, target_id, rel_type, weight, int(bool(is_causal)), json.dumps(context) if context else None),\n"
            "            )\n"
            "            con.commit()\n"
            "            return cur.lastrowid\n"
            "        finally:\n"
            "            con.close()\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(grt, "AGENTIC_SYSTEM_PATH", str(tmp_path))
    mdb = mds.MemoryDatabase(db_path)
    created = mdb.create_entities(
        [
            {"name": "auto-mem-protected", "entityType": "auto_memory/feedback", "observations": ["zebra-auth protected operator memory"]},
            {"name": "user-pref-protected", "entityType": "user_preference", "observations": ["zebra-auth user pref"]},
            {"name": "lesson-assistant", "entityType": "reasoning_lesson/pattern", "observations": ["zebra-auth auto lesson"]},
            {"name": "tool-target-old", "entityType": "feedback", "observations": ["zebra-auth old tool note"]},
            {"name": "tool-source-new", "entityType": "feedback", "observations": ["zebra-auth new tool note"]},
            {"name": "tool-archived-src", "entityType": "feedback", "observations": ["zebra-auth archived source"]},
        ]
    )
    ids = {r["name"]: r["id"] for r in created["results"]}
    con = sqlite3.connect(str(db_path))
    try:
        for stmt in (
            "ALTER TABLE relations ADD COLUMN weight REAL DEFAULT 1.0",
            "ALTER TABLE relations ADD COLUMN is_causal BOOLEAN DEFAULT 0",
            "ALTER TABLE relations ADD COLUMN context TEXT",
        ):
            try:
                con.execute(stmt)
            except sqlite3.OperationalError:
                pass
        con.execute(
            "UPDATE entities SET archived_at = '2026-12-01 00:00:00' WHERE id = ?",
            (ids["tool-archived-src"],),
        )
        con.commit()
    finally:
        con.close()

    registered: dict[str, object] = {}

    class _FakeApp:
        def tool(self):
            def _dec(fn):
                registered[fn.__name__] = fn
                return fn

            return _dec

    grt.register_graphrag_tools(_FakeApp(), db_path=db_path)
    add_rel = registered["add_entity_relationship"]

    # 1. Refuses supersedes targeting auto_memory/*
    r_auto = asyncio.run(add_rel(ids["tool-source-new"], ids["auto-mem-protected"], "supersedes"))
    assert r_auto["success"] is False and "auto_memory" in r_auto["error"]

    # 2. Refuses supersedes targeting user_* / TRUST_USER
    r_user = asyncio.run(add_rel(ids["tool-source-new"], ids["user-pref-protected"], "supersedes"))
    assert r_user["success"] is False and "cannot supersede" in r_user["error"]

    # 3. Refuses TRUST_ASSISTANT (reasoning_lesson/*) superseding TRUST_TOOL (feedback)
    r_low = asyncio.run(add_rel(ids["lesson-assistant"], ids["tool-target-old"], "supersedes"))
    assert r_low["success"] is False and "cannot supersede" in r_low["error"]

    # 4. Refuses archived source and self-loop
    r_dead = asyncio.run(add_rel(ids["tool-archived-src"], ids["tool-target-old"], "supersedes"))
    assert r_dead["success"] is False and "hidden" in r_dead["error"]
    r_self = asyncio.run(add_rel(ids["tool-target-old"], ids["tool-target-old"], "supersedes"))
    assert r_self["success"] is False and "self-supersession" in r_self["error"]

    # 5. Allows non-supersedes relation targeting auto_memory/*
    r_rel = asyncio.run(add_rel(ids["tool-source-new"], ids["auto-mem-protected"], "relates_to"))
    assert r_rel["success"] is True

    # 6. Allows live TRUST_TOOL -> live TRUST_TOOL non-auto_memory supersedes
    r_ok = asyncio.run(add_rel(ids["tool-source-new"], ids["tool-target-old"], "SUPERSEDES"))
    assert r_ok["success"] is True
    assert r_ok["relation_type"] == "supersedes"

    # Confirm DB has ONLY the authorized supersedes row and hides ONLY tool-target-old.
    con = sqlite3.connect(str(db_path))
    sup_rows = con.execute(
        "SELECT from_entity_id, to_entity_id, context FROM relations WHERE relation_type='supersedes'"
    ).fetchall()
    con.close()
    assert len(sup_rows) == 1
    assert sup_rows[0][0] == ids["tool-source-new"]
    assert sup_rows[0][1] == ids["tool-target-old"]
    assert '"authorized_supersedes": true' in (sup_rows[0][2] or "")

    found = [r["name"] for r in mdb.search_nodes("zebra-auth", limit=20)["results"]]
    assert "tool-target-old" not in found
    assert "auto-mem-protected" in found
    assert "user-pref-protected" in found
    assert "tool-source-new" in found


def test_read_side_immunity_and_list_hidden_entities_audit(tmp_path: Path) -> None:
    db_path = tmp_path / "read_immunity.db"
    mdb = mds.MemoryDatabase(db_path)
    created = mdb.create_entities(
        [
            {"name": "auto-protected-raw", "entityType": "auto_memory/reference", "observations": ["quokka-read auto memory"]},
            {"name": "user-protected-raw", "entityType": "user_profile", "observations": ["quokka-read user profile"]},
            {"name": "tool-protected-from-lesson", "entityType": "reference", "observations": ["quokka-read tool doc"]},
            {"name": "lesson-low-rank", "entityType": "reasoning_lesson/distilled", "observations": ["quokka-read lesson"]},
            {"name": "tool-src-live", "entityType": "reference", "observations": ["quokka-read replacement"]},
            {"name": "tool-dst-superseded", "entityType": "reference", "observations": ["quokka-read old doc"]},
            {"name": "quarantined-item", "entityType": "reference", "observations": ["quokka-read bad item"]},
            {"name": "text-superseded-item", "entityType": "reference", "observations": ["quokka-read text sup"]},
            {"name": "expired-item", "entityType": "reference", "observations": ["quokka-read expired"]},
        ]
    )
    ids = {r["name"]: r["id"] for r in created["results"]}
    con = sqlite3.connect(str(db_path))
    try:
        for stmt in (
            "ALTER TABLE relations ADD COLUMN context TEXT",
            "ALTER TABLE entities ADD COLUMN valid_until TIMESTAMP",
            "ALTER TABLE entities ADD COLUMN trust_rank INTEGER DEFAULT 2",
        ):
            try:
                con.execute(stmt)
            except sqlite3.OperationalError:
                pass
        # Exercise full production SQL path (all columns present), including legacy
        # trust_rank=2 on an auto_memory/* row so auto_memory immunity is verified independently.
        con.execute("UPDATE entities SET trust_rank = 2 WHERE id = ?", (ids["auto-protected-raw"],))
        con.execute("UPDATE entities SET trust_rank = 3 WHERE id = ?", (ids["user-protected-raw"],))
        con.execute("UPDATE entities SET trust_rank = 1 WHERE id = ?", (ids["lesson-low-rank"],))
        con.execute("UPDATE entities SET trust_rank = 2 WHERE id IN (?, ?, ?)", (ids["tool-protected-from-lesson"], ids["tool-src-live"], ids["tool-dst-superseded"]))
        assert sf._schema_capabilities(con) == (True, True, True)
        # Raw SQLite inserts bypassing add_entity_relationship:
        # Unauthorized edges that MUST NOT hide targets:
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'manual')",
            (ids["tool-src-live"], ids["auto-protected-raw"]),
        )
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'manual')",
            (ids["tool-src-live"], ids["user-protected-raw"]),
        )
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'manual')",
            (ids["lesson-low-rank"], ids["tool-protected-from-lesson"]),
        )
        # Authorized edge that MUST hide tool-dst-superseded:
        con.execute(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) VALUES (?, ?, 'supersedes', 'manual')",
            (ids["tool-src-live"], ids["tool-dst-superseded"]),
        )
        # Other hidden states for list_hidden_entities audit:
        con.execute("UPDATE entities SET tier = 'quarantine' WHERE id = ?", (ids["quarantined-item"],))
        con.execute(
            "UPDATE entities SET superseded_by = 'canonical-replacement-doc' WHERE id = ?",
            (ids["text-superseded-item"],),
        )
        con.execute(
            "UPDATE entities SET valid_until = '2020-01-01 00:00:00' WHERE id = ?",
            (ids["expired-item"],),
        )
        con.commit()
    finally:
        con.close()

    # Read-side search_nodes + suppression set + validity never hide protected entries.
    names = [r["name"] for r in mdb.search_nodes("quokka-read", limit=20)["results"]]
    assert "auto-protected-raw" in names
    assert "user-protected-raw" in names
    assert "tool-protected-from-lesson" in names
    assert "tool-dst-superseded" not in names

    sup_set = svt._load_suppression_set(db_path, include_superseded=False)
    assert ids["auto-protected-raw"] not in sup_set
    assert ids["user-protected-raw"] not in sup_set
    assert ids["tool-protected-from-lesson"] not in sup_set
    assert ids["tool-dst-superseded"] in sup_set

    # list_hidden_entities audit exposes every hidden entity with exact reasons.
    audit = sf.list_hidden_entities(db_path, limit=50)
    assert audit["success"] is True
    by_name = {item["name"]: item["reasons"] for item in audit["hidden_entities"]}
    assert "auto-protected-raw" not in by_name
    assert "user-protected-raw" not in by_name
    assert "tool-protected-from-lesson" not in by_name
    assert any("superseded via relation by 'tool-src-live'" in r for r in by_name["tool-dst-superseded"])
    assert any("quarantine" in r for r in by_name["quarantined-item"])
    assert any("canonical-replacement-doc" in r for r in by_name["text-superseded-item"])
    assert any("expired valid_until" in r for r in by_name["expired-item"])

    # Reason filter narrows results accurately.
    rel_only = sf.list_hidden_entities(db_path, reason_filter="superseded via relation")
    assert [i["name"] for i in rel_only["hidden_entities"]] == ["tool-dst-superseded"]

    # write_gate.hidden_reason reports relation supersession and TEXT superseded_by.
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        assert "superseded via relation by 'tool-src-live'" in (
            wg.hidden_reason(cur, ids["tool-dst-superseded"]) or ""
        )
        assert "canonical-replacement-doc" in (
            wg.hidden_reason(cur, ids["text-superseded-item"]) or ""
        )
        assert wg.hidden_reason(cur, ids["auto-protected-raw"]) is None
    finally:
        con.close()
