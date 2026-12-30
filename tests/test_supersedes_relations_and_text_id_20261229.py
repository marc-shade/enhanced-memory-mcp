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

import memory_db_service as mds  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402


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
