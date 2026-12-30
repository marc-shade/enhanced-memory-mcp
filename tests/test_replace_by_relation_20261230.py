"""One entry replaces another through the relation tool. Faults of commit 93a05b08, repaired 2026-12-30.

The tool wrote a `supersedes` relation, and a filter of its own hid the target in some of the
places that read the store. Now the tool marks `entities.superseded_by`, which all of them read.
The faults:
- Two or three entries that named each other all vanished, also after two calls at one moment.
- A corrected text of a hidden entry was found by no search, and the answer said that it was.
- A new lesson was absorbed by a hidden one and stored nowhere.
- The prompt hook still gave an agent the replaced text.
- An old text came back when its replacement was itself replaced.
- A memory note could be hidden after a write that gave it another type.
- The rule looked at the source and never at the caller, and nobody could see who the caller was
  or take the change back.

Each test failed against 93a05b08, and against this code with its rule taken out. Some rules were
there before, and those tests failed there only on the words of the answer: a source that is
archived, replaced or in quarantine, a source of a lower rank, and a memory note with its own
type. The nightly rows hid nothing there either; that test failed because of its other rows. One
case of the absorbed lesson passed there: the one with the mark `superseded_by` itself.

Gaps / not covered: the code of the daemon runs in this process, without its socket. No Qdrant and
no model answers here: for the search by meaning the tests ask the functions that decide what it
may show. The hook itself is not run, only the query that it takes from ops/recall_gate_sql.py.
"""

import json
import os
import sqlite3
import sys
import threading
import time
from unittest import mock

import graphrag_tools
import pytest
import semantic_vector_tools as vectors
import server
import write_gate
from ops.recall_gate_sql import build_hook_gate_sql
from _store_fixture import ROOT, finish, store  # noqa: F401  (fixture)

HOOK = {"agent": "hook:bee", "session": "chat-b", "channel": "hook"}
CALLER = {"agent": "codex", "session": "chat-a", "channel": "tool"}
DREAM = {"agent": "dream", "session": "night", "channel": "dream"}
USER = {"agent": "marc", "channel": "user"}


@pytest.fixture
def tools(store, tmp_path, monkeypatch):  # noqa: F811
    """The graph tools on the throwaway store, by name."""
    # Else graph-rag.py asks the live Qdrant on port 6333.
    monkeypatch.setitem(sys.modules, "qdrant_client", None)
    # Standalone repo does not ship optional scripts/graph-rag.py; provide a minimal
    # SQLite-backed GraphRAG fixture in tmp_path when the external script is absent.
    candidate_root = ROOT.parents[1]
    if os.path.isfile(os.path.join(str(candidate_root), "scripts", "graph-rag.py")):
        monkeypatch.setattr(graphrag_tools, "AGENTIC_SYSTEM_PATH", str(candidate_root))
    else:
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        (scripts_dir / "graph-rag.py").write_text(
            "import json, sqlite3\n"
            "class GraphRAG:\n"
            "    def __init__(self, db_path):\n"
            "        self.db_path = str(db_path)\n"
            "        con = sqlite3.connect(self.db_path)\n"
            "        try:\n"
            "            cols = {r[1] for r in con.execute('PRAGMA table_info(relations)')}\n"
            "            if 'weight' not in cols:\n"
            "                con.execute('ALTER TABLE relations ADD COLUMN weight REAL DEFAULT 1.0')\n"
            "            if 'is_causal' not in cols:\n"
            "                con.execute('ALTER TABLE relations ADD COLUMN is_causal BOOLEAN DEFAULT 0')\n"
            "            if 'context' not in cols:\n"
            "                con.execute('ALTER TABLE relations ADD COLUMN context TEXT')\n"
            "            con.commit()\n"
            "        finally:\n"
            "            con.close()\n"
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
            "            con.close()\n"
            "    def get_neighbors(self, entity_id, rel_type=None, direction='both', min_weight=0.0):\n"
            "        con = sqlite3.connect(self.db_path)\n"
            "        con.row_factory = sqlite3.Row\n"
            "        try:\n"
            "            out = []\n"
            "            if direction in ('outbound', 'both'):\n"
            "                q = (\n"
            "                    'SELECT r.id as rel_id, r.to_entity_id as neighbor_id, e.name as neighbor_name, '\n"
            "                    'e.entity_type, e.tier, r.relation_type, r.weight, r.is_causal, r.context, \"outbound\" as direction '\n"
            "                    'FROM relations r JOIN entities e ON r.to_entity_id = e.id '\n"
            "                    'WHERE r.from_entity_id = ? AND r.weight >= ? '\n"
            "                    'AND e.archived_at IS NULL AND e.superseded_by IS NULL AND COALESCE(e.tier, \"\") != \"quarantine\"'\n"
            "                )\n"
            "                params = [entity_id, min_weight]\n"
            "                if rel_type:\n"
            "                    q += ' AND r.relation_type = ?'\n"
            "                    params.append(rel_type)\n"
            "                out.extend([dict(r) for r in con.execute(q, params).fetchall()])\n"
            "            if direction in ('inbound', 'both'):\n"
            "                q = (\n"
            "                    'SELECT r.id as rel_id, r.from_entity_id as neighbor_id, e.name as neighbor_name, '\n"
            "                    'e.entity_type, e.tier, r.relation_type, r.weight, r.is_causal, r.context, \"inbound\" as direction '\n"
            "                    'FROM relations r JOIN entities e ON r.from_entity_id = e.id '\n"
            "                    'WHERE r.to_entity_id = ? AND r.weight >= ? '\n"
            "                    'AND e.archived_at IS NULL AND e.superseded_by IS NULL AND COALESCE(e.tier, \"\") != \"quarantine\"'\n"
            "                )\n"
            "                params = [entity_id, min_weight]\n"
            "                if rel_type:\n"
            "                    q += ' AND r.relation_type = ?'\n"
            "                    params.append(rel_type)\n"
            "                out.extend([dict(r) for r in con.execute(q, params).fetchall()])\n"
            "            return out\n"
            "        finally:\n"
            "            con.close()\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(graphrag_tools, "AGENTIC_SYSTEM_PATH", str(tmp_path))
    found = {}

    class App:
        def tool(self):
            return lambda function: found.setdefault(function.__name__, function)

    graphrag_tools.register_graphrag_tools(App(), db_path=store.path)
    return found


@pytest.fixture
def replace(tools):
    """replace(new, old): the answer of the relation tool."""

    def call(source, target, **more):
        return finish(tools["add_entity_relationship"](source, target, "supersedes", **more))

    return call


@pytest.fixture
def notes(store):  # noqa: F811
    """notes("a", "b"): writes entries that the prompt hook may show; {name: id}."""
    store.db.search_nodes("walnut", 1, "reader")  # makes the visibility tables

    def write(*names, kind="note", origin=HOOK):
        ids = {name: store.write(name, f"walnut {name}", kind=kind, origin=origin) for name in names}
        for entity in ids.values():
            store.sql(
                "INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')", entity
            )
        return ids

    return write


def shown_by(store, ids):  # noqa: F811
    """What each reader of the store shows of these entries: {reader: names}."""
    by_id = {entity: name for name, entity in ids.items()}
    every, suppressed = set(by_id), vectors._load_suppression_set(store.path, False)

    async def dense(*_args, **_kwargs):  # an index that still holds every entry
        hits = [{"name": name, "entityType": "note", "score": 0.9} for name in ids]
        return json.dumps({"query": "walnut", "count": len(hits), "results": hits})

    with mock.patch.object(vectors, "semantic_recall_json", dense):
        fused = json.loads(finish(vectors.fused_recall_json(store.path, "walnut", 50)))["results"]
    listed = finish(server.list_hidden_entities.fn(limit=1000))["hidden_entities"]
    conn = sqlite3.connect(store.path)
    try:
        gate = build_hook_gate_sql(conn, include_name=True)
        hook = {entity for entity in every if conn.execute(gate, (entity,)).fetchone()}
        unnamed = {entity for entity in every if not write_gate.hidden_reason(conn, entity)}
    finally:
        conn.close()
    readers = {
        "the search for words": {ids[name] for name in store.shown("walnut") if name in ids},
        "the search for a name": {ids[name] for name in ids if name in store.shown(name)},
        "the search by meaning, before": every - suppressed,
        "the search by meaning, after": vectors._load_live_among_ids(store.path, list(every), False),
        "the fused search": {ids[hit["name"]] for hit in fused},
        "the prompt hook": hook,
        "the answer of a write": unnamed,
        "the list of hidden entries": every - {entry["id"] for entry in listed},
    }
    return {reader: {by_id[entity] for entity in found} for reader, found in readers.items()}


def everywhere(store, ids):  # noqa: F811
    """The names that every reader shows. All readers have to agree."""
    readers = shown_by(store, ids)
    names = readers["the search for words"]
    assert readers == dict.fromkeys(readers, names)
    return names


# ---- nothing vanishes -----------------------------------------------------------------


@pytest.mark.parametrize(
    "calls, accepted, left",
    [
        (["ab", "ba"], [True, False], {"a", "c"}),
        (["bc", "ab", "ca"], [True, True, False], {"a"}),
        # b is hidden at the second call. At the third one a and c are both shown.
        (["ab", "bc", "ca"], [True, False, True], {"c"}),
    ],
)
def test_entries_that_name_each_other_do_not_all_vanish(
    store, notes, replace, calls, accepted, left  # noqa: F811
):
    ids = notes("a", "b", "c")
    answers = [replace(ids[new], ids[old]) for new, old in calls]
    assert [answer["success"] for answer in answers] == accepted
    for answer in answers:
        if not answer["success"]:
            assert "is hidden itself (not shown by search_nodes: " in answer["error"]
            assert "no search would show either of them" in answer["error"]
    assert not all(answer["success"] for answer in answers)
    assert everywhere(store, ids) == left


def test_two_calls_at_the_same_moment_are_not_both_accepted(
    store, notes, replace, monkeypatch  # noqa: F811
):
    look = write_gate.hidden_reason

    def look_and_wait(cursor, entity):  # so that the other call comes before the mark
        reason = look(cursor, entity)
        time.sleep(0.05)
        return reason

    monkeypatch.setattr(write_gate, "hidden_reason", look_and_wait)
    for turn in range(10):
        ids = notes(f"a{turn}", f"b{turn}")
        one, two = ids.values()
        start, answers = threading.Barrier(2), []

        def go(source, target):
            start.wait()
            answers.append(replace(source, target))

        threads = [threading.Thread(target=go, args=pair) for pair in ((one, two), (two, one))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert sorted(answer["success"] for answer in answers) == [False, True], turn
        [refused] = [answer for answer in answers if not answer["success"]]
        assert "is hidden itself" in refused["error"], "SQLite refused it, and not the rule"
        assert len(everywhere(store, ids)) == 1
    assert store.lock_is_free()


@pytest.mark.parametrize(
    "state, words",
    [
        ("archived_at = CURRENT_TIMESTAMP", "archived at "),
        ("tier = 'archive'", "in tier 'archive'"),
        ("tier = 'quarantine'", "in quarantine"),
        ("superseded_by = 'another'", "replaced by 'another'"),
        ("valid_until = '2026-01-01'", "valid until 2026-01-01"),
    ],
)
def test_a_hidden_entry_replaces_nothing(store, notes, replace, state, words):  # noqa: F811
    ids = notes("new", "old")
    store.sql(f"UPDATE entities SET {state} WHERE id = ?", ids["new"])  # test-only text
    answer = replace(ids["new"], ids["old"])
    assert (answer["success"], words in answer["error"]) == (False, True), answer
    assert "old" in everywhere(store, {"old": ids["old"]})
    assert store.sql("SELECT count(*) FROM relations") == [(0,)]
    assert store.lock_is_free()


def test_an_old_text_stays_away_when_its_replacement_is_replaced(store, notes, replace):  # noqa: F811
    ids = notes("v1", "v2", "v3")
    assert replace(ids["v2"], ids["v1"])["success"]
    # The way of store_fact_versioned.
    store.sql(
        "UPDATE entities SET valid_until = CURRENT_TIMESTAMP, superseded_by = ? WHERE id = ?",
        ids["v3"],
        ids["v2"],
    )
    assert everywhere(store, ids) == {"v3"}
    answer = replace(ids["v3"], ids["v1"])
    assert "'v1' is already replaced, so nothing was changed" in answer["error"]


def test_a_relation_that_the_tool_did_not_permit_hides_nothing(store, notes, replace):  # noqa: F811
    ids = notes("new", "old", "older")
    for target, context in (("old", "graph_enrichment_nightly"), ("older", "by hand"), ("older", None)):
        store.sql(
            "INSERT INTO relations (from_entity_id, to_entity_id, relation_type, context) "
            "VALUES (?, ?, 'supersedes', ?)",
            ids["new"],
            ids[target],
            context,
        )
    assert everywhere(store, ids) == {"new", "old", "older"}
    # The tool on the same pair hides the entry, and the nightly row stays what it is.
    assert replace(ids["new"], ids["old"])["success"]
    assert everywhere(store, ids) == {"new", "older"}
    nightly = "SELECT count(*) FROM relations WHERE context = 'graph_enrichment_nightly'"
    assert store.sql(nightly) == [(1,)]


# ---- what is written later --------------------------------------------------------------


def test_a_corrected_text_is_found_again_and_the_answer_says_only_that(store, notes, replace):  # noqa: F811
    ids = notes("new", "old")
    replace(ids["new"], ids["old"])
    entity = {"name": "old", "entityType": "note", "observations": ["walnut corrected"]}
    answer = store.db.create_entities([entity], origin=HOOK)["results"][0]
    assert answer["shown_again"] == "hidden until this write: superseded via relation by 'new'"
    assert "hidden" not in answer
    assert everywhere(store, ids) == {"new", "old"}
    assert set(store.shown("corrected")) == {"old"}


LESSON = "retry the upload with a longer timeout when the build server answers slowly after a start"
OTHER = "keep three copies of every backup and test one of them on another computer each month"


@pytest.mark.parametrize(
    "how",
    ["relation", "tier = 'archive'", "valid_until = '2026-01-01'", "superseded_by = 'another'"],
)
def test_a_hidden_lesson_absorbs_no_new_one(store, replace, how):  # noqa: F811
    kind = "reasoning_lesson/build"
    old = store.write("old lesson", LESSON, kind=kind)
    other = store.write("other lesson", OTHER, kind=kind)
    if how == "relation":
        assert replace(other, old)["success"]
    else:
        store.sql(f"UPDATE entities SET {how} WHERE id = ?", old)  # test-only text
    lesson = {"name": "new lesson", "entityType": kind, "observations": [LESSON]}
    answer = store.db.create_entities([lesson])
    assert (answer["created"], answer["absorbed"]) == (1, [])
    assert "new lesson" in store.shown("longer timeout")


# ---- who may do it ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["auto_memory/feedback", "AUTO_MEMORY/project", "auto_memory", "user_profile"])
@pytest.mark.parametrize("later", [None, "fact", "reasoning_lesson/x"])
def test_the_users_own_entry_is_never_hidden(store, notes, replace, kind, later):  # noqa: F811
    ids = {**notes("tool"), **notes("mine", kind=kind)}
    store.sql("UPDATE entities SET trust_rank = 2")  # as in most rows of the live store
    if later:  # an ordinary write, with the same text and another type
        store.write("mine", "walnut mine", kind=later, origin=HOOK)
    # Neither the tool nor a caller that calls itself the user.
    for origin in (None, CALLER, USER):
        answer = replace(ids["tool"], ids["mine"], origin=origin)
        assert "a relation cannot supersede 'mine': it is or was the user's own" in answer["error"]
    assert store.shown("mine") == {"mine": ["walnut mine"]}
    assert store.sql("SELECT superseded_by, valid_until FROM entities WHERE name = 'mine'") == [
        (None, None)
    ]


def test_an_agent_cannot_use_a_trusted_source_to_hide_the_note_of_another(store, notes, replace):  # noqa: F811
    """Agent A (rank 1) names a source of rank 3 to hide the note of agent B (rank 2)."""
    trusted = notes("trusted", kind="auto_memory/reference", origin=USER)
    assert store.sql("SELECT trust_rank FROM entities") == [(write_gate.TRUST_USER,)]
    ids = {**notes("note of b"), **trusted}
    answer = replace(ids["trusted"], ids["note of b"], origin=DREAM)
    assert answer["success"] is False
    assert "the caller 'dream' (rank assistant)" in answer["error"]
    assert "cannot supersede 'note of b' (rank tool)" in answer["error"]
    assert everywhere(store, ids) == {"note of b", "trusted"}
    assert store.sql("SELECT count(*) FROM relations") == [(0,)]


def test_a_trusted_caller_cannot_use_a_low_source(store, notes, replace):  # noqa: F811
    ids = {**notes("note of b"), **notes("dreamed", origin=DREAM)}
    answer = replace(ids["dreamed"], ids["note of b"], origin=USER)
    assert "with the source 'dreamed' (rank assistant) cannot supersede" in answer["error"]
    assert everywhere(store, ids) == {"note of b", "dreamed"}


def test_a_caller_without_a_name_gets_the_rank_of_an_unknown_writer(store, notes, replace):  # noqa: F811
    unknown = write_gate.resolve_trust_rank(write_gate.normalize_origin(None))
    trusted = notes("trusted", kind="auto_memory/reference", origin=USER)
    assert store.sql("SELECT trust_rank FROM entities") == [(write_gate.TRUST_USER,)]
    ids = {**notes("old"), **trusted}
    assert replace(ids["trusted"], ids["old"])["success"]
    listed = finish(server.list_hidden_entities.fn())["hidden_entities"][0]
    assert listed["replaced_by"]["agent"] == write_gate.UNKNOWN_AGENT
    rank = "SELECT json_extract(context, '$.writer_rank') FROM relations"
    assert store.sql(rank) == [(unknown,)] == [(write_gate.TRUST_TOOL,)]


# ---- who did it, and the way back -------------------------------------------------------


def test_the_caller_is_kept_and_the_change_can_be_undone(store, notes, replace, tools):  # noqa: F811
    ids = notes("new", "old")
    store.sql("UPDATE entities SET valid_until = '2099-01-01' WHERE id = ?", ids["old"])
    mine = {"caller": {"agent": "somebody else"}, "why": "newer"}
    assert replace(ids["new"], ids["old"], origin=CALLER, context=mine)["success"]
    assert everywhere(store, ids) == {"new"}
    [entry] = finish(server.list_hidden_entities.fn(reason_filter="via relation"))["hidden_entities"]
    store.sql("UPDATE entities SET vector_indexed_at = CURRENT_TIMESTAMP")
    at = entry["replaced_by"].pop("at")
    assert entry["replaced_by"] == {"source_id": ids["new"], **CALLER}
    assert entry["reasons"] == ["superseded via relation by 'new'"]

    undo = tools["undo_supersedes"]
    refused = finish(undo(ids["new"], ids["old"], origin=DREAM))
    assert "cannot undo what a writer of rank tool did" in refused["error"]
    # The way back stays open when the replacement itself is gone.
    store.sql("UPDATE entities SET archived_at = CURRENT_TIMESTAMP WHERE id = ?", ids["new"])
    assert finish(undo(ids["new"], ids["old"], origin=HOOK))["success"]

    assert everywhere(store, {"old": ids["old"]}) == {"old"}
    assert store.sql(
        "SELECT superseded_by, valid_until, vector_indexed_at FROM entities WHERE id = ?", ids["old"]
    ) == [(None, "2099-01-01", None)]
    # The trace holds both callers, and the origin of the entry's text is untouched: the hook
    # never shows an entry again that has a row of an unknown writer there.
    assert store.sql(
        "SELECT relation_type, created_at, json_extract(context, '$.caller.agent'), "
        "json_extract(context, '$.undone_by.agent'), json_extract(context, '$.why') FROM relations"
    ) == [("superseded_before", at, "codex", "hook:bee", "newer")]
    assert store.sql("SELECT agent FROM entity_origin WHERE entity_id = ?", ids["old"]) == [
        ("hook:bee",)
    ]
    again = finish(undo(ids["new"], ids["old"], origin=HOOK))
    assert "no supersedes relation" in again["error"]


def test_undo_takes_back_only_what_the_tool_did(store, notes, replace, tools):  # noqa: F811
    """The same source replaced the entry again in another way, after a new text had shown it."""
    ids = notes("new", "old")
    replace(ids["new"], ids["old"], origin=CALLER)
    store.write("old", "walnut corrected", origin=HOOK)
    store.sql(
        "UPDATE entities SET valid_until = '2026-12-31 00:00:00', superseded_by = ? WHERE id = ?",
        ids["new"],
        ids["old"],
    )
    answer = finish(tools["undo_supersedes"](ids["new"], ids["old"], origin=CALLER))
    assert "no supersedes relation" in answer["error"]
    assert everywhere(store, ids) == {"new"}
    [entry] = finish(server.list_hidden_entities.fn())["hidden_entities"]
    assert "replaced_by" not in entry


def test_a_record_that_an_older_server_wrote_over_stops_neither_the_list_nor_the_undo(
    store, notes, replace, tools  # noqa: F811
):
    """The tool of 93a05b08, called again for the pair, puts its own record into the same row."""
    ids = notes("new", "old")
    replace(ids["new"], ids["old"], origin=CALLER)
    old_record = {"authorized_supersedes": True, "writer_rank": write_gate.TRUST_TOOL}
    store.sql("UPDATE relations SET context = ?", json.dumps(old_record))
    assert everywhere(store, ids) == {"new"}
    [entry] = finish(server.list_hidden_entities.fn())["hidden_entities"]
    assert (entry["name"], entry["replaced_by"]["agent"]) == ("old", write_gate.UNKNOWN_AGENT)
    refused = finish(tools["undo_supersedes"](ids["new"], ids["old"], origin=DREAM))
    assert "cannot undo what a writer of rank tool did" in refused["error"]
    assert finish(tools["undo_supersedes"](ids["new"], ids["old"], origin=CALLER))["success"]
    assert everywhere(store, ids) == {"new", "old"}


# ---- the readers agree ------------------------------------------------------------------


@pytest.mark.parametrize(
    "state, words",
    [
        ("archived_at = CURRENT_TIMESTAMP, tier = 'archive'", "archived at "),
        ("tier = 'archive'", "in tier 'archive'"),
        ("tier = 'quarantine'", "in quarantine"),
        ("superseded_by = 'a name'", "replaced by 'a name'"),
    ],
)
def test_all_readers_agree_and_give_the_same_reason(store, notes, state, words):  # noqa: F811
    ids = notes("e", "live")
    store.sql(f"UPDATE entities SET {state} WHERE id = ?", ids["e"])  # test-only text
    assert everywhere(store, ids) == {"live"}
    [entry] = finish(server.list_hidden_entities.fn())["hidden_entities"]
    answer = store.db.create_entities(
        [{"name": "e", "entityType": "note", "observations": ["walnut e"]}], origin=HOOK
    )["results"][0]
    assert words in answer["hidden"]
    assert answer["hidden"] == f"not shown by search_nodes: {' and '.join(entry['reasons'])}"
