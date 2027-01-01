"""Old faults of the memory server and of this suite, repaired 2026-12-27.

Each test failed before the repair. Two guard what already worked: a contradicted fact is
marked, and no other write comes between reading and writing in update_entity.

- memory_revert waited for its own write lock, failed and kept the lock: every other write on the
  computer then failed until the server process ended. It reverts now, and no function that opens
  the database itself keeps a connection, whichever of its statements fails.
- The two graph tools returned archived, replaced, quarantined and private entries, and
  search_with_reasoning_priority returned the first three.
- store_fact_versioned marked an entry as replaced by itself, and answered CONFLICT_RESOLVED or
  CREATE when the old fact was not marked or nothing was stored.
- store_fact_versioned let an entry that the search does not show replace one that it shows,
  so the search showed neither, and answered CONFLICT_RESOLVED.
- update_entity answered "added", but the search never showed the text.
- No write said that the search does not show the entry it went to.
- A text that was given without a list was stored as single letters.
- One version that cannot be read stopped every revert and every update of its entry.
- memory_revert brought a secret back that was stored before the daemon cleaned its texts.
- omnimem_hybrid_graph_search did not say that its graph half had failed.
- Three tests asked the live model server on port 11434.

Gaps / not covered: the code of the daemon runs in this process, without its socket. The modules
with the same connection pattern outside server.py and api/ (agi/*, letta_memory_blocks,
provenance and others) are not covered, except the one function that was seen to keep the lock.
The vector search is a stand-in; no Qdrant and no model answers here.
"""

import asyncio
import difflib
import inspect
import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import atommem.tools
import contextual_llm
import memory_paths
import omnimem_nhop_tools as nhop
import pytest
import reasoning_tools
import secret_scrubber
import server
import write_gate
from agi import metacognition
from api import memory as api_memory
from api import versioning
from memory_client import MemoryClient
from memory_db_service import MemoryDatabase
from test_recall_latency_optimizations import _patch_qdrant_client

ROOT = Path(__file__).resolve().parent.parent


def finish(answer):
    return asyncio.run(answer) if inspect.iscoroutine(answer) else answer


class Store:
    """A throwaway database, written and searched with the code of the daemon."""

    def __init__(self, path):
        self.path = path
        self.db = MemoryDatabase(path)

    def write(self, name, *texts, kind="note", origin=None):
        entity = {"name": name, "entityType": kind, "observations": list(texts)}
        answer = self.db.create_entities([entity], origin=origin)
        assert answer["success"], answer
        return answer["results"][0]["id"]

    def sql(self, statement, *params):
        conn = sqlite3.connect(self.path)
        try:
            rows = conn.execute(statement, params).fetchall()
            conn.commit()
            return rows
        finally:
            conn.close()

    def shown(self, query, viewer=None):
        """What search_nodes answers: {name: observations}."""
        answer = self.db.search_nodes(query, 50, viewer)
        assert answer["success"], answer
        return {hit["name"]: hit["observations"] for hit in answer["results"]}

    def rows(self, name):
        return [
            row[0]
            for row in self.sql(
                "SELECT o.content FROM observations o JOIN entities e ON e.id = o.entity_id "
                "WHERE e.name = ? ORDER BY o.id",
                name,
            )
        ]

    def versions(self, name):
        return self.sql(
            "SELECT v.version_number, v.commit_message FROM memory_versions v "
            "JOIN entities e ON e.id = v.entity_id WHERE e.name = ? ORDER BY v.id",
            name,
        )

    def lock_is_free(self):
        """Could another program write at this moment?"""
        other = sqlite3.connect(self.path, timeout=0)
        try:
            other.execute("BEGIN IMMEDIATE")
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            other.close()


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    made = Store(path)
    monkeypatch.setenv("ENHANCED_MEMORY_DB_PATH", str(path))
    monkeypatch.delenv("ENHANCED_MEMORY_TRUST_LOCK", raising=False)
    monkeypatch.setattr(server, "MEMORY_DIR", tmp_path)
    for module in (server, versioning, metacognition):
        monkeypatch.setattr(module, "DB_PATH", path)
    # Never the shared socket: importing server may have picked up its default.
    monkeypatch.setattr(
        server, "memory_client", MemoryClient(os.environ["MEMORY_DB_SOCKET_PATH"])
    )
    monkeypatch.setattr(server, "TPU_SCORING_AVAILABLE", False)
    monkeypatch.setattr(server, "score_importance", lambda *_a, **_k: 0.5)
    server.init_database()
    return made


def revert(name, version):
    return finish(server.memory_revert.fn(name, version))


# The ways to take an entry out of the search, and how an answer has to name them.
HIDE = {
    "archived at ": "UPDATE entities SET archived_at = CURRENT_TIMESTAMP WHERE id = ?",
    "replaced by 'newer'": "UPDATE entities SET superseded_by = "
    "(SELECT id FROM entities WHERE name = 'newer') WHERE id = ?",
    "in quarantine": "UPDATE entities SET tier = 'quarantine' WHERE id = ?",
}


# ---- revert ---------------------------------------------------------------------------


def test_revert_brings_the_old_content_back_and_gives_the_lock_back(store):
    store.write("port", "the port is ninety")
    store.write("port", "the port is eighty", kind="setting")

    answer = revert("port", 1)

    assert store.lock_is_free()
    assert (answer["success"], answer["reverted_to"], answer["new_version"]) == (True, 1, 3)
    assert store.shown("ninety") == {"port": ["the port is ninety"]}
    assert store.shown("eighty") == {}, "the index still finds the text that is gone"
    assert store.sql("SELECT entity_type FROM entities") == [("note",)]
    assert store.versions("port") == [
        (1, "create"),
        (2, "update via create_entities"),
        (3, "Reverted to version 1"),
    ]
    assert store.write("other", "another entry") > 0


def test_a_revert_can_be_reverted(store):
    for text in ("a one", "b two", "c three"):
        store.write("e", text)
    after = {}
    for number, version in enumerate((1, 3, 4, 2, 5), start=4):
        assert revert("e", version)["new_version"] == number
        after[number] = (store.shown("e")["e"], sorted(store.rows("e")))
    assert after == {
        4: (["a one"], ["a one"]),
        5: (["c three"], ["a one", "b two", "c three"]),
        6: (["a one"], ["a one"]),  # version 4 was itself a revert
        7: (["b two"], ["a one", "b two"]),
        8: (["c three"], ["a one", "b two", "c three"]),  # so was version 5
    }


def test_the_context_line_of_a_write_goes_and_comes_back_with_it(store):
    """The enrichment adds a line after the rows of each write. It quotes them."""
    entity = store.write("e", "first")

    def enriched(*texts):
        store.write("e", *texts)
        line = f"[Context: a note about {texts[0]}]"
        store.sql("INSERT INTO observations (entity_id, content) VALUES (?, ?)", entity, line)
        return line

    of_first = enriched("first")
    of_second = enriched("second", "with more")  # version 2
    enriched("first")  # version 3: the same line a second time, now after `second`
    revert("e", 1)
    assert store.rows("e") == ["first", of_first]
    assert store.shown("second") == {}
    of_third = enriched("third")  # version 5
    enriched("first")
    revert("e", 2)
    assert store.rows("e") == ["first", of_first, "second", "with more", of_second]
    assert store.shown("third") == {}
    revert("e", 5)
    assert store.rows("e") == ["first", of_first, "third", of_third]


def test_a_context_line_that_a_write_itself_brought_is_an_ordinary_text(store):
    """Older entries hold the line in the payload, before the text."""
    store.write("e", "first")
    store.write("e", "[Context: a note about second]", "second")
    revert("e", 1)
    assert store.rows("e") == ["first"]
    revert("e", 2)
    assert store.rows("e") == ["first", "[Context: a note about second]", "second"]


def test_revert_leaves_rows_alone_that_the_history_does_not_know(store):
    entity = store.write("e", "first")
    for text in ("[Context: about e]", "older than the history"):
        store.sql("INSERT INTO observations (entity_id, content) VALUES (?, ?)", entity, text)
    versioning.commit("e", "a snapshot lists all rows")
    store.write("e", "second")

    revert("e", 1)

    assert store.rows("e") == ["first", "[Context: about e]", "older than the history"]


def test_revert_does_not_bring_back_rows_that_were_deleted_on_purpose(store):
    entity = store.write("e", "first")
    store.write("e", "second")
    # ops/reconcile_file_memories.py empties an entry before it writes the file again.
    store.sql("DELETE FROM observations WHERE entity_id = ?", entity)
    store.write("e", "third")

    revert("e", 2)

    assert store.rows("e") == ["second"]
    assert store.shown("e") == {"e": ["second"]}


def test_a_write_after_a_revert_is_recorded(store):
    store.write("e", "first")
    store.write("e", "second")
    revert("e", 1)
    store.write("e", "first")  # what the revert left: no change, so no version
    assert [number for number, _ in store.versions("e")] == [1, 2, 3]
    store.write("e", "second")
    assert [number for number, _ in store.versions("e")] == [1, 2, 3, 4]
    assert store.shown("e") == {"e": ["second"]}


def test_revert_makes_the_index_read_the_entry_again(store):
    entity = store.write("e", "first")
    store.write("e", "second")
    store.sql("UPDATE entities SET vector_indexed_at = '2099-01-01' WHERE id = ?", entity)
    revert("e", 1)
    assert store.sql("SELECT vector_indexed_at FROM entities WHERE id = ?", entity) == [(None,)]


def test_revert_makes_the_write_gate_read_the_entry_again(store):
    """The gate absorbs a new lesson that is close to a known one, and then stores nothing."""
    kind = "reasoning_lesson/ops"
    first = "always read the log of the daemon before you restart it on a node"
    second = "keep three copies of every backup and test one of them each month"
    entity = store.write("lesson", first, kind=kind)
    store.write("lesson", second, kind=kind)

    def offer(name, *texts):
        lesson = {"name": name, "entityType": kind, "observations": list(texts)}
        answer = store.db.create_entities([lesson])
        return [taken["absorbed_by_id"] for taken in answer.get("absorbed", [])]

    assert offer("probe", first, second) == [entity]
    revert("lesson", 1)
    assert offer("known again", first) == [entity]
    assert offer("new again", first, second) == []
    assert set(store.shown("backup")) == {"new again"}


@pytest.mark.parametrize("change", ["revert", "update"])
def test_no_other_write_comes_between_reading_and_writing(store, monkeypatch, change):
    store.write("e", "first")
    store.write("e", "second")
    decode, free = server.decompress_data, []

    def reading(blob):
        free.append(store.lock_is_free())
        if change == "revert" and len(free) == 1:
            store.write("e", "third")  # the revert reads once more when it has the lock
        return decode(blob)

    monkeypatch.setattr(server, "decompress_data", reading)
    if change == "revert":
        assert revert("e", 1)["new_version"] == 4
        assert store.rows("e") == ["first"], "`third` was overlooked"
        assert free[:2] == [True, True]
        del free[:2]
    else:
        api_memory.update_entity("e", ["third"])
    assert free and not any(free)


@pytest.mark.parametrize(
    "payload", [["old text"], "old text", {"observations": "old text", "people": ["Ada"]}]
)
def test_a_payload_in_an_old_form_is_read(store, payload):
    entity = store.write("e", "old text")
    blob = server.compress_data(payload)[0]
    store.sql("UPDATE entities SET compressed_data = ? WHERE id = ?", blob, entity)
    store.sql("UPDATE memory_versions SET compressed_data = ? WHERE entity_id = ?", blob, entity)
    api_memory.update_entity("e", ["new text"])
    assert store.shown("new") == {"e": ["old text", "new text"]}
    assert revert("e", 1)["success"]
    assert store.shown("e") == {"e": ["old text"]}
    for (stored,) in store.sql("SELECT compressed_data FROM memory_versions"):
        kept = server.decompress_data(stored)
        assert not isinstance(payload, dict) or kept["people"] == ["Ada"]


def test_the_revert_of_the_sandbox_does_the_same(store):
    store.write("e", "first")
    store.write("e", "second")
    assert versioning.revert("e", 1) == {
        "reverted": True,
        "entity": "e",
        "reverted_to": 1,
        "new_version": 3,
    }
    assert store.shown("e") == {"e": ["first"]}
    with pytest.raises(ValueError, match="Version 9 not found"):
        versioning.revert("e", 9)
    with pytest.raises(ValueError, match="Entity not found"):
        versioning.revert("nobody", 1)


def test_only_the_sandbox_revert_leaves_a_branch_without_versions(store):
    store.write("e", "first")
    store.write("e", "second")
    versioning.branch("e", "trial")
    assert revert("e", 1) == {"error": "Version 1 not found"}
    assert versioning.revert("e", 1)["new_version"] == 1  # the first one of the branch
    assert store.shown("e") == {"e": ["first"]}


def damage(store, name, version):
    store.sql(
        "UPDATE memory_versions SET compressed_data = x'00' WHERE version_number = ? "
        "AND entity_id = (SELECT id FROM entities WHERE name = ?)",
        version,
        name,
    )


@pytest.mark.parametrize(("damaged", "kept"), [(2, "second"), (3, "third")])
def test_a_version_that_cannot_be_read_stops_only_the_revert_to_itself(store, damaged, kept):
    for text in ("first", "second", "third"):
        store.write("e", text)
    damage(store, "e", damaged)

    assert f"Version {damaged} cannot be read" in revert("e", damaged)["error"]
    assert store.shown("e") == {"e": ["third"]}
    answer = versioning.revert("e", 1)

    assert (answer["new_version"], answer["unreadable_versions"]) == (4, [damaged])
    assert store.shown("e") == {"e": ["first"]}
    # Nobody can say that the text came with the damaged version, so it stays in the rows.
    assert store.rows("e") == ["first", kept]
    assert revert("e", 4)["success"], "the new version can be read"


def test_an_update_does_not_need_the_former_version(store):
    store.write("e", "first")
    damage(store, "e", 1)
    assert api_memory.update_entity("e", ["second"])["observations_added"] == 1
    assert store.shown("second") == {"e": ["first", "second"]}
    newest = "SELECT diff_from_previous FROM memory_versions ORDER BY id DESC LIMIT 1"
    assert "diff unavailable" in store.sql(newest)[0][0]


KEY = "AKIA" + "B" * 16


@pytest.fixture
def old_secrets(store):
    """Two versions from before the cleaning. The second one also left its rows."""
    recalled = "<memory-recall>nothing else</memory-recall>"
    raw = [f"the first key is {KEY}", f"<memory-recall>x: y</memory-recall> the second, {KEY}"]
    entity = store.write("e", raw[0])
    store.write("e", raw[1])
    clean = store.rows("e")
    assert KEY not in str(clean) and "memory-recall" not in str(clean)
    for number, text in enumerate(raw, start=1):
        content = {"name": "e", "type": "note", "observations": [text, recalled]}
        blob = server.compress_data(content)[0]
        store.sql(
            "UPDATE memory_versions SET compressed_data = ? WHERE version_number = ?", blob, number
        )
    store.sql("UPDATE observations SET content = ? WHERE content = ?", raw[1], clean[1])
    store.sql("INSERT INTO observations (entity_id, content) VALUES (?, ?)", entity, recalled)
    store.write("e", "third")
    return entity, raw, clean


def test_revert_cleans_the_old_text_as_a_write_does(store, old_secrets):
    _, _, clean = old_secrets
    answer = revert("e", 1)
    assert store.shown("key") == {"e": [clean[0]]}
    assert store.rows("e") == [clean[0]], "the raw row went, the clean one is not doubled"
    assert answer["secrets_redacted"] == ["aws_access_key"]
    assert revert("e", 2)["success"]
    assert store.shown("e") == {"e": [clean[1]]}
    assert store.rows("e") == clean
    versions = store.sql("SELECT compressed_data FROM memory_versions WHERE version_number > 2")
    assert KEY not in str([server.decompress_data(blob) for (blob,) in versions])
    assert "secrets_redacted" not in revert("e", 3)


def test_revert_cleans_a_row_that_it_keeps(store, old_secrets):
    """The graph tools show the rows, and the answer says that the secret is gone."""
    entity, _, clean = old_secrets
    old = "  a row that is older than the history "
    store.sql("INSERT INTO observations (entity_id, content) VALUES (?, ?)", entity, old)
    assert KEY in str(store.rows("e"))
    assert revert("e", 2)["secrets_redacted"] == ["aws_access_key"]
    assert store.rows("e") == [*clean, old]
    assert store.shown(KEY) == {}, "the text index still holds the key"


def test_revert_leaves_a_row_that_is_no_text(store):
    entity = store.write("e", "first")
    store.write("e", "second")
    store.sql("INSERT INTO observations (entity_id, content) VALUES (?, ?)", entity, b"\x00\x01")
    assert revert("e", 1)["success"]
    assert store.rows("e") == ["first", b"\x00\x01"]


def test_revert_follows_the_setting_for_secrets(store, old_secrets, monkeypatch):
    _, raw, clean = old_secrets
    monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "block")
    before = store.rows("e"), store.versions("e")
    assert "secret_scrubber" in revert("e", 1)["error"]
    assert (store.rows("e"), store.versions("e")) == before
    assert revert("e", 3)["success"], "the secrets of other versions are no obstacle"
    monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "off")
    off = revert("e", 1)["new_version"]  # its record now holds raw texts
    assert store.shown(KEY) == {"e": [raw[0]]}
    monkeypatch.delenv("ENHANCED_MEMORY_SECRET_ACTION")
    revert("e", 3)
    assert set(store.rows("e")) == {*clean, "third"}
    revert("e", off)
    assert set(store.rows("e")) == set(clean), "only `third` came after it"


def test_a_text_that_a_revert_took_away_raw_comes_back_clean(store, monkeypatch):
    store.write("e", "first")
    monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "off")
    store.write("e", f"the key is {KEY}")
    store.write("e", "third")
    assert revert("e", 1)["success"]  # its record names the raw text
    assert store.rows("e") == ["first"]
    monkeypatch.delenv("ENHANCED_MEMORY_SECRET_ACTION")
    assert revert("e", 3)["success"]
    first, middle, third = store.rows("e")
    assert (first, third) == ("first", "third")
    assert middle.startswith("the key is ") and KEY not in middle


def test_revert_cleans_a_long_history_before_it_takes_the_lock(store, monkeypatch):
    for number in range(5):
        store.write("e", f"text {number}")
    scrub, held = secret_scrubber.scrub_entity, []

    def watched(entity, **kwargs):
        if not store.lock_is_free():
            held.append(entity)
        return scrub(entity, **kwargs)

    monkeypatch.setattr(secret_scrubber, "scrub_entity", watched)
    assert revert("e", 2)["success"]
    assert [entity["observations"] for entity in held] == [["text 1"]], "only what it writes"


def test_the_server_answers_other_calls_while_it_reverts(monkeypatch):
    other_call = threading.Event()
    monkeypatch.setattr(server, "revert_entity", lambda *_a: {"in time": other_call.wait(3)})

    async def two_calls():
        slow = asyncio.create_task(server.memory_revert.fn("e", 1))
        await asyncio.sleep(0.01)
        other_call.set()
        return await slow

    assert asyncio.run(two_calls()) == {"in time": True}


@pytest.mark.parametrize("change", ["revert", "update"])
def test_the_trust_lock_also_holds_for_a_direct_write(store, monkeypatch, change):
    owner = {"agent": "owner", "channel": "user"}
    store.write("rule", "first", origin=owner)
    store.write("rule", "second", origin=owner)
    monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", "1")
    if change == "revert":
        assert "trust lock refused" in revert("rule", 1)["error"]
    else:
        with pytest.raises(ValueError, match="trust lock refused"):
            api_memory.update_entity("rule", ["third"])
    assert store.shown("rule") == {"rule": ["second"]}
    assert store.db.get_memory_status()["write_path"]["trust_lock"]["blocks"] == 1
    assert store.lock_is_free()


# ---- the write lock -------------------------------------------------------------------


def failing_connect(connect, fail_at, opened):
    """sqlite3.connect whose statement number `fail_at` runs and then raises."""

    class Failing(sqlite3.Connection):
        is_open = True

        def cursor(self, factory=None):
            return super().cursor(factory or FailingCursor)

        def execute(self, *args):
            return self.cursor().execute(*args)

        def executemany(self, *args):
            return self.cursor().executemany(*args)

        def commit(self):
            opened.ran()
            super().commit()

        def close(self):
            self.is_open = False
            super().close()

    class FailingCursor(sqlite3.Cursor):
        def execute(self, *args):
            super().execute(*args)
            opened.ran()
            return self

        def executemany(self, *args):
            super().executemany(*args)
            opened.ran()
            return self

    def wrapped(*args, **kwargs):
        conn = connect(*args, factory=Failing, **kwargs)
        opened.append(conn)
        return conn

    opened.fail_at = fail_at
    return wrapped


class Opened(list):
    """The connections of one run, and how many statements they ran."""

    count = 0
    fail_at = 0

    def ran(self):
        self.count += 1
        if self.count == self.fail_at:
            raise sqlite3.OperationalError(f"injected after statement {self.count}")


ENTRY = {"name": "alpha", "entityType": "note", "observations": ["text"]}
DIRECT = {
    "init_database": lambda ids: server.init_database(),
    "create_version": lambda ids: server.create_version(ids["alpha"], {"v": 1}),
    "store_fact_versioned": lambda ids: server.store_fact_versioned.fn(fact="new", name="beta"),
    "_enrich_new_entities": lambda ids: server._enrich_new_entities([ENTRY]),
    "_score_and_tier_entities": lambda ids: server._score_and_tier_entities([ENTRY]),
    "memory_diff": lambda ids: server.memory_diff.fn("alpha"),
    "memory_revert": lambda ids: server.memory_revert.fn("alpha", 1),
    "memory_branch": lambda ids: server.memory_branch.fn("alpha", "trial"),
    "detect_memory_conflicts": lambda ids: server.detect_memory_conflicts.fn(),
    "save_implementation_plan": lambda ids: server.save_implementation_plan.fn("x", [{}]),
    "api diff": lambda ids: versioning.diff("alpha"),
    "api revert": lambda ids: versioning.revert("alpha", 1),
    "api branch": lambda ids: versioning.branch("alpha", "trial"),
    "api history": lambda ids: versioning.history("alpha"),
    "api commit": lambda ids: versioning.commit("alpha", "snapshot"),
    "api update_entity": lambda ids: api_memory.update_entity("alpha", ["more"]),
    "track_reasoning_strategy": lambda ids: metacognition.MetaCognition().track_reasoning_strategy(
        "agent", "plan first", "deductive", True, 0.5
    ),
}


class Prefix:
    """The model that writes the context line."""

    def __init__(self, before=lambda: None):
        self.before = before

    async def generate_prefix(self, entity_name, entity_type, observations):
        self.before()
        return f"[Context: {entity_name}]", 0, 0

    def get_stats(self):
        return {}


@pytest.mark.parametrize("name", DIRECT)
def test_no_failing_statement_leaves_a_connection_open(store, monkeypatch, tmp_path, name):
    """Every statement of the function fails once. Whatever is left open keeps the write lock."""
    ids = {"alpha": store.write("alpha", "first text of alpha")}
    store.write("alpha", "second text of alpha")
    ids["beta"] = store.write("beta", "a text of beta")
    store.write("plan_x", "step")
    for twin in ("twin_a", "twin_b"):
        store.write(twin, "the same long text for the comparison of two entries")
    metacognition_tables = (ROOT / "migrations" / "004_agi_phase4_metacognition.sql").read_text()
    conn = sqlite3.connect(store.path)
    conn.executescript(metacognition_tables)
    conn.close()

    async def stored(_entities):
        return {"results": [{"id": ids["beta"]}]}

    conflict = {"id": str(ids["alpha"]), "name": "alpha"}
    decision = {"action": "CONFLICT_RESOLVED", "reason": "r", "conflict_with": conflict}
    monkeypatch.setattr(server, "create_entities", SimpleNamespace(fn=stored))
    monkeypatch.setattr(atommem.tools, "decide_fact", lambda *_a: decision)
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", Prefix)
    monkeypatch.setattr(server.logger, "disabled", True)

    connect = sqlite3.connect
    start = connect(tmp_path / "start")
    if name != "init_database":  # that one makes the tables, so it starts without them
        source = connect(store.path)
        source.backup(start)
        source.close()

    def content():
        conn = connect(store.path)
        try:
            present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
            return [
                conn.execute(statement).fetchall()
                for table, statement in (
                    ("entities", "SELECT * FROM entities"),
                    ("observations", "SELECT * FROM observations"),
                    ("memory_versions", "SELECT * FROM memory_versions"),
                    ("memory_branches", "SELECT * FROM memory_branches"),
                )
                if table in present
            ]
        finally:
            conn.close()

    kept, fail_at = {}, 0
    while True:
        fail_at += 1
        # A new file each time: what an earlier run left open cannot stop this one.
        for file in store.path.parent.glob("memory.db*"):
            file.unlink()
        target = connect(store.path)
        start.backup(target)
        target.close()
        before = content()
        opened = Opened()
        error = None
        monkeypatch.setattr(sqlite3, "connect", failing_connect(connect, fail_at, opened))
        try:
            finish(DIRECT[name](ids))
        except sqlite3.OperationalError as exc:
            error = exc  # its traceback keeps the frames and their cursors alive
        finally:
            monkeypatch.setattr(sqlite3, "connect", connect)
        if not store.lock_is_free():
            kept[fail_at] = "write lock kept"
        elif any(conn.is_open for conn in opened):
            kept[fail_at] = "connection left open"
        elif error is not None and name != "init_database" and content() != before:
            kept[fail_at] = "half-made change stored"
        for conn in opened:
            if conn.is_open:  # a closed one can belong to another thread
                conn.close()
        if opened.count < fail_at:
            break  # every statement has failed once
    start.close()
    assert fail_at > 1, "the function ran no statement"
    assert kept == {}, "the number is the statement that failed"


def test_open_db_gives_the_lock_back_although_rows_are_unread(store):
    store.write("one", "text")
    store.write("two", "text")
    with pytest.raises(RuntimeError), memory_paths.open_db(store.path) as conn:
        conn.execute("UPDATE entities SET tier = 'x'")
        rows = conn.execute("SELECT name FROM entities")
        raise RuntimeError
    assert store.lock_is_free(), rows
    assert store.sql("SELECT COUNT(*) FROM entities WHERE tier = 'x'") == [(0,)]


@pytest.mark.parametrize("file", ["server.py", "api/memory.py", "api/versioning.py"])
def test_the_database_is_opened_with_open_db_only(file):
    """A new function with the old pattern fails here."""
    assert "sqlite3.connect(" not in (ROOT / file).read_text()


def scorer(store, free):
    """The scoring service. Each call notes whether another program could write meanwhile."""

    def score(*_args, **_kwargs):
        free.append(store.lock_is_free())
        return 0.9

    return score


def test_scoring_holds_no_lock_while_it_waits_for_the_service(store, monkeypatch):
    free = []
    monkeypatch.setattr(server, "score_importance", scorer(store, free))
    names = ["one", "two", "three"]
    for name in names:
        store.write(name, "text")
    answer = finish(server._score_and_tier_entities([{"name": name} for name in names]))
    assert free == [True, True, True]
    assert answer["tier_assignments"]["long_term"] == 3
    assert store.sql("SELECT DISTINCT tier FROM entities") == [("long_term",)]


def test_scoring_holds_no_lock_after_a_refused_update(store, monkeypatch):
    for name in ("one", "two"):
        store.write(name, "text")
    store.sql(
        "CREATE TRIGGER refuse BEFORE UPDATE OF tier ON entities WHEN OLD.name = 'one' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    free = []
    monkeypatch.setattr(server, "score_importance", scorer(store, free))
    answer = finish(server._score_and_tier_entities([{"name": "one"}, {"name": "two"}]))
    assert free == [True, True]
    assert answer["tier_assignments"]["long_term"] == 1
    assert store.sql("SELECT name FROM entities WHERE tier = 'long_term'") == [("two",)]


def test_enrichment_holds_no_lock_after_a_refused_row(store, monkeypatch):
    first = store.write("one", "text")
    store.write("two", "text")
    store.sql(
        "CREATE TRIGGER refuse BEFORE INSERT ON observations WHEN NEW.content = '[Context: one]' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    free = []
    generator = Prefix(before=lambda: free.append(store.lock_is_free()))
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", lambda: generator)
    entity = {"entityType": "note", "observations": ["text"]}
    answer = finish(
        server._enrich_new_entities([{"name": "one", **entity}, {"name": "two", **entity}])
    )
    assert free == [True, True]
    assert (answer["enriched"], answer["failed"]) == (1, 1)
    assert store.rows("two") == ["text", "[Context: two]"]
    assert store.sql("SELECT content FROM observations WHERE entity_id = ?", first) == [("text",)]


def test_the_comparison_of_entries_holds_no_lock(store, monkeypatch):
    for name in ("twin_a", "twin_b", "twin_c"):
        store.write(name, "the same long text for the comparison of all the entries")
    free = []

    class Matcher(difflib.SequenceMatcher):
        def ratio(self):
            free.append(store.lock_is_free())
            return super().ratio()

    monkeypatch.setattr(difflib, "SequenceMatcher", Matcher)
    answer = finish(server.detect_memory_conflicts.fn())
    assert free == [True, True, True]
    assert answer["conflicts_detected"] == 3
    assert store.sql("SELECT COUNT(*) FROM memory_conflicts") == [(3,)]


def test_a_second_agent_with_the_same_strategy_does_not_keep_the_lock(store):
    conn = sqlite3.connect(store.path)
    conn.executescript((ROOT / "migrations" / "004_agi_phase4_metacognition.sql").read_text())
    conn.close()
    track = metacognition.MetaCognition().track_reasoning_strategy
    track("first agent", "plan first", "deductive", True, 0.5)
    with pytest.raises(sqlite3.IntegrityError) as error:  # its traceback keeps the frame alive
        track("second agent", "plan first", "deductive", True, 0.5)
    assert store.lock_is_free(), error


# ---- what the search tools may show ---------------------------------------------------

SHOWN_TO = {
    None: {"open", "untagged", "own", "granted", "foreign"},
    "reader": {"open", "own", "granted"},
    "stranger": {"open"},
}


def link(store, first, second):
    store.sql(
        "INSERT INTO relations (from_entity_id, to_entity_id, relation_type) VALUES (?, ?, 'r')",
        first,
        second,
    )


@pytest.fixture
def graph(store):
    """One entry per rule of search_nodes, all with the word `lantern` and all linked."""
    store.db.search_nodes("lantern", 1, "reader")  # makes the visibility tables
    ids = {}

    def add(prefix):
        hidden_first = "archived replaced quarantined foreign untagged own granted open"
        for kind in hidden_first.split():
            ids[kind] = store.write(f"{prefix}{kind}", f"a lantern, {kind}")
        for kind, visibility, owner in (
            ("open", "cluster", None),
            ("own", "private", "reader"),
            ("granted", "private", "somebody"),
            ("foreign", "private", "somebody"),
            ("archived", "public", None),
            ("replaced", "public", None),
            ("quarantined", "public", None),
        ):
            store.sql(
                "INSERT INTO entity_visibility (entity_id, visibility, owner_agent) "
                "VALUES (?, ?, ?)",
                ids[kind],
                visibility,
                owner,
            )
            link(store, ids["open"], ids[kind])
        for statement, kind in (
            ("INSERT INTO entity_acl (entity_id, agent_id) VALUES (?, 'reader')", "granted"),
            ("UPDATE entities SET archived_at = CURRENT_TIMESTAMP WHERE id = ?", "archived"),
            ("UPDATE entities SET superseded_by = id + 1 WHERE id = ?", "replaced"),
            ("UPDATE entities SET tier = 'quarantine' WHERE id = ?", "quarantined"),
        ):
            store.sql(statement, ids[kind])
        return ids

    return add


def registered_by(register, path):
    """The tools of a module as the server registers them: {name: function}."""
    found = {}
    app = SimpleNamespace(tool=lambda: lambda func: found.setdefault(func.__name__, func))
    register(app, path)
    return found


@pytest.fixture
def tools(store):
    registered = registered_by(nhop.register_omnimem_nhop_tools, store.path)
    assert set(registered) == {"omnimem_nhop_retrieve", "omnimem_hybrid_graph_search"}

    def call(tool, query, viewer=None, **kwargs):
        if viewer:
            kwargs["viewer_agent"] = viewer
        answer = finish(registered[tool](query, **kwargs))
        assert answer["success"], answer
        return answer

    return call


def no_vectors(monkeypatch):
    monkeypatch.setattr(nhop, "_ollama_embed", lambda _text: None)


def all_vectors(monkeypatch, ids, filters=True):
    """An index that finds every entry, the hidden ones first, and knows no visibility."""

    class Index:
        def __init__(self, **_kwargs):
            pass

        def get_collections(self):
            return SimpleNamespace(collections=[SimpleNamespace(name=nhop.QDRANT_COLLECTION)])

        def query_points(self, collection_name, query, limit, with_payload, query_filter=None):
            allowed = set(query_filter.must[0].has_id) if filters and query_filter else set(ids)
            hits = [SimpleNamespace(id=i, payload={}, score=0.9) for i in ids if i in allowed]
            return SimpleNamespace(points=hits[:limit])

    monkeypatch.setattr(nhop, "_ollama_embed", lambda _text: [0.0])
    monkeypatch.setattr(nhop, "QdrantClient", Index)
    # Where the library is not installed, the tool needs its models and the sign that it is there.
    monkeypatch.setattr(nhop, "_QDRANT_AVAILABLE", True)
    _patch_qdrant_client(monkeypatch, Index)


@pytest.mark.parametrize("tool", ["omnimem_nhop_retrieve", "omnimem_hybrid_graph_search"])
@pytest.mark.parametrize("seeds", ["name", "text", "vector"])
@pytest.mark.parametrize("viewer", SHOWN_TO)
def test_graph_tools_show_what_search_nodes_shows(
    store, graph, tools, monkeypatch, viewer, seeds, tool
):
    prefix = "lantern_" if seeds == "name" else ""
    ids = graph(prefix)
    if seeds == "vector":
        all_vectors(monkeypatch, list(ids.values()), filters=False)
    else:
        no_vectors(monkeypatch)
    expected = {prefix + kind for kind in SHOWN_TO[viewer]}
    assert set(store.shown("lantern", viewer)) == expected

    answer = tools(tool, "lantern", viewer, limit=50)

    assert {hit["name"] for hit in answer["results"]} == expected
    named = {seed["name"] for seed in answer.get("seed_entities", [])}
    assert named <= expected


@pytest.mark.parametrize("tool", ["omnimem_nhop_retrieve", "omnimem_hybrid_graph_search"])
@pytest.mark.parametrize("seeds", ["text", "vector"])
def test_hidden_entries_take_no_place_from_visible_ones(graph, tools, monkeypatch, seeds, tool):
    ids = graph("")
    if seeds == "vector":
        all_vectors(monkeypatch, list(ids.values()))
        word = "lamp"  # in no text, so only the index can find the entry
    else:
        no_vectors(monkeypatch)
        word = "lantern"
    answer = tools(tool, word, "stranger", limit=1, max_seeds=1)
    assert [hit["name"] for hit in answer["results"]] == ["open"]


def test_a_hidden_entry_is_no_bridge_in_the_graph(store, tools, monkeypatch):
    no_vectors(monkeypatch)
    start, hidden, near, beyond = (
        store.write(name, text)
        for name, text in (
            ("start", "a lantern"), ("hidden", "x"), ("near", "y"), ("beyond", "z"),
        )
    )
    for first, second in ((start, hidden), (hidden, beyond), (start, near)):
        link(store, first, second)
    store.sql("UPDATE entities SET archived_at = CURRENT_TIMESTAMP WHERE id = ?", hidden)
    answer = tools("omnimem_nhop_retrieve", "lantern")
    distances = {hit["name"]: hit["graph_distance"] for hit in answer["results"]}
    assert distances == {"start": 0, "near": 1}
    assert answer["total_graph_entities"] == 2


@pytest.mark.parametrize("tool", ["omnimem_nhop_retrieve", "omnimem_hybrid_graph_search"])
def test_a_scoped_viewer_sees_nothing_where_nothing_was_ever_tagged(
    store, tools, monkeypatch, tool
):
    no_vectors(monkeypatch)
    store.write("e", "a lantern")
    assert tools(tool, "lantern", "reader")["results"] == []
    assert store.shown("lantern", "reader") == {}


def test_the_hybrid_search_says_that_its_graph_half_failed(store, tools, monkeypatch):
    no_vectors(monkeypatch)
    store.write("e", "a lantern")
    assert "degraded" not in tools("omnimem_hybrid_graph_search", "lantern")
    store.sql("ALTER TABLE relations RENAME TO gone")
    answer = tools("omnimem_hybrid_graph_search", "lantern")
    assert [hit["name"] for hit in answer["results"]] == ["e"], "from the text half"
    assert "no such table: relations" in answer["degraded"]


def test_the_reasoning_search_shows_what_search_nodes_shows(store, graph):
    graph("")
    registered = registered_by(reasoning_tools.register_reasoning_tools, store.path)
    answer = finish(registered["search_with_reasoning_priority"]("lantern", limit=50))
    found = {hit["entity"]["name"] for hit in answer["results"]}
    assert found == set(store.shown("lantern")) == SHOWN_TO[None]


# ---- the answer of store_fact_versioned -----------------------------------------------


@pytest.fixture
def store_fact(store, monkeypatch):
    """store_fact_versioned with the decision given and the write done by the daemon's code."""

    async def create(entities):
        answer = store.db.create_entities(entities)
        return {key: answer[key] for key in ("results", "absorbed", "error") if key in answer}

    monkeypatch.setattr(server, "create_entities", create)

    def call(name, text, action="CREATE", conflict=None, **kwargs):
        decision = {
            "action": action,
            "reason": "logical conflict detected",
            "store_text": text,
            "conflict_with": conflict,
        }
        monkeypatch.setattr(atommem.tools, "decide_fact", lambda *_a: decision)
        return finish(server.store_fact_versioned.fn(fact=text, name=name, **kwargs))

    return call


def test_a_changed_fact_is_not_replaced_by_itself(store, store_fact):
    entity = store.write("port", "the port is ninety")
    conflict = {"id": str(entity), "name": "port"}
    answer = store_fact("port", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert store.shown("port") == {"port": ["the port is eighty"]}
    assert store.sql("SELECT superseded_by, valid_until FROM entities") == [(None, None)]
    assert (answer["action"], answer["stored_id"], answer["superseded"]) == (
        "CONFLICT_RESOLVED", entity, None,
    )
    assert "holds the new text" in answer["reason"]
    assert len(store.versions("port")) == 2, "the former text must stay as a version"


def test_a_contradicted_fact_is_marked(store, store_fact):
    old = store.write("old", "the port is ninety")
    conflict = {"id": str(old), "name": "old"}
    answer = store_fact("new", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert (answer["action"], answer["superseded"]) == ("CONFLICT_RESOLVED", conflict)
    marked_by = store.sql("SELECT superseded_by FROM entities WHERE id = ?", old)
    assert marked_by == [(answer["stored_id"],)]
    assert store.shown("port") == {"new": ["the port is eighty"]}


def test_a_fact_that_could_not_be_marked_is_not_called_resolved(store, store_fact):
    old = store.write("old", "the port is ninety")
    store.sql(
        "CREATE TRIGGER refuse BEFORE UPDATE OF superseded_by ON entities "
        "BEGIN SELECT RAISE(ABORT, 'no mark today'); END"
    )
    conflict = {"id": str(old), "name": "old"}
    answer = store_fact("new", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert store.lock_is_free()
    assert answer["action"] == "CONFLICT_UNRESOLVED"
    assert "no mark today" in answer["reason"]
    assert (answer["superseded"], answer["conflict_with"]) == (None, conflict)
    assert set(store.shown("port")) == {"old", "new"}, "both facts are current, as the answer says"


def test_a_fact_that_the_trust_lock_keeps_is_not_called_resolved(store, store_fact, monkeypatch):
    old = store.write("old", "the port is ninety", origin={"agent": "owner", "channel": "user"})
    monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", "1")
    conflict = {"id": str(old), "name": "old"}
    answer = store_fact("new", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert (answer["action"], answer["trust_lock_blocked"]) == ("CONFLICT_UNRESOLVED", True)
    assert "trust lock refused" in answer["reason"]


def test_a_fact_that_another_writer_replaced_meanwhile_is_not_claimed(store, store_fact):
    old = store.write("old", "the port is ninety")
    other = store.write("other", "the port is seventy")
    store.sql("UPDATE entities SET superseded_by = ? WHERE id = ?", other, old)
    conflict = {"id": str(old), "name": "old"}
    answer = store_fact("new", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert (answer["action"], answer["superseded"]) == ("CONFLICT_RESOLVED", None)
    assert store.sql("SELECT superseded_by FROM entities WHERE id = ?", old) == [(other,)]


@pytest.mark.parametrize("why", HIDE)
def test_a_fact_in_a_hidden_entry_replaces_nothing(store, store_fact, why):
    """Else the search shows neither of the two. Shortest way: b replaces a, then a again."""
    hidden = store.write("a", "the port is ninety")
    shown = store.write("newer", "the port is eighty")
    store.sql(HIDE[why], hidden)
    conflict = {"id": str(shown), "name": "newer"}
    answer = store_fact("a", "the port is ninety", "CONFLICT_RESOLVED", conflict)
    assert store.lock_is_free()
    assert store.shown("port") == {"newer": ["the port is eighty"]}
    assert (answer["action"], answer["stored_id"]) == ("CONFLICT_UNRESOLVED", hidden)
    assert (answer["superseded"], answer["conflict_with"]) == (None, conflict)
    assert why in answer["reason"] and why in answer["hidden"]


@pytest.mark.parametrize("why", HIDE)
@pytest.mark.parametrize("own", [False, True])
def test_a_fact_that_nobody_can_find_is_not_called_stored(store, store_fact, why, own):
    """session_distill counts CREATE and CONFLICT_RESOLVED as stored."""
    store.write("newer", "another text")
    hidden = store.write("a", "the port is ninety")
    store.sql(HIDE[why], hidden)
    conflict = {"id": str(hidden), "name": "a"}  # found before another writer hid it
    decision = ("CONFLICT_RESOLVED", conflict) if own else ("CREATE", None)
    answer = store_fact("a", "the port is ninety", *decision)
    assert store.shown("port") == {}
    assert (answer["action"], answer["stored_id"]) == ("STORED_HIDDEN", hidden)
    assert why in answer["reason"] and why in answer["hidden"]


def test_two_facts_that_are_stored_at_once_do_not_replace_each_other(
    store, store_fact, monkeypatch
):
    old = store.write("old", "the port is ninety")
    create, look, free = server.create_entities, write_gate.hidden_reason, []

    async def overtaken(entities):
        """The writer of the other fact marks this one before its turn comes."""
        answer = await create(entities)
        store.sql("UPDATE entities SET superseded_by = ? WHERE name = 'new'", old)
        return answer

    def looking(conn, entity_id):
        free.append(store.lock_is_free())
        return look(conn, entity_id)

    monkeypatch.setattr(server, "create_entities", overtaken)
    monkeypatch.setattr(write_gate, "hidden_reason", looking)
    conflict = {"id": str(old), "name": "old"}
    answer = store_fact("new", "the port is eighty", "CONFLICT_RESOLVED", conflict)
    assert answer["action"] == "CONFLICT_UNRESOLVED"
    assert store.shown("port") == {"old": ["the port is ninety"]}
    assert free and not any(free), "the check and the mark are one step for other writers"


@pytest.mark.parametrize("action", ["CREATE", "CONFLICT_RESOLVED"])
def test_a_fact_that_was_not_stored_is_an_error(store, monkeypatch, action):
    old = store.write("old", "the port is ninety")
    decision = {"action": action, "reason": "r", "conflict_with": {"id": str(old), "name": "old"}}
    monkeypatch.setattr(atommem.tools, "decide_fact", lambda *_a: decision)
    # The real create_entities; its daemon does not run.
    answer = finish(server.store_fact_versioned.fn(fact="the port is eighty", name="new"))
    assert answer["action"] == "ERROR"
    assert "Memory-DB service error" in answer["reason"]
    assert (answer["stored_id"], answer["superseded"]) == (None, None)


def test_a_fact_that_the_write_gate_absorbs_is_a_duplicate(store, store_fact):
    text = "always read the log of the daemon before you restart it"
    known = store.write("lesson", text, kind="reasoning_lesson/ops")
    answer = store_fact("lesson again", text, entity_type="reasoning_lesson/ops")
    assert (answer["action"], answer["stored_id"]) == ("IGNORE", None)
    assert answer["duplicate_of"] == {"id": known, "name": "lesson"}


# ---- update_entity --------------------------------------------------------------------


def test_the_search_shows_a_text_that_execute_code_added(store):
    store.write("cake", "original walnut")
    code = "result = update_entity('cake', ['added marzipan'], 'a second text')"
    answer = finish(server.execute_code.fn(code))
    assert answer["success"], answer
    assert store.lock_is_free()
    both = {"cake": ["original walnut", "added marzipan"]}
    assert store.shown("marzipan") == both
    assert store.shown("walnut") == both
    assert store.versions("cake") == [(1, "create"), (2, "a second text")]
    newest = store.sql("SELECT MAX(id) FROM memory_versions")[0][0]
    assert answer["result"]["version_id"] == newest
    assert answer["result"]["observations_added"] == 1


def test_update_entity_adds_a_text_once(store):
    entity = store.write("cake", "walnut")
    added = api_memory.update_entity("cake", ["marzipan", "marzipan", "walnut"])
    assert added["observations_added"] == 1
    assert api_memory.update_entity("cake", ["marzipan"]) == {
        "entity_id": entity,
        "version_id": None,
        "observations_added": 0,
    }
    assert store.rows("cake") == ["walnut", "marzipan"]
    # What the old update_entity left: in the rows, but not in what the search shows.
    store.sql("INSERT INTO observations (entity_id, content) VALUES (?, 'nougat')", entity)
    assert api_memory.update_entity("cake", ["nougat"])["observations_added"] == 1
    assert store.rows("cake") == ["walnut", "marzipan", "nougat"]
    assert store.shown("nougat") == {"cake": ["walnut", "marzipan", "nougat"]}


def test_update_entity_cleans_a_text_as_the_daemon_does(store, monkeypatch):
    store.write("cake", "walnut")
    key = "AKIA" + "B" * 16
    api_memory.update_entity("cake", [f"the key is {key}"])
    assert key not in str(store.rows("cake")) + str(store.shown("cake"))
    assert len(store.rows("cake")) == 2
    recalled = "<memory-recall>cake: walnut</memory-recall>"
    assert api_memory.update_entity("cake", [recalled, ""])["observations_added"] == 0
    api_memory.update_entity("cake", [f"{recalled} and sugar"])
    assert store.rows("cake")[2:] == ["and sugar"]
    monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "block")
    with pytest.raises(ValueError, match="secret_scrubber"):
        api_memory.update_entity("cake", [f"again {key}"])
    assert len(store.rows("cake")) == 3


# ---- every write ----------------------------------------------------------------------


@pytest.fixture
def create(store, monkeypatch):
    """The tool create_entities, with the daemon's code behind it."""

    async def write(entities):
        return store.db.create_entities(entities)

    class Quote(Prefix):
        async def generate_prefix(self, entity_name, entity_type, observations):
            return f"[Context: {' and '.join(observations)}]", 0, 0

    monkeypatch.setattr(server.memory_client, "create_entities", write)
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", Quote)
    return lambda *entities: finish(server.create_entities.fn(list(entities)))


@pytest.mark.parametrize("why", HIDE)
def test_a_write_says_that_the_search_does_not_show_the_entry(store, create, why):
    entity = store.write("e", "first")
    store.write("newer", "another text")

    def answers():
        return {
            "daemon": store.db.create_entities([{**ENTRY, "name": "e"}])["results"][0],
            "update_entity": api_memory.update_entity("e", ["more"]),
            "memory_revert": revert("e", 1),
            "api revert": versioning.revert("e", 2),
        }

    assert [name for name, answer in answers().items() if "hidden" in answer] == []
    store.sql(HIDE[why], entity)
    for name, answer in answers().items():
        assert why in answer["hidden"], name
    assert store.shown("text") == {"newer": ["another text"]}
    # The server gives each entry that it writes a new tier. That does not end a quarantine.
    stored = create({**ENTRY, "name": "e"})["results"][0]
    assert why in stored["hidden"]


def test_the_note_names_every_reason(store):
    entity = store.write("e", "first")
    store.write("newer", "another text")
    for statement in HIDE.values():
        store.sql(statement, entity)
    note = api_memory.update_entity("e", ["more"])["hidden"]
    assert [why for why in HIDE if why not in note] == []


def test_a_saved_plan_says_that_the_search_does_not_show_it(store, create):
    save = server.save_implementation_plan.fn
    assert "hidden" not in finish(save("first", [{"do": "it"}]))
    store.sql(HIDE["archived at "], store.write("plan_second", "Step 1: {'do': 'it'}"))
    assert "archived at " in finish(save("second", [{"do": "it"}]))["hidden"]


def test_a_write_that_landed_is_no_error_when_the_second_look_fails(store, create, monkeypatch):
    store.sql(HIDE["archived at "], store.write("e", "first"))
    look, looks = write_gate.hidden_reason, []

    def once(cursor, entity_id):
        looks.append(entity_id)
        if len(looks) > 1:
            raise sqlite3.OperationalError("database is locked")
        return look(cursor, entity_id)

    monkeypatch.setattr(write_gate, "hidden_reason", once)
    answer = create({**ENTRY, "name": "e"})
    assert (answer["created"], len(looks)) == (1, 1)
    assert "archived at " in answer["results"][0]["shown_again"]


@pytest.mark.parametrize("way", ["daemon", "server", "update_entity"])
def test_a_text_without_a_list_is_one_observation(store, create, way):
    text = "a plain zinc note"
    entity = {"name": "e", "entityType": "note", "observations": text}
    if way == "daemon":
        assert store.db.create_entities([entity])["success"]
    elif way == "server":
        assert create(entity)["created"] == 1
    else:
        store.write("e", "first")
        assert api_memory.update_entity("e", text)["observations_added"] == 1
    assert store.shown("zinc")["e"][-1] == text
    expected = {
        "daemon": [text],
        "server": [text, f"[Context: {text}]"],  # the enrichment quotes what it was given
        "update_entity": ["first", text],
    }
    assert store.rows("e") == expected[way]


@pytest.mark.parametrize("way", ["daemon", "server", "update_entity"])
def test_a_dict_in_place_of_the_list_is_refused(store, create, way):
    """A loop over it would store its keys, lose the rest and answer success."""
    store.write("e", "first")
    observations = {"text": "a plain zinc note"}
    entity = {"name": "e", "entityType": "note", "observations": observations}
    if way == "update_entity":
        with pytest.raises(TypeError, match="list of texts"):
            api_memory.update_entity("e", observations)
    else:
        answer = store.db.create_entities([entity]) if way == "daemon" else create(entity)
        assert answer["failed"] == 1 and "list of texts" in str(answer["errors"])
    assert (store.shown("e"), store.rows("e")) == ({"e": ["first"]}, ["first"])


# ---- the suite itself -----------------------------------------------------------------


def test_conftest_keeps_the_tests_off_the_live_model_server():
    import embedding_providers
    import local_semantic_recall
    from neural_controller import rlm_distiller, systemone_client
    from neural_controller.layer3 import build_sdft_dataset
    from ops import lifecycle_run

    closed = "http://127.0.0.1:1"
    assert local_semantic_recall.OLLAMA_URL == closed
    assert [url for _, url, _ in embedding_providers.embed_backends()] == [closed]
    assert systemone_client.DEFAULT_SYSTEMONE_URL == closed
    assert rlm_distiller.DEFAULT_OLLAMA_URL == closed
    assert build_sdft_dataset.DEFAULT_OLLAMA_URL == closed
    assert lifecycle_run.Config().rlm_ollama_url == closed
    assert os.environ["EM_CANARY_OLLAMA_URL"] == closed
    assert os.environ["MEMORY_EMBED_LAN_URL"] == closed  # no default, but a node can set it
    if os.environ.get("ENHANCED_MEMORY_LIVE_OLLAMA") != "1":
        assert os.environ["ENRICHMENT_OLLAMA_URL"] == closed
