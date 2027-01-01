"""Three ways past a restriction, found by a security review and repaired 2027-01-01.

- ops/reconcile_file_memories.py did not look at the `visibility` of a file when it left the
  text of the entry alone. The entry stayed open to every agent although its file says private.
- With the trust lock on, memory_revert and update_entity took the rank of the writer from the
  type of the entry that they change. So every caller could change an entry of the user.
- The two graph tools read first which entries are visible and later what they say. An entry
  that was hidden in between was shown, with the text that it got after that.

Run: python -m pytest -q tests/test_restrictions_hold_20270101.py

Gaps / not covered: the code of the memory service runs in this process, without its socket.
The vector index is a stand-in. An entry that changes after the last read of a graph tool is
in the answer as it was before; no check in the tool can prevent that.
"""

import sqlite3
import sys
from pathlib import Path

import omnimem_nhop_tools as nhop
import pytest
import semantic_vector_tools
import write_gate
from api import memory as api_memory
from test_lock_revert_visibility_20261227 import (  # noqa: F401  (fixtures)
    Opened,
    all_vectors,
    failing_connect,
    link,
    no_vectors,
    revert,
    store,
    store_fact,
    tools,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import reconcile_file_memories as reconcile  # noqa: E402

CURATED = "auto_memory/feedback"


# ---- the visibility that a memory file asks for ---------------------------------------


class Files:
    """A folder of memory files, and the real reconcile job for it."""

    def __init__(self, store, folder):  # noqa: F811
        self.store, self.root, self.state = store, folder / "files", folder / "state"
        self.root.mkdir()

    def write(self, name, text, **head):
        lines = "".join(f"{key}: {value}\n" for key, value in head.items())
        (self.root / f"{name}.md").write_text(
            f"---\nname: {name}\ntype: feedback\n{lines}---\n\n{text}\n"
        )

    def go(self, before=lambda: None, after=lambda: None):
        """One pass. `before` and `after` run around its write through the server."""

        class Server:
            async def create_entities(_self, entities):
                before()
                answer = self.store.db.create_entities(entities)
                after()
                return answer

        return reconcile.run(
            self.root, self.store.path, apply=True, state_dir=self.state, writer=Server()
        )

    def spoke_before(self, name):
        """What is in the entry now was written after the last pass."""
        self.store.sql(
            "UPDATE memory_scope SET updated_at = datetime('now', '-1 hour') WHERE entity_name = ?",
            name,
        )


@pytest.fixture
def files(store, tmp_path):  # noqa: F811
    """`old` and `new` came from files, and every agent may see them."""
    made = Files(store, tmp_path)
    made.write("old", "a lantern")
    made.write("new", "a lamp")
    assert made.go()[1] == 0
    assert set(store.shown("lantern", "reader")) == {"old"}
    return made


@pytest.fixture
def newer(store, files):  # noqa: F811
    """A program wrote a newer text into `old`, and the file now names a replacement."""
    store.write("old", "a red lantern", kind=CURATED)
    files.spoke_before("old")
    return files


def tag(store, name):  # noqa: F811
    found = store.sql(
        "SELECT visibility FROM entity_visibility WHERE entity_id = "
        "(SELECT id FROM entities WHERE name = ?)",
        name,
    )
    return found[0][0] if found else None


@pytest.mark.parametrize("says", ["private", "privat", ""])
def test_an_entry_that_keeps_its_newer_text_takes_the_restriction(store, newer, says):  # noqa: F811
    newer.write("old", "a lantern", superseded_by="new", visibility=says)
    report, code = newer.go()
    assert (code, report["kept_new_text"], report["supersede"]) == (0, ["old"], [])
    assert store.shown("lantern", "reader") == {}
    assert store.shown("lantern") == {"old": ["a red lantern"]}, "live, with the newer text"
    assert newer.go()[0]["visibility_update"] == [], "once is enough"


def test_the_restriction_is_there_before_the_pass_writes_anything(store, newer):  # noqa: F811
    newer.write("old", "a lantern", superseded_by="new", visibility="private")
    newer.write("third", "a candle")
    seen = []
    newer.go(before=lambda: seen.append(store.shown("lantern", "reader")))
    assert seen == [{}]


@pytest.mark.parametrize(
    "says, before, after",
    [
        (None, None, None),
        (None, "private", "private"),
        ("cluster", "private", "private"),
        ("public", "cluster", "cluster"),
        ("private", "cluster", "private"),
    ],
)
def test_an_entry_that_keeps_its_newer_text_is_never_opened_by_its_file(
    store, newer, says, before, after  # noqa: F811
):
    store.sql("DELETE FROM entity_visibility")
    if before:
        store.sql(
            "INSERT INTO entity_visibility (entity_id, visibility) "
            "SELECT id, ? FROM entities WHERE name = 'old'",
            before,
        )
    newer.write("old", "a lantern", superseded_by="new", **({"visibility": says} if says else {}))
    assert newer.go()[0]["kept_new_text"] == ["old"]
    assert tag(store, "old") == after


def test_an_entry_whose_replacement_is_gone_is_restricted_all_the_same(store, files):  # noqa: F811
    """The mark cannot be set then, and the entry stays in every search."""
    files.write("old", "a lantern", superseded_by="new", visibility="private")
    files.write("third", "a candle")
    report, code = files.go(after=lambda: store.sql("DELETE FROM entities WHERE name = 'new'"))
    assert (code, report["applied"]["supersede_failures"]) == (4, [["old", "new"]])
    assert set(store.shown("lantern")) == {"old"}
    assert store.shown("lantern", "reader") == {}


@pytest.mark.parametrize("names_it", [True, False])
def test_a_replaced_entry_takes_a_later_restriction(store, files, names_it):  # noqa: F811
    """A search with include_superseded=True asks `can_view` for it."""
    old = store.sql("SELECT id FROM entities WHERE name = 'old'")[0][0]
    marker = {"superseded_by": "new"}
    files.write("old", "a lantern", **marker)
    files.go()
    can_view = semantic_vector_tools._make_can_view(store.path)
    assert can_view(old, "reader")
    files.write("old", "a lantern", visibility="private", **(marker if names_it else {}))
    files.go()
    assert not can_view(old, "reader")
    assert store.shown("lantern") == {}, "still replaced"


def test_a_replaced_entry_is_never_opened(store, files):  # noqa: F811
    files.write("old", "a lantern", superseded_by="new")
    files.go()
    store.sql("DELETE FROM entity_visibility")
    for head in ({"superseded_by": "new"}, {"superseded_by": "new", "visibility": "public"}, {}):
        files.write("old", "a lantern", **head)
        files.go()
        assert tag(store, "old") is None


def test_an_entry_that_a_program_gave_another_type_keeps_the_restriction(
    store, files, monkeypatch  # noqa: F811
):
    """The old text of the file is still in its rows, and the graph tool reads the rows."""
    store.write("old", "a red lantern", kind="fact")
    assert store.rows("old") == ["a lantern", "a red lantern"]
    files.write("old", "a lantern", visibility="private")
    report, _ = files.go()
    assert report["name_conflicts"] == ["old"]
    assert store.shown("lantern", "reader") == {}
    no_vectors(monkeypatch)
    answer = nhop.nhop_graph_retrieve("lantern", db_path=store.path, viewer_agent="reader")
    assert (answer["success"], answer["results"]) == (True, [])
    # Its text and its type are the program's, so the file cannot open it again.
    files.write("old", "a lantern", visibility="public")
    files.go()
    assert tag(store, "old") == "private"


def test_an_entry_that_never_came_from_the_file_is_left_alone(store, files):  # noqa: F811
    store.write("plan", "a green lantern", kind="fact")
    store.sql(
        "INSERT INTO entity_visibility (entity_id, visibility) "
        "SELECT id, 'cluster' FROM entities WHERE name = 'plan'"
    )
    files.write("plan", "a private plan", visibility="private")
    report, _ = files.go()
    assert (report["name_conflicts"], report["visibility_update"]) == (["plan"], [])
    assert store.shown("green", "reader") == {"plan": ["a green lantern"]}


@pytest.mark.parametrize(
    "hide, back, at_once",
    [
        ("tier = 'quarantine'", "tier = 'reference'", []),
        (
            "archived_at = '2026-12-01', tier = 'archive'",
            "archived_at = NULL, tier = 'reference'",
            [["old", "private"]],
        ),
    ],
)
def test_an_entry_in_no_search_has_the_restriction_when_it_is_back(
    store, files, hide, back, at_once  # noqa: F811
):
    store.sql(f"UPDATE entities SET {hide} WHERE name = 'old'")
    files.write("old", "a lantern", visibility="private")
    assert files.go()[0]["visibility_update"] == at_once
    assert store.shown("lantern") == {}
    store.sql(f"UPDATE entities SET {back} WHERE name = 'old'")
    files.go()
    assert set(store.shown("lantern")) == {"old"}
    assert store.shown("lantern", "reader") == {}


ARCHIVED = ["tier = 'archive'", "archived_at = '2026-12-01', tier = 'archive'"]


@pytest.mark.parametrize("hide", ARCHIVED)
def test_an_archived_entry_is_restricted_before_anybody_can_see_it(
    store, files, tools, monkeypatch, hide  # noqa: F811
):
    """The graph tools show tier 'archive' without archived_at, and a new text of a program
    brings either one back at once, not with the next pass."""
    no_vectors(monkeypatch)
    store.sql(f"UPDATE entities SET {hide} WHERE name = 'old'")
    files.write("old", "a lantern", visibility="private")
    report, _ = files.go()
    assert (report["stale_archived"], report["update"]) == (["old"], [])
    for tool in GRAPH_TOOLS:
        assert shown(tools(tool, "lantern", "reader")) == {}
    store.write("old", "a red lantern", kind=CURATED)
    assert set(store.shown("lantern")) == {"old"}, "it is back"
    assert store.shown("lantern", "reader") == {}


@pytest.mark.parametrize("hide", ARCHIVED)
def test_an_archived_entry_is_never_opened(store, files, hide):  # noqa: F811
    store.sql(f"UPDATE entities SET {hide} WHERE name = 'old'")
    store.sql("DELETE FROM entity_visibility")
    for head in ({}, {"visibility": "public"}):
        files.write("old", "a lantern", **head)
        assert files.go()[0]["stale_archived"] == ["old"]
        assert tag(store, "old") is None


# ---- the trust lock -------------------------------------------------------------------


def change_it(change):
    """Change the entry `rule` by one of the two ways that know no origin."""
    if change == "revert":
        return revert("rule", 1).get("error")
    try:
        api_memory.update_entity("rule", ["third"])
    except ValueError as exc:
        return str(exc)


@pytest.fixture
def rule(store):  # noqa: F811
    def write(kind, rank):
        for text in ("first", "second"):
            store.write("rule", text, kind=kind)
        store.sql("UPDATE entities SET trust_rank = ? WHERE name = 'rule'", rank)

    return write


@pytest.mark.parametrize("change", ["revert", "update"])
@pytest.mark.parametrize("kind", [CURATED, "auto_memory", "user_profile"])
def test_the_type_of_an_entry_lends_its_rank_to_nobody(
    store, rule, monkeypatch, kind, change  # noqa: F811
):
    rule(kind, write_gate.resolve_trust_rank(None, kind))
    assert store.sql("SELECT trust_rank FROM entities") == [(write_gate.TRUST_USER,)]
    monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", "1")
    assert "incoming rank tool(2) < existing rank user(3)" in (change_it(change) or "not refused")
    assert store.shown("rule") == {"rule": ["second"]}
    assert len(store.versions("rule")) == 2
    assert store.db.get_memory_status()["write_path"]["trust_lock"]["blocks"] == 1


@pytest.mark.parametrize("change", ["revert", "update"])
@pytest.mark.parametrize(
    "lock, kind, rank",
    [
        ("1", "note", write_gate.TRUST_TOOL),
        ("1", "reasoning_lesson/x", write_gate.TRUST_ASSISTANT),
        ("1", "reasoning_lesson/x", write_gate.TRUST_TOOL),  # from before the column
        ("0", CURATED, write_gate.TRUST_USER),
        (None, CURATED, write_gate.TRUST_USER),
    ],
)
def test_the_trust_lock_stops_nothing_else(
    store, rule, monkeypatch, lock, kind, rank, change  # noqa: F811
):
    rule(kind, rank)
    if lock is not None:
        monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", lock)
    assert change_it(change) is None
    texts = {"revert": ["first"], "update": ["second", "third"]}[change]
    assert store.shown("rule") == {"rule": texts}
    assert store.sql("SELECT trust_rank FROM entities") == [(rank,)]


@pytest.mark.parametrize(
    "kind, target, why",
    [
        ("reasoning_lesson/x", "note", "incoming rank assistant(1) < existing rank tool(2)"),
        ("note", CURATED, "incoming rank tool(2) < existing rank user(3)"),
        (CURATED, CURATED, "the user's own entry"),  # claims the rank of the user
    ],
)
def test_a_new_fact_replaces_nothing_of_a_higher_rank(
    store, store_fact, monkeypatch, kind, target, why  # noqa: F811
):
    """Here the rank is that of the type of the new fact, and this is right: a guard only."""
    old = store.write("old", "the port is ninety", kind=target)
    monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", "1")
    conflict = {"id": str(old), "name": "old"}
    answer = store_fact(
        "new", "the port is eighty", "CONFLICT_RESOLVED", conflict, entity_type=kind
    )
    assert (answer["action"], answer["superseded"]) == ("CONFLICT_UNRESOLVED", None)
    assert why in answer["reason"]
    assert set(store.shown("port")) == {"old", "new"}


# ---- one moment for the visibility and the contents -----------------------------------

GRAPH_TOOLS = ["omnimem_nhop_retrieve", "omnimem_hybrid_graph_search"]


class Meddler(Opened):
    """Does `act` after the statement number `fail_at` of the code under test."""

    def __init__(self, act=lambda: None):
        super().__init__()
        self.act = act

    def ran(self):
        self.count += 1
        if self.count == self.fail_at:
            self.act()


class Lanterns:
    """Two linked entries, `first` and `second`. Another program can hide `first`."""

    def __init__(self, store):  # noqa: F811
        self.store, self.connect = store, sqlite3.connect
        self.ids = [store.write(name, f"a lantern, {name}") for name in ("first", "second")]
        store.db.search_nodes("lantern", 1, "reader")  # makes the visibility tables
        for entity_id in self.ids:
            store.sql(
                "INSERT INTO entity_visibility (entity_id, visibility) VALUES (?, 'cluster')",
                entity_id,
            )
        link(store, *self.ids)

    def sql(self, *statements):
        """Write at once, or fail: nobody may hold this writer up."""
        conn = self.connect(self.store.path, timeout=0)
        try:
            answers = [conn.execute(statement).fetchall() for statement in statements]
            conn.commit()
            return answers
        finally:
            conn.close()

    def set(self, visibility, archived_at, text):
        self.sql(
            f"UPDATE entity_visibility SET visibility = '{visibility}' WHERE entity_id = {self.ids[0]}",
            f"UPDATE entities SET archived_at = {archived_at} WHERE id = {self.ids[0]}",
            f"UPDATE observations SET content = '{text}' WHERE entity_id = {self.ids[0]}",
        )

    def hide(self, viewer):
        """In the one way that counts for this viewer, and with a new text."""
        text = "a lantern, now with a secret"
        if viewer:
            self.set("private", "NULL", text)
        else:
            self.set("cluster", "'2026-12-31'", text)

    def show(self):
        self.set("cluster", "NULL", "a lantern, first")

    def snapshot_is_open(self):
        """Does somebody still read an older state? Then the WAL file cannot start over."""
        self.sql(f"UPDATE entities SET access_count = access_count + 1 WHERE id = {self.ids[1]}")
        return self.sql("PRAGMA wal_checkpoint(TRUNCATE)")[0][0][0] == 1


@pytest.fixture
def lanterns(store):  # noqa: F811
    assert store.sql("PRAGMA journal_mode") == [("wal",)]
    return Lanterns(store)


def seeds_from(monkeypatch, lanterns, seeds):
    if seeds == "vector":
        all_vectors(monkeypatch, lanterns.ids)
    else:
        no_vectors(monkeypatch)


def shown(answer):
    return {hit["name"]: hit["observations"] for hit in answer["results"]}


@pytest.mark.parametrize("tool", GRAPH_TOOLS)
@pytest.mark.parametrize("seeds", ["text", "vector"])
@pytest.mark.parametrize("viewer", [None, "reader"])
def test_an_entry_that_is_hidden_at_any_moment_shows_no_later_text(
    lanterns, tools, monkeypatch, viewer, seeds, tool  # noqa: F811
):
    """Another program hides the entry after statement 1, then after statement 2, and so on."""
    seeds_from(monkeypatch, lanterns, seeds)
    connect, old = sqlite3.connect, {"first": ["a lantern, first"], "second": ["a lantern, second"]}
    assert shown(tools(tool, "lantern", viewer)) == old
    leaks, at = {}, 0
    while True:
        at += 1
        lanterns.show()
        meddler = Meddler(lambda: lanterns.hide(viewer))
        monkeypatch.setattr(sqlite3, "connect", failing_connect(connect, at, meddler))
        try:
            answer = tools(tool, "lantern", viewer)
        finally:
            monkeypatch.setattr(sqlite3, "connect", connect)
        found = shown(answer)
        if found not in (old, {"second": old["second"]}):
            leaks[at] = found
        # Only what comes after the last read is too late for the merged result.
        if at < meddler.count and "first" in found and viewer is None and "hybrid" in tool:
            leaks[at] = "hidden before the last look, and shown"
        assert not any(conn.is_open for conn in meddler)
        if at > meddler.count:
            break
    assert at > 5, "the tool ran too few statements to prove anything"
    assert leaks == {}, "the number is the statement after which the entry was hidden"


@pytest.mark.parametrize("tool", GRAPH_TOOLS)
@pytest.mark.parametrize("viewer", [None, "reader"])
def test_the_text_of_a_hidden_moment_is_shown_by_neither_half(
    lanterns, tools, monkeypatch, viewer, tool  # noqa: F811
):
    """Hidden after statement n and open again after statement n + 1. The last look of the
    hybrid search finds the entry open, so each half has to read in one moment by itself."""
    no_vectors(monkeypatch)
    if "hybrid" in tool:  # the text of the graph half would cover that of the other one
        no_graph = {"success": False, "error": "switched off"}
        monkeypatch.setattr(nhop, "nhop_graph_retrieve", lambda **_kwargs: no_graph)
    connect, leaks, at = sqlite3.connect, {}, 0

    class Moment(Meddler):
        def ran(self):
            super().ran()
            if self.count == self.fail_at + 1:
                lanterns.show()

    while True:
        at += 1
        lanterns.show()
        moment = Moment(lambda: lanterns.hide(viewer))
        monkeypatch.setattr(sqlite3, "connect", failing_connect(connect, at, moment))
        try:
            found = shown(tools(tool, "lantern", viewer))
        finally:
            monkeypatch.setattr(sqlite3, "connect", connect)
        if any("secret" in text for texts in found.values() for text in texts):
            leaks[at] = found
        if at > moment.count:
            break
    assert at > (2 if "hybrid" in tool else 5), "too few statements to prove anything"
    assert leaks == {}, "the number is the statement after which the entry was hidden"


@pytest.mark.parametrize("viewer", [None, "reader"])
@pytest.mark.parametrize("query", ["lantern", "of it"])  # short words: no text half
def test_an_entry_that_is_hidden_after_the_graph_half_is_not_in_the_merged_result(
    lanterns, tools, monkeypatch, query, viewer  # noqa: F811
):
    all_vectors(monkeypatch, lanterns.ids)
    graph_half = nhop.nhop_graph_retrieve

    def then_hide(**kwargs):
        answer = graph_half(**kwargs)
        assert "first" in shown(answer)
        lanterns.hide(viewer)
        return answer

    monkeypatch.setattr(nhop, "nhop_graph_retrieve", then_hide)
    answer = tools("omnimem_hybrid_graph_search", query, viewer, limit=1)
    assert shown(answer) == {"second": ["a lantern, second"]}, "and it takes no place"
    assert answer["total_candidates"] == 1


@pytest.mark.parametrize("tool", GRAPH_TOOLS)
def test_no_snapshot_is_held_while_the_model_is_asked(
    lanterns, tools, monkeypatch, tool  # noqa: F811
):
    """The model can take seconds. What is hidden meanwhile is not shown."""
    all_vectors(monkeypatch, lanterns.ids)
    held = []

    def slow_model(_text):
        lanterns.hide("reader")
        held.append(lanterns.snapshot_is_open())
        return [0.0]

    monkeypatch.setattr(nhop, "_ollama_embed", slow_model)
    assert set(shown(tools(tool, "lantern", "reader"))) == {"second"}
    assert held == [False]


@pytest.mark.parametrize("tool", GRAPH_TOOLS)
def test_the_index_is_asked_with_the_vector_of_the_query(
    lanterns, tools, monkeypatch, tool  # noqa: F811
):
    """Anything else is an error of the index only, and the tool goes on with the words alone."""
    all_vectors(monkeypatch, lanterns.ids)
    monkeypatch.setattr(nhop, "_ollama_embed", {"lantern": [0.25, 0.5]}.get)
    find, asked = nhop.QdrantClient.query_points, []

    def query_points(self, **kwargs):
        asked.append(kwargs["query"])
        return find(self, **kwargs)

    monkeypatch.setattr(nhop.QdrantClient, "query_points", query_points)
    tools(tool, "lantern", None)
    assert asked == [[0.25, 0.5]]


@pytest.mark.parametrize("tool", GRAPH_TOOLS)
@pytest.mark.parametrize("seeds", ["text", "vector"])
def test_the_snapshot_ends_whichever_statement_fails(
    lanterns, tools, monkeypatch, seeds, tool  # noqa: F811
):
    seeds_from(monkeypatch, lanterns, seeds)
    monkeypatch.setattr(nhop.logger, "disabled", True)
    connect, kept, at = sqlite3.connect, {}, 0
    while True:
        at += 1
        opened, error = Opened(), None
        monkeypatch.setattr(sqlite3, "connect", failing_connect(connect, at, opened))
        try:
            tools(tool, "lantern", "reader")
        except (sqlite3.OperationalError, AssertionError) as exc:
            error = exc  # its traceback keeps the frames and their cursors alive
        finally:
            monkeypatch.setattr(sqlite3, "connect", connect)
        if lanterns.snapshot_is_open():
            kept[at] = "snapshot kept"
        elif any(conn.is_open for conn in opened):
            kept[at] = "connection left open"
        if opened.count < at:
            assert error is None
            break  # every statement has failed once
    assert at > 5, "the tool ran too few statements to prove anything"
    assert kept == {}, "the number is the statement that failed"
