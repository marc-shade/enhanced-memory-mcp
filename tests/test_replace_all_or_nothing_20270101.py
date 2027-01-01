"""The reconcile job replaces the text of an entry completely or not at all. Repaired 2027-01-01.

- The job deleted the observations of an entry and committed that before it asked the service to
  write the new ones. When the write failed, the entry had none until a later pass could write.
- The plan can be old when its write comes. An archived or replaced entry that got a newer text in
  between then had the text of the unchanged file again.
- After a write that failed, the job still widened the visibility and still revived the entry.

Run: python -m pytest -q tests/test_replace_all_or_nothing_20270101.py

Gaps / not covered: the job calls the tool `create_entities` as a function, without MCP between
them. The service runs in a thread of this process, behind its real socket. "An older service" is
this one when it overlooks the new key. No model and no vector index answers here.
"""

import asyncio
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import contextual_llm
import memory_db_service
import pytest
import server
import vector_write_indexer
import write_gate
from memory_client import MemoryClient
from test_lock_revert_visibility_20261227 import store  # noqa: F401  (fixture)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import reconcile_file_memories as reconcile  # noqa: E402

CURATED = "auto_memory/feedback"
SECRET = "the new key is ghp_" + "a1B2" * 9


class Model:
    """The model that writes the context line. The line quotes the texts."""

    async def generate_prefix(self, entity_name, entity_type, observations):
        return f"[Context: {' and '.join(observations)[:60]}]", 0, 0

    def get_stats(self):
        return {}


class Service:
    """The memory service behind its socket, in a thread."""

    def __init__(self, path):
        self.folder = Path(tempfile.mkdtemp(prefix="em-", dir="/tmp"))
        self.socket = str(self.folder / "db.sock")
        self.service = memory_db_service.MemoryDBServer(self.socket, path)
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        assert self.ready.wait(20)

    def run(self):
        async def serve():
            serving = asyncio.ensure_future(self.service.start())
            while not Path(self.socket).exists() and not serving.done():
                await asyncio.sleep(0.01)
            self.ready.set()
            await asyncio.gather(serving, return_exceptions=True)

        self.loop.run_until_complete(serve())
        self.loop.close()

    def stop(self):
        asyncio.run_coroutine_threadsafe(self.service.stop(), self.loop).result(20)
        self.thread.join(20)
        shutil.rmtree(self.folder)

    def cut(self, stored):
        """A socket whose connection ends in the middle: of the request, or after the write."""
        path = str(self.folder / "cut.sock")
        listening = socket.socket(socket.AF_UNIX)
        listening.bind(path)
        listening.listen(1)

        def once():
            caller, _ = listening.accept()
            with caller, listening:
                if not stored:
                    caller.recv(10)
                    return
                request = b"".join(iter(lambda: caller.recv(65536), b""))
                with socket.socket(socket.AF_UNIX) as service:
                    service.connect(self.socket)
                    service.sendall(request)
                    service.shutdown(socket.SHUT_WR)
                    b"".join(iter(lambda: service.recv(65536), b""))

        threading.Thread(target=once, daemon=True).start()
        return path


@pytest.fixture
def service(store, monkeypatch):  # noqa: F811
    made = Service(store.path)
    monkeypatch.setattr(server, "memory_client", MemoryClient(made.socket))
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", Model)
    monkeypatch.setattr(vector_write_indexer, "index_entities", lambda ids: {"indexed": len(ids)})
    yield made
    made.stop()


class Files:
    """A folder of memory files, and the real job for it."""

    def __init__(self, store, folder):  # noqa: F811
        self.store, self.root, self.state = store, folder / "files", folder / "state"
        self.root.mkdir()

    def write(self, name, *texts, **head):
        lines = "".join(f"{key}: {value}\n" for key, value in head.items())
        text = "\n\n".join(texts)
        (self.root / f"{name}.md").write_text(
            f"---\nname: {name}\ntype: feedback\n{lines}---\n\n{text}\n"
        )

    def go(self, before=lambda: None, after=lambda answer: None, **how):
        """One pass. `before` runs when its plan is made and its write comes."""

        class Writer:
            async def create_entities(_self, entities):
                before()
                answer = await server.create_entities.fn(entities)
                after(answer)
                return answer

        return reconcile.run(
            self.root, self.store.path, apply=True, state_dir=self.state, writer=Writer(), **how
        )

    def entry(self, name):
        """All that the store has for an entry, in every table that the job or a write changes."""
        found = {
            table: self.store.sql(
                f"SELECT * FROM {table} WHERE entity_id = "
                "(SELECT id FROM entities WHERE name = ?) ORDER BY 1",
                name,
            )
            for table in ("observations", "memory_versions", "entity_visibility", "entity_origin")
        }
        found["entity"] = self.store.sql("SELECT * FROM entities WHERE name = ?", name)
        found["scope"] = self.store.sql("SELECT * FROM memory_scope WHERE entity_name = ?", name)
        return found

    def texts(self, name):
        return [text for text in self.store.rows(name) if not text.startswith("[Context:")]


HIDE = {
    "live": None,
    "archived": "archived_at = '2026-12-01 10:00:00', tier = 'archive'",
    "replaced": "superseded_by = (SELECT id FROM entities WHERE name = 'newer')",
}


def hide(store, state):  # noqa: F811
    if HIDE[state]:
        store.sql(f"UPDATE entities SET {HIDE[state]} WHERE name = 'e'")


@pytest.fixture
def files(store, service, tmp_path):  # noqa: F811
    """`e` came from a file and has a context line; `newer` came from another one."""
    made = Files(store, tmp_path)
    made.write("e", "first", "second", visibility="private")
    made.write("newer", "another entry")
    assert made.go()[1] == 0
    assert store.rows("e") == ["first", "second", "[Context: first and second]"]
    return made


# ---- all or nothing -------------------------------------------------------------------


WHY = {
    "away": "cannot connect",
    "cut": "create_entities",  # "failed during ..." or "closed without a response to ..."
    "secret": "blocked by secret_scrubber",
    "lock": "SourceTrustError",
    "full disk": "database or disk is full",
    "last row": "refused",
}


@pytest.fixture
def broken(store, service, monkeypatch):  # noqa: F811
    """Ways for a write to fail. A test calls one when the write comes."""

    def small_disk():
        connect = memory_db_service.connect_db

        def small(path, **how):
            conn = connect(path, **how)
            (pages,) = conn.execute("PRAGMA page_count").fetchone()
            conn.execute(f"PRAGMA max_page_count = {pages}")
            return conn

        monkeypatch.setattr(memory_db_service, "connect_db", small)

    def call(path):
        monkeypatch.setattr(server.memory_client, "socket_path", path)

    refuse = (
        "CREATE TRIGGER refuse BEFORE INSERT ON observations WHEN NEW.content LIKE 'the last%' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    return {
        "away": lambda: call(str(service.folder / "none")),
        "cut": lambda: call(service.cut(stored=False)),
        "secret": lambda: monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "block"),
        "lock": lambda: monkeypatch.setenv("ENHANCED_MEMORY_TRUST_LOCK", "1"),
        "full disk": small_disk,
        "last row": lambda: store.sql(refuse),
    }


@pytest.mark.parametrize("failure", WHY)
@pytest.mark.parametrize("state", ["live", "archived", "replaced", "revived"])
def test_a_write_that_fails_leaves_the_entry_as_it_was(store, files, broken, state, failure):  # noqa: F811
    revive = state == "revived"
    long = "".join(f"{number * 7919 % 99991:x}" for number in range(60000))
    new = ["a new text", SECRET if failure == "secret" else long, "the last text"]
    if revive:  # the entry had the text of its file, and a program wrote another one since
        files.write("e", *new, visibility="private")
        assert files.go()[1] == 0
        store.write("e", "a text of a program", kind=CURATED)
    hide(store, "archived" if revive else state)
    files.write("e", *new, visibility="public")
    if failure == "lock":  # no rank is above that of a memory file, except one that is none
        store.sql("UPDATE entities SET trust_rank = 9 WHERE name = 'e'")
    if failure == "full disk":
        store.sql("VACUUM")  # no free page inside the file
    before, answers = files.entry("e"), []

    report, code = files.go(
        before=broken[failure], after=lambda answer: answers.append(str(answer)), revive=revive
    )

    assert WHY[failure] in answers[0]
    assert report["stale_archived" if revive else "update"] == ["e"]
    assert code == 4 and report["applied"]["write_failures"][0]["names"] == ["e"]
    assert files.entry("e") == before
    assert (report["applied"]["written"], report["applied"]["revived"]) == (0, 0)
    assert store.lock_is_free()


@pytest.mark.parametrize("state", ["live", "archived", "replaced", "revived"])
def test_a_write_that_works_replaces_the_whole_text(store, files, state):  # noqa: F811
    revive = state == "revived"
    if revive:
        store.write("e", "a text of a program", kind=CURATED)
    else:
        files.write("e", "third", "first", visibility="public")
    hide(store, "archived" if revive else state)
    report, code = files.go(revive=revive)
    texts = ["first", "second"] if revive else ["third", "first"]
    assert (code, report["applied"]["written"]) == (0, 1)
    assert store.rows("e") == [*texts, f"[Context: {' and '.join(texts)}]"]
    assert store.shown("first")["e"] == texts
    assert "replaced_after_write" not in report["applied"]
    again, code = files.go()
    assert (code, again["update"], again["counts"]["unchanged"]) == (0, [], 2)


def test_only_an_entry_that_was_shown_again_counts_as_revived(store, files):  # noqa: F811
    assert files.go(revive=True)[0]["applied"]["revived"] == 0
    hide(store, "archived")
    assert files.go(revive=True)[0]["applied"]["revived"] == 1


def test_more_files_than_one_call_takes_are_all_replaced(store, files):  # noqa: F811
    names = [f"n{number}" for number in range(2 * reconcile.BATCH + 1)]
    for text in ("the old text", "the new text"):
        for name in names:
            files.write(name, text)
        report, code = files.go()
        assert (code, report["applied"]["written"]) == (0, len(names))
        assert {tuple(files.texts(name)) for name in names} == {(text,)}


def test_a_write_whose_answer_is_lost_is_there_as_a_whole(store, files, service, monkeypatch):  # noqa: F811
    files.write("e", "third", "fourth", visibility="public")
    tag = "SELECT visibility FROM entity_visibility ORDER BY entity_id"
    with monkeypatch.context() as patch:
        patch.setattr(server.memory_client, "socket_path", service.cut(stored=True))
        report, code = files.go()
    assert (code, report["applied"]["write_failures"][0]["names"]) == (4, ["e"])
    assert store.rows("e") == ["third", "fourth"]
    assert store.sql(tag) == [("private",), ("cluster",)], "nobody confirmed the text"
    report, code = files.go()
    assert (code, report["update"]) == (0, [])
    assert store.shown("third") == {"e": ["third", "fourth"]}
    assert store.sql(tag) == [("public",), ("cluster",)]


def test_an_entry_that_fails_costs_the_others_of_the_call_nothing(store, files, broken):  # noqa: F811
    files.write("e", "a new text", "the last text")
    files.write("newer", "another new text")
    before = files.entry("e")
    report, code = files.go(before=broken["last row"])
    assert (code, report["applied"]["written"]) == (4, 1)
    assert files.entry("e") == before
    assert files.texts("newer") == ["another new text"]


# ---- a plan that is old when its write comes ------------------------------------------


@pytest.fixture
def overtaken(store, files):  # noqa: F811
    """The file has a new text F. Another writer stores F and then G, and hides the entry."""

    def make(state, then):
        hide(store, state)
        files.write("e", "text F", visibility="public")

        def meanwhile():
            for text in ("text F", "newer text G"):
                store.write("e", text, kind=CURATED)
            hide(store, then)

        return meanwhile

    return make


@pytest.mark.parametrize("state", HIDE)
@pytest.mark.parametrize("then", ["archived", "replaced"])
def test_a_hidden_entry_keeps_the_text_that_overtook_the_plan(store, files, overtaken, state, then):  # noqa: F811
    seen = []
    meanwhile = overtaken(state, then)
    report, code = files.go(before=lambda: (meanwhile(), seen.append(files.entry("e"))))
    assert (code, report["update"], report["applied"]["written"]) == (0, ["e"], 0)
    (kept,) = report["applied"]["kept_at_write"]
    assert kept["name"] == "e" and "had this text before" in kept["reason"]
    assert seen == [files.entry("e")], "neither its text nor its visibility changed"
    assert reconcile._changed(report), "the log of the job has to name it"
    again, code = files.go()
    assert (code, again["update"]) == (0, []), "the next plan knows"
    assert "kept_at_write" not in again["applied"]


@pytest.mark.parametrize("state", HIDE)
def test_the_file_wins_over_a_live_entry(store, files, overtaken, state):  # noqa: F811
    """As it would in the next pass, whose plan compares the file with the live entry."""
    report, code = files.go(before=overtaken(state, "live"))
    assert (code, report["applied"]["written"]) == (0, 1)
    assert files.texts("e") == ["text F"]
    assert store.shown("text") == {"e": ["text F"]}
    assert "kept_at_write" not in report["applied"]


def test_an_entry_that_appeared_since_the_plan_is_checked_too(store, files):  # noqa: F811
    files.write("third", "text F")

    def meanwhile():
        for text in ("text F", "newer text G"):
            store.write("third", text, kind=CURATED)
        store.sql("UPDATE entities SET archived_at = '2026-12-01' WHERE name = 'third'")

    report, code = files.go(before=meanwhile)
    assert (code, report["add"], report["applied"]["written"]) == (0, ["third"], 0)
    assert store.rows("third") == ["text F", "newer text G"]


@pytest.mark.parametrize("revive", [False, True])
def test_an_entry_that_went_into_quarantine_stays_there(store, files, revive):  # noqa: F811
    hide(store, "archived")
    if not revive:
        files.write("e", "third")
    quarantine = "UPDATE entities SET tier = 'quarantine' WHERE name = 'e'"
    report, _ = files.go(before=lambda: store.sql(quarantine), revive=revive)
    assert report["applied"]["revived"] == 0
    assert files.texts("e") == ["first", "second"]
    assert store.sql("SELECT tier FROM entities WHERE name = 'e'") == [("quarantine",)]


def test_the_service_decides_with_the_lock_held(store, files, monkeypatch):  # noqa: F811
    hide(store, "archived")
    files.write("e", "third")
    decide, free = write_gate.comes_back, []

    def watched(*args):
        free.append(store.lock_is_free())
        return decide(*args)

    monkeypatch.setattr(write_gate, "comes_back", watched)
    assert files.go()[0]["applied"]["written"] == 1
    assert free == [True, True, False], "the plan, the job before the write, the service"


# ---- one of the two programs is older -------------------------------------------------


@pytest.fixture
def old_service(monkeypatch):
    create = memory_db_service.MemoryDatabase.create_entities

    def without(self, entities, origin=None):
        plain = [{k: v for k, v in e.items() if k != "replace_observations"} for e in entities]
        return create(self, plain, origin)

    monkeypatch.setattr(memory_db_service.MemoryDatabase, "create_entities", without)


@pytest.mark.parametrize("policy", ["report", "skip"])
@pytest.mark.parametrize("state", ["live", "archived", "replaced"])
def test_with_an_older_service_the_job_replaces_after_the_write(
    store, files, old_service, monkeypatch, state, policy  # noqa: F811
):
    monkeypatch.setenv("ENHANCED_MEMORY_NEAR_DUP_POLICY", policy)
    long = "the lamp of the harbor is lit at six and the keeper writes that into the book"
    files.write("e", "first", long)
    assert files.go()[1] == 0
    hide(store, state)
    new = [long + "s", "first", "third"]  # a similar text, a former one, a new one
    files.write("e", *new)
    report, code = files.go()
    assert (code, report["applied"]["written"]) == (0, 1)
    assert report["applied"]["replaced_after_write"] == ["e"]
    assert reconcile._changed(report)
    assert files.texts("e") == new, "in the order of the file, as the next pass compares it"
    assert len(store.rows("e")) == 4 and store.rows("e")[3].startswith(f"[Context: {long[:40]}")
    assert store.shown("third") == {"e": new}
    again, code = files.go()
    assert (code, again["update"], "replaced_after_write" in again["applied"]) == (0, [], False)
    # It raises when the index of the words does not follow the rows that moved.
    store.sql("INSERT INTO observations_fts (observations_fts, rank) VALUES ('integrity-check', 1)")


def test_with_an_older_service_a_failure_still_costs_nothing(store, files, old_service, broken):  # noqa: F811
    files.write("e", "a new text", "the last text")
    before = files.entry("e")
    report, code = files.go(before=broken["last row"])
    assert code == 4 and files.entry("e") == before


def test_former_rows_that_cannot_go_are_told_and_go_later(store, files, old_service):  # noqa: F811
    files.write("e", "third", visibility="public")
    store.sql(
        "CREATE TRIGGER refuse BEFORE DELETE ON observations "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    report, code = files.go()
    assert (code, report["applied"]["written"]) == (4, 0)
    assert "former observations still there" in report["applied"]["write_failures"][0]["error"]
    assert files.texts("e") == ["first", "second", "third"]
    assert report["applied"]["visibility_updated"] == 0
    store.sql("DROP TRIGGER refuse")
    assert files.go()[1] == 0
    assert files.texts("e") == ["third"]


def test_when_one_former_row_cannot_go_all_of_them_stay(store, files, old_service):  # noqa: F811
    files.write("e", "third")
    store.sql(
        "CREATE TRIGGER refuse BEFORE DELETE ON observations WHEN OLD.content = 'second' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    assert files.go()[1] == 4
    assert files.texts("e") == ["first", "second", "third"]


def test_with_an_older_service_the_job_looks_just_before_the_write(
    store, files, overtaken, old_service, monkeypatch  # noqa: F811
):
    meanwhile = overtaken("archived", "archived")
    connect = reconcile.rw_connect
    monkeypatch.setattr(reconcile, "rw_connect", lambda path: (meanwhile(), connect(path))[1])
    report, code = files.go()
    assert (code, report["update"], report["applied"]["written"]) == (0, ["e"], 0)
    assert [kept["name"] for kept in report["applied"]["kept_at_write"]] == ["e"]
    assert store.rows("e")[-1] == "newer text G"


def old_job(store, *texts):  # noqa: F811
    """It deletes the rows, commits that, and asks for a write without the key."""
    store.sql("DELETE FROM observations WHERE entity_id = (SELECT id FROM entities WHERE name = 'e')")
    entity = {"name": "e", "entityType": CURATED, "observations": list(texts)}
    return asyncio.run(server.create_entities.fn([entity]))


def test_an_older_job_writes_through_the_new_service_as_before(store, files):  # noqa: F811
    hide(store, "archived")
    answer = old_job(store, "third")
    assert [set(entry) & {"id", "replaced"} for entry in answer["results"]] == [{"id"}]
    assert files.texts("e") == ["third"]
    assert store.shown("third") == {"e": ["third"]}


def test_what_a_failed_older_job_left_gets_its_rows_back(store, files, monkeypatch):  # noqa: F811
    with monkeypatch.context() as patch:
        patch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "block")
        answer = old_job(store, SECRET)
    assert (answer["status"], answer["failed"]) == ("failed", 1)
    assert store.rows("e") == []
    assert store.shown("e")["e"] == ["first", "second"], "the payload has the text"
    report, code = files.go()
    assert (code, report["update"], files.texts("e")) == (0, ["e"], ["first", "second"])


# ---- the rest stays as it was ---------------------------------------------------------


def test_a_pass_without_a_change_answers_as_before(files):
    report, code = files.go()
    assert code == 0 and report["applied"] == {
        "written": 0,
        "retired": 0,
        "revived": 0,
        "visibility_updated": 0,
        "write_failures": [],
        "superseded": 0,
        "supersede_failures": [],
        "verify_missing_after_add": [],
    }
    assert not reconcile._changed(report)


def test_a_write_without_the_key_adds_as_before(store):  # noqa: F811
    store.write("e", "first")
    store.write("e", "second")
    assert store.rows("e") == ["first", "second"]


def test_the_restriction_still_comes_before_the_write_and_the_opening_after_it(store, files):  # noqa: F811
    seen = []

    def look():
        seen.append(
            store.sql(
                "SELECT e.name, v.visibility FROM entity_visibility v "
                "JOIN entities e ON e.id = v.entity_id ORDER BY e.name"
            )
        )

    files.write("e", "third", visibility="public")
    files.write("newer", "a private text", visibility="private")
    assert files.go(before=look)[1] == 0
    look()
    assert seen == [
        [("e", "private"), ("newer", "private")],
        [("e", "public"), ("newer", "private")],
    ]


@pytest.mark.parametrize("value", [True, "yes", ""])
def test_an_unknown_wish_is_refused_and_changes_nothing(store, value):  # noqa: F811
    store.write("e", "first")
    entity = {"name": "e", "entityType": "note", "observations": ["x"], "replace_observations": value}
    answer = store.db.create_entities([entity])
    assert (answer["success"], answer["failed"], store.rows("e")) == (False, 1, ["first"])


def test_the_answer_names_what_was_kept_also_beside_a_failure(store, service, monkeypatch):  # noqa: F811
    for text in ("text F", "newer text G"):
        store.write("e", text, kind=CURATED)
    hide(store, "archived")
    entity = {"name": "e", "entityType": CURATED, "observations": ["text F"]}
    entity.update(replace_observations="if_new", replace_ticket="of the job")
    reconcile.rw_connect(store.path).close()
    store.sql("INSERT INTO file_job_tickets (ticket) VALUES ('of the job')")
    write, spawn, enriched = server.create_entities.fn, server._spawn_post_write, []

    def watched(entities, ids):
        enriched.append(entities)
        return spawn(entities, ids)

    monkeypatch.setattr(server, "_spawn_post_write", watched)
    alone = asyncio.run(write([entity]))
    beside = asyncio.run(write([entity, {"name": "x", "observations": {"a": "dict"}}]))
    assert alone["results"] == [] and [kept["name"] for kept in alone["kept"]] == ["e"]
    assert enriched == [[]], "no context line for a text that was not stored"
    assert beside["status"] == "failed" and [kept["name"] for kept in beside["kept"]] == ["e"]


def test_sqlite_can_move_a_row_to_the_end():
    """`_take_former_rows` gives a row a new id; the next insert must not meet it."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, x)")
    conn.executemany("INSERT INTO t (x) VALUES (?)", [("a",), ("b",)])
    conn.execute("UPDATE t SET id = (SELECT MAX(id) + 1 FROM t) WHERE x = 'a'")
    conn.execute("INSERT INTO t (x) VALUES ('c')")
    assert conn.execute("SELECT x FROM t ORDER BY id").fetchall() == [("b",), ("a",), ("c",)]
    conn.close()


def test_the_job_finds_the_code_of_the_service_when_it_runs_alone(store, tmp_path):  # noqa: F811
    """As a program it has only its own folder on the path, and it starts in any folder."""
    files = Files(store, tmp_path)
    files.write("e", "first")
    store.write("e", "first", kind=CURATED)
    hide(store, "archived")
    way = {"cwd": tmp_path, "env": {**os.environ, "PYTHONPATH": ""}, "timeout": 60}
    places = ["--root", files.root, "--db", store.path, "--state-dir", files.state]
    answer = subprocess.check_output([sys.executable, reconcile.__file__, *places], **way)
    assert json.loads(answer)["stale_archived"] == ["e"]
    cleaned = (
        "import sys; sys.path.insert(0, sys.argv[1]); import reconcile_file_memories as job; "
        "print(job._as_stored(job.Desired('e', 'note', ['first', ''], 'e.md', 'global', '')))"
    )
    folder = str(Path(reconcile.__file__).parent)
    answer = subprocess.check_output([sys.executable, "-c", cleaned, folder], **way, text=True)
    assert answer.strip() == "['first']"
