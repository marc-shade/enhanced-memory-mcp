"""Stored texts that a later step took away or contradicted. Repaired 2027-01-01.

- A second revert deleted a text that is older than the history, when a revert to a snapshot of
  commit() came first: the copy of the snapshot counted as a write that had brought the text.
- The reconcile job gave an archived or replaced entry the old text of its unchanged file again,
  over a newer text that a program had written.
- The enrichment added its "[Context: ...]" line although the text that it describes had been
  taken away while the model worked.
- The answer to a write said that a similar text was stored although the entry had failed.

Gaps / not covered: the daemon runs in this process, without its socket. No model and no Qdrant
answers here. The reconcile job calls the daemon without the server between them.
"""

import contextual_llm
import pytest
import server
import simhash_dedup
import vector_write_indexer
from api import memory as api_memory
from api import versioning
from test_lock_revert_visibility_20261227 import (  # noqa: F401  (fixture)
    Prefix,
    finish,
    revert,
    store,
)
from test_reconcile_file_memories import go, write_mem

# ---- revert ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "between",
    [
        lambda: None,
        lambda: revert("e", 2),
        lambda: (revert("e", 2), api_memory.update_entity("e", ["third"])),
        lambda: (revert("e", 2), versioning.commit("e", "once more"), revert("e", 5)),
    ],
    ids=["nothing", "a revert to the snapshot", "and a write", "and a second snapshot"],
)
def test_a_text_older_than_the_history_survives_each_revert(store, between):  # noqa: F811
    entity = store.write("e", "first")
    store.sql(
        "INSERT INTO observations (entity_id, content) VALUES (?, 'older than the history')", entity
    )
    versioning.commit("e", "a snapshot lists all rows")  # version 2
    store.write("e", "second")
    between()

    assert revert("e", 1)["success"]

    assert store.rows("e") == ["first", "older than the history"]


# ---- the reconcile job ----------------------------------------------------------------


@pytest.fixture
def alpha(store, tmp_path):  # noqa: F811
    """The file memory alpha, and a function that runs the job once."""
    root = tmp_path / "files"
    write_mem(root, "a.md", "alpha", body="the port is ninety")

    class Daemon:
        async def create_entities(self, entities):
            return store.db.create_entities(entities)

    def job():
        report, code = go(root, store.path, tmp_path / "state", Daemon(), apply=True)
        assert code == 0, report
        return report

    assert job()["add"] == ["alpha"]
    store.write("newer", "another entry")
    return root, job


HIDDEN = {
    "stale_archived": "archived_at = CURRENT_TIMESTAMP, tier = 'archive'",
    "name_conflicts": "superseded_by = (SELECT id FROM entities WHERE name = 'newer')",
}


@pytest.mark.parametrize("kind", HIDDEN)
def test_an_unchanged_file_does_not_replace_the_newer_text_of_a_hidden_entry(store, alpha, kind):  # noqa: F811
    root, job = alpha
    store.write("alpha", "the port is eighty", kind="auto_memory/feedback")
    store.sql(f"UPDATE entities SET {HIDDEN[kind]} WHERE name = 'alpha'")
    before = store.rows("alpha"), store.versions("alpha")

    report = job()

    assert (report["update"], report[kind]) == ([], ["alpha"])
    assert (store.rows("alpha"), store.versions("alpha")) == before
    assert "the port is eighty" in before[0]

    # A new text of the file wins, and the search shows the entry again.
    write_mem(root, "a.md", "alpha", body="the port is seventy")
    assert job()["update"] == ["alpha"]
    assert store.shown("seventy") == {"alpha": ["Desc", "the port is seventy"]}
    assert job()["counts"]["unchanged"] == 1


def test_a_file_with_a_secret_is_written_once_to_a_hidden_entry(store, alpha):  # noqa: F811
    """The daemon stores it without the secret, so file and entry never say the same."""
    root, job = alpha
    write_mem(root, "a.md", "alpha", body="the new key is ghp_" + "a1B2" * 9)
    assert job()["update"] == ["alpha"]
    assert not any("ghp_" in text for text in store.rows("alpha"))
    store.sql(f"UPDATE entities SET {HIDDEN['stale_archived']} WHERE name = 'alpha'")

    assert (job()["update"], job()["stale_archived"]) == ([], ["alpha"])


def test_a_file_that_the_daemon_refuses_costs_a_hidden_entry_nothing(store, alpha, monkeypatch):  # noqa: F811
    root, job = alpha
    store.sql(f"UPDATE entities SET {HIDDEN['stale_archived']} WHERE name = 'alpha'")
    before = store.rows("alpha")
    write_mem(root, "a.md", "alpha", body="the new key is ghp_" + "a1B2" * 9)
    monkeypatch.setenv("ENHANCED_MEMORY_SECRET_ACTION", "block")
    assert (job()["update"], store.rows("alpha")) == ([], before)


# ---- the enrichment -------------------------------------------------------------------


def enrich(store, monkeypatch, texts, meanwhile):  # noqa: F811
    """Enrich the write of `texts` to `e`; `meanwhile` happens while the model works."""
    generator = Prefix(before=meanwhile)
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", lambda: generator)
    indexed = []
    monkeypatch.setattr(
        vector_write_indexer, "index_entities", lambda ids: indexed.append(ids) or {"indexed": 1}
    )
    entity = {"name": "e", "entityType": "note", "observations": texts}
    answer, _ = finish(server._post_write_work([entity], [1]))
    assert store.lock_is_free()
    return answer, len(indexed)


@pytest.mark.parametrize("texts", [["second"], ["first", "second"]], ids=["all", "a part"])
def test_no_context_line_for_a_text_that_a_revert_took_away(store, monkeypatch, texts):  # noqa: F811
    store.write("e", "first")
    store.write("e", *texts)

    answer, indexed = enrich(store, monkeypatch, texts, lambda: server.revert_entity("e", 1))

    assert store.rows("e") == ["first"]
    assert (answer["enriched"], answer["failed"], answer["skipped"]) == (0, 0, 1)
    assert indexed == 1, "the index read the entry once more for nothing"


def test_no_revert_comes_between_the_check_and_the_context_line(store, monkeypatch):  # noqa: F811
    store.write("e", "first")
    check, free = server._still_holds, []

    def checking(*args):
        free.append(store.lock_is_free())
        return check(*args)

    monkeypatch.setattr(server, "_still_holds", checking)
    assert enrich(store, monkeypatch, ["first"], lambda: None)[0]["enriched"] == 1
    assert free == [False]


def test_a_skipped_entry_keeps_no_lock_and_stops_no_other(store, monkeypatch):  # noqa: F811
    store.write("gone", "another text")
    store.write("e", "first")
    free = []
    generator = Prefix(before=lambda: free.append(store.lock_is_free()))
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", lambda: generator)
    batch = [{"name": name, "observations": ["first"]} for name in ("gone", "e")]
    answer = finish(server._enrich_new_entities(batch))
    assert free == [True, True]
    assert (answer["enriched"], answer["failed"], answer["skipped"]) == (1, 0, 1)
    assert (store.rows("gone"), store.rows("e")) == (["another text"], ["first", "[Context: e]"])


def test_a_later_write_does_not_cost_the_context_line(store, monkeypatch):  # noqa: F811
    store.write("e", "first")
    answer, indexed = enrich(store, monkeypatch, ["first"], lambda: store.write("e", "second"))
    assert store.rows("e") == ["first", "second", "[Context: e]"]
    assert (answer["enriched"], "skipped" in answer, indexed) == (1, False, 2)


def test_a_text_that_only_the_payload_holds_gets_its_context_line(store, monkeypatch):  # noqa: F811
    monkeypatch.setenv("ENHANCED_MEMORY_NEAR_DUP_POLICY", "skip")
    store.write("e", "always restart the memory daemon after a change of the schema")
    close = "always restart the memory daemon after a change of the schemas"
    store.write("e", close)
    assert close not in store.rows("e")
    assert enrich(store, monkeypatch, [close], lambda: None)[0]["enriched"] == 1


# ---- the answer to a write ------------------------------------------------------------


@pytest.mark.parametrize("policy", ["report", "skip"])
def test_the_answer_does_not_count_the_texts_of_an_entry_that_failed(store, monkeypatch, policy):  # noqa: F811
    monkeypatch.setenv("ENHANCED_MEMORY_NEAR_DUP_POLICY", policy)
    text = "always restart the memory daemon after a change of the schema"
    close = text + "s"
    assert simhash_dedup.find_near_duplicate(close, [text])
    for name in ("good", "bad"):
        store.write(name, text)
    store.sql(
        "CREATE TRIGGER refuse BEFORE INSERT ON observations WHEN NEW.content = 'refused' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )

    answer = store.db.create_entities(
        [
            {"name": "good", "entityType": "note", "observations": [text, close]},
            {"name": "bad", "entityType": "note", "observations": [text, close, "refused"]},
        ]
    )

    assert (answer["updated"], answer["failed"]) == (1, 1)
    assert store.rows("bad") == [text]
    assert [near["entity"] for near in answer["near_duplicates"]] == ["good"]
    assert answer["observations_deduped"] == 1
    done, other = ("skipped", "stored") if policy == "skip" else ("stored", "skipped")
    assert answer[f"observations_near_dup_{done}"] == 1
    assert answer[f"observations_near_dup_{other}"] == 0
