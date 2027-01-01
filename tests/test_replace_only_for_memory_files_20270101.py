"""Only the job for the memory files can have texts replaced, and only the texts of its entries.

Repaired 2027-01-01. Any program that may write can send `replace_observations` to
create_entities. Without a limit it could take the rows of every entry away. A limit by type
was no limit, because a plain write changes the type. So the job shows a ticket that it puts
into the database file for the time of its call. And an entry that a program gave another type,
after the job had made its plan, lost its texts to the file.

Run: python -m pytest -q tests/test_replace_only_for_memory_files_20270101.py

Gaps / not covered: a program that can write the database file can make a ticket. It could take
the rows away without the service too.
"""

import json

import pytest
import secret_scrubber
from test_lock_revert_visibility_20261227 import store  # noqa: F401
from test_replace_all_or_nothing_20270101 import (  # noqa: F401
    CURATED,
    files,
    old_service,
    reconcile,
    service,
)


def refused_and_unchanged(store, entity):  # noqa: F811
    def everything():
        return [store.sql(f"SELECT * FROM {t}") for t in ("entities", "observations", "memory_versions")]

    before = everything()
    answer = store.db.create_entities([entity])
    assert (answer["success"], answer["failed"], answer["results"]) == (False, 1, [])
    assert "only for the job for the memory files" in str(answer["errors"])
    assert before == everything()


@pytest.mark.parametrize("wish", ["always", "if_new"])
@pytest.mark.parametrize("claimed", ["note", CURATED])
@pytest.mark.parametrize("kind", ["note", CURATED])
def test_another_caller_cannot_replace_the_texts_of_any_entry(store, kind, claimed, wish):  # noqa: F811
    store.write("plans", "first", kind=kind)
    store.write("plans", "second", kind=kind)
    entity = {"name": "plans", "entityType": claimed, "observations": ["x"], "replace_observations": wish}
    refused_and_unchanged(store, {**entity, "replace_ticket": "x" * 32})  # no job ran here yet
    reconcile.rw_connect(store.path).close()
    store.sql("INSERT INTO file_job_tickets (ticket) VALUES ('of a job that runs')")
    refused_and_unchanged(store, entity)
    for ticket in (None, "", "%", "x" * 32, 1, True, ["x"], {"x": 1}):
        refused_and_unchanged(store, {**entity, "replace_ticket": ticket})
    assert store.rows("plans") == ["first", "second"]


def test_a_plain_write_that_changes_the_type_opens_nothing(store):  # noqa: F811
    store.write("plans", "first", kind="note")
    retyped = {"name": "plans", "entityType": CURATED, "observations": ["first"]}
    theft = {**retyped, "observations": [], "replace_observations": "always"}
    answer = store.db.create_entities([retyped, theft])
    assert (answer["failed"], store.rows("plans")) == (1, ["first"])
    refused_and_unchanged(store, theft)


def test_a_ticket_is_good_for_one_call_and_nobody_gets_to_see_it(store, files):  # noqa: F811
    seen = []
    files.write("e", "third")
    report, code = files.go(before=lambda: seen.extend(store.sql("SELECT ticket FROM file_job_tickets")))
    assert (code, report["applied"]["written"], files.texts("e")) == (0, 1, ["third"])
    [(ticket,)] = seen
    assert len(ticket) == 32 and store.sql("SELECT * FROM file_job_tickets") == []
    tables = [name for (name,) in store.sql("SELECT name FROM sqlite_master WHERE type = 'table'")]
    payloads = [store.db._decompress_data(row[0]) for row in store.sql("SELECT compressed_data FROM entities")]
    kept = str([store.sql(f'SELECT * FROM "{table}"') for table in tables]) + str(payloads)
    assert ticket not in kept + json.dumps(report)
    entity = {"name": "e", "entityType": CURATED, "observations": ["x"], "replace_observations": "always"}
    refused_and_unchanged(store, {**entity, "replace_ticket": ticket})


def test_a_call_that_fails_leaves_no_ticket_and_one_of_a_killed_job_goes_after_a_day(store, files):  # noqa: F811
    def fail():
        raise OSError("no answer")

    files.write("e", "third")
    report, _ = files.go(before=fail)
    assert "no answer" in str(report["applied"]["write_failures"])
    assert store.sql("SELECT * FROM file_job_tickets") == []
    for hours in (1, 25):
        store.sql(f"INSERT INTO file_job_tickets VALUES ('{hours}', datetime('now', '-{hours} hours'))")
    assert files.go()[0]["applied"]["written"] == 1
    assert store.sql("SELECT ticket FROM file_job_tickets") == [("1",)]


def test_the_search_for_secrets_leaves_a_ticket_alone():
    """Else it would change a ticket now and then, and the write of the job would be refused."""
    for _ in range(300):
        entity = {"name": "e", "replace_ticket": reconcile.secrets.token_hex(16)}
        assert secret_scrubber.scrub_entity(entity, action="redact") == (entity, [])


# ---- the type or the tier changed after the plan --------------------------------------


def retype(store):  # noqa: F811
    store.sql("UPDATE entities SET entity_type = 'note' WHERE name = 'e'")


def kept_as_it_was(store, files, report, code):  # noqa: F811
    assert (code, report["update"], report["applied"]["written"]) == (0, ["e"], 0)
    [kept] = report["applied"]["kept_at_write"]
    assert kept["name"] == "e" and "type" in kept["reason"]
    assert files.texts("e") == ["first", "second"]
    assert store.sql("SELECT entity_type FROM entities WHERE name = 'e'") == [("note",)]


def test_the_service_looks_at_the_type_when_the_write_comes(store, files):  # noqa: F811
    files.write("e", "third")
    report, code = files.go(before=lambda: retype(store))
    kept_as_it_was(store, files, report, code)


def just_before_the_job_looks(monkeypatch, happens):
    connect = reconcile.rw_connect
    monkeypatch.setattr(reconcile, "rw_connect", lambda path: (happens(), connect(path))[1])


def test_the_job_looks_too_because_an_older_service_does_not(store, files, old_service, monkeypatch):  # noqa: F811
    files.write("e", "third")
    just_before_the_job_looks(monkeypatch, lambda: retype(store))
    report, code = files.go()
    kept_as_it_was(store, files, report, code)


def test_with_an_older_service_the_job_leaves_an_entry_in_quarantine_alone(
    store, files, old_service, monkeypatch  # noqa: F811
):
    files.write("e", "third")
    quarantine = "UPDATE entities SET tier = 'quarantine' WHERE name = 'e'"
    just_before_the_job_looks(monkeypatch, lambda: store.sql(quarantine))
    report, code = files.go()
    assert (code, report["update"], report["applied"]["written"]) == (0, ["e"], 0)
    assert report["applied"]["kept_at_write"] == [{"name": "e", "reason": "in quarantine"}]
    assert files.texts("e") == ["first", "second"]
    assert store.sql("SELECT tier FROM entities WHERE name = 'e'") == [("quarantine",)]
