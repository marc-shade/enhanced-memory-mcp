"""Only the entries of memory files can have their texts replaced. Repaired 2027-01-01.

Any program that may write can send `replace_observations` to create_entities. Without a limit
it could take the rows of every entry away. And an entry that a program gave another type, after
the job for the memory files had made its plan, lost its texts to the file.

Run: python -m pytest -q tests/test_replace_only_for_memory_files_20270101.py

Gaps / not covered: a program that knows the type of a memory file's entry can still replace the
texts of that entry. The next pass of the job writes the text of the file again.
"""

import pytest
from test_lock_revert_visibility_20261227 import store  # noqa: F401
from test_replace_all_or_nothing_20270101 import (  # noqa: F401
    CURATED,
    files,
    old_service,
    reconcile,
    service,
)


@pytest.mark.parametrize("wish", ["always", "if_new"])
@pytest.mark.parametrize("claimed", ["note", CURATED])
def test_a_caller_cannot_replace_the_texts_of_another_entry(store, wish, claimed):  # noqa: F811
    store.write("plans", "first", kind="note")
    store.write("plans", "second", kind="note")
    before = store.sql("SELECT * FROM entities"), store.sql("SELECT * FROM memory_versions")
    entity = {"name": "plans", "entityType": claimed, "observations": ["x"]}
    answer = store.db.create_entities([{**entity, "replace_observations": wish}])
    assert answer["results"] == []
    if claimed == "note":
        assert (answer["success"], answer["failed"]) == (False, 1)
        assert "only for entities of memory files" in str(answer["errors"])
    else:
        [kept] = answer["kept"]
        assert kept["name"] == "plans" and "its type is 'note' now" in kept["reason"]
    assert store.rows("plans") == ["first", "second"]
    assert before == (store.sql("SELECT * FROM entities"), store.sql("SELECT * FROM memory_versions"))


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
