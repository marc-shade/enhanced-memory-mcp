"""Regression test: a concurrently quarantined entry must not be overwritten or widened by --revive."""

import pytest
from test_lock_revert_visibility_20261227 import store  # noqa: F401
from test_replace_all_or_nothing_20270101 import (  # noqa: F401
    CURATED,
    Files,
    files,
    hide,
    old_service,
    service,
)


def test_revive_does_not_overwrite_or_widen_concurrently_quarantined_entry(store, files):  # noqa: F811
    """An entry archived with newer DB text that enters quarantine between plan and --revive
    keeps its newer DB text, stays private, and stays in quarantine."""
    store.write("e", "newer quarantined db text", kind=CURATED)
    hide(store, "archived")
    files.write("e", "first", "second", visibility="public")

    before_blob = store.sql("SELECT compressed_data FROM entities WHERE name = 'e'")

    def quarantine_meanwhile():
        store.sql("UPDATE entities SET tier = 'quarantine' WHERE name = 'e'")

    report, code = files.go(before=quarantine_meanwhile, revive=True)
    assert code == 0
    assert report["stale_archived"] == ["e"]
    assert report["applied"]["written"] == 0
    assert report["applied"]["revived"] == 0
    assert report["applied"]["visibility_updated"] == 0
    assert [k["name"] for k in report["applied"].get("kept_at_write", [])] == ["e"]
    assert "newer quarantined db text" in files.texts("e")
    assert store.sql(
        "SELECT visibility FROM entity_visibility WHERE entity_id = "
        "(SELECT id FROM entities WHERE name = 'e')"
    ) == [("private",)]
    assert store.sql("SELECT tier FROM entities WHERE name = 'e'") == [("quarantine",)]
    assert store.sql("SELECT compressed_data FROM entities WHERE name = 'e'") == before_blob


def test_revive_with_older_service_does_not_widen_concurrently_quarantined_entry(
    store, files, old_service  # noqa: F811
):
    """Even if an older service ignores replace_observations during a late race,
    apply_plan does not widen visibility when the entry was not revived."""
    store.write("e", "newer quarantined db text", kind=CURATED)
    hide(store, "archived")
    files.write("e", "first", "second", visibility="public")

    def quarantine_meanwhile():
        store.sql("UPDATE entities SET tier = 'quarantine' WHERE name = 'e'")

    report, code = files.go(before=quarantine_meanwhile, revive=True)
    assert code == 0
    assert report["applied"]["revived"] == 0
    assert report["applied"]["visibility_updated"] == 0
    assert store.sql(
        "SELECT visibility FROM entity_visibility WHERE entity_id = "
        "(SELECT id FROM entities WHERE name = 'e')"
    ) == [("private",)]
    assert store.sql("SELECT tier FROM entities WHERE name = 'e'") == [("quarantine",)]
