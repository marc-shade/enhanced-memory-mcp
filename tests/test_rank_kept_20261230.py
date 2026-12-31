"""Two ranks that commit 72aaf727 lost, found by the review of its push on 2026-12-30.

- A note of the user without any version (an imported one) lost its protection as soon as a write
  gave it another type: nothing remembered the former type, and a relation could then hide it.
- The undo asked for the rank of the pair (the lower one of caller and source), not for the rank
  of the caller who made the change. So a tool could undo what the user had done.

Each test failed against 72aaf727.

Gaps / not covered: the rank comes from the origin that a caller states about itself. It keeps
agents from stepping on each other by mistake; it proves no identity.
"""

import pytest
import write_gate
from _store_fixture import finish, store  # noqa: F401  (fixture)
from test_replace_by_relation_20261230 import (  # noqa: F401  (fixtures)
    CALLER,
    DREAM,
    HOOK,
    USER,
    everywhere,
    notes,
    replace,
    tools,
)


@pytest.mark.parametrize("kind", ["auto_memory/feedback", "user_profile"])
def test_an_imported_note_of_the_user_stays_protected_after_a_write_with_another_type(
    store, notes, replace, kind  # noqa: F811
):
    ids = {**notes("tool"), **notes("mine", kind=kind)}
    # As the import leaves it: the default rank of the column, and no version.
    store.sql("UPDATE entities SET trust_rank = 2")
    store.sql("DELETE FROM memory_versions WHERE entity_id = ?", ids["mine"])
    store.write("mine", "walnut mine, second text", kind="fact", origin=HOOK)
    answer = replace(ids["tool"], ids["mine"], origin=CALLER)
    assert "a relation cannot supersede 'mine': it is or was the user's own" in answer["error"]
    assert everywhere(store, ids) == {"tool", "mine"}


def test_a_write_raises_the_rank_of_no_other_entry(store, notes):  # noqa: F811
    notes("dreamed", origin=DREAM)
    store.write("dreamed", "walnut dreamed again", kind="fact", origin=DREAM)
    assert store.sql("SELECT trust_rank FROM entities") == [(write_gate.TRUST_ASSISTANT,)]


@pytest.mark.parametrize("kind", ["auto_memory/feedback", "user_profile"])
def test_an_automatic_job_does_not_get_the_users_rank_by_writing_twice(store, notes, kind):  # noqa: F811
    notes("dreamed", kind=kind, origin=DREAM)
    for text in ("walnut dreamed again", "walnut dreamed a third time"):
        store.write("dreamed", text, kind=kind, origin=DREAM)
        assert store.sql("SELECT trust_rank FROM entities") == [(write_gate.TRUST_ASSISTANT,)]


def test_a_tool_cannot_undo_what_the_user_did(store, notes, replace, tools):  # noqa: F811
    ids = notes("new", "old")
    assert replace(ids["new"], ids["old"], origin=USER)["success"]
    refused = finish(tools["undo_supersedes"](ids["new"], ids["old"], origin=CALLER))
    assert "cannot undo what a writer of rank user did" in refused["error"]
    assert everywhere(store, ids) == {"new"}
    assert finish(tools["undo_supersedes"](ids["new"], ids["old"], origin=USER))["success"]
    assert everywhere(store, ids) == {"new", "old"}
