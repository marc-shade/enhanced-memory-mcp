"""After a revert no context line of a text that is gone stays. Repaired 2027-01-01.

The enrichment adds a `[Context: ...]` line after the rows of a write. A revert took such a line
for a part of the text that stands before it. With ENHANCED_MEMORY_NEAR_DUP_POLICY=skip a text can
be in the payload only: its line then stood behind a text that stayed, and stayed too. A line now
names the texts that it was made from, in a column of its row that no program used.

Run: python -m pytest -q tests/test_context_line_after_revert_20270101.py

Gaps / not covered: a line from before the repair does not name its texts. It still goes with the
text before it, so an old line about a text of the payload can stay. No model answers here.
"""

import asyncio

import contextual_llm
import payload_codec
import pytest
import server
from api import versioning
from test_lock_revert_visibility_20261227 import store  # noqa: F401  (fixture)

OLD = "the lamp of the harbor is lit at six and the keeper writes the hour 9106 into the book"
NEW = OLD.replace("9106", "9107")


class Model:
    """The model that writes the context line. The line quotes the end of each text."""

    async def generate_prefix(self, entity_name, entity_type, observations):
        return line(*observations), 0, 0

    def get_stats(self):
        return {}


def line(*texts):
    return f"[Context: {' and '.join(text[-25:] for text in texts)}]"


@pytest.fixture(autouse=True)
def model(monkeypatch):
    monkeypatch.setattr(contextual_llm, "get_prefix_generator", Model)


def enrich(name, *texts):
    entity = {"name": name, "entityType": "note", "observations": list(texts)}
    assert asyncio.run(server._enrich_new_entities([entity]))["enriched"] == 1


def write(store, name, *texts):  # noqa: F811
    store.write(name, *texts)
    enrich(name, *texts)


def revert(name, version, any_branch=False):
    answer = server.revert_entity(name, version, any_branch=any_branch)
    assert answer["success"], answer


@pytest.mark.parametrize("any_branch", [False, True])
@pytest.mark.parametrize("policy", ["report", "skip"])
def test_the_line_goes_and_comes_back_with_its_text(store, monkeypatch, policy, any_branch):  # noqa: F811
    monkeypatch.setenv("ENHANCED_MEMORY_NEAR_DUP_POLICY", policy)
    write(store, "e", OLD)
    write(store, "e", NEW)
    assert (NEW in store.rows("e")) == (policy == "report")
    assert store.rows("e")[-1] == line(NEW)

    revert("e", 1, any_branch)
    assert store.rows("e") == [OLD, line(OLD)]
    assert store.shown("9107") == {}
    revert("e", 2, any_branch)  # it gives each text of the version a row
    assert store.rows("e") == [OLD, line(OLD), NEW, line(NEW)]
    revert("e", 1, any_branch)  # the line that came back names its text too
    assert store.rows("e") == [OLD, line(OLD)]


def test_the_line_of_a_text_that_stays_is_kept_wherever_it_stands(store):  # noqa: F811
    """The model can need longer than the next write."""
    store.write("e", "first")
    store.write("e", "second")
    enrich("e", "first")
    enrich("e", "second")
    assert store.rows("e") == ["first", "second", line("first"), line("second")]
    revert("e", 1)
    assert store.rows("e") == ["first", line("first")]


def test_a_line_about_several_texts_needs_all_of_them(store):  # noqa: F811
    write(store, "e", "first")
    write(store, "e", "first", "second")
    revert("e", 1)
    assert store.rows("e") == ["first", line("first")]
    revert("e", 2)
    assert store.rows("e") == ["first", line("first"), "second", line("first", "second")]


def test_a_snapshot_that_lists_a_line_keeps_it(store, monkeypatch):  # noqa: F811
    """A snapshot lists the rows. The text of this line has none, but the line has one."""
    monkeypatch.setenv("ENHANCED_MEMORY_NEAR_DUP_POLICY", "skip")
    write(store, "e", OLD)
    write(store, "e", NEW)
    versioning.commit("e", "a snapshot lists all rows")
    write(store, "e", "another text")
    revert("e", 3)
    assert store.rows("e") == [OLD, line(OLD), line(NEW)]


def test_a_line_is_cleaned_like_every_other_text(store, monkeypatch):  # noqa: F811
    secret = "ghp_" + "a1B2" * 9
    write(store, "e", "first")
    write(store, "e", "second")
    store.sql("UPDATE observations SET content = content || ? WHERE content LIKE '[Context%'", secret)
    revert("e", 1)
    (kept,) = [text for text in store.rows("e") if text != "first"]
    assert kept.startswith(line("first")) and secret not in kept
    revert("e", 2)
    assert len(store.rows("e")) == 4 and secret not in str(store.rows("e"))


@pytest.mark.parametrize(
    "stored",
    [None, b"", b"no payload", payload_codec.encode_payload({"made_from": 7}),
     payload_codec.encode_payload(["a list"])],
)
def test_a_line_that_names_no_text_goes_with_the_one_before_it(store, stored):  # noqa: F811
    write(store, "e", "first")
    write(store, "e", "second")
    store.sql("UPDATE observations SET compressed = ?", stored)
    revert("e", 1)
    assert store.rows("e") == ["first", line("first")]
    revert("e", 2)
    assert store.rows("e") == ["first", line("first"), "second", line("second")]


def test_a_table_without_the_column_is_written_and_reverted(store):  # noqa: F811
    store.sql("ALTER TABLE observations DROP COLUMN compressed")
    write(store, "e", "first")
    write(store, "e", "second")
    assert store.rows("e") == ["first", line("first"), "second", line("second")]
    revert("e", 1)
    assert store.rows("e") == ["first", line("first")]


def test_the_row_of_a_line_holds_no_copy_of_a_text(store):  # noqa: F811
    """A copy would stay behind when a secret is taken out of the text."""
    write(store, "e", "first")
    rows = store.sql("SELECT content, compressed FROM observations ORDER BY id")
    assert rows[0] == ("first", None)
    (key,) = payload_codec.decode_payload(rows[1][1])["made_from"]
    assert len(key) == 64 and set(key) <= set("0123456789abcdef")


def test_a_text_between_two_versions_comes_back_with_its_line(store):  # noqa: F811
    for text in ("first", "second", "third"):
        write(store, "e", text)
    revert("e", 1)
    assert store.rows("e") == ["first", line("first")]
    revert("e", 3)  # its payload names only the third text, but the second one was still there
    assert store.rows("e") == ["first", line("first"), "second", "third", line("second"), line("third")]


def test_a_line_that_is_there_again_does_not_come_back_twice(store):  # noqa: F811
    write(store, "e", "first")
    write(store, "e", "second")
    revert("e", 1)
    write(store, "e", "second")
    revert("e", 2)
    assert store.rows("e") == ["first", line("first"), "second", line("second")]
