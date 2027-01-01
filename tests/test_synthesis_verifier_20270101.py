"""Repairs of synthesis_verifier.py and of the lines that living_pages.py puts on a page, 2027-01-01.

Each false text here was accepted before, and the true text beside it must stay accepted. The pages are made by
the real refresh, on a real database; only the model is replaced, by the local server of test_synthesis_verifier.py.

Gaps / not covered: no test reaches a real model. The texts were written together with the repair, so they show
that these faults are gone, not how often the check is right.
"""

import itertools
import sqlite3
from contextlib import closing
from decimal import Decimal

import pytest

import living_pages
import synthesis_verifier
from atommem.fact_verification import _why_refused
from synthesis_verifier import check_freshness, check_grounding, check_merge
from test_synthesis_verifier import (  # noqa: F401  (fixtures)
    FIRST, LATER, LATEST, NOTE, _line, _refresh, _switch_is_off, _wiki, model, on,
)

# ------------------------------------------------------------------------ values, switches and conditions --

CHANGED = [  # (what the record says, a false version of it)
    ("Fetch the file with curl -o.", "Fetch the file with curl -O."),
    ("Run it with --dry-run.", "Run it with --Dry-run."),
    ("The data is in /srv/prod.", "The data is in /srv/Prod."),
    ("The log is ~/logs/run.log.", "The log is ~/Logs/run.log."),
    ("The address is https://hub.farm.internal:8443/api.", "The address is https://hub.farm.internal:8443/API."),
    ("Telemetry: on.", "Telemetry: off."),
    ("Telemetry: off.", "Telemetry: on."),
    ("Telemetry: off by default.", "Telemetry: on by default."),
    ("Telemetry: on (since May).", "Telemetry: off (since May)."),
    ("Telemetry is on.", "**Telemetry:** off"),
    ("`telemetry`: off", "Telemetry is on."),
    ("FARM_TELEMETRY=on", "FARM_TELEMETRY=off"),
    ("Power: 1000000 W.", "Power: 1000000.0004 W."),
    ("The disk is 87% full.", "The disk is 87.00000001% full."),
    ("The queue holds 12345678.12345 thousand jobs.", "The queue holds 12345678.12349 thousand jobs."),
    ("If the disk is not mounted, start the backup.", "If the disk is mounted, start the backup."),
    ("If the disk is mounted, start the backup.", "If the disk is not mounted, start the backup."),
    ("Start the backup when the disk is mounted.", "Start the backup when the disk isn't mounted."),
    ("Never restart the pump while the valve is open.", "Never restart the pump while the valve is not open."),
    ("If telemetry is off, restart the relay.", "If telemetry is on, restart the relay."),
]


@pytest.mark.parametrize("record, false", CHANGED)
def test_a_changed_value_switch_or_condition_is_refused(record, false):
    assert check_grounding(record, [record]).ok
    assert check_merge(record, [record]).ok
    assert not check_grounding(false, [record]).ok
    assert not check_merge(false, [record]).ok


@pytest.mark.parametrize("record, false", [*CHANGED, ("Timeout: 30.", "Timeout: 30 minutes.")])
def test_a_changed_part_is_not_taken_for_what_is_new_in_a_fact(record, false):
    """The fact store then stores the fact whole. The known fact holds the other half, and the subject."""
    known = "The relay listens on port 9313."
    fact = f"{known} {record}"
    assert _why_refused(fact, record, [known]) is None
    assert _why_refused(fact, false, [known]) is not None


@pytest.mark.parametrize(
    "records, text",
    [
        (["Timeout: 30."], "Timeout: 30 minutes."),
        (["Timeout: 30. The pause is 5 minutes."], "Timeout: 30 minutes."),
        (["It keeps 14 daily copies for 90 days."], "It keeps the copies for 14 days."),
        (["The switch on port 5 blocks SMB."], "The switch blocks SMB for 5 s."),
    ],
)
def test_a_number_without_a_unit_does_not_back_one_with_a_unit(records, text):
    verdict = check_grounding(text, records)
    assert [p["kind"] for p in verdict.problems] == ["not_in_sources"]


@pytest.mark.parametrize(
    "records, text",
    [
        (["Pause: 5000 ms."], "Pause: 5 s."),
        (["Pause: 0.1 s."], "Pause: 100 ms."),
        (["The rack draws 1180 W."], "The rack draws 1.18 kW."),
        (["The queue holds 2 million jobs."], "The queue holds 2,000,000 jobs."),
        (["The camera is cooled to -15.0 \u00b0C."], "The camera is cooled to -15 C."),
        (["The uploader retries with pauses of 2, 4 and 8 seconds."], "The uploader retries with pauses of 2 s, 4 s and 8 s."),
        (["A run takes 10 to 20 minutes."], "A run takes 10 minutes or more."),
        (["Timeout: 30 seconds."], "Timeout: 30."),
        (["See https://Hub.farm.internal:8443/api."], "See https://hub.farm.internal:8443/api."),
        (["Telemetry: off."], "Telemetry is disabled."),
        (["Telemetry is off by default."], "Telemetry: off by default."),
        (["Archive: on the NAS.", "Telemetry is disabled on the NAS."], "The archive is on the NAS."),
        (["Lamps: on, pumps: off."], "The pumps are off and the lamps are on."),
        (["If the disk is not mounted, start the backup."], "If the disk is mounted, do not start the backup."),
        (["If the disk is not mounted, start the backup. If the disk is mounted, start the copy."],
         "If the disk is mounted, start the copy."),
        (["If the disk is not mounted, start the backup.", "Start the backup if the disk is mounted."],
         "If the disk is mounted, start the backup."),
        (["If the export fails, run it again. If the export does not fail, run the cleanup."],
         "If the export does not fail, run the cleanup."),
    ],
)  # fmt: skip
def test_a_true_text_about_such_a_value_is_still_accepted(records, text):
    assert check_grounding(text, records).reason is None


def test_a_switch_behind_a_label_can_be_outdated():
    states = [("Telemetry: on.", 1), ("Telemetry: off.", 2)]
    assert check_freshness("Telemetry: off.", states).ok
    assert not check_freshness("Telemetry: on.", states).ok


def test_the_reversed_condition_is_what_is_named():
    verdict = check_grounding("If the disk is mounted, start the backup.", ["If the disk is not mounted, start the backup."])
    assert verdict.as_dict()["problems"] == [
        {"kind": "contradicts", "text": "If the disk is mounted", "detail": "the source says: If the disk is not mounted"}
    ]


@pytest.mark.parametrize("digits", ["0", "-0.0", "7", "007", "-15", "0.5", "12.50", "-0.004", "1000000.0004", "65432.123456"])
def test_an_amount_is_exact(digits):
    for factor in (1, 60_000, 10**12, 2**40):
        written = synthesis_verifier._times(digits, factor)
        assert Decimal(written) == Decimal(digits) * factor
        assert "E" not in written and ("." not in written or written[-1] != "0") and written != "-0"


def test_a_number_too_long_to_compute_with_is_refused_and_does_not_raise():
    long = f"The pause is {'9' * 5_000} s."
    for verdict in (check_grounding(long, ["The pause is 5 s."]), check_grounding("The pause is 5 s.", [long]), check_merge(long, [long])):
        assert not verdict.ok and verdict.reason and verdict.problems == ()


def test_such_a_number_in_a_list_that_shares_its_unit_does_not_raise_either():
    """The unit stands only behind the last number, so the amounts of the others are made from it."""
    long, short = f"The pauses are {'9' * 5_000}, 4 and 8 seconds.", "The pauses are 4 and 8 seconds."
    for verdict in (
        check_grounding(long, [short]),
        check_grounding(short, [long]),
        check_freshness(short, [(long, 0), (short, 1)]),
        check_freshness(long, [(short, 0), (short, 1)]),
        check_merge(long, [short]),
        check_merge(short, [long]),
    ):
        assert not verdict.ok and verdict.reason and verdict.problems == ()


# ----------------------------------------------------------------------------- texts that only give names --

NAMES = ["AquaNet on port 9999", "Never restart Greenhouse-4. Does it take 30 minutes? See /srv/prod, --force and 2026-02-01."]


@pytest.mark.parametrize("text", ["The relay runs in Greenhouse-4.", "AquaNet has a relay.", 'The relay is called "AquaNet".'])
def test_another_text_may_give_a_name(text):
    assert not check_grounding(text, ["The relay runs."]).ok
    assert check_grounding(text, ["The relay runs."], NAMES).ok


def test_another_text_may_give_the_words_of_a_quote():
    text = 'The relay runs in "the old pump house".'
    assert not check_grounding(text, ["The relay runs."]).ok
    assert check_grounding(text, ["The relay runs."], ["What is in the old pump house?"]).ok


@pytest.mark.parametrize("value", ["on port 9999", "for 30 minutes", "from /srv/prod", "with --force", "since 2026-02-01"])
def test_another_text_proves_no_value(value):
    text = f"The relay runs {value}."
    assert check_grounding(text, ["The relay runs.", *NAMES]).ok  # as a source it would
    assert [p["kind"] for p in check_grounding(text, ["The relay runs."], NAMES).problems] == ["not_in_sources"]


@pytest.mark.parametrize("names", ["AquaNet", [None], [7], 7, None])
def test_name_texts_that_are_no_list_of_texts_are_a_reason(names):
    verdict = check_grounding("The relay runs.", ["The relay runs."], names)
    assert not verdict.ok and "name_texts" in verdict.reason and verdict.problems == ()


# --------------------------------------------------------------------------- how many words are compared --


def test_long_clauses_do_not_compare_each_word_with_each(monkeypatch):
    """1,000 words in each of two clauses took a million comparisons, and 4,000 took seconds."""
    compared = 0
    real = synthesis_verifier._same_word

    def same_word(a, b):
        nonlocal compared
        compared += 1
        return real(a, b)

    monkeypatch.setattr(synthesis_verifier, "_same_word", same_word)
    candidate = "Relay " + " ".join(f"candidate{i}" for i in range(1000)) + "."
    source = "Never relay " + " ".join(f"source{i}" for i in range(1000)) + "."
    assert not check_grounding(candidate, [source]).ok
    assert compared < 20_000


def test_a_row_of_switches_is_read_once(monkeypatch):
    """Each ": on" took all that stood before it as its label: 5,000 of them took 17 seconds."""
    read = 0
    real = synthesis_verifier._clause

    def clause(tokens, shown):
        nonlocal read
        read += len(tokens)
        return real(tokens, shown)

    monkeypatch.setattr(synthesis_verifier, "_clause", clause)
    assert not check_grounding("Lamp" + ": on" * 1000, ["Lamp: off"]).ok
    assert read < 10_000


def test_the_words_in_common_are_those_that_same_word_finds():
    words = ["".join(w) for size in (1, 3, 4, 5, 6) for w in itertools.product("ab", repeat=size)] + ["aaaa1", "aaaa12", "aaaa 1"]
    for others in (words[::2], words[::3], words[:6], []):
        by_hand = [w for w in words if any(synthesis_verifier._same_word(w, o) for o in others)]
        assert synthesis_verifier._common(words, others) == by_hand


# ------------------------------------------------------------------------------- the line on a wiki page --


def _page_about(db, observations, title, question):
    _wiki(db, observations)
    with closing(sqlite3.connect(db)) as con:
        [watermark] = con.execute("SELECT last_entity_id FROM living_pages").fetchone()
    section = {"heading": "Overview", "blocks": [{"markdown": "The relay connects the probes.", "based_on": []}]}
    living_pages.upsert_living_page(
        db, slug="farm/relay", folder="/farm", title=title, question=question, sections=[section], last_entity_id=watermark
    )
    return db


@pytest.mark.parametrize("says", ["The relay uses port 9999.", ""])
def test_what_a_model_wrote_before_is_not_published_when_it_is_all_there_is(tmp_path, model, on, says):  # noqa: F811
    model.says = says
    report, page = _refresh(_wiki(tmp_path / "m.db", [("[Context: The relay uses port 9999.]", FIRST)]))
    assert "9999" not in page and "Context" not in page
    assert page.rstrip().splitlines()[-1].startswith("- **relay-port** (") and page.rstrip().endswith(")")
    assert len(report["llm_bullets_rejected"]) == bool(says)


@pytest.mark.parametrize(
    "title, question, says",
    [
        ("The relay", "Does the relay listen on port 9999?", "The relay in the north greenhouse listens on port 9999."),
        ("The relay on port 9999", "Where is it?", "The relay in the north greenhouse listens on port 9999."),
        ("The relay", "Is its log /var/log/relay.log?", "The relay in the north greenhouse logs to /var/log/relay.log."),
        ("The relay", "Was it replaced on 2026-02-01?", "The relay in the north greenhouse was replaced on 2026-02-01."),
    ],
    ids=["port in the question", "port in the title", "path", "date"],
)
def test_a_value_that_only_the_page_has_is_no_evidence(tmp_path, model, on, title, question, says):  # noqa: F811
    model.says = says
    report, page = _refresh(_page_about(tmp_path / "m.db", [(NOTE, FIRST)], title, question))
    assert _line(page) == NOTE
    assert [r["text"] for r in report["llm_bullets_rejected"]] == [says]


def test_a_ban_in_the_title_of_the_page_does_not_speak_against_the_record(tmp_path, model, on):  # noqa: F811
    model.says = "Restart the relay in the north greenhouse every Sunday."
    record = "Restart the relay in the north greenhouse every Sunday at 04:00."
    report, page = _refresh(_page_about(tmp_path / "m.db", [(record, FIRST)], "Never restart the relay", "Why not?"))
    assert _line(page) == model.says and report["llm_bullets_rejected"] == []


BAN, AGAIN, TURNED = "The relay must not restart.", "The relay must not be restarted.", "The relay must restart."


def test_a_record_that_repeats_the_old_state_does_not_hide_the_newest_one(tmp_path, model, on):  # noqa: F811
    _, page = _refresh(_wiki(tmp_path / "m.db", [(BAN, FIRST), (AGAIN, LATER), (TURNED, LATEST)]))
    assert _line(page) == f"{BAN} (as of 2026-03-01 08:00; 2 newer notes, the last of 2026-05-20 08:00: {TURNED})"


def test_the_order_of_time_counts_and_not_the_order_in_the_table(tmp_path, model, on):  # noqa: F811
    _, page = _refresh(_wiki(tmp_path / "m.db", [(BAN, FIRST), (TURNED, LATEST), (AGAIN, LATER)]))
    assert _line(page).endswith(f"2026-05-20 08:00: {TURNED})")


def test_a_line_that_the_newest_record_says_again_stands_without_a_date(tmp_path, model, on):  # noqa: F811
    _, page = _refresh(_wiki(tmp_path / "m.db", [(BAN, FIRST), (TURNED, LATER), (BAN, LATEST)]))
    assert _line(page) == BAN


def test_a_later_record_without_a_date_may_be_the_newest_one(tmp_path, model, on):  # noqa: F811
    _, page = _refresh(_wiki(tmp_path / "m.db", [(BAN, FIRST), (TURNED, None), (AGAIN, LATEST)]))
    assert _line(page).startswith(f"{BAN} (as of 2026-03-01 08:00; 2 newer notes, the last of 2026-05-20 08:00: ")
