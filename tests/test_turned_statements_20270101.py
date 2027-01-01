"""A statement that the newest record turns round, and the size of the texts that only give names, 2027-01-01.

Before, one "not" anywhere in an older record hid the "not" of the newest one: "The relay must restart. The pump must
not restart.", and later "The relay must not restart.", left "The relay must restart." on a page without a date. And
the title and the question of a page were read whatever their size.

The sentences in TRUE and STALE were written before the repaired check saw them, and no rule changed after that.

Gaps / not covered: no test reaches a real model. Which word is the subject of a sentence is guessed, so a sentence
that is built in another way may still be judged wrongly.
"""

import itertools

import pytest

import living_pages
import synthesis_verifier
from atommem.fact_verification import _why_refused
from synthesis_verifier import check_freshness, check_grounding, check_merge
from test_synthesis_verifier import FIRST, LATER, _line, _refresh, _wiki, model, on  # noqa: F401  (fixtures)
from test_synthesis_verifier_20270101 import _page_about


def _outdated(text, older, newest):
    """Whether the freshness refuses the text. The older record alone must back it."""
    assert check_freshness(text, [(older, 1)]).ok
    verdict = check_freshness(text, [(older, 1), (newest, 2)])
    assert verdict.ok or {p["kind"] for p in verdict.problems} == {"outdated"}
    return not verdict.ok


# -------------------------------------------------------------------------------- every form, both directions --

AFFIRMED = ["the {} must restart{}", "restart the {}{}", "the {} can restart{}", "the {} restarts{}", "the {} is allowed to restart{}"]
NEGATED = [
    "the {} must not restart{}", "do not restart the {}{}", "never restart the {}{}", "the {} cannot restart{}",
    "the {} can't restart{}", "the {} never restarts{}", "the {} no longer restarts{}", "the {} may no longer restart{}",
    "the {} does not restart{}", "the {} is not allowed to restart{}", "restarting the {}{} is forbidden",
]
JOINED = {  # (the statement, one about something else)
    "before": "{0}. {1}.", "behind": "{1}. {0}.", "and": "{0} and {1}.", "but": "{1}, but {0}.", "list": "- {1}\n- {0}",
}


@pytest.mark.parametrize("joined", JOINED.values(), ids=JOINED)
@pytest.mark.parametrize("turned", [False, True], ids=["must, then must not", "must not, then must"])
def test_a_not_about_something_else_hides_no_turn(joined, turned):
    for affirmed, negated, when in itertools.product(AFFIRMED, NEGATED, ["", " on Sundays"]):
        was, now = (negated, affirmed) if turned else (affirmed, negated)
        older = joined.format(was.format("relay", when), now.format("pump", when))
        newest = joined.format(now.format("relay", when), was.format("pump", when))
        assert _outdated(was.format("relay", when) + ".", older, newest), (older, newest)
        assert _outdated(now.format("pump", when) + ".", older, newest), (older, newest)


# ------------------------------------------------------------------------------------- sentences of all kinds --

TRUE = {  # the newest record: true and current texts about it
    "The boiler in the cellar is old. It must not be refilled while it is hot.": [
        "The boiler must not be refilled while it is hot."
    ],
    "The boiler was refilled on Friday. It must not be refilled again.": ["The boiler must not be refilled."],
    "The tray feeds the printer. Never feed it by hand.": ["The tray feeds the printer."],
    "The gate opens at 07:00 and does not open at night.": ["The gate does not open at night.", "The gate opens at 07:00."],
    "The gate does not open at night. It opens at 07:00.": ["The gate opens at 07:00."],
    "Staff may enter the hall, but visitors may not.": ["Staff may enter the hall."],
    "The ferry runs daily, but not on Sundays.": ["The ferry does not run on Sundays.", "The ferry runs daily."],
    "The ferry runs daily. It never runs in a storm.": ["The ferry never runs in a storm."],
    "The archive has no index, so a search takes an hour.": ["The archive has no index.", "The archive lacks an index."],
    "The camera records the yard. It no longer records sound.": [
        "The camera no longer records sound.", "The camera records the yard.", "The camera stopped recording sound."
    ],
    "Invoices can be changed by the office. After they are sent, invoices cannot be changed.": [
        "Invoices cannot be changed after they are sent."
    ],
    "If the lamp is red, do not open the door. If the lamp is green, open the door.": ["If the lamp is red, do not open the door."],
    "Do not open the door if the lamp is red. Open the door if the lamp is not red.": ["Open the door if the lamp is not red."],
    "The heater must not run for more than 20 minutes.": ["The heater may run for up to 20 minutes."],
    "The heater may run at night. It must not run for more than 20 minutes.": [
        "The heater must not run for more than 20 minutes.", "The heater may run at night."
    ],
    "The lift is not in service. The stairs are in service.": ["The lift is not in service."],
    "Sound is on in the cinema and off in the lobby.": ["Sound is on in the cinema."],
    "Password logins are forbidden on the gateway. Key logins are allowed.": ["Password logins are forbidden on the gateway."],
    "Smoking is not allowed in the yard. Eating is allowed there.": ["Smoking is not allowed in the yard."],
    "The piano may be tuned on Mondays. Nobody may move it.": ["The piano may be tuned on Mondays."],
    "The backup includes the photos, not the videos. The backup does not include the videos because they are large.": [
        "The backup does not include the videos."
    ],
    "The backup includes the photos, not the videos.": ["The backup includes the photos."],
    "Use the blue hose, not the red one. The red hose leaks.": ["Use the blue hose, not the red one."],
    "Use the blue hose instead of the red one.": ["Use the blue hose."],
    "Do not use the red hose, because the red hose leaks.": ["The red hose leaks."],
    "Marit has the key. Jonas does not have the key.": ["Marit has the key."],
    "The oven must be cleaned on Fridays and must not be opened before 18:00.": [
        "The oven must not be opened before 18:00.", "The oven must be cleaned on Fridays."
    ],
    "The scanner was moved and isn't calibrated.": ["The scanner isn't calibrated.", "The scanner was moved."],
    "Reports are stored on the server. Nothing is stored on the laptop.": [
        "Nothing is stored on the laptop.", "Reports are stored on the server."
    ],
    "The pool is heated in June, the pool is not heated in May.": ["The pool is not heated in May."],
    "The mixer runs without water. The grinder must not run without water.": ["The mixer runs without water."],
    "The label is printed at once. It is not printed when the roll is empty.": ["The label is not printed when the roll is empty."],
    "The alarm is enabled at night. The alarm must not be disabled.": ["The alarm must not be disabled."],
    "The export job writes to the scratch disk. It does not write to the archive disk.": [
        "The export job writes to the scratch disk."
    ],
    "The nightly test is run on the server and is not run on the laptop.": [
        "The nightly test is not run on the laptop.", "The nightly test is run on the server."
    ],
    "The job deletes the lock file. Do not delete the lock file by hand.": ["Do not delete the lock file by hand."],
    "The job deletes the lock file. Do not delete it by hand.": ["The job deletes the lock file."],
    "Agents may push to a branch, never to main.": ["Agents may push to a branch."],
    "Agents may push to a branch. Agents may not push to main.": ["Agents may not push to main."],
    "The cache is shared between jobs, but it is not shared between users.": [
        "The cache is not shared between users.", "The cache is shared between jobs."
    ],
    "Port 8443 is open on the gateway. Port 8080 is not open on the gateway.": ["Port 8443 is open on the gateway."],
    "The token is written to the keychain. The token must not be written to the log.": ["The token must not be written to the log."],
    "The token is written to the keychain. It must never be written to the log.": ["The token is written to the keychain."],
    "The new client reads both formats. The old client can't read the new format.": ["The new client reads both formats."],
    "The restore was tested on the main node, not on the spare node.": ["The restore was tested on the main node."],
    "The dashboard has no login, so it must not be reached from outside.": [
        "The dashboard has no login.", "It must not be reached from outside.", "The dashboard must not be reached from outside."
    ],
    "If the queue is full, new jobs are not accepted. If the queue is empty, new jobs are accepted at once.": [
        "If the queue is full, new jobs are not accepted."
    ],
    "New jobs are not accepted while the queue is full. They are accepted again when a job ends.": [
        "New jobs are not accepted while the queue is full."
    ],
    "The watchdog and the timer are enabled. The old cron job is disabled.": [
        "The watchdog and the timer are enabled.", "The timer is enabled."
    ],
    "The lamp runs at night. Neither the fan nor the pump runs at night.": ["The lamp runs at night."],
    "The mirror is updated by a job, not by hand. The mirror is not updated by hand.": ["The mirror is not updated by hand."],
    "The script needs a disk of 10 GB. The script needs no network.": ["The script needs no network."],
    "The script needs a disk of 10 GB. It needs no network.": ["The script needs a disk of 10 GB."],
    "Swap is off. Compression is on.": ["Swap is off."],
    "The camera may be cleaned. The camera may not be moved unless the lens is covered.": [
        "The camera may not be moved unless the lens is covered."
    ],
    "The camera may be cleaned. The camera may not be moved unless the lens is covered. The lens may be covered by hand, if needed.": [
        "The camera may be moved if the lens is covered."
    ],
}

STALE = [  # (the old text, the older record behind it, the newest record)
    ("The ferry runs on Sundays.", "The bus does not run on Sundays.", "The ferry does not run on Sundays."),
    ("The ferry does not run on Sundays.", "The bus runs.", "The ferry runs on Sundays. The bus does not run."),
    ("The boiler can be refilled.", "Never open the valve, and do not touch the tank.", "Never refill the boiler."),
    ("Visitors may enter the hall.", "Dogs may not enter the hall.", "Visitors may not enter the hall."),
    ("Visitors may enter the hall.", "Dogs may not.", "Dogs may enter the hall, visitors may not."),
    ("The gate opens at night.", "The shop is not open.", "The gate is old. It does not open at night."),
    ("The gate opens at night.", "The old shop is not open.", "The gate is old and does not open at night."),
    ("The camera records sound.", "The radio no longer records sound.", "The camera no longer records sound."),
    ("Invoices can be changed.", "Orders can not be changed.", "Invoices can not be changed."),
    ("The heater may run.", "The fan must not run for more than 20 minutes.", "The heater must not run for more than 20 minutes."),
    ("The heater may run at night.", "The fan must not run.", "The heater must not run."),
    ("The heater must not run at night.", "The fan may run.", "The heater may run. The fan must not run at night."),
    ("Sound is on in the lobby.", "Light is off in the lobby.", "Sound is off in the lobby."),
    ("Sound is off in the lobby.", "Light is on in the lobby.", "Sound is on in the lobby. Light is off in the lobby."),
    ("Smoking is allowed in the yard.", "Eating is not allowed.", "Smoking is not allowed in the yard."),
    ("Password logins are allowed.", "Root logins are forbidden.", "Password logins are forbidden."),
    ("Root logins are forbidden.", "Password logins are allowed.", "Root logins are allowed. Password logins are forbidden."),
    ("Use the red hose.", "Do not use the blue hose.", "Do not use the red hose."),
    ("Use the red hose, not the blue hose.", "", "Use the blue hose, not the red hose."),
    ("Marit has the key.", "Jonas does not have the key.", "Jonas has the key. Marit does not have the key."),
    ("The lift is in service.", "The stairs are not in service.", "The lift is not in service."),
    ("The pool is heated in May.", "The sauna isn't heated in May.", "The pool isn't heated in May."),
    ("If the lamp is red, open the door.", "Do not open the window.", "If the lamp is not red, open the door."),
    ("If the lamp is red, open the door.", "Do not open the window.", "If the lamp is red, do not open the door."),
    ("The scanner is calibrated.", "The printer is not calibrated.", "The scanner isn't calibrated."),
    ("The alarm must be enabled.", "The siren must not be enabled.", "The alarm must not be enabled."),
    ("The oven must be opened before 18:00.", "The oven must be cleaned. The fridge must not be opened.",
     "The oven must be cleaned and must not be opened before 18:00."),
    ("Feed the printer by hand.", "Never feed the cutter by hand.", "Never feed the printer by hand."),
    ("The label is printed when the roll is empty.", "The code is not printed.", "The label is not printed when the roll is empty."),
    ("The printer needs a new drum.", "The cutter needs no drum.", "The printer needs no new drum."),
    ("The export job writes to the archive disk.", "The import job does not write to the archive disk.",
     "The import job writes to the archive disk. The export job does not write to the archive disk."),
    ("Agents may push to main.", "Guests may not push to main.", "Agents and guests may not push to main."),
    ("Port 8080 is open on the gateway.", "Port 8443 is not open.", "Port 8443 is open on the gateway, port 8080 is not open."),
    ("The token is written to the log.", "Passwords are never written to the log.", "The token is never written to the log."),
    ("The old client can read the new format.", "The web client cannot read the new format.",
     "The old client cannot read the new format."),
    ("Swap is off.", "Compression is on.", "Swap is on. Compression is off."),
    ("Swap is on.", "Compression is off.", "Compression is on, swap is off."),
    ("The watchdog is enabled.", "The timer is disabled.", "The watchdog and the timer are disabled."),
    ("The script needs a network.", "The test needs no network.", "The script needs no network."),
    ("The cache is shared between users.", "The log is not shared.", "The cache isn't shared between users."),
    ("Delete the lock file by hand.", "Don't delete the log file by hand.", "Don't delete the lock file by hand."),
    ("The fan runs at night.", "The pump doesn't run at night.", "Neither the fan nor the pump runs at night."),
    ("The camera may not be moved.", "The tripod may be moved.", "The camera may be moved. The tripod may not be moved."),
    ("The mirror is updated by hand.", "The index is not updated by hand.", "The mirror must no longer be updated by hand."),
    ("New jobs are accepted while the queue is full.", "Old jobs are not accepted.",
     "New jobs are not accepted while the queue is full."),
    ("The dashboard may be reached from outside.", "The database may not be reached from outside.",
     "The dashboard has a login and may not be reached from outside."),
]

TURNED = [  # the same, for the sentences that gave a rule of the check its form
    ("The relay must restart.", "The pump must not restart.", "The relay and the pump must not restart."),
    ("Restart the fan.", "Do not restart the relay, the pump.", "Do not restart the relay, the pump and the fan."),
    ("Restart the relay.", "Restarting the pump is not allowed.", "Restarting the relay is not allowed."),
    ("The relay may restart.", "No pump may restart.", "No relay may restart."),
    ("PasswordAuthentication yes", "PermitRootLogin no", "PasswordAuthentication no\nPermitRootLogin yes"),
    ("The relay must restart at the end of the month.", "The pump must not restart.",
     "The relay must not restart. The pump must restart at the end of the month."),
    ("The relay must restart.", "The pump must not restart.", "The relay is old, and must not restart."),
]


@pytest.mark.parametrize("newest, text", [(newest, text) for newest, texts in TRUE.items() for text in texts])
def test_a_current_sentence_stays_accepted(newest, text):
    verdict = check_freshness(text, [(f"{newest}\n\nThe fan is not new.", 1), (newest, 2)])
    assert verdict.ok, verdict.reason


@pytest.mark.parametrize("text, beside, newest", [*STALE, *TURNED])
def test_an_outdated_sentence_is_refused(text, beside, newest):
    assert _outdated(text, f"{text}\n{beside}", newest)


def test_the_statement_that_turns_it_round_is_named():
    verdict = check_freshness(
        "The relay must restart.", [("The relay must restart. The pump must not.", 1), ("The fan is old. The relay must not restart.", 2)]
    )
    assert "'The relay must restart.' (the newest record says: The relay must not restart.)" in verdict.reason


LONG_NAME = "The old red iron relay box north garden dock shore deck"  # ten words without "the"
MANY = [f"the {letter}1" for letter in "abcdefghijklmnopqrst"]


@pytest.mark.parametrize(
    "text, about",
    [
        ("The relay must restart. It must not run.", ["", "relay"]),
        ("The relay must restart. The pump must not run.", ["", ""]),
        ("And the relay must restart. Its lamp must not burn.", ["", "relay"]),
        ("The relay must restart, and must not run.", ["", "relay"]),
        ("The relay must restart, but never runs.", ["", "relay"]),
        ("The relay must restart, and never run the pump.", ["", ""]),
        ("The relay must restart, and don't run the pump.", ["", ""]),
        ("The relay must restart. Never run it at night.", ["", "relay"]),
        ("The relay must restart. The pump must run. It must not burn.", ["", "", "pump"]),
        ("The relay must restart. Run. It must not burn.", ["", "", "relay run"]),
        ("The relay must restart. Repair it on Sundays. It must not burn.", ["", "relay", "relay repair"]),
        ("The relay must restart. If the disk is full, it must not run.", ["", "", "disk relay"]),
        ("The relay must restart. It can run. It must not burn.", ["", "relay", "relay"]),
        ("The north the relay must restart. It must not burn.", ["", "north relay"]),
        ("The relay and the pump must restart. They must not burn.", ["", "relay", "pump relay"]),
        ("The relay, the pump, the fan must not restart.", ["", "", "pump relay"]),
        ("The north relay and the pump must not restart.", ["", "north relay"]),
        ("Restart it, the pump must not run.", ["", ""]),
        ("The relay restarts and the pump restarts. They must not burn.", ["", "", "pump restart"]),
        ("The relay must restart, and the pump. It must not burn.", ["pump", "", "pump relay"]),
        ("The relay must restart. Do not run. It must not burn.", ["", "", "relay run"]),
        ("The relay must restart. No pump must run.", ["", ""]),
        ("When cold, the relay must not run.", ["", ""]),
        ("On Sundays, the relay must not run.", ["", ""]),
        # a list or a name without end does not make the next clause long
        (f"{LONG_NAME} must burn. It must not run.", ["", "box dock garden iron north old red relay"]),
        (", ".join(MANY[:12]) + " must not burn.", [""] * 11 + ["c1 d1 e1 f1 g1 h1 i1 j1 k1"]),
        ("The relay must burn, " + ", ".join(MANY) + ".", ["a1 b1 c1 d1 e1 f1 g1 h1 i1 j1 k1 l1 m1 n1 o1 p1"] + [""] * 20),
    ],
)
def test_each_clause_knows_what_it_is_about_without_saying_so(text, about):
    clauses = synthesis_verifier._read(text).clauses()
    assert [" ".join(sorted(clause.named)) for clause in clauses] == about


@pytest.mark.parametrize(
    "ban, about",
    [
        ("The relay must not restart.", {"restart"}),
        ("The relay is not allowed to restart.", {synthesis_verifier._ENABLED, "restart"}),
        ("Restarting the relay is not allowed.", {synthesis_verifier._ENABLED, "restart"}),
        ("The relay is not enabled.", {synthesis_verifier._ENABLED, "relay"}),
    ],
)
def test_what_a_ban_is_about(ban, about):
    [clause] = synthesis_verifier._read(ban).clauses()
    assert clause.turned == about


@pytest.mark.parametrize(
    "text, newest, outdated",
    [
        ("The relay is on.", "The relay is disabled above 5 C.", True),
        ("The relay is on.", "The relay is off and it has a lock.", True),
        ("Restart the north relay.", "Restart the pump. The north relay is disabled.", True),
        ("The pump has no lock.", "The pump lacks a lock. The relay is off.", False),
        ("The disk is full.", "Do not use the disk unless the disk is full.", False),
    ],
)
def test_the_statements_decide_when_the_older_record_has_every_word_of_the_newest(text, newest, outdated):
    assert _outdated(text, f"{text} {newest}", newest) == outdated


# ------------------------------------------------------------------------------------- the other two checks --


@pytest.mark.parametrize(
    "text, source",
    [
        ("The relay must not restart on Sundays.", "The relay must restart on Sundays. The pump must not restart on Sundays."),
        ("The relay must restart.", "The relay runs on barn and the pump must restart. The relay must not restart."),
    ],
)
def test_a_statement_about_something_else_backs_no_contradiction(text, source):
    assert [p["kind"] for p in check_grounding(text, [source]).problems] == ["contradicts"]
    assert not check_merge(text, [source]).ok
    for sentence in source.split(". "):
        assert check_grounding(sentence.rstrip(".") + ".", [source]).ok


def test_a_statement_about_it_backs_the_whole_claim():
    source = "If the disk is full, the relay must restart on Mondays. Otherwise it must not restart on Mondays."
    assert check_grounding("The relay must not restart on Mondays.", [source]).ok


def test_a_condition_of_something_else_turns_no_condition_round():
    source = "The relay must restart. The pump must run if the disk is full."
    assert check_grounding("The relay must restart if the disk is not full.", [source]).ok


def test_many_conditions_are_too_many_pairs_and_do_not_take_minutes():
    """Each clause was counted, but not its conditions: 700 in one clause against 700 took one pair."""
    conditions = ", ".join(f"if relay {i} is not open" for i in range(700))
    text = f"{conditions}, restart the pump."
    for verdict in (check_grounding(text, [text]), check_freshness(text, [("The fan is not new.", 1), (text, 2)])):
        assert not verdict.ok and "pairs of clauses are too many" in verdict.reason


@pytest.mark.parametrize("ban", [False, True])
def test_long_statements_do_not_compare_each_word_with_each(monkeypatch, ban):
    """2,000 words that all begin alike took four million comparisons."""
    compared = 0
    real = synthesis_verifier._same_word

    def same_word(a, b):
        nonlocal compared
        compared += 1
        return real(a, b)

    monkeypatch.setattr(synthesis_verifier, "_same_word", same_word)
    words = " ".join(f"word{i}" for i in range(2000))
    newest = f"Never relay {words}." if ban else " ".join(f"Never open word{i}." for i in range(2000))
    assert not check_freshness(f"Relay {words}.", [("The fan is not new.", 1), (newest, 2)]).ok
    assert compared < 100_000


# ------------------------------------------------------------------------------ the size of all that is read --


@pytest.mark.parametrize("names", [["name " * 40_001], ["name"] * 50_001, ["The relay.", "x" * 200_000]])
def test_texts_that_only_give_names_count_in_the_size(names):
    verdict = check_grounding("Relay runs.", ["Relay runs."], names)
    assert not verdict.ok and "characters are too many to check" in verdict.reason and verdict.problems == ()


def test_every_check_counts_each_character_that_it_reads_once(monkeypatch):
    text, source, names = "Relay runs.", "The relay runs.", ["The relay", "Runs it?"]
    calls = [
        (lambda: check_grounding(text, [source], names), len(text + source + "".join(names))),
        (lambda: check_freshness(text, [(source, 1), (source, 2)]), len(text + source + source)),
        (lambda: check_merge(source, [text]), len(source + text)),
    ]
    for call, size in calls:
        monkeypatch.setattr(synthesis_verifier, "LONGEST", size)
        assert call().ok
        monkeypatch.setattr(synthesis_verifier, "LONGEST", size - 1)
        assert call().reason.startswith(f"{size} characters are too many")


def test_a_fact_too_long_to_compare_is_stored_whole():
    fact = "The relay runs. " + "The pump runs. " * 14_000
    assert "characters are too many" in _why_refused(fact, "The relay runs.", ["The pump runs."])


LONG = "How does AquaNet reach the relay? " * 7_000


@pytest.mark.parametrize("title, question", [(LONG, "Where is it?"), ("The relay", LONG), (LONG, LONG)])
def test_a_page_with_a_long_title_or_question_keeps_the_line_of_the_model(tmp_path, model, on, title, question):  # noqa: F811
    """The size is no fault of the sentence: the page would show the raw record from then on."""
    model.says = "The relay listens on port 9313."
    record = "The relay in the north greenhouse listens on port 9313."
    report, page = _refresh(_page_about(tmp_path / "m.db", [(record, FIRST)], title, question))
    assert _line(page) == model.says and report["llm_bullets_rejected"] == []


def test_a_title_that_fits_is_read_to_its_end_beside_a_short_record(tmp_path, model, on):  # noqa: F811
    model.says = "The relay of Greenhouse-4 listens on port 9313."
    title = "All that the owner of the farm wrote about the relay in Greenhouse-4"
    report, page = _refresh(_page_about(tmp_path / "m.db", [("The relay listens on port 9313.", FIRST)], title, "Where?"))
    assert _line(page) == model.says and report["llm_bullets_rejected"] == []


def test_what_does_not_fit_is_cut_between_two_words_and_the_name_of_the_entity_stays():
    cut = living_pages._cut_to_fit
    assert cut(["relay-port", "The relay", "Where is it?"], 31) == ["relay-port", "The relay", "Where is it?"]
    assert cut(["relay-port", "The relay", "Where is it?"], 30) == ["relay-port", "The relay", "Where is"]
    assert cut(["relay-port", "Theoretical"], 15) == ["relay-port", ""]
    assert cut(["relay-port", "The relay"], -3) == ["", ""]


# ------------------------------------------------------------------------------------------------ on the page --

MUST, MUST_NOT = "The relay must restart.", "The relay must not restart."


@pytest.mark.parametrize("says, ends", [(MUST, MUST_NOT), (MUST_NOT, MUST)])
@pytest.mark.parametrize("joined", ["{0} {1}", "{1} {0}"], ids=["other clause behind", "other clause before"])
def test_the_page_dates_a_line_that_the_newest_record_turns_round(tmp_path, model, on, says, ends, joined):  # noqa: F811
    model.says = says
    older = joined.format(says, ends.replace("relay", "pump"))
    report, page = _refresh(_wiki(tmp_path / "m.db", [(older, FIRST), (ends, LATER)]))
    assert _line(page) == f"{says} (as of 2026-03-01 08:00; newer note of 2026-04-10 08:00: {ends})"
    assert report["llm_bullets_rejected"] == []


def test_the_page_does_not_date_a_line_that_still_holds(tmp_path, model, on):  # noqa: F811
    model.says = MUST
    older, newest = f"{MUST} The pump must not restart. The fan is new.", f"{MUST} The pump must not restart."
    _, page = _refresh(_wiki(tmp_path / "m.db", [(older, FIRST), (newest, LATER)]))
    assert _line(page) == MUST
