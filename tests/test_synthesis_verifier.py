"""synthesis_verifier.py and the two places that call it: the wiki pages and the fact store. The strategies of
the distiller are not checked, and the tests show that the switch leaves them alone. The texts that the module
judges are in synthesis_cases.py.

The wiring tests run the real functions. Only the model is replaced: by a local server that answers like
ollama, or by a function with a fixed answer. With the switch off, each place must return what it returned
before the check existed: BEFORE was recorded with the same scenarios from the code without the check.

Gaps / not covered: no test reaches a real model. How the rules fare on sentences that they had never seen
was measured apart from this suite; the numbers are in the docstring of synthesis_verifier.py.
"""

import ast
import asyncio
import http.server
import json
import os
import re
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

import living_pages
import synthesis_cases as cases
import synthesis_verifier
from atommem import embedder, fact_verification
from atommem import tools as fact_tools
from knowledge_wiki_tools import register_knowledge_wiki_tools
from memory_db_service import MemoryDatabase
from neural_controller import rlm_distiller
from synthesis_verifier import SWITCH, Verdict, check_freshness, check_grounding, check_merge, guard_enabled

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ops"))
import lifecycle_run  # noqa: E402

TRUE = cases.FAITHFUL + cases.FROM_MODEL
FALSE = [
    (kind, row[0], row[1], (row[2] if len(row) > 2 else row[0]).rstrip("."))
    for kind in ("not_in_sources", "contradicts", "unsupported")
    for row in getattr(cases, kind.upper())
]
PORT = "The relay listens on port 9313."


@pytest.fixture(autouse=True)
def _switch_is_off(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)


# ---------------------------------------------------------------- what the checks accept and refuse --


@pytest.mark.parametrize("text, records", TRUE)
def test_a_faithful_text_is_accepted(text, records):
    assert check_grounding(text, records) == Verdict(True)


@pytest.mark.parametrize("kind, text, records, named", FALSE)
def test_a_false_text_is_refused_and_the_false_words_are_named(kind, text, records, named):
    verdict = check_grounding(text, records)
    assert not verdict.ok
    assert named in [p["text"].rstrip(".") for p in verdict.problems if p["kind"] == kind]
    assert all(repr(p["text"]) in verdict.reason for p in verdict.problems)


@pytest.mark.parametrize("text, records", cases.PASSES)
def test_the_known_gaps_are_still_gaps(text, records):
    """The docstring of the module names these. A rule that closes one belongs there too."""
    assert check_grounding(text, records).ok


@pytest.mark.parametrize("text, timed", cases.FRESH)
def test_a_text_that_says_what_the_newest_record_says_is_accepted(text, timed):
    assert check_freshness(text, timed) == Verdict(True)


@pytest.mark.parametrize("text, timed", cases.STALE + cases.NOT_SHOWN)
def test_a_text_that_cannot_be_shown_to_be_current_is_not_ok(text, timed):
    """This holds every outdated text, and also true ones in other words."""
    verdict = check_freshness(text, timed)
    assert not verdict.ok
    assert {p["kind"] for p in verdict.problems} == {"outdated"}
    assert "the newest record" in verdict.reason


@pytest.mark.parametrize("text, records, superseded", [(*row, ())[:3] for row in cases.MERGED])
def test_a_merge_that_keeps_every_fact_is_accepted(text, records, superseded):
    assert check_merge(text, records, superseded) == Verdict(True)


@pytest.mark.parametrize("text, records, superseded, lost", cases.LOST)
def test_a_merge_that_drops_or_turns_a_fact_is_refused_and_names_it(text, records, superseded, lost):
    verdict = check_merge(text, records, superseded)
    assert not verdict.ok
    assert {p["text"]: p["kind"] for p in verdict.problems} == lost


@pytest.mark.parametrize(
    "text, records",
    [
        ("The relay answers only on 127.0.0.1, port 9400.", ["The relay listens on 127.0.0.1:9400 since May. Before that it used port 9313."]),
        ("Copies run at 02:15 and 14:15 every day.", ["Copies now run twice a day, at 02:15 and 14:15. Before that a day had one, at 02:15."]),
    ],
)
def test_a_number_may_stand_with_other_words_than_in_the_record(text, records):
    assert check_grounding(text, records) == Verdict(True)


BANS = ["Do not restart the uploader during the day.", "A restart of the uploader needs a ticket."]


@pytest.mark.parametrize(
    "merged, ok",
    [
        ("Do not restart the uploader during the day; a restart of the uploader needs a ticket.", True),
        ("A restart of the uploader needs a ticket.", False),
        ("A restart of the uploader during the day needs a ticket.", False),
        ("The uploader can be restarted during the day. A restart of the uploader needs a ticket.", False),
    ],
)
def test_a_ban_must_survive_a_merge(merged, ok):
    assert check_merge(merged, BANS).ok is ok


@pytest.mark.parametrize(
    "value",
    ["127.0.0.1:9313", "35 minutes", "214 GB", "14", "8", "/mnt/shed/backup", "2026-09-30", "gate.farm.internal",
     "4f9c2e7ab1", "~/.ssh/barn_ed25519", "--legacy", "3.8.1", "FARM_TELEMETRY", "24.5 C", "1.2"],
)  # fmt: skip
def test_each_exact_value_of_the_records_must_survive_a_merge(value):
    records = [cases.RELAY, cases.COPY, cases.CERT, cases.LOGIN, cases.SCRIPTS, cases.TELE, cases.HEAT, cases.ALARM]
    merged = "\n\n".join(records)
    assert check_merge(merged, records).ok
    without = re.sub(rf"(?<![\w.]){re.escape(value)}(?![\w.]*\w)", "it", merged, count=1)
    assert without != merged
    verdict = check_merge(without, records)
    assert not verdict.ok and value in [p["text"] for p in verdict.problems if p["kind"] == "dropped"]


# -------------------------------------------------------------------------------- how a text is written --


@pytest.mark.parametrize(
    "words",
    ["rotates rotation rotated", "stopped stopping stops", "passes passed passing pass", "needs needed", "retries retry retried",
     "settings setting set", "copies copied copy", "daily day days", "placement placed", "automatic automatically",
     "manually hand", "removal removed", "installer installed", "exposure exposed", "mixes mixed", "ran running run", "tie ties"],
)  # fmt: skip
def test_the_forms_of_a_word_are_one_word(words):
    stems = [synthesis_verifier._stem(word) for word in words.split()]
    assert all(synthesis_verifier._same_word(a, b) for a in stems for b in stems), stems


@pytest.mark.parametrize(
    "words",
    ["login log", "contract contrast", "node node17", "port part", "bus busy", "day data", "need nee", "stop start", "ads adds"],
)
def test_words_that_look_alike_are_two_words(words):
    a, b = map(synthesis_verifier._stem, words.split())
    assert not synthesis_verifier._same_word(a, b)
    assert not synthesis_verifier._same_word(b, a)


def _wrapped(width):
    def wrap(text):
        lines = (textwrap.fill(line, width, break_long_words=False, break_on_hyphens=False) for line in text.split("\n"))
        return "\n".join(lines)

    return wrap


def _typographic(text):
    """Curly quotes, hyphens that keep a line together, and one space that does."""
    text = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", text)
    return text.replace("'", "\u2019").replace("-", "\u2011").replace(" ", "\u00a0", 1)


NOTATIONS = {
    "entry of a list, in bold": lambda text: text if "\n" in text or "*" in text else f"- **{text}**",
    "no full stop, blank lines": lambda text: f"\n\n{text.rstrip('.')}  \n",
    "typographic marks": _typographic,
    "below a heading": lambda text: f"## Status\n\n{text}",
    "lines of 72 characters": _wrapped(72),
    "lines of 100 characters": _wrapped(100),
}


@pytest.mark.parametrize("notation", NOTATIONS)
def test_markup_typography_and_line_breaks_do_not_change_a_verdict(notation):
    write = NOTATIONS[notation]
    wrong = []
    for text, records, expected in [(*row[:2], True) for row in TRUE] + [(*row[1:3], False) for row in FALSE]:
        for verdict in (check_grounding(write(text), records), check_grounding(text, [write(r) for r in records])):
            if verdict.ok != expected:
                wrong.append((text, verdict.reason))
    assert wrong == []


# ----------------------------------------------------------------------------- which record is the newer --

OLD, NEW = "The watering run starts at 02:15.", "The watering run starts at 03:40."


@pytest.mark.parametrize(
    "early, late",
    [
        ("2026-03-01", "2026-05-20"),
        ("2026-03-01 10:00:00", "2026-03-01 10:00:01"),  # as SQLite writes it
        ("2026-03-01T10:00:00Z", "2026-03-01T12:30:00+02:00"),
        ("2026-03-01T12:30:00+04:00", "2026-03-01T10:00:00"),  # a time without a zone is UTC
        (date(2026, 3, 1), date(2026, 3, 2)),
        (date(2026, 3, 1), "2026-03-01T00:00:01Z"),
        (datetime(2026, 3, 1, 1, tzinfo=timezone(timedelta(hours=4))), datetime(2026, 3, 1)),
        (1, 2.5),
    ],
)
def test_the_timestamps_tell_which_record_is_the_newer(early, late):
    for records in ([(OLD, early), (NEW, late)], [(NEW, late), (OLD, early)]):
        assert check_freshness(NEW, records).ok
        assert not check_freshness(OLD, records).ok


def test_without_any_timestamp_the_order_tells_which_record_is_the_newer():
    assert check_freshness(NEW, [(OLD, None), (NEW, None)]).ok
    assert not check_freshness(OLD, [(OLD, None), (NEW, None)]).ok
    assert check_freshness(OLD, [(NEW, None), (OLD, None)]).ok


def test_records_of_the_same_moment_do_not_replace_each_other():
    for text in (OLD, NEW):
        assert check_freshness(text, [(OLD, "2026-03-01"), (NEW, "2026-03-01")]).ok


CHANGES = [  # (what the older record says, what the newer one says); no word is common to all of the newer ones
    ("{S} is {a}.", "{S} is {b}."),
    ("{S} is {a}.", "{S} is now {b}."),
    ("{S} is {a}.", "{S} was set to {b}."),
    ("{S} is {a}.", "{S} was changed from {a} to {b}."),
    ("{S} is {a}.", "Changed {s} from {a} to {b}."),
    ("{S} is {a}.", "New value of {s}: {b}."),
    ("{S} is {a}.", "{S} is no longer {a} but {b}."),
    ("{S} is {a}.", "{b} replaced {a} as {s}."),
    ("{S} is {a}.", "We agreed on {b} for {s}."),
    ("{S} is {a}.", "{a} turned out to be wrong for {s}, use {b}."),
    ("{S}: {a}.", "{S}: {b}."),
    ("{S}: {a}.", "{S}: {b} (was {a})."),
    ("{S}: {a}.", "{S}: {a} -> {b}."),
    ("{S} = {a}", "{S} = {b}"),
]
VALUES = [
    ("the port of the relay", "9313", "9400"), ("the pause between two runs", "300 s", "60 s"), ("the host of the relay", "barn", "loft"),
    ("the start of the watering run", "02:15", "03:40"), ("the keeper of the antenna", "Marit", "Jonas"),
]  # fmt: skip


@pytest.mark.parametrize("older, newer", CHANGES)
def test_an_old_value_is_not_taken_for_the_current_one_however_the_change_was_told(older, newer):
    for s, a, b in VALUES:
        known, now, line = (t.format(S=s[0].upper() + s[1:], s=s, a=a, b=b) for t in (older, newer, "{S} is {a}."))
        for text in (known, line):
            assert not check_freshness(text, [(known, "2026-01-10"), (now, "2026-04-02")]).ok, (text, now)


# ----------------------------------------------------------------------------- input that cannot be judged --


@pytest.mark.parametrize(
    "check, arguments, reason",
    [
        (check_grounding, (None, [PORT]), "candidate_text is not a text"),
        (check_grounding, (PORT.encode(), [PORT]), "candidate_text is not a text"),
        (check_grounding, ("", [PORT]), "candidate_text holds no content"),
        (check_grounding, (" \n... ---", [PORT]), "candidate_text holds no content"),
        (check_grounding, ("It is what it is.", [PORT]), "candidate_text holds no content"),
        (check_grounding, (PORT, None), "source_texts is not a sequence"),
        (check_grounding, (PORT, PORT), "source_texts is not a sequence"),
        (check_grounding, (PORT, []), "source_texts is empty"),
        (check_grounding, (PORT, [PORT, None]), "source_texts holds something that is not a text"),
        (check_grounding, (PORT, ["", " \n"]), "source_texts holds no content"),
        (check_freshness, ("", [(PORT, 1)]), "candidate_text holds no content"),
        (check_freshness, (PORT, None), "timestamped_sources is not a sequence"),
        (check_freshness, (PORT, []), "timestamped_sources is empty"),
        (check_freshness, (PORT, [PORT]), "not a (text, timestamp) pair"),
        (check_freshness, (PORT, [7]), "not a (text, timestamp) pair"),
        (check_freshness, (PORT, [(PORT, 1, 2)]), "not a (text, timestamp) pair"),
        (check_freshness, (PORT, [(None, 1)]), "timestamped_sources holds something that is not a text"),
        (check_freshness, (PORT, [(PORT, None), (PORT, 1)]), "unreadable timestamp None"),
        (check_freshness, (PORT, [(PORT, "yesterday")]), "unreadable timestamp 'yesterday'"),
        (check_freshness, (PORT, [(PORT, float("nan"))]), "unreadable timestamp nan"),
        (check_freshness, (PORT, [(PORT, True)]), "unreadable timestamp True"),
        (check_freshness, (PORT, [(PORT, 10**400)]), "too large"),
        (check_freshness, (PORT, [("Bread needs flour.", 1)]), "nothing in common"),
        (check_merge, ("", [PORT]), "merged_text holds no content"),
        (check_merge, (PORT, []), "source_texts is empty"),
        (check_merge, (PORT, [PORT], [0]), "no source is left that must survive"),
        (check_merge, (PORT, [PORT, " \n"], [0]), "no source is left that must survive"),
        (check_merge, (PORT, [PORT], [1]), "superseded must hold positions"),
        (check_merge, (PORT, [PORT], [-1]), "superseded must hold positions"),
        (check_merge, (PORT, [PORT], 0), "superseded must hold positions"),
        (check_merge, (PORT, [PORT], ["0"]), "superseded must hold positions"),
    ],
)
def test_input_that_cannot_be_judged_is_refused_and_says_why(check, arguments, reason):
    verdict = check(*arguments)
    assert not verdict.ok and reason in verdict.reason and verdict.problems == ()


def test_a_text_that_would_take_too_long_is_refused(monkeypatch):
    monkeypatch.setattr(synthesis_verifier, "LONGEST", 2 * len(PORT))
    assert check_grounding(PORT, [PORT]).ok
    for verdict in (
        check_grounding(PORT, [PORT, " "]),
        check_freshness(PORT, [(PORT, 1), (" ", 2)]),
        check_merge(PORT + " ", [PORT]),
    ):
        assert not verdict.ok and verdict.reason == "63 characters are too many to check (the limit is 62)"


@pytest.mark.parametrize(
    "text",
    ["... --- !!!", "a", "7", "\x00\x01 a\x02b", "\ue0005\ue001 x \ue004", "`a \"b 'c `d", "**a *b __c ***", "((([[[{{{ a",
     "\U0001f600 done", "\u0420\u0435\u043b\u0435 9313", "\u0663\u0664 copies", "10\u00b2 copies \u00bd", "//// /// a//b",
     "a:b:c ::: 1:2:3:4 99:99", "1.2.3.4.5.6 . .. 1..2", "-5 -- - -x ---", "2026-00-00 2026-13-45 32 May 0", "nan inf 1e999",
     "$5 5$ $ \u20ac", "off off on not not not", '{"a": [1, {"b": null}]}', "<a> <b>/<c>", '9313" is the port" of a',
     "Restart relay_2 s after 5 s", "between and", "above above 5", "at most at least more than", "-- a", "1.", "12:00 pm am", "?",
     "a" * 20_000, "9" * 5_000, "*a " * 5_000, "not a " * 3_000, "\n" * 20_000 + "a"],
    ids=lambda text: ascii(text[:24]),
)  # fmt: skip
def test_awkward_input_is_judged_and_never_raises(text):
    for verdict in (
        check_grounding(text, [PORT]),
        check_grounding(PORT, [text]),
        check_freshness(text, [(text, 1), (PORT, 2)]),
        check_merge(PORT, [text, PORT]),
        check_merge(text, [PORT]),
    ):
        assert verdict.ok is (verdict.reason is None)


def test_a_text_with_too_many_clauses_is_refused(monkeypatch):
    monkeypatch.setattr(synthesis_verifier, "MOST_PAIRS", 6)
    ban, two = "Never open valve 3.", "Open valve 3. Open valve 4."
    assert check_grounding("Open valve 4.", [ban, two]).ok
    assert "too many" not in (check_grounding(two, [ban, two]).reason or "")
    for verdict in (check_grounding(f"{two} {ban}", [ban, two]), check_merge(f"{two} {ban}", [ban, two])):
        assert not verdict.ok and verdict.reason == "9 pairs of clauses are too many to compare (the limit is 6)"


def _ports(size, state):
    return ", ".join(f"port {n} {state}" for n in range(1000, 9000))[:size]


LONG_INPUT = {  # shapes that took 14 seconds to minutes, and up to 1.3 GB, before the number of comparisons had a limit
    "a merge of two lists": lambda: check_merge(f"{_ports(8_700, 'open')}\n\n{_ports(8_700, 'closed')}", [_ports(8_700, "open")]),
    "a merge of two lists without an end": lambda: check_merge(
        ", ".join(f"port {n} is open" for n in range(20_000)), [", ".join(f"port {n} is closed" for n in range(20_000))]
    ),
    "a line, and a list of closed ports": lambda: check_grounding("Port 1007 is open.", [_ports(48_000, "is closed")]),
    "a line, and a status line for each day": lambda: check_freshness(
        "The relay restarted at 14:05 and the queue holds 14 jobs.",
        [(f"relay restarted at {d % 24:02d}:{d % 60:02d}, queue {d % 97} jobs, disk {40 + d % 55}%", d) for d in range(900)],
    ),
    "a line, and two lists": lambda: check_freshness("Port 1007 is open.", [(_ports(24_000, "open"), 1), (_ports(24_000, "closed"), 2)]),
    "one ban many times, and a record of other bans": lambda: check_grounding(
        "Never open valve 3. " * 4_000, ["Open valve 3. " + "Never paint wall 4. " * 4_000]
    ),
    "a long text, and a long record": lambda: check_grounding(_ports(24_000, "is not open"), [_ports(24_000, "is open")]),
}


@pytest.mark.parametrize("shape", LONG_INPUT)
def test_a_check_ends_soon(shape):
    started = time.process_time()
    LONG_INPUT[shape]()
    assert time.process_time() - started < 4


# ---------------------------------------------------------------------------------- the module as a whole --


def test_a_verdict_can_be_stored_as_json():
    verdict = check_grounding("The relay listens on port 9999.", [PORT])
    assert json.loads(json.dumps(verdict.as_dict())) == {
        "ok": False,
        "reason": "not in sources: '9999'",
        "problems": [{"kind": "not_in_sources", "text": "9999"}],
    }


def test_a_verdict_does_not_depend_on_the_order_of_a_set():
    """Python orders the words of a set differently in each process, unless the seed is fixed."""
    code = (
        "import json, synthesis_cases as c, synthesis_verifier as v\n"
        "false = c.NOT_IN_SOURCES + c.CONTRADICTS + c.UNSUPPORTED\n"
        "print(json.dumps([v.check_grounding(*row[:2]).reason for row in false]"
        " + [v.check_freshness(*row).reason for row in c.STALE] + [v.check_merge(*row[:3]).reason for row in c.LOST]))"
    )
    folders = os.pathsep.join(str(Path(m.__file__).parent) for m in (synthesis_verifier, cases))
    said = {
        subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": folders, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        ).stdout
        for seed in ("1", "2", "3")
    }  # fmt: skip
    assert len(said) == 1 and len(json.loads(said.pop())) == len(FALSE) + len(cases.STALE) + len(cases.LOST)


def test_the_module_can_reach_no_network_no_file_and_no_model():
    tree = ast.parse(Path(synthesis_verifier.__file__).read_text())
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= {"__future__", "os", "re", "unicodedata", "collections.abc", "dataclasses", "datetime", "typing"}
    used = {f"{n.value.id}.{n.attr}" for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    assert {name for name in used if name.startswith("os.")} == {"os.environ"}
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"open", "exec", "eval", "compile", "__import__"}


@pytest.mark.parametrize(
    "value, on",
    [(None, False), ("", False), ("0", False), ("off", False), ("no", False), ("false", False), ("2", False),
     ("1", True), ("true", True), ("Yes", True), (" ON ", True)],
)  # fmt: skip
def test_the_switch(monkeypatch, value, on):
    if value is not None:
        monkeypatch.setenv("EM_SYNTHESIS_GUARD", value)  # the name that ops/README_LIFECYCLE.md gives
    assert guard_enabled() is on


# ----------------------------------------------------------------- the model's line on a living wiki page --

NOTE = "The relay in the north greenhouse listens on port 9313 and must not run without a filter."
MOVED = "The relay in the north greenhouse was moved to port 9400."
FIRST, LATER, LATEST = "2026-03-01 08:00:00", "2026-04-10 08:00:00", "2026-05-20 08:00:00"
WRONG = "The relay in the north greenhouse listens on port 9999."


class _Ollama(http.server.BaseHTTPRequestHandler):
    """Answers like ollama: the same vector for each text, and what the test says for each chat."""

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            answer = {"embeddings": [[1.0, 0.0] for _ in request["input"]]}
        else:
            self.server.asked += 1
            answer = {"message": {"content": self.server.says}}
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def model(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    server.says, server.asked, server.url = "", 0, f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("EM_DISTILL_OLLAMA_URL", server.url)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


class _Tools:
    """Stands in for the MCP server: keeps the functions that a register_... call offers as tools."""

    def __init__(self, register, db):
        self.named = {}
        register(self, str(db))

    def tool(self, *_, **__):
        return lambda function: self.named.setdefault(function.__name__, function)


def _wiki(db, observations, name="relay-port"):
    """A page, and a new record that is not on it yet."""
    with closing(sqlite3.connect(db)) as con:
        con.executescript(
            """
            CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT DEFAULT 'semantic',
                                   created_at TEXT DEFAULT '2026-03-01 08:00:00', archived_at TEXT, superseded_by INTEGER,
                                   valid_until TEXT);
            CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT, created_at TEXT);
            CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
            """
        )
    living_pages.upsert_living_page(
        db, slug="farm/relay", folder="/farm", title="The relay of Greenhouse-4", question="How does AquaNet reach it?",
        sections=[{"heading": "Overview", "blocks": [{"markdown": "The relay connects the probes.", "based_on": []}]}],
    )  # fmt: skip
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO entities (id, name, entity_type) VALUES (1, ?, 'project')", (name,))
        con.executemany("INSERT INTO observations (entity_id, content, created_at) VALUES (1, ?, ?)", observations)
        con.execute("INSERT INTO entity_visibility VALUES (1, 'cluster')")
    return db


def _refresh(db, **options):
    """What the MCP tool living_page_refresh returns, and the page behind it."""
    tool = _Tools(register_knowledge_wiki_tools, db).named["living_page_refresh"]
    report = asyncio.run(tool(slug="farm/relay", use_llm=True, **options))
    return report, living_pages.get_living_page(db, "farm/relay")["rendered_markdown"]


def _line(page):
    return re.search(r"- \*\*relay-port\*\* \(\d{4}-\d\d-\d\d\): (.*)", page)[1]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")


@pytest.mark.parametrize(
    "says",
    [
        "The relay in the north greenhouse uses port 9313 and may not run without a filter.",
        "The relay of Greenhouse-4 listens on port 9313.",  # the name is in the title of the page
        "AquaNet reaches the relay on port 9313.",  # in its question
        "relay-port: the relay listens on 9313.",  # in the name of the record
    ],
)
def test_a_page_gets_a_faithful_line_of_the_model(tmp_path, model, on, says):
    model.says = says
    report, page = _refresh(_wiki(tmp_path / "m.db", [(NOTE, FIRST)]))
    assert _line(page) == says
    assert report["llm_bullets_used"] == 1 and report["llm_bullets_rejected"] == []


@pytest.mark.parametrize(
    "says, named",
    [
        (WRONG, "9999"),
        ("The relay in the north greenhouse reads its port from /etc/relay/port.toml.", "/etc/relay/port.toml"),
        ("The relay in the north greenhouse may run without a filter.", "may run without a filter"),
        ("An external contractor guarantees weekly maintenance of the relay.", "external contractor"),
    ],
)
def test_a_page_gets_the_record_itself_in_place_of_a_false_line_of_the_model(tmp_path, model, on, says, named):
    model.says = says
    report, page = _refresh(_wiki(tmp_path / "m.db", [(NOTE, FIRST)]))
    assert _line(page) == NOTE and says not in page
    assert report["llm_bullets_used"] == 0
    [refused] = report["llm_bullets_rejected"]
    assert (refused["slug"], refused["entity"], refused["text"]) == ("farm/relay", "relay-port", says)
    assert named in refused["reason"]


@pytest.mark.parametrize(
    "others",
    [
        [],
        [("The old relay used port 9200.", "2026-02-01 08:00:00")],  # written earlier, and added later
        [("The relay was seen on Monday.", FIRST)],  # written together with the first one
        [(NOTE, LATER)],  # said again
    ],
    ids=["one record", "an earlier one", "of the same moment", "said again"],
)
def test_a_line_that_nothing_later_can_have_replaced_stands_without_a_date(tmp_path, model, on, others):
    model.says = WRONG
    _, page = _refresh(_wiki(tmp_path / "m.db", [(f"{NOTE}\nIt is grey.", FIRST), *others]))
    assert _line(page) == NOTE


@pytest.mark.parametrize("says, line", [("The relay in the north greenhouse uses port 9313.", None), ("", NOTE), (WRONG, NOTE)])
def test_the_last_record_in_time_stands_beside_the_line(tmp_path, model, on, says, line):
    """The model sees only the first observation. Time counts, whatever the order in the table."""
    model.says = says
    observations = [(NOTE, FIRST), (MOVED, LATEST), (MOVED.replace("9400", "9350"), LATER)]
    report, page = _refresh(_wiki(tmp_path / "m.db", observations))
    assert _line(page) == f"{line or says} (as of 2026-03-01 08:00; 2 newer notes, the last of 2026-05-20 08:00: {MOVED})"
    assert len(report["llm_bullets_rejected"]) == (says == WRONG) and report["llm_bullets_used"] == (says not in (WRONG, ""))


def test_the_model_is_checked_against_the_record_that_it_saw(tmp_path, model, on):
    """A value of a later record is no evidence for a sentence about the first one."""
    model.says = "The relay in the north greenhouse listens on port 9400."
    report, page = _refresh(_wiki(tmp_path / "m.db", [(NOTE, FIRST), (MOVED, LATER)]))
    assert _line(page).startswith(f"{NOTE} (as of ") and "9400" in report["llm_bullets_rejected"][0]["reason"]


REPORTS = [  # (a note, what the model makes of it, a later note that replaces it)
    ("The relay runs on the host barn.", "The relay is hosted on barn.", "Changed the host of the relay from barn to loft."),
    ("Relay port: 9313.", "The port of the relay is 9313.", "Relay port: 9400."),
    ("The spare antenna is kept by Marit.", "Marit keeps the spare antenna.", "Jonas took the spare antenna over from Marit."),
    ("Ticket 881 is open, we wait for the maker of the valve.", "Ticket 881 waits for the maker of the valve.", "The maker sent the valve and ticket 881 is closed."),
    ("The camera in the shed is out of order.", "The camera in the shed does not work.", "The camera in the shed was repaired."),
    ("The watering run is planned for 12 June.", "The watering run is planned for 12 June.", "The watering run slips to 26 June."),
]  # fmt: skip


@pytest.mark.parametrize("note, says, later", REPORTS)
def test_a_line_that_a_later_note_may_have_replaced_is_dated_and_the_later_note_stands_beside_it(tmp_path, model, on, note, says, later):
    model.says = says
    _, page = _refresh(_wiki(tmp_path / "m.db", [(note, FIRST), (later, LATEST)]))
    assert _line(page) == f"{says} (as of 2026-03-01 08:00; newer note of 2026-05-20 08:00: {later})"


def test_a_long_history_and_a_note_without_a_date_leave_the_line_on_the_page(tmp_path, model, on):
    """Both could not be judged before, and the page then showed the newest note alone, whatever it was about."""
    model.says = "The relay in the north greenhouse uses port 9313."
    weeks = [(f"Week {w}: all lamps are green. " + "The visit took an hour. " * 38, f"2026-04-{w % 28 + 1:02d} 08:00:00") for w in range(58)]
    assert sum(len(text) for text, _ in weeks) > 50_000
    _, page = _refresh(_wiki(tmp_path / "long.db", [(NOTE, FIRST), *weeks]))
    assert _line(page).startswith(f"{model.says} (as of 2026-03-01 08:00; 58 newer notes, the last of 2026-04-28 08:00: Week ")
    _, page = _refresh(_wiki(tmp_path / "undated.db", [(NOTE, None), ("The relay was painted green.", LATER)]))
    assert _line(page) == f"{model.says} (undated; newer note of 2026-04-10 08:00: The relay was painted green.)"


def test_what_a_model_wrote_before_is_no_evidence_for_a_page(tmp_path, model, on):
    model.says = WRONG
    report, page = _refresh(_wiki(tmp_path / "m.db", [(NOTE, FIRST), (" [Context: The relay uses port 9999.]", LATER)]))
    assert _line(page) == NOTE and len(report["llm_bullets_rejected"]) == 1


def test_a_record_without_observations_backs_nothing(tmp_path, model, on):
    model.says = "relay-port reaches AquaNet."
    report, page = _refresh(_wiki(tmp_path / "m.db", []))
    assert re.search(r"(?m)^- \*\*relay-port\*\* \(\d{4}-\d\d-\d\d\)$", page) and len(report["llm_bullets_rejected"]) == 1


def test_a_long_record_is_cut_between_two_words(tmp_path, model, on):
    note = "The relay counts " + "drops " * 35 + "or up to 1234567 and then starts again."
    assert note[:240].endswith("1234")
    _, page = _refresh(_wiki(tmp_path / "m.db", [(note, FIRST)]))
    assert _line(page).endswith("up to ...")


def test_a_later_record_with_a_secret_or_of_another_network_does_not_reach_a_page(tmp_path, model, on):
    secret = "sk" + "-" + "syntheticKeyValue1234567890"
    _, page = _refresh(_wiki(tmp_path / "a.db", [(NOTE, FIRST), (f"{MOVED} Its token is {secret}.", LATER)]))
    assert MOVED in _line(page) and secret not in page
    other = living_pages._REFRESH_CFGI_RE.pattern.replace(r"\b", "")  # the word that keeps a record off every page
    _, page = _refresh(_wiki(tmp_path / "b.db", [(NOTE, FIRST), (f"The relay was seen in the {other} network.", LATER)]))
    assert "relay-port" not in page


def test_the_reason_for_a_refusal_quotes_no_secret(tmp_path, model, on):
    secret = "sk" + "-" + "syntheticKeyValue1234567890"
    model.says = "The relay does not use port 9313 with a token."
    report, _ = _refresh(_wiki(tmp_path / "m.db", [(f"The relay uses port 9313 with the token {secret}.", FIRST)]))
    [refused] = report["llm_bullets_rejected"]
    assert "the source says: The relay uses port 9313 with the token" in refused["reason"]
    assert secret not in json.dumps(report)


def test_a_dry_run_asks_no_model_and_checks_nothing(tmp_path, model, on):
    report, page = _refresh(_wiki(tmp_path / "m.db", [(NOTE, FIRST)]), dry_run=True)
    assert model.asked == 0 and "llm_bullets_rejected" not in report and "relay-port" not in page


# ------------------------------------------------------------------------------ the strategies of the model --

MISSING = "ModuleNotFoundError: No module named 'valves'"
STRATEGY = {
    "title": "Use the pytest of the project",
    "trigger_pattern": "pytest fails with ModuleNotFoundError",
    "strategy_steps": ["Run .venv/bin/pytest instead of pytest"],
    "anti_pattern": "Calling the pytest of the system",
    "confidence": 0.9,
}
WRONG_STEP = {"strategy_steps": ["Run .venv/bin/pytest --forked instead of pytest"]}


def _outcomes(db):
    """Three sessions in which a command failed and another one helped."""
    with closing(sqlite3.connect(db)) as con, con:
        con.execute(
            """
            CREATE TABLE action_outcomes (
                action_id INTEGER PRIMARY KEY, session_id TEXT, action_type TEXT DEFAULT 'command_execution',
                action_description TEXT, action_context TEXT DEFAULT 'Bash', outcome_category TEXT, success_score REAL,
                actual_result TEXT, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, metadata TEXT DEFAULT '{}')
            """
        )
        for session in ("s1", "s2", "s3"):
            con.executemany(
                "INSERT INTO action_outcomes (session_id, action_description, outcome_category, success_score, actual_result)"
                " VALUES (?, ?, ?, ?, ?)",
                [(session, "pytest tests/test_valves.py --lf", "failure", 0.0, MISSING),
                 (session, ".venv/bin/pytest tests/test_valves.py", "success", 1.0, "all passed")],
            )  # fmt: skip
    return db


def _distill(db, answer, **options):
    return rlm_distiller.run_distillation(
        db_path=db, apply=True, subcall_fn=lambda url, model, prompt: json.dumps(STRATEGY | answer), **options
    )


def _stored_strategies(db):
    with closing(sqlite3.connect(db)) as con:
        if con.execute("SELECT 1 FROM sqlite_master WHERE name = 'distilled_strategies'").fetchone():
            return [title for (title,) in con.execute("SELECT title FROM distilled_strategies")]
    return []


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"trigger_pattern": "testing_pytest:pytest fails"},  # the prompt gives the signature of the cluster
        {"anti_pattern": "Calling pytest --lf without the environment"},  # the command that failed
        {"strategy_steps": ["Prefer the tools of a virtual environment over globally installed ones"]},  # general advice
    ],
)
def test_a_strategy_that_the_episodes_back_is_stored(tmp_path, on, answer):
    db = _outcomes(tmp_path / "m.db")
    report = _distill(db, answer)
    assert report["ok"] and report["strategies_persisted"] == 1 and "ungrounded_strategies" not in report
    assert _stored_strategies(db) == [STRATEGY["title"]]


@pytest.mark.parametrize(
    "answer, named",
    [
        (WRONG_STEP, "--forked"),
        ({"title": "Set PYTEST_ADDOPTS for the project"}, "PYTEST_ADDOPTS"),
        ({"trigger_pattern": "pytest fails with exit code 137"}, "137"),
        ({"anti_pattern": "Calling /usr/local/bin/pytest"}, "/usr/local/bin/pytest"),
        ({"strategy_steps": ["Run .venv/bin/pytest up to 3 times"]}, "3 times"),  # three sessions are no source for that
    ],
)
def test_the_switch_does_not_check_a_strategy_even_with_a_made_up_value(tmp_path, monkeypatch, answer, named):
    """A known gap: a check of values lost more right strategies than wrong ones, so the distiller has none."""
    reports = []
    for switch in ("0", "1"):
        monkeypatch.setenv(SWITCH, switch)
        db = _outcomes(tmp_path / f"{switch}.db")
        report = _distill(db, answer)
        assert _stored_strategies(db) == [(STRATEGY | answer)["title"]]
        assert named in json.dumps(report["strategies"])
        assert report["ok"] and report["subcall_errors"] == []
        reports.append(json.dumps(report, sort_keys=True).replace(str(db), "DB"))
    assert reports[0] == reports[1]


@pytest.mark.parametrize(
    "steps",
    [
        ["1. Activate the environment of the project", "2. Run .venv/bin/pytest"],
        ["1) Activate the environment of the project", "2) Run .venv/bin/pytest"],
        ["Step 1: Activate the environment of the project", "Step 2: Run .venv/bin/pytest"],
        ["Run python -m pytest in the environment of the project"],
        ["Try the two usual places of the environment, then run .venv/bin/pytest"],
    ],
    ids=["1.", "1)", "Step 1:", "python -m", "two"],
)
def test_the_switch_loses_no_strategy_and_asks_for_none_twice(tmp_path, on, steps):
    db = _outcomes(tmp_path / "m.db")
    first = _distill(db, {"strategy_steps": steps})
    assert first["ok"] and _stored_strategies(db) == [STRATEGY["title"]]
    assert _distill(db, {"strategy_steps": steps})["subcalls_executed"] == 0


def test_a_strategy_from_statistics_is_not_checked(tmp_path, on):
    report = _distill(_outcomes(tmp_path / "m.db"), WRONG_STEP, use_llm=False)
    assert report["strategies_persisted"] == 1 and "ungrounded_strategies" not in report


# ------------------------------------------------------------------- what the model says is new in a fact --

KNOWN = "The relay listens on port 9313."
FACT = "The relay listens on port 9313 and restarts on Sundays at 04:00."
ENTAILED = {"is_novel": False, "residual": ""}


class _Judge:
    """In place of the model that compares facts: no conflict, and a fixed answer on what is new."""

    def __init__(self, answer):
        self.answer = answer

    def available(self):
        return True

    def call_json(self, system, user, prefer=None):
        return {"data": self.answer if "NOT already entailed" in system else {"has_conflict": False}}


@pytest.fixture
def judge(tmp_path, monkeypatch):
    """judge(answer, fact) runs verify_fact_before_store on a real database that holds KNOWN."""
    db = tmp_path / "facts.db"
    MemoryDatabase(db).create_entities([{"name": "relay-port", "entityType": "fact", "observations": [KNOWN]}])
    monkeypatch.setattr(embedder, "available", lambda: True)
    monkeypatch.setattr(embedder, "embed", lambda text: [1.0, 0.0] if text == KNOWN else [0.8, 0.6])

    def decide(answer, fact=FACT):
        monkeypatch.setattr(fact_tools, "get_llm", lambda: _Judge(answer))
        return _Tools(fact_tools.register_atommem_tools, db).named["verify_fact_before_store"](fact)

    decide.db = db
    return decide


@pytest.mark.parametrize(
    "answer, named",
    [
        (ENTAILED, "04:00"),  # says that nothing is new
        ({"is_novel": True, "residual": "The relay restarts on Sundays."}, "04:00"),  # drops something
        ({"is_novel": True, "residual": "The relay restarts on Sundays at 05:00."}, "05:00"),  # changes something
        ({"is_novel": True, "residual": "The relay never restarts on Sundays at 04:00."}, "never restarts"),
    ],
)
def test_a_fact_is_stored_whole_when_the_model_would_lose_a_part_of_it(judge, on, answer, named):
    decision = judge(answer)
    assert (decision["action"], decision["store_text"], decision["is_residual"]) == ("CREATE", FACT, False)
    assert "stored whole" in decision["reason"] and named in decision["reason"]


@pytest.mark.parametrize(
    "fact",
    [
        "The relay listens on port 9313 only for local clients.",
        "The relay listens on port 9313 until the end of the year.",
        "The relay listens on port 9313, but not on Sundays.",
        "The relay no longer listens on port 9313.",
        "The collector listens on port 9313.",
        "The relay in the cellar listens on port 9313.",
    ],
)
def test_a_fact_that_the_model_calls_known_is_stored_when_one_word_of_it_is_new(judge, on, fact):
    decision = judge(ENTAILED, fact)
    assert (decision["action"], decision["store_text"]) == ("CREATE", fact)


def test_the_model_may_shorten_a_fact_or_drop_it_when_nothing_gets_lost(judge, on):
    rest = "The relay restarts on Sundays at 04:00."
    decision = judge({"is_novel": True, "residual": rest})
    assert (decision["action"], decision["store_text"], decision["is_residual"]) == ("CREATE", rest, True)
    assert judge(ENTAILED, "Port 9313 is where the relay listens.")["action"] == "IGNORE"


def test_a_known_fact_without_a_full_stop_does_not_run_on_into_the_new_one():
    fact = "the relay restarts on Sundays at 04:00"
    assert fact_verification._why_refused(fact, fact, ["The relay must not listen on port 9314"]) is None
    assert fact_verification._why_refused(fact, fact, ["The relay must not restart at night"]) is None


def test_a_caller_that_does_not_ask_for_the_check_does_not_get_it():
    assert fact_verification.VerifyConfig().check_residual is False


@pytest.mark.parametrize("switch, stored", [("1", [FACT]), ("0", [])])
def test_a_new_fact_reaches_the_memory_although_the_model_calls_it_known(judge, monkeypatch, switch, stored):
    """Through store_fact_versioned; with the switch off this shows the loss that the check prevents."""
    import server

    judge(ENTAILED)
    monkeypatch.setenv(SWITCH, switch)
    monkeypatch.setattr(server, "DB_PATH", judge.db)

    async def create(entities):
        return MemoryDatabase(judge.db).create_entities(entities)

    monkeypatch.setattr(server, "create_entities", create)
    asyncio.run(server.store_fact_versioned.fn(fact=FACT, name="relay-restart"))
    with closing(sqlite3.connect(judge.db)) as con:
        rows = con.execute(
            "SELECT content FROM observations WHERE entity_id = (SELECT id FROM entities WHERE name = 'relay-restart')"
        )
        assert [content for (content,) in rows] == stored


# --------------------------------------------------------------- the nightly job, and everything switched off --


def _night(folder, db, model):
    return lifecycle_run.Config(state_dir=folder / "state", db_path=db, rlm_ollama_url=model.url, step_timeout=30.0)


def test_the_nightly_job_reports_what_was_refused(tmp_path, model, on):
    model.says = WRONG
    pages = lifecycle_run.step_living_page_refresh(_night(tmp_path, _wiki(tmp_path / "pages.db", [(NOTE, FIRST)]), model))
    assert [r["text"] for r in pages["llm_bullets_rejected"]] == [WRONG]
    model.says = json.dumps(STRATEGY | WRONG_STEP)
    strategies = lifecycle_run.step_rlm_distillation(_night(tmp_path, _outcomes(tmp_path / "outcomes.db"), model))
    assert "ungrounded_strategies" not in strategies and strategies["strategies_persisted"] == 1


def answers(folder, model, judge):
    """What each place returns when the model says something false."""
    model.says = WRONG
    observations = [(NOTE, FIRST), (MOVED, LATER)]
    found = {
        "page": _refresh(_wiki(folder / "page.db", observations)),
        "page, dry run": _refresh(_wiki(folder / "dry.db", observations), dry_run=True)[0],
        "strategy": _distill(_outcomes(folder / "strategy.db"), WRONG_STEP),
        "fact": [judge(ENTAILED), judge({"is_novel": True, "residual": "The relay restarts on Sundays at 05:00."})],
        "night, page": lifecycle_run.step_living_page_refresh(_night(folder, _wiki(folder / "n1.db", observations), model)),
    }
    model.says = json.dumps(STRATEGY | WRONG_STEP)
    found["night, strategy"] = lifecycle_run.step_rlm_distillation(_night(folder, _outcomes(folder / "n2.db"), model))
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return {k: json.dumps(v, sort_keys=True).replace(str(folder), "FOLDER").replace(today, "TODAY") for k, v in found.items()}


BEFORE = {
    "page": (
        '[{"candidates": 1, "dry_run": false, "llm_bullets_used": 1, "new_entity_ops_planned": 1, "ops_applied": 2, "'
        'pages": [{"last_entity_id": 1, "new_entity_ops": 1, "ops_applied": 2, "retracted_ops": 0, "revision": 2, "sl'
        'ug": "farm/relay", "status": "updated"}], "pages_checked": 1, "pages_updated": 1, "retracted_ops_planned": 0'
        ', "semantic_unavailable": false, "semantic_used": true, "success": true}, "# The relay of Greenhouse-4\\n\\n##'
        ' Overview\\n\\nThe relay connects the probes.\\n\\n## Recent Updates\\n\\n- **relay-port** (TODAY): The relay '
        'in the north greenhouse listens on port 9999.\\n"]'
    ),
    "page, dry run": (
        '{"candidates": 1, "dry_run": true, "llm_bullets_used": 0, "new_entity_ops_planned": 1, "ops_applied": 0, "pa'
        'ges": [{"new_entity_ops_planned": 1, "ops_planned": 2, "retracted_ops_planned": 0, "slug": "farm/relay", "st'
        'atus": "planned", "watermark_before": 0, "watermark_target": 1}], "pages_checked": 1, "pages_updated": 0, "r'
        'etracted_ops_planned": 0, "semantic_unavailable": false, "semantic_used": true, "success": true}'
    ),
    "strategy": (
        '{"clusters_selected": 1, "clusters_skipped_disabled": 0, "clusters_skipped_unchanged": 0, "days": 30, "db": '
        '"FOLDER/strategy.db", "depth0_stats": {"clusters_total": 1, "failures": 3, "invalid_ts_skipped": 0, "readonl'
        'y_failures_skipped": 0, "recovered": 3, "rows_scanned": 6, "sessions_scanned": 3}, "distiller_mode": "rlm_ol'
        'lama_depth1", "max_depth": 1, "mode": "apply", "model": "gemma4:e4b-it-q8_0", "ok": true, "requested_model":'
        ' "gemma4:e4b-it-q8_0", "strategies": [{"anti_pattern": "Calling the pytest of the system", "confidence": 0.6'
        '76, "domain": "testing_pytest", "llm_confidence": 0.9, "recovery_rate": 1.0, "signature_key": "testing_pytes'
        't:pytest", "source_action_ids_count": 6, "strategy_text": "Run .venv/bin/pytest --forked instead of pytest",'
        ' "support_count": 3, "title": "Use the pytest of the project", "trigger_pattern": "pytest fails with ModuleN'
        'otFoundError"}], "strategies_distilled": 1, "strategies_persisted": 1, "subcall_errors": [], "subcalls_execu'
        'ted": 1}'
    ),
    "fact": (
        '[{"action": "IGNORE", "candidates_considered": 1, "conflict_with": null, "is_residual": false, "reason": "fu'
        'lly entailed by existing facts (no residual novelty)", "store_text": "The relay listens on port 9313 and res'
        'tarts on Sundays at 04:00."}, {"action": "CREATE", "candidates_considered": 1, "conflict_with": null, "is_re'
        'sidual": true, "reason": "novel fact (residual-trimmed)", "store_text": "The relay restarts on Sundays at 05'
        ':00."}]'
    ),
    "night, page": (
        '{"candidates": 1, "dry_run": false, "llm_bullets_used": 1, "new_entity_ops_planned": 1, "ops_applied": 2, "p'
        'ages": [{"last_entity_id": 1, "new_entity_ops": 1, "ops_applied": 2, "retracted_ops": 0, "revision": 2, "slu'
        'g": "farm/relay", "status": "updated"}], "pages_checked": 1, "pages_updated": 1, "retracted_ops_planned": 0,'
        ' "semantic_unavailable": false, "semantic_used": true, "success": true}'
    ),
    "night, strategy": (
        '{"candidates": 1, "clusters_skipped_disabled": 0, "clusters_skipped_unchanged": 0, "depth0_stats": {"cluster'
        's_total": 1, "failures": 3, "invalid_ts_skipped": 0, "readonly_failures_skipped": 0, "recovered": 3, "rows_s'
        'canned": 6, "sessions_scanned": 3}, "mode": "apply", "model": "gemma4:e4b-it-q8_0", "strategies_distilled": '
        '1, "strategies_persisted": 1, "subcall_error_count": 0, "subcalls_executed": 1}'
    ),
}


@pytest.mark.parametrize("value", [None, "", "0", "off"])
def test_with_the_switch_off_each_place_answers_as_before_the_check_existed(tmp_path, model, judge, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    assert answers(tmp_path, model, judge) == BEFORE


def test_the_switch_changes_the_pages_and_the_facts_and_nothing_else(tmp_path, model, judge, on):
    changed = {place for place, answer in answers(tmp_path, model, judge).items() if answer != BEFORE[place]}
    assert changed == {"page", "night, page", "fact"}
