"""Check a text that a model wrote from stored records against those records, before it is stored.

Opt-in. Callers run these checks only while EM_SYNTHESIS_GUARD is on; it is off by default.

This is a check of values and plain negations, not of the truth. It sees an exact value that the records do
not have, a claim made of new words, and a "not" that was lost or added. It does not see a false sentence
made of the records' own words.

  check_grounding(candidate, sources)    Is every value, and each claim, in the sources, and no "not" reversed?
                                         Other texts can give names; they are no source for a value.
  check_freshness(candidate, timed)      Can the text be shown to say what the newest record says?
  check_merge(merged, sources)           Is each clause of the sources still there, with its values and words?

Each returns a Verdict: `ok`, a `reason` in words when it is not ok, and `problems`, one entry per finding,
with the words of the text it is about. Input that cannot be judged (empty, not a text, no content, too long)
is never ok, and has a reason but no problems. The last two checks are strict on purpose: they only accept
what they can show, so "not ok" means "not shown", and a caller must have a harmless answer to it.

Callers: living_pages (the model's line about a record: grounding, freshness) and atommem/fact_verification
(what the model says is new in a fact: merge). Never use it on text that code put together from the records:
that would compare the records with themselves.

How a text is read. Markdown, typography and the wrapping of lines are removed. The text is cut into
sentences and clauses, and each word becomes one of three things:
  fact   a value that must be exact: number with unit, time, date, address, path, flag, version, or name (an
         identifier, a capitalised word inside a sentence, an acronym, a hyphenated word that is not ordinary
         English). Facts are compared by value: 1,024 = 1024, 5 s = 5 seconds, 2 PM = 14:00, Aug 1, 2026 =
         2026-08-01. Numbers are never rounded. A unit needs a source with a unit; in "2, 4 and 8 seconds" it is
         the unit of all three. The case of letters counts in a flag and in a path, and nowhere else.
  term   any other content word, compared by its stem.
  small  words such as "the" or "must". The grounding ignores them; the strict checks compare those that change
         what is said ("only", "all", "until", "must", "not").

What is reported.
  not_in_sources  a fact, or a quote, that the sources do not have.
  unsupported     a clause that consists mostly of content words which the sources do not have, at least
                  UNKNOWN_WORDS of them: a claim that comes from nowhere, even if it holds no fact.
  contradicts     the text affirms what a source negates, or the other way round. "Disabled", "off" and
                  "forbidden" are read as "not enabled". Two negations cancel out. A ban with a condition
                  ("not X unless Y") is only compared with a statement that has the same condition. A condition
                  may be reversed as well: "if the disk is mounted, X" for "if the disk is not mounted, X". A "not"
                  about something else hides nothing: "the pump must not restart" does not back "the relay must not".
  outdated        a word or value that only older records have, or one of the newest record that is missing; or a
                  statement that the newest record turns round, also when it only adds a limit to it ("not at night").
  dropped         a value, or a clause, of a source that is not in the merged text.

Constants.
  UNKNOWN_WORDS = 3   With 1 or 2, ordinary paraphrases are refused.
  COVERED = 2/3       Share of the negated words that must be affirmed for a contradiction.
  MOST_NAMED = 8      Words that are remembered of the subject of a clause, for the "it" in the next one.
  LONGEST, MOST_PAIRS The time grows with the characters and with the pairs of clauses that are compared. Within
                      these limits the slowest of eleven shapes of input took 1.1 s and 64 MB. Words with the same
                      first four letters are compared one by one: 4,000 different ones in a clause took 6 s.

Measured on 2026-12-27.
  New sentences, written by hand for 20 records, judged once, and no rule changed after that: 39 of 40 faithful
  ones were accepted. Refused were 20 of 20 with a changed value, 19 of 20 with a "not" lost or added, and 2 of
  20 that were false in another way.
  124 sentences of a reviewer, known before the last changes: 47 of 53 true ones accepted; refused were 18 of 18
  with another number, name, path or flag, 15 of 18 with a "not" lost or added, and 1 of the other 35 false ones.
  Texts about a record that later records changed, of the same reviewer: all 14 outdated ones were not ok, and
  neither were 19 of the 20 that were still true.
  On 2027-01-01 the rules for units, exact numbers, case, switches behind a label and conditions became stricter. The
  sentences above were not judged again. Of 341,248 checks of a text from tests/synthesis_cases.py against the
  records there, 28 came out different, all for a number with a unit that the record has only without one.
  The same day the freshness began to compare statement by statement. Of 88 true sentences with a "not" nearby, 70
  were accepted before and the same 70 after that, and of 46 outdated ones 33 before and none after. They were
  written by hand for this, and none of them changed a rule. The 70 and the 46 are in
  tests/test_turned_statements_20270101.py.

Gaps / not covered: this reads words, it does not understand them. Pass although false, if made of the
records' own words and values: exchanged values ("8 daily and 14 weekly" for "14 daily and 8 weekly") and
subjects, a change told the wrong way round, "above" for "below", an opposite that is no plain negation
("started" for "stopped", "open" for "closed", "starts" for "fails to start"), "all" for "some", a false detail
of one or two ordinary words ("weekly" for "daily"). Refused although true: a number computed from the sources,
a name from general knowledge ("Node.js" for "npm"), a short form of a commit hash, a list of values that the
sources give one by one. A switch in a table ("| Telemetry | off |") is not read. The merge does not report what
the merged text adds, such as a unit. What only the `name_texts` have passes when it is a name or an ordinary
word. "Login: yes" and "Login: no" are read alike. A new "only" or "until" in the newest record is overlooked when
an older one has the word in any sentence. What "it" stands for is guessed from the clause before. The strict
checks take other words for the same thing as a difference. They compare the words of a sentence, not their order.
The stems are crude: "station" and "state" are one word. English only.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import Any

SWITCH = "EM_SYNTHESIS_GUARD"
UNKNOWN_WORDS = 3
COVERED = 2 / 3
LONGEST = 200_000
MOST_PAIRS = 200_000
MOST_NAMED = 8


def guard_enabled() -> bool:
    """Whether callers run these checks: EM_SYNTHESIS_GUARD is 1, true, yes or on."""
    return os.environ.get(SWITCH, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str | None = None
    problems: tuple[dict[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "problems": [dict(p) for p in self.problems]}


def _problem(kind: str, text: str, detail: str = "") -> dict[str, str]:
    return {"kind": kind, "text": text} | ({"detail": detail} if detail else {})


def _verdict(problems: Iterable[dict[str, str]]) -> Verdict:
    unique = list({(p["kind"], p["text"]): p for p in problems}.values())
    if not unique:
        return Verdict(True)
    said = [
        f"{p['kind'].replace('_', ' ')}: {p['text']!r}" + (f" ({p['detail']})" if "detail" in p else "")
        for p in unique
    ]
    return Verdict(False, "; ".join(said), tuple(unique))


# ------------------------------------------------------------------ vocabulary --


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_BE = _words("is are was were be been being am get gets")
_AUXILIARY = _BE | _words("do does did has have had will would shall should can could may might must")
# Words that say nothing by themselves ...
_EMPTY = (_AUXILIARY - _words("shall should can could may might must")) | _words(
    """a an the this that these those it its itself we us our you your i me my he his him she her they them their
    of in on at by for with from into onto to via as and also too very just so there here which who whom whose
    what where how having done now currently today about around approximately roughly nearly almost e.g i.e etc
    vs approx ca yes ok d s ll re ve m due however thus therefore yet although though whereas because then"""
)
# ... and small words that change what is said.
_LIMITS = _words(
    """not only all every each both some any most more less least fewer few than above below over under up down off
    out within through between against along across among upon during per or but if when whenever while once since
    until unless before after except again still already another other same such own even longer times always often
    usually sometimes otherwise instead rather like why shall should can could may might must one"""
)
_NEGATORS = _words("no not never none nor neither nothing nobody cannot without avoid non")
_FUNCTION = _EMPTY | _LIMITS | (_NEGATORS - {"avoid"})
_CLAUSE_OPENERS = _words(
    """and but because so while when whenever if unless until before after except which although though whereas then
    once instead rather"""
)
# A clause that starts like this names a condition or a purpose; it does not say that this is the case.
_CONDITIONS = _words("if when whenever while once after to")
_EXCEPTIONS = _words("unless until before except")
# These stand for something that was named before, the second row only at the beginning of a clause.
_PRONOUNS = _words("it they them he him she")
_PRONOUNS_FIRST = _PRONOUNS | _words("its their his her this these")
_ARTICLES = _words("a an the")
_ALLOWED = _words("enable activate allow permit accept")
_DENIED = _words("disable deactivate forbid forbidden prohibit ban block deny refuse reject")
_SWITCHED = _BE | _words("turn turned switch switched stay stays remain remains keep kept it default")

_IRREGULAR = dict(
    pair.split(":")
    for pair in """ran:run bound:bind kept:keep written:write wrote:write lost:lose sent:send held:hold took:take
    taken:take made:make left:leave began:begin begun:begin broke:break broken:break found:find built:build
    went:go gone:go hidden:hide shown:show chosen:choose chose:choose given:give gave:give stood:stand told:tell
    fell:fall fallen:fall drawn:draw drew:draw meant:mean brought:bring grew:grow grown:grow rose:rise
    risen:rise said:say paid:pay met:meet used:use using:use daily:day email:mail manual:hand manually:hand""".split()
)
_ENDINGS = (("ation", 4), ("ing", 3), ("ion", 3), ("ment", 4), ("ally", 4), ("ly", 3), ("ed", 3), ("al", 4), ("er", 4))


def _stem(word: str) -> str:
    """A crude stem: good enough to see that "rotates" and "rotation" are the same word."""
    word = _IRREGULAR.get(word, word)
    if word.endswith(("ies", "ied")) and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for ending, rest in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= rest:
            word = word[: -len(ending)]
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]
    return word.removesuffix("e")


def _same_word(a: str, b: str) -> bool:
    """Equal, or at least four letters long and one goes on where the other ends ("expos", "exposur")."""
    return a == b or (a[:4] == b[:4] and (a.startswith(b) or b.startswith(a)) and (a + b).isalpha())


def _by_beginning(words: Iterable[str]) -> dict[str, set[str]]:
    near: dict[str, set[str]] = {}  # only words with the same first four letters can be the same word
    for word in words:
        near.setdefault(word[:4], set()).add(word)
    return near


def _among(terms: Iterable[str], near: dict[str, set[str]]) -> list[str]:
    return [t for t in terms if (own := near.get(t[:4])) and (t in own or any(_same_word(t, o) for o in own))]


def _those(near: dict[str, set[str]], words: Iterable[str]) -> frozenset[str]:
    """What _among(terms, _by_beginning(words)) finds, when `near` holds the terms; quick when the words are few."""
    beginnings = ((w, near.get(w[:4], ())) for w in words)
    return frozenset(t for w, own in beginnings for t in ((w,) if w in own else own) if _same_word(t, w))


def _common(terms: Iterable[str], others: Iterable[str]) -> list[str]:
    return _among(terms, _by_beginning(others))


_ENABLED = _stem("enable")
_STATES = {_stem(w): 1 for w in _ALLOWED} | {_stem(w): -1 for w in _DENIED}
_LIGHT = {_ENABLED, *map(_stem, _words("use run get make work go need"))}  # say too little to tell statements apart
# "The API lacks a login" says the same as "the API has no login", but without a word that is read as a "not".
_LACKS = frozenset(map(_stem, _words("lack missing absent fail stop cease avoid prevent skip ignore")))

_UNITS: dict[str, tuple[str, int]] = {  # kind of unit, and how many of the smallest unit of that kind it is
    name: (family, factor)
    for family, units in {
        "time": {
            "ms milliseconds millisecond": 1, "s sec secs second seconds": 1000, "min mins minute minutes": 60_000,
            "h hr hrs hour hours": 3_600_000, "d day days": 86_400_000, "week weeks": 604_800_000,
        },
        "months": {"month months": 1, "year years": 12},
        "size": {
            "KB kB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12,
            "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40,
        },
        "rate": {"kbit/s kbps": 10**3, "Mbit/s Mbps": 10**6, "Gbit/s Gbps": 10**9},
        "bytes per second": {"KB/s kB/s": 10**3, "MB/s": 10**6, "GB/s": 10**9},
        "power": {"W watt watts": 1, "kW": 10**3},
        "energy": {"Wh": 1, "kWh": 10**3},
        "voltage": {"V volt volts": 1},
        "frequency": {"Hz": 1, "kHz": 10**3, "MHz": 10**6, "GHz": 10**9},
        "degrees C": {"C \u00b0C celsius": 1},
        "degrees F": {"F \u00b0F fahrenheit": 1},
        "share": {"% percent pct": 1},
        "count": {"k thousand": 10**3, "million": 10**6, "billion": 10**9},
        "dollar": {"$ USD dollars dollar": 1},
        "euro": {"\u20ac EUR euros euro": 1},
    }.items()
    for names, factor in units.items()
    for name in names.split()
}
_ONES = "one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORDS = {"zero": "0", "twice": "2", "dozen": "12"} | {w: str(n) for n, w in enumerate(_ONES[1:] + _TEENS, 2)}
_NUMBER_WORDS |= {ten: str(10 * n) for n, ten in enumerate(_TENS, 2)}
_NUMBER_WORDS |= {f"{ten}-{one}": str(10 * n + k) for n, ten in enumerate(_TENS, 2) for k, one in enumerate(_ONES, 1)}
# A compound with one of these parts is ordinary English ("read-only", "re-run"), any other one is a name.
_AFFIXES = _words(
    """re pre post self auto multi based specific related free safe wide side level time term end style scale high
    low long short full half real single double built well driven managed owned aware friendly intensive line"""
)

# ------------------------------------------------------------- reading a text --


@dataclass(frozen=True)
class _Fact:
    kind: str
    value: Any
    shown: str
    shared: str | None = None  # the unit that a later number of the same list has: seconds for the 2 of "2, 4 and 8 seconds"


@dataclass(frozen=True)
class _Token:
    word: str  # lower case, as written
    term: str | None = None  # by which two texts are compared; None for a small word
    fact: _Fact | None = None


@dataclass(eq=False)
class _Clause:
    tokens: list[_Token]
    shown: str
    asked: bool = False  # it belongs to a question
    negated: list[str] = field(default_factory=list)  # the terms that its negation covers; empty without one
    turned: frozenset[str] = frozenset()  # what its negation is about: "restart" in "X must not restart at night"
    named: frozenset[str] = frozenset()  # what it is about, but only says with "it", or in the clauses beside it
    bounds: frozenset[str] = frozenset()  # "more than", "below" and the like
    terms: frozenset[str] = frozenset()

    @property
    def condition(self) -> str:
        """How it limits the claim beside it: "if", "unless", or "" when it is a claim itself."""
        first = self.tokens[0].word
        return "if" if first in _CONDITIONS else "unless" if first in _EXCEPTIONS else ""

    def said(self) -> list[_Token]:
        """The words that the strict checks compare."""
        return [t for t in self.tokens if t.term or _small(t.word) in _LIMITS]


@dataclass
class _Text:
    sentences: list[list[_Clause]] = field(default_factory=list)
    quotes: list[tuple[str, str]] = field(default_factory=list)  # its letters and digits, and as it is written
    letters: str = ""  # all letters and digits of the text

    def clauses(self) -> list[_Clause]:
        return [c for sentence in self.sentences for c in sentence]


def _is_negator(word: str) -> bool:
    return word in _NEGATORS or word.endswith("n't")


def _small(word: str) -> str:
    return "not" if _is_negator(word) else word


def _squash(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


_PLAIN = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2013": "-", "\u2212": "-",
        "\u2014": " , ", "\u2192": " to ", "\u2265": " at least ", "\u2264": " at most ",
    }
)
_OPEN, _CLOSE = "\ue000", "\ue001"  # marks that _clean puts around a quoted span (and removes from the input)
_MORE = "more|longer|greater|higher|larger|bigger|heavier|thicker|faster|hotter|warmer|later|older"
_LESS = "less|fewer|shorter|lower|smaller|lighter|thinner|slower|colder|cooler|earlier|newer"
_BOUND = re.compile(rf"\b(?:(?:{_MORE}|{_LESS}) than|above|below|over|under|up to|at (?:least|most)|within)\b")
_MONTHS = "january february march april may june july august september october november december".split()
_DATE = re.compile(
    r"\b(?:(?P<day>\d{1,2})(?:st|nd|rd|th)? (?:of )?)?"
    rf"(?P<month>(?i:{'|'.join(f'{m[:3]}(?:{m[3:]})?' if m != 'september' else 'sept?(?:ember)?' for m in _MONTHS)}))\b\.?"
    r"(?: (?P<day_behind>\d{1,2})(?:st|nd|rd|th)?\b(?!:))?(?:,? (?P<year>\d{4})\b)?"
)
_HALF_DAY = re.compile(r"(?i)(?<![\w.:])(\d{1,2})(?::([0-5]\d))? ?([ap])\.?m\b(?:\.(?=\s+(?-i:[a-z])))?")


def _clean(text: str) -> tuple[str, dict[str, str]]:
    """The text without markup and with values written alike; and how the rewritten dates and times were written."""
    wording: dict[str, str] = {}

    def as_iso(m: re.Match[str]) -> str:
        day = m["day"] or m["day_behind"]
        if not (day or m["year"]) or not m["month"][0].isupper():
            return m[0]
        month = next(i for i, name in enumerate(_MONTHS, 1) if name.startswith(m["month"][:3].lower()))
        iso = f"{m['year'] or '-'}-{month:02d}" + (f"-{int(day):02d}" if day else "")
        wording[iso] = m[0]
        return iso

    def as_24_hours(m: re.Match[str]) -> str:
        time = f"{int(m[1]) % 12 + 12 * (m[3] in 'pP'):02d}:{m[2] or '00'}"
        wording[time] = m[0]
        return time

    text = re.sub("[\ue000\ue001]", " ", unicodedata.normalize("NFKC", text).translate(_PLAIN))
    # a line of 50 characters or more goes on in the next one, unless that one opens a paragraph or an entry
    text = re.sub(r"(?<=[^\n]{50})[ \t]*\n(?!\s*(?:\n|$|[-*+>#|]|\d{1,2}[.)]\s|\d{4}-\d\d))", " ", text)
    text = re.sub(  # "5\u00b0C", "5 degrees Celsius"
        r"(?i)(?<=\d) ?(?:\u00b0 ?|degrees? )(c|f)(?:elsius|ahrenheit)?\b", lambda m: f" \u00b0{m[1].upper()}", text
    )
    text = re.sub(r"(?<![\w*])(\*{1,3}|__)(?=\S)([^*\n]{1,300}?)(?<=\S)\1(?![\w*])", r"\2", text)
    text = re.sub(r"(?m)^[ \t]*(?:(?:[-*+>]|\d{1,2}[.)])[ \t]+)+", "", text)
    for quote in ("`", '"'):
        text = re.sub(f"{quote}([^{quote}\n]+){quote}", rf"{_OPEN}\1{_CLOSE}", text)
    text = re.sub(r"(?<!\w)'([^'\n]+)'(?!\w)", rf"{_OPEN}\1{_CLOSE}", text)
    text = _HALF_DAY.sub(as_24_hours, _DATE.sub(as_iso, text))
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<![\w.:-])(?!\d{4}-\d\d\b)(\d[\d.:]*)-(?=\d[\d.:]*(?![\w.:]*-))", r"\1 to ", text)
    text = re.sub(r"(?<![-<>=\w])>=? ?(?=\d)", " at least ", text)
    text = re.sub(r"(?<![-<>=\w])<=? ?(?=\d)", " at most ", text)
    text = re.sub(rf"(?i)\b(?:no|not) (?:{_MORE}) than\b|\b(?:not|never) exceed\b", "at most", text)
    text = re.sub(rf"(?i)\b(?:no|not) (?:{_LESS}) than\b", "at least", text)
    return re.sub(" --? ", " , ", text), wording


_CHUNK = re.compile(rf"\n|[,;()\[\]{{}}|={_OPEN}{_CLOSE}]|[^\s,;()\[\]{{}}|={_OPEN}{_CLOSE}]+")
_NUMBER = re.compile(r"[~+]*(-?)([$\u20ac#]?)(\d+(?:\.\d+)?)([^\W\d_]+(?:/[a-z]+)?|%)?")
_VERSION = re.compile(
    r"v?(\d+(?:\.\d+)+\.x|\d+\.x|\d+(?:\.\d+){2,}(?:[-+.]?[a-z][\w.\-]*)?)|v(\d[\w.\-]*)", re.IGNORECASE
)
_NAME = re.compile(r"\d|[^\W_][_.@:\\]+[^\W_]|[a-z][A-Z]|^\.[a-z]")


def _times(digits: str, factor: int) -> str:
    """digits * factor written out, without rounding and without zeros at the end of a fraction."""
    whole, _, fraction = digits.partition(".")
    product = int(whole + fraction) * factor
    if not fraction:
        return str(product)
    figures = str(abs(product)).zfill(len(fraction) + 1)
    return "-" * (product < 0) + f"{figures[: -len(fraction)]}.{figures[-len(fraction) :]}".rstrip("0").rstrip(".")


def _number(digits: str, unit: str | None) -> tuple[str, str | None]:
    """The value of a number and its unit; "10k" and "2 million" are plain numbers."""
    if unit in _UNITS and _UNITS[unit][0] == "count":
        return _times(digits, _UNITS[unit][1]), None
    return digits, unit if unit in _UNITS else None


def _values(core: str) -> list[tuple[str, Any]]:
    """The exact values in one piece of text without spaces; empty for an ordinary word."""
    low = core.lower()
    if m := re.fullmatch(r"(\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?)((?::\d{1,5})*)", core):
        return [("address", m[1])] + [("number", (port, None)) for port in m[2].split(":")[1:]]
    if m := re.fullmatch(r"(\d{1,2}):([0-5]\d)(?::(\d\d))?", core):
        return [("time", int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3] or 0))]
    if m := re.fullmatch(r"(\d{4}|-)-(\d{2})(?:-(\d{2}))?(?:t(\d{2}:\d{2}(?::\d{2})?).*)?", low):
        when = (None if m[1] == "-" else int(m[1]), int(m[2]), int(m[3]) if m[3] else None)
        return [("date", when)] + (_values(m[4]) if m[4] else [])
    if re.fullmatch(r"[0-9a-f]*(?::[0-9a-f]*){2,}(?:/\d+)?", low):
        return [("address", low)]
    if (m := re.fullmatch(r"(\d+(?:\.\d+)?|[a-z]+)-([a-z]+)", low)) and (m[1][0].isdigit() or m[1] in _NUMBER_WORDS):
        return [("number", _number(_NUMBER_WORDS.get(m[1], m[1]), m[2]))]  # "30-day", "two-hour"
    if m := _VERSION.fullmatch(core):
        return [("version", (m[1] or m[2]).lower())]
    if m := _NUMBER.fullmatch(core):
        unit = m[4] or (m[2] if m[2] in _UNITS else None)
        if unit is None or unit in _UNITS:
            return [("number", _number(m[1] + m[3], unit))]
    if re.fullmatch(r"--?[a-z][\w\-]*", low):  # -o and -O are two flags, /srv/Prod and /srv/prod two folders
        return [("flag", core)]
    if "/" in core:
        site = re.match(r"[a-z][a-z0-9+.\-]*://[^/]*", low)  # the case of a server does not count
        parts = tuple(p for p in (site[0] + core[site.end() :] if site else core).split("/") if p)
        if core[0] in "/~.$" or core.endswith("/") or len(parts) > 2 or re.search(r"[\d_.*]", core):
            return [("path", (core.startswith("/"), parts))]
        return []
    host, _, port = low.rpartition(":")
    if re.search("[a-z]", host) and re.fullmatch(r"\d{1,5}", port):
        return [("name", _squash(host)), ("number", (port, None))]
    if _NAME.search(core):
        return [("name", _squash(core))]
    compound = re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)+", core) and not (_AFFIXES | _FUNCTION) & set(low.split("-"))
    return [("compound", low)] if compound else []


def _fact_token(kind: str, value: Any, word: str, shown: str) -> _Token:
    """A token for an exact value. Its term is the same for every way to write the same value."""
    if kind == "number" and value[1]:
        term = " ".join(_amount(value))
    elif kind == "proper":
        term = _stem(word)
    else:
        term = _squash(value) if kind in ("name", "compound") else f"{kind} {value}"
    return _Token(word, term, _Fact(kind, value, shown))


def _tokens(core: str, low: str, shown: str, first: bool) -> list[_Token]:
    """One piece of text without spaces as tokens. `first`: a capital letter does not mark a name here."""
    if low in _FUNCTION or _is_negator(low):
        return [_Token(low)]
    if low in _NUMBER_WORDS:
        return [_fact_token("number", (_NUMBER_WORDS[low], None), low, core)]
    if found := _values(core):
        return [_fact_token(kind, value, low, shown) for kind, value in found]
    if re.search(r"[^\W\d_][/'-][^\W\d_]", core):
        return [_Token(p, None if p in _FUNCTION else _stem(p)) for p in re.split(r"[/'-]", low) if p]
    if 1 < len(core) < 6 and core.isupper() or core[0].isupper() and not first and not core.isupper():
        return [_fact_token("proper", _squash(core), low, core)]
    return [_Token(low, _stem(low))]


_IS = _Token("is")  # also in place of the sign in "Telemetry: off" and "Telemetry = off"


def _state(tokens: list[_Token], i: int) -> int:
    """1 for "enabled", "allowed" or "on", -1 for "disabled", "forbidden" or "off", 0 for any other word."""
    before = tokens[i - 1].word if i else ""
    behind = tokens[i + 1] if i + 1 < len(tokens) else None
    if tokens[i].word == "off":
        return -1 if before in _SWITCHED else 0
    if tokens[i].word == "on":  # but not in "it is on the NAS"
        return int(before in _SWITCHED and (behind is None or not behind.term and behind.word not in ("a", "the")))
    return 0 if tokens[i].fact else _STATES.get(tokens[i].term or "", 0)


def _clause(tokens: list[_Token], shown: str) -> _Clause:
    """The clause, with the words that a negation covers: those behind it, or all when it stands at the verb."""
    first = None
    count = 0
    whole = False
    out: list[_Token] = []
    for i, t in enumerate(tokens):
        behind = tokens[i + 1].word if i + 1 < len(tokens) else ""
        state = _state(tokens, i)
        negation = _is_negator(t.word) and behind not in ("only", "just") and not (t.word == "nor" and count)
        if negation or state < 0 or (t.word in ("instead", "rather") and behind in ("of", "than")):
            count += 1
            if first is None:
                first = len(out)
                at_verb = i > 0 and tokens[i - 1].word in _AUXILIARY
                whole = at_verb or t.word in ("never", "cannot") or t.word.endswith("n't")
                passive = state < 0 and any(b.word in _SWITCHED for b in tokens[max(0, i - 2) : i])
        if state < 0:
            out.append(_Token("not"))
        out.append(_Token(t.word, _ENABLED) if state else t)
    clause = _Clause(out, shown, bounds=frozenset(_BOUND.findall(" ".join(t.word for t in out))))
    terms = [t.term for t in out if t.term]
    clause.terms = frozenset(terms)
    if count % 2:
        covered = [t.term for t in out[first:] if t.term]
        clause.negated = terms if passive or (whole and len(covered) < 2) else covered
        # "restarting X is not allowed" is about the first word, "X is not allowed to restart" about the one behind
        begins = passive or not covered or covered[0] == _ENABLED and all(t.word != "to" for t in out[first:])
        firsts = covered[:1] + [t for t in covered if t not in _LIGHT][:1]
        clause.turned = frozenset(firsts + terms[:1] if begins else firsts)
    return clause


def _name_subjects(sentences: list[list[_Clause]]) -> None:
    """Note at each clause what it is about without saying so itself: "it must not restart", "..., and must not
    restart", "the relay and the pump must not restart".

    A subject is not told from a verb here: it is taken to be the first words of a clause, up to a small word."""
    named: list[str] = []
    for sentence in sentences:
        beside: list[str] = []  # the phrases before a statement: "the relay" before "and the pump must not restart"
        statement = None
        for clause in sentence:
            start = next(i for i, t in enumerate(clause.tokens) if t.term)
            early = [t.word for t in clause.tokens[:start] if t.word not in _CLAUSE_OPENERS]
            own: list[str] = []
            for t in clause.tokens[start:]:
                if t.term and len(own) < MOST_NAMED:
                    own.append(t.term)
                elif t.word not in _ARTICLES:
                    break
            if not clause.condition and _is_phrase(clause, early):
                beside = [*beside[-MOST_NAMED:], *own]
                named = [*named[-MOST_NAMED:], *own]
                if statement and len(statement.named) < 2 * MOST_NAMED:
                    statement.named |= frozenset(own)
                continue
            opens = early[0] if early and clause is not sentence[0] else ""
            if opens in ("do", "don't") or opens == "never" and not clause.tokens[start].word.endswith(("s", "ed")):
                opens = ""  # "..., and never restart the pump" is an order of its own
            without = opens in _AUXILIARY or _is_negator(opens) or not _PRONOUNS_FIRST.isdisjoint(early)
            refers = without or any(t.word in _PRONOUNS for t in clause.tokens)
            clause.named = frozenset([*beside, *(named if refers else [])])
            if not without:
                # "restart it", "if the disk is full" and "on Sundays" do not change what the text is about
                stays = refers or clause.condition or len(clause.terms) < 2
                named = [*(named[-MOST_NAMED:] if stays else beside), *own]
            beside, statement = [], clause


def _is_phrase(clause: _Clause, early: list[str]) -> bool:
    """Whether the clause is only a thing, such as "and the pump". `early`: its words before the first term."""
    words = [t.word for t in clause.tokens if t.term]
    if not _ARTICLES.issuperset(early) or any(
        t.word in _AUXILIARY or t.word in _PRONOUNS or _is_negator(t.word) for t in clause.tokens
    ):
        return False
    return len(words) == 1 or bool(early) and not any(w.endswith(("s", "ed")) for w in words)  # "the pump restarts"


def _share_units(sentence: list[_Clause]) -> None:
    """Note at each number of a list or range the unit that stands only behind the last one."""
    unit = None
    for clause in reversed(sentence):
        for i, t in reversed(list(enumerate(clause.tokens))):
            if not t.fact or t.fact.kind != "number":
                unit = unit if t.word in ("and", "or", "to") else None
            elif t.fact.value[1]:
                unit = t.fact.value[1]
            elif unit:
                _amount((t.fact.value[0], unit))  # a number too long to compute with is refused here, as part of reading
                clause.tokens[i] = replace(t, fact=replace(t.fact, shared=unit))


def _read(text: str) -> _Text:
    source, wording = _clean(text)
    out = _Text()
    letters: list[str] = []
    sentence: list[_Clause] = []
    tokens: list[_Token] = []
    quote: tuple[int, int] | None = None  # where the quote begins in `source` and in `letters`
    label: tuple[list[_Token], int] | None = None  # the words before a colon, and where they begin in `source`
    started = 0
    first = True

    def original(start: int, end: int) -> str:
        shown = re.sub(rf"[\s{_OPEN}{_CLOSE}]+", " ", source[start:end])
        return re.sub(r"[\d:-]{5,}", lambda m: wording.get(m[0], m[0]), shown).strip(" ,;:([{")

    def close(end: int, sentence_ends: bool = False, colon: bool = False) -> None:
        nonlocal sentence, tokens, started, label
        if label and tokens and tokens[0].word in ("on", "off") and _state([_IS, *tokens], 1):
            tokens, started = [*label[0], _IS, *tokens], label[1]  # "Telemetry: off" says "Telemetry is off"
            sentence.pop()
            colon = False  # not a label again: each of a row of ": on" would read all before it once more
        label = None
        if any(t.term for t in tokens):
            sentence.append(_clause(tokens, original(started, end)))
            label = (tokens, started) if colon else None
        tokens, started = [], end
        if sentence_ends:
            if sentence:
                _share_units(sentence)
                out.sentences.append(sentence)
            sentence = []

    for m in _CHUNK.finditer(source):
        chunk = m[0]
        if chunk == _OPEN:
            quote, first = (m.end(), len(letters)), True
            continue
        if chunk == _CLOSE:
            words = letters[quote[1] :] if quote else []
            if len(words) > 1:
                out.quotes.append(("".join(words), original(quote[0], m.start())))
            elif words and tokens and not tokens[-1].fact:  # `relay` is a name
                word = tokens[-1].word
                tokens[-1] = _Token(word, _stem(word), _Fact("name", _squash(word), word))
            quote = None
            continue
        if chunk == "=" and tokens:
            tokens.append(_IS)
            continue
        if chunk in ",;()[]{}|\n":
            close(m.start(), chunk == "\n")
            first = first or chunk == "\n"
            continue
        tail = chunk[len(chunk.rstrip(".!?:'")) :]
        core = chunk.rstrip(".!?:'").lstrip("'")
        low = core.lower().removesuffix("'s")
        core = core[: len(low)]
        if _squash(core):
            letters.append(_squash(core))
            if low in _CLAUSE_OPENERS and not (tokens and tokens[-1].word in _AUXILIARY):
                close(m.start())
            before = tokens[-1].fact if tokens else None
            unit = core if core in _UNITS else low if low in _UNITS else None
            if unit and before and before.kind == "number":
                value = _number(before.value[0], unit)
                tokens[-1] = _fact_token("number", value, tokens[-1].word, f"{before.shown} {core}")
            else:
                tokens += _tokens(core, low, wording.get(core, core), first)
            first = False
        if tail and tail[0] in ".!?":
            close(m.end(), True)
            if "?" in tail and out.sentences:
                for clause in out.sentences[-1]:
                    clause.asked = True
            first = True
        elif ":" in tail:
            close(m.end(), colon=True)
            first = True
    close(len(source), True)
    _name_subjects(out.sentences)
    out.letters = "".join(letters)
    return out


# ----------------------------------------------------------- what a text holds --


def _amount(number: tuple[str, str | None]) -> tuple[str, str]:
    """A number with a unit as (kind of unit, amount in its smallest unit): 5 s and 5000 ms are the same."""
    family, factor = _UNITS[number[1]]
    return family, _times(number[0], factor)


class _Index:
    """Everything that some clauses mention, for the question "is this in there?"."""

    def __init__(self, clauses: Iterable[_Clause]) -> None:
        self.words: dict[str, set[str]] = {}  # stems, by their first four letters
        self.joined: set[str] = set()  # words, parts of names and neighbouring words, without punctuation
        self.digits: dict[bool, set[str]] = {True: set(), False: set()}  # numbers with and without a unit, as text
        self.facts: dict[str, set[Any]] = {}
        self.small: set[str] = set()
        row: list[str] = []
        for clause in clauses:
            for t in clause.tokens:
                row.append(_squash(t.word))
                self._add(t)
        for size in (1, 2, 3):
            self.joined.update("".join(row[i : i + size]) for i in range(len(row) - size + 1))

    def _add(self, token: _Token) -> None:
        fact, pieces = token.fact, re.findall(r"[^\W_]+", token.word)
        if not token.term:
            self.small.add(_small(token.word))
            return
        kind = fact.kind if fact else ""
        if kind == "number":
            self.digits[bool(fact.value[1])].add(fact.value[0])
            if unit := fact.value[1] or fact.shared:
                self.facts.setdefault("amount", set()).add(_amount((fact.value[0], unit)))
        elif fact:
            self.facts.setdefault(kind, set()).add(fact.value)
        if kind == "version":  # "Python 3.11" for 3.11.4
            self.digits[False].add(".".join(fact.value.split(".")[:2]))
        elif kind == "date":
            self._word(_MONTHS[(fact.value[1] - 1) % 12])
        elif kind not in ("number", "time", "address"):
            for word in (token.term, *pieces):
                self._word(word)
            self.joined.update("".join(pieces[i : i + size]) for i in range(len(pieces)) for size in range(1, 6))
            self.digits[False].update(pieces)

    def _word(self, word: str) -> None:
        for form in (word, _stem(word)):
            self.words.setdefault(form[:4], set()).add(form)

    def _knows(self, *forms: str) -> bool:
        """Whether the word occurs, in any form."""
        return any(
            form in near or any(_same_word(form, own) for own in near)
            for form in forms
            for near in (self.words.get(form[:4], ()),)
        )

    def has(self, token: _Token) -> bool:
        fact = token.fact
        if not token.term:
            return _small(token.word) in self.small
        if not fact:
            return self._knows(token.term, _stem(token.word))
        kind, value = fact.kind, fact.value
        same = self.facts.get(kind, set())
        if kind == "number":
            if value[1] is None:  # as text: 3.10 is not 3.1, and 007 is not 7
                return value[0] in self.digits[False] | self.digits[True]
            return _amount(value) in self.facts.get("amount", ())
        if kind == "date":  # a part may be left out, but not added
            return any(value[1] == d[1] and value[0] in (None, d[0]) and value[2] in (None, d[2]) for d in same)
        if kind == "path":
            return value in same or any(_within(value, p) for p in same)
        if kind == "version":
            return value in same or value in self.digits[False]
        if kind in ("time", "address", "flag"):
            return value in same
        name = _squash(value)
        if name in self.joined:
            return True
        if kind == "compound":
            return all(part in _FUNCTION or self._knows(_stem(part)) for part in value.split("-"))
        return kind == "proper" and self._knows(token.term)


def _is_name(token: _Token) -> bool:
    """A name or an ordinary word, and no value."""
    return not token.fact or token.fact.kind in ("name", "proper", "compound")


def _within(part: tuple[bool, tuple[str, ...]], path: tuple[bool, tuple[str, ...]]) -> bool:
    """`part` is the path itself, a folder above it, or (when it is relative) a stretch of it."""
    (absolute, steps), (_, all_steps) = part, path
    starts = [0] if absolute else range(len(all_steps) - len(steps) + 1)
    return absolute <= path[0] and any(all_steps[i : i + len(steps)] == steps for i in starts)


# ------------------------------------------------------------- plain negations --


@dataclass(eq=False)
class _Claim:
    """A clause that states something, with the sentence around it."""

    clause: _Clause
    sentence: frozenset[str]  # its terms
    conditions: list[_Clause]


def _claims(text: _Text, whole: bool) -> list[_Claim]:
    """The claims of a text. `whole`: also what each sentence affirms in all its clauses together, because
    "the relay listens on port 9313 and the collector on port 9314" says "listens" only once."""
    found = []
    for sentence in text.sentences:
        if sentence[0].asked:
            continue
        terms = frozenset().union(*(c.terms for c in sentence))
        claims: list[_Claim] = []
        waiting: list[_Clause] = []  # a condition belongs to the claim before it, or to the first claim
        for clause in sentence:
            if not clause.condition:
                claims.append(_Claim(clause, terms, waiting))
                waiting = []
            else:
                (claims[-1].conditions if claims else waiting).append(clause)
        affirmed = [c.clause for c in claims if not c.clause.negated]
        found += claims
        if whole and len(affirmed) > 1:
            joined = _Clause([], " ".join(c.shown for c in affirmed))
            joined.terms = frozenset().union(*(c.terms for c in affirmed))
            joined.bounds = frozenset().union(*(c.bounds for c in affirmed))
            found.append(_Claim(joined, terms, [c for c in sentence if c.condition]))
    return found


def _all_in(terms: Collection[str], others: Collection[str]) -> bool:
    return len(_common(terms, others)) == len(terms)


def _same_statement(a: Collection[str], b: Collection[str]) -> bool:
    """Whether the longer one has all the words of the shorter one, and these are more than "use" or "run"."""
    short, long = sorted((a, b), key=len)
    return _all_in(short, long) and (len(short) == len(long) or not _LIGHT.issuperset(short))


def _same_condition(wanted: _Clause, claim: _Claim) -> bool:
    """Whether a condition of `claim` has the words of `wanted`, and a "not" if and only if `wanted` has one."""
    return any(
        c.condition == wanted.condition and bool(c.negated) == bool(wanted.negated) and _all_in(wanted.terms, c.terms)
        for c in claim.conditions
    )


def _opposite_condition(condition: _Clause, claim: _Claim) -> _Clause | None:
    """The condition of `claim` that says the opposite: "if the disk is not mounted" for "if the disk is mounted"."""
    for c in claim.conditions:
        opposite = c.condition == condition.condition and bool(c.negated) != bool(condition.negated)
        if opposite and _same_statement(c.terms, condition.terms):
            return c
    return None


def _reversed(ban: _Claim, claim: _Claim) -> bool:
    """Whether `claim` affirms what `ban` negates."""
    covered, terms = ban.clause.negated, claim.clause.terms
    if ban.clause.bounds != claim.clause.bounds or not _common(covered[:1], terms):
        return False  # "not for more than 30 s" and "for up to 30 s" agree
    hits = _common(covered, terms)
    if len(hits) < COVERED * len(covered):
        return False
    for limit in ban.conditions:  # "never X while Y" says nothing about X without Y
        if not _same_condition(limit, claim):  # and "not X if Y" agrees with "X if not Y"
            return False
    extra = list(terms - _LIGHT - set(_common(terms, covered)))
    beside = ban.clause.terms - _LIGHT - set(covered)  # what the ban is about, if that stands before the "not"
    if len(hits) < len(covered) and len(_common(extra, beside)) < len(extra):
        return False  # "not during the day", but "at night"
    beside = beside or ban.sentence - _LIGHT - set(covered)
    known = len(_common(extra, beside))
    if len(covered) == 1 and extra and not known:
        return False  # too few words to tell
    return 2 * known >= min(len(extra), len(beside))


def _to_compare(candidate: _Text, sources: list[_Text], whole: bool) -> tuple[list[_Claim], list[_Claim]]:
    """The claims of both sides, or none when nothing is negated; ValueError when they are too many."""
    mine = _claims(candidate, whole=False)
    theirs = [claim for source in sources for claim in _claims(source, whole)]
    if not any(part.turned for claim in (*mine, *theirs) for part in (claim.clause, *claim.conditions)):
        return [], []
    pairs = sum(1 + len(c.conditions) for c in mine) * sum(1 + len(c.conditions) for c in theirs)
    if pairs > MOST_PAIRS:
        raise ValueError(f"{pairs} pairs of clauses are too many to compare (the limit is {MOST_PAIRS})")
    return mine, theirs


def _contradictions(candidate: _Text, sources: list[_Text]) -> Iterator[dict[str, str]]:
    mine, theirs = _to_compare(candidate, sources, whole=True)
    for claim in mine:
        negated = bool(claim.clause.negated)
        said, terms = claim.clause.negated or claim.clause.terms, claim.clause.terms
        alike = [o for o in theirs if bool(o.clause.negated) == negated]
        # what another record, or another sentence, says as the text does is no contradiction
        backed = [o for o in alike if _all_in(said, o.clause.negated or o.clause.terms)]
        # unless that one is about something else, and another statement turns the whole claim round
        if not any(o.clause.tokens and _all_in(terms, o.clause.terms | o.clause.named) for o in backed):
            for other in theirs:
                if (
                    bool(other.clause.negated) != negated
                    and (not backed or other.clause.tokens and _all_in(terms, other.clause.terms))
                    and (_reversed(claim, other) if negated else _reversed(other, claim))
                ):
                    yield _problem("contradicts", claim.clause.shown, f"the source says: {other.clause.shown}")
                    break
        for condition, opposite in _reversed_conditions(claim, alike, backed):
            yield _problem("contradicts", condition.shown, f"the source says: {opposite.shown}")


def _reversed_conditions(claim: _Claim, alike: list[_Claim], backed: list[_Claim]) -> Iterator[tuple[_Clause, _Clause]]:
    """Each condition of `claim` that another claim turns round, and how that one says it."""
    for condition in claim.conditions:
        if any(_same_condition(condition, o) for o in backed):
            continue
        for other in alike:
            opposite = _opposite_condition(condition, other)
            if opposite and _same_statement(claim.clause.terms, other.clause.terms):
                yield condition, opposite
                break


def _agree(claim: _Claim, other: _Claim, known: frozenset[str], within: bool) -> bool:
    """Whether two claims agree, or may agree, although only one has a "not": "X if Y" and "not X unless Y", "up to 5"
    and "not above 5", "lacks" and "has no". `known`: the words of `claim` that the record of `other` has somewhere.
    `within`: it has all the words of `other`."""
    mine, theirs = claim.clause, other.clause
    if mine.bounds != theirs.bounds and (mine.bounds or within):
        return True
    if _LACKS & (mine.terms - known if theirs.turned else theirs.terms - mine.terms):
        return True
    return any(
        (a.condition == b.condition) != (bool(a.negated) == bool(b.negated)) and _same_statement(a.terms, b.terms)
        for a in claim.conditions
        for b in other.conditions
    )


def _turned_round(candidate: _Text, newest: _Text) -> Iterator[dict[str, str]]:
    """What the text affirms and the newest record negates, or the other way round, statement by statement.

    Stricter than _contradictions: "restart X" and "do not restart X at night" are not the same either. And a "not"
    that the record has in a statement about something else counts for nothing: when one of its statements turns a
    claim round, another one only backs the claim with as many of its words.
    """
    mine, theirs = _to_compare(candidate, [newest], whole=False)
    indexed = [(other, _by_beginning(other.clause.terms)) for other in theirs]
    everything = _by_beginning(t for other in theirs for part in (other.clause, *other.conditions) for t in part.terms)
    for claim in mine:
        terms = claim.clause.terms | claim.clause.named
        near = _by_beginning(terms)
        alike: list[tuple[_Claim, frozenset[str]]] = []
        others: list[tuple[_Claim, frozenset[str], frozenset[str]]] = []
        backing: set[tuple[frozenset[str], frozenset[str], bool]] = set()
        for other, index in indexed:  # which words of the claim does it say itself, and which does its "it" stand for?
            few = len(other.clause.terms) <= len(terms)
            own = _those(near, other.clause.terms) if few else frozenset(_among(terms, index))
            named = _those(near, other.clause.named)
            if bool(other.clause.turned) != bool(claim.clause.turned):
                others.append((other, own, named))
            else:
                alike.append((other, own))
                backing.add((own, named, len(own) >= len(other.clause.terms)))
        known = frozenset(_among(terms, everything))
        by_it = frozenset().union(*(named for _, named, _ in backing))
        most: dict[tuple[frozenset[str], frozenset[str]], int] = {}
        for other, own, named in others:
            about = own & claim.clause.turned or _those(near, other.clause.turned) & claim.clause.terms
            shared = own | (named - about)
            unsaid = frozenset({_ENABLED}) - own  # "allowed to" in only one of the two is no word in common
            within = len(own) >= len(other.clause.terms - unsaid if len(other.clause.terms) > 2 else other.clause.terms)
            if not about or not (len(shared) > 1 or within or shared == terms) or _agree(claim, other, known, within):
                continue
            key = about & by_it, unsaid
            if key not in most:
                most[key] = max((len((o | (n - about)) - unsaid) for o, n, _ in backing), default=0)
            if most[key] >= len(known - unsaid if within else shared):
                continue
            rest = known - unsaid - shared  # "not during the day, but at night"
            if rest and not within and any(rest <= o and inside for o, _, inside in backing):
                continue
            yield _problem("outdated", claim.clause.shown, f"the newest record says: {other.clause.shown}")
            break
        said = frozenset(claim.clause.negated or claim.clause.terms)
        backed = [other for other, own in alike if said <= own]
        for condition, opposite in _reversed_conditions(claim, [other for other, _ in alike], backed):
            yield _problem("outdated", condition.shown, f"the newest record says: {opposite.shown}")


# -------------------------------------------------------------------------- interface --


def moment(stamp: Any) -> float:
    """A timestamp (ISO text, datetime, date or number) as a number; ValueError when it cannot be read."""
    if isinstance(stamp, str):
        try:
            stamp = datetime.fromisoformat(stamp.strip())
        except ValueError:
            raise ValueError(f"unreadable timestamp {stamp!r}") from None
    elif isinstance(stamp, date) and not isinstance(stamp, datetime):
        stamp = datetime(stamp.year, stamp.month, stamp.day)
    if isinstance(stamp, datetime):
        return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).timestamp()
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or stamp - stamp != 0:
        raise ValueError(f"unreadable timestamp {stamp!r}")
    return float(stamp)


def _listed(name: str, items: Any, may_be_empty: bool = False) -> list[Any]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise ValueError(f"{name} is not a sequence")
    if not (items := list(items)) and not may_be_empty:
        raise ValueError(f"{name} is empty")
    return items


def _read_input(name: str, text: Any, sources_name: str, sources: Any, more: int = 0) -> tuple[_Text, list[_Text]]:
    """The text to check and its sources; ValueError with the reason when they cannot be judged.

    `more` is the number of characters that the caller reads besides these."""
    if not isinstance(text, str):
        raise ValueError(f"{name} is not a text")
    sources = _listed(sources_name, sources)
    if not all(isinstance(s, str) for s in sources):
        raise ValueError(f"{sources_name} holds something that is not a text")
    if (size := len(text) + sum(map(len, sources)) + more) > LONGEST:
        raise ValueError(f"{size} characters are too many to check (the limit is {LONGEST})")
    read, *read_sources = map(_read, (text, *sources))
    if not read.sentences:
        raise ValueError(f"{name} holds no content")
    if not any(s.sentences for s in read_sources):
        raise ValueError(f"{sources_name} holds no content")
    return read, read_sources


def check_grounding(candidate_text: str, source_texts: Sequence[str], name_texts: Iterable[str] = ()) -> Verdict:
    """Whether the sources have each value and the words of each claim of the candidate, and none is reversed.

    `name_texts`, such as the title of a page, may hold the names and the ordinary words that the sources lack.
    They prove no number, unit, time, date, address, path, flag or version, and a "not" in them counts for nothing.
    Their characters count as well: a caller must cut them when they may be long.
    """
    try:
        name_texts = _listed("name_texts", name_texts, may_be_empty=True)
        if not all(isinstance(text, str) for text in name_texts):
            raise ValueError("name_texts holds something that is not a text")
        length = sum(map(len, name_texts))
        candidate, sources = _read_input("candidate_text", candidate_text, "source_texts", source_texts, length)
        problems = list(_contradictions(candidate, sources))
        names_read = [_read(text) for text in name_texts]
    except ValueError as exc:
        return Verdict(False, str(exc))
    index = _Index(c for source in sources for c in source.clauses())
    names = _Index(c for text in names_read for c in text.clauses())
    found = []
    for clause in candidate.clauses():
        terms = [t for t in clause.tokens if t.term]
        unknown = [t for t in terms if not index.has(t) and not (_is_name(t) and names.has(t))]
        found += [_problem("not_in_sources", t.fact.shown) for t in unknown if t.fact]
        words = list({t.term: t.word for t in unknown if not t.fact}.values())
        if len(words) >= UNKNOWN_WORDS and len(terms) < 2 * len(words):
            found.append(_problem("unsupported", clause.shown, f"new words: {', '.join(words)}"))
    for letters, shown in candidate.quotes:
        if not any(letters in source.letters for source in (*sources, *names_read)):
            found.append(_problem("not_in_sources", shown, "quoted, but the sources do not say it like this"))
    return _verdict(found + problems)


def check_freshness(candidate_text: str, timestamped_sources: Sequence[tuple[str, Any]]) -> Verdict:
    """Whether the candidate can be shown to say what the newest record says.

    It must hold every value and word that the newest record has and an older one lacks, and none that only older
    records have. And no statement of the newest record may negate what the text affirms, or the other way round.
    This does not judge which word replaced which: a true text in other words is not ok either, so a caller should
    add the dates instead of dropping the text.

    Timestamps may be ISO texts, datetimes, dates or numbers. When every one is None, the order of the
    sequence counts, oldest first. Records with equal timestamps were written together and count as one.
    """
    try:
        pairs = _listed("timestamped_sources", timestamped_sources)
        if not all(isinstance(p, (tuple, list)) and len(p) == 2 for p in pairs):
            raise ValueError("timestamped_sources holds something that is not a (text, timestamp) pair")
        texts, stamps = zip(*pairs)
        candidate, sources = _read_input("candidate_text", candidate_text, "timestamped_sources", texts)
        moments = list(range(len(pairs))) if all(s is None for s in stamps) else [moment(s) for s in stamps]
        dated: dict[float, _Text] = {}
        for when, source in zip(moments, sources):
            if source.sentences:
                dated.setdefault(when, _Text()).sentences.extend(source.sentences)
        last = dated.pop(max(dated))
        turned = list(_turned_round(candidate, last)) if dated else []
    except (ValueError, OverflowError) as exc:
        return Verdict(False, str(exc))
    everything = _Index(c for source in sources for c in source.clauses())
    if not any(everything.has(t) for c in candidate.clauses() for t in c.tokens if t.term):
        return Verdict(False, "candidate_text has nothing in common with timestamped_sources")
    newest = last.clauses()
    before = [_Index(text.clauses()) for text in dated.values()]
    if not before:
        return Verdict(True)
    now, text = _Index(newest), _Index(candidate.clauses())
    problems = []
    for clause in candidate.clauses():
        old = [t.word for t in clause.said() if not now.has(t) and any(index.has(t) for index in before)]
        if old:
            problems.append(_problem("outdated", clause.shown, f"the newest record does not have: {', '.join(old)}"))
    for clause in newest:
        new = [t.word for t in clause.said() if not text.has(t) and not all(index.has(t) for index in before)]
        if new:
            problems.append(_problem("outdated", candidate_text.strip(), f"the newest record says: {clause.shown}"))
    rows = [dict.fromkeys(t.term for c in part for t in c.tokens if t.term) for part in (candidate.clauses(), newest)]
    mine, theirs = ([term for term in row if term in rows[1 - i]] for i, row in enumerate(rows))
    if mine != theirs:  # "Marit has the key and Jonas the antenna", and later the other way round
        problems.append(_problem("outdated", candidate_text.strip(), "the newest record has its words in another order"))
    return _verdict(problems + turned)


def check_merge(merged_text: str, source_texts: Sequence[str], superseded: Collection[int] = ()) -> Verdict:
    """Whether each clause of each source stands in one sentence of the merged text, with all its values and
    words (in any form and order), and is not reversed there. Other words for the same thing count as lost.

    `superseded` holds the positions of sources whose content need not survive.
    """
    try:
        merged, sources = _read_input("merged_text", merged_text, "source_texts", source_texts)
        positions = range(len(sources))
        if not isinstance(superseded, Collection) or not all(i in positions for i in superseded):
            raise ValueError("superseded must hold positions in source_texts")
        kept = [(i, s) for i, s in enumerate(sources, 1) if i - 1 not in superseded and s.sentences]
        if not kept:
            raise ValueError("no source is left that must survive")
        pairs = len(merged.sentences) * sum(len(s.clauses()) for _, s in kept)
        if pairs > MOST_PAIRS:
            raise ValueError(f"{pairs} pairs of clauses are too many to compare (the limit is {MOST_PAIRS})")
        reversals = list(_contradictions(merged, [source for _, source in kept]))
    except ValueError as exc:
        return Verdict(False, str(exc))
    everywhere = _Index(merged.clauses())
    places = [_Index(sentence) for sentence in merged.sentences]
    problems = []
    for i, source in kept:
        for sentence in source.sentences:
            subject = next(t for c in sentence for t in c.tokens if t.term)
            for clause in sentence:
                said = [subject, *clause.said()]
                lost = [t for t in said if not everywhere.has(t)]
                problems += [_problem("dropped", t.fact.shown, f"source {i}") for t in lost if t.fact]
                missing = min(([t.word for t in said if not place.has(t)] for place in places), key=len)
                if missing:
                    detail = f"source {i}; no sentence has it with: {', '.join(dict.fromkeys(missing))}"
                    problems.append(_problem("dropped", clause.shown, detail))
    return _verdict(problems + reversals)
