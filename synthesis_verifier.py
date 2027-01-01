"""Check a text that a model wrote from stored records against those records, before it is stored.

Opt-in. Callers run these checks only while EM_SYNTHESIS_GUARD is on; it is off by default.

This is a check of values and plain negations, not of the truth. It sees an exact value that the records do
not have, a claim made of new words, and a "not" that was lost or added. It does not see a false sentence
made of the records' own words.

  check_grounding(candidate, sources)    Is every value, and each claim, in the sources, and no "not" reversed?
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
         2026-08-01.
  term   any other content word, compared by its stem.
  small  words such as "the" or "must". The grounding ignores them; the strict checks compare those that change
         what is said ("only", "all", "until", "must", "not").

What is reported.
  not_in_sources  a fact, or a quote, that the sources do not have.
  unsupported     a clause that consists mostly of content words which the sources do not have, at least
                  UNKNOWN_WORDS of them: a claim that comes from nowhere, even if it holds no fact.
  contradicts     the text affirms what a source negates, or the other way round. "Disabled", "off" and
                  "forbidden" are read as "not enabled". Two negations cancel out. A ban with a condition
                  ("not X unless Y") is only compared with a statement that has the same condition.
  outdated        a word or value that only older records have, or one of the newest record that is missing.
  dropped         a value, or a clause, of a source that is not in the merged text.

Constants.
  UNKNOWN_WORDS = 3   With 1 or 2, ordinary paraphrases are refused.
  COVERED = 2/3       Share of the negated words that must be affirmed for a contradiction.
  LONGEST, MOST_PAIRS The time grows with the characters and with the pairs of clauses that are compared. Within
                      these limits the slowest of eleven shapes of input took 1.1 s and 64 MB.

Measured on 2026-12-27.
  New sentences, written by hand for 20 records, judged once, and no rule changed after that: 39 of 40 faithful
  ones were accepted. Refused were 20 of 20 with a changed value, 19 of 20 with a "not" lost or added, and 2 of
  20 that were false in another way.
  124 sentences of a reviewer, known before the last changes: 47 of 53 true ones accepted; refused were 18 of 18
  with another number, name, path or flag, 15 of 18 with a "not" lost or added, and 1 of the other 35 false ones.
  Texts about a record that later records changed, of the same reviewer: all 14 outdated ones were not ok, and
  neither were 19 of the 20 that were still true.

Gaps / not covered: this reads words, it does not understand them. Pass although false, if made of the
records' own words and values: exchanged values ("8 daily and 14 weekly" for "14 daily and 8 weekly") and
subjects, a change told the wrong way round, "above" for "below", an opposite that is no plain negation
("started" for "stopped", "open" for "closed", "starts" for "fails to start"), "all" for "some", a false detail
of one or two ordinary words ("weekly" for "daily"). Refused although true: a number computed from the sources,
a name from general knowledge ("Node.js" for "npm"), a short form of a commit hash, a list of values that the
sources give one by one. The strict checks take other words for the same thing as a difference. They compare the
words of a sentence, not their order. The stems are crude: "station" and "state" are one word. English only.

Repair these before anybody switches the check on (found by a review on 2026-12-28, each one reproduced). Accepted
although false:
  - a unit that the source does not have: "Timeout: 30 minutes." for "Timeout: 30."
  - a "not" lost or added inside a condition: "If the disk is mounted, ..." for "If the disk is not mounted, ..."
  - a switch behind a label: "Telemetry: off." for "Telemetry: on.", in the grounding and in the merge
  - another case in a flag or path: "curl -O" for "curl -o", "/srv/Prod" for "/srv/prod"
  - in living_pages, a value that only the question of the page has; and an old state that a later record repeated
    before the newest one reversed it, because that caller gives all later records the same time
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

SWITCH = "EM_SYNTHESIS_GUARD"
UNKNOWN_WORDS = 3
COVERED = 2 / 3
LONGEST = 200_000
MOST_PAIRS = 200_000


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


def _common(terms: Iterable[str], others: Iterable[str]) -> list[str]:
    others = set(others)
    return [t for t in terms if t in others or any(_same_word(t, o) for o in others)]


_ENABLED = _stem("enable")
_STATES = {_stem(w): 1 for w in _ALLOWED} | {_stem(w): -1 for w in _DENIED}
_LIGHT = {_ENABLED, *map(_stem, _words("use run get make work go need"))}  # say too little to tell statements apart

_UNITS: dict[str, tuple[str, float]] = {
    name: (family, factor)
    for family, units in {
        "time": {
            "ms milliseconds millisecond": 0.001, "s sec secs second seconds": 1, "min mins minute minutes": 60,
            "h hr hrs hour hours": 3600, "d day days": 86400, "week weeks": 604800,
        },
        "months": {"month months": 1, "year years": 12},
        "size": {
            "KB kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40,
        },
        "rate": {"kbit/s kbps": 1e3, "Mbit/s Mbps": 1e6, "Gbit/s Gbps": 1e9},
        "bytes per second": {"KB/s kB/s": 1e3, "MB/s": 1e6, "GB/s": 1e9},
        "power": {"W watt watts": 1, "kW": 1e3},
        "energy": {"Wh": 1, "kWh": 1e3},
        "voltage": {"V volt volts": 1},
        "frequency": {"Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9},
        "degrees C": {"C \u00b0C celsius": 1},
        "degrees F": {"F \u00b0F fahrenheit": 1},
        "share": {"% percent pct": 0.01},
        "count": {"k thousand": 1e3, "million": 1e6, "billion": 1e9},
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


def _number(digits: str, unit: str | None) -> tuple[str, str | None]:
    """The value of a number and its unit; "10k" and "2 million" are plain numbers."""
    if unit in _UNITS and _UNITS[unit][0] == "count":
        return f"{float(digits) * _UNITS[unit][1]:.12g}", None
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
    if re.fullmatch(r"--?[a-z][\w\-]*", low):
        return [("flag", low)]
    if "/" in core:
        parts = tuple(p for p in low.split("/") if p)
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
        family, factor = _UNITS[value[1]]
        term = f"{family} {float(value[0]) * factor:.12g}"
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
    return clause


def _read(text: str) -> _Text:
    source, wording = _clean(text)
    out = _Text()
    letters: list[str] = []
    sentence: list[_Clause] = []
    tokens: list[_Token] = []
    quote: tuple[int, int] | None = None  # where the quote begins in `source` and in `letters`
    started = 0
    first = True

    def original(start: int, end: int) -> str:
        shown = re.sub(rf"[\s{_OPEN}{_CLOSE}]+", " ", source[start:end])
        return re.sub(r"[\d:-]{5,}", lambda m: wording.get(m[0], m[0]), shown).strip(" ,;:([{")

    def close(end: int, sentence_ends: bool = False) -> None:
        nonlocal sentence, tokens, started
        if any(t.term for t in tokens):
            sentence.append(_clause(tokens, original(started, end)))
        tokens, started = [], end
        if sentence_ends:
            if sentence:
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
            close(m.end())
            first = True
    close(len(source), True)
    out.letters = "".join(letters)
    return out


# ----------------------------------------------------------- what a text holds --


def _amount(number: tuple[str, str | None]) -> tuple[str, str]:
    """A number with a unit as (kind of unit, amount in its smallest unit): 5 s and 5000 ms are the same."""
    family, factor = _UNITS[number[1]]
    return family, f"{float(number[0]) * factor:.9g}"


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
            if fact.value[1]:
                self.facts.setdefault("amount", set()).add(_amount(fact.value))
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
            return value[0] in self.digits[False] or _amount(value) in self.facts.get("amount", ())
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


def _reversed(ban: _Claim, claim: _Claim) -> bool:
    """Whether `claim` affirms what `ban` negates."""
    covered, terms = ban.clause.negated, claim.clause.terms
    if ban.clause.bounds != claim.clause.bounds or not _common(covered[:1], terms):
        return False  # "not for more than 30 s" and "for up to 30 s" agree
    hits = _common(covered, terms)
    if len(hits) < COVERED * len(covered):
        return False
    for limit in ban.conditions:  # "never X while Y" says nothing about X without Y
        if not any(
            limit.condition == c.condition and len(_common(limit.terms, c.terms)) == len(limit.terms)
            for c in claim.conditions
        ):
            return False
    extra = [t for t in terms - _LIGHT if not _common([t], covered)]
    beside = ban.clause.terms - _LIGHT - set(covered)  # what the ban is about, if that stands before the "not"
    if len(hits) < len(covered) and len(_common(extra, beside)) < len(extra):
        return False  # "not during the day", but "at night"
    beside = beside or ban.sentence - _LIGHT - set(covered)
    known = len(_common(extra, beside))
    if len(covered) == 1 and extra and not known:
        return False  # too few words to tell
    return 2 * known >= min(len(extra), len(beside))


def _contradictions(candidate: _Text, sources: list[_Text]) -> Iterator[dict[str, str]]:
    mine = _claims(candidate, whole=False)
    theirs = [claim for source in sources for claim in _claims(source, whole=True)]
    if not any(claim.clause.negated for claim in (*mine, *theirs)):
        return
    pairs = len(mine) * len(theirs)
    if pairs > MOST_PAIRS:
        raise ValueError(f"{pairs} pairs of clauses are too many to compare (the limit is {MOST_PAIRS})")
    for claim in mine:
        negated = bool(claim.clause.negated)
        for other in theirs:
            if bool(other.clause.negated) == negated:
                continue
            if _reversed(claim, other) if negated else _reversed(other, claim):
                said = claim.clause.negated or claim.clause.terms
                if not any(  # another record, or another sentence, says it as the text does
                    bool(o.clause.negated) == negated
                    and len(_common(said, o.clause.negated or o.clause.terms)) == len(said)
                    for o in theirs
                ):
                    yield _problem("contradicts", claim.clause.shown, f"the source says: {other.clause.shown}")
                break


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


def _listed(name: str, items: Any) -> list[Any]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise ValueError(f"{name} is not a sequence")
    if not (items := list(items)):
        raise ValueError(f"{name} is empty")
    return items


def _read_input(name: str, text: Any, sources_name: str, sources: Any) -> tuple[_Text, list[_Text]]:
    """The text to check and its sources; ValueError with the reason when they cannot be judged."""
    if not isinstance(text, str):
        raise ValueError(f"{name} is not a text")
    sources = _listed(sources_name, sources)
    if not all(isinstance(s, str) for s in sources):
        raise ValueError(f"{sources_name} holds something that is not a text")
    if (size := len(text) + sum(map(len, sources))) > LONGEST:
        raise ValueError(f"{size} characters are too many to check (the limit is {LONGEST})")
    read, *read_sources = map(_read, (text, *sources))
    if not read.sentences:
        raise ValueError(f"{name} holds no content")
    if not any(s.sentences for s in read_sources):
        raise ValueError(f"{sources_name} holds no content")
    return read, read_sources


def check_grounding(candidate_text: str, source_texts: Sequence[str]) -> Verdict:
    """Whether the sources have each value and the words of each claim of the candidate, and none is reversed."""
    try:
        candidate, sources = _read_input("candidate_text", candidate_text, "source_texts", source_texts)
        problems = list(_contradictions(candidate, sources))
    except ValueError as exc:
        return Verdict(False, str(exc))
    index = _Index(c for source in sources for c in source.clauses())
    found = []
    for clause in candidate.clauses():
        terms = [t for t in clause.tokens if t.term]
        unknown = [t for t in terms if not index.has(t)]
        found += [_problem("not_in_sources", t.fact.shown) for t in unknown if t.fact]
        words = list({t.term: t.word for t in unknown if not t.fact}.values())
        if len(words) >= UNKNOWN_WORDS and len(terms) < 2 * len(words):
            found.append(_problem("unsupported", clause.shown, f"new words: {', '.join(words)}"))
    for letters, shown in candidate.quotes:
        if not any(letters in source.letters for source in sources):
            found.append(_problem("not_in_sources", shown, "quoted, but the sources do not say it like this"))
    return _verdict(found + problems)


def check_freshness(candidate_text: str, timestamped_sources: Sequence[tuple[str, Any]]) -> Verdict:
    """Whether the candidate can be shown to say what the newest record says.

    It must hold every value and word that the newest record has and an older one lacks, and none that only older
    records have. This does not judge which word replaced which: a true text in other words is not ok either, so
    a caller should add the dates instead of dropping the text.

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
    except (ValueError, OverflowError) as exc:
        return Verdict(False, str(exc))
    everything = _Index(c for source in sources for c in source.clauses())
    if not any(everything.has(t) for c in candidate.clauses() for t in c.tokens if t.term):
        return Verdict(False, "candidate_text has nothing in common with timestamped_sources")
    dated: dict[float, list[_Clause]] = {}
    for when, source in zip(moments, sources):
        if source.sentences:
            dated.setdefault(when, []).extend(source.clauses())
    newest = dated.pop(max(dated))
    before = [_Index(clauses) for clauses in dated.values()]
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
    return _verdict(problems)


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
