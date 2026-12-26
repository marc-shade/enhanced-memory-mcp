#!/usr/bin/env python3
"""
Calendar-anchor hard-literal provenance, chronological freshness, and lossless merge guards.

Clean-room stdlib-only implementation inspired by MemKernel (MIT License), extended
with explicit git SHA detection so LLM distillation, living-page synthesis, and
consolidation cannot hallucinate technical identifiers, ports, file paths, SHAs, or
error codes, nor reverse chronological supersession or silently drop literals on merge.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

# Precompiled linear-time token matchers (no nested quantifiers / catastrophic backtracking).
_DELIM_IDENT_RE = re.compile(
    r"(?<![\w])[A-Za-z_][A-Za-z0-9_]*(?:[./:_\\-][A-Za-z0-9_]+)+(?![\w])"
)
_ALLCAPS_RE = re.compile(r"(?<![\w])[A-Z]{2,}[0-9A-Z_]*(?![\w])")
_CAMEL_RE = re.compile(r"(?<![\w])[a-z]+[A-Z][A-Za-z0-9]*(?![\w])")
_MULTI_NUM_RE = re.compile(r"(?<![\w])\d+(?:[-/.:]\d+)+(?![\w])")
_LONG_NUM_RE = re.compile(r"(?<![\w])\d{3,}(?![\w])")
_HEX_SHA_RE = re.compile(r"(?<![\w])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?![\w])")

_ISO_DATE_RE = re.compile(r"^(\d{4})(?:[-/](\d{2})(?:[-/](\d{2}))?)?$")
_YEAR_IN_TEXT_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2}|2100)(?!\d)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm_key(text: str) -> str:
    return _NON_ALNUM_RE.sub("", (text or "").lower())


def extract_hard_literals(text: str) -> list[str]:
    """Extract verbatim technical/structured hard literals in deterministic order.

    Captures:
      1. Delimited paths/identifiers (`server.py:412`, `/srv/app/config.yaml`, `v1/chat`, `kebab-case`)
      2. ALLCAPS identifiers & error codes (`HTTP_403`, `SQLITE_BUSY`, `OAUTH`, `CVE_2026_0001`)
      3. camelCase symbols (`camelCaseToken`, `deepRerank`)
      4. Multi-part numeric values (`2026-12-26`, `127.0.0.1:9106`, `3.14.6`)
      5. Standalone 3+ digit integers (`9106`, `404`, `54321`, `2026`)
      6. Hexadecimal commit SHAs (`9a12f4d`, `56220499958d`)
    """
    if not text:
        return []

    spans: list[tuple[int, int, str]] = []
    for pattern in (
        _DELIM_IDENT_RE,
        _MULTI_NUM_RE,
        _ALLCAPS_RE,
        _CAMEL_RE,
        _HEX_SHA_RE,
        _LONG_NUM_RE,
    ):
        for m in pattern.finditer(text):
            spans.append((m.start(), m.end(), m.group(0)))

    # Keep longest non-overlapping spans at each starting position, ordered left-to-right.
    spans.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    out: list[str] = []
    seen: set[str] = set()
    cursor = -1
    for start, end, tok in spans:
        if start < cursor:
            continue
        cursor = end
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            out.append(tok)
    return out


def _is_exempt_prose_compound(lit: str) -> bool:
    """Pure lowercase hyphen/underscore prose compounds without digits or `. / :`
    (e.g. `follow-up`, `real-time`) are not technical hard literals."""
    if not lit:
        return False
    if _HEX_SHA_RE.fullmatch(lit):
        return False
    has_digit_or_tech_sep = any(ch.isdigit() or ch in "./:\\" for ch in lit)
    if has_digit_or_tech_sep:
        return False
    return lit.isascii() and lit.islower()


def _extract_calendar_year(lit: str) -> int | None:
    m = _ISO_DATE_RE.fullmatch(lit.strip())
    if not m:
        return None
    year = int(m.group(1))
    if not (1900 <= year <= 2100):
        return None
    if m.group(2) is not None:
        month = int(m.group(2))
        if not (1 <= month <= 12):
            return None
    if m.group(3) is not None:
        day = int(m.group(3))
        if not (1 <= day <= 31):
            return None
    return year


def _extract_source_years(haystack: str) -> list[int]:
    return sorted({int(m.group(1)) for m in _YEAR_IN_TEXT_RE.finditer(haystack)})


def check_hard_literal_provenance(
    fact: str,
    source_texts: Sequence[str],
    *,
    calendar_anchor_years: int = 5,
) -> tuple[bool, list[str]]:
    """Verify every technical hard literal in `fact` is grounded in `source_texts`.

    Calendar dates (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`, `YYYY/MM/DD`) are allowed when
    anchored within `+-calendar_anchor_years` (default 5) of any calendar year present
    in `source_texts`, permitting resolved relative time expressions while strictly
    blocking fabricated ports, file paths, versions, SHAs, and error codes.
    """
    fact_lits = extract_hard_literals(fact or "")
    if not fact_lits:
        return True, []

    joined = " ".join(str(s or "") for s in (source_texts or ()))
    hay = joined.lower()
    hay_norm = _norm_key(hay)
    src_years = _extract_source_years(hay)
    tol = max(0, int(calendar_anchor_years))

    missing: list[str] = []
    for lit in fact_lits:
        if _is_exempt_prose_compound(lit):
            continue
        low = lit.lower()
        if low in hay:
            continue
        norm_lit = _norm_key(low)
        if len(norm_lit) >= 3 and norm_lit in hay_norm:
            continue

        cal_year = _extract_calendar_year(low)
        if cal_year is not None and src_years:
            if any(abs(cal_year - sy) <= tol for sy in src_years):
                continue

        missing.append(lit)

    return len(missing) == 0, missing


def check_chronological_freshness(
    new_fact: str,
    targets: Sequence[tuple[str, float]],
) -> tuple[bool, dict[str, Any]]:
    """Reject temporal-reversal supersession that drops newest-unique literals while
    preserving older-unique literals.

    `targets` is a sequence of `(text, timestamp_seconds)` tuples.
    """
    if len(targets) < 2:
        return True, {"reason": "fewer_than_two_targets"}

    newest_idx = max(range(len(targets)), key=lambda i: float(targets[i][1]))
    newest_ts = float(targets[newest_idx][1])
    older_indices = [i for i in range(len(targets)) if float(targets[i][1]) < newest_ts]
    if not older_indices:
        return True, {"reason": "equal_timestamps"}

    new_lits = {
        lit.lower()
        for lit in extract_hard_literals(targets[newest_idx][0])
        if not _is_exempt_prose_compound(lit)
    }
    old_lits: set[str] = set()
    for oi in older_indices:
        for lit in extract_hard_literals(targets[oi][0]):
            if not _is_exempt_prose_compound(lit):
                old_lits.add(lit.lower())

    only_new = sorted(new_lits - old_lits)
    only_old = sorted(old_lits - new_lits)
    if not only_new or not only_old:
        return True, {"only_new": only_new, "only_old": only_old}

    f_low = (new_fact or "").lower()
    f_norm = _norm_key(f_low)

    def _contains(lit: str) -> bool:
        return lit in f_low or (len(_norm_key(lit)) >= 3 and _norm_key(lit) in f_norm)

    has_new = any(_contains(x) for x in only_new)
    has_old = any(_contains(x) for x in only_old)
    if not has_new and has_old:
        return False, {
            "reason": "chronological_reversal",
            "dropped_newest_literals": only_new,
            "retained_older_literals": [x for x in only_old if _contains(x)],
        }
    return True, {"only_new": only_new, "only_old": only_old}


def check_lossless_merge(
    merged_fact: str,
    source_facts: Sequence[str],
    *,
    min_length_ratio: float = 0.65,
) -> tuple[bool, dict[str, Any]]:
    """Reject lossy multi-fact merges that drop required hard literals or collapse length."""
    sources = [str(s or "").strip() for s in (source_facts or ()) if str(s or "").strip()]
    if len(sources) < 2:
        return False, {"reason": "fewer_than_two_sources"}

    merged = (merged_fact or "").strip()
    max_len = max(len(s) for s in sources)
    min_len = int(float(min_length_ratio) * float(max_len))
    if len(merged) < min_len:
        return False, {
            "reason": "length_collapsed",
            "merged_len": len(merged),
            "min_required_len": min_len,
        }

    req_lits: set[str] = set()
    for src in sources:
        for lit in extract_hard_literals(src):
            if not _is_exempt_prose_compound(lit):
                req_lits.add(lit.lower())

    f_low = merged.lower()
    f_norm = _norm_key(f_low)
    missing = sorted(
        lit
        for lit in req_lits
        if lit not in f_low and not (len(_norm_key(lit)) >= 3 and _norm_key(lit) in f_norm)
    )
    if missing:
        return False, {"reason": "missing_source_literals", "missing_literals": missing}

    return True, {"preserved_literals": len(req_lits), "merged_len": len(merged)}
