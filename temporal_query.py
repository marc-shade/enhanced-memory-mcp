#!/usr/bin/env python3
"""
Natural-language temporal query parsing and soft temporal scoring.

Uses the standalone MIT `text2date` (`hs-date-1`, 4.8M weights, pure numpy,
CPU-only, ~1-9 ms per query) to extract ALL date ranges mentioned in a recall
query without any LLM call or GPU.

Unlike wrappers that collapse multiple ranges to the first hit, this module
preserves every extracted range (`"compare May 2025 and June 2026"` yields both
months). When `text2date` is absent in a minimal environment, functions degrade
cleanly to no ranges and report `available=False`.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
import threading
from typing import Any, Optional

logger = logging.getLogger("enhanced-memory.temporal_query")

_PARSER_LOCK = threading.Lock()
_PARSER: Any = None
_PARSER_LOAD_FAILED = False


def _get_parser() -> Any:
    """Lazily initialize the process-wide `text2date.Parser` singleton."""
    global _PARSER, _PARSER_LOAD_FAILED
    if _PARSER is not None:
        return _PARSER
    if _PARSER_LOAD_FAILED:
        return None
    with _PARSER_LOCK:
        if _PARSER is not None:
            return _PARSER
        if _PARSER_LOAD_FAILED:
            return None
        try:
            import text2date  # type: ignore[import-not-found]

            _PARSER = text2date.Parser()
            return _PARSER
        except Exception as exc:
            _PARSER_LOAD_FAILED = True
            logger.debug("text2date unavailable; temporal parsing disabled (%s)", exc)
            return None


def temporal_backend_available() -> bool:
    """Return True iff the local `text2date` numpy parser loaded cleanly."""
    return _get_parser() is not None


def temporal_boost_weight() -> float:
    """Bounded score multiplier for memories overlapping a queried date range.

    Env: `MEMORY_TEMPORAL_BOOST` (default `0.15`, clamped to `[0.0, 0.5]`).
    `0` disables temporal boosting while still reporting extracted ranges.
    """
    try:
        val = float(os.environ.get("MEMORY_TEMPORAL_BOOST", "0.15"))
    except ValueError:
        val = 0.15
    return min(0.5, max(0.0, val))


def parse_temporal_ranges(
    query: str,
    reference_date: Optional[_dt.date] = None,
) -> list[dict[str, Optional[str]]]:
    """Extract all date ranges named in `query` relative to `reference_date`.

    Returns a list of `{"start": "YYYY-MM-DD" | None, "end": "YYYY-MM-DD" | None}`
    dicts (preserving multi-range queries and open-ended ranges like "before 2020").
    Returns `[]` when the query names no date or when `text2date` is unavailable.
    """
    if not query or not query.strip():
        return []
    parser = _get_parser()
    if parser is None:
        return []
    ref = reference_date or _dt.date.today()
    try:
        raw_ranges = parser.parse(query, ref)
    except Exception as exc:
        logger.debug("text2date parse failed (%s)", exc)
        return []
    out: list[dict[str, Optional[str]]] = []
    for rng in raw_ranges or ():
        start = getattr(rng, "start", None)
        end = getattr(rng, "end", None)
        if start is None and end is None:
            continue
        out.append(
            {
                "start": start.isoformat() if isinstance(start, _dt.date) else None,
                "end": end.isoformat() if isinstance(end, _dt.date) else None,
            }
        )
    return out


def _parse_iso_date(value: Any) -> Optional[_dt.date]:
    """Parse an ISO-8601 date or SQLite timestamp string into a `date`."""
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    s = str(value).strip()
    if len(s) < 10:
        return None
    try:
        return _dt.date.fromisoformat(s[:10])
    except ValueError:
        return None


def temporal_overlap_score(
    entity_timestamps: dict[str, Any],
    ranges: list[dict[str, Optional[str]]],
    *,
    near_window_days: int = 7,
) -> float:
    """Compute overlap score in `{0.0, 0.5, 1.0}` between an entity and date ranges.

    Checks `created_at`, `updated_at`, `valid_from`, and `valid_until` (never
    `last_accessed` alone, since simply reading an old memory should not make
    it look like it occurred today).
    - `1.0`: an entity timestamp (or `[valid_from, valid_until]` interval) falls
      inside at least one extracted range.
    - `0.5`: an entity timestamp falls within `near_window_days` of a range edge.
    - `0.0`: no overlap or no entity timestamps available.
    """
    if not ranges or not entity_timestamps:
        return 0.0

    point_dates: list[_dt.date] = []
    for key in ("created_at", "updated_at", "valid_from"):
        d = _parse_iso_date(entity_timestamps.get(key))
        if d is not None:
            point_dates.append(d)

    valid_from = _parse_iso_date(entity_timestamps.get("valid_from")) or _parse_iso_date(
        entity_timestamps.get("created_at")
    )
    valid_until = _parse_iso_date(entity_timestamps.get("valid_until"))

    if not point_dates and valid_from is None and valid_until is None:
        return 0.0

    best = 0.0
    pad = _dt.timedelta(days=max(0, near_window_days))

    for rng in ranges:
        r_start = _parse_iso_date(rng.get("start"))
        r_end = _parse_iso_date(rng.get("end"))
        if r_start is None and r_end is None:
            continue

        # 1. Point overlap check (created_at / updated_at / valid_from)
        for d in point_dates:
            in_start = r_start is None or d >= r_start
            in_end = r_end is None or d <= r_end
            if in_start and in_end:
                return 1.0
            near_start = r_start is None or d >= (r_start - pad)
            near_end = r_end is None or d <= (r_end + pad)
            if near_start and near_end:
                best = max(best, 0.5)

        # 2. Interval overlap check if entity carries an explicit valid_until
        if valid_from is not None and valid_until is not None:
            lo_ok = r_end is None or valid_from <= r_end
            hi_ok = r_start is None or valid_until >= r_start
            if lo_ok and hi_ok:
                return 1.0

    return best
