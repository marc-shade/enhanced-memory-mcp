"""Alerts for a recall shadow that has gone quiet, or whose second scorer no longer answers.

`memory_observability_report.py` judges the rows that the shadow (harness/decider/recall_shadow.py)
wrote. A shadow that writes nothing leaves no row to judge: with 20 days of silence that report gave no
alert, because it falls back to its all-time figures (review of 2026-12-30). It does not look at the
second scorer at all.

Quiet is measured against the recall gate's ledger, not against the clock. Both are written for the same
prompts, so many prompts in the ledger and no row in the shadow's log is a fault, and a holiday is not.
A node without the shadow gives no alert, and neither does one where it is switched off with the file
RECALL_SHADOW_OFF. Rows of TEST_SESSIONS are not looked at: one of them would hide a quiet shadow.
Read-only; a message holds counts and times, never the text of a row.

Gaps / not covered: rows that the shadow writes with status `error` count as life, because the report
itself has an alert for the error rate. A shadow and a gate that both stopped look like no prompts. A
log that cannot be read gives no alert here; the report shows it as `unreadable`. The alert comes late when
few prompts are typed: replayed at 27 moments on the logs of mbp-max, after 78 hours (median), at most 336.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

WINDOW = timedelta(days=2)  # long enough that one night with a node switched off is no alert
MIN_COUNT = 20  # prompts without a row, or second opinions asked for: fewer prove nothing
# The ledger's words for a candidate of a prompt that a person typed; a notice is `not_a_prompt`.
PROMPT_DECISIONS = frozenset({"inject", "repeat", "undelivered"})
# Hook tests that ran with the real home left rows of these sessions in the live log (mbp-max, 2026-12-30:
# 233 rows). The log stays as it is; this check and the learner (neural_controller/shadow_daemon.py) skip them.
TEST_SESSIONS = frozenset({"sess-1", "sess-2", "t"})


def _rows(path: Path) -> Iterator[tuple[datetime, dict[str, Any]]]:
    """(time in UTC, row) for each line of a JSONL file that holds an object with a readable `ts`, without tests."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                ts = datetime.fromisoformat(row["ts"])
                ts = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            if str(row.get("session_id")) not in TEST_SESSIONS:
                yield ts, row


def _switched_on(state: Path) -> bool:
    try:
        return (state / "recall_shadow_backend").read_text(encoding="utf-8").strip() == "typed"
    except (OSError, ValueError):
        return False


def shadow_health_alerts(shadow_log: Path, gate_ledger: Path, now: datetime | None = None) -> list[dict[str, str]]:
    """Zero, one or two alerts in the form of `compute_alerts`."""
    now = now or datetime.now(timezone.utc)
    since = now - WINDOW
    last: datetime | None = None
    asked = failed = 0
    try:
        for ts, row in _rows(shadow_log):
            if ts > now:
                continue
            last = ts if last is None or ts > last else last
            if ts >= since and ("second" in row or "second_error" in row):
                asked += 1
                failed += "second_error" in row
        if (shadow_log.parent / "RECALL_SHADOW_OFF").exists() or not (last or _switched_on(shadow_log.parent)):
            return []
        # A prompt has one ledger line per candidate.
        quiet_from = since if last is None else last
        missed = {
            (str(row.get("session_id")), str(row.get("prompt_sha")))
            for ts, row in _rows(gate_ledger)
            if quiet_from < ts <= now and str(row.get("decision")) in PROMPT_DECISIONS
        }
    except OSError:
        return []
    alerts = []
    if quiet_from <= since and len(missed) >= MIN_COUNT:
        when = f"since {last:%Y-%m-%d %H:%M} UTC" if last else "at all"
        alerts.append({
            "severity": "high",
            "surface": "recall_shadow",
            "message": (
                f"The recall shadow has written no row {when}, while the recall gate saw {len(missed)} prompts. "
                "If this is on purpose, create the file RECALL_SHADOW_OFF beside its log."
            ),
        })
    if asked >= MIN_COUNT and failed * 2 > asked:
        alerts.append({
            "severity": "medium",
            "surface": "recall_shadow",
            "message": f"The second scorer of the recall shadow failed for {failed} of {asked} prompts (last {WINDOW.days}d).",
        })
    return alerts
