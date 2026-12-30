"""A recall shadow that has gone quiet, or whose second scorer fails, must give an alert (review of 2026-12-30).

The report gave none: not after 20 days without a row, and not when the second scorer failed for every prompt.
Gaps / not covered: made-up rows in the form that the two writers use; the gate's rows are written by the real
gate in one test, the shadow's rows by hand. The limits were tried on the live logs of mbp-max by hand.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import memory_observability_report as mor  # noqa: E402
from ops.shadow_health import PROMPT_DECISIONS, shadow_health_alerts  # noqa: E402

NOW = datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc)
EASTERN = timezone(timedelta(hours=-5))
GOOD = {"second": {"model": "d", "latency_ms": 300}}
BAD = {"second": {"model": "d", "latency_ms": 60000}, "second_error": "BackendError: PRIVATE timed out"}


@pytest.fixture
def logs(tmp_path):
    """`write(shadow=..., ledger=...)`: groups of (hours ago, number, fields); gives what the check says."""
    log, ledger = tmp_path / "decider/recall_shadow.jsonl", tmp_path / "recall-gate/ledger.jsonl"
    log.parent.mkdir()
    ledger.parent.mkdir()

    def write(shadow=(), prompts=(), lines_each=3):
        text = ""
        for hours, n, fields in shadow:
            for i in range(n):
                ts = (NOW - timedelta(hours=hours, seconds=i)).astimezone(EASTERN).strftime("%Y-%m-%dT%H:%M:%S%z")
                text += json.dumps({"ts": ts, "status": "ok", "prompt": "PRIVATE", **fields}) + "\n"
        if text:
            log.write_text(text)
        text = ""
        for hours, n, decision in prompts:
            for i in range(n):
                ts = (NOW - timedelta(hours=hours, seconds=i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                row = {"ts": ts, "session_id": "PRIVATE", "prompt_sha": f"{hours}-{i}", "decision": decision, "name": "PRIVATE"}
                text += (json.dumps(row) + "\n") * lines_each
        if text:
            ledger.write_text(text)
        return shadow_health_alerts(log, ledger, now=NOW)

    write.log, write.ledger = log, ledger
    return write


def test_a_shadow_that_writes_and_a_second_scorer_that_answers_give_no_alert(logs):
    assert logs(shadow=[(1, 100, GOOD), (30, 100, GOOD)], prompts=[(1, 100, "inject")]) == []


def test_prompts_without_a_row_for_days_are_an_alert(logs):
    (alert,) = logs(shadow=[(20 * 24, 200, GOOD)], prompts=[(1, 30, "inject"), (100, 5, "repeat"), (101, 5, "undelivered")])
    assert (alert["severity"], alert["surface"]) == ("high", "recall_shadow")
    assert "since 2026-12-10 18:00 UTC" in alert["message"] and "40 prompts" in alert["message"]
    assert "PRIVATE" not in str(alert)


@pytest.mark.parametrize(
    "shadow, prompts",
    [
        ([(480, 50, GOOD)], []),
        ([(480, 50, GOOD)], [(1, 200, "not_a_prompt")]),
        ([(480, 50, GOOD)], [(1, 19, "inject")]),
        ([(480, 50, GOOD)], [(481, 200, "inject")]),
        ([(47, 50, GOOD)], [(1, 200, "inject")]),
    ],
    ids=["nobody typed", "only notices", "too few prompts", "prompts before the last row", "under two days"],
)
def test_quiet_for_a_good_reason_is_no_alert(logs, shadow, prompts):
    assert logs(shadow=shadow, prompts=prompts) == []


@pytest.mark.parametrize("session", ["sess-1", "sess-2", "t"])
def test_a_row_of_a_hook_test_does_not_hide_a_quiet_shadow(logs, session):
    test_rows = (1, 30, {**BAD, "session_id": session})
    (alert,) = logs(shadow=[(60, 50, {**GOOD, "session_id": "a-real-chat"}), test_rows], prompts=[(2, 30, "inject")])
    assert alert["severity"] == "high" and "since 2026-12-28 06:00 UTC" in alert["message"]


def test_the_limits_of_quiet(logs):
    assert "20 prompts" in logs(shadow=[(49, 1, GOOD)], prompts=[(1, 20, "inject")])[0]["message"]


def test_a_node_without_the_shadow_gives_no_alert_and_one_that_never_wrote_does(logs):
    prompts = [(1, 25, "inject")]
    assert logs(prompts=prompts) == []
    switch = logs.log.parent / "recall_shadow_backend"
    switch.write_text("typed\n")
    (alert,) = logs(prompts=prompts)
    assert "no row at all" in alert["message"] and "25 prompts" in alert["message"]


def test_a_shadow_switched_off_gives_no_alert(logs):
    (logs.log.parent / "RECALL_SHADOW_OFF").touch()
    assert logs(shadow=[(480, 50, GOOD), (47, 50, BAD)], prompts=[(1, 200, "inject")]) == []


@pytest.mark.parametrize(
    "good, bad, alerts",
    [([(1, 9)], [(2, 11)], 1), ([(1, 10)], [(2, 10)], 0), ([], [(1, 19)], 0), ([(1, 20)], [(60, 500)], 0), ([(60, 500)], [(1, 20)], 1)],
    ids=["most failed", "half failed", "too few", "failures of long ago", "good answers of long ago"],
)
def test_a_second_scorer_that_mostly_fails_is_an_alert(logs, good, bad, alerts):
    got = logs(shadow=[(h, n, GOOD) for h, n in good] + [(h, n, BAD) for h, n in bad])
    assert len(got) == alerts and "PRIVATE" not in str(got)
    if got:
        assert got[0]["severity"] == "medium" and f"{bad[0][1]} of 20 prompts" in got[0]["message"]


def test_lines_that_are_no_rows_do_not_stop_the_check(logs):
    logs(shadow=[(480, 1, GOOD)], prompts=[(1, 20, "inject")])
    junk = '\n{"ts": \nnull\n[1]\n"ts"\n{"ts": 5}\n{"no": "ts"}\n{"ts": "0001-01-01T00:00:00+05:00"}\n{"ts": "soon"}\n'
    for path in (logs.log, logs.ledger):
        path.write_text(junk + path.read_text() + junk)
    assert len(shadow_health_alerts(logs.log, logs.ledger, now=NOW)) == 1


def test_the_ledger_words_and_form_are_those_of_the_real_gate(logs, monkeypatch):
    assert PROMPT_DECISIONS < mor._ALLOWED_DECISIONS  # that list is checked against the gate's own code
    gate_dir = ROOT.parent.parent / "harness" / "recall_gate"
    if not gate_dir.is_dir():
        pytest.skip("monorepo harness/recall_gate is not present in standalone checkout")
    monkeypatch.syspath_prepend(str(gate_dir))
    import recall_gate

    monkeypatch.setattr(recall_gate, "STATE", str(logs.ledger.parent))
    for i in range(20):
        gate = recall_gate.Gate("s1", f"how do I repair part {i} of the memory server?")
        gate.admit("a-memory", 0.7, "text")
        gate.admit("another-memory", 0.6, "text")
        gate.close()
    logs(shadow=[(480, 1, GOOD)])
    soon = datetime.now(timezone.utc) + timedelta(seconds=1)  # the gate rounds its time, up to half a millisecond ahead
    (alert,) = shadow_health_alerts(logs.log, logs.ledger, now=soon)
    assert "20 prompts" in alert["message"]


def test_the_report_gives_the_alert_of_a_quiet_shadow(logs, tmp_path):
    alerts = logs(shadow=[(480, 50, GOOD)], prompts=[(20, 30, "inject")])  # true at every later clock time too
    absent = ("db_path", "state_dir", "md_dir", "hindsight_dir", "repo_root", "work_tmp", "forgetting_audit_path")
    rep = mor.build_observability_report(
        recall_shadow_log=logs.log, recall_gate_ledger=logs.ledger, probe_hindsight=False,
        **{name: tmp_path / "absent" / name for name in absent},
    )  # fmt: skip
    assert len(alerts) == 1 and alerts[0] in rep["alerts"]
