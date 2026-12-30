#!/usr/bin/env python3
"""Close the retrieval_log.cited feedback loop from recall-gate ledger & transcripts.

Reads injected memories from ~/.local/state/recall-gate/ledger.jsonl (decision='inject')
with their injection timestamps, and compares each injected memory's distinctive tokens
strictly against assistant responses emitted AT OR AFTER the injection timestamp in the
matching Claude Code or Codex session transcript.

A mark (`cited`) says that the answer is on the subject of the note. It is no proof that the note was
used; the measurements below show how far it is from one.

Only the first SCORED_CHARS characters after the injection are scored, and each run measures what
the same scorer gives for notes that the gate never named (`chance_rate`, beside `citation_rate`).
Those notes are mostly about other subjects. When the two rates are too close (`told_apart`), nothing
is written.

Measured 2026-12-30 on mbp-max, 626 injections with a transcript in 117 sessions, 5 never-named notes
for each; candidates, split (by session) and the rule of choice were fixed before:
                                 choice half (501)            other half (125)
    text after the injection     injected  never  distance    injected  never  distance
    all (before the repair)        84.6 %  69.9 %   14.7        55.2 %  26.6 %   28.6
    first 4,000 characters         55.7 %  27.9 %   27.8        49.6 %  18.2 %   31.4
    first 2,000 characters         41.3 %  14.8 %   26.5        33.6 %   8.6 %   25.0
    first 1,000 characters         25.5 %   6.3 %   19.3        17.6 %   3.7 %   13.9
2,000 has the largest distance of the limits that `told_apart` accepts (4,000 is not accepted).

The same note before and after its injection, on equally long pieces of text (mbp-max, 2026-12-30):
    measurement                                       before    after
    of the repair                                     35.3 %    39.8 %
    of the review: 308 pairs in 8 long chats          35.7 %    43.5 %
The review's difference is 7.8 points (95 % interval over whole chats 0.0 to 12.3), so about four of
five of these marks would be there without the injection. Two more controls: an injected note got the
mark on 17.0 % of the texts of other chats, and a note that the shadow proposed but the gate did not
inject on 28.3 %. None of these three controls passes the factor 2 of `told_apart`.

How many injections `told_apart` needs depends on the chats. Replayed by date on mbp-max, the first
pass came between 106 and 354 pairs. Its Claude chats alone did not pass with 301 pairs (33.9 %
against 15.3 %); its Codex chats alone passed with 290 (46.6 % against 12.5 %). A computer that does
not pass gets no marks, on purpose; the main report says so.

Dry-run by default; pass --apply to write.

Gaps / not covered: whether a note was used is not measured at all. Pairs of one session are not
independent. The measurements are from one computer.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory_paths import get_db_path  # noqa: E402
from ops.memory_compounding_report import _wilson  # noqa: E402
from ops.retrieval_log import init_schema, record_utility  # noqa: E402

DEFAULT_LEDGER = Path.home() / ".local/state/recall-gate/ledger.jsonl"
DEFAULT_TRANSCRIPT_ROOTS = (
    Path.home() / ".claude/projects",
    Path.home() / ".codex/sessions",
    Path.home() / ".codex/archived_sessions",
)
DEFAULT_LIMIT_ROWS = 20_000
MAX_RAW_TRANSCRIPT_BYTES = 512_000_000
SCORED_CHARS = 2_000  # assistant text after an injection; see the measurement above
CHANCE_NOTES_PER_PAIR = 5
# Stands in front of the evidence of every mark made with this limit; ops/take_back_marks.py tells the
# marks from before the limit by its absence.
MARK_PREFIX = f"first{SCORED_CHARS}:"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]{4,}")
_STOP = frozenset(
    "that this with from have been will your they them their what when where which "
    "about into over after before also just more most some such only than then "
    "true false none null memory reference feedback project harness system agent "
    "claude codex file path line check test note rule".split()
)


def _parse_iso_epoch(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def extract_distinctive_tokens(name: str, observation: str = "") -> set[str]:
    """Extract high-signal identifier tokens from an entity name and first observation."""
    raw = f"{name} {(observation or '')[:400]}"
    tokens: set[str] = set()
    for m in _TOKEN_RE.finditer(raw):
        tok = m.group(0).strip(".,:;()[]{}\"'`").lower()
        if len(tok) < 5 or tok in _STOP:
            continue
        if tok.isdigit() and len(tok) < 4:
            continue
        tokens.add(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if len(part) >= 5 and part not in _STOP and not part.isdigit():
                    tokens.add(part)
    return tokens


def _assistant_turns_from_jsonl(
    path: Path,
    max_bytes: int = 20_000_000,
    max_raw_bytes: int = MAX_RAW_TRANSCRIPT_BYTES,
) -> tuple[list[tuple[float | None, str]], bool]:
    """Extract (epoch_or_None, lowercase_text) for assistant turns; report truncation.

    Streams through large non-assistant lines (such as tool outputs and base64 images)
    without prematurely truncating long sessions at 20 MB of raw file size. `max_bytes`
    bounds assistant-candidate JSONL bytes, and `max_raw_bytes` bounds total file scan.
    Marks `truncated=True` when either limit is exceeded or a non-empty JSONL line
    cannot be parsed (including any cut-off final record without a trailing newline).
    """
    turns: list[tuple[float | None, str]] = []
    assistant_seen = 0
    raw_seen = 0
    truncated = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line_len = len(line)
                raw_seen += line_len
                if raw_seen > max_raw_bytes:
                    truncated = True
                    break
                if not line.strip():
                    continue
                has_assistant_marker = '"assistant"' in line or "'assistant'" in line
                if not has_assistant_marker:
                    if not line.endswith("\n"):
                        try:
                            json.loads(line)
                        except ValueError:
                            truncated = True
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    truncated = True
                    continue
                if not isinstance(obj, dict):
                    continue
                turn_ts = _parse_iso_epoch(obj.get("timestamp") or obj.get("ts"))
                role = obj.get("type") or obj.get("role")
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
                texts: list[str] = []
                if role == "assistant" or msg.get("role") == "assistant":
                    content = msg.get("content")
                    if isinstance(content, str):
                        texts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and isinstance(item.get("text"), str):
                                texts.append(item["text"])
                payload = obj.get("payload")
                if isinstance(payload, dict) and payload.get("role") == "assistant":
                    for item in payload.get("content") or []:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            texts.append(item["text"])
                if texts:
                    joined = "\n".join(texts).lower()
                    # Bound extracted assistant text (plus per-turn framing overhead) rather
                    # than raw tool_use/image JSONL bytes so long sessions are not cut short.
                    assistant_seen += len(joined) + 32
                    if assistant_seen > max_bytes:
                        truncated = True
                        break
                    turns.append((turn_ts, joined))
    except OSError:
        return [], False
    return turns, truncated


def _post_injection_text(
    turns: list[tuple[float | None, str]], inject_epoch: float
) -> tuple[str, int]:
    """Concatenate strictly timed assistant turns at or after `inject_epoch`, up to SCORED_CHARS.

    Returns (joined_text, undated_turn_count). Undated turns are never attributed
    as post-injection citations because their timing relative to injection is unknown.
    """
    selected: list[str] = []
    size = 0
    undated = 0
    for turn_epoch, text in turns:
        if turn_epoch is None:
            undated += 1
            continue
        if turn_epoch < inject_epoch:
            continue
        selected.append(text[:SCORED_CHARS])
        size += len(text) + 1
        if size > SCORED_CHARS:
            break
    return "\n".join(selected)[:SCORED_CHARS], undated


def find_session_transcripts(
    session_ids: set[str], roots: tuple[Path, ...] = DEFAULT_TRANSCRIPT_ROOTS
) -> dict[str, Path]:
    """Map session_id -> transcript JSONL file when present under roots."""
    found: dict[str, Path] = {}
    if not session_ids:
        return found
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if not fn.endswith(".jsonl"):
                    continue
                stem = fn[:-6]
                if stem in session_ids and stem not in found:
                    found[stem] = Path(dirpath) / fn
                else:
                    for sid in session_ids:
                        if sid not in found and sid in fn:
                            found[sid] = Path(dirpath) / fn
    return found


def score_citation(entity_name: str, observation: str, assistant_text: str) -> tuple[bool, float, str]:
    """Score whether assistant_text reflects usage of an injected memory."""
    if not assistant_text:
        return False, 0.0, "no_assistant_text_after_inject"
    lname = (entity_name or "").strip().lower()
    if lname and len(lname) >= 8 and lname in assistant_text:
        return True, 1.0, f"exact_name:{lname[:60]}"
    tokens = extract_distinctive_tokens(entity_name, observation)
    if not tokens:
        return False, 0.0, "no_distinctive_tokens"
    matched = sorted(t for t in tokens if t in assistant_text)
    ratio = len(matched) / max(1, min(len(tokens), 12))
    score = round(min(1.0, ratio), 3)
    cited = len(matched) >= 3 or (len(matched) >= 2 and score >= 0.4)
    evidence = f"matched={len(matched)}/{len(tokens)}:{','.join(matched[:5])}"
    return cited, score, evidence


def told_apart(cited: int, evaluated: int, chance_cited: int, chance_scored: int) -> bool:
    """True when the marks tell the injected notes apart from notes on other subjects: the low end of
    the 95 % interval of the citation rate is at least twice the high end of that of the chance rate.

    The chance rate p0 comes from notes that the gate never named, and most of these are on other
    subjects. When the injected notes get marks at the rate p1, at most p0/p1 of the marks would also
    come for a note on another subject; with the factor 2 that is at most half of them, even at the bad
    ends of both intervals. A pass says nothing about an unused note on the SAME subject: such a note
    gets the mark nearly as often (text at the top of this file). Few pairs give wide intervals and do
    not pass, and neither does a run that could not measure the chance rate.
    """
    return _wilson(cited, evaluated)[0] >= 2 * _wilson(chance_cited, chance_scored)[1]


def evaluate_ledger(
    *,
    db_path: Path,
    ledger_path: Path = DEFAULT_LEDGER,
    transcript_roots: tuple[Path, ...] = DEFAULT_TRANSCRIPT_ROOTS,
    apply: bool = False,
    limit_rows: int = DEFAULT_LIMIT_ROWS,
) -> dict[str, Any]:
    """Evaluate injected ledger rows against post-injection turns in matching transcripts.

    Writes only with `apply` and when the run's marks are `told_apart` from notes on other subjects.
    """
    if not ledger_path.is_file():
        return {"ok": False, "error": f"ledger missing: {ledger_path}"}
    earliest_inject: dict[tuple[str, str], float | None] = {}
    named_by_gate: set[str] = set()
    all_lines = ledger_path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = all_lines[-limit_rows:] if limit_rows and limit_rows > 0 else all_lines
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        name = str(d.get("name") or d.get("memory") or "").strip()
        named_by_gate.add(name)
        if d.get("decision") != "inject":
            continue
        sid = str(d.get("session_id") or "").strip()
        if not sid or not name:
            continue
        ep = _parse_iso_epoch(d.get("ts"))
        key = (sid, name)
        if key not in earliest_inject:
            earliest_inject[key] = ep
        elif ep is not None and (earliest_inject[key] is None or ep < earliest_inject[key]):
            earliest_inject[key] = ep

    injects = sorted(earliest_inject.items(), key=lambda kv: kv[0])  # one session after the other
    session_ids = {sid for (sid, _), _ in injects}
    transcripts = find_session_transcripts(session_ids, transcript_roots)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    try:
        entity_map: dict[str, tuple[int, str]] = {}
        for _, name in earliest_inject:
            if name in entity_map:
                continue
            row = conn.execute(
                "SELECT e.id, COALESCE((SELECT o.content FROM observations o "
                "WHERE o.entity_id = e.id ORDER BY o.id LIMIT 1), '') "
                "FROM entities e WHERE e.name = ?",
                (name,),
            ).fetchone()
            if row is not None:
                entity_map[name] = (int(row[0]), str(row[1]))
        # Live notes of the kind that the gate injects, but that it never named: the control.
        conn.row_factory = sqlite3.Row
        never_named = [
            (str(row["name"]), str(row["first_observation"]))
            for row in conn.execute(
                "SELECT e.*, COALESCE((SELECT o.content FROM observations o "
                "WHERE o.entity_id = e.id ORDER BY o.id LIMIT 1), '') AS first_observation "
                "FROM entities e WHERE e.entity_type LIKE 'auto_memory/%' ORDER BY e.name"
            )
            if row["name"] not in named_by_gate
            and all(row[c] is None for c in ("archived_at", "superseded_by") if c in row.keys())
        ]
    finally:
        conn.close()

    read_sid: str | None = None  # only one transcript is held at a time
    turns: list[tuple[float | None, str]] = []
    was_truncated = False
    marks: list[tuple[str, int, str, bool, float, str, float]] = []
    evaluated = 0
    cited_count = 0
    chance_scored = 0
    chance_cited = 0
    missing_transcript = 0
    truncated_skipped = 0
    untimed_skipped = 0
    missing_entity = 0
    written = 0
    log_updates = 0
    gate_rows_inserted = 0

    for (sid, name), inject_ep in injects:
        if name not in entity_map:
            missing_entity += 1
            continue
        if inject_ep is None:
            untimed_skipped += 1
            continue
        tpath = transcripts.get(sid)
        if tpath is None:
            missing_transcript += 1
            continue
        if sid != read_sid:
            read_sid = sid
            turns, was_truncated = _assistant_turns_from_jsonl(tpath)
        eid, obs = entity_map[name]
        post_text, undated_turns = _post_injection_text(turns, inject_ep)
        cited, score, evidence = score_citation(name, obs, post_text)
        # Do not record a false negative when transcript completeness or turn timing is unknown.
        if not cited and was_truncated and len(post_text) < SCORED_CHARS:
            truncated_skipped += 1
            continue
        if not cited and not post_text and undated_turns > 0:
            untimed_skipped += 1
            continue
        evaluated += 1
        if cited:
            cited_count += 1
        # The seed is the pair, so a replay draws the same notes.
        control = random.Random(f"{sid}|{name}")
        for c_name, c_obs in control.sample(never_named, min(CHANCE_NOTES_PER_PAIR, len(never_named))):
            chance_scored += 1
            chance_cited += score_citation(c_name, c_obs, post_text)[0]
        marks.append((sid, eid, name, cited, score, MARK_PREFIX + evidence, inject_ep))

    apart = told_apart(cited_count, evaluated, chance_cited, chance_scored)
    if apply:
        init_schema(str(db_path))
    if apply and apart:
        for sid, eid, name, cited, score, evidence, inject_ep in marks:
            inject_iso = datetime.fromtimestamp(inject_ep, tz=timezone.utc).isoformat()
            res = record_utility(
                sid,
                eid,
                entity_name=name,
                cited=cited,
                utility_score=score,
                evidence=evidence,
                source="recall_gate_transcript",
                db_path=str(db_path),
                retrieved_at=inject_iso,
                record_gate_retrieval=True,
            )
            written += 1
            log_updates += int(res.get("retrieval_log_updated", 0))
            gate_rows_inserted += int(res.get("gate_row_inserted", 0))

    return {
        "ok": True,
        "mode": "apply" if apply else "dry-run",
        "ledger_rows_scanned": len(lines),
        "pairs_in_ledger": len(injects),
        "sessions_with_transcript": len(transcripts),
        "evaluated": evaluated,
        "cited": cited_count,
        "citation_rate": round(cited_count / evaluated, 4) if evaluated else 0.0,
        "chance_rate": round(chance_cited / chance_scored, 4) if chance_scored else None,
        "chance_scored": chance_scored,
        "scored_chars": SCORED_CHARS,
        "told_apart": apart,
        "marks_held_back": 0 if apart else len(marks),
        "missing_transcript": missing_transcript,
        "truncated_skipped": truncated_skipped,
        "untimed_skipped": untimed_skipped,
        "missing_entity": missing_entity,
        "written": written,
        "retrieval_log_updated": log_updates,
        "gate_rows_inserted": gate_rows_inserted,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(get_db_path()))
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT_ROWS)
    args = ap.parse_args(argv)
    report = evaluate_ledger(
        db_path=Path(args.db).expanduser(),
        ledger_path=Path(args.ledger).expanduser(),
        apply=args.apply,
        limit_rows=args.limit,
    )
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
