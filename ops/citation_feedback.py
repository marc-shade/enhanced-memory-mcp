#!/usr/bin/env python3
"""Close the retrieval_log.cited feedback loop from recall-gate ledger & transcripts.

Reads injected memories from ~/.local/state/recall-gate/ledger.jsonl (decision='inject')
with their injection timestamps, and compares each injected memory's distinctive tokens
strictly against assistant responses emitted AT OR AFTER the injection timestamp in the
matching Claude Code or Codex session transcript.

Dry-run by default; pass --apply to write.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory_paths import get_db_path  # noqa: E402
from ops.retrieval_log import init_schema, record_utility  # noqa: E402

DEFAULT_LEDGER = Path.home() / ".local/state/recall-gate/ledger.jsonl"
DEFAULT_TRANSCRIPT_ROOTS = (
    Path.home() / ".claude/projects",
    Path.home() / ".codex/sessions",
    Path.home() / ".codex/archived_sessions",
)
DEFAULT_LIMIT_ROWS = 20_000
MAX_RAW_TRANSCRIPT_BYTES = 512_000_000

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
    """Concatenate strictly timed assistant turns at or after `inject_epoch`.

    Returns (joined_text, undated_turn_count). Undated turns are never attributed
    as post-injection citations because their timing relative to injection is unknown.
    """
    selected: list[str] = []
    undated = 0
    for turn_epoch, text in turns:
        if turn_epoch is None:
            undated += 1
            continue
        if turn_epoch < inject_epoch:
            continue
        selected.append(text)
    return "\n".join(selected), undated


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


def evaluate_ledger(
    *,
    db_path: Path,
    ledger_path: Path = DEFAULT_LEDGER,
    transcript_roots: tuple[Path, ...] = DEFAULT_TRANSCRIPT_ROOTS,
    apply: bool = False,
    limit_rows: int = DEFAULT_LIMIT_ROWS,
) -> dict[str, Any]:
    """Evaluate injected ledger rows against post-injection turns in matching transcripts."""
    if not ledger_path.is_file():
        return {"ok": False, "error": f"ledger missing: {ledger_path}"}
    earliest_inject: dict[tuple[str, str], float | None] = {}
    all_lines = ledger_path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = all_lines[-limit_rows:] if limit_rows and limit_rows > 0 else all_lines
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("decision") != "inject":
            continue
        sid = str(d.get("session_id") or "").strip()
        name = str(d.get("name") or d.get("memory") or "").strip()
        if not sid or not name:
            continue
        ep = _parse_iso_epoch(d.get("ts"))
        key = (sid, name)
        if key not in earliest_inject:
            earliest_inject[key] = ep
        elif ep is not None and (earliest_inject[key] is None or ep < earliest_inject[key]):
            earliest_inject[key] = ep

    injects = list(earliest_inject.items())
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
    finally:
        conn.close()

    turn_cache: dict[str, tuple[list[tuple[float | None, str]], bool]] = {}
    evaluated = 0
    cited_count = 0
    missing_transcript = 0
    truncated_skipped = 0
    untimed_skipped = 0
    missing_entity = 0
    written = 0
    log_updates = 0
    gate_rows_inserted = 0

    if apply:
        init_schema(str(db_path))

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
        if sid not in turn_cache:
            turn_cache[sid] = _assistant_turns_from_jsonl(tpath)
        turns, was_truncated = turn_cache[sid]
        eid, obs = entity_map[name]
        post_text, undated_turns = _post_injection_text(turns, inject_ep)
        cited, score, evidence = score_citation(name, obs, post_text)
        # Do not record a false negative when transcript completeness or turn timing is unknown.
        if not cited and was_truncated:
            truncated_skipped += 1
            continue
        if not cited and not post_text and undated_turns > 0:
            untimed_skipped += 1
            continue
        evaluated += 1
        if cited:
            cited_count += 1
        if apply:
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
