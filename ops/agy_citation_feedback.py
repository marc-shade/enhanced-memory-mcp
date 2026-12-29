#!/usr/bin/env python3
"""Antigravity + multi-harness citation feedback evaluator.

Why this exists:
The existing citation feedback job scanned only `~/.claude/projects` and `~/.codex/sessions`,
leaving Antigravity (`~/.gemini/antigravity-cli/brain/<conversation-id>/.system_generated/logs/transcript.jsonl`)
invisible to closed-loop memory utility scoring.

Reads injected memories from `~/.local/state/recall-gate/ledger.jsonl` (decision='inject')
and matches each injected entity's distinctive tokens strictly against assistant outputs
emitted AT OR AFTER the injection timestamp in Claude Code, Codex, OR Antigravity transcripts.

Dry-run by default; pass --apply to record into `retrieval_utility` (idempotent upsert).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_paths import get_db_path  # noqa: E402

DEFAULT_LEDGER = Path.home() / ".local" / "state" / "recall-gate" / "ledger.jsonl"
DEFAULT_AGY_ROOT = Path.home() / ".gemini" / "antigravity-cli" / "brain"
DEFAULT_CLAUDE_ROOT = Path.home() / ".claude" / "projects"
DEFAULT_CODEX_ROOT = Path.home() / ".codex" / "sessions"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]{4,}")
_STOP = frozenset(
    "that this with from have been will your they them their what when where which "
    "about into over after before also just more most some such only than then "
    "true false none null memory reference feedback project harness system agent "
    "claude codex antigravity file path line check test note rule".split()
)


def parse_iso_epoch(ts: Any) -> float | None:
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


def find_antigravity_transcripts(
    session_ids: set[str], agy_root: Path = DEFAULT_AGY_ROOT
) -> tuple[dict[str, Path], int]:
    """Locate Antigravity transcript.jsonl files keyed by conversation UUID.

    Returns (found_map, unreadable_count) so sandbox/permission limits are reported cleanly.
    """
    found: dict[str, Path] = {}
    unreadable = 0
    if not session_ids or not agy_root.is_dir():
        return found, unreadable
    for sid in session_ids:
        if not sid or "/" in sid or ".." in sid:
            continue
        cand = agy_root / sid / ".system_generated" / "logs" / "transcript.jsonl"
        try:
            if cand.is_file():
                found[sid] = cand
        except OSError:
            unreadable += 1
    return found, unreadable


def extract_assistant_turns(path: Path, max_bytes: int = 20_000_000) -> tuple[list[tuple[float | None, str]], bool]:
    """Extract (epoch_or_None, lowercase_text) across Claude, Codex, and Antigravity JSONL formats."""
    turns: list[tuple[float | None, str]] = []
    seen = 0
    truncated = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                seen += len(line)
                if seen > max_bytes:
                    truncated = True
                    break
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    truncated = True
                    continue
                if not isinstance(obj, dict):
                    continue
                turn_ts = parse_iso_epoch(
                    obj.get("timestamp") or obj.get("ts") or obj.get("created_at") or obj.get("createdAt")
                )
                texts: list[str] = []

                # Format 1: Claude / Antigravity PLANNER_RESPONSE / generic message envelope
                role = str(obj.get("type") or obj.get("role") or "").strip().lower()
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
                msg_role = str(msg.get("role") or "").strip().lower()
                if role in ("assistant", "model", "planner_response", "agent") or msg_role in ("assistant", "model"):
                    content = msg.get("content") or msg.get("text") or obj.get("response")
                    if isinstance(content, str):
                        texts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and isinstance(item.get("text"), str):
                                texts.append(item["text"])

                # Format 2: Codex payload envelope
                payload = obj.get("payload")
                if isinstance(payload, dict) and str(payload.get("role") or "").strip().lower() in ("assistant", "model"):
                    for item in payload.get("content") or []:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            texts.append(item["text"])

                # Format 3: Parts-array message records
                parts = obj.get("parts")
                if isinstance(parts, list) and (role in ("assistant", "model", "planner_response", "agent")):
                    for part in parts:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            texts.append(part["text"])

                if texts:
                    turns.append((turn_ts, "\n".join(texts).lower()))
    except OSError:
        return [], False
    return turns, truncated


def post_injection_text(turns: list[tuple[float | None, str]], inject_epoch: float) -> tuple[str, int]:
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


def evaluate_agy_citations(
    *,
    db_path: Path | None = None,
    ledger_path: Path = DEFAULT_LEDGER,
    agy_root: Path = DEFAULT_AGY_ROOT,
    apply: bool = False,
) -> dict[str, Any]:
    """Score Antigravity session injections in recall-gate ledger against AGY transcripts."""
    db_p = db_path or get_db_path()
    if not ledger_path.is_file():
        return {"present": False, "reason": f"ledger missing: {ledger_path}"}
    injections: list[dict[str, Any]] = []
    session_ids: set[str] = set()
    with ledger_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("decision") != "inject":
                continue
            sid = str(obj.get("session_id") or "").strip()
            name = str(obj.get("name") or "").strip()
            ep = parse_iso_epoch(obj.get("ts"))
            if sid and name and ep is not None:
                session_ids.add(sid)
                injections.append({"session_id": sid, "name": name, "epoch": ep, "score": obj.get("score")})

    transcripts, unreadable = find_antigravity_transcripts(session_ids, agy_root=agy_root)
    if not transcripts:
        return {
            "present": True,
            "ledger_injections": len(injections),
            "agy_sessions_matched": 0,
            "agy_sessions_unreadable": unreadable,
            "scored": 0,
            "cited": 0,
            "applied": False,
        }

    # Load entity metadata from SQLite (read-only unless apply=True).
    conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=10) if not apply else sqlite3.connect(str(db_p), timeout=15)
    try:
        names = sorted({inj["name"] for inj in injections if inj["session_id"] in transcripts})
        ent_info: dict[str, tuple[int, str]] = {}
        for nm in names:
            row = conn.execute(
                "SELECT e.id, COALESCE((SELECT o.content FROM observations o WHERE o.entity_id=e.id ORDER BY o.id LIMIT 1), '') "
                "FROM entities e WHERE e.name = ? ORDER BY e.id DESC LIMIT 1",
                (nm,),
            ).fetchone()
            if row:
                ent_info[nm] = (int(row[0]), str(row[1]))

        parsed_cache = {sid: extract_assistant_turns(tp) for sid, tp in transcripts.items()}
        scored = 0
        cited_cnt = 0
        results: list[dict[str, Any]] = []
        for inj in injections:
            sid = inj["session_id"]
            if sid not in transcripts or inj["name"] not in ent_info:
                continue
            eid, first_obs = ent_info[inj["name"]]
            tokens = extract_distinctive_tokens(inj["name"], first_obs)
            if not tokens:
                continue
            turns, truncated = parsed_cache[sid]
            post_txt, undated = post_injection_text(turns, inj["epoch"])
            matched = sorted(t for t in tokens if t in post_txt)
            overlap = len(matched) / max(1, min(len(tokens), 8))
            is_cited = len(matched) >= 2 or (inj["name"].lower() in post_txt)
            util = round(min(1.0, overlap if is_cited else 0.0), 4)
            scored += 1
            if is_cited:
                cited_cnt += 1
            results.append({
                "session_id": sid,
                "entity_id": eid,
                "entity_name": inj["name"],
                "cited": is_cited,
                "utility_score": util,
                "matched_tokens": matched[:6],
                "truncated": truncated,
                "undated_turns": undated,
            })

        if apply and results:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_utility (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id     TEXT NOT NULL,
                    entity_id      INTEGER NOT NULL,
                    entity_name    TEXT,
                    cited          INTEGER NOT NULL DEFAULT 0,
                    utility_score  REAL NOT NULL DEFAULT 0.0,
                    evidence       TEXT,
                    source         TEXT NOT NULL DEFAULT 'agy_transcript_feedback',
                    evaluated_at   TIMESTAMP NOT NULL,
                    UNIQUE(session_id, entity_id, source)
                )
                """
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            for r in results:
                conn.execute(
                    """
                    INSERT INTO retrieval_utility
                        (session_id, entity_id, entity_name, cited, utility_score, evidence, source, evaluated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'agy_transcript_feedback', ?)
                    ON CONFLICT(session_id, entity_id, source) DO UPDATE SET
                        cited = MAX(retrieval_utility.cited, excluded.cited),
                        utility_score = MAX(retrieval_utility.utility_score, excluded.utility_score),
                        evidence = CASE WHEN excluded.utility_score >= retrieval_utility.utility_score
                                        THEN excluded.evidence ELSE retrieval_utility.evidence END,
                        evaluated_at = excluded.evaluated_at
                    """,
                    (
                        r["session_id"],
                        r["entity_id"],
                        r["entity_name"],
                        1 if r["cited"] else 0,
                        r["utility_score"],
                        ",".join(r["matched_tokens"])[:240],
                        now_iso,
                    ),
                )
            conn.commit()
    finally:
        conn.close()

    return {
        "present": True,
        "ledger_injections": len(injections),
        "agy_sessions_matched": len(transcripts),
        "agy_sessions_unreadable": unreadable,
        "scored": scored,
        "cited": cited_cnt,
        "citation_rate": round(cited_cnt / scored, 4) if scored else 0.0,
        "applied": bool(apply),
        "sample": results[:10],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None, help="Override SQLite DB path")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="Path to recall-gate ledger.jsonl")
    ap.add_argument("--agy-root", default=str(DEFAULT_AGY_ROOT), help="Path to Antigravity brain dir")
    ap.add_argument("--apply", action="store_true", help="Write scored rows to retrieval_utility")
    args = ap.parse_args()
    out = evaluate_agy_citations(
        db_path=Path(args.db).expanduser() if args.db else None,
        ledger_path=Path(args.ledger).expanduser(),
        agy_root=Path(args.agy_root).expanduser(),
        apply=bool(args.apply),
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
