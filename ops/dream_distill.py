#!/usr/bin/env python3
"""Automated nightly Dream Digest (non-destructive memory hygiene + cross-session synthesis).

Complements `lifecycle_run.py` by auditing human-readable auto-memory files (`MEMORY.md`,
`reflect_captures.md`, broken backticked file-path references), summarizing recent
`goal_outcomes`, `distilled_strategies`, and `living_pages` health, and appending a
structured dream journal entry (`dream_journal.jsonl` + `dream_last.json`, mode 0600).

Non-destructive by default: never deletes or rewrites user-saved memories automatically.
Respects the global persistent fleet kill switch (`~/.local/state/phoenix-persistent/HALT`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_STATE_DIR = Path.home() / ".local/state/enhanced-memory"
DEFAULT_MEMORY_DIR = Path(
    os.environ.get("ENHANCED_MEMORY_AUTO_MEMORY_DIR", str(Path.home() / ".claude/memory"))
)
DEFAULT_DB = Path.home() / ".claude/enhanced_memories/memory.db"
DEFAULT_HALT_FILE = Path.home() / ".local/state/enhanced-memory/HALT"

_ABS_PATH_RE = re.compile(r"`((?:/Users|/home)/[A-Za-z0-9._-]+/[A-Za-z0-9_./~-]+)`")
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#:\s]+\.md)\)")
_CFGI_RE = re.compile(r"\bcfgi\b", re.IGNORECASE)


def _write_json_private(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2))
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _append_jsonl_private(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, mode)
    try:
        os.write(fd, (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(path, mode)


def _audit_memory_dir(memory_dir: Path, *, max_files: int = 300) -> dict[str, Any]:
    if not memory_dir.is_dir():
        return {
            "present": False,
            "memory_md_lines": 0,
            "memory_md_bytes": 0,
            "broken_index_links": [],
            "broken_file_refs": [],
            "unreviewed_reflect_items": 0,
            "files_scanned": 0,
        }

    mem_index = memory_dir / "MEMORY.md"
    mem_lines = 0
    mem_bytes = 0
    broken_links: list[str] = []
    if mem_index.is_file():
        raw = mem_index.read_bytes()
        mem_bytes = len(raw)
        txt = raw.decode("utf-8", errors="replace")
        mem_lines = len(txt.splitlines())
        for m in _MD_LINK_RE.finditer(txt):
            rel = m.group(1).strip()
            target = (memory_dir / rel).resolve()
            if memory_dir.resolve() not in target.parents and target != memory_dir.resolve():
                continue
            if not target.exists():
                broken_links.append(rel)

    unreviewed_reflect = 0
    reflect_path = memory_dir / "reflect_captures.md"
    if reflect_path.is_file():
        for ln in reflect_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.lstrip().startswith(("- ", "* ", "## ")):
                unreviewed_reflect += 1

    broken_refs: list[dict[str, str]] = []
    files_scanned = 0
    for md in sorted(memory_dir.rglob("*.md")):
        if "archive" in md.parts:
            continue
        files_scanned += 1
        if files_scanned > max_files:
            break
        try:
            content = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _CFGI_RE.search(md.name):
            continue
        for m in _ABS_PATH_RE.finditer(content):
            ref_path = m.group(1).rstrip(".,;:")
            # Skip wildcard/placeholder/remote-only paths
            if any(ch in ref_path for ch in ("*", "<", ">", "{", "}", "work-tmp", "ai-node", "/Volumes/")):
                continue
            if not os.path.exists(ref_path):
                broken_refs.append(
                    {"memory_file": str(md.relative_to(memory_dir)), "missing_path": ref_path}
                )
                if len(broken_refs) >= 25:
                    break
        if len(broken_refs) >= 25:
            break

    return {
        "present": True,
        "memory_md_lines": mem_lines,
        "memory_md_bytes": mem_bytes,
        "memory_md_near_cap": mem_lines >= 150 or mem_bytes >= 20_000,
        "broken_index_links": sorted(set(broken_links))[:25],
        "broken_file_refs": broken_refs,
        "unreviewed_reflect_items": unreviewed_reflect,
        "files_scanned": files_scanned,
    }


def _audit_memory_db(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {"present": False}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        out: dict[str, Any] = {"present": True}
        if "entities" in tables:
            out["entities_total"] = int(conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])
            out["entities_24h"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM entities WHERE created_at >= datetime('now', '-24 hours')"
                ).fetchone()[0]
            )
        if "distilled_strategies" in tables:
            out["active_strategies"] = int(
                conn.execute("SELECT COUNT(*) FROM distilled_strategies WHERE active = 1").fetchone()[0]
            )
            out["top_strategies"] = [
                {"key": r[0], "confidence": float(r[1]), "support": int(r[2])}
                for r in conn.execute(
                    """
                    SELECT signature_key, confidence, support_count
                    FROM distilled_strategies
                    WHERE active = 1
                    ORDER BY support_count DESC, confidence DESC
                    LIMIT 5
                    """
                ).fetchall()
            ]
        if "living_pages" in tables:
            out["living_pages"] = [
                {"slug": r[0], "revision": int(r[1]), "last_entity_id": int(r[2])}
                for r in conn.execute(
                    "SELECT slug, revision, last_entity_id FROM living_pages ORDER BY slug"
                ).fetchall()
            ]
        if "goal_outcomes" in tables:
            rows = conn.execute(
                """
                SELECT status, COUNT(*)
                FROM goal_outcomes
                WHERE recorded_at >= datetime('now', '-7 days')
                GROUP BY status
                """
            ).fetchall()
            out["goal_outcomes_7d"] = {str(r[0]): int(r[1]) for r in rows}
            recent_fails = conn.execute(
                """
                SELECT goal_id, COUNT(*) AS cnt
                FROM goal_outcomes
                WHERE status IN ('failed', 'reverted')
                  AND recorded_at >= datetime('now', '-7 days')
                GROUP BY goal_id
                ORDER BY cnt DESC
                LIMIT 3
                """
            ).fetchall()
            out["top_failing_goals_7d"] = [
                {"goal_id": str(r[0]), "failures": int(r[1])} for r in recent_fails
            ]
        else:
            out["goal_outcomes_7d"] = {}
            out["top_failing_goals_7d"] = []
        return out
    finally:
        conn.close()


def _audit_lifecycle_history(state_dir: Path) -> dict[str, Any]:
    hist_path = state_dir / "lifecycle_history.json"
    if not hist_path.is_file():
        return {"never_produced_steps": []}
    try:
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"never_produced_steps": []}
    stuck = [
        name
        for name, info in hist.items()
        if isinstance(info, dict)
        and int(info.get("runs") or 0) >= 3
        and int(info.get("ok_runs") or 0) == 0
    ]
    return {"never_produced_steps": sorted(stuck)}


def run_dream_digest(
    *,
    db_path: str | Path = DEFAULT_DB,
    state_dir: str | Path = DEFAULT_STATE_DIR,
    memory_dir: str | Path = DEFAULT_MEMORY_DIR,
    halt_file: Optional[str | Path] = DEFAULT_HALT_FILE,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one non-destructive nightly dream digest and persist the journal entry."""
    if halt_file and Path(halt_file).expanduser().exists():
        return {
            "success": True,
            "halted": True,
            "detail": f"fleet HALT file present at {halt_file}",
            "digest_written": 0,
        }

    db = Path(db_path).expanduser()
    st = Path(state_dir).expanduser()
    mdir = Path(memory_dir).expanduser()

    mem_audit = _audit_memory_dir(mdir)
    db_audit = _audit_memory_db(db)
    lc_audit = _audit_lifecycle_history(st)

    actionable: list[str] = []
    if mem_audit.get("broken_index_links"):
        actionable.append(
            f"Fix {len(mem_audit['broken_index_links'])} broken MEMORY.md link(s): "
            + ", ".join(mem_audit["broken_index_links"][:3])
        )
    if db_audit.get("top_failing_goals_7d"):
        top_fail = db_audit["top_failing_goals_7d"][0]
        actionable.append(
            f"Investigate recurring goal failure {top_fail['goal_id']} ({top_fail['failures']}x in 7d)"
        )
    if lc_audit.get("never_produced_steps"):
        actionable.append(
            "Inspect lifecycle step(s) with 0 ok runs: "
            + ", ".join(lc_audit["never_produced_steps"][:3])
        )
    if mem_audit.get("memory_md_near_cap"):
        actionable.append(
            f"Run /memory-lint: MEMORY.md is at {mem_audit['memory_md_lines']} lines / "
            f"{mem_audit['memory_md_bytes']} bytes"
        )
    if mem_audit.get("broken_file_refs"):
        actionable.append(
            f"Review {len(mem_audit['broken_file_refs'])} stale path reference(s) in auto-memory files"
        )
    if mem_audit.get("unreviewed_reflect_items", 0) > 0:
        actionable.append(
            f"Review {mem_audit['unreviewed_reflect_items']} capture(s) in reflect_captures.md"
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    entry = {
        "timestamp": now_iso,
        "action": "nightly_dream_digest",
        "dry_run": bool(dry_run),
        "memory_files": mem_audit,
        "memory_db": db_audit,
        "lifecycle": lc_audit,
        "top_3_actionable": actionable[:3],
    }

    if not dry_run:
        _append_jsonl_private(st / "dream_journal.jsonl", entry, mode=0o600)
        _write_json_private(st / "dream_last.json", entry, mode=0o600)

    return {
        "success": True,
        "dry_run": bool(dry_run),
        "digest_written": 0 if dry_run else 1,
        "candidates": 1,
        "files_scanned": int(mem_audit.get("files_scanned") or 0),
        "broken_index_links": len(mem_audit.get("broken_index_links") or []),
        "broken_file_refs": len(mem_audit.get("broken_file_refs") or []),
        "top_3_actionable": actionable[:3],
        "timestamp": now_iso,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=os.environ.get("ENHANCED_MEMORY_DB_PATH", str(DEFAULT_DB)))
    ap.add_argument("--state-dir", default=os.environ.get("EM_STATE_DIR", str(DEFAULT_STATE_DIR)))
    ap.add_argument("--memory-dir", default=str(DEFAULT_MEMORY_DIR))
    ap.add_argument("--halt-file", default=os.environ.get("PHOENIX_FLEET_HALT_FILE", str(DEFAULT_HALT_FILE)))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rep = run_dream_digest(
        db_path=a.db,
        state_dir=a.state_dir,
        memory_dir=a.memory_dir,
        halt_file=a.halt_file or None,
        dry_run=a.dry_run,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("success") else 1


if __name__ == "__main__":
    sys.exit(main())
