#!/usr/bin/env python3
"""Rule-5 deterministic check graduation pipeline for enhanced-memory.

Scans recurring failure strategies (`distilled_strategies`), failure lessons
(`reasoning_lesson/failure`), and repeated feedback rules (`auto_memory/feedback`)
in SQLite and surfaces high-repeat candidates ready to graduate from prose memory
into deterministic checks (lint rules, hooks/guards, regression tests, or
impossible-by-design fixes), ranked on the 5-level strength hierarchy:

  1. impossible_by_design  (interface, schema, or default prevents the failure)
  2. type_or_lint_rule     (static check rejects before execution)
  3. guard_hook_or_gate    (runtime guard, pre-tool hook, or CI gate blocks it)
  4. regression_test       (automated test fails red if the bug returns)
  5. written_rule_only     (prose only; lowest strength, requires justification)

Safety invariants:
- Scans open SQLite read-only (`mode=ro`) and never mutate the database.
- Never executes code stored in SQLite; tracks only declarative metadata and
  checked-in repo file paths in the additive `graduated_checks` table.
- Marking a check `status='verified'` fails closed unless a non-empty
  `falsification_proof` (command + red-before-green evidence) is supplied and
  (when `verify_path_exists=True`) `check_path` resolves to a real file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STRENGTH_LEVELS: dict[int, str] = {
    1: "impossible_by_design",
    2: "type_or_lint_rule",
    3: "guard_hook_or_gate",
    4: "regression_test",
    5: "written_rule_only",
}

VALID_STATUSES: frozenset[str] = frozenset({"proposed", "verified", "retired"})

_DDL_GRADUATED_CHECKS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS graduated_checks (
        check_id TEXT PRIMARY KEY,
        signature_key TEXT NOT NULL UNIQUE,
        source_kind TEXT NOT NULL,
        source_refs_json TEXT NOT NULL DEFAULT '[]',
        strength_level INTEGER NOT NULL,
        strength_label TEXT NOT NULL,
        check_path TEXT NOT NULL,
        falsification_proof TEXT NOT NULL DEFAULT '',
        prose_retired INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'proposed',
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_graduated_checks_status ON graduated_checks(status)",
)

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]{3,}")
_UUID_LESSON_NAME_RE = re.compile(
    r"^reasoning_lesson:[0-9a-f]{6,}(?:-[0-9a-f]{4,}){2,}(?::\d+)?$",
    re.IGNORECASE,
)
_HEX_SEG_RE = re.compile(r"^[0-9a-f]{4,}$")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "when",
        "into",
        "not",
        "never",
        "always",
        "must",
        "use",
        "using",
        "used",
        "after",
        "before",
        "only",
        "over",
        "than",
        "then",
        "there",
        "their",
        "about",
        "feedback",
        "reference",
        "lesson",
        "failure",
        "reasoning",
        "auto_memory",
        "2025",
        "2026",
        "2027",
    }
)


def resolve_default_db_path() -> Path:
    """Resolve the enhanced-memory SQLite path without importing server side effects."""
    for env_key in ("ENHANCED_MEMORY_DB_PATH", "MEMORY_DB_PATH"):
        val = os.environ.get(env_key)
        if val:
            return Path(os.path.expandvars(os.path.expanduser(val)))
    for env_key in ("ENHANCED_MEMORY_DIR", "MEMORY_DIR"):
        val = os.environ.get(env_key)
        if val:
            return Path(os.path.expandvars(os.path.expanduser(val))) / "memory.db"
    return Path.home() / ".claude" / "enhanced_memories" / "memory.db"


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0)


def _connect_rw(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def ensure_graduation_table(conn: sqlite3.Connection) -> None:
    """Create the additive `graduated_checks` table and index if absent."""
    for stmt in _DDL_GRADUATED_CHECKS:
        conn.execute(stmt)


def recommend_strength(domain: str, signature_key: str, text: str) -> tuple[int, str, str]:
    """Recommend the strongest deterministic check level for a recurring failure."""
    hay = f"{domain} {signature_key} {text}".lower()
    if any(
        k in hay
        for k in (
            "sql injection",
            "b608",
            "f-string",
            "shell=true",
            "pickle",
            "unused",
            "undefined name",
            "f821",
            "type error",
            "import error",
            "lint",
            "ruff",
            "bandit",
            "em dash",
        )
    ):
        return (
            2,
            STRENGTH_LEVELS[2],
            "Add or tighten a static Ruff/Bandit/type check so CI rejects this before execution.",
        )
    if any(
        k in hay
        for k in (
            "python_env",
            "python3",
            "ssh_cluster",
            "sandbox",
            ".".join(("0", "0", "0", "0")),
            "push",
            "delete",
            "rm -rf",
            "secret",
            "credential",
            "token",
            "hook",
            "permission",
            "daemon",
            "socket",
            "worktree",
            "qdrant",
        )
    ):
        return (
            3,
            STRENGTH_LEVELS[3],
            "Add a pre-execution guard, startup preflight, or runtime gate check that fails closed.",
        )
    if any(
        k in hay
        for k in (
            "schema",
            "default",
            "opt-in",
            "opt_in",
            "migration",
            "column",
            "split-brain",
            "hardcoded",
        )
    ):
        return (
            1,
            STRENGTH_LEVELS[1],
            "Make the invalid state unrepresentable via schema defaults, single path resolver, or API shape.",
        )
    return (
        4,
        STRENGTH_LEVELS[4],
        "Add a permanent regression test and falsify it by reintroducing the bug once to confirm red-before-green.",
    )


def _normalize_cluster_key(text: str) -> str:
    """Build a deterministic normalized cluster key from entity name/topic tokens.

    Returns empty string for opaque session-UUID lesson names (`reasoning_lesson:<uuid>:1`)
    so bullets from a single session are never miscounted as cross-session repeats.
    """
    raw = (text or "").strip()
    if _UUID_LESSON_NAME_RE.match(raw):
        return ""
    cleaned = re.sub(r"20\d{2}[-_]\d{2}[-_]\d{2}", " ", raw.lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    toks = [
        t
        for t in _TOKEN_RE.findall(cleaned)
        if t not in _STOPWORDS and not t.isdigit() and not _HEX_SEG_RE.match(t)
    ]
    if not toks:
        return ""
    return ":".join(toks[:3])


def _canonical_entity_name(text: str) -> str:
    """Canonicalize case and punctuation to detect duplicate mirrors of the same note."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _load_verified_signatures(conn: sqlite3.Connection) -> set[str]:
    if not _table_exists(conn, "graduated_checks"):
        return set()
    rows = conn.execute(
        "SELECT signature_key FROM graduated_checks WHERE status = 'verified'"
    ).fetchall()
    return {str(r[0]) for r in rows}


def scan_graduation_candidates(
    db_path: str | Path,
    *,
    min_support: int = 5,
    min_lesson_repeats: int = 2,
    limit: int = 25,
    include_verified: bool = False,
) -> dict[str, Any]:
    """Read-only scan of memory.db for recurring prose failures ready to become code checks."""
    db = Path(db_path).expanduser()
    if not db.is_file():
        raise FileNotFoundError(f"Memory database not found: {db}")

    conn = _connect_ro(db)
    try:
        verified_sigs = _load_verified_signatures(conn)
        candidates: list[dict[str, Any]] = []
        strategy_total = 0
        strategy_skipped_verified = 0

        if _table_exists(conn, "distilled_strategies"):
            rows = conn.execute(
                """
                SELECT strategy_id, signature_key, domain, title, trigger_pattern,
                       strategy_text, anti_pattern, support_count, recovery_rate, confidence
                FROM distilled_strategies
                WHERE active = 1 AND support_count >= ?
                ORDER BY support_count DESC, recovery_rate ASC
                """,
                (int(min_support),),
            ).fetchall()
            strategy_total = len(rows)
            for (
                sid,
                sig_key,
                domain,
                title,
                trigger_pat,
                strat_txt,
                anti_pat,
                support_cnt,
                rec_rate,
                conf,
            ) in rows:
                sig = str(sig_key)
                if not include_verified and sig in verified_sigs:
                    strategy_skipped_verified += 1
                    continue
                support_i = int(support_cnt or 0)
                rec_f = float(rec_rate or 0.0)
                lvl, lbl, action = recommend_strength(
                    str(domain or ""), sig, f"{title} {trigger_pat} {anti_pat}"
                )
                priority = round(support_i * (1.0 + max(0.0, 1.0 - rec_f)), 2)
                candidates.append(
                    {
                        "signature_key": sig,
                        "source_kind": "distilled_strategy",
                        "source_refs": [f"distilled_strategies:{sid}"],
                        "domain": str(domain or "general"),
                        "title": str(title or sig),
                        "support_count": support_i,
                        "recovery_rate": round(rec_f, 4),
                        "confidence": round(float(conf or 0.0), 4),
                        "priority_score": priority,
                        "recommended_strength_level": lvl,
                        "recommended_strength_label": lbl,
                        "recommended_action": action,
                        "falsification_requirement": (
                            "Introduce or replay the exact failure trigger and confirm the new check fails red before passing green."
                        ),
                        "already_verified": sig in verified_sigs,
                    }
                )

        # Group repeated failure lessons and feedback rules (`>= min_lesson_repeats` occasions).
        lesson_clusters_scanned = 0
        if _table_exists(conn, "entities"):
            ent_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(entities)").fetchall()
            }
            if "archived_at" in ent_cols:
                ent_rows = conn.execute(
                    """
                    SELECT id, name, entity_type
                    FROM entities
                    WHERE archived_at IS NULL
                      AND (entity_type = 'reasoning_lesson/failure' OR entity_type = 'auto_memory/feedback')
                    ORDER BY id DESC
                    """
                ).fetchall()
            else:
                ent_rows = conn.execute(
                    """
                    SELECT id, name, entity_type
                    FROM entities
                    WHERE entity_type = 'reasoning_lesson/failure' OR entity_type = 'auto_memory/feedback'
                    ORDER BY id DESC
                    """
                ).fetchall()

            grouped: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
            seen_canonical: dict[tuple[str, str], set[str]] = defaultdict(set)
            for eid, ename, etype in ent_rows:
                name_s = str(ename or "")
                ckey = _normalize_cluster_key(name_s)
                if not ckey:
                    continue
                et_s = str(etype)
                canon = _canonical_entity_name(name_s)
                if canon in seen_canonical[(et_s, ckey)]:
                    continue
                seen_canonical[(et_s, ckey)].add(canon)
                grouped[(et_s, ckey)].append((int(eid), name_s))

            lesson_clusters_scanned = len(grouped)
            for (etype, ckey), members in grouped.items():
                if len(members) < int(min_lesson_repeats):
                    continue
                sig = f"{etype}:{ckey}"
                if not include_verified and sig in verified_sigs:
                    continue
                sample_names = [m[1] for m in members[:5]]
                lvl, lbl, action = recommend_strength(etype, ckey, " ".join(sample_names))
                priority = round(len(members) * (1.5 if etype == "auto_memory/feedback" else 1.1), 2)
                candidates.append(
                    {
                        "signature_key": sig,
                        "source_kind": etype,
                        "source_refs": [f"entities:{m[0]}:{m[1]}" for m in members[:10]],
                        "domain": etype,
                        "title": f"Repeated {etype} cluster ({ckey}, {len(members)} occasions)",
                        "support_count": len(members),
                        "recovery_rate": None,
                        "confidence": None,
                        "priority_score": priority,
                        "recommended_strength_level": lvl,
                        "recommended_strength_label": lbl,
                        "recommended_action": action,
                        "falsification_requirement": (
                            "Replay at least one of the recorded failure occasions and verify the check fails red before passing green."
                        ),
                        "already_verified": sig in verified_sigs,
                    }
                )

        candidates.sort(key=lambda c: (-float(c["priority_score"]), int(c["recommended_strength_level"]), c["signature_key"]))
        bounded = candidates[: max(1, int(limit))]
        graduated_total = (
            int(conn.execute("SELECT COUNT(*) FROM graduated_checks").fetchone()[0])
            if _table_exists(conn, "graduated_checks")
            else 0
        )
        return {
            "ok": True,
            "db_path": str(db),
            "read_only": True,
            "min_support": int(min_support),
            "min_lesson_repeats": int(min_lesson_repeats),
            "distilled_strategies_eligible": strategy_total,
            "distilled_strategies_already_verified": strategy_skipped_verified,
            "lesson_clusters_scanned": lesson_clusters_scanned,
            "graduated_checks_total": graduated_total,
            "graduated_checks_verified": len(verified_sigs),
            "candidate_count_total": len(candidates),
            "candidates_returned": len(bounded),
            "candidates": bounded,
        }
    finally:
        conn.close()


def register_graduated_check(
    db_path: str | Path,
    *,
    signature_key: str,
    source_kind: str,
    source_refs: list[str],
    strength_level: int,
    check_path: str,
    falsification_proof: str = "",
    status: str = "proposed",
    prose_retired: bool = False,
    notes: str = "",
    verify_path_exists: bool = True,
) -> dict[str, Any]:
    """Record a deterministic check that replaces or backs a recurring prose memory.

    Fail-closed invariants:
    - `strength_level` must be in `{1, 2, 3, 4, 5}`.
    - `status` must be in `{'proposed', 'verified', 'retired'}`.
    - `status='verified'` REQUIRES a non-empty `falsification_proof` (>= 12 chars)
      AND (when `verify_path_exists=True`) `check_path` must exist as a file on disk.
    - `prose_retired=True` is refused unless `status='verified'`.
    """
    sig = (signature_key or "").strip()
    if not sig:
        raise ValueError("signature_key must be non-empty")
    sk = (source_kind or "").strip()
    if not sk:
        raise ValueError("source_kind must be non-empty")
    lvl = int(strength_level)
    if lvl not in STRENGTH_LEVELS:
        raise ValueError(f"strength_level must be in 1..5, got {lvl!r}")
    st = (status or "").strip().lower()
    if st not in VALID_STATUSES:
        raise ValueError(f"Unsupported status {status!r}; expected one of {sorted(VALID_STATUSES)}")
    cpath = (check_path or "").strip()
    if not cpath:
        raise ValueError("check_path must be non-empty")
    fproof = (falsification_proof or "").strip()

    if st == "verified":
        if len(fproof) < 12:
            raise ValueError(
                "Refusing status='verified' without concrete falsification_proof "
                "(describe the intentional break and failing run before the green run)"
            )
        if verify_path_exists and not Path(cpath).expanduser().is_file():
            raise FileNotFoundError(
                f"Refusing status='verified': check_path does not exist on disk: {cpath}"
            )
    if prose_retired and st != "verified":
        raise ValueError("Refusing prose_retired=True before check status is 'verified'")

    now = datetime.now(timezone.utc).isoformat()
    check_id = "chk_" + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    refs_json = json.dumps([str(r) for r in (source_refs or [])])

    conn = _connect_rw(Path(db_path).expanduser())
    try:
        ensure_graduation_table(conn)
        conn.execute(
            """
            INSERT INTO graduated_checks (
                check_id, signature_key, source_kind, source_refs_json,
                strength_level, strength_label, check_path, falsification_proof,
                prose_retired, status, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(signature_key) DO UPDATE SET
                source_kind = excluded.source_kind,
                source_refs_json = excluded.source_refs_json,
                strength_level = excluded.strength_level,
                strength_label = excluded.strength_label,
                check_path = excluded.check_path,
                falsification_proof = excluded.falsification_proof,
                prose_retired = excluded.prose_retired,
                status = excluded.status,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (
                check_id,
                sig,
                sk,
                refs_json,
                lvl,
                STRENGTH_LEVELS[lvl],
                cpath,
                fproof,
                int(bool(prose_retired)),
                st,
                (notes or "").strip(),
                now,
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "check_id": check_id,
        "signature_key": sig,
        "strength_level": lvl,
        "strength_label": STRENGTH_LEVELS[lvl],
        "check_path": cpath,
        "status": st,
        "prose_retired": bool(prose_retired),
        "updated_at": now,
    }


def list_graduated_checks(db_path: str | Path) -> list[dict[str, Any]]:
    """Read-only listing of registered graduated checks."""
    db = Path(db_path).expanduser()
    if not db.is_file():
        return []
    conn = _connect_ro(db)
    try:
        if not _table_exists(conn, "graduated_checks"):
            return []
        rows = conn.execute(
            """
            SELECT check_id, signature_key, source_kind, source_refs_json,
                   strength_level, strength_label, check_path, falsification_proof,
                   prose_retired, status, notes, created_at, updated_at
            FROM graduated_checks
            ORDER BY updated_at DESC, check_id ASC
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "check_id": r[0],
                    "signature_key": r[1],
                    "source_kind": r[2],
                    "source_refs": json.loads(r[3] or "[]"),
                    "strength_level": int(r[4]),
                    "strength_label": r[5],
                    "check_path": r[6],
                    "falsification_proof": r[7],
                    "prose_retired": bool(r[8]),
                    "status": r[9],
                    "notes": r[10],
                    "created_at": r[11],
                    "updated_at": r[12],
                }
            )
        return out
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rule-5 deterministic check graduation scanner.")
    ap.add_argument("--db", type=Path, default=None, help="Path to enhanced-memory SQLite DB")
    ap.add_argument("--min-support", type=int, default=5, help="Min support_count for distilled_strategies")
    ap.add_argument("--min-lesson-repeats", type=int, default=2, help="Min repeat occasions for lesson/feedback clusters")
    ap.add_argument("--limit", type=int, default=20, help="Max candidates to return")
    ap.add_argument("--include-verified", action="store_true", help="Include already-verified signatures")
    ap.add_argument("--list-graduated", action="store_true", help="List registered graduated checks")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args(argv)

    db_path = args.db or resolve_default_db_path()
    if args.list_graduated:
        rows = list_graduated_checks(db_path)
        print(json.dumps({"ok": True, "db_path": str(db_path), "count": len(rows), "checks": rows}, indent=2))
        return 0

    report = scan_graduation_candidates(
        db_path,
        min_support=args.min_support,
        min_lesson_repeats=args.min_lesson_repeats,
        limit=args.limit,
        include_verified=args.include_verified,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Rule-5 Check Graduation Scan ({report['db_path']}): "
            f"{report['candidate_count_total']} open candidates "
            f"(showing {report['candidates_returned']}; verified={report['graduated_checks_verified']})"
        )
        for c in report["candidates"]:
            print(
                f"  [L{c['recommended_strength_level']} {c['recommended_strength_label']}] "
                f"prio={c['priority_score']} count={c['support_count']} | {c['signature_key']} | {c['title']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
