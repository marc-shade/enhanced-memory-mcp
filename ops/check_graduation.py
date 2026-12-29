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
- Suppression parity: archived, superseded, and quarantined entities are excluded
  whenever those columns exist (including partial legacy schemas).
- UUID / session-named failure lessons (`reasoning_lesson:<sid>:<idx>`) are
  clustered by normalized observation content across distinct source sessions so
  cross-session repeats surface while repeated bullets from one session do not.
- Never executes code or interpolates text/paths stored in SQLite.
- Marking a check `status='verified'` fails closed unless:
    1. `signature_key` is listed verbatim in `exact_signature_keys` for a
       supported rule in `GRADUATION_RULES` whose trusted deterministic check
       exists inside `repo_root` (no substring or regex matching across keys).
       Built-in rules cover static checks over the shipping source code of the
       `enhanced-memory-mcp` package only, NOT shell commands run by agents or
       unrelated runtime SQL/bash/LLM errors.
    2. `check_graduation.py` ITSELF measures BOTH the failing run on that rule's
       fixed fault fixture (`red_exit_code != 0`, expected fault detected) AND
       the passing run on the real repository (`green_exit_code == 0`),
    3. caller-claimed exit codes are never accepted; unsupported lessons remain
       `status='proposed'` and cannot retire prose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

STRENGTH_LEVELS: dict[int, str] = {
    1: "impossible_by_design",
    2: "type_or_lint_rule",
    3: "guard_hook_or_gate",
    4: "regression_test",
    5: "written_rule_only",
}

VALID_STATUSES: frozenset[str] = frozenset({"proposed", "verified", "retired"})

# Trusted rule registry binding each supported shipping-package failure class to:
# - its checked-in deterministic check (`check_path` + `pytest_node`),
# - exact `signature_key` values that the check genuinely covers (NO pattern or
#   substring search across arbitrary keys; every built-in rule inspects shipping
#   source files of the `enhanced-memory-mcp` package, never agent shell commands),
# - a fixed fault fixture (`fault_filename` + `fault_content`) used to measure
#   the real RED exit code before running GREEN against `repo_root`.
# Zero lesson text or database paths ever enter argv or the fault fixture.
GRADUATION_RULES: dict[str, dict[str, Any]] = {
    "bare_python3_subproc": {
        "check_path": "tests/test_static_hygiene_checks.py",
        "pytest_node": "test_shipping_modules_pass_graduated_static_hygiene_checks",
        "fault_key": "bare_python3_subproc",
        "strength_level": 3,
        "exact_signature_keys": frozenset(
            {"enhanced_memory_shipping:bare_python3_subproc"}
        ),
        "fault_filename": "injected_bare_python3.py",
        "fault_content": (
            "import subprocess\n"
            "def run_bad():\n"
            "    cmd = ['python3', 'ops/dream_distill.py']\n"
            "    return subprocess.run(cmd, shell=False)\n"
        ),
        "description": "Rejects bare python3 subprocess calls in shipping modules of the memory package",
    },
    "shell_true_subproc": {
        "check_path": "tests/test_static_hygiene_checks.py",
        "pytest_node": "test_shipping_modules_pass_graduated_static_hygiene_checks",
        "fault_key": "shell_true",
        "strength_level": 2,
        "exact_signature_keys": frozenset(
            {"enhanced_memory_shipping:shell_true_subproc"}
        ),
        "fault_filename": "injected_shell_true.py",
        "fault_content": (
            "import subprocess\n"
            "def run_bad():\n"
            "    return subprocess.run('echo unsafe', shell=True)\n"
        ),
        "description": "Rejects shell=True subprocess calls in shipping modules of the memory package",
    },
    "retired_ssdraid0_path": {
        "check_path": "tests/test_static_hygiene_checks.py",
        "pytest_node": "test_shipping_modules_pass_graduated_static_hygiene_checks",
        "fault_key": "retired_ssdraid0_path",
        "strength_level": 2,
        "exact_signature_keys": frozenset(
            {"enhanced_memory_shipping:retired_ssdraid0_path"}
        ),
        "fault_filename": "injected_ssdraid0.py",
        "fault_content": "LEGACY_PATH = '/Volumes/" + "SSDRAID0/agentic-system/memory.db'\n",
        "description": "Rejects retired /Volumes/" + "SSDRAID0 path references in shipping modules of the memory package",
    },
    "python_syntax_error": {
        "check_path": "tests/test_static_hygiene_checks.py",
        "pytest_node": "test_shipping_modules_pass_graduated_static_hygiene_checks",
        "fault_key": "syntax_error",
        "strength_level": 2,
        "exact_signature_keys": frozenset(
            {"enhanced_memory_shipping:python_syntax_error"}
        ),
        "fault_filename": "injected_syntax_error.py",
        "fault_content": "def broken(:\n    pass\n",
        "description": "Rejects unparseable Python syntax in shipping modules of the memory package",
    },
    "invalid_json_config": {
        "check_path": "tests/test_static_hygiene_checks.py",
        "pytest_node": "test_shipping_modules_pass_graduated_static_hygiene_checks",
        "fault_key": "invalid_json",
        "strength_level": 2,
        "exact_signature_keys": frozenset(
            {"enhanced_memory_shipping:invalid_json_config"}
        ),
        "fault_filename": "injected_broken.json",
        "fault_content": "{not valid json\n",
        "description": "Rejects malformed JSON configuration files in shipping modules of the memory package",
    },
}

# Backwards-compatible read-only view of approved check paths derived strictly from GRADUATION_RULES.
APPROVED_CHECKS: dict[str, dict[str, str]] = {
    rule["check_path"]: {
        "runner": "pytest",
        "description": str(rule["description"]),
    }
    for rule in GRADUATION_RULES.values()
}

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
_SESSION_LESSON_NAME_RE = re.compile(
    r"^reasoning_lesson:([A-Za-z0-9_-]{4,})(?::\d+)?$",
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


def resolve_default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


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


def _extract_lesson_session_id(name: str) -> str | None:
    m = _SESSION_LESSON_NAME_RE.match((name or "").strip())
    return m.group(1).lower() if m else None


def _normalize_cluster_key(text: str) -> str:
    """Build a deterministic normalized cluster key from descriptive topic or lesson tokens."""
    raw = (text or "").strip()
    if _SESSION_LESSON_NAME_RE.match(raw):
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
    return ":".join(toks[:4])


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


def _suppressed_entity_ids(conn: sqlite3.Connection, ent_cols: set[str]) -> set[int]:
    """Return IDs of archived, superseded, or quarantined entities using static SQL per column."""
    suppressed: set[int] = set()
    if "archived_at" in ent_cols:
        suppressed.update(
            int(r[0])
            for r in conn.execute("SELECT id FROM entities WHERE archived_at IS NOT NULL").fetchall()
        )
    if "superseded_by" in ent_cols:
        suppressed.update(
            int(r[0])
            for r in conn.execute("SELECT id FROM entities WHERE superseded_by IS NOT NULL").fetchall()
        )
    if "tier" in ent_cols:
        suppressed.update(
            int(r[0])
            for r in conn.execute("SELECT id FROM entities WHERE tier = 'quarantine'").fetchall()
        )
    return suppressed


def _load_observations_by_entity(conn: sqlite3.Connection, entity_ids: list[int]) -> dict[int, list[str]]:
    """Load observation strings for given entity IDs using static parameterized SQL."""
    out: dict[int, list[str]] = defaultdict(list)
    if not entity_ids or not _table_exists(conn, "observations"):
        return out
    obs_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(observations)").fetchall()}
    if not {"entity_id", "content"}.issubset(obs_cols):
        return out
    for eid in entity_ids:
        rows = conn.execute(
            "SELECT content FROM observations WHERE entity_id = ? ORDER BY id ASC",
            (int(eid),),
        ).fetchall()
        for (content,) in rows:
            if content:
                out[int(eid)].append(str(content))
    return out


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
                            "Run an approved deterministic check red (exit != 0) on the injected fault "
                            "and green (exit == 0) after fixing before registering status='verified'."
                        ),
                        "already_verified": sig in verified_sigs,
                    }
                )

        # Group repeated failure lessons and feedback rules (`>= min_lesson_repeats` distinct occasions/sessions).
        lesson_clusters_scanned = 0
        if _table_exists(conn, "entities"):
            ent_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(entities)").fetchall()
            }
            suppressed = _suppressed_entity_ids(conn, ent_cols)
            ent_rows = [
                (int(eid), str(ename or ""), str(etype))
                for eid, ename, etype in conn.execute(
                    """
                    SELECT id, name, entity_type
                    FROM entities
                    WHERE entity_type = 'reasoning_lesson/failure' OR entity_type = 'auto_memory/feedback'
                    ORDER BY id DESC
                    """
                ).fetchall()
                if int(eid) not in suppressed
            ]

            # Load observations for session-named failure lessons so identical failures
            # recorded across distinct sessions cluster by normalized lesson content.
            session_lesson_ids = [
                eid
                for eid, ename, etype in ent_rows
                if etype == "reasoning_lesson/failure" and _extract_lesson_session_id(ename) is not None
            ]
            obs_map = _load_observations_by_entity(conn, session_lesson_ids)

            grouped: dict[tuple[str, str], list[tuple[int, str, str]]] = defaultdict(list)
            seen_occasion: dict[tuple[str, str], set[str]] = defaultdict(set)
            for eid, name_s, et_s in ent_rows:
                lesson_sid = _extract_lesson_session_id(name_s) if et_s == "reasoning_lesson/failure" else None
                if lesson_sid is not None:
                    obs_text = " ".join(obs_map.get(eid, []))
                    ckey = _normalize_cluster_key(obs_text)
                    if not ckey:
                        continue
                    # Count distinct source sessions: repeated bullets in one session share `lesson_sid`.
                    occasion_key = f"session:{lesson_sid}"
                else:
                    ckey = _normalize_cluster_key(name_s)
                    if not ckey:
                        continue
                    occasion_key = f"name:{_canonical_entity_name(name_s)}"
                if occasion_key in seen_occasion[(et_s, ckey)]:
                    continue
                seen_occasion[(et_s, ckey)].add(occasion_key)
                grouped[(et_s, ckey)].append((eid, name_s, occasion_key))

            lesson_clusters_scanned = len(grouped)
            for (etype, ckey), members in grouped.items():
                if len(members) < int(min_lesson_repeats):
                    continue
                sig = f"{etype}:{ckey}"
                if not include_verified and sig in verified_sigs:
                    continue
                sample_names = [m[1] for m in members[:5]]
                sample_obs = " ".join(
                    " ".join(obs_map.get(m[0], [])) for m in members[:3]
                )
                lvl, lbl, action = recommend_strength(
                    etype, ckey, f"{' '.join(sample_names)} {sample_obs}"
                )
                priority = round(len(members) * (1.5 if etype == "auto_memory/feedback" else 1.1), 2)
                candidates.append(
                    {
                        "signature_key": sig,
                        "source_kind": etype,
                        "source_refs": [f"entities:{m[0]}:{m[1]}" for m in members[:10]],
                        "domain": etype,
                        "title": f"Repeated {etype} cluster ({ckey}, {len(members)} distinct occasions)",
                        "support_count": len(members),
                        "recovery_rate": None,
                        "confidence": None,
                        "priority_score": priority,
                        "recommended_strength_level": lvl,
                        "recommended_strength_label": lbl,
                        "recommended_action": action,
                        "falsification_requirement": (
                            "Run an approved deterministic check red (exit != 0) on the injected fault "
                            "and green (exit == 0) after fixing before registering status='verified'."
                        ),
                        "already_verified": sig in verified_sigs,
                    }
                )

        candidates.sort(
            key=lambda c: (-float(c["priority_score"]), int(c["recommended_strength_level"]), c["signature_key"])
        )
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


def match_graduation_rule(
    signature_key: str,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """Return the trusted rule_id whose `exact_signature_keys` contains `signature_key`, or None.

    Built-in rules cover static checks over the shipping code of the memory
    package only, not commands run by agents. Matching is exact-key equality.
    """
    sig = (signature_key or "").strip()
    if not sig:
        return None
    reg = rules if rules is not None else GRADUATION_RULES
    for rule_id, spec in reg.items():
        if sig in (spec.get("exact_signature_keys") or ()):
            return rule_id
    return None


def _resolve_rule_check(
    rule: Mapping[str, Any],
    repo_root: Path,
    requested_check_path: str | None = None,
) -> tuple[str, Path, str]:
    """Resolve the rule's trusted check path inside `repo_root` and reject mismatched paths."""
    expected_rel = str(rule["check_path"]).replace("\\", "/")
    root_resolved = repo_root.resolve()
    expected_abs = (root_resolved / expected_rel).resolve()
    try:
        expected_abs.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Rule check_path escapes repo_root ({root_resolved}): {expected_rel}") from exc

    if requested_check_path is not None and requested_check_path.strip():
        raw_p = Path(requested_check_path.strip()).expanduser()
        req_abs = (raw_p if raw_p.is_absolute() else (root_resolved / raw_p)).resolve()
        try:
            req_rel = str(req_abs.relative_to(root_resolved)).replace("\\", "/")
        except ValueError as exc:
            raise ValueError(
                f"Refusing check_path outside repo_root ({root_resolved}): {requested_check_path}"
            ) from exc
        if req_rel != expected_rel:
            raise ValueError(
                f"Refusing mismatched check_path {req_rel!r}; trusted rule requires {expected_rel!r}"
            )

    if not expected_abs.is_file():
        raise FileNotFoundError(
            f"Refusing status='verified': trusted check missing on disk: {expected_abs}"
        )
    pytest_node = str(rule.get("pytest_node") or "").strip()
    return expected_rel, expected_abs, pytest_node


def measure_rule_red_green(
    rule_id: str,
    *,
    repo_root: Path | None = None,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Measure BOTH the failing run on the fixed fault fixture and the passing run on `repo_root`.

    Uses fixed argv with zero lesson text or database paths interpolated.
    """
    reg = rules if rules is not None else GRADUATION_RULES
    if rule_id not in reg:
        raise ValueError(f"Unknown graduation rule_id {rule_id!r}; supported: {sorted(reg)}")
    rule = reg[rule_id]
    root = (repo_root or resolve_default_repo_root()).resolve()
    rel_path, abs_path, pytest_node = _resolve_rule_check(rule, root)
    fault_key = str(rule["fault_key"])
    fault_filename = str(rule["fault_filename"])
    fault_content = str(rule["fault_content"])

    argv = [sys.executable, "-m", "pytest", "-q"]
    if pytest_node:
        argv.extend(["-k", pytest_node])
    argv.append(str(abs_path))

    # 1. Measured RED run on an isolated temporary directory containing ONLY the fixed fault fixture.
    with tempfile.TemporaryDirectory(prefix="em_grad_red_") as td:
        fault_dir = Path(td)
        (fault_dir / fault_filename).write_text(fault_content, encoding="utf-8")
        red_env = dict(os.environ)
        red_env["EM_HYGIENE_SCAN_ROOT"] = str(fault_dir)
        red_proc = subprocess.run(
            argv,
            cwd=str(root),
            env=red_env,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
            timeout=int(timeout_s),
        )
        red_out = ((red_proc.stdout or "") + "\n" + (red_proc.stderr or "")).strip()
        red_rc = int(red_proc.returncode)
        fault_detected = (
            red_rc != 0
            and fault_key in red_out
            and fault_filename in red_out
        )

    # 2. Measured GREEN run against the real shipping repository.
    green_env = dict(os.environ)
    green_env.pop("EM_HYGIENE_SCAN_ROOT", None)
    green_proc = subprocess.run(
        argv,
        cwd=str(root),
        env=green_env,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
        timeout=int(timeout_s),
    )
    green_out = ((green_proc.stdout or "") + "\n" + (green_proc.stderr or "")).strip()
    green_rc = int(green_proc.returncode)

    return {
        "rule_id": rule_id,
        "check_path": rel_path,
        "fault_key": fault_key,
        "fault_filename": fault_filename,
        "red_exit_code": red_rc,
        "fault_detected_on_red": fault_detected,
        "green_exit_code": green_rc,
        "passed": bool(fault_detected and green_rc == 0),
        "red_output_tail": red_out[-240:],
        "green_output_tail": green_out[-240:],
    }


def register_graduated_check(
    db_path: str | Path,
    *,
    signature_key: str,
    source_kind: str,
    source_refs: list[str],
    strength_level: int,
    check_path: str,
    status: str = "proposed",
    prose_retired: bool = False,
    notes: str = "",
    repo_root: str | Path | None = None,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Record a deterministic check that replaces or backs a recurring prose memory.

    Fail-closed invariants:
    - `strength_level` must be in `{1, 2, 3, 4, 5}`.
    - `status` must be in `{'proposed', 'verified', 'retired'}`.
    - `status='verified'` REQUIRES:
        1. `signature_key` matches a trusted rule in `GRADUATION_RULES`,
        2. `check_path` matches that rule's checked-in check inside `repo_root`,
        3. `measure_rule_red_green` ITSELF measures both a failing red run on the
           fixed fault fixture (`red_exit_code != 0`, expected fault detected) AND
           a passing green run on `repo_root` (`green_exit_code == 0`).
      Caller-claimed exit codes or prose strings are NEVER accepted.
    - Unsupported lessons must remain `status='proposed'` with `prose_retired=False`.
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

    if prose_retired and st != "verified":
        raise ValueError("Refusing prose_retired=True before check status is 'verified'")

    root = (Path(repo_root).expanduser() if repo_root is not None else resolve_default_repo_root()).resolve()
    reg = rules if rules is not None else GRADUATION_RULES
    stored_proof = ""
    measured: dict[str, Any] | None = None

    if st == "verified":
        rule_id = match_graduation_rule(sig, rules=reg)
        if rule_id is None:
            raise ValueError(
                f"Refusing status='verified' for unsupported signature_key {sig!r}; "
                "no trusted deterministic rule covers this lesson (keep status='proposed')"
            )
        rel_path, _, _ = _resolve_rule_check(reg[rule_id], root, requested_check_path=cpath)
        cpath = rel_path
        measured = measure_rule_red_green(rule_id, repo_root=root, rules=reg)
        if not measured["fault_detected_on_red"]:
            raise RuntimeError(
                f"Refusing status='verified': check {rel_path} did NOT fail red on fixed fault "
                f"{measured['fault_key']!r} (red_exit_code={measured['red_exit_code']})"
            )
        if measured["green_exit_code"] != 0:
            raise RuntimeError(
                f"Refusing status='verified': live green run of {rel_path} exited {measured['green_exit_code']}"
            )
        stored_proof = json.dumps(
            {
                "rule_id": measured["rule_id"],
                "check_path": measured["check_path"],
                "fault_key": measured["fault_key"],
                "fault_filename": measured["fault_filename"],
                "red_exit_code": measured["red_exit_code"],
                "fault_detected_on_red": True,
                "green_exit_code": measured["green_exit_code"],
                "measured_by_runner": True,
            },
            sort_keys=True,
        )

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
                stored_proof,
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
        "measured_red_green": measured,
        "updated_at": now,
    }


def graduate_candidate(
    db_path: str | Path,
    signature_key: str,
    *,
    retire_prose: bool = False,
    min_support: int = 5,
    min_lesson_repeats: int = 2,
    repo_root: str | Path | None = None,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Explicit production graduation path from a scanned candidate to a verified or proposed check.

    Scans `db_path` read-only first, matches `signature_key` against the trusted
    rule registry (never interpolating lesson text or DB paths into subprocess
    argv), measures BOTH red and green runs for supported rules, and records
    `status='verified'` (or `status='proposed'` for unsupported lessons).
    """
    sig = (signature_key or "").strip()
    if not sig:
        raise ValueError("signature_key must be non-empty")

    scan = scan_graduation_candidates(
        db_path,
        min_support=min_support,
        min_lesson_repeats=min_lesson_repeats,
        limit=1000,
        include_verified=True,
    )
    cand = next((c for c in scan["candidates"] if c["signature_key"] == sig), None)
    if cand is None:
        raise KeyError(f"Scanned candidate {sig!r} not found in {scan['db_path']}")

    reg = rules if rules is not None else GRADUATION_RULES
    rule_id = match_graduation_rule(sig, rules=reg)
    if rule_id is None:
        if retire_prose:
            raise ValueError(
                f"Refusing --retire-prose for unsupported signature_key {sig!r}; "
                "no trusted rule covers this lesson"
            )
        reg_res = register_graduated_check(
            db_path,
            signature_key=sig,
            source_kind=str(cand["source_kind"]),
            source_refs=list(cand.get("source_refs") or []),
            strength_level=int(cand["recommended_strength_level"]),
            check_path="UNASSIGNED",
            status="proposed",
            prose_retired=False,
            notes=notes or "No trusted deterministic check covers this lesson yet; kept proposed.",
            repo_root=repo_root,
            rules=reg,
        )
        reg_res["graduated"] = False
        reg_res["rule_id"] = None
        return reg_res

    rule = reg[rule_id]
    reg_res = register_graduated_check(
        db_path,
        signature_key=sig,
        source_kind=str(cand["source_kind"]),
        source_refs=list(cand.get("source_refs") or []),
        strength_level=int(rule["strength_level"]),
        check_path=str(rule["check_path"]),
        status="verified",
        prose_retired=bool(retire_prose),
        notes=notes or str(rule["description"]),
        repo_root=repo_root,
        rules=reg,
    )
    reg_res["graduated"] = True
    reg_res["rule_id"] = rule_id
    return reg_res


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
    ap.add_argument(
        "--graduate",
        default=None,
        metavar="SIGNATURE_KEY",
        help="Explicitly graduate a scanned candidate via its trusted rule (measures red+green)",
    )
    ap.add_argument(
        "--retire-prose",
        action="store_true",
        help="With --graduate, mark prose_retired=True only after measured red+green verification",
    )
    ap.add_argument("--repo-root", type=Path, default=None, help="Repository root for trusted checks")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args(argv)

    db_path = args.db or resolve_default_db_path()
    if args.list_graduated:
        rows = list_graduated_checks(db_path)
        print(json.dumps({"ok": True, "db_path": str(db_path), "count": len(rows), "checks": rows}, indent=2))
        return 0

    if args.graduate:
        try:
            res = graduate_candidate(
                db_path,
                args.graduate,
                retire_prose=bool(args.retire_prose),
                min_support=args.min_support,
                min_lesson_repeats=args.min_lesson_repeats,
                repo_root=args.repo_root,
            )
            print(json.dumps(res, indent=2))
            return 0
        except (KeyError, ValueError, FileNotFoundError, RuntimeError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1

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
