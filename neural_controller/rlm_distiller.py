#!/usr/bin/env python3
"""Bounded depth=1 RLM Strategy Distiller over action_outcomes + S4_distilled_top1 substrate.

Grounded directly in:
- Zhang et al. (arXiv:2512.24601, Recursive Language Models): programmatic depth=0
  filtering/clustering in Python before bounded depth=1 batch-subcall synthesis
  (packing up to 8 episodes per subcall; max_depth=1 hard cap; zero unbounded recursion).
- Huang et al. (arXiv:2608.15008, Harness the Memory): distilled concise procedural
  strategies retrieved strictly at top-1 (k=1) outperform broad multi-memory injection
  on sequential operational tasks while keeping token overhead minimal.

Governance & Security:
- Zero direct AI provider SDK imports (local Ollama HTTP only, or --no-llm programmatic).
- Redacts secret/credential tokens before sending text to local Ollama or storing.
- Dry-run by default; --apply writes idempotently to additive table `distilled_strategies`
  with full `source_action_ids_json` provenance back to `action_outcomes.action_id`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_paths import get_db_path  # noqa: E402

DEFAULT_OLLAMA_URL = os.environ.get("EM_DISTILL_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("EM_DISTILL_MODEL", "gemma4:e4b-it-q8_0")
MAX_DEPTH = 1  # Hard architectural cap: depth=0 Python partition -> depth=1 batch subcall

DISTILLED_STRATEGIES_SCHEMA = """
CREATE TABLE IF NOT EXISTS distilled_strategies (
    strategy_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    signature_key         TEXT NOT NULL UNIQUE,
    domain                TEXT NOT NULL,
    title                 TEXT NOT NULL,
    trigger_pattern       TEXT NOT NULL,
    strategy_text         TEXT NOT NULL,
    anti_pattern          TEXT NOT NULL,
    support_count         INTEGER NOT NULL DEFAULT 0,
    recovery_rate         REAL NOT NULL DEFAULT 0.0,
    confidence            REAL NOT NULL DEFAULT 0.5,
    distiller_mode        TEXT NOT NULL,
    model_name            TEXT,
    source_action_ids_json TEXT NOT NULL DEFAULT '[]',
    visibility            TEXT NOT NULL DEFAULT 'private',
    scope                 TEXT,
    created_at            TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at            TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    active                INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_distilled_strategies_domain ON distilled_strategies(domain);
CREATE INDEX IF NOT EXISTS idx_distilled_strategies_active ON distilled_strategies(active);
"""

_STRATEGY_CFGI_RE = re.compile(r"(?i)\bcfgi\b")
_ALLOWED_VISIBILITIES = frozenset({"private", "cluster", "public"})

# Secret redaction patterns applied BEFORE any LLM call or strategy persistence.
_SECRET_PATTERNS = (
    # Multiline PEM / private key blocks
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "<REDACTED_PEM>"),
    # URL userinfo credentials (`https://user:pass@host` or `postgres://user:pass@host`)
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@"), r"\1<REDACTED>@"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]{8,}"), r"\1<REDACTED>"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{16,})\b"), "<REDACTED_KEY>"),
    # Full quoted secret values (including spaces and multiline tails) for JSON/YAML/env keys
    (
        re.compile(
            r'(?i)(["\']?[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|token|secret|password|passwd|private[_-]?key|credential)["\']?\s*[=:]\s*)(?:"[^"\n]*"|\'[^\'\n]*\')'
        ),
        r'\1"<REDACTED>"',
    ),
    # Unquoted env/CLI/YAML secret assignments (`MY_API_KEY=val`, `password: val`, `--token=val`)
    (
        re.compile(
            r'(?i)(["\']?[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|token|secret|password|passwd|private[_-]?key|credential)["\']?\s*[=:]\s*)([^\s"\',}\];&]+)'
        ),
        r"\1<REDACTED>",
    ),
    (re.compile(r"\b[0-9a-fA-F]{36,}\b"), "<REDACTED_HEX>"),
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_READONLY_INSPECTION_HEADS = frozenset({
    "git status", "git log", "git diff",
    "ls", "pwd", "echo", "head", "tail", "wc", "cat", "which", "id",
    "grep", "rg", "find", "stat", "sleep", "uptime", "printf", "sed -n",
})
_READONLY_BASE_CMDS = frozenset({
    "ls", "pwd", "echo", "head", "tail", "wc", "cat", "which", "id",
    "grep", "rg", "find", "stat", "sleep", "uptime", "printf",
})
_GIT_BRANCH_LIST_FLAGS = frozenset({"-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "--list", "--show-current", "-l"})
_FILE_REDIR_RE = re.compile(r"(?<![0-9&])>{1,2}\s*[^&\s]")
_MUTATION_HINTS = (" tee ", "sed -i", "python", "pytest", "git ", "cargo ", "tsc", "npm ", "uv ", "ssh ", "launchctl", "rm ", "mv ", "cp ", "chmod ", "chown ")
_GENERIC_PATH_TOKS = frozenset({
    "work-tmp", "users", "marc", "mcp-servers", "enhanced-memory-mcp", "agentic-system",
    "claude", "harness", "mods", "hooks", "scripts", "tests", "eof", "bin", "opt", "homebrew",
    "python3", "python", "bash", "tmp", "var", "local", "state",
})
_PATH_ARG_RE = re.compile(r"(?:[A-Za-z0-9_~.-]*/[A-Za-z0-9_./-]+|[A-Za-z0-9_-]+\.(?:py|ts|tsx|js|jsx|rs|sh|md|json|yaml|yml|toml|sql|plist|txt|cfg|ini|patch|log))")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so loopback SSRF validation holds for the entire request."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise ValueError(f"refusing HTTP redirect ({code}) to preserve loopback boundary")


def _validate_loopback_url(url: str, *, allow_lan: bool = False) -> str:
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"unsupported Ollama URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("refusing URL with embedded userinfo credentials")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("missing host in Ollama URL")
    if not allow_lan and host not in _LOOPBACK_HOSTS:
        raise ValueError(f"refusing non-loopback Ollama host {host!r} (allowed: {sorted(_LOOPBACK_HOSTS)})")
    return url.strip().rstrip("/")

_DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("git_ops", ("git ", "cherry-pick", "worktree", "rebase", "commit", "merge", "stash")),
    ("testing_pytest", ("pytest", "unittest", "vitest", "jest", "cargo test", "go test")),
    ("python_env", ("python", "uv ", "pip ", "venv", "conda", "hydra", "import")),
    ("launchd_services", ("launchctl", "plist", "systemctl", "daemon", "service", "port ")),
    ("ssh_cluster", ("ssh ", "scp ", "rsync", "cluster", "192.168.", "10.0.")),
    ("sqlite_qdrant", ("sqlite", "qdrant", "memory.db", "ollama", "embedding", "fts5")),
    ("code_edit_patch", ("edit", "write", "sed ", "awk ", "patch", "replace", "diff")),
    ("build_ts_rust", ("cargo ", "rustc", "tsc", "npm ", "pnpm ", "bun ", "node ")),
    ("agent_delegation", ("agent", "subagent", "codex exec", "claude --print", "agy ")),
)

_WORD_RE = re.compile(r"[a-z0-9_.-]{3,}")
_STOP = frozenset(
    "the and for that this with from have has had are was were not but you your our can "
    "will would should could what when where which who how why all any its into than then "
    "them they there here been being about also just more most some such only over under "
    "after before does did done use used using make made need needs please let run get see "
    "users marc code agentic system".split()
)


def redact_secrets(text: str) -> str:
    """Strip injected memory recall blocks and secrets before LLM synthesis or storage."""
    out = text or ""
    try:
        from memory_sanitization import strip_injected_memory
        from secret_scrubber import scrub_text

        out = strip_injected_memory(out)
        out = scrub_text(out).text
    except Exception:
        pass
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def classify_episode_domain(action_type: str, action_context: str, description: str) -> str:
    """Deterministic depth=0 domain classifier for an action_outcome record."""
    blob = f"{action_type or ''} {action_context or ''} {(description or '')[:300]}".lower()
    if (action_type or "").lower() == "agent_delegation":
        return "agent_delegation"
    for domain, hints in _DOMAIN_RULES:
        if any(h in blob for h in hints):
            return domain
    if (action_type or "").lower() == "code_change":
        return "code_edit_patch"
    return "shell_pipeline"


def _parse_action_epoch(raw_ts: Any) -> float | None:
    """Normalize mixed `action_outcomes.executed_at` formats onto a single UTC epoch.

    Live PostToolUse writes naive local ISO-8601 (`YYYY-MM-DDTHH:MM:SS.ffffff`);
    reconcile_action_outcomes.py writes UTC aware ISO-8601 (`...Z` or `+00:00`);
    SQLite `datetime('now')` writes space-separated naive UTC (`YYYY-MM-DD HH:MM:SS`).
    Uses date-aware `dt.astimezone()` for naive local timestamps so DST transitions
    resolve with that timestamp's actual historical offset rather than today's offset.
    """
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    s = raw_ts.strip()
    is_sqlite_utc = (" " in s) and ("T" not in s) and ("+" not in s) and (not s.endswith("Z"))
    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is None:
        if is_sqlite_utc:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone()
    return dt.timestamp()


def _is_git_branch_readonly(raw_desc: str) -> bool:
    first_line = (raw_desc or "").strip().splitlines()[0] if raw_desc else ""
    if any(sep in first_line for sep in ("&&", "||", ";", "|")):
        return False
    m = re.search(r"\bgit\s+branch\b(.*)$", first_line)
    if not m:
        return False
    args = m.group(1).strip().split()
    return all(arg in _GIT_BRANCH_LIST_FLAGS for arg in args)


def _is_pure_readonly_cmd(cmd_head: str, raw_desc: str) -> bool:
    raw = raw_desc or ""
    has_file_redir = bool(_FILE_REDIR_RE.search(raw))
    if has_file_redir or any(h in raw for h in (" tee ", "sed -i")):
        return False
    if cmd_head == "git branch":
        return _is_git_branch_readonly(raw)
    # Compound commands (`&&`, `;`, `||`, `|`) that invoke any mutating command in later
    # segments are NOT pure read-only inspections.
    has_compound = any(sep in raw for sep in ("&&", "||", ";", "|"))
    if has_compound and any(h in raw for h in _MUTATION_HINTS):
        return False
    if cmd_head in _READONLY_INSPECTION_HEADS:
        return True
    base = cmd_head.split()[0] if cmd_head else ""
    if base in _READONLY_BASE_CMDS:
        return not any(h in raw for h in _MUTATION_HINTS)
    return False


def _extract_path_args(desc: str) -> set[str]:
    """Extract normalized explicit path/file arguments from a shell command."""
    out: set[str] = set()
    for m in _PATH_ARG_RE.findall(desc or ""):
        low = m.strip().lower()
        # Ignore command executables themselves (e.g. /opt/homebrew/bin/python3.13, .venv/bin/pytest)
        base = Path(low).name
        if base.startswith(("python", "pytest", "pip", "uv", "git", "bash", "zsh", "sh", "ls", "cat", "sed", "grep", "ssh")):
            continue
        norm = os.path.normpath(low)
        if norm not in (".", "/", ".."):
            out.add(norm)
    return out


def _extract_target_tokens(desc: str, cmd_head: str) -> set[str]:
    """Target tokens excluding command binary/subcommand tokens and boilerplate path words."""
    head_words = set(re.findall(r"[a-z0-9_.-]+", (cmd_head or "").lower()))
    return _toks(desc) - _GENERIC_PATH_TOKS - head_words


def _command_head(description: str, action_context: str, action_type: str = "") -> str:
    if (action_type or "").lower() == "code_change":
        tool = (action_context or "edit").strip().lower()
        ext = Path((description or "").strip()).suffix.lower()
        if ext and len(ext) <= 8 and re.fullmatch(r"\.[a-z0-9]+", ext):
            return f"{tool} {ext}"
        return tool
    desc = redact_secrets((description or "").strip())
    first_line = desc.splitlines()[0] if desc else ""
    # Strip leading `cd <dir>`, `export ...`, `VAR=val`, and `mkdir -p <dir> &&` setup prefixes.
    cleaned = first_line
    for _ in range(6):
        prev = cleaned
        cleaned = re.sub(r"^\s*cd\s+[^;&\n]+[;&]+\s*", "", cleaned).strip()
        cleaned = re.sub(r"^\s*export\s+[A-Za-z_][A-Za-z0-9_]*=[^\s;&]+(?:[;&]+|\s+)", "", cleaned).strip()
        cleaned = re.sub(r"^\s*[A-Za-z_][A-Za-z0-9_]*=[^\s;&]+(?:[;&]+|\s+)", "", cleaned).strip()
        cleaned = re.sub(r"^\s*mkdir\s+-p\s+[^;&\n]+[;&]+\s*", "", cleaned).strip()
        cleaned = re.sub(r"^\s*sleep\s+\d+(?:\.\d+)?\s*[;&]+\s*", "", cleaned).strip()
        if cleaned == prev:
            break
    toks = re.findall(r"[A-Za-z0-9_./:-]+", cleaned) or re.findall(r"[A-Za-z0-9_./:-]+", first_line)
    if toks:
        head = Path(toks[0]).name.lower()
        sub = toks[1].lower() if len(toks) > 1 and not toks[1].startswith("/") and len(toks[1]) <= 20 else ""
        if sub and re.fullmatch(r"[a-z0-9_-]+", sub) and sub != "-":
            return f"{head} {sub}".strip()
        return head
    return (action_context or "unknown").strip().lower()


def calibrate_strategy_confidence(
    llm_confidence: float,
    *,
    total_failures: int,
    recovered_count: int,
    distinct_sessions: int,
) -> float:
    """Empirical Bayesian ceiling preventing overconfident LLM scores on low-recovery clusters.

    Preserves valid 0.0 confidence and rejects non-finite or out-of-domain inputs explicitly.
    """
    if isinstance(llm_confidence, bool) or not isinstance(llm_confidence, (int, float)):
        raise ValueError(f"llm_confidence must be a finite number in [0, 1], got {type(llm_confidence).__name__}")
    raw_conf = float(llm_confidence)
    if not math.isfinite(raw_conf) or not (0.0 <= raw_conf <= 1.0):
        raise ValueError(f"llm_confidence out of range [0, 1]: {llm_confidence!r}")
    if total_failures < 1 or recovered_count < 0 or recovered_count > total_failures or distinct_sessions < 1:
        raise ValueError(
            f"invalid cluster counts: total_failures={total_failures}, "
            f"recovered_count={recovered_count}, distinct_sessions={distinct_sessions}"
        )
    emp_rate = (recovered_count + 1.0) / (total_failures + 2.0)
    vol_scale = 0.55 + 0.45 * min(1.0, math.log1p(total_failures) / math.log1p(12.0))
    sess_scale = 0.85 + 0.15 * min(1.0, distinct_sessions / 3.0)
    empirical_cap = min(0.95, 0.20 + 0.75 * emp_rate * vol_scale * sess_scale)
    return round(min(raw_conf, empirical_cap), 3)


@dataclass
class EpisodePair:
    session_id: str
    domain: str
    signature_key: str
    fail_action_id: int
    fail_type: str
    fail_cmd_head: str
    fail_desc: str
    fail_error: str
    recovery_action_id: int | None
    recovery_desc: str
    steps_to_recover: int | None


@dataclass
class EpisodeCluster:
    signature_key: str
    domain: str
    total_failures: int
    recovered_count: int
    distinct_sessions: int
    episodes: list[EpisodePair] = field(default_factory=list)
    all_action_ids: list[int] = field(default_factory=list)

    @property
    def recovery_rate(self) -> float:
        return round(self.recovered_count / max(1, self.total_failures), 4)


@dataclass
class DistilledStrategy:
    signature_key: str
    domain: str
    title: str
    trigger_pattern: str
    strategy_text: str
    anti_pattern: str
    support_count: int
    recovery_rate: float
    confidence: float
    distiller_mode: str
    model_name: str | None
    source_action_ids: list[int]
    llm_confidence: float | None = None
    visibility: str = "cluster"
    scope: str | None = None


def extract_failure_recovery_clusters(
    db_path: Path,
    *,
    days: int = 30,
    lookahead_steps: int = 12,
    max_recovery_window_sec: float = 600.0,
    min_cluster_failures: int = 2,
    batch_size: int = 8,
) -> tuple[list[EpisodeCluster], dict[str, int]]:
    """Depth=0 programmatic extraction and clustering of failure->recovery trajectories.

    Aligns mixed local/UTC `executed_at` timestamps onto a unified UTC epoch timeline BEFORE
    applying the lookback cutoff and recovery window, using date-aware local DST offsets and
    excluding invalid timestamps from recovery evidence.
    """
    ro_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=15)
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='action_outcomes'"
        ).fetchone()
        if not has_tbl:
            return [], {"rows_scanned": 0, "failures": 0, "recovered": 0, "clusters_total": 0}
        # Coarse SQL pre-filter padded by +1 day to prevent timezone/separator boundary drops;
        # exact UTC epoch cutoff is enforced in Python below.
        rows = conn.execute(
            "SELECT action_id, session_id, action_type, action_context, action_description, "
            "       outcome_category, success_score, actual_result, metadata, executed_at "
            "FROM action_outcomes "
            "WHERE executed_at >= datetime('now', ?) "
            "ORDER BY session_id, action_id",
            (f"-{int(days) + 1} days",),
        ).fetchall()
    finally:
        conn.close()

    cutoff_epoch = datetime.now(timezone.utc).timestamp() - float(days) * 86400.0
    by_session: dict[str, list[tuple[float, tuple[Any, ...]]]] = defaultdict(list)
    invalid_ts_skipped = 0
    rows_in_window = 0
    for r in rows:
        sid = str(r[1] or "")
        if not sid:
            continue
        ep = _parse_action_epoch(r[9])
        if ep is None:
            invalid_ts_skipped += 1
            continue
        if ep < cutoff_epoch:
            continue
        rows_in_window += 1
        by_session[sid].append((ep, r))

    # Sort each session strictly by valid UTC epoch, using action_id only as deterministic tie-break.
    for sid in by_session:
        by_session[sid].sort(key=lambda item: (item[0], int(item[1][0])))

    grouped: dict[str, list[EpisodePair]] = defaultdict(list)
    total_failures = 0
    total_recovered = 0
    readonly_failures_skipped = 0

    for sid, seq in by_session.items():
        n = len(seq)
        for i, (fail_ep, r) in enumerate(seq):
            aid, _, atype, actx, adesc, ocat, sscore, ares, meta_raw, _ = r
            is_fail = (str(ocat or "").lower() in ("failure", "error")) or (
                sscore is not None and float(sscore) < 0.5
            )
            if not is_fail:
                continue
            total_failures += 1
            raw_desc_redacted = redact_secrets(str(adesc or ""))
            desc_clean = raw_desc_redacted[:260]
            err_hint = ""
            if ares:
                err_hint = redact_secrets(str(ares))[:160]
            elif meta_raw:
                try:
                    mobj = json.loads(meta_raw)
                    if isinstance(mobj, dict) and mobj.get("error"):
                        err_hint = redact_secrets(str(mobj["error"]))[:160]
                except ValueError:
                    err_hint = ""

            domain = classify_episode_domain(str(atype or ""), str(actx or ""), desc_clean)
            cmd_head = _command_head(desc_clean, str(actx or ""), str(atype or ""))
            if str(atype or "").lower() != "code_change" and _is_pure_readonly_cmd(cmd_head, raw_desc_redacted):
                readonly_failures_skipped += 1
                continue

            fail_base_cmd = cmd_head.split()[0] if cmd_head else ""
            fail_paths = _extract_path_args(raw_desc_redacted)
            fail_toks = _extract_target_tokens(desc_clean, cmd_head)
            fail_norm_target = (
                os.path.normpath(raw_desc_redacted.strip()).lower()
                if str(atype or "").lower() == "code_change" and raw_desc_redacted.strip()
                else ""
            )

            rec_id: int | None = None
            rec_desc = ""
            steps_rec: int | None = None
            for offset in range(1, min(lookahead_steps + 1, n - i)):
                nxt_ep, nxt = seq[i + offset]
                dt_sec = nxt_ep - fail_ep
                if dt_sec < 0.0:
                    continue
                if dt_sec > max_recovery_window_sec:
                    break
                nxt_ok = (str(nxt[5] or "").lower() == "success") or (
                    nxt[6] is not None and float(nxt[6]) >= 0.8
                )
                if not nxt_ok:
                    continue
                nxt_raw_redacted = redact_secrets(str(nxt[4] or ""))
                nxt_desc_clean = nxt_raw_redacted[:260]
                nxt_cmd_head = _command_head(nxt_desc_clean, str(nxt[3] or ""), str(nxt[2] or ""))
                nxt_base_cmd = nxt_cmd_head.split()[0] if nxt_cmd_head else ""

                if str(atype or "").lower() == "code_change":
                    # Code edit/write recovery requires succeeding on the SAME normalized full target path.
                    nxt_norm_target = os.path.normpath(nxt_raw_redacted.strip()).lower() if nxt_raw_redacted.strip() else ""
                    if not (fail_norm_target and nxt_norm_target == fail_norm_target and str(nxt[2] or "").lower() == "code_change"):
                        continue
                else:
                    if _is_pure_readonly_cmd(nxt_cmd_head, nxt_raw_redacted):
                        continue
                    same_operation = (nxt_cmd_head == cmd_head) or (
                        fail_base_cmd in ("pytest", "python", "python3", "python3.11", "python3.12", "python3.13", "uv", "cargo", "npm", "tsc", "git")
                        and nxt_base_cmd == fail_base_cmd
                    )
                    nxt_paths = _extract_path_args(nxt_raw_redacted)
                    if fail_paths and nxt_paths:
                        # Explicit file/path targets on both sides MUST share an exact normalized target
                        # (prevents `pytest tests/test_A.py` matching `pytest tests/test_B.py`).
                        if not (fail_paths & nxt_paths):
                            continue
                    else:
                        nxt_toks = _extract_target_tokens(nxt_desc_clean, nxt_cmd_head)
                        shared_targets = len(fail_toks & nxt_toks)
                        if not (same_operation and shared_targets >= 1) and shared_targets < 2:
                            continue

                rec_id = int(nxt[0])
                rec_desc = nxt_desc_clean
                steps_rec = offset
                total_recovered += 1
                break

            sig_key = redact_secrets(f"{domain}:{cmd_head}")[:96]
            grouped[sig_key].append(
                EpisodePair(
                    session_id=sid,
                    domain=domain,
                    signature_key=sig_key,
                    fail_action_id=int(aid),
                    fail_type=str(atype or ""),
                    fail_cmd_head=cmd_head,
                    fail_desc=desc_clean,
                    fail_error=err_hint,
                    recovery_action_id=rec_id,
                    recovery_desc=rec_desc,
                    steps_to_recover=steps_rec,
                )
            )

    clusters: list[EpisodeCluster] = []
    for sig_key, eps in grouped.items():
        if len(eps) < min_cluster_failures:
            continue
        recovered = [e for e in eps if e.recovery_action_id is not None]
        if not recovered:
            continue
        all_aids = sorted(
            {
                aid
                for ep in eps
                for aid in (ep.fail_action_id, ep.recovery_action_id)
                if aid is not None
            }
        )
        # Deduplicate representative episodes by (fail_desc[:80], recovery_desc[:80])
        reps: list[EpisodePair] = []
        seen_sig: set[tuple[str, str]] = set()
        for e in recovered + [x for x in eps if x.recovery_action_id is None]:
            k = (e.fail_desc[:80], e.recovery_desc[:80])
            if k in seen_sig:
                continue
            seen_sig.add(k)
            reps.append(e)
            if len(reps) >= batch_size:
                break
        clusters.append(
            EpisodeCluster(
                signature_key=sig_key,
                domain=eps[0].domain,
                total_failures=len(eps),
                recovered_count=len(recovered),
                distinct_sessions=len({e.session_id for e in eps}),
                episodes=reps,
                all_action_ids=all_aids,
            )
        )

    # Sort by impact: recovered trajectories * distinct sessions * log1p(failures)
    clusters.sort(
        key=lambda cl: (
            cl.recovered_count * cl.distinct_sessions * math.log1p(cl.total_failures),
            cl.total_failures,
            cl.signature_key,
        ),
        reverse=True,
    )
    stats = {
        "rows_scanned": rows_in_window,
        "sessions_scanned": len(by_session),
        "invalid_ts_skipped": invalid_ts_skipped,
        "failures": total_failures,
        "readonly_failures_skipped": readonly_failures_skipped,
        "recovered": total_recovered,
        "clusters_total": len(clusters),
    }
    return clusters, stats


def _validate_llm_strategy_json(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly validate LLM strategy JSON without coercing wrong types or clipping invalid values."""
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        try:
            obj = json.loads(s)
        except ValueError as exc:
            return None, f"invalid JSON: {exc}"
    elif isinstance(raw, dict):
        obj = raw
    else:
        return None, f"unexpected type {type(raw).__name__}"

    if not isinstance(obj, dict):
        return None, "strategy payload is not a JSON object"

    for req_key, max_len in (("title", 100), ("trigger_pattern", 240), ("anti_pattern", 240)):
        val = obj.get(req_key)
        if not isinstance(val, str) or not val.strip():
            return None, f"{req_key} must be a non-empty string"
        if len(val.strip()) > max_len:
            return None, f"{req_key} exceeds max length {max_len}"

    steps_raw = obj.get("strategy_steps")
    if not isinstance(steps_raw, list) or not (1 <= len(steps_raw) <= 3):
        return None, "strategy_steps must be a list of 1 to 3 strings"
    cleaned_steps: list[str] = []
    for item in steps_raw:
        if not isinstance(item, str) or not item.strip():
            return None, "every entry in strategy_steps must be a non-empty string"
        cleaned_steps.append(redact_secrets(item.strip()))
    steps_joined = "; ".join(cleaned_steps)
    if len(steps_joined) > 500:
        return None, "strategy_steps combined length exceeds 500 chars"

    conf_raw = obj.get("confidence")
    if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)):
        return None, f"confidence must be a number in [0, 1], got {type(conf_raw).__name__}"
    conf = float(conf_raw)
    if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        return None, f"confidence out of range [0, 1]: {conf_raw!r}"

    return {
        "title": redact_secrets(obj["title"].strip()),
        "trigger_pattern": redact_secrets(obj["trigger_pattern"].strip()),
        "strategy_text": steps_joined,
        "anti_pattern": redact_secrets(obj["anti_pattern"].strip()),
        "confidence": round(conf, 3),
    }, None


DEFAULT_MODEL_FALLBACKS: tuple[str, ...] = (
    "gemma4:e4b-it-q8_0",
    "qwen4:35b-a3b-nvfp4",
    "gemma4:e4b",
    "qwen2.5-coder:latest",
    "gemma4:e2b",
    "qwen3:8b",
    "llama3.1:8b-instruct-q8_0",
    "autotrust-jev:9b-mxfp8",
)


def _resolve_available_ollama_model(
    url: str,
    requested_model: str,
    *,
    fallbacks: tuple[str, ...] = DEFAULT_MODEL_FALLBACKS,
    timeout: float = 5.0,
    allow_lan: bool = False,
) -> str:
    """Resolve `requested_model` against local Ollama `/api/tags`, falling back to an installed chat model.

    If `/api/tags` is unavailable (e.g., minimal test stub), returns `requested_model` unchanged.
    """
    base = _validate_loopback_url(url, allow_lan=allow_lan)
    req = urllib.request.Request(f"{base}/api/tags", method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:  # nosec B310 (loopback + no-proxy + no-redirect)
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return requested_model

    models_raw = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models_raw, list) or not models_raw:
        return requested_model
    installed = [str(m.get("name") or "").strip() for m in models_raw if isinstance(m, dict)]
    installed = [m for m in installed if m]
    installed_set = set(installed)
    if requested_model in installed_set:
        return requested_model
    for cand in fallbacks:
        if cand in installed_set:
            return cand
    for cand in installed:
        low = cand.lower()
        if "embed" not in low and "nomic" not in low and "whisper" not in low:
            return cand
    return requested_model


def _ollama_chat_json(
    url: str, model: str, prompt: str, *, timeout: float = 45.0, allow_lan: bool = False
) -> str:
    """Single bounded depth=1 local Ollama /api/chat call (loopback-only, redirects disabled)."""
    base = _validate_loopback_url(url, allow_lan=allow_lan)
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        # A thinking model otherwise spends all of num_predict on thinking and returns empty content.
        "think": False,
        "options": {"temperature": 0.1, "num_predict": 320},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise procedural memory distiller. Given a batch of failed "
                    "tool actions and their verified recoveries, output ONE JSON object with keys: "
                    "title (<=80 chars), trigger_pattern (when to apply, <=180 chars), "
                    "strategy_steps (list of 1-3 concrete reusable steps, <=350 chars total, no verbatim one-off file/line snippets), "
                    "anti_pattern (mistake to avoid, <=180 chars), confidence (number 0.0 to 1.0). "
                    "Be strictly grounded in the episodes provided; invent nothing."
                ),
            },
            {"role": "user", "content": redact_secrets(prompt)},
        ],
    }
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    # Explicitly disable proxy inheritance (`ProxyHandler({})`) so local action traces
    # never route through an HTTP_PROXY/HTTPS_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:  # nosec B310 (loopback + no-proxy + no-redirect)
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    msg = payload.get("message") if isinstance(payload, dict) else None
    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
        return msg["content"]
    keys = sorted(payload.keys())[:8] if isinstance(payload, dict) else [type(payload).__name__]
    raise ValueError(f"unexpected Ollama response shape (keys={keys})")


def _build_subcall_prompt(cluster: EpisodeCluster) -> str:
    lines = [
        f"Cluster signature: {redact_secrets(cluster.signature_key)} (domain={cluster.domain})",
        f"Stats: failures={cluster.total_failures}, recovered={cluster.recovered_count} "
        f"({cluster.recovery_rate:.0%}), sessions={cluster.distinct_sessions}",
        "Representative failure -> recovery episodes (secrets redacted):",
    ]
    for idx, ep in enumerate(cluster.episodes, start=1):
        lines.append(f"[{idx}] FAIL (action_id={ep.fail_action_id}): {redact_secrets(ep.fail_desc)[:200]}")
        if ep.fail_error:
            lines.append(f"    ERR: {redact_secrets(ep.fail_error)[:120]}")
        if ep.recovery_action_id is not None:
            lines.append(
                f"    RECOVER (+{ep.steps_to_recover} steps, action_id={ep.recovery_action_id}): "
                f"{redact_secrets(ep.recovery_desc)[:200]}"
            )
    return redact_secrets("\n".join(lines))


def _programmatic_distill_cluster(cluster: EpisodeCluster) -> DistilledStrategy:
    """Pure deterministic depth=0 empirical strategy synthesis (when --no-llm is set)."""
    rec_eps = [e for e in cluster.episodes if e.recovery_action_id is not None]
    sample_fail = cluster.episodes[0].fail_desc[:140]
    sample_rec = rec_eps[0].recovery_desc[:180] if rec_eps else "Inspect error output and retry cleanly."
    cmd_label = cluster.episodes[0].fail_cmd_head
    source_ids = sorted(
        {
            aid
            for ep in cluster.episodes
            for aid in (ep.fail_action_id, ep.recovery_action_id)
            if aid is not None
        }
    )
    conf = calibrate_strategy_confidence(
        0.90,
        total_failures=cluster.total_failures,
        recovered_count=cluster.recovered_count,
        distinct_sessions=cluster.distinct_sessions,
    )
    return DistilledStrategy(
        signature_key=cluster.signature_key,
        domain=cluster.domain,
        title=f"{cluster.domain}: recover from {cmd_label} failures"[:100],
        trigger_pattern=f"When running `{cmd_label}` in {cluster.domain} and hitting a failure or non-zero exit"[:240],
        strategy_text=(
            f"Observed {cluster.total_failures} failures across {cluster.distinct_sessions} sessions "
            f"({cluster.recovery_rate:.0%} recovered). Verified recovery pattern: {sample_rec}"
        )[:500],
        anti_pattern=f"Repeating failing `{cmd_label}` pattern unchanged: {sample_fail}"[:240],
        support_count=cluster.total_failures,
        recovery_rate=cluster.recovery_rate,
        confidence=conf,
        distiller_mode="programmatic_stats",
        model_name=None,
        source_action_ids=source_ids,
    )


def init_strategies_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(DISTILLED_STRATEGIES_SCHEMA)
    # Idempotent migration for pre-existing DBs: unclassified rows default to 'private' (fail-closed).
    cols = {r[1] for r in conn.execute("PRAGMA table_info(distilled_strategies)").fetchall()}
    if "visibility" not in cols:
        conn.execute(
            "ALTER TABLE distilled_strategies ADD COLUMN visibility TEXT NOT NULL DEFAULT 'private'"
        )
    if "scope" not in cols:
        conn.execute("ALTER TABLE distilled_strategies ADD COLUMN scope TEXT")


def _cluster_needs_update(
    prior: tuple[Any, ...],
    *,
    new_max_aid: int,
    new_support: int,
    new_recovery_rate: float,
) -> tuple[bool, str]:
    """Return (should_update, skip_reason) comparing cluster evidence against persisted row."""
    prior_active, prior_supp, prior_rrate, prior_ids_json = prior
    if int(prior_active) == 0:
        return False, "disabled"
    try:
        prior_ids = json.loads(prior_ids_json or "[]")
        prior_max_aid = max((int(x) for x in prior_ids), default=0)
    except (ValueError, TypeError):
        prior_max_aid = 0
    if new_max_aid < prior_max_aid:
        return False, "older"
    if (
        new_max_aid == prior_max_aid
        and int(new_support) <= int(prior_supp)
        and abs(float(new_recovery_rate) - float(prior_rrate or 0.0)) < 1e-4
    ):
        return False, "unchanged"
    return True, ""


def persist_strategies(db_path: Path, strategies: list[DistilledStrategy]) -> int:
    """Idempotently upsert distilled strategies while preserving operator `active=0` deactivation,
    re-redacting every persisted text field, and guarding against stale provenance overwrites."""
    if not strategies:
        return 0
    conn = sqlite3.connect(str(db_path), timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        init_strategies_schema(conn)
        written = 0
        for st in strategies:
            sig_clean = redact_secrets(st.signature_key)[:96]
            title_clean = redact_secrets(st.title)[:100]
            trig_clean = redact_secrets(st.trigger_pattern)[:240]
            text_clean = redact_secrets(st.strategy_text)[:500]
            anti_clean = redact_secrets(st.anti_pattern)[:240]
            vis = str(st.visibility or "private").strip().lower()
            if vis not in _ALLOWED_VISIBILITIES:
                vis = "private"
            scope_val = str(st.scope).strip().lower() if st.scope else None
            # Fail closed: any CFGI text or CFGI scope is forced to private visibility.
            if scope_val == "cfgi" or _STRATEGY_CFGI_RE.search(
                f"{sig_clean} {title_clean} {trig_clean} {text_clean} {anti_clean}"
            ):
                vis = "private"
                scope_val = "cfgi"
            new_max_aid = max(st.source_action_ids) if st.source_action_ids else 0
            prior = conn.execute(
                "SELECT active, support_count, recovery_rate, source_action_ids_json "
                "FROM distilled_strategies WHERE signature_key = ?",
                (sig_clean,),
            ).fetchone()
            if prior is not None:
                should_upd, _ = _cluster_needs_update(
                    prior,
                    new_max_aid=new_max_aid,
                    new_support=int(st.support_count),
                    new_recovery_rate=float(st.recovery_rate),
                )
                if not should_upd:
                    continue
                cur = conn.execute(
                    """UPDATE distilled_strategies SET
                           domain = ?, title = ?, trigger_pattern = ?, strategy_text = ?,
                           anti_pattern = ?, support_count = ?, recovery_rate = ?, confidence = ?,
                           distiller_mode = ?, model_name = ?, source_action_ids_json = ?,
                           visibility = ?, scope = ?, updated_at = CURRENT_TIMESTAMP
                       WHERE signature_key = ? AND active = 1""",
                    (
                        st.domain,
                        title_clean,
                        trig_clean,
                        text_clean,
                        anti_clean,
                        int(st.support_count),
                        float(st.recovery_rate),
                        float(st.confidence),
                        st.distiller_mode,
                        st.model_name,
                        json.dumps(st.source_action_ids),
                        vis,
                        scope_val,
                        sig_clean,
                    ),
                )
                written += cur.rowcount
            else:
                cur = conn.execute(
                    """INSERT INTO distilled_strategies (
                           signature_key, domain, title, trigger_pattern, strategy_text,
                           anti_pattern, support_count, recovery_rate, confidence,
                           distiller_mode, model_name, source_action_ids_json,
                           visibility, scope, updated_at, active
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, 1)""",
                    (
                        sig_clean,
                        st.domain,
                        title_clean,
                        trig_clean,
                        text_clean,
                        anti_clean,
                        int(st.support_count),
                        float(st.recovery_rate),
                        float(st.confidence),
                        st.distiller_mode,
                        st.model_name,
                        json.dumps(st.source_action_ids),
                        vis,
                        scope_val,
                    ),
                )
                written += cur.rowcount
        conn.commit()
        return written
    finally:
        conn.close()


def _toks(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOP}


def retrieve_top1_strategy(
    conn: sqlite3.Connection,
    query: str,
    *,
    min_score: float = 0.25,
    require_shared: bool = True,
    scope: str | None = None,
) -> dict[str, Any] | None:
    """S4_distilled_top1 retriever (arXiv:2608.15008 Table 8): strictly k=1 concise strategy.

    When `require_shared=True` (default), enforces explicit `visibility IN ('cluster', 'public')`
    and rejects unclassified schemas or CFGI-scoped rows fail-closed.
    """
    has_tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='distilled_strategies'"
    ).fetchone()
    if not has_tbl:
        return None
    q_toks = _toks(query)
    if not q_toks:
        return None
    cols = {r[1] for r in conn.execute("PRAGMA table_info(distilled_strategies)").fetchall()}
    has_vis = "visibility" in cols
    has_scope = "scope" in cols
    if require_shared and not has_vis:
        return None
    q_domain = classify_episode_domain("", "", query)
    if has_vis and has_scope:
        rows = conn.execute(
            "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
            "       anti_pattern, support_count, recovery_rate, confidence, visibility, scope "
            "FROM distilled_strategies WHERE active = 1"
        ).fetchall()
    elif has_vis:
        rows = [
            (*r, None)
            for r in conn.execute(
                "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
                "       anti_pattern, support_count, recovery_rate, confidence, visibility "
                "FROM distilled_strategies WHERE active = 1"
            ).fetchall()
        ]
    else:
        rows = [
            (*r, "private", None)
            for r in conn.execute(
                "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
                "       anti_pattern, support_count, recovery_rate, confidence "
                "FROM distilled_strategies WHERE active = 1"
            ).fetchall()
        ]
    norm_req_scope = scope.strip().lower() if scope and scope.strip() else None
    best: tuple[float, dict[str, Any]] | None = None
    for r in rows:
        s_id, sig, dom, title, trig, text, anti, supp, rrate, conf, vis, row_scope = r
        vis_low = str(vis or "private").strip().lower()
        row_scope_low = str(row_scope).strip().lower() if row_scope else None
        if require_shared and vis_low not in ("cluster", "public"):
            continue
        if row_scope_low == "cfgi" or _STRATEGY_CFGI_RE.search(f"{sig} {title} {trig} {text}"):
            continue
        if norm_req_scope is not None and row_scope_low is not None and row_scope_low != norm_req_scope:
            continue
        s_toks = _toks(f"{sig} {dom} {title} {trig} {text}")
        if not s_toks:
            continue
        overlap = len(q_toks & s_toks)
        if overlap == 0:
            continue
        q_cov = overlap / max(1, len(q_toks))
        jacc = overlap / max(1, len(q_toks | s_toks))
        dom_bonus = 0.15 if dom == q_domain else 0.0
        score = round(min(1.0, 0.55 * q_cov + 0.30 * jacc + dom_bonus) * (0.7 + 0.3 * float(conf)), 4)
        if score >= min_score and (best is None or score > best[0]):
            best = (
                score,
                {
                    "strategy_id": int(s_id),
                    "signature_key": str(sig),
                    "domain": str(dom),
                    "title": str(title),
                    "trigger_pattern": str(trig),
                    "strategy_text": str(text),
                    "anti_pattern": str(anti),
                    "support_count": int(supp),
                    "recovery_rate": float(rrate),
                    "confidence": float(conf),
                    "visibility": vis_low,
                    "scope": row_scope_low,
                    "score": score,
                },
            )
    return best[1] if best is not None else None


def _load_existing_strategy_index(db_path: Path) -> dict[str, tuple[Any, ...]]:
    """Read persisted strategy fingerprints so unchanged or disabled clusters skip subcall budget."""
    if not db_path.is_file():
        return {}
    ro_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=15)
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='distilled_strategies'"
        ).fetchone()
        if not has_tbl:
            return {}
        rows = conn.execute(
            "SELECT signature_key, active, support_count, recovery_rate, source_action_ids_json "
            "FROM distilled_strategies"
        ).fetchall()
        return {str(r[0]): (r[1], r[2], r[3], r[4]) for r in rows}
    finally:
        conn.close()


def run_distillation(
    *,
    db_path: Path | None = None,
    days: int = 30,
    min_cluster_failures: int = 2,
    batch_size: int = 8,
    max_subcalls: int = 10,
    use_llm: bool = True,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout: float = 45.0,
    apply: bool = False,
    subcall_fn: Callable[[str, str, str], str] | None = None,
    provenance_guard: bool = True,
    fallback_on_provenance_reject: bool = True,
) -> dict[str, Any]:
    """Run bounded depth=1 RLM strategy distillation over `action_outcomes`."""
    db = Path(db_path) if db_path is not None else get_db_path()
    clusters, stats = extract_failure_recovery_clusters(
        db,
        days=days,
        min_cluster_failures=min_cluster_failures,
        batch_size=batch_size,
    )

    # Filter out operator-disabled or already-unchanged clusters BEFORE spending max_subcalls budget.
    existing_idx = _load_existing_strategy_index(db)
    eligible_clusters: list[EpisodeCluster] = []
    skipped_disabled = 0
    skipped_unchanged = 0
    for cl in clusters:
        prior = existing_idx.get(cl.signature_key)
        if prior is not None:
            new_max_aid = max(cl.all_action_ids) if cl.all_action_ids else 0
            should_upd, reason = _cluster_needs_update(
                prior,
                new_max_aid=new_max_aid,
                new_support=cl.total_failures,
                new_recovery_rate=cl.recovery_rate,
            )
            if not should_upd:
                if reason == "disabled":
                    skipped_disabled += 1
                else:
                    skipped_unchanged += 1
                continue
        eligible_clusters.append(cl)

    selected = eligible_clusters[: max(0, int(max_subcalls))]
    strategies: list[DistilledStrategy] = []
    subcall_errors: list[dict[str, str]] = []
    provenance_rejected: list[dict[str, Any]] = []
    subcalls_executed = 0

    resolved_model = model
    if use_llm and subcall_fn is None and selected:
        resolved_model = _resolve_available_ollama_model(ollama_url, model)

    caller = subcall_fn or (lambda u, m, p: _ollama_chat_json(u, m, p, timeout=timeout))

    for cl in selected:
        source_ids = cl.all_action_ids or sorted(
            {
                aid
                for ep in cl.episodes
                for aid in (ep.fail_action_id, ep.recovery_action_id)
                if aid is not None
            }
        )
        if not use_llm:
            st_prog = _programmatic_distill_cluster(cl)
            st_prog.source_action_ids = source_ids
            st_prog.visibility = "cluster" if cl.distinct_sessions >= 2 else "private"
            strategies.append(st_prog)
            continue

        prompt = _build_subcall_prompt(cl)
        subcalls_executed += 1
        try:
            raw_reply = caller(ollama_url, resolved_model, prompt)
            parsed, err = _validate_llm_strategy_json(raw_reply)
        except Exception as exc:
            # Redact exception text and bound length so error logs never leak credentials or raw payloads.
            parsed, err = None, f"{type(exc).__name__}: {redact_secrets(str(exc))[:140]}"

        if err or parsed is None:
            subcall_errors.append({"signature_key": cl.signature_key, "error": err or "invalid strategy"})
            continue

        if provenance_guard:
            from literal_provenance import check_hard_literal_provenance

            source_texts: list[str] = [cl.signature_key, cl.domain, prompt]
            for ep in cl.episodes:
                source_texts.extend([ep.fail_desc, ep.fail_error, ep.recovery_desc])
            candidate_text = " ".join(
                [
                    str(parsed.get("title") or ""),
                    str(parsed.get("trigger_pattern") or ""),
                    str(parsed.get("strategy_text") or ""),
                    str(parsed.get("anti_pattern") or ""),
                ]
            )
            prov_ok, missing_lits = check_hard_literal_provenance(candidate_text, source_texts)
            if not prov_ok:
                provenance_rejected.append(
                    {
                        "signature_key": cl.signature_key,
                        "missing_literals": missing_lits,
                        "action": (
                            "programmatic_fallback"
                            if fallback_on_provenance_reject
                            else "rejected"
                        ),
                    }
                )
                if fallback_on_provenance_reject:
                    st_fb = _programmatic_distill_cluster(cl)
                    st_fb.distiller_mode = "programmatic_provenance_fallback"
                    st_fb.source_action_ids = source_ids
                    st_fb.visibility = "cluster" if cl.distinct_sessions >= 2 else "private"
                    strategies.append(st_fb)
                else:
                    subcall_errors.append(
                        {
                            "signature_key": cl.signature_key,
                            "error": f"provenance_rejected: ungrounded literals {missing_lits}",
                        }
                    )
                continue

        cal_conf = calibrate_strategy_confidence(
            parsed["confidence"],
            total_failures=cl.total_failures,
            recovered_count=cl.recovered_count,
            distinct_sessions=cl.distinct_sessions,
        )
        strategies.append(
            DistilledStrategy(
                signature_key=cl.signature_key,
                domain=cl.domain,
                title=parsed["title"],
                trigger_pattern=parsed["trigger_pattern"],
                strategy_text=parsed["strategy_text"],
                anti_pattern=parsed["anti_pattern"],
                support_count=cl.total_failures,
                recovery_rate=cl.recovery_rate,
                confidence=cal_conf,
                llm_confidence=parsed["confidence"],
                distiller_mode="rlm_ollama_depth1",
                model_name=resolved_model,
                source_action_ids=source_ids,
                visibility="cluster" if cl.distinct_sessions >= 2 else "private",
            )
        )

    persisted = persist_strategies(db, strategies) if (apply and strategies) else 0
    majority_failed = bool(use_llm and subcalls_executed > 0 and len(subcall_errors) * 2 > subcalls_executed)
    all_subcalls_failed = bool(use_llm and subcalls_executed > 0 and len(strategies) == 0)
    return {
        "ok": not (all_subcalls_failed or majority_failed),
        "mode": "apply" if apply else "dry-run",
        "max_depth": MAX_DEPTH,
        "distiller_mode": "rlm_ollama_depth1" if use_llm else "programmatic_stats",
        "model": resolved_model if use_llm else None,
        "requested_model": model if use_llm else None,
        "db": str(db),
        "days": days,
        "depth0_stats": stats,
        "clusters_skipped_disabled": skipped_disabled,
        "clusters_skipped_unchanged": skipped_unchanged,
        "clusters_selected": len(selected),
        "subcalls_executed": subcalls_executed,
        "strategies_distilled": len(strategies),
        "strategies_persisted": persisted,
        "provenance_rejected_count": len(provenance_rejected),
        "provenance_rejected": provenance_rejected,
        "subcall_errors": subcall_errors,
        "strategies": [
            {
                "signature_key": s.signature_key,
                "domain": s.domain,
                "title": s.title,
                "trigger_pattern": s.trigger_pattern,
                "strategy_text": s.strategy_text,
                "anti_pattern": s.anti_pattern,
                "support_count": s.support_count,
                "recovery_rate": s.recovery_rate,
                "confidence": s.confidence,
                "llm_confidence": s.llm_confidence,
                "source_action_ids_count": len(s.source_action_ids),
            }
            for s in strategies
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=os.environ.get("ENHANCED_MEMORY_DB_PATH", str(get_db_path())))
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--min-failures", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-subcalls", type=int, default=10)
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--no-llm", action="store_true", help="use deterministic programmatic stats distillation")
    ap.add_argument("--apply", action="store_true", help="persist distilled strategies into distilled_strategies")
    args = ap.parse_args(argv)

    rep = run_distillation(
        db_path=Path(args.db).expanduser(),
        days=args.days,
        min_cluster_failures=args.min_failures,
        batch_size=args.batch_size,
        max_subcalls=args.max_subcalls,
        use_llm=not args.no_llm,
        ollama_url=args.ollama_url,
        model=args.model,
        timeout=args.timeout,
        apply=args.apply,
    )
    print(json.dumps(rep, indent=2, allow_nan=False))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
