#!/usr/bin/env python3
"""
Memory ingestion sanitization and worktree-aware repository scoping.

Clean-room helpers:
1. `strip_injected_memory(text)`: removes recalled-memory context blocks
   injected by hooks (`[memory-recall]`, `<recalled_memory>`, `<memory-recall>`,
   `<hindsight_*>`, `[distilled-strategy]`) before session backfill, entity
   storage, or RLM distillation so injected context never feeds back into stored
   memories.
   `clean_observations(observations)` does so for the observations of a write.
2. `resolve_repo_scope(path)`: resolves `git rev-parse --git-common-dir` so
   parallel git worktrees / Conductor workspaces share one canonical repository
   identifier instead of fragmenting memories by temporary worktree directory.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

# XML-style memory injection blocks (multiline, non-greedy)
_XML_INJECTED_RE = re.compile(
    r"<(?:recalled_memory|memory-recall|memory_recall|hindsight_[a-z0-9_]+|distilled_strategy)\b[^>]*>"
    r"[\s\S]*?"
    r"</(?:recalled_memory|memory-recall|memory_recall|hindsight_[a-z0-9_]+|distilled_strategy)>",
    re.IGNORECASE,
)

# Line-oriented hook recall blocks emitted by system_router_userprompt.py:
#   [memory-recall] Possibly relevant stored memories ...
#   - entity_a (sim 0.72, p 0.88): ...
#   - entity_b (sim 0.65, p 0.81): ...
_BRACKET_RECALL_BLOCK_RE = re.compile(
    r"(?m)^\[memory-recall\][^\n]*(?:\n[ \t]*[-*•][^\n]*)*"
)

_BRACKET_STRATEGY_LINE_RE = re.compile(
    r"(?m)^\[distilled-strategy\][^\n]*(?:\n[ \t]+[^\n]*)*"
)

_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


def strip_injected_memory(text: str) -> str:
    """Strip hook-injected memory recall blocks from `text`.

    Preserves all surrounding user and assistant prose verbatim while preventing
    recall-to-retain feedback loops.
    """
    if not text or not isinstance(text, str):
        return text if isinstance(text, str) else ""
    cleaned = _XML_INJECTED_RE.sub("", text)
    cleaned = _BRACKET_RECALL_BLOCK_RE.sub("", cleaned)
    cleaned = _BRACKET_STRATEGY_LINE_RE.sub("", cleaned)
    cleaned = _EXCESS_BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_observations(observations: Any) -> list[Any]:
    """The observations of a write as a list, without recalled memory and empty texts.

    A text given without a list is one observation: a loop over it would store its
    letters. A dict is refused: a loop over it would store its keys and lose the rest.
    """
    if isinstance(observations, dict):
        raise TypeError("observations must be a list of texts, not a dict")
    if isinstance(observations, str):
        observations = [observations]
    cleaned = [
        strip_injected_memory(obs) if isinstance(obs, str) else obs for obs in observations
    ]
    return [obs for obs in cleaned if obs != ""]


_GITDIR_LINE_RE = re.compile(r"^gitdir:\s*(.+)$", re.MULTILINE)


def _fail_closed_repo_scope(rejected_reason: Optional[str] = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "in_git_repo": False,
        "repo_name": None,
        "scope_key": None,
        "toplevel": None,
        "common_dir": None,
        "is_worktree": False,
        "worktree_verified": False,
    }
    if rejected_reason:
        out["rejected_reason"] = rejected_reason
    return out


def _verify_worktree_link(
    top_path: Path, expected_common_dir: Path
) -> tuple[bool, Optional[Path], Optional[str]]:
    """Bidirectionally verify a linked git worktree `.git` pointer file.

    Blocks scope-hijacking attacks where a downloaded archive or untrusted
    directory plants a `.git` file (`gitdir: /path/to/victim/.git/worktrees/x`
    or `gitdir: /path/to/victim/.git`) to read another repository's memories.
    A legitimate git worktree has:
      1. `<top>/.git` pointing to `<worktree_dir>`
      2. `<worktree_dir>/gitdir` pointing back to `<top>/.git`
      3. `<worktree_dir>/commondir` resolving to `<common_dir>` (named `.git` or `*.git`)
      4. `<worktree_dir>` living directly under `<common_dir>/worktrees/`

    Submodules and repositories with a separate git directory do not satisfy
    (4), so `resolve_repo_scope` returns `in_git_repo=False` and no scope label
    for them.
    """
    dot_git = top_path / ".git"
    try:
        raw = dot_git.read_text(encoding="utf-8", errors="strict")
    except OSError:
        return False, None, "unreadable_gitdir_file"

    m = _GITDIR_LINE_RE.search(raw)
    if not m:
        return False, None, "malformed_gitdir_file"

    link_raw = m.group(1).strip()
    if not link_raw:
        return False, None, "empty_gitdir_target"

    worktree_dir = Path(link_raw)
    if not worktree_dir.is_absolute():
        worktree_dir = (top_path / worktree_dir).resolve()
    else:
        worktree_dir = worktree_dir.resolve()

    back_file = worktree_dir / "gitdir"
    common_file = worktree_dir / "commondir"
    if not back_file.is_file() or not common_file.is_file():
        return False, None, "missing_worktree_backpointer"

    try:
        back_raw = back_file.read_text(encoding="utf-8", errors="strict").strip()
        common_raw = common_file.read_text(encoding="utf-8", errors="strict").strip()
    except OSError:
        return False, None, "unreadable_worktree_backpointer"

    if not back_raw or not common_raw:
        return False, None, "empty_worktree_backpointer"

    back_path = Path(back_raw)
    if not back_path.is_absolute():
        back_path = (worktree_dir / back_path).resolve()
    else:
        back_path = back_path.resolve()

    if back_path != dot_git.resolve():
        return False, None, "worktree_backpointer_mismatch"

    verified_common = Path(common_raw)
    if not verified_common.is_absolute():
        verified_common = (worktree_dir / verified_common).resolve()
    else:
        verified_common = verified_common.resolve()

    if verified_common != expected_common_dir.resolve():
        return False, None, "worktree_commondir_mismatch"

    if not (verified_common.name == ".git" or verified_common.name.endswith(".git")):
        return False, None, "invalid_commondir_name"

    if worktree_dir.parent != verified_common / "worktrees":
        return False, None, "worktree_dir_outside_common_dir"

    return True, verified_common, None


def resolve_repo_scope(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Resolve canonical repository scope across main checkouts and git worktrees.

    Uses `git rev-parse --git-common-dir --show-toplevel` (`shell=False`) plus
    bidirectional `.git` worktree pointer verification so:
    - Legitimate worktrees (e.g. `~/work-tmp/em-neural-1219` linked from
      `~/code/enhanced-memory-mcp/.git`) share `scope_key="repo:enhanced-memory-mcp"`
      with `is_worktree=True` and `worktree_verified=True`.
    - Planted `.git` files pointing to another repository fail closed
      (`in_git_repo=False`, `scope_key=None`, `worktree_verified=False`).
    - Submodules and repositories with a separate git directory receive no
      scope label (`in_git_repo=False`, `scope_key=None`).
    """
    target = Path(path or os.getcwd()).expanduser()
    if target.is_file():
        target = target.parent
    if not target.exists():
        return _fail_closed_repo_scope()

    try:
        proc = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "--git-common-dir", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=2.0,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return _fail_closed_repo_scope()

    if proc.returncode != 0:
        return _fail_closed_repo_scope()

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        return _fail_closed_repo_scope()

    raw_common, raw_top = lines[0], lines[1]
    top_path = Path(raw_top).resolve()
    common_path = Path(raw_common)
    if not common_path.is_absolute():
        common_path = (target / common_path).resolve()
    else:
        common_path = common_path.resolve()

    dot_git = top_path / ".git"
    if dot_git.is_file():
        ok, verified_common, rej_reason = _verify_worktree_link(top_path, common_path)
        if not ok or verified_common is None:
            return _fail_closed_repo_scope(rej_reason or "unverified_worktree_link")
        common_path = verified_common
        worktree_verified = True
    elif dot_git.is_dir():
        if dot_git.resolve() != common_path:
            return _fail_closed_repo_scope("primary_gitdir_mismatch")
        worktree_verified = True
    else:
        return _fail_closed_repo_scope("missing_dot_git")

    if common_path.name == ".git":
        canonical_root = common_path.parent
    elif common_path.name.endswith(".git"):
        canonical_root = common_path
    else:
        canonical_root = top_path

    repo_name = canonical_root.name[:-4] if canonical_root.name.endswith(".git") else canonical_root.name
    is_worktree = top_path != canonical_root and (
        common_path.name == ".git" or common_path.name.endswith(".git")
    )

    return {
        "in_git_repo": True,
        "repo_name": repo_name,
        "scope_key": f"repo:{repo_name}",
        "toplevel": str(top_path),
        "common_dir": str(common_path),
        "canonical_root": str(canonical_root),
        "is_worktree": is_worktree,
        "worktree_verified": worktree_verified,
    }
