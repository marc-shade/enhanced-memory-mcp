#!/usr/bin/env python3
"""
Memory ingestion sanitization and worktree-aware repository scoping.

Clean-room helpers:
1. `strip_injected_memory(text)`: removes recalled-memory context blocks
   injected by hooks (`[memory-recall]`, `<recalled_memory>`, `<memory-recall>`,
   `<hindsight_*>`, `[distilled-strategy]`) before session backfill, entity
   storage, or RLM distillation so injected context never feeds back into stored
   memories.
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


def resolve_repo_scope(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Resolve canonical repository scope across main checkouts and git worktrees.

    Uses `git rev-parse --git-common-dir --show-toplevel` (`shell=False`) so a
    worktree at `~/work-tmp/em-neural-1219` whose common git dir is
    `~/code/enhanced-memory-mcp/.git` resolves to `repo_name="enhanced-memory-mcp"`
    and `scope_key="repo:enhanced-memory-mcp"` with `is_worktree=True`.
    """
    target = Path(path or os.getcwd()).expanduser()
    if target.is_file():
        target = target.parent
    if not target.exists():
        return {
            "in_git_repo": False,
            "repo_name": None,
            "scope_key": None,
            "toplevel": None,
            "common_dir": None,
            "is_worktree": False,
        }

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
        return {
            "in_git_repo": False,
            "repo_name": None,
            "scope_key": None,
            "toplevel": None,
            "common_dir": None,
            "is_worktree": False,
        }

    if proc.returncode != 0:
        return {
            "in_git_repo": False,
            "repo_name": None,
            "scope_key": None,
            "toplevel": None,
            "common_dir": None,
            "is_worktree": False,
        }

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        return {
            "in_git_repo": False,
            "repo_name": None,
            "scope_key": None,
            "toplevel": None,
            "common_dir": None,
            "is_worktree": False,
        }

    raw_common, raw_top = lines[0], lines[1]
    top_path = Path(raw_top).resolve()
    common_path = Path(raw_common)
    if not common_path.is_absolute():
        common_path = (target / common_path).resolve()
    else:
        common_path = common_path.resolve()

    if common_path.name == ".git":
        canonical_root = common_path.parent
    elif common_path.name.endswith(".git"):
        canonical_root = common_path
    else:
        canonical_root = top_path

    repo_name = canonical_root.name[:-4] if canonical_root.name.endswith(".git") else canonical_root.name
    is_worktree = top_path != canonical_root and common_path.name == ".git"

    return {
        "in_git_repo": True,
        "repo_name": repo_name,
        "scope_key": f"repo:{repo_name}",
        "toplevel": str(top_path),
        "common_dir": str(common_path),
        "canonical_root": str(canonical_root),
        "is_worktree": is_worktree,
    }
