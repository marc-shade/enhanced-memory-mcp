"""The memory report must know the status words that the programs really write (found on live data, 2026-12-29).

With invented lists the report showed 1,958 of 3,766 recall decisions as "<other>" and left out five "empty" steps of the
lifecycle job without a word. The words are read from the writers' own code here, so a new word there turns this red.
Gaps / not covered: a word that a writer builds at run time.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import memory_observability_report as mor  # noqa: E402


def _function(path: Path, name: str) -> ast.AST:
    found = [n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, f"{name} in {path.name}: {len(found)}"
    return found[0]


def _words(node: ast.AST | None) -> set[str]:
    """The words an expression can give: a text, the first part of a pair, both sides of an if."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Tuple) and node.elts:
        return _words(node.elts[0])
    if isinstance(node, ast.IfExp):
        return _words(node.body) | _words(node.orelse)
    return set()


def _returned(func: ast.AST) -> set[str]:
    return set().union(*(_words(n.value) for n in ast.walk(func) if isinstance(n, ast.Return)))


def _set_as(tree: ast.AST, key: str) -> set[str]:
    """The words given as `key=...` in a call or as `"key": ...` in a dict."""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.keyword) and n.arg == key:
            out |= _words(n.value)
        elif isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and k.value == key:
                    out |= _words(v)
    return out


def test_the_lifecycle_words_are_known() -> None:
    path = ROOT / "ops" / "lifecycle_run.py"
    words = _returned(_function(path, "classify")) | _set_as(_function(path, "run_step"), "status")
    assert {"ok", "empty", "failed", "timeout", "skipped"} <= words
    assert words <= mor._ALLOWED_STEP_STATUSES


def test_the_recall_gate_words_are_known() -> None:
    path = REPO / "harness" / "recall_gate" / "recall_gate.py"
    if not path.is_file():
        pytest.skip("this checkout has no harness/recall_gate")
    words = _returned(_function(path, "decide")) | _set_as(ast.parse(path.read_text(encoding="utf-8")), "decision")
    assert {"inject", "repeat", "not_a_prompt", "undelivered"} <= words
    assert words <= mor._ALLOWED_DECISIONS


def test_the_recall_shadow_words_are_known() -> None:
    path = REPO / "harness" / "decider" / "recall_shadow.py"
    if not path.is_file():
        pytest.skip("this checkout has no harness/decider")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    words = _set_as(tree, "status") | _returned(_function(path, "_score"))
    assert {"ok", "error", "busy_skip", "no_candidates"} <= words
    assert words <= mor._ALLOWED_SHADOW_STATUSES


def test_empty_steps_are_shown_and_an_unknown_count_is_not_lost(tmp_path: Path) -> None:
    (tmp_path / "lifecycle_last.json").write_text(
        json.dumps({"counts": {"ok": 8, "empty": 5, "PRIVATE_WORD": 2, "failed": "x"}, "failed": [], "steps": []}), encoding="utf-8"
    )
    job = mor._inspect_ops_jobs(tmp_path)["lifecycle"]
    assert job["counts"] == {"ok": 8, "empty": 5, "<other>": 2}
    assert "PRIVATE_WORD" not in json.dumps(job)


def test_real_decisions_and_statuses_keep_their_names(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps({"decision": d}) + "\n" for d in ("inject", "repeat", "not_a_prompt", "undelivered", "PRIVATE")))
    shadow = tmp_path / "shadow.jsonl"
    shadow.write_text("".join(json.dumps({"status": s}) + "\n" for s in ("ok", "error", "busy_skip", "no_candidates", "PRIVATE")))
    gate, _ = mor._inspect_recall_gate(ledger)
    assert gate["decisions"] == {"inject": 1, "repeat": 1, "not_a_prompt": 1, "undelivered": 1, "<other>": 1}
    assert mor._inspect_recall_shadow(shadow)["statuses"] == {"ok": 1, "error": 1, "busy_skip": 1, "no_candidates": 1, "<other>": 1}
