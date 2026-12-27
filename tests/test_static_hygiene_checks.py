"""Rule-5 graduated deterministic AST hygiene checks for shipping Python modules.

Graduates recurring prose failure classes (`python_env:python3`, syntax-breaking
`.py` edits, `shell=True` subprocess regressions, and retired `/Volumes/SSDRAID0`
paths) into fast, deterministic AST checks with explicit falsification coverage.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {".venv", "tests", "evals", "__pycache__", "migrations", ".git"}
)


def scan_shipping_python_hygiene(root: Path) -> dict[str, list[str]]:
    """Scan shipping `.py` and `.json` files under `root` for deterministic fault classes."""
    findings: dict[str, list[str]] = {
        "syntax_error": [],
        "invalid_json": [],
        "shell_true": [],
        "bare_python3_subproc": [],
        "retired_ssdraid0_path": [],
    }
    for jpath in sorted(root.rglob("*.json")):
        jrel = str(jpath.relative_to(root))
        jparts = set(jpath.relative_to(root).parts)
        if jparts & _EXCLUDED_DIRS or jpath.name.startswith("test_"):
            continue
        try:
            json.loads(jpath.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            findings["invalid_json"].append(f"{jrel}:{exc}")
    for path in sorted(root.rglob("*.py")):
        rel = str(path.relative_to(root))
        parts = set(path.relative_to(root).parts)
        if parts & _EXCLUDED_DIRS or path.name.startswith("test_"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "/Volumes/SSDRAID0" in text:
            findings["retired_ssdraid0_path"].append(rel)
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            findings["syntax_error"].append(f"{rel}:{exc.lineno}:{exc.msg}")
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    findings["shell_true"].append(f"{rel}:{node.lineno}")
            fn = node.func
            fname = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if fname in ("run", "Popen", "check_output", "check_call") and node.args:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, (ast.List, ast.Tuple))
                    and arg0.elts
                    and isinstance(arg0.elts[0], ast.Constant)
                    and arg0.elts[0].value == "python3"
                ):
                    findings["bare_python3_subproc"].append(f"{rel}:{node.lineno}")
    return findings


def test_shipping_modules_pass_graduated_static_hygiene_checks() -> None:
    findings = scan_shipping_python_hygiene(ROOT)
    assert findings == {
        "syntax_error": [],
        "invalid_json": [],
        "shell_true": [],
        "bare_python3_subproc": [],
        "retired_ssdraid0_path": [],
    }, f"Static hygiene violations found: {findings}"


def test_static_hygiene_scanner_falsification_catches_every_injected_fault(
    tmp_path: Path,
) -> None:
    """Break synthetic shipping files on purpose and verify every check fails red."""
    (tmp_path / "good_mod.py").write_text(
        "import subprocess, sys\nsubprocess.run([sys.executable, '-V'], shell=False)\n",
        encoding="utf-8",
    )
    (tmp_path / "good_cfg.json").write_text('{"ok": true}\n', encoding="utf-8")
    assert scan_shipping_python_hygiene(tmp_path) == {
        "syntax_error": [],
        "invalid_json": [],
        "shell_true": [],
        "bare_python3_subproc": [],
        "retired_ssdraid0_path": [],
    }

    (tmp_path / "bad_shell.py").write_text(
        "import subprocess\nsubprocess.run('echo hi', shell=True)\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_py3.py").write_text(
        "import subprocess\nsubprocess.run(['python3', 'script.py'], shell=False)\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_path.py").write_text(
        "DATA = '/Volumes/SSDRAID0/agentic-system/memory.db'\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_syntax.py").write_text(
        "def broken(:\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_cfg.json").write_text("{invalid json", encoding="utf-8")

    bad = scan_shipping_python_hygiene(tmp_path)
    assert len(bad["shell_true"]) == 1 and bad["shell_true"][0].startswith("bad_shell.py:")
    assert len(bad["bare_python3_subproc"]) == 1 and bad["bare_python3_subproc"][0].startswith("bad_py3.py:")
    assert bad["retired_ssdraid0_path"] == ["bad_path.py"]
    assert len(bad["syntax_error"]) == 1 and bad["syntax_error"][0].startswith("bad_syntax.py:")
    assert len(bad["invalid_json"]) == 1 and bad["invalid_json"][0].startswith("bad_cfg.json:")
