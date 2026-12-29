"""Rule-5 graduated deterministic AST hygiene checks for shipping Python modules.

Graduates recurring prose failure classes (`python_env:python3`, syntax-breaking
`.py` edits, `shell=True` subprocess regressions, and retired `/Volumes/SSDRAID0`
paths) into fast, deterministic AST checks with explicit falsification coverage.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {".venv", "tests", "evals", "__pycache__", "migrations", ".git"}
)

_SUBPROC_METHODS: frozenset[str] = frozenset(
    {"run", "Popen", "check_output", "check_call", "call"}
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

        def _is_bare_python3_seq(expr: ast.AST, env: dict[str, bool]) -> bool:
            if (
                isinstance(expr, (ast.List, ast.Tuple))
                and bool(expr.elts)
                and isinstance(expr.elts[0], ast.Constant)
                and expr.elts[0].value == "python3"
            ):
                return True
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
                return _is_bare_python3_seq(expr.left, env)
            if isinstance(expr, ast.Name):
                return env.get(expr.id, False)
            return False

        def _inspect_expr(expr: ast.AST, env: dict[str, bool]) -> None:
            for node in ast.walk(expr):
                if not isinstance(node, ast.Call):
                    continue
                args_kw_expr: ast.AST | None = None
                for kw in node.keywords:
                    if (
                        kw.arg == "shell"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        loc = f"{rel}:{node.lineno}"
                        if loc not in findings["shell_true"]:
                            findings["shell_true"].append(loc)
                    elif kw.arg == "args":
                        args_kw_expr = kw.value
                fn = node.func
                fname = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else "")
                )
                if fname in _SUBPROC_METHODS:
                    cmd_expr = node.args[0] if node.args else args_kw_expr
                    if cmd_expr is not None and _is_bare_python3_seq(cmd_expr, env):
                        loc = f"{rel}:{node.lineno}"
                        if loc not in findings["bare_python3_subproc"]:
                            findings["bare_python3_subproc"].append(loc)

        def _scan_scope(stmts: list[ast.stmt], inherited: dict[str, bool]) -> None:
            local_bare = dict(inherited)
            for stmt in stmts:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    _inspect_expr(stmt.value, local_bare)
                    local_bare[stmt.targets[0].id] = _is_bare_python3_seq(stmt.value, local_bare)
                    continue
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    _inspect_expr(stmt.value, local_bare)
                    local_bare[stmt.target.id] = _is_bare_python3_seq(stmt.value, local_bare)
                    continue
                if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                    _inspect_expr(stmt.value, local_bare)
                    continue

                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in stmt.decorator_list:
                        _inspect_expr(dec, local_bare)
                    _scan_scope(stmt.body, local_bare)
                    continue
                if isinstance(stmt, ast.ClassDef):
                    for dec in stmt.decorator_list:
                        _inspect_expr(dec, local_bare)
                    _scan_scope(stmt.body, local_bare)
                    continue

                has_child_block = False
                for header_attr in ("test", "iter", "subject"):
                    hdr = getattr(stmt, header_attr, None)
                    if isinstance(hdr, ast.AST):
                        _inspect_expr(hdr, local_bare)
                for with_item in getattr(stmt, "items", []) or []:
                    if isinstance(with_item, ast.withitem):
                        _inspect_expr(with_item.context_expr, local_bare)
                for child_attr in ("body", "orelse", "finalbody"):
                    child_stmts = getattr(stmt, child_attr, None)
                    if isinstance(child_stmts, list) and child_stmts and isinstance(child_stmts[0], ast.stmt):
                        has_child_block = True
                        _scan_scope(child_stmts, local_bare)
                for handler in getattr(stmt, "handlers", []) or []:
                    has_child_block = True
                    _scan_scope(handler.body, local_bare)
                if not has_child_block:
                    _inspect_expr(stmt, local_bare)

        _scan_scope(tree.body, {})
    return findings


def test_shipping_modules_pass_graduated_static_hygiene_checks() -> None:
    override = os.environ.get("EM_HYGIENE_SCAN_ROOT", "").strip()
    scan_root = Path(override).expanduser().resolve() if override else ROOT
    findings = scan_shipping_python_hygiene(scan_root)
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
    (tmp_path / "bad_py3_cmdvar.py").write_text(
        "import subprocess\n"
        "def run_step(dry=False):\n"
        "    cmd = ['python3', 'ops/dream_distill.py', '--days', '2'] + (['--dry-run'] if dry else [])\n"
        "    return subprocess.run(cmd, shell=False, capture_output=True)\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_py3_popen.py").write_text(
        "import subprocess\n"
        "def run_popen():\n"
        "    cmd = ['python3', 'neural_controller/rlm_distiller.py']\n"
        "    cmd.append('--apply')\n"
        "    return subprocess.Popen(cmd)\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_py3_call.py").write_text(
        "import subprocess\nsubprocess.call(['python3', 'worker.py'])\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_py3_kwargs.py").write_text(
        "import subprocess\nsubprocess.run(args=['python3', 'worker.py'], shell=False)\n",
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
    for fname in ("bad_py3.py:", "bad_py3_cmdvar.py:", "bad_py3_popen.py:", "bad_py3_call.py:", "bad_py3_kwargs.py:"):
        assert any(loc.startswith(fname) for loc in bad["bare_python3_subproc"]), (fname, bad["bare_python3_subproc"])
    assert len(bad["bare_python3_subproc"]) == 5
    assert bad["retired_ssdraid0_path"] == ["bad_path.py"]
    assert len(bad["syntax_error"]) == 1 and bad["syntax_error"][0].startswith("bad_syntax.py:")
    assert len(bad["invalid_json"]) == 1 and bad["invalid_json"][0].startswith("bad_cfg.json:")
