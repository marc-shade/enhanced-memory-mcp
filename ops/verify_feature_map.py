#!/usr/bin/env python3
"""Rule-1 & Rule-2 Feature Map structural verifier and user-perspective end-to-end proof runner.

1. Structural check (default): parses `FEATURE_MAP.json`, verifies every listed
   backing file exists inside `repo_root` (no path traversal), and verifies via
   Python AST parsing that every listed `entry_tools` symbol is actually defined
   as a `def` or `async def` in at least one of its backing `.py` files.
2. User-perspective proof suite (`--run`): executes real end-to-end workflows in
   an isolated temporary directory (never touching `~/.claude/enhanced_memories/memory.db`):
   - `storage_and_fts_roundtrip`: real MemoryDatabase write, secret scrub, FTS5 search, status
   - `living_page_lifecycle`: real upsert, surgical delta_ops, retraction audit
   - `check_graduation_falsification_gate`: scan, fail-closed refusal without falsification proof,
     and verified registration dropping signature from open queue
   - `codegraph_fresh_index_health`: index a temp Python file with Universal Ctags (if installed)
     and confirm `files_missing_on_disk == 0` and real symbol lookup
   - `layer3_gates_check`: verify frozen Layer 3 eval suite SHA-256 when `eval_gates_v2.py` exists
   - `setup_probes` (when `setup/lib/` exists): run `schema_drift_probe.py`, and optionally
     live `daemon_probe.py` + `mcp_stdio_probe.py`
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _collect_defined_functions(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
    return names


def verify_structure(
    repo_root: str | Path,
    feature_map_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed structural verification of FEATURE_MAP.json against the repo tree."""
    root = Path(repo_root).expanduser().resolve()
    fmap_path = (
        Path(feature_map_path).expanduser().resolve()
        if feature_map_path is not None
        else root / "FEATURE_MAP.json"
    )
    if not fmap_path.is_file():
        return {
            "ok": False,
            "error": f"FEATURE_MAP.json missing: {fmap_path}",
            "missing_files": [str(fmap_path)],
            "missing_tools": [],
        }

    data = json.loads(fmap_path.read_text(encoding="utf-8"))
    features = data.get("features")
    if not isinstance(features, list) or not features:
        return {
            "ok": False,
            "error": "FEATURE_MAP.json must contain a non-empty 'features' list",
            "missing_files": [],
            "missing_tools": [],
        }

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    missing_files: list[str] = []
    traversal_files: list[str] = []
    missing_tools: list[dict[str, str]] = []
    ast_cache: dict[Path, set[str]] = {}
    checked_files: set[str] = set()
    checked_tools = 0

    for feat in features:
        fid = str(feat.get("id") or "").strip()
        if not fid:
            return {"ok": False, "error": "Feature entry missing non-empty 'id'"}
        if fid in seen_ids:
            duplicate_ids.append(fid)
        seen_ids.add(fid)

        backing = feat.get("backing_files") or []
        defined_in_feature: set[str] = set()
        for rel in backing:
            rel_s = str(rel)
            candidate = (root / rel_s).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                traversal_files.append(f"{fid}:{rel_s}")
                continue
            checked_files.add(rel_s)
            if not candidate.is_file():
                missing_files.append(f"{fid}:{rel_s}")
                continue
            if candidate.suffix == ".py":
                if candidate not in ast_cache:
                    ast_cache[candidate] = _collect_defined_functions(candidate)
                defined_in_feature |= ast_cache[candidate]

        for tool_name in feat.get("entry_tools") or []:
            tname = str(tool_name).strip()
            checked_tools += 1
            if tname not in defined_in_feature:
                missing_tools.append({"feature": fid, "tool": tname})

    ok = not (duplicate_ids or missing_files or traversal_files or missing_tools)
    return {
        "ok": ok,
        "repo_root": str(root),
        "feature_map_path": str(fmap_path),
        "feature_count": len(features),
        "backing_files_checked": len(checked_files),
        "entry_tools_checked": checked_tools,
        "duplicate_ids": duplicate_ids,
        "traversal_files": traversal_files,
        "missing_files": missing_files,
        "missing_tools": missing_tools,
    }


def run_user_proofs(
    repo_root: str | Path,
    *,
    include_socket_probes: bool = True,
) -> dict[str, Any]:
    """Run real isolated end-to-end user-perspective proofs for mapped features."""
    root = Path(repo_root).expanduser().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    checks: dict[str, dict[str, Any]] = {}
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="em_feature_proof_") as td:
        td_p = Path(td)
        db_path = td_p / "memory.db"
        env_backup = {
            k: os.environ.get(k)
            for k in ("ENHANCED_MEMORY_DIR", "ENHANCED_MEMORY_DB_PATH", "MEMORY_DB_PATH", "MEMORY_QDRANT_URL")
        }
        os.environ["ENHANCED_MEMORY_DIR"] = str(td_p)
        os.environ["ENHANCED_MEMORY_DB_PATH"] = str(db_path)
        os.environ["MEMORY_DB_PATH"] = str(db_path)
        os.environ["MEMORY_QDRANT_URL"] = "http://127.0.0.1:1"
        try:
            # 1. Storage, secret scrubbing, FTS5 search, and memory status
            try:
                from memory_db_service import MemoryDatabase

                db = MemoryDatabase(db_path)
                fake_tok = "ghp_" + ("A" * 36)
                r_create = db.create_entities(
                    [
                        {
                            "name": "proof_feature_entity",
                            "entityType": "project",
                            "observations": [
                                f"Deployment uses 127.0.0.1:9106 and redacted token {fake_tok}."
                            ],
                        }
                    ],
                    origin={"agent": "feature_map_proof", "channel": "user"},
                )
                r_search = db.search_nodes("9106", limit=5)
                r_status = db.get_memory_status()
                found_names = [e.get("name") for e in (r_search.get("results") or [])]
                scrubbed_ok = r_create.get("secrets_redacted_count", 0) >= 1
                con = sqlite3.connect(str(db_path))
                raw_obs = " ".join(
                    str(r[0]) for r in con.execute("SELECT content FROM observations").fetchall()
                )
                con.close()
                no_raw_secret = fake_tok not in raw_obs
                passed = bool(
                    r_create.get("success")
                    and "proof_feature_entity" in found_names
                    and scrubbed_ok
                    and no_raw_secret
                    and r_status.get("entities", {}).get("total", 0) >= 1
                )
                checks["storage_and_fts_roundtrip"] = {
                    "passed": passed,
                    "created": r_create.get("created"),
                    "secrets_redacted_count": r_create.get("secrets_redacted_count"),
                    "search_hits": len(found_names),
                    "raw_secret_absent": no_raw_secret,
                }
            except Exception as exc:
                checks["storage_and_fts_roundtrip"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

            # 2. Living wiki pages lifecycle (upsert -> surgical delta -> retraction check)
            try:
                import living_pages as lp

                up = lp.upsert_living_page(
                    db_path,
                    slug="proof/feature-map",
                    title="Feature Map Proof Page",
                    question="Does living_pages preserve unedited blocks cleanly?",
                    sections=[
                        {
                            "id": "overview",
                            "heading": "Overview",
                            "blocks": [
                                {
                                    "markdown": "Primary service binds 127.0.0.1:9106.",
                                    "based_on": ["proof_feature_entity"],
                                }
                            ],
                        }
                    ],
                )
                delta = lp.apply_living_page_delta(
                    db_path,
                    "proof/feature-map",
                    [
                        {
                            "op": "append_block",
                            "section_id": "overview",
                            "markdown": "Verified in isolated feature-map proof.",
                            "based_on": ["proof_feature_entity"],
                        }
                    ],
                )
                retr = lp.check_living_page_retractions(db_path, slug="proof/feature-map")
                passed = bool(up.get("success") and delta.get("success") and retr.get("success") and delta.get("revision") == 2)
                checks["living_page_lifecycle"] = {
                    "passed": passed,
                    "revision": delta.get("revision"),
                    "retractions_checked": len(retr.get("reports") or []),
                }
            except Exception as exc:
                checks["living_page_lifecycle"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

            # 3. Rule-5 Check Graduation scan + fail-closed falsification proof gate
            try:
                from ops import check_graduation as cg

                con = sqlite3.connect(str(db_path))
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS distilled_strategies (
                        strategy_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        signature_key TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        title TEXT NOT NULL,
                        trigger_pattern TEXT NOT NULL,
                        strategy_text TEXT NOT NULL,
                        anti_pattern TEXT NOT NULL,
                        support_count INTEGER NOT NULL,
                        recovery_rate REAL NOT NULL,
                        confidence REAL NOT NULL,
                        active INTEGER NOT NULL DEFAULT 1
                    )
                    """
                )
                con.execute(
                    """
                    INSERT INTO distilled_strategies (
                        signature_key, domain, title, trigger_pattern, strategy_text,
                        anti_pattern, support_count, recovery_rate, confidence, active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        "python_env:bare_python3",
                        "python_env",
                        "Bare python3 failure",
                        "python3 fails on 3.9",
                        "Use explicit project venv interpreter",
                        "Calling bare python3",
                        12,
                        0.25,
                        0.8,
                    ),
                )
                con.commit()
                con.close()

                scan1 = cg.scan_graduation_candidates(db_path, min_support=5)
                refused_empty_proof = False
                try:
                    cg.register_graduated_check(
                        db_path,
                        signature_key="python_env:bare_python3",
                        source_kind="distilled_strategy",
                        source_refs=["distilled_strategies:1"],
                        strength_level=3,
                        check_path=str(root / "ops" / "check_graduation.py"),
                        falsification_proof="",
                        status="verified",
                    )
                except ValueError:
                    refused_empty_proof = True

                reg = cg.register_graduated_check(
                    db_path,
                    signature_key="python_env:bare_python3",
                    source_kind="distilled_strategy",
                    source_refs=["distilled_strategies:1"],
                    strength_level=3,
                    check_path=str(root / "ops" / "check_graduation.py"),
                    falsification_proof="Broke interpreter check -> failed red (exit 1); restored -> exit 0",
                    status="verified",
                    prose_retired=True,
                )
                scan2 = cg.scan_graduation_candidates(db_path, min_support=5)
                sigs1 = {c["signature_key"] for c in scan1["candidates"]}
                sigs2 = {c["signature_key"] for c in scan2["candidates"]}
                passed = bool(
                    "python_env:bare_python3" in sigs1
                    and refused_empty_proof
                    and reg.get("ok")
                    and "python_env:bare_python3" not in sigs2
                )
                checks["check_graduation_falsification_gate"] = {
                    "passed": passed,
                    "initial_candidates": len(sigs1),
                    "refused_empty_falsification_proof": refused_empty_proof,
                    "remaining_after_verify": len(sigs2),
                }
            except Exception as exc:
                checks["check_graduation_falsification_gate"] = {
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            # 4. CodeGraph fresh index + zero missing files health check
            ctags_bin = os.environ.get("CTAGS_BIN") or shutil.which("ctags") or "/opt/homebrew/bin/ctags"
            if Path(ctags_bin).is_file():
                try:
                    import knowledge_codegraph_tools as kct
                    from codegraph_indexer import index_codegraph

                    sample_dir = td_p / "sample_pkg"
                    sample_dir.mkdir()
                    (sample_dir / "mod.py").write_text(
                        "def helper_fn():\n    return 42\n\ndef caller_fn():\n    return helper_fn()\n",
                        encoding="utf-8",
                    )
                    cg_res = index_codegraph(str(db_path), str(sample_dir), ctags_bin=ctags_bin)
                    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                    kct._HEALTH_CACHE = None
                    health = kct._index_health(con)
                    con.close()
                    passed = bool(
                        cg_res.get("success")
                        and health.get("symbols", 0) >= 2
                        and health.get("files_missing_on_disk") == 0
                    )
                    checks["codegraph_fresh_index_health"] = {
                        "passed": passed,
                        "symbols": health.get("symbols"),
                        "files_missing_on_disk": health.get("files_missing_on_disk"),
                    }
                except Exception as exc:
                    checks["codegraph_fresh_index_health"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            else:
                checks["codegraph_fresh_index_health"] = {
                    "passed": True,
                    "skipped": True,
                    "reason": f"ctags binary not installed at {ctags_bin}",
                }

            # 5. Layer 3 frozen eval gates SHA-256 check (when eval_gates_v2.py is present)
            eg_v2 = root / "neural_controller" / "layer3" / "eval_gates_v2.py"
            if eg_v2.is_file():
                proc = subprocess.run(
                    [sys.executable, str(eg_v2), "verify-suite"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    shell=False,
                    check=False,
                    timeout=30,
                )
                checks["layer3_gates_check"] = {
                    "passed": proc.returncode == 0,
                    "exit_code": proc.returncode,
                    "output_tail": (proc.stdout or proc.stderr or "").strip()[-200:],
                }
            else:
                checks["layer3_gates_check"] = {
                    "passed": True,
                    "skipped": True,
                    "reason": "eval_gates_v2.py not shipped in this branch",
                }

            # 6. Optional setup/lib probes (standalone repo ships schema/daemon/mcp_stdio probes)
            schema_probe = root / "setup" / "lib" / "schema_drift_probe.py"
            if schema_probe.is_file():
                sp = subprocess.run(
                    [sys.executable, str(schema_probe), "--db", str(db_path)],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    shell=False,
                    check=False,
                    timeout=30,
                )
                checks["setup_schema_drift_probe"] = {
                    "passed": sp.returncode == 0,
                    "exit_code": sp.returncode,
                }

            daemon_probe = root / "setup" / "lib" / "daemon_probe.py"
            stdio_probe = root / "setup" / "lib" / "mcp_stdio_probe.py"
            if include_socket_probes and daemon_probe.is_file() and stdio_probe.is_file():
                sock_path = td_p / "proof.sock"
                probe_env = dict(os.environ)
                probe_env.pop("AGENTIC_SYSTEM_PATH", None)
                probe_env["ENHANCED_MEMORY_DIR"] = str(td_p)
                probe_env["ENHANCED_MEMORY_DB_PATH"] = str(db_path)
                probe_env["MEMORY_DB_SOCKET_PATH"] = str(sock_path)
                daemon_proc = subprocess.Popen(
                    [sys.executable, str(root / "memory_db_service.py")],
                    cwd=str(root),
                    env=probe_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    shell=False,
                )
                try:
                    for _ in range(50):
                        if sock_path.exists():
                            break
                        time.sleep(0.1)
                    dp = subprocess.run(
                        [sys.executable, str(daemon_probe), "--socket", str(sock_path)],
                        cwd=str(root),
                        env=probe_env,
                        capture_output=True,
                        text=True,
                        shell=False,
                        check=False,
                        timeout=30,
                    )
                    checks["setup_daemon_probe"] = {
                        "passed": dp.returncode == 0,
                        "exit_code": dp.returncode,
                    }
                    sh = td_p / "run_mcp_proof.sh"
                    sh.write_text(
                        f'#!/bin/sh\nexec "{sys.executable}" "{root / "server.py"}"\n',
                        encoding="utf-8",
                    )
                    sh.chmod(0o755)
                    mp = subprocess.run(
                        [sys.executable, str(stdio_probe), "--command", str(sh), "--timeout", "30"],
                        cwd=str(root),
                        env=probe_env,
                        capture_output=True,
                        text=True,
                        shell=False,
                        check=False,
                        timeout=45,
                    )
                    checks["setup_mcp_stdio_probe"] = {
                        "passed": mp.returncode == 0,
                        "exit_code": mp.returncode,
                    }
                finally:
                    daemon_proc.terminate()
                    try:
                        daemon_proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        daemon_proc.kill()
        finally:
            for k, v in env_backup.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    all_passed = all(bool(v.get("passed")) for v in checks.values())
    return {
        "ok": all_passed,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "checks_total": len(checks),
        "checks_passed": sum(1 for v in checks.values() if v.get("passed")),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify FEATURE_MAP.json structure and run user proofs.")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Root directory of enhanced-memory-mcp",
    )
    ap.add_argument("--feature-map", type=Path, default=None, help="Path to FEATURE_MAP.json")
    ap.add_argument("--run", action="store_true", help="Also run isolated end-to-end user proofs")
    ap.add_argument(
        "--no-socket-probes",
        action="store_true",
        help="Skip live Unix-socket daemon and stdio probes when running in socket-restricted sandboxes",
    )
    args = ap.parse_args(argv)

    struct_rep = verify_structure(args.repo_root, args.feature_map)
    out: dict[str, Any] = {"structure": struct_rep, "ok": bool(struct_rep.get("ok"))}
    if args.run and struct_rep.get("ok"):
        proof_rep = run_user_proofs(args.repo_root, include_socket_probes=not args.no_socket_probes)
        out["user_proofs"] = proof_rep
        out["ok"] = bool(struct_rep.get("ok") and proof_rep.get("ok"))

    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
