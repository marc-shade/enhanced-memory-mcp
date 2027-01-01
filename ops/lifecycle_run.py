#!/usr/bin/env python3
"""Run the memory lifecycle steps the Inngest functions used to run, without Inngest.

Source functions (agentic-system/workflows/inngest/): memory_consolidation
(02:00 UTC), graph_enrichment (02:30), forgetting_pipeline (03:00). Steps, in
that order:

  pattern_extraction      MCP tool run_pattern_extraction(24h, min freq 2)
  causal_discovery        MCP tool run_causal_discovery(24h, min confidence 0.6)
  memory_curation         MCP tool autonomous_memory_curation
  outcome_reconciliation  subprocess: agentic-system/scripts/reconcile_action_outcomes.py --days 2
  graph_enrichment        in-process _enrich(24) loaded from the workflow module
  forgetting              in-process _forget(cap, dry_run) loaded from the workflow module
  consolidation_stats     MCP tool get_consolidation_stats (read-only, informational)

The two in-process steps reuse the workflow modules' own logic: this file
loads them from --workflows-dir with a stand-in `inngest` module (they import
it only to register triggers, which are never used here). The forgetting
candidate SQL is patched to exclude auto_memory/* entities: files are the source
of truth for those, and the reconcile job would otherwise revive what forgetting
archives. Not ported: the legacy consolidation_state.json snapshot writer and
the retired compression step.

Each step yields one JSON object: status is one of
  ok       ran and produced something (a count in its produced keys is > 0)
  empty    "ran, produced nothing": no error, but every produced key is 0/absent.
           NOT success: it is counted separately, and `never_produced` is set
           when the persisted history shows it has never produced anything
  failed   raised, timed out, or its result carried an error
  timeout  exceeded --step-timeout (the worker thread is abandoned; the process
           exits with os._exit after the result is written so it cannot hang)
  skipped  dry run of a step that would write
Exit 0 unless a step failed or timed out (1); a held lock exits 75; with
--fail-on-empty any empty step also exits 1. A lock file (flock) makes two
overlapping runs impossible. Results: lifecycle_last.json and a history file in
the state dir (default ~/.local/state/enhanced-memory).

Gaps / not covered: never run against the live server or DB by the author (the
contract forbids it); the MCP tool result shapes and the "produced" key sets
were read from the source, not observed. Step timeout abandons a stuck thread
rather than killing it. outcome_reconciliation and enrichment depend on files
and hosts outside this repo (agentic-system scripts, an ollama host) that tests
fake. Dry run does not call the mutating MCP tools; it only checks they exist.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_LIVE_DB = Path.home() / ".claude/enhanced_memories/memory.db"
DEFAULT_STATE = Path.home() / ".local/state/enhanced-memory"
DEFAULT_HALT_FILE = Path.home() / ".local/state/phoenix-persistent/HALT"


def _live_db() -> Path:
    """Resolve this node's live memory DB, honoring ENHANCED_MEMORY_DB_PATH / MEMORY_DB_PATH."""
    override = os.environ.get("ENHANCED_MEMORY_DB_PATH") or os.environ.get("MEMORY_DB_PATH")
    if override:
        return Path(os.path.expandvars(os.path.expanduser(override)))
    return DEFAULT_LIVE_DB


LIVE_DB = _live_db()
DEFAULT_MCP_URL = "http://127.0.0.1:9106/mcp"
DEFAULT_AGENTIC = Path(
    os.environ.get("AGENTIC_SYSTEM_PATH", str(Path(__file__).resolve().parent.parent))
).expanduser()
DEFAULT_WORKFLOWS = DEFAULT_AGENTIC / "workflows" / "inngest"
EXIT_LOCKED = 75


@dataclass
class Config:
    state_dir: Path = DEFAULT_STATE
    db_path: Path = field(default_factory=_live_db)
    mcp_url: str = "http://127.0.0.1:9106/mcp"
    workflows_dir: Path = DEFAULT_WORKFLOWS
    agentic_root: Path = DEFAULT_AGENTIC
    qdrant_url: str | None = None
    qdrant_collection: str | None = None
    ollama_url: str | None = None
    # Graph-judge hosts in preference order; the first that serves judge_model
    # is used. Empty = leave the workflow module's own host and model alone.
    judge_hosts: tuple[str, ...] = ()
    judge_model: str | None = None
    step_timeout: float = 600.0
    dry_run: bool = False
    fail_on_empty: bool = False
    forget_cap: int = 200
    # Subjects judged per run. Each is one model call with a 120 s timeout, so
    # 20 fits the step's 2700 s bound even when every call is slow (2026-11-12:
    # a 4-token call took 40 s on a contended GPU).
    enrich_cap: int = 20
    rlm_days: int = 30
    rlm_max_subcalls: int = 8
    rlm_ollama_url: str = os.environ.get("EM_DISTILL_OLLAMA_URL", "http://127.0.0.1:11434")
    rlm_model: str = "gemma4:e4b-it-q8_0"
    halt_file: Path | None = None
    outcome_checks_dir: Path | None = None
    durable_db_path: Path | None = None
    memory_dir: Path | None = None
    only: list[str] = field(default_factory=list)


@dataclass
class Step:
    name: str
    fn: Callable[[Config], Any]
    produced_keys: tuple[str, ...] = ()
    informational: bool = False  # never counted as empty (stats only)
    # Longer bound for a step known to be slow. A larger --step-timeout still wins.
    min_timeout: float | None = None


class StepError(Exception):
    pass


# --- MCP ---------------------------------------------------------------------


def _mcp_call(cfg: Config, tool: str, args: dict[str, Any] | None, mutates: bool) -> Any:
    from memory_canary import McpSession  # sibling module in ops/

    if mutates and not cfg.dry_run and cfg.db_path.resolve() != _live_db().resolve() and cfg.mcp_url.rstrip("/") == DEFAULT_MCP_URL.rstrip("/"):
        raise StepError(
            "--db is not the live store: refusing mutating MCP call against default live server "
            "(pass --mcp-url pointing to an isolated server or --dry-run)"
        )

    async def go() -> Any:
        async with McpSession(cfg.mcp_url) as mcp:
            if cfg.dry_run and mutates:
                names = await mcp.list_tool_names()
                if tool not in names:
                    raise StepError(f"tool {tool} not exposed by {cfg.mcp_url}")
                return {"skipped": f"dry run: {tool} would write"}
            return await mcp.call(tool, args or {})

    return asyncio.run(go())


def _as_dict(res: Any) -> dict[str, Any]:
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except ValueError:
            raise StepError(f"non-JSON tool result: {res[:200]}") from None
    if not isinstance(res, dict):
        raise StepError(f"unexpected tool result type {type(res).__name__}")
    return res


def step_pattern_extraction(cfg: Config) -> dict[str, Any]:
    return _as_dict(
        _mcp_call(cfg, "run_pattern_extraction", {"time_window_hours": 24, "min_pattern_frequency": 2}, True)
    )


def step_causal_discovery(cfg: Config) -> dict[str, Any]:
    return _as_dict(
        _mcp_call(cfg, "run_causal_discovery", {"time_window_hours": 24, "min_confidence": 0.6}, True)
    )


def step_memory_curation(cfg: Config) -> dict[str, Any]:
    return _as_dict(_mcp_call(cfg, "autonomous_memory_curation", {}, True))


def step_consolidation_stats(cfg: Config) -> dict[str, Any]:
    return _as_dict(_mcp_call(cfg, "get_consolidation_stats", {}, False))


# --- subprocess --------------------------------------------------------------


def step_outcome_reconciliation(cfg: Config) -> dict[str, Any]:
    script = cfg.agentic_root / "scripts" / "reconcile_action_outcomes.py"
    if not script.is_file():
        raise StepError(f"missing {script}")
    cmd = [sys.executable, str(script), "--days", "2"] + (["--dry-run"] if cfg.dry_run else [])
    # The script writes to the store named by this variable; pass --db through
    # so a run against a copy cannot write into the live database.
    env = {**os.environ, "ENHANCED_MEMORY_DB_PATH": str(cfg.db_path)}
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.step_timeout, check=False, env=env)
    if proc.returncode != 0:
        raise StepError((proc.stderr or proc.stdout)[:500])
    return _as_dict(proc.stdout)


# --- in-process workflow modules ---------------------------------------------

_FORGET_GUARD_OLD = "AND e.superseded_by IS NULL"
_FORGET_GUARD_NEW = "AND e.superseded_by IS NULL AND e.entity_type NOT LIKE 'auto_memory%'"


def load_workflow_module(workflows_dir: Path, name: str) -> types.ModuleType:
    path = workflows_dir / f"{name}.py"
    if not path.is_file():
        raise StepError(f"missing workflow module {path}")
    spec = importlib.util.spec_from_file_location(f"_em_lifecycle_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    had = "inngest" in sys.modules
    if not had:
        stub = types.ModuleType("inngest")
        stub.Inngest = object  # type: ignore[attr-defined]
        stub.Context = object  # type: ignore[attr-defined]
        sys.modules["inngest"] = stub
    try:
        spec.loader.exec_module(mod)
    finally:
        if not had:
            sys.modules.pop("inngest", None)
    return mod


def step_forgetting(cfg: Config) -> dict[str, Any]:
    mod = load_workflow_module(cfg.workflows_dir, "forgetting_pipeline")
    if _FORGET_GUARD_OLD not in mod._CANDIDATE_SQL:
        raise StepError("forgetting candidate SQL changed; auto_memory guard cannot be applied")
    mod._CANDIDATE_SQL = mod._CANDIDATE_SQL.replace(_FORGET_GUARD_OLD, _FORGET_GUARD_NEW)
    mod.DB = str(cfg.db_path)
    mod.AUDIT_FILE = cfg.state_dir / "forgetting_audit.jsonl"
    if cfg.qdrant_url:
        mod.QDRANT = cfg.qdrant_url
    if cfg.qdrant_collection:
        mod.COLLECTION = cfg.qdrant_collection
    elif not cfg.dry_run and cfg.db_path.resolve() != _live_db().resolve():
        # Forgetting deletes vector points. Against a copy of the store with the
        # default collection it would delete the LIVE entities' vectors.
        raise StepError("--db is not the live store: pass --qdrant-collection for its own vector collection")
    return mod._forget(cfg.forget_cap, cfg.dry_run)


# Local Ollama endpoint by default; override via EM_JUDGE_HOSTS for remote hosts.
JUDGE_HOSTS_DEFAULT = os.environ.get("MEMORY_OLLAMA_URL", "http://127.0.0.1:11434")
JUDGE_MODEL_DEFAULT = "gemma4:e4b-it-q8_0"


def pick_judge_host(hosts: tuple[str, ...], model: str, timeout: float = 6.0) -> tuple[str, list[str]]:
    """The first host whose ollama lists `model`, and why each earlier one was passed over."""
    import urllib.error
    import urllib.parse
    import urllib.request

    passed: list[str] = []
    for host in hosts:
        base = host.rstrip("/")
        parsed = urllib.parse.urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            passed.append(f"{base}: rejected non-http(s) scheme")
            continue
        url = f"{base}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:  # nosec B310
                names = {m.get("name") for m in json.loads(resp.read()).get("models") or []}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            passed.append(f"{base}: unreachable ({type(exc).__name__})")
            continue
        if model in names:
            return base, passed
        passed.append(f"{base}: does not serve {model}")
    raise StepError(f"no graph-judge host serves {model}: " + "; ".join(passed or ["no hosts given"]))


def step_graph_enrichment(cfg: Config) -> dict[str, Any]:
    mod = load_workflow_module(cfg.workflows_dir, "graph_enrichment")
    mod.DB = str(cfg.db_path)
    if cfg.qdrant_url:
        mod.QDRANT = cfg.qdrant_url
    if cfg.qdrant_collection:
        mod.EMBED_COLLECTION = cfg.qdrant_collection
    if not isinstance(getattr(mod, "MAX_ENTITIES_PER_RUN", None), int):
        raise StepError("graph_enrichment has no MAX_ENTITIES_PER_RUN; the per-run cap cannot be applied")
    mod.MAX_ENTITIES_PER_RUN = min(mod.MAX_ENTITIES_PER_RUN, max(1, cfg.enrich_cap))
    if cfg.ollama_url:
        mod.OLLAMA_URL = cfg.ollama_url
    passed: list[str] = []
    if cfg.judge_hosts:
        model = cfg.judge_model or JUDGE_MODEL_DEFAULT
        mod.OLLAMA_URL, passed = pick_judge_host(cfg.judge_hosts, model)
        mod.JUDGE_MODEL = model
    result = mod._enrich(24, write=not cfg.dry_run)
    if cfg.judge_hosts and isinstance(result, dict):
        result["judge"] = {"host": mod.OLLAMA_URL, "model": mod.JUDGE_MODEL, "passed_over": passed}
    return result


def step_lesson_dedup(cfg: Config) -> dict[str, Any]:
    """Fold re-stated lessons into the earlier one (ops/lesson_dedup.py)."""
    import lesson_dedup  # sibling module in ops/

    if not cfg.qdrant_collection and not cfg.dry_run and cfg.db_path.resolve() != _live_db().resolve():
        raise StepError("--db is not the live store: pass --qdrant-collection for its own vector collection")
    query = lesson_dedup.qdrant_neighbors(
        cfg.qdrant_url or "http://127.0.0.1:6333",
        cfg.qdrant_collection or lesson_dedup.DEFAULT_COLLECTION,
    )
    try:
        return lesson_dedup.run(
            cfg.db_path,
            query,
            cfg.state_dir,
            min_sim=lesson_dedup.min_sim_default(),
            apply=not cfg.dry_run,
        )
    except lesson_dedup.DedupError as exc:
        raise StepError(str(exc)) from exc


def step_rlm_distillation(cfg: Config) -> dict[str, Any]:
    """Bounded depth=1 RLM strategy distillation over action_outcomes in an isolated subprocess.

    Running in a child subprocess ensures a step timeout terminates and reaps the writer
    process cleanly before the lifecycle advances or releases `lifecycle.lock`.
    """
    script = Path(__file__).resolve().parent.parent / "neural_controller" / "rlm_distiller.py"
    if not script.is_file():
        raise StepError(f"missing {script}")
    cmd = [
        sys.executable,
        str(script),
        "--db",
        str(cfg.db_path),
        "--days",
        str(int(cfg.rlm_days)),
        "--max-subcalls",
        str(int(cfg.rlm_max_subcalls)),
        "--ollama-url",
        str(cfg.rlm_ollama_url),
        "--model",
        str(cfg.rlm_model),
    ]
    if not cfg.dry_run:
        cmd.append("--apply")

    # Reserve a small margin inside cfg.step_timeout so we can terminate+reap cleanly
    # before the outer thread timeout fires.
    sub_timeout = max(0.05, float(cfg.step_timeout) * 0.90)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=sub_timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise StepError(f"rlm_distiller timed out after {sub_timeout:.2f}s (subprocess terminated)") from None

    if proc.returncode != 0:
        detail = ""
        try:
            err_rep = json.loads(stdout or "")
            if isinstance(err_rep, dict):
                errs = err_rep.get("subcall_errors") or []
                first_err = errs[0].get("error", "distillation failed") if errs else "distillation failed"
                detail = f"{len(errs)} subcall error(s): {first_err}"
        except ValueError:
            detail = (stderr or stdout or f"exit {proc.returncode}")[:200]
        raise StepError(f"rlm_distiller failed: {detail[:250]}")

    rep = _as_dict(stdout)
    subcalls = int(_num(rep.get("subcalls_executed")))
    errs = rep.get("subcall_errors") or []
    if not rep.get("ok") or (subcalls > 0 and len(errs) * 2 > subcalls):
        first_err = errs[0].get("error", "majority subcalls failed") if errs else "distillation failed"
        raise StepError(f"rlm_distiller failed ({len(errs)}/{subcalls} subcall errors): {first_err}")
    return {
        "candidates": rep["clusters_selected"],
        "clusters_skipped_unchanged": rep.get("clusters_skipped_unchanged", 0),
        "clusters_skipped_disabled": rep.get("clusters_skipped_disabled", 0),
        "strategies_distilled": rep["strategies_distilled"],
        "strategies_persisted": rep["strategies_persisted"],
        "subcalls_executed": subcalls,
        "subcall_error_count": len(errs),
        "depth0_stats": rep["depth0_stats"],
        "mode": rep["mode"],
        "model": rep["model"],
    }


def step_living_page_retractions(cfg: Config) -> dict[str, Any]:
    """Audit Living Wiki Pages for deleted/superseded/expired `based_on` sources."""
    parent_dir = str(Path(__file__).resolve().parents[1])
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from living_pages import check_living_page_retractions

    rep = check_living_page_retractions(cfg.db_path)
    if not rep.get("success"):
        raise StepError(str(rep.get("error", "living_page_retractions failed")))
    reports = rep.get("reports") or []
    retracted_slugs = [r["slug"] for r in reports if r.get("needs_retraction")]
    pending_entities = sum(int(r.get("pending_new_entities") or 0) for r in reports)
    return {
        "pages_checked": int(rep.get("pages_checked", 0)),
        "pages_needing_retraction": int(rep.get("pages_needing_retraction", 0)),
        "retracted_slugs": retracted_slugs,
        "total_pending_new_entities": pending_entities,
        "reports": [
            {
                "slug": r["slug"],
                "needs_retraction": bool(r.get("needs_retraction")),
                "retracted_block_count": len(r.get("retracted_blocks") or []),
                "pending_new_entities": int(r.get("pending_new_entities") or 0),
            }
            for r in reports
        ],
    }


def step_goal_outcome_closure(cfg: Config) -> dict[str, Any]:
    """Reconcile downstream goal-level outcomes from outcome-checker and durable-agents."""
    parent_dir = str(Path(__file__).resolve().parents[1])
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from goal_outcomes import reconcile_goal_outcomes

    rep = reconcile_goal_outcomes(
        cfg.db_path,
        outcome_checks_dir=cfg.outcome_checks_dir,
        durable_db_path=cfg.durable_db_path,
        dry_run=cfg.dry_run,
    )
    if not rep.get("success"):
        raise StepError(str(rep.get("error", "goal_outcome_closure failed")))
    return rep


def step_living_page_refresh(cfg: Config) -> dict[str, Any]:
    """Refresh Living Wiki Pages for retracted sources and semantic/lexical curated deltas."""
    parent_dir = str(Path(__file__).resolve().parents[1])
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from living_pages import refresh_living_pages

    rep = refresh_living_pages(
        cfg.db_path,
        dry_run=cfg.dry_run,
        use_semantic=True,
        use_llm=not cfg.dry_run,
        ollama_url=cfg.rlm_ollama_url,
        llm_model=cfg.rlm_model,
    )
    if not rep.get("success"):
        raise StepError(str(rep.get("error", "living_page_refresh failed")))
    return rep


def step_dream_digest(cfg: Config) -> dict[str, Any]:
    """Write non-destructive nightly Dream Digest auditing memory files, DB, and lifecycle."""
    import dream_distill  # sibling module in ops/

    kwargs: dict[str, Any] = {
        "db_path": cfg.db_path,
        "state_dir": cfg.state_dir,
        "halt_file": cfg.halt_file,
        "dry_run": cfg.dry_run,
    }
    if cfg.memory_dir is not None:
        kwargs["memory_dir"] = cfg.memory_dir
    rep = dream_distill.run_dream_digest(**kwargs)
    if not rep.get("success"):
        raise StepError(str(rep.get("error", "dream_digest failed")))
    return rep


def default_steps() -> list[Step]:
    return [
        Step("pattern_extraction", step_pattern_extraction, ("patterns_promoted", "semantic_memories_created")),
        Step(
            "memory_curation",
            step_memory_curation,
            (
                "promoted_to_episodic",
                "promoted_to_semantic",
                "promoted_to_procedural",
                "expired_working",
                "memories_promoted",
                "promoted",
                "promotions",
                "curated",
            ),
        ),
        Step(
            "outcome_reconciliation",
            step_outcome_reconciliation,
            ("failure_rows_inserted", "goal_outcomes_backfilled"),
        ),
        # Right after outcome_reconciliation so freshly inserted transcript failure
        # rows feed causal failure->recovery chain discovery on the same night.
        Step("causal_discovery", step_causal_discovery, ("links_created", "causal_links_created")),
        Step(
            "goal_outcome_closure",
            step_goal_outcome_closure,
            ("outcomes_recorded", "action_rows_backfilled", "strategies_adjusted"),
        ),
        # Right after outcome_reconciliation + goal_outcome_closure so freshly backfilled
        # failures and goal outcomes feed strategy distillation.
        Step(
            "rlm_strategy_distillation",
            step_rlm_distillation,
            ("strategies_persisted",),
        ),
        # Before graph enrichment, so a re-stated lesson is not judged as a subject.
        Step("lesson_dedup", step_lesson_dedup, ("absorbed", "checked")),
        # One model call per subject on a LAN ollama, up to 80 subjects: the
        # 2026-11-12 dry run did not finish 21 subjects in 600 s.
        Step("graph_enrichment", step_graph_enrichment, ("relations_created",), min_timeout=2700.0),
        Step("forgetting", step_forgetting, ("archived",)),
        # After forgetting so newly archived/superseded entities surface immediately.
        Step("living_page_retractions", step_living_page_retractions, (), informational=True),
        Step("living_page_refresh", step_living_page_refresh, ("pages_updated", "ops_applied")),
        Step("dream_digest", step_dream_digest, ("digest_written",)),
        Step("consolidation_stats", step_consolidation_stats, (), informational=True),
    ]


# --- classification -----------------------------------------------------------


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def _produced(res: dict[str, Any], keys: tuple[str, ...]) -> bool:
    for k in keys:
        if _num(res.get(k)) > 0:
            return True
    return False


def classify(step: Step, res: dict[str, Any], dry_run: bool) -> tuple[str, str]:
    if res.get("skipped"):
        return "skipped", str(res["skipped"])
    if res.get("error"):
        return "failed", str(res["error"])[:300]
    subjects, jf = _num(res.get("subjects")), _num(res.get("judge_failures"))
    # First live run 2026-11-12: 14 of 15 judge calls were refused and the step
    # still read "ok" on the 2 relations the one success produced.
    if jf and jf * 2 > subjects:
        made = ", ".join(f"{k}={int(_num(res.get(k)))}" for k in step.produced_keys)
        return "failed", f"judge failed for {int(jf)} of {int(subjects)} subjects ({made})"
    if step.informational:
        return "ok", "informational"
    if dry_run:
        # Candidate counts, not writes: report what a real run would act on.
        # Some steps report what they would write under their normal keys
        # (outcome_reconciliation: failure_rows_inserted) and have no
        # `candidates` field; count those too.
        cand = _num(res.get("candidates"))
        would = [f"{k}={res.get(k)}" for k in step.produced_keys if _num(res.get(k)) > 0]
        detail = f"dry run, candidates={int(cand)}" + (", would produce " + ", ".join(would) if would else "")
        return ("ok" if cand > 0 or would else "empty"), detail
    if _produced(res, step.produced_keys):
        return "ok", "produced " + ", ".join(f"{k}={res.get(k)}" for k in step.produced_keys if _num(res.get(k)) > 0)
    return "empty", "ran, produced nothing (" + ", ".join(step.produced_keys) + " all 0/absent)"


def _run_with_timeout(fn: Callable[[], Any], timeout: float) -> tuple[str, Any]:
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - reported as a failed step
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return "timeout", None
    if "error" in box:
        return "error", box["error"]
    return "value", box["value"]


def run_step(step: Step, cfg: Config) -> dict[str, Any]:
    started = time.monotonic()
    limit = max(cfg.step_timeout, step.min_timeout or 0.0)
    kind, val = _run_with_timeout(lambda: step.fn(cfg), limit)
    out: dict[str, Any] = {"step": step.name}
    if kind == "timeout":
        out.update(status="timeout", detail=f"exceeded {limit}s")
    elif kind == "error":
        out.update(status="failed", detail=f"{type(val).__name__}: {str(val)[:300]}")
    else:
        res = val if isinstance(val, dict) else {"error": f"step returned {type(val).__name__}, not a dict"}
        status, detail = classify(step, res, cfg.dry_run)
        out.update(status=status, detail=detail, result=res)
    out["seconds"] = round(time.monotonic() - started, 2)
    return out


# --- history, lock, driver -----------------------------------------------------


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_json_private(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    import tempfile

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


def update_history(state_dir: Path, results: list[dict[str, Any]], now: str) -> None:
    path = state_dir / "lifecycle_history.json"
    hist = _load_json(path)
    for r in results:
        if r["status"] in ("skipped", "timeout", "failed"):
            continue
        h = hist.setdefault(r["step"], {"runs": 0, "ok_runs": 0, "empty_runs": 0, "last_produced_at": None})
        h["runs"] += 1
        if r["status"] == "ok":
            h["ok_runs"] += 1
            h["last_produced_at"] = now
        elif r["status"] == "empty":
            h["empty_runs"] += 1
        r["never_produced"] = h["last_produced_at"] is None and h["empty_runs"] > 0
    _write_json_private(path, hist, mode=0o600)


def run(cfg: Config, steps: list[Step] | None = None) -> tuple[dict[str, Any], int]:
    halt_path = cfg.halt_file
    if halt_path is not None and halt_path.expanduser().exists():
        return {
            "status": "halted",
            "detail": f"fleet HALT file present at {halt_path}",
            "exit_code": 0,
        }, 0
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = open(cfg.state_dir / "lifecycle.lock", "w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_fh.close()
        return {"status": "locked", "detail": "another lifecycle run holds the lock"}, EXIT_LOCKED
    try:
        steps = steps if steps is not None else default_steps()
        if cfg.only:
            steps = [s for s in steps if s.name in cfg.only]
        started = datetime.now(timezone.utc).isoformat()
        results = [run_step(s, cfg) for s in steps]
        finished = datetime.now(timezone.utc).isoformat()
        if not cfg.dry_run:
            update_history(cfg.state_dir, results, finished)
        counts: dict[str, int] = {}
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        bad = counts.get("failed", 0) + counts.get("timeout", 0)
        empty = counts.get("empty", 0)
        summary = {
            "started": started,
            "finished": finished,
            "dry_run": cfg.dry_run,
            "counts": counts,
            "produced_nothing": [r["step"] for r in results if r["status"] == "empty"],
            "failed": [r["step"] for r in results if r["status"] in ("failed", "timeout")],
            "steps": results,
        }
        code = 1 if bad or (cfg.fail_on_empty and empty) else 0
        summary["exit_code"] = code
        _write_json_private(cfg.state_dir / "lifecycle_last.json", summary, mode=0o600)
        return summary, code
    finally:
        fcntl.flock(lock_fh, fcntl.LOCK_UN)
        lock_fh.close()


def main(argv: list[str] | None = None) -> int:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Run memory lifecycle steps (no Inngest).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fail-on-empty", action="store_true")
    ap.add_argument("--only", action="append", default=[], help="run only this step (repeatable)")
    ap.add_argument("--step-timeout", type=float, default=600.0)
    ap.add_argument("--state-dir", default=env("EM_STATE_DIR", str(DEFAULT_STATE)))
    ap.add_argument("--db", default=env("EM_LIFECYCLE_DB", str(_live_db())))
    ap.add_argument("--mcp-url", default=env("EM_LIFECYCLE_MCP_URL") or env("EM_CANARY_MCP_URL", "http://127.0.0.1:9106/mcp"))
    ap.add_argument("--workflows-dir", default=env("EM_WORKFLOWS_DIR", str(DEFAULT_WORKFLOWS)))
    ap.add_argument("--agentic-root", default=env("EM_AGENTIC_ROOT", str(DEFAULT_AGENTIC)))
    ap.add_argument("--qdrant-url", default=env("EM_CANARY_QDRANT_URL"))
    ap.add_argument("--qdrant-collection", default=env("MEMORY_QDRANT_COLLECTION"))
    ap.add_argument("--enrich-cap", type=int, default=20, help="graph enrichment subjects per run")
    ap.add_argument("--ollama-url", default=env("MEMORY_OLLAMA_URL"), help="one graph-judge host; overrides --judge-hosts")
    ap.add_argument(
        "--judge-hosts",
        default=env("EM_JUDGE_HOSTS", JUDGE_HOSTS_DEFAULT),
        help="graph-judge ollama hosts in preference order, comma separated",
    )
    ap.add_argument("--judge-model", default=env("GRAPH_ENRICH_MODEL", JUDGE_MODEL_DEFAULT))
    ap.add_argument("--rlm-days", type=int, default=30, help="action_outcomes lookback window for RLM distillation")
    ap.add_argument("--rlm-max-subcalls", type=int, default=8, help="max depth=1 RLM subcalls per nightly run")
    ap.add_argument("--rlm-ollama-url", default=env("EM_DISTILL_OLLAMA_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--rlm-model", default=env("EM_DISTILL_MODEL", "gemma4:e4b-it-q8_0"))
    ap.add_argument("--halt-file", default=env("PHOENIX_FLEET_HALT_FILE", str(DEFAULT_HALT_FILE)))
    a = ap.parse_args(argv)
    resolved_db = Path(a.db).expanduser().resolve()
    resolved_state = Path(a.state_dir).expanduser().resolve()
    if resolved_db != _live_db().resolve() and resolved_state == DEFAULT_STATE.resolve():
        ap.error("--db points to a non-live store; pass --state-dir so copy runs cannot touch live lifecycle state")
    cfg = Config(
        state_dir=Path(a.state_dir).expanduser(),
        db_path=Path(a.db).expanduser(),
        mcp_url=a.mcp_url,
        workflows_dir=Path(a.workflows_dir),
        agentic_root=Path(a.agentic_root),
        qdrant_url=a.qdrant_url,
        qdrant_collection=a.qdrant_collection,
        enrich_cap=a.enrich_cap,
        ollama_url=a.ollama_url,
        judge_hosts=tuple(
            h.strip() for h in (a.ollama_url or a.judge_hosts).split(",") if h.strip()
        ),
        judge_model=a.judge_model,
        rlm_days=a.rlm_days,
        rlm_max_subcalls=a.rlm_max_subcalls,
        rlm_ollama_url=a.rlm_ollama_url,
        rlm_model=a.rlm_model,
        halt_file=Path(a.halt_file).expanduser() if a.halt_file else None,
        step_timeout=a.step_timeout,
        dry_run=a.dry_run,
        fail_on_empty=a.fail_on_empty,
        only=a.only,
    )
    summary, code = run(cfg)
    print(json.dumps(summary, indent=2))
    sys.stdout.flush()
    if summary.get("failed") and any(r["status"] == "timeout" for r in summary.get("steps", [])):
        os._exit(code)  # an abandoned worker thread must not keep the process alive
    return code


if __name__ == "__main__":
    sys.exit(main())
