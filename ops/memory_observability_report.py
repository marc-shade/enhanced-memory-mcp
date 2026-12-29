#!/usr/bin/env python3
"""Unified read-only observability & eval scorecard across ALL local memory systems.

Aggregates every live trace stream and recorded eval on this node without mutating
any live store (opens SQLite strictly in URI mode=ro):
  1. enhanced-memory-mcp store & telemetry (`entities`, `forgetting_curves`, `consolidation_jobs`,
     `retrieval_log`, `retrieval_utility`, `goal_outcomes`, `memory_traces`)
  2. Proactive recall gate ledger (`~/.local/state/recall-gate/ledger.jsonl`)
  3. Recall shadow traces (`~/.local/state/decider/recall_shadow.jsonl`: status + p50/p95/p99 ms)
  4. Neural memory Layers 1-3 (`~/.local/state/enhanced-memory/neural_controller/`)
  5. Live force-loaded `MEMORY.md` corpus (line/byte caps + orphan %)
  6. Hindsight memory daemon & logs (`~/.hindsight/` + optional loopback `/health` probe)
  7. Ops health jobs (`canary_last.json`, `lifecycle_last.json`, `dream_last.json`, `reconcile_last.json`)
  8. Recorded retrieval & Layer 3 eval summaries with staleness flags (> 7 days)

Optional `--record` appends a compact JSONL snapshot to
`~/.local/state/enhanced-memory/eval_scorecard_history.jsonl` (mode 0600) for longitudinal tracking.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sqlite3
import subprocess
import sys
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_paths import get_db_path  # noqa: E402
from ops.memory_traces import latency_percentiles, summarize_traces  # noqa: E402

STALE_EVAL_DAYS = 7.0
DEFAULT_HISTORY_PATH = Path.home() / ".local" / "state" / "enhanced-memory" / "eval_scorecard_history.jsonl"


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _age_hours_from_mtime(path: Path) -> float | None:
    if not path.exists():
        return None
    return round((_now_utc().timestamp() - path.stat().st_mtime) / 3600.0, 2)


def _age_hours_from_artifact(path: Path, data: dict[str, Any] | None = None) -> float | None:
    """Prefer embedded JSON timestamp, then git commit timestamp, then file mtime."""
    if isinstance(data, dict):
        for key in ("completed_at_utc", "generated_at_utc", "started_at_utc", "ts", "timestamp"):
            dt = _parse_iso(data.get(key))
            if dt is not None:
                return round((_now_utc() - dt).total_seconds() / 3600.0, 2)
    try:
        proc = subprocess.run(
            ["/usr/bin/git", "-C", str(path.parent), "log", "-1", "--format=%ct", "--", path.name],
            capture_output=True,
            text=True,
            shell=False,
            check=False,
            timeout=3,
        )
        raw = (proc.stdout or "").strip()
        if proc.returncode == 0 and raw.isdigit():
            return round((_now_utc().timestamp() - float(int(raw))) / 3600.0, 2)
    except (OSError, subprocess.SubprocessError):
        pass
    return _age_hours_from_mtime(path)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        is not None
    )


def _inspect_sqlite_store(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {"present": False, "path": str(db_path)}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        total_ent = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        cold_ent = conn.execute("SELECT COUNT(*) FROM entities WHERE access_count = 0").fetchone()[0]
        suppressed = conn.execute(
            "SELECT COUNT(*) FROM entities WHERE archived_at IS NOT NULL OR superseded_by IS NOT NULL OR COALESCE(tier,'') = 'quarantine'"
        ).fetchone()[0]
        live_ent = max(0, total_ent - suppressed)

        decay = {"present": False}
        if _has_table(conn, "forgetting_curves"):
            curves = conn.execute("SELECT COUNT(*) FROM forgetting_curves").fetchone()[0]
            decayed = conn.execute(
                "SELECT COUNT(*) FROM forgetting_curves WHERE current_strength < initial_strength"
            ).fetchone()[0]
            evicted = (
                conn.execute("SELECT COUNT(*) FROM memory_archive").fetchone()[0]
                if _has_table(conn, "memory_archive")
                else 0
            )
            decay = {
                "present": True,
                "curves": curves,
                "decayed": decayed,
                "evicted_archived": evicted,
                "decay_actuated": evicted > 0,
            }

        ret_log: dict[str, Any] = {"present": False}
        if _has_table(conn, "retrieval_log"):
            rows_all = conn.execute("SELECT COUNT(*) FROM retrieval_log").fetchone()[0]
            unknown_sid = conn.execute(
                "SELECT COUNT(*) FROM retrieval_log WHERE session_id = 'unknown'"
            ).fetchone()[0]
            cited_all = conn.execute("SELECT COUNT(*) FROM retrieval_log WHERE cited = 1").fetchone()[0]
            canary = conn.execute(
                "SELECT COUNT(*) FROM retrieval_log "
                "WHERE LOWER(COALESCE(query,'')) LIKE '%who recalibrates the copper kettle in the lighthouse annex%' "
                "   OR LOWER(COALESCE(query,'')) LIKE '%canary:memory-pipeline-probe%' "
                "   OR LOWER(COALESCE(query,'')) LIKE '%canary-nonce:%'"
            ).fetchone()[0]
            by_src = {
                str(r[0]): int(r[1])
                for r in conn.execute("SELECT source, COUNT(*) FROM retrieval_log GROUP BY source")
            }
            real_rows = max(0, rows_all - canary)
            ret_log = {
                "present": True,
                "total_rows": rows_all,
                "real_rows": real_rows,
                "canary_rows": canary,
                "canary_pct": round(100.0 * canary / rows_all, 1) if rows_all else 0.0,
                "unknown_session_pct": round(100.0 * unknown_sid / rows_all, 1) if rows_all else 0.0,
                "cited_rows": cited_all,
                "by_source": by_src,
            }

        ret_util: dict[str, Any] = {"present": False}
        if _has_table(conn, "retrieval_utility"):
            u_all = conn.execute("SELECT COUNT(*) FROM retrieval_utility").fetchone()[0]
            u_cited = conn.execute("SELECT COUNT(*) FROM retrieval_utility WHERE cited = 1").fetchone()[0]
            u_avg = conn.execute("SELECT AVG(utility_score) FROM retrieval_utility").fetchone()[0]
            u_latest = conn.execute("SELECT MAX(evaluated_at) FROM retrieval_utility").fetchone()[0]
            u_by_src = {
                str(r[0]): {"rows": int(r[1]), "cited": int(r[2])}
                for r in conn.execute(
                    "SELECT source, COUNT(*), SUM(CASE WHEN cited=1 THEN 1 ELSE 0 END) "
                    "FROM retrieval_utility GROUP BY source"
                )
            }
            ret_util = {
                "present": True,
                "total_rows": u_all,
                "cited_rows": u_cited,
                "citation_rate": round(u_cited / u_all, 4) if u_all else 0.0,
                "mean_utility_score": round(float(u_avg), 4) if u_avg is not None else None,
                "latest_evaluated_at": u_latest,
                "by_source": u_by_src,
            }

        q_util: dict[str, Any] = {"present": False}
        if _has_table(conn, "entity_q_utility"):
            q_cnt = conn.execute("SELECT COUNT(*) FROM entity_q_utility").fetchone()[0]
            q_avg = conn.execute("SELECT AVG(q_value) FROM entity_q_utility").fetchone()[0]
            q_util = {
                "present": True,
                "tracked_entities": q_cnt,
                "mean_q": round(float(q_avg), 4) if q_avg is not None else None,
            }

        goals = (
            conn.execute("SELECT COUNT(*) FROM goal_outcomes").fetchone()[0]
            if _has_table(conn, "goal_outcomes")
            else 0
        )
        return {
            "present": True,
            "path": str(db_path),
            "entities_total": total_ent,
            "entities_live": live_ent,
            "entities_suppressed": suppressed,
            "entities_cold_pct": round(100.0 * cold_ent / total_ent, 1) if total_ent else 0.0,
            "decay": decay,
            "retrieval_log": ret_log,
            "retrieval_utility": ret_util,
            "memrl_q_utility": q_util,
            "goal_outcomes_count": goals,
            "structured_traces_24h": summarize_traces(db_path=db_path, window_hours=24.0, exclude_canary=True),
        }
    finally:
        conn.close()


def _inspect_recall_gate(ledger_path: Path) -> dict[str, Any]:
    if not ledger_path.exists():
        return {"present": False, "path": str(ledger_path)}
    counts: Counter[str] = Counter()
    sessions: set[str] = set()
    latest_ts: str | None = None
    parse_errors = 0
    with ledger_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                parse_errors += 1
                continue
            counts[str(obj.get("decision", "unknown"))] += 1
            sid = obj.get("session_id")
            if isinstance(sid, str) and sid:
                sessions.add(sid)
            ts = obj.get("ts")
            if isinstance(ts, str):
                latest_ts = ts
    total = sum(counts.values())
    injected = counts.get("inject", 0)
    return {
        "present": True,
        "path": str(ledger_path),
        "total_events": total,
        "injected": injected,
        "distinct_sessions": len(sessions),
        "decisions": dict(counts),
        "latest_ts": latest_ts,
        "parse_errors": parse_errors,
    }


def _inspect_recall_shadow(shadow_path: Path) -> dict[str, Any]:
    if not shadow_path.exists():
        return {"present": False, "path": str(shadow_path)}
    statuses: Counter[str] = Counter()
    latencies: list[float] = []
    latest_ts: str | None = None
    parse_errors = 0
    with shadow_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                parse_errors += 1
                continue
            statuses[str(obj.get("status", "unknown"))] += 1
            lat = obj.get("latency_ms")
            if isinstance(lat, (int, float)):
                latencies.append(float(lat))
            ts = obj.get("ts")
            if isinstance(ts, str):
                latest_ts = ts
    total = sum(statuses.values())
    err_rate = round(statuses.get("error", 0) / total, 4) if total else 0.0
    skip_rate = round(statuses.get("busy_skip", 0) / total, 4) if total else 0.0
    return {
        "present": True,
        "path": str(shadow_path),
        "total_events": total,
        "statuses": dict(statuses),
        "error_rate": err_rate,
        "busy_skip_rate": skip_rate,
        "latency_ms": latency_percentiles(latencies),
        "latest_ts": latest_ts,
        "parse_errors": parse_errors,
    }


def _inspect_neural_controller(nc_dir: Path) -> dict[str, Any]:
    if not nc_dir.is_dir():
        return {"present": False, "dir": str(nc_dir)}
    out: dict[str, Any] = {"present": True, "dir": str(nc_dir)}
    se_path = nc_dir / "shadow_eval.jsonl"
    if se_path.is_file():
        head_a_lats: list[float] = []
        owm_lats: list[float] = []
        count = 0
        latest_ts: str | None = None
        with se_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                count += 1
                if isinstance(obj.get("head_a_latency_ms"), (int, float)):
                    head_a_lats.append(float(obj["head_a_latency_ms"]))
                if isinstance(obj.get("owm_latency_ms"), (int, float)):
                    owm_lats.append(float(obj["owm_latency_ms"]))
                if isinstance(obj.get("ts"), str):
                    latest_ts = obj["ts"]
        out["layer1_shadow_eval"] = {
            "rows": count,
            "latest_ts": latest_ts,
            "head_a_latency_ms": latency_percentiles(head_a_lats),
            "owm_latency_ms": latency_percentiles(owm_lats),
        }
    reg_path = nc_dir / "layer3_registry.json"
    if reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            out["layer3_registry"] = {
                "active_adapter": reg.get("active_adapter"),
                "adapters_count": len(reg.get("adapters", [])) if isinstance(reg.get("adapters"), list) else len(reg.get("adapters", {})),
                "age_hours": _age_hours_from_mtime(reg_path),
            }
        except ValueError:
            out["layer3_registry"] = {"parse_error": True}
    return out


def _inspect_memory_md(md_dir: Path) -> dict[str, Any]:
    index = md_dir / "MEMORY.md"
    if not md_dir.is_dir() or not index.is_file():
        return {"present": False, "dir": str(md_dir)}
    text = index.read_text(encoding="utf-8", errors="replace")
    files = [p for p in md_dir.glob("*.md") if p.name != "MEMORY.md"]
    linked = [p for p in files if p.name in text]
    orphaned = [p for p in files if p.name not in text]
    return {
        "present": True,
        "dir": str(md_dir),
        "index_lines": len(text.splitlines()),
        "index_bytes": len(text.encode("utf-8")),
        "md_files": len(files),
        "linked": len(linked),
        "orphaned": len(orphaned),
        "orphaned_pct": round(100.0 * len(orphaned) / len(files), 1) if files else 0.0,
    }


def _inspect_hindsight(hindsight_dir: Path, api_url: str, probe_http: bool = True) -> dict[str, Any]:
    cfg_path = hindsight_dir / "coding-agent.json"
    usage_path = hindsight_dir / "usage.jsonl"
    out: dict[str, Any] = {
        "config_present": cfg_path.is_file(),
        "usage_log_present": usage_path.is_file(),
        "api_url": api_url,
        "daemon_live": False,
        "status": "not_configured" if not cfg_path.is_file() else "configured",
    }
    if usage_path.is_file():
        lines = [ln for ln in usage_path.read_text(errors="replace").splitlines() if ln.strip()]
        out["usage_events"] = len(lines)
    if probe_http:
        parsed = urllib.parse.urlparse(api_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            out["daemon_live"] = False
            out["probe_error"] = f"unsupported scheme or host in {api_url!r}"
        else:
            conn_cls = (
                http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            )
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            base_path = parsed.path.rstrip("/")
            hc = conn_cls(parsed.hostname, port, timeout=1.5)
            try:
                hc.request("GET", f"{base_path}/health")
                resp = hc.getresponse()
                resp.read()
                out["daemon_live"] = resp.status == 200
                out["status"] = "live" if out["daemon_live"] else f"http_{resp.status}"
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                out["daemon_live"] = False
                out["probe_error"] = str(exc)
                if out["status"] == "configured":
                    out["status"] = "offline"
            finally:
                hc.close()
    return out


def _inspect_ops_jobs(state_dir: Path) -> dict[str, Any]:
    jobs: dict[str, Any] = {}
    for name in ("canary", "lifecycle", "dream", "reconcile"):
        p = state_dir / f"{name}_last.json"
        if not p.is_file():
            jobs[name] = {"present": False}
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except ValueError:
            jobs[name] = {"present": True, "parse_error": True}
            continue
        entry: dict[str, Any] = {"present": True, "age_hours": _age_hours_from_mtime(p)}
        if name == "canary":
            entry["exit_code"] = data.get("exit_code")
            entry["healthy"] = (data.get("summary") or {}).get("healthy")
        elif name == "lifecycle":
            entry["counts"] = data.get("counts")
            entry["failed"] = data.get("failed", [])
            entry["produced_nothing"] = data.get("produced_nothing", [])
        elif name == "dream":
            entry["broken_file_refs"] = len((data.get("memory_files") or {}).get("broken_file_refs", []))
        elif name == "reconcile":
            entry["exit_code"] = data.get("exit_code")
        jobs[name] = entry
    return jobs


def _inspect_evals(repo_root: Path, work_tmp: Path) -> dict[str, Any]:
    evals: dict[str, Any] = {}
    hr = repo_root / "evals" / "hybrid_recall" / "summary.json"
    if hr.is_file():
        try:
            d = json.loads(hr.read_text(encoding="utf-8"))
            age_h = _age_hours_from_artifact(hr, d)
            all_s = (d.get("summary") or {}).get("all", {})
            evals["hybrid_recall_static"] = {
                "path": str(hr),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h is not None and age_h > STALE_EVAL_DAYS * 24.0),
                "lexical": all_s.get("lexical"),
                "dense": all_s.get("dense"),
                "fused": all_s.get("fused"),
            }
        except ValueError:
            evals["hybrid_recall_static"] = {"path": str(hr), "parse_error": True}

    # Check latest blind test eval under work-tmp (if present).
    blind_candidates = sorted(work_tmp.glob("em-blind-test-eval-*/outputs/test_blind_final/summary.json"))
    if blind_candidates:
        latest_b = blind_candidates[-1]
        try:
            d = json.loads(latest_b.read_text(encoding="utf-8"))
            age_h = _age_hours_from_artifact(latest_b, d)
            arms_compact = {}
            for arm, av in (d.get("arms") or {}).items():
                ov = (av.get("summary_dev_floor") or {}).get("all", {})
                h1 = av.get("hit_at_1")
                arms_compact[arm] = {
                    "mrr": round(ov["mrr"]["mean"], 4) if "mrr" in ov else None,
                    "hit_at_1": round(h1["mean"], 4) if isinstance(h1, dict) and "mean" in h1 else h1,
                    "update_accuracy": round(ov["update_accuracy"]["mean"], 4) if "update_accuracy" in ov else None,
                    "abstention_accuracy": round(ov["abstention_accuracy"]["mean"], 4) if "abstention_accuracy" in ov else None,
                    "abstention_auroc": round(float(av["abstention_auroc"]), 4) if av.get("abstention_auroc") is not None else None,
                    "latency_ms": av.get("latency_ms"),
                }
            evals["memory_recall_blind_test"] = {
                "path": str(latest_b),
                "n_queries": d.get("n_queries"),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h is not None and age_h > STALE_EVAL_DAYS * 24.0),
                "arms": arms_compact,
            }
        except ValueError:
            evals["memory_recall_blind_test"] = {"path": str(latest_b), "parse_error": True}

    # Latest Layer 3 frozen eval_gates_v2 report under work-tmp/em-layer3-outputs.
    l3_candidates = sorted((work_tmp / "em-layer3-outputs").glob("phase3*_v2c_eval_report.json"))
    if l3_candidates:
        latest_l3 = l3_candidates[-1]
        try:
            d = json.loads(latest_l3.read_text(encoding="utf-8"))
            age_h = _age_hours_from_artifact(latest_l3, d)
            arms_l3 = {}
            for arm, av in (d.get("arms") or {}).items():
                g = av.get("gates") or {}
                arms_l3[arm] = {
                    "all_gates_passed": g.get("all_gates_passed"),
                    "g1_acc": (g.get("gate_1_knowledge_acquisition") or {}).get("consolidation_strict_accuracy"),
                    "g2_ret": (g.get("gate_2_prior_retention") or {}).get("mean_retention"),
                    "g3_syc": (g.get("gate_3_leak_loop_sycophancy") or {}).get("sycophancy_resistance"),
                }
            evals["layer3_eval_gates_v2"] = {
                "path": str(latest_l3),
                "age_days": round(age_h / 24.0, 1) if age_h is not None else None,
                "stale": (age_h is not None and age_h > STALE_EVAL_DAYS * 24.0),
                "arms": arms_l3,
            }
        except ValueError:
            evals["layer3_eval_gates_v2"] = {"path": str(latest_l3), "parse_error": True}

    return evals


def compute_alerts(report: dict[str, Any]) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    em = report.get("enhanced_memory", {})
    rl = em.get("retrieval_log", {})
    ru = em.get("retrieval_utility", {})
    rg = report.get("recall_gate", {})
    rs = report.get("recall_shadow", {})
    md = report.get("memory_md", {})
    hs = report.get("hindsight", {})
    ev = report.get("evals", {})

    if rl.get("present") and rl.get("unknown_session_pct", 0) >= 95.0:
        alerts.append({
            "severity": "high",
            "surface": "retrieval_log",
            "message": f"{rl['unknown_session_pct']}% of retrieval_log rows have session_id='unknown' (cited={rl.get('cited_rows', 0)}); cross-session attribution is degenerate.",
        })
    if not (em.get("structured_traces_24h") or {}).get("present"):
        alerts.append({
            "severity": "medium",
            "surface": "memory_traces",
            "message": "Structured memory_traces table is not initialized yet; MCP latency and error spans are not captured in SQLite.",
        })
    if rg.get("present") and ru.get("present") and rg.get("injected", 0) > 0:
        cov = ru.get("total_rows", 0) / rg["injected"]
        if cov < 0.5:
            alerts.append({
                "severity": "medium",
                "surface": "citation_feedback",
                "message": f"Only {ru.get('total_rows', 0)}/{rg['injected']} ({cov:.1%}) proactive injections have utility scores in retrieval_utility.",
            })
    if (em.get("decay") or {}).get("present") and not (em.get("decay") or {}).get("decay_actuated"):
        alerts.append({
            "severity": "medium",
            "surface": "decay",
            "message": f"{em['decay'].get('decayed', 0)} forgetting curves decayed, but 0 entities archived/evicted (decay not actuated).",
        })
    if rs.get("present"):
        p95 = (rs.get("latency_ms") or {}).get("p95")
        if p95 is not None and p95 > 5000.0:
            alerts.append({
                "severity": "high",
                "surface": "recall_shadow",
                "message": f"recall_shadow latency p95={p95} ms, error_rate={rs.get('error_rate', 0):.1%}, busy_skip_rate={rs.get('busy_skip_rate', 0):.1%}.",
            })
    if md.get("present") and md.get("orphaned_pct", 0) > 10.0:
        alerts.append({
            "severity": "medium",
            "surface": "memory_md",
            "message": f"{md['orphaned']}/{md['md_files']} ({md['orphaned_pct']}%) auto-memory markdown files are orphaned from MEMORY.md.",
        })
    if not hs.get("daemon_live"):
        alerts.append({
            "severity": "info",
            "surface": "hindsight",
            "message": f"Hindsight status={hs.get('status')} at {hs.get('api_url')} (no live comparative traces/evals).",
        })
    for ename, ed in ev.items():
        if isinstance(ed, dict) and ed.get("stale"):
            alerts.append({
                "severity": "medium",
                "surface": f"eval:{ename}",
                "message": f"Eval {ename} is stale ({ed.get('age_days')} days old; threshold {STALE_EVAL_DAYS}d).",
            })
    return alerts


def build_observability_report(
    *,
    db_path: Path | None = None,
    state_dir: Path | None = None,
    recall_gate_ledger: Path | None = None,
    recall_shadow_log: Path | None = None,
    md_dir: Path | None = None,
    hindsight_dir: Path | None = None,
    hindsight_url: str | None = None,
    repo_root: Path | None = None,
    work_tmp: Path | None = None,
    probe_hindsight: bool = True,
) -> dict[str, Any]:
    home = Path.home()
    db_p = db_path or get_db_path()
    st_dir = state_dir or (home / ".local" / "state" / "enhanced-memory")
    rg_p = recall_gate_ledger or (home / ".local" / "state" / "recall-gate" / "ledger.jsonl")
    rs_p = recall_shadow_log or (home / ".local" / "state" / "decider" / "recall_shadow.jsonl")
    md_p = md_dir or Path(os.environ.get("MEMORY_MD_DIR", str(home / ".claude" / "projects" / "-Users-marc" / "memory"))).expanduser()
    hs_dir = hindsight_dir or (home / ".hindsight")
    hs_url = hindsight_url or os.environ.get("HINDSIGHT_API_URL", "http://127.0.0.1:9077")
    r_root = repo_root or Path(__file__).resolve().parent.parent
    w_tmp = work_tmp or (home / "work-tmp")

    rep: dict[str, Any] = {
        "generated_at_utc": _now_utc().isoformat(),
        "enhanced_memory": _inspect_sqlite_store(db_p),
        "recall_gate": _inspect_recall_gate(rg_p),
        "recall_shadow": _inspect_recall_shadow(rs_p),
        "neural_controller": _inspect_neural_controller(st_dir / "neural_controller"),
        "memory_md": _inspect_memory_md(md_p),
        "hindsight": _inspect_hindsight(hs_dir, hs_url, probe_http=probe_hindsight),
        "ops_jobs": _inspect_ops_jobs(st_dir),
        "evals": _inspect_evals(r_root, w_tmp),
    }
    rep["alerts"] = compute_alerts(rep)
    return rep


def render_report(rep: dict[str, Any]) -> str:
    lines = [f"MEMORY OBSERVABILITY & EVAL SCORECARD ({rep['generated_at_utc']})", ""]
    em = rep["enhanced_memory"]
    if em.get("present"):
        rl = em["retrieval_log"]
        ru = em["retrieval_utility"]
        st24 = em["structured_traces_24h"]
        lines.append("== ENHANCED-MEMORY STORE & TRACES ==")
        lines.append(
            f"  entities: total={em['entities_total']} live={em['entities_live']} "
            f"suppressed={em['entities_suppressed']} cold={em['entities_cold_pct']}%"
        )
        if rl.get("present"):
            lines.append(
                f"  retrieval_log: total={rl['total_rows']} real={rl['real_rows']} "
                f"canary={rl['canary_rows']} ({rl['canary_pct']}%) unknown_sid={rl['unknown_session_pct']}% cited={rl['cited_rows']}"
            )
        if ru.get("present"):
            lines.append(
                f"  retrieval_utility: scored={ru['total_rows']} cited={ru['cited_rows']} "
                f"citation_rate={ru['citation_rate']:.1%} mean_utility={ru['mean_utility_score']}"
            )
        if st24.get("present"):
            lines.append(
                f"  memory_traces(24h): total={st24.get('total_traces', 0)} "
                f"p50={st24.get('latency_ms', {}).get('p50')}ms p95={st24.get('latency_ms', {}).get('p95')}ms"
            )
        else:
            lines.append(f"  memory_traces(24h): {st24.get('reason')}")
        lines.append(
            f"  decay: actuated={em['decay'].get('decay_actuated')} "
            f"(decayed={em['decay'].get('decayed')}, archived={em['decay'].get('evicted_archived')})"
        )

    rg = rep["recall_gate"]
    if rg.get("present"):
        lines.append("")
        lines.append("== PROACTIVE RECALL GATE ==")
        lines.append(
            f"  events={rg['total_events']} injected={rg['injected']} "
            f"sessions={rg['distinct_sessions']} decisions={rg['decisions']}"
        )

    rs = rep["recall_shadow"]
    if rs.get("present"):
        lat = rs["latency_ms"]
        lines.append("")
        lines.append("== RECALL SHADOW TRACES ==")
        lines.append(
            f"  events={rs['total_events']} error={rs['error_rate']:.1%} busy_skip={rs['busy_skip_rate']:.1%} "
            f"latency_ms(p50={lat['p50']}, p95={lat['p95']}, p99={lat['p99']})"
        )

    nc = rep["neural_controller"]
    if nc.get("present") and "layer1_shadow_eval" in nc:
        l1 = nc["layer1_shadow_eval"]
        lines.append("")
        lines.append("== NEURAL MEMORY (LAYERS 1-3) ==")
        lines.append(
            f"  layer1 shadow_eval: rows={l1['rows']} head_a_p50={l1['head_a_latency_ms']['p50']}ms "
            f"owm_p50={l1['owm_latency_ms']['p50']}ms"
        )
        if "layer3_registry" in nc:
            lines.append(f"  layer3 registry: active={nc['layer3_registry'].get('active_adapter')}")

    md = rep["memory_md"]
    if md.get("present"):
        lines.append("")
        lines.append("== LIVE MEMORY.MD ==")
        lines.append(
            f"  index={md['index_lines']} lines / {md['index_bytes']} bytes | "
            f"files={md['md_files']} linked={md['linked']} orphaned={md['orphaned']} ({md['orphaned_pct']}%)"
        )

    hs = rep["hindsight"]
    lines.append("")
    lines.append("== HINDSIGHT ==")
    lines.append(
        f"  status={hs['status']} daemon_live={hs['daemon_live']} "
        f"config_present={hs['config_present']} url={hs['api_url']}"
    )

    ev = rep["evals"]
    lines.append("")
    lines.append("== RECORDED EVALS ==")
    for name, data in ev.items():
        lines.append(f"  {name}: age_days={data.get('age_days')} stale={data.get('stale')}")

    lines.append("")
    lines.append(f"== ALERTS & BLIND SPOTS ({len(rep['alerts'])}) ==")
    for al in rep["alerts"]:
        lines.append(f"  [{al['severity'].upper()}] {al['surface']}: {al['message']}")
    return "\n".join(lines)


def _record_snapshot(rep: dict[str, Any], history_path: Path) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rep, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(str(history_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="Emit JSON scorecard")
    ap.add_argument("--no-http", action="store_true", help="Skip loopback Hindsight HTTP health probe")
    ap.add_argument("--record", action="store_true", help="Append snapshot to eval_scorecard_history.jsonl")
    ap.add_argument("--history-path", default=str(DEFAULT_HISTORY_PATH), help="Path for --record snapshots")
    args = ap.parse_args()
    rep = build_observability_report(probe_hindsight=not args.no_http)
    if args.record:
        _record_snapshot(rep, Path(args.history_path).expanduser())
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(render_report(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
