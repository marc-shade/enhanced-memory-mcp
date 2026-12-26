#!/usr/bin/env python3
"""Live serving bridge for Layer 1 (OWM+CDP Neural Controller) and Layer 2 (RLM Distilled Strategies).

Shared by BOTH:
  1. `enhanced-memory-mcp` (`server.py` / `semantic_vector_tools.py` on 127.0.0.1:9106)
  2. The shared per-prompt recall hook (`~/.claude/hooks/system_router_userprompt.py`)
     executed by Claude Code, Codex, and Antigravity.

Design invariants:
- Pure NumPy (for Layer 1) + pure stdlib read-only SQLite (for Layer 2): Layer 2 strategy lookup
  never depends on NumPy and succeeds even on a minimal Python interpreter.
- Exact train-serve feature parity with `shadow_daemon.py` (`orig_rank`, `incumbent`, 300-char
  snippet, `client` detection, explicit handling of lexical-only MCP hits).
- Strict finiteness validation on both loaded checkpoints and inference scores; non-finite outputs
  preserve incumbent order and report `rerank_active=False, reason="nonfinite_scores"`.
- Full end-to-end `latency_ms` measured from function entry through result assembly, with a
  bounded 0.5s read-only SQLite busy timeout on hot paths.
- Strictly post-gate: NEVER bypasses SQL visibility, scope, origin, quarantine, expiry, or ACL.
- Instant kill switches: `EM_NEURAL_LIVE_RERANK=0`, `EM_NEURAL_HOOK_RERANK=0`,
  `EM_NEURAL_HOOK_STRATEGIES=0`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .rlm_distiller import (
    _STRATEGY_CFGI_RE,
    _toks as _strategy_toks,
    classify_episode_domain,
    retrieve_top1_strategy,
)

try:
    import numpy as np

    from .controller import (
        NeuralMemoryController,
        build_context_vector,
        classify_regime,
        extract_candidate_features,
    )

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    NeuralMemoryController = Any  # type: ignore[misc,assignment]
    HAS_NUMPY = False

    _WORD_RE_STDLIB = re.compile(r"[A-Za-z0-9_]{3,}")
    _CODE_HINTS_STDLIB = (
        "fix", "bug", "error", "traceback", "pytest", "test", "commit", "diff", "refactor",
        "function", "class", "import", "compile", "build", "lint", "patch", "syntax", "file",
    )
    _OPS_HINTS_STDLIB = (
        "restart", "deploy", "launchd", "systemd", "ssh", "port", "daemon", "status",
        "backup", "sync", "canary", "rollback", "kill", "pid", "disk", "vram", "gpu",
    )
    _PLAN_HINTS_STDLIB = (
        "plan", "design", "architecture", "roadmap", "gap", "audit", "evaluate", "compare",
        "strategy", "integrate", "propose", "tradeoff", "benchmark", "research",
    )

    def classify_regime(prompt: str) -> str:  # type: ignore[misc]
        low = (prompt or "").lower()
        words = set(_WORD_RE_STDLIB.findall(low))
        c_score = sum(1 for h in _CODE_HINTS_STDLIB if h in words or h in low)
        o_score = sum(1 for h in _OPS_HINTS_STDLIB if h in words or h in low)
        p_score = sum(1 for h in _PLAN_HINTS_STDLIB if h in words or h in low)
        if p_score >= 2 and p_score >= max(c_score, o_score):
            return "planning"
        if o_score >= 2 and o_score > c_score:
            return "sequential_ops"
        if c_score >= 2:
            return "code_edit"
        if o_score == 1 and c_score == 0:
            return "sequential_ops"
        if c_score == 1:
            return "code_edit"
        return "factual_qa"


DEFAULT_STATE_DIR = Path.home() / ".local" / "state" / "enhanced-memory" / "neural_controller"
DEFAULT_RERANK_ALPHA = 0.25
DEFAULT_MIN_UPDATES = 50
MIN_QUERY_CHARS = 8
SHADOW_TEXT_MAX_CHARS = 300
HOT_SQLITE_TIMEOUT_S = 0.5

_CACHE_LOCK = threading.Lock()
_CONTROLLER_CACHE: dict[str, tuple[tuple[int, int], Any, dict[str, Any]]] = {}


def detect_client(explicit: str | None = None) -> str:
    """Detect active harness client (`claude`, `codex`, `antigravity`, or `unknown`)."""
    if explicit and explicit.strip() and explicit.strip().lower() != "unknown":
        c = explicit.strip().lower()
        if c in ("claude", "codex", "antigravity"):
            return c
    env_c = (os.environ.get("EM_CLIENT") or "").strip().lower()
    if env_c in ("claude", "codex", "antigravity"):
        return env_c
    if os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_CI") or os.environ.get("CODEX_SANDBOX"):
        return "codex"
    if os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or os.environ.get("AGY_SESSION_ID"):
        return "antigravity"
    if os.environ.get("CLAUDECODE") or os.environ.get("CLAUDE_CODE_ENTRYPOINT"):
        return "claude"
    return "unknown"


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "disabled")


def _env_float(name: str, default: float, *, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    return max(lo, min(hi, val))


def _env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def resolve_state_dir(state_dir: Path | str | None = None) -> Path:
    if state_dir is not None:
        return Path(state_dir).expanduser()
    env = os.environ.get("EM_NEURAL_STATE_DIR")
    if env and env.strip():
        return Path(env).expanduser()
    return DEFAULT_STATE_DIR


def _controller_weights_are_finite(ctrl: Any) -> bool:
    """Validate that all loaded controller weights and projectors are finite."""
    if not HAS_NUMPY:
        return False
    arrays = [
        ctrl.cand_cdp.w_in,
        ctrl.cand_cdp.w_ctx,
        ctrl.cand_cdp.norm.gain,
        ctrl.query_cdp.w_in,
        ctrl.query_cdp.w_ctx,
        ctrl.query_cdp.norm.gain,
        ctrl.head_b_utility.w,
        ctrl.head_b_utility.p,
        ctrl.head_c_write.w,
    ]
    for head in ctrl.head_a_routers.values():
        arrays.append(head.w)
    return all(bool(np.all(np.isfinite(a))) for a in arrays)


def load_live_controller(
    state_dir: Path | str | None = None,
) -> tuple[Any | None, dict[str, Any] | None, str]:
    """Load and validate the OWM+CDP controller checkpoint with mtime-based hot reload."""
    if not HAS_NUMPY:
        return None, None, "numpy_unavailable"
    sdir = resolve_state_dir(state_dir)
    ckpt = sdir / "controller_checkpoint.npz"
    if not ckpt.is_file():
        return None, None, "checkpoint_missing"
    try:
        st = ckpt.stat()
        sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError as exc:
        return None, None, f"checkpoint_stat_error:{type(exc).__name__}"

    key = str(ckpt.resolve())
    with _CACHE_LOCK:
        cached = _CONTROLLER_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2], "ok"

    try:
        ctrl, meta = NeuralMemoryController.load_with_meta(sdir)
    except Exception as exc:
        return None, None, f"checkpoint_load_error:{type(exc).__name__}"

    if not _controller_weights_are_finite(ctrl):
        return None, None, "checkpoint_nonfinite"

    with _CACHE_LOCK:
        _CONTROLLER_CACHE[key] = (sig, ctrl, meta)
    return ctrl, meta, "ok"


def clear_controller_cache() -> None:
    """Clear in-process checkpoint cache (useful for tests)."""
    with _CACHE_LOCK:
        _CONTROLLER_CACHE.clear()


def _connect_ro(db_path: Path | str, *, timeout: float = HOT_SQLITE_TIMEOUT_S) -> sqlite3.Connection:
    p = Path(db_path).expanduser().resolve()
    conn = sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True, timeout=timeout)
    conn.execute("PRAGMA busy_timeout = 500")
    return conn


def _fetch_snippets_by_name(db_path: Path | str, names: list[str]) -> dict[str, str]:
    """Fetch first observation snippet (300 chars, matching shadow_daemon) via parameterized SQL."""
    out: dict[str, str] = {}
    uniq = [n for n in dict.fromkeys(names) if n]
    if not uniq:
        return out
    try:
        conn = _connect_ro(db_path)
    except Exception:
        return out
    try:
        for i in range(0, len(uniq), 200):
            chunk = uniq[i : i + 200]
            rows = conn.execute(
                "SELECT e.name, (SELECT o.content FROM observations o WHERE o.entity_id = e.id "
                "ORDER BY o.id LIMIT 1) FROM entities e "
                "WHERE e.name IN (SELECT value FROM json_each(?))",
                (json.dumps(chunk),),
            ).fetchall()
            for name, content in rows:
                if name and isinstance(content, str):
                    out[str(name)] = content[:SHADOW_TEXT_MAX_CHARS]
    except Exception:
        return out
    finally:
        conn.close()
    return out


def build_shadow_aligned_candidate(
    raw: dict[str, Any],
    *,
    fallback_rank: int,
    snippet: str | None = None,
    neutral_cosine: float = 0.50,
) -> dict[str, Any]:
    """Construct a candidate dict whose feature inputs match `shadow_daemon.py` exactly.

    - Preserves original dense rank (`orig_rank` or `dense_rank - 1`) rather than post-filter rank.
    - Sets `incumbent` consistently (`orig_rank < 3` when not explicitly provided).
    - Truncates snippet text to `SHADOW_TEXT_MAX_CHARS` (300 chars).
    - Handles lexical-only MCP hits (`score is None`) using `neutral_cosine` instead of `0.0`
      so missing dense scores are not falsely penalized as near-zero similarity.
    """
    raw_orig = raw.get("orig_rank")
    if raw_orig is None and raw.get("dense_rank") is not None:
        try:
            raw_orig = max(0, int(raw["dense_rank"]) - 1)
        except (TypeError, ValueError):
            raw_orig = None
    rank_val = int(raw_orig) if isinstance(raw_orig, int) and not isinstance(raw_orig, bool) else int(fallback_rank)

    if "incumbent" in raw and raw["incumbent"] is not None:
        incumbent = bool(raw["incumbent"])
    else:
        incumbent = rank_val < 3

    raw_score = raw.get("score")
    if raw_score is None:
        cosine_val = float(neutral_cosine)
    else:
        try:
            cosine_val = float(raw_score)
            if not math.isfinite(cosine_val):
                cosine_val = float(neutral_cosine)
        except (TypeError, ValueError):
            cosine_val = float(neutral_cosine)

    bm25_norm = float(raw.get("bm25_norm") or 0.0)
    if bm25_norm == 0.0 and raw.get("lexical_rank") is not None:
        try:
            bm25_norm = 1.0 / (1.0 + max(0, int(raw["lexical_rank"]) - 1))
        except (TypeError, ValueError):
            bm25_norm = 0.0

    raw_text = snippet if snippet is not None else str(raw.get("text") or "")
    return {
        **raw,
        "cosine": cosine_val,
        "rank": rank_val,
        "incumbent": incumbent,
        "bm25_norm": bm25_norm,
        "text": raw_text[:SHADOW_TEXT_MAX_CHARS],
    }


def _score_and_blend(
    ctrl: Any,
    query: str,
    candidates: list[dict[str, Any]],
    *,
    original_items: list[dict[str, Any]],
    client: str,
    alpha: float,
    base_score_key: str,
    t0: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eff_client = detect_client(client)
    regime = classify_regime(query)
    route = ctrl.route_query(query, client=eff_client, regime=regime)
    ctx = build_context_vector(client=eff_client, regime=regime, ctx_dim=ctrl.ctx_dim)

    feats = np.stack(
        [
            extract_candidate_features(query, c, bow_dim=ctrl.bow_dim)
            for c in candidates
        ],
        axis=0,
    )
    ctx_mat = np.repeat(ctx[None, :], len(candidates), axis=0)
    probs = ctrl.score_candidates_batch(feats, ctx_mat)

    if not bool(np.all(np.isfinite(probs))):
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return original_items, {
            "rerank_active": False,
            "reason": "nonfinite_scores",
            "client": eff_client,
            "regime": route.regime,
            "head_b_updates": int(ctrl.head_b_utility.updates),
            "latency_ms": dt_ms,
        }

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, (orig, cand, p_raw) in enumerate(zip(original_items, candidates, probs)):
        p_val = max(0.0, min(1.0, float(p_raw)))
        base_sc = float(cand.get(base_score_key) or 0.0)
        mult = 1.0 + alpha * (p_val - 0.5)
        blended = base_sc * mult
        if not math.isfinite(blended):
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return original_items, {
                "rerank_active": False,
                "reason": "nonfinite_blended_score",
                "client": eff_client,
                "regime": route.regime,
                "head_b_updates": int(ctrl.head_b_utility.updates),
                "latency_ms": dt_ms,
            }
        enriched = dict(orig)
        enriched["neural_p_useful"] = round(p_val, 4)
        enriched["neural_score"] = round(blended, 6)
        scored.append((-blended, idx, enriched))

    scored.sort(key=lambda t: (t[0], t[1]))
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    meta = {
        "rerank_active": True,
        "reason": "ok",
        "client": eff_client,
        "alpha": round(alpha, 4),
        "regime": route.regime,
        "k_cap": route.k_cap,
        "selected_substrates": list(route.selected_substrates),
        "substrate_probs": dict(route.substrate_probs),
        "head_b_updates": int(ctrl.head_b_utility.updates),
        "latency_ms": dt_ms,
    }
    return [t[2] for t in scored], meta


def rerank_mcp_candidates(
    db_path: Path | str,
    query: str,
    items: list[dict[str, Any]],
    *,
    client: str = "unknown",
    alpha: float | None = None,
    state_dir: Path | str | None = None,
    min_updates: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Gated Head B OWM reranking + Head A routing telemetry for MCP `semantic_recall`.

    Measures full end-to-end latency from entry (including checkpoint load and snippet fetch).
    Preserves `rrf_score` untouched; adds `neural_p_useful` and `neural_score` when active.
    """
    t0 = time.perf_counter()
    if not items:
        return items, {"rerank_active": False, "reason": "no_candidates", "latency_ms": 0.0}
    if not _env_enabled("EM_NEURAL_LIVE_RERANK", default=False):
        return items, {"rerank_active": False, "reason": "disabled_by_env", "latency_ms": 0.0}
    if len((query or "").strip()) < MIN_QUERY_CHARS:
        return items, {"rerank_active": False, "reason": "short_query", "latency_ms": 0.0}

    ctrl, _, status = load_live_controller(state_dir)
    if ctrl is None:
        return items, {
            "rerank_active": False,
            "reason": status,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    req_updates = (
        int(min_updates)
        if min_updates is not None
        else _env_int("EM_NEURAL_MIN_UPDATES", DEFAULT_MIN_UPDATES, lo=0, hi=100000)
    )
    if ctrl.head_b_utility.updates < req_updates:
        return items, {
            "rerank_active": False,
            "reason": f"insufficient_updates:{ctrl.head_b_utility.updates}<{req_updates}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    eff_alpha = (
        max(0.0, min(0.8, float(alpha)))
        if alpha is not None
        else _env_float("EM_NEURAL_RERANK_ALPHA", DEFAULT_RERANK_ALPHA, lo=0.0, hi=0.8)
    )
    snippets = _fetch_snippets_by_name(db_path, [str(it.get("name") or "") for it in items])
    dense_vals = [float(it["score"]) for it in items if it.get("score") is not None]
    neutral_cos = float(np.median(dense_vals)) if dense_vals else 0.50
    work = [
        build_shadow_aligned_candidate(
            it,
            fallback_rank=idx,
            snippet=snippets.get(str(it.get("name") or ""), ""),
            neutral_cosine=neutral_cos,
        )
        for idx, it in enumerate(items)
    ]
    return _score_and_blend(
        ctrl,
        query,
        work,
        original_items=items,
        client=client,
        alpha=eff_alpha,
        base_score_key="rrf_score",
        t0=t0,
    )


def rerank_hook_candidates(
    prompt_text: str,
    eligible_candidates: list[dict[str, Any]],
    *,
    client: str = "unknown",
    alpha: float | None = None,
    state_dir: Path | str | None = None,
    min_updates: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Gated Head B OWM reranking for already SQL-gated per-prompt hook candidates.

    Each element in `eligible_candidates` carries `{name, score, text, orig_rank?, incumbent?}`
    and must ALREADY have passed `entity_visibility`, `origin_gate`, and tier/archive SQL gates.
    """
    t0 = time.perf_counter()
    if not eligible_candidates:
        return eligible_candidates, {"rerank_active": False, "reason": "no_candidates", "latency_ms": 0.0}
    if not _env_enabled("EM_NEURAL_HOOK_RERANK", default=True):
        return eligible_candidates, {"rerank_active": False, "reason": "disabled_by_env", "latency_ms": 0.0}
    if len((prompt_text or "").strip()) < MIN_QUERY_CHARS:
        return eligible_candidates, {"rerank_active": False, "reason": "short_query", "latency_ms": 0.0}

    ctrl, _, status = load_live_controller(state_dir)
    if ctrl is None:
        return eligible_candidates, {
            "rerank_active": False,
            "reason": status,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    req_updates = (
        int(min_updates)
        if min_updates is not None
        else _env_int("EM_NEURAL_MIN_UPDATES", DEFAULT_MIN_UPDATES, lo=0, hi=100000)
    )
    if ctrl.head_b_utility.updates < req_updates:
        return eligible_candidates, {
            "rerank_active": False,
            "reason": f"insufficient_updates:{ctrl.head_b_utility.updates}<{req_updates}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    eff_alpha = (
        max(0.0, min(0.8, float(alpha)))
        if alpha is not None
        else _env_float("EM_NEURAL_RERANK_ALPHA", DEFAULT_RERANK_ALPHA, lo=0.0, hi=0.8)
    )
    work = [
        build_shadow_aligned_candidate(c, fallback_rank=idx)
        for idx, c in enumerate(eligible_candidates)
    ]
    return _score_and_blend(
        ctrl,
        prompt_text,
        work,
        original_items=eligible_candidates,
        client=client,
        alpha=eff_alpha,
        base_score_key="score",
        t0=t0,
    )


def score_write_surprise_batch(
    entities: list[dict[str, Any]],
    *,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Live Head C write-surprise scoring on newly written entities (read-only on checkpoint).

    Computes online novelty vs consolidated prototypes plus OWM utility prior (`Head C`)
    without mutating the on-disk `.npz` checkpoint on the hot MCP write path (prototype
    consolidation runs atomically inside `shadow_daemon.py`).
    """
    t0 = time.perf_counter()
    if not entities:
        return {"active": False, "reason": "no_entities", "scored_count": 0, "latency_ms": 0.0}
    if not _env_enabled("EM_NEURAL_WRITE_SURPRISE", default=True):
        return {"active": False, "reason": "disabled_by_env", "scored_count": 0, "latency_ms": 0.0}

    ctrl, _, status = load_live_controller(state_dir)
    if ctrl is None:
        return {
            "active": False,
            "reason": status,
            "scored_count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    scored: list[dict[str, Any]] = []
    for ent in entities[:50]:
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("name") or "")
        etype = str(ent.get("entityType") or ent.get("entity_type") or "")
        obs_raw = ent.get("observations") or []
        obs_txt = " ".join(str(x) for x in obs_raw[:6] if x is not None)
        blob = f"{name} ({etype}): {obs_txt}".strip()[:600]
        if not blob:
            continue
        res = ctrl.evaluate_write_surprise(blob, update_prototypes=False)
        s_val = float(res["surprise_score"])
        if not math.isfinite(s_val):
            return {
                "active": False,
                "reason": "nonfinite_scores",
                "scored_count": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        scored.append({"name": name, **res})

    if not scored:
        return {
            "active": False,
            "reason": "empty_payload",
            "scored_count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    mean_s = round(sum(x["surprise_score"] for x in scored) / len(scored), 4)
    high_s = sum(1 for x in scored if x["action"] == "store")
    return {
        "active": True,
        "reason": "ok",
        "scored_count": len(scored),
        "mean_surprise": mean_s,
        "high_surprise_count": high_s,
        "prototypes_loaded": len(ctrl.prototypes),
        "items": scored,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def expand_graph_neighbors(
    db_path: Path | str,
    seed_names: list[str],
    *,
    viewer_agent: str | None = None,
    scope: str | None = None,
    can_view_fn: Callable[[int, str], bool] | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Head A `S3_graph_expanded` 1-hop graph neighbor expansion (strictly post-gate, pure stdlib).

    Uses static parameterized SQL (`json_each(?)`), excludes archived/superseded/quarantined/
    expired rows, fails closed on `viewer_agent` without `can_view_fn`, enforces `memory_scope`
    when requested, and never leaks `cfgi`-scoped entities into unscoped queries.
    """
    if not _env_enabled("EM_NEURAL_GRAPH_EXPAND", default=True):
        return []
    seeds = [str(n) for n in dict.fromkeys(seed_names) if n]
    lim = max(0, min(10, int(limit)))
    if not seeds or lim <= 0:
        return []
    # Fail closed: scoped viewer MUST supply an authoritative ACL predicate.
    if viewer_agent is not None and can_view_fn is None:
        return []

    norm_scope = scope.strip().lower() if scope and scope.strip() else None
    if norm_scope is not None and not re.fullmatch(r"[a-z0-9_-]{1,64}", norm_scope):
        return []

    try:
        conn = _connect_ro(db_path)
    except Exception:
        return []

    try:
        has_rel = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='relations'"
        ).fetchone()
        if not has_rel:
            return []
        has_vis = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_visibility'"
            ).fetchone()
        )
        has_scope_tbl = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_scope'"
            ).fetchone()
        )
        ent_cols = {r[1] for r in conn.execute("PRAGMA table_info(entities)").fetchall()}
        has_valid_until = "valid_until" in ent_cols

        seed_json = json.dumps(seeds[:8])
        seed_set = set(seeds)
        rows = conn.execute(
            """
            SELECT e_nbr.id, e_nbr.name, e_nbr.entity_type, r.relation_type,
                   COALESCE(r.weight, 1.0) AS weight, e_seed.name AS via_seed, 'out' AS direction
            FROM relations r
            JOIN entities e_seed ON e_seed.id = r.from_entity_id
            JOIN entities e_nbr ON e_nbr.id = r.to_entity_id
            WHERE e_seed.name IN (SELECT value FROM json_each(?))
              AND COALESCE(e_nbr.tier, '') NOT IN ('archive', 'quarantine')
              AND e_nbr.archived_at IS NULL
              AND e_nbr.superseded_by IS NULL
            UNION ALL
            SELECT e_nbr.id, e_nbr.name, e_nbr.entity_type, r.relation_type,
                   COALESCE(r.weight, 1.0) AS weight, e_seed.name AS via_seed, 'in' AS direction
            FROM relations r
            JOIN entities e_seed ON e_seed.id = r.to_entity_id
            JOIN entities e_nbr ON e_nbr.id = r.from_entity_id
            WHERE e_seed.name IN (SELECT value FROM json_each(?))
              AND COALESCE(e_nbr.tier, '') NOT IN ('archive', 'quarantine')
              AND e_nbr.archived_at IS NULL
              AND e_nbr.superseded_by IS NULL
            ORDER BY weight DESC
            LIMIT 32
            """,
            (seed_json, seed_json),
        ).fetchall()

        if not rows:
            return []

        cand_ids = sorted({int(r[0]) for r in rows})
        cand_names = sorted({str(r[1]) for r in rows})

        expired_ids: set[int] = set()
        if has_valid_until:
            expired_ids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT id FROM entities "
                    "WHERE id IN (SELECT value FROM json_each(?)) "
                    "  AND valid_until IS NOT NULL AND datetime(valid_until) <= datetime('now')",
                    (json.dumps(cand_ids),),
                ).fetchall()
            }

        shared_ids: set[int] | None = None
        if viewer_agent is None and has_vis:
            shared_ids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT entity_id FROM entity_visibility "
                    "WHERE entity_id IN (SELECT value FROM json_each(?)) "
                    "  AND visibility IN ('cluster', 'public')",
                    (json.dumps(cand_ids),),
                ).fetchall()
            }

        scope_map: dict[str, str] = {}
        if has_scope_tbl:
            for nm, sc in conn.execute(
                "SELECT entity_name, LOWER(COALESCE(scope, '')) FROM memory_scope "
                "WHERE entity_name IN (SELECT value FROM json_each(?))",
                (json.dumps(cand_names),),
            ).fetchall():
                scope_map[str(nm)] = str(sc)

        out: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for nid, nname, ntype, rtype, weight, via_seed, direction in rows:
            nid_i = int(nid)
            nname_s = str(nname or "")
            if not nname_s or nname_s in seed_set or nname_s in seen_names:
                continue
            if nid_i in expired_ids:
                continue
            if viewer_agent is not None:
                if can_view_fn is None or not can_view_fn(nid_i, viewer_agent):
                    continue
            elif shared_ids is not None and nid_i not in shared_ids:
                continue
            row_scope = scope_map.get(nname_s, "")
            if norm_scope is not None:
                if row_scope != norm_scope:
                    continue
            elif row_scope == "cfgi":
                continue
            seen_names.add(nname_s)
            out.append(
                {
                    "name": nname_s,
                    "entity_type": str(ntype or ""),
                    "relation_type": str(rtype or ""),
                    "weight": round(float(weight), 4),
                    "via_seed": str(via_seed or ""),
                    "direction": str(direction),
                }
            )
            if len(out) >= lim:
                break
        return out
    except Exception:
        return []
    finally:
        conn.close()


def record_substrate_outcome(
    query: str,
    routing_meta: dict[str, Any] | None,
    *,
    s1_hits: int,
    s2_hits: int,
    s3_hits: int,
    s4_hit: bool,
    top_rrf: float,
    client: str | None = None,
    state_dir: Path | str | None = None,
) -> None:
    """Append privacy-safe (SHA-256 only, zero raw query text) Head A substrate telemetry (mode 0600)."""
    if not _env_enabled("EM_NEURAL_SUBSTRATE_LOG", default=True):
        return
    try:
        sdir = resolve_state_dir(state_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        path = sdir / "substrate_outcomes.jsonl"
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "prompt_sha": hashlib.sha256((query or "").encode("utf-8", "surrogatepass")).hexdigest()[:16],
            "client": detect_client(client),
            "regime": (routing_meta or {}).get("regime") or classify_regime(query or ""),
            "selected_substrates": list((routing_meta or {}).get("selected_substrates") or []),
            "s1_hits": int(s1_hits),
            "s2_hits": int(s2_hits),
            "s3_hits": int(s3_hits),
            "s4_hit": bool(s4_hit),
            "top_rrf": round(float(top_rrf), 6) if math.isfinite(float(top_rrf)) else 0.0,
        }
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, allow_nan=False) + "\n")
    except Exception:
        pass


def lookup_top1_strategy(
    db_path: Path | str,
    query: str,
    *,
    min_score: float = 0.28,
    scope: str | None = None,
) -> dict[str, Any] | None:
    """Retrieve the single best shared Layer 2 `distilled_strategy` (pure stdlib, fail-closed)."""
    if len((query or "").strip()) < MIN_QUERY_CHARS:
        return None
    try:
        conn = _connect_ro(db_path)
    except Exception:
        return None
    try:
        return retrieve_top1_strategy(
            conn, query, min_score=float(min_score), require_shared=True, scope=scope
        )
    except Exception:
        return None
    finally:
        conn.close()


def lookup_hook_strategy(
    db_path: Path | str,
    prompt_text: str,
    *,
    routing_meta: dict[str, Any] | None = None,
    min_score: float = 0.34,
) -> dict[str, Any] | None:
    """Gated k=1 strategy lookup for per-prompt hook injection (pure stdlib, works without numpy)."""
    if not _env_enabled("EM_NEURAL_HOOK_STRATEGIES", default=True):
        return None
    if len((prompt_text or "").strip()) < 20:
        return None
    regime = (routing_meta or {}).get("regime") or classify_regime(prompt_text)
    selected = (routing_meta or {}).get("selected_substrates") or []
    if "S4_distilled_top1" not in selected and regime not in ("sequential_ops", "code_edit"):
        return None
    eff_min = float(min_score) if "S4_distilled_top1" in selected else max(float(min_score), 0.38)
    return lookup_top1_strategy(db_path, prompt_text, min_score=eff_min)


_LP_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "from", "are", "was", "were",
        "not", "but", "have", "has", "had", "all", "any", "can", "will", "how",
        "what", "when", "where", "why", "who", "into", "onto", "over", "under",
        "about", "more", "most", "some", "such", "only", "also", "then", "than",
        "very", "just", "does", "did", "should", "would", "could", "each", "other",
        "their", "there", "here", "these", "those", "been", "being", "your", "our",
        "its", "after", "before", "between", "through", "during", "without", "within",
        "please", "tell", "show", "check", "look", "need", "want", "using", "used",
    }
)


def _lp_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", (text or "").lower())
        if tok not in _LP_STOPWORDS and not tok.isdigit()
    }


def _clean_living_excerpt(markdown: str, max_chars: int = 220) -> str:
    """Extract a compact single-line summary excerpt from rendered Living Page markdown."""
    lines: list[str] = []
    for raw in (markdown or "").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("> Question:") or s.startswith("|---"):
            continue
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        s = re.sub(r"`([^`]+)`", r"\1", s)
        s = re.sub(r"\s+", " ", s).strip(" -|")
        if s:
            lines.append(s)
        if sum(len(x) for x in lines) >= max_chars + 40:
            break
    joined = " | ".join(lines)
    if len(joined) > max_chars:
        return joined[: max(16, max_chars - 1)].rstrip() + "…"
    return joined


def lookup_mcp_living_pages(
    db_path: Path | str,
    query: str,
    *,
    limit: int = 2,
    min_score: float = 0.30,
    max_chars: int = 220,
) -> list[dict[str, Any]]:
    """Read-only, stdlib-only Living Wiki Page recall (non-CFGI, fail-open)."""
    q = (query or "").strip()
    if len(q) < MIN_QUERY_CHARS or _STRATEGY_CFGI_RE.search(q):
        return []
    q_toks = _lp_tokens(q)
    if not q_toks:
        return []
    lim = max(1, min(5, int(limit)))

    try:
        conn = _connect_ro(db_path)
    except Exception:
        return []

    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='living_pages'"
        ).fetchone()
        if not has_tbl:
            return []
        rows = conn.execute(
            "SELECT slug, folder, title, question, rendered_markdown, revision "
            "FROM living_pages ORDER BY updated_at DESC LIMIT 200"
        ).fetchall()
        fts_boost: dict[str, float] = {}
        has_fts = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='living_pages_fts'"
        ).fetchone()
        if has_fts:
            fts_terms = sorted(q_toks)[:8]
            fts_query = " OR ".join('"' + t.replace('"', '""') + '"' for t in fts_terms)
            try:
                for f_slug, f_rank in conn.execute(
                    "SELECT slug, bm25(living_pages_fts) AS rank "
                    "FROM living_pages_fts WHERE living_pages_fts MATCH ? "
                    "ORDER BY rank LIMIT 10",
                    (fts_query,),
                ).fetchall():
                    # SQLite bm25 is negative (more negative = better). Map cleanly to (0, 1].
                    mag = abs(float(f_rank or 0.0))
                    fts_boost[str(f_slug)] = min(1.0, mag / (mag + 2.0)) if mag > 0 else 0.25
            except sqlite3.OperationalError:
                pass
    except Exception:
        return []
    finally:
        conn.close()

    q_low = q.lower()
    scored: list[tuple[float, dict[str, Any]]] = []
    for slug, folder, title, question, md, rev in rows:
        s_slug = str(slug or "")
        s_title = str(title or "")
        s_question = str(question or "")
        s_md = str(md or "")
        if _STRATEGY_CFGI_RE.search(f"{s_slug} {s_title} {s_question} {s_md[:500]}"):
            continue

        head_toks = _lp_tokens(f"{s_slug.replace('/', ' ').replace('-', ' ')} {s_title} {s_question}")
        body_toks = head_toks | _lp_tokens(s_md[:3000])
        head_ov = len(q_toks & head_toks)
        body_ov = len(q_toks & body_toks)
        exact_slug = s_slug.lower() in q_low or (len(s_title) >= 8 and s_title.lower() in q_low)

        # Require at least 2 overlapping substantive tokens (or exact slug/title phrase) to prevent noise.
        if not exact_slug and body_ov < 2:
            continue
        if not exact_slug and head_ov == 0 and body_ov < 3:
            continue

        q_head_cov = head_ov / max(1, min(len(q_toks), max(1, len(head_toks))))
        q_body_cov = body_ov / max(1, len(q_toks))
        fts_sig = fts_boost.get(s_slug, 0.0)
        score = min(1.0, 0.55 * q_head_cov + 0.30 * q_body_cov + 0.15 * fts_sig + (0.25 if exact_slug else 0.0))
        if score < float(min_score):
            continue
        scored.append(
            (
                round(score, 4),
                {
                    "slug": s_slug,
                    "folder": str(folder or "/"),
                    "title": s_title,
                    "question": s_question,
                    "revision": int(rev or 1),
                    "score": round(score, 4),
                    "excerpt": _clean_living_excerpt(s_md, max_chars=max_chars),
                },
            )
        )

    scored.sort(key=lambda kv: (-kv[0], kv[1]["slug"]))
    return [item for _, item in scored[:lim]]


def lookup_hook_living_page(
    db_path: Path | str,
    prompt_text: str,
    *,
    min_score: float = 0.36,
    max_chars: int = 220,
) -> dict[str, Any] | None:
    """Gated k=1 Living Wiki Page lookup for per-prompt hook injection (pure stdlib)."""
    if not _env_enabled("EM_NEURAL_HOOK_LIVING_PAGES", default=True):
        return None
    if len((prompt_text or "").strip()) < 20:
        return None
    hits = lookup_mcp_living_pages(
        db_path, prompt_text, limit=1, min_score=float(min_score), max_chars=max_chars
    )
    return hits[0] if hits else None


def search_distilled_strategies(
    db_path: Path | str,
    query: str,
    *,
    limit: int = 5,
    domain: str | None = None,
    min_score: float = 0.15,
    viewer_agent: str | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    """Explicit ranked search over shared Layer 2 `distilled_strategies` enforcing visibility & scope."""
    lim = max(1, min(20, int(limit)))
    norm_scope = scope.strip().lower() if scope and scope.strip() else None
    if norm_scope is not None and not re.fullmatch(r"[a-z0-9_-]{1,64}", norm_scope):
        return {"query": query, "count": 0, "results": [], "error": f"invalid scope {scope!r}"}

    try:
        conn = _connect_ro(db_path)
    except Exception as exc:
        return {"query": query, "count": 0, "results": [], "error": f"{type(exc).__name__}: {exc}"}

    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='distilled_strategies'"
        ).fetchone()
        if not has_tbl:
            return {"query": query, "count": 0, "results": [], "status": "table_absent"}

        cols = {r[1] for r in conn.execute("PRAGMA table_info(distilled_strategies)").fetchall()}
        if "visibility" not in cols:
            # Fail closed: unclassified legacy table exposes zero strategies until migrated.
            return {
                "query": query,
                "count": 0,
                "results": [],
                "status": "visibility_unclassified_fail_closed",
            }
        has_scope_col = "scope" in cols

        if domain and domain.strip():
            if has_scope_col:
                rows = conn.execute(
                    "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
                    "       anti_pattern, support_count, recovery_rate, confidence, distiller_mode, "
                    "       updated_at, visibility, scope "
                    "FROM distilled_strategies WHERE active = 1 AND domain = ? "
                    "  AND visibility IN ('cluster', 'public') "
                    "ORDER BY confidence DESC, support_count DESC",
                    (domain.strip(),),
                ).fetchall()
            else:
                rows = [
                    (*r, None)
                    for r in conn.execute(
                        "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
                        "       anti_pattern, support_count, recovery_rate, confidence, distiller_mode, "
                        "       updated_at, visibility "
                        "FROM distilled_strategies WHERE active = 1 AND domain = ? "
                        "  AND visibility IN ('cluster', 'public') "
                        "ORDER BY confidence DESC, support_count DESC",
                        (domain.strip(),),
                    ).fetchall()
                ]
        else:
            if has_scope_col:
                rows = conn.execute(
                    "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
                    "       anti_pattern, support_count, recovery_rate, confidence, distiller_mode, "
                    "       updated_at, visibility, scope "
                    "FROM distilled_strategies WHERE active = 1 "
                    "  AND visibility IN ('cluster', 'public') "
                    "ORDER BY confidence DESC, support_count DESC"
                ).fetchall()
            else:
                rows = [
                    (*r, None)
                    for r in conn.execute(
                        "SELECT strategy_id, signature_key, domain, title, trigger_pattern, strategy_text, "
                        "       anti_pattern, support_count, recovery_rate, confidence, distiller_mode, "
                        "       updated_at, visibility "
                        "FROM distilled_strategies WHERE active = 1 "
                        "  AND visibility IN ('cluster', 'public') "
                        "ORDER BY confidence DESC, support_count DESC"
                    ).fetchall()
                ]

        q_toks = _strategy_toks(query or "")
        q_domain = classify_episode_domain("", "", query or "") if q_toks else ""
        matches: list[tuple[float, dict[str, Any]]] = []
        eligible_total = 0
        for r in rows:
            s_id, sig, dom, title, trig, text, anti, supp, rrate, conf, dmode, upd, vis, row_scope = r
            row_scope_low = str(row_scope).strip().lower() if row_scope else None
            if row_scope_low == "cfgi" or _STRATEGY_CFGI_RE.search(f"{sig} {title} {trig} {text}"):
                continue
            if norm_scope is not None:
                if row_scope_low != norm_scope:
                    continue
            eligible_total += 1
            if not q_toks:
                score = round(float(conf), 4)
            else:
                s_toks = _strategy_toks(f"{sig} {dom} {title} {trig} {text} {anti}")
                overlap = len(q_toks & s_toks)
                if overlap == 0:
                    continue
                q_cov = overlap / max(1, len(q_toks))
                jacc = overlap / max(1, len(q_toks | s_toks))
                dom_bonus = 0.15 if dom == q_domain else 0.0
                score = round(
                    min(1.0, 0.55 * q_cov + 0.30 * jacc + dom_bonus) * (0.7 + 0.3 * float(conf)),
                    4,
                )
                if score < float(min_score):
                    continue
            matches.append(
                (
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
                        "visibility": str(vis),
                        "scope": row_scope_low,
                        "distiller_mode": str(dmode or ""),
                        "updated_at": str(upd or ""),
                        "score": score,
                    },
                )
            )
        matches.sort(key=lambda kv: (-kv[0], -kv[1]["confidence"], kv[1]["strategy_id"]))
        top = [m[1] for m in matches[:lim]]
        return {
            "query": query,
            "domain_filter": domain,
            "scope_filter": norm_scope,
            "viewer_agent": viewer_agent,
            "total_active_strategies": eligible_total,
            "count": len(top),
            "results": top,
        }
    except Exception as exc:
        return {"query": query, "count": 0, "results": [], "error": f"{type(exc).__name__}: {exc}"}
    finally:
        conn.close()


_PROSPECTIVE_NUMBERS = (
    "prompts",
    "candidates",
    "useful_candidates",
    "owm_prauc",
    "cosine_prauc",
    "owm_auroc",
    "cosine_auroc",
)


def get_neural_layer_status(
    db_path: Path | str,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Unified Layer 1/2/3 operational status block for `get_memory_status()`."""
    sdir = resolve_state_dir(state_dir)
    ctrl, ckpt_meta, ckpt_status = load_live_controller(sdir)
    l1: dict[str, Any] = {
        "checkpoint_loaded": ctrl is not None,
        "status": ckpt_status,
        "numpy_available": HAS_NUMPY,
        "live_mcp_rerank_enabled": _env_enabled("EM_NEURAL_LIVE_RERANK", default=False),
        "live_hook_rerank_enabled": _env_enabled("EM_NEURAL_HOOK_RERANK", default=True),
        "live_write_surprise_enabled": _env_enabled("EM_NEURAL_WRITE_SURPRISE", default=True),
        "live_graph_expand_enabled": _env_enabled("EM_NEURAL_GRAPH_EXPAND", default=True),
        "rerank_alpha": _env_float("EM_NEURAL_RERANK_ALPHA", DEFAULT_RERANK_ALPHA, lo=0.0, hi=0.8),
    }
    if ctrl is not None:
        l1["telemetry"] = ctrl.health_telemetry()
    extra_m = (ckpt_meta or {}).get("extra_meta") if isinstance(ckpt_meta, dict) else None
    if isinstance(extra_m, dict) and isinstance(extra_m.get("cluster_sync"), dict):
        l1["cluster_sync"] = extra_m["cluster_sync"]
    status_file = sdir / "shadow_status.json"
    if status_file.is_file():
        try:
            st_doc = json.loads(status_file.read_text(encoding="utf-8"))
            pf = st_doc.get("prospective_reported")
            if not pf:
                # Status file written before the reported judge was recorded: these numbers
                # cover the training filter's judge only.
                old = st_doc.get("prospective_filtered") or {}
                judge = old.get("model_filter")
                pf = {**old, "judge": judge, "is_training_judge": bool(judge)}
            reason = pf.get("reason")
            missing = [k for k in _PROSPECTIVE_NUMBERS if pf.get(k) is None]
            if missing and not reason:
                reason = f"status file has no {', '.join(missing)}; the next scoring run rewrites it"
            l1["shadow_last_run_ts"] = (st_doc.get("state") or {}).get("last_run_ts")
            l1["prospective_judge"] = pf.get("judge")
            l1["prospective_judge_trains_ranker"] = pf.get("is_training_judge")
            l1["prospective_not_measured_reason"] = reason
            for k in _PROSPECTIVE_NUMBERS:
                l1[f"prospective_{k}"] = pf.get(k)
        except Exception as exc:
            l1["shadow_status_error"] = f"{type(exc).__name__}: {exc}"

    l2: dict[str, Any] = {
        "active_strategies": 0,
        "shared_strategies": 0,
        "latest_updated_at": None,
        "hook_strategy_injection_enabled": _env_enabled("EM_NEURAL_HOOK_STRATEGIES", default=True),
    }
    try:
        conn = _connect_ro(db_path)
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='distilled_strategies'"
            ).fetchone()
            if has_tbl:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(distilled_strategies)").fetchall()}
                row = conn.execute(
                    "SELECT COUNT(*), MAX(updated_at) FROM distilled_strategies WHERE active = 1"
                ).fetchone()
                if row:
                    l2["active_strategies"] = int(row[0] or 0)
                    l2["latest_updated_at"] = row[1]
                if "visibility" in cols:
                    if "scope" in cols:
                        srow = conn.execute(
                            "SELECT COUNT(*) FROM distilled_strategies "
                            "WHERE active = 1 AND visibility IN ('cluster', 'public') "
                            "  AND LOWER(COALESCE(scope, '')) != 'cfgi'"
                        ).fetchone()
                    else:
                        srow = conn.execute(
                            "SELECT COUNT(*) FROM distilled_strategies "
                            "WHERE active = 1 AND visibility IN ('cluster', 'public')"
                        ).fetchone()
                    l2["shared_strategies"] = int(srow[0] or 0) if srow else 0
        finally:
            conn.close()
    except Exception as exc:
        l2["db_error"] = f"{type(exc).__name__}: {exc}"

    try:
        from .layer3.adapter_registry import get_layer3_registry_status
        from .layer3.adapter_serving import resolve_active_adapter

        l3 = get_layer3_registry_status(state_dir=sdir)
        l3_srv = resolve_active_adapter(state_dir=sdir, verify_sha256=False)
        l3["serving_ready"] = bool(l3_srv.get("ready"))
        l3["serving_reason"] = l3_srv.get("reason")
    except Exception as exc:
        l3 = {
            "status": "registry_unavailable_fail_closed",
            "active_adapter_id": None,
            "serving_ready": False,
            "serving_reason": f"error:{type(exc).__name__}",
            "error": f"{type(exc).__name__}: {exc}",
        }

    lp_status: dict[str, Any] = {
        "pages_count": 0,
        "hook_living_pages_enabled": _env_enabled("EM_NEURAL_HOOK_LIVING_PAGES", default=True),
    }
    try:
        conn = _connect_ro(db_path)
        try:
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='living_pages'"
            ).fetchone():
                lp_row = conn.execute(
                    "SELECT COUNT(*), MAX(updated_at) FROM living_pages"
                ).fetchone()
                if lp_row:
                    lp_status["pages_count"] = int(lp_row[0] or 0)
                    lp_status["latest_updated_at"] = lp_row[1]
        finally:
            conn.close()
    except Exception as exc:
        lp_status["db_error"] = f"{type(exc).__name__}: {exc}"

    try:
        from .systemone_client import check_systemone_status

        deep_rerank_status = check_systemone_status()
    except Exception as exc:
        deep_rerank_status = {
            "available": False,
            "installed": False,
            "reason": f"error:{type(exc).__name__}",
        }

    return {
        "layer1_controller": l1,
        "layer2_distilled_strategies": l2,
        "layer3_consolidation": l3,
        "living_pages": lp_status,
        "deep_rerank": deep_rerank_status,
    }
