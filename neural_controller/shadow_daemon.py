#!/usr/bin/env python3
"""Out-of-band prospective shadow scorer and online OWM continual updater for Layer 1.

Runs on a schedule (e.g., every 15 min via launchd) with zero prompt latency impact:
  1. Runs `ops/citation_feedback.py` to close real post-injection citation labels into
     `retrieval_utility` and `retrieval_log.cited`. The last result stands in `shadow_status.json`
     as `citation_feedback`, for `ops/memory_observability_report.py`.
  2. Opens `recall_shadow.jsonl` ONCE (`os.fstat(fh.fileno())`), binding both scoring
     and citation pair lookup strictly to the same file descriptor, inode, and
     complete newline-terminated byte boundary `max_offset`.
  3. Bootstraps the initial `NeuralMemoryController` checkpoint once, embedding the
     cursor state (`shadow_inode`, `shadow_offset`, `trained_utility`, `seen_eval_keys`)
     inside the single atomic `controller_checkpoint.npz` generation so weights and
     cursor never drift on crash.
  4. On every incremental cycle, scores newly appended complete lines PROSPECTIVELY
     with the PRE-UPDATE checkpoint BEFORE online OWM updates, deduplicating eval rows
     via `seen_eval_keys`, validating identifier formats, omitting candidate names and
     raw prompt text, and writing `shadow_eval.jsonl` with mode `0600`.
  5. Applies online OWM updates (`use_owm=True`, spectral-clamped `forget_lambda=0.995`)
     from newly scored teacher labels and newly matched `retrieval_utility` outcomes
     (matching the shadow presentation closest at or before `evaluated_at`, and marking
     a utility row trained ONLY after a real match is applied).
Rows of made-up test sessions (`ops/shadow_health.TEST_SESSIONS`) are neither scored nor trained on. What
was learned from them before stays in the weights, and their old rows stay in `shadow_eval.jsonl`.

Kill switch: touch ~/.local/state/enhanced-memory/neural_controller/SHADOW_OFF
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_paths import get_db_path  # noqa: E402
from neural_controller.controller import (  # noqa: E402
    SUBSTRATES,
    NeuralMemoryController,
    _hashed_bow,
    build_context_vector,
    classify_regime,
    extract_candidate_features,
)
from neural_controller.rlm_distiller import retrieve_top1_strategy  # noqa: E402
from neural_controller.systemone_client import calibrated_useful_threshold  # noqa: E402
from ops import citation_feedback as cf  # noqa: E402
from ops.shadow_health import TEST_SESSIONS  # noqa: E402

DEFAULT_STATE_DIR = Path.home() / ".local/state/enhanced-memory/neural_controller"
DEFAULT_SHADOW_LOG = Path.home() / ".local/state/decider/recall_shadow.jsonl"
DEFAULT_LEDGER = cf.DEFAULT_LEDGER
DEFAULT_MODEL_FILTER = os.environ.get("EM_SHADOW_MODEL_FILTER", "autotrust-jev:9b-mxfp8")
MAX_SEEN_EVAL_KEYS = 10_000


def _model_filter_matches(rec_model: Any, model_filter: Any) -> bool:
    """Match a record's model against an empty filter (all), a single name, or comma-separated names."""
    if not model_filter:
        return True
    rm = str(rec_model or "").strip()
    if isinstance(model_filter, (list, tuple, set, frozenset)):
        target_models = {str(x).strip() for x in model_filter if str(x).strip()}
    else:
        target_models = {x.strip() for x in str(model_filter).split(",") if x.strip()}
    if not target_models:
        return True
    return rm in target_models

_SHA_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")
_SID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")

DEFAULT_CFG: dict[str, Any] = {
    "bow_dim": 64,
    "ctx_dim": 32,
    "hidden_dim": 192,
    "owm_alpha": 1.0,
    "owm_beta": 1.0,
    "forget_lambda": 0.995,
    "bootstrap_lr": 0.06,
    "bootstrap_epochs": 12,
    "bootstrap_batch_size": 64,
    "online_lr": 0.03,
    "online_batch_size": 8,
    "head_a_online_lr": 0.015,
    "citation_lr_multiplier": 2.0,
    "useful_threshold": 0.50,
    "s4_dense_gate": 0.54,
    "model_filter": DEFAULT_MODEL_FILTER,
    "seed": 42,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_ts_epoch(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _sanitize_sha(raw: Any, fallback_prompt: str = "") -> str:
    s = str(raw or "").strip()
    if _SHA_RE.fullmatch(s):
        return s.lower()
    return hashlib.sha256(f"{s}:{fallback_prompt}".encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _sanitize_session_id(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    return s if _SID_RE.fullmatch(s) else "invalid"


def _atomic_write_json(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _append_jsonl_private(path: Path, rows: list[dict[str, Any]]) -> int:
    """Append rows to `path` with mode 0600, fsync, and return the resulting byte length."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
        return int(os.fstat(fh.fileno()).st_size)


def _reconcile_eval_log_boundary(eval_path: Path, committed_bytes: int | None) -> int:
    """Truncate any uncommitted eval-log tail left by a crash between append and checkpoint save."""
    if not eval_path.is_file():
        return 0
    cur_size = int(eval_path.stat().st_size)
    if committed_bytes is not None and committed_bytes >= 0 and cur_size > committed_bytes:
        fd = os.open(eval_path, os.O_WRONLY, 0o600)
        try:
            os.ftruncate(fd, committed_bytes)
            os.fsync(fd)
        finally:
            os.close(fd)
        return committed_bytes
    return cur_size


_HEAD_FINGERPRINT_BYTES = 256


def _fd_head_fingerprint(fh: BinaryIO, max_bytes: int) -> tuple[str | None, int]:
    """Return `(sha256_hex, n_bytes)` over the first `min(max_bytes, 256)` bytes of `fh`."""
    n = min(max(0, int(max_bytes)), _HEAD_FINGERPRINT_BYTES)
    if n <= 0:
        return None, 0
    fh.seek(0)
    head = fh.read(n)
    if not head:
        return None, 0
    return hashlib.sha256(head).hexdigest(), len(head)


def _read_complete_lines_fd(
    fh: BinaryIO,
    offset: int,
    expected_inode: int | None,
    *,
    expected_head_sha: str | None = None,
    expected_head_len: int = 0,
) -> tuple[list[str], int, int, bool]:
    """Read complete newline-terminated lines from an ALREADY-OPEN file handle.

    Uses `os.fstat(fh.fileno())` so inode and file size always describe the exact open
    descriptor (zero pathname-vs-fd TOCTOU race on log rotation). Also checks a prefix
    fingerprint (`expected_head_sha` over the first `expected_head_len` bytes) so log
    rotation is still detected when Linux ext4 reuses the exact same inode for a larger
    replacement file. Never advances past an incomplete trailing line lacking `\\n`.
    Returns `(lines, new_offset, inode, rotated)`.
    """
    st = os.fstat(fh.fileno())
    inode = int(st.st_ino)
    start_offset = offset
    rotated = False
    if expected_inode is not None and inode != expected_inode:
        start_offset = 0
        rotated = True
    if st.st_size < start_offset:
        start_offset = 0
        rotated = True
    if (
        not rotated
        and start_offset > 0
        and expected_head_sha
        and expected_head_len > 0
    ):
        cur_prefix_sha, cur_prefix_len = _fd_head_fingerprint(fh, expected_head_len)
        if cur_prefix_len < expected_head_len or cur_prefix_sha != expected_head_sha:
            start_offset = 0
            rotated = True

    lines: list[str] = []
    fh.seek(start_offset)
    cur = start_offset
    while True:
        raw = fh.readline()
        if not raw:
            break
        if not raw.endswith(b"\n"):
            break
        cur = fh.tell()
        lines.append(raw.decode("utf-8", errors="replace"))
    return lines, cur, inode, rotated


def _extract_prompt_batch(
    record: dict[str, Any], *, bow_dim: int, ctx_dim: int, useful_threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], str, str]:
    """Build candidate feature arrays for one valid `recall_shadow.jsonl` ok record."""
    prompt = str(record.get("prompt") or "")
    client = str(record.get("client") or "unknown")
    eff_threshold = calibrated_useful_threshold(record.get("model"), default=useful_threshold)
    regime = classify_regime(prompt)
    ctx = build_context_vector(client=client, regime=regime, ctx_dim=ctx_dim)

    x_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    y_list: list[float] = []
    valid_cands: list[dict[str, Any]] = []
    cands_raw = record.get("candidates")
    if not isinstance(cands_raw, list):
        cands_raw = []
    for cand in cands_raw:
        if not isinstance(cand, dict):
            continue
        p_u = cand.get("p_useful")
        cos = cand.get("cosine")
        if (
            isinstance(p_u, bool)
            or not isinstance(p_u, (int, float))
            or not math.isfinite(float(p_u))
            or isinstance(cos, bool)
            or not isinstance(cos, (int, float))
            or not math.isfinite(float(cos))
        ):
            continue
        rank_val = _safe_int(cand.get("rank"), 0)
        if rank_val is None:
            continue
        safe_cand = {**cand, "rank": rank_val}
        x_list.append(extract_candidate_features(prompt, safe_cand, bow_dim=bow_dim))
        c_list.append(ctx)
        y_list.append(1.0 if float(p_u) >= eff_threshold else 0.0)
        valid_cands.append(safe_cand)
    if not x_list:
        feat_dim = 20 + 3 * bow_dim
        return (
            np.empty((0, feat_dim), dtype=np.float32),
            np.empty((0, ctx_dim), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            [],
            client,
            regime,
        )
    return (
        np.stack(x_list, axis=0),
        np.stack(c_list, axis=0),
        np.array(y_list, dtype=np.float32),
        valid_cands,
        client,
        regime,
    )


def _fetch_pending_utility_rows(
    db_path: Path, trained_utility: dict[str, int]
) -> list[dict[str, Any]]:
    """Fetch retrieval_utility rows not yet trained at their current `cited` state."""
    if not db_path.is_file():
        return []
    ro_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=10)
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_utility'"
        ).fetchone()
        if not has_tbl:
            return []
        rows = conn.execute(
            "SELECT id, session_id, entity_id, entity_name, cited, utility_score, evaluated_at "
            "FROM retrieval_utility ORDER BY id ASC"
        ).fetchall()
        pending: list[dict[str, Any]] = []
        for r in rows:
            rid = int(r[0])
            cited_val = int(r[4])
            prev = trained_utility.get(str(rid))
            if prev is not None and prev >= cited_val:
                continue
            pending.append(
                {
                    "id": rid,
                    "session_id": str(r[1]),
                    "entity_id": int(r[2]),
                    "entity_name": str(r[3] or ""),
                    "cited": cited_val,
                    "utility_score": float(r[5]),
                    "evaluated_at": str(r[6] or ""),
                }
            )
        return pending
    finally:
        conn.close()


def _index_shadow_pairs_bounded(
    fh: BinaryIO | None,
    max_offset: int,
    target_pairs: set[tuple[str, int]],
) -> dict[tuple[str, int], list[tuple[float | None, str, str, dict[str, Any]]]]:
    """Scan ONLY complete newline-terminated lines strictly before `max_offset` on `fh`.

    Guarantees citation training NEVER reads concurrently appended future lines or
    incomplete lines beyond the prospective scoring watermark.
    Returns (session_id, entity_id) -> list of (shadow_epoch, prompt, client, candidate).
    """
    matched: dict[tuple[str, int], list[tuple[float | None, str, str, dict[str, Any]]]] = {}
    if fh is None or max_offset <= 0 or not target_pairs:
        return matched
    fh.seek(0)
    while fh.tell() < max_offset:
        raw = fh.readline()
        if not raw or fh.tell() > max_offset or not raw.endswith(b"\n"):
            break
        try:
            d = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("status") != "ok":
            continue
        sid = str(d.get("session_id") or "").strip()
        if not sid or sid in TEST_SESSIONS:
            continue
        prompt = str(d.get("prompt") or "")
        client = str(d.get("client") or "unknown")
        shadow_ep = _parse_ts_epoch(d.get("ts"))
        cands_raw = d.get("candidates")
        if not isinstance(cands_raw, list):
            continue
        for cand in cands_raw:
            if not isinstance(cand, dict):
                continue
            eid = _safe_int(cand.get("entity_id"))
            if eid is None:
                continue
            key = (sid, eid)
            if key in target_pairs:
                rank_val = _safe_int(cand.get("rank"), 0)
                safe_cand = {**cand, "rank": rank_val if rank_val is not None else 0}
                matched.setdefault(key, []).append((shadow_ep, prompt, client, safe_cand))
    return matched


def _select_closest_presentation(
    presentations: list[tuple[float | None, str, str, dict[str, Any]]],
    evaluated_at: str,
) -> tuple[str, str, dict[str, Any]] | None:
    """Choose the shadow presentation closest at or before `evaluated_at`.

    Returns `None` if `evaluated_at` is valid and NO presentation occurred at or before
    it, preventing citation feedback from training on a future presentation.
    """
    eval_ep = _parse_ts_epoch(evaluated_at)
    if eval_ep is not None:
        prior = [p for p in presentations if p[0] is not None and p[0] <= eval_ep]
        if not prior:
            return None
        best = max(prior, key=lambda p: p[0] or -1e18)
        return best[1], best[2], best[3]
    best = presentations[-1]
    return best[1], best[2], best[3]


def _compute_dense_policy_proxies(
    valid_cands: list[dict[str, Any]],
    *,
    useful_threshold: float = 0.50,
    s4_dense_gate: float = 0.54,
) -> dict[str, float]:
    """Compute diagnostic dense-policy proxies from `recall_shadow.jsonl` candidates.

    `recall_shadow.py` logs dense Qdrant ranks and a cosine-based `incumbent` flag; it
    does NOT run BM25 fusion (`S2_fused_hybrid`) or strategy injection (`S4_distilled_top1`).
    Therefore these values are strictly diagnostic proxies and MUST NOT be used to train
    Head A substrate weights.
    """
    if not valid_cands:
        return {}
    incumbent = [c for c in valid_cands if c.get("incumbent")]
    # Strictly evaluate incumbent-flagged candidates; never substitute non-incumbent ranks.
    incumbent_useful = 1.0 if any(float(c["p_useful"]) >= useful_threshold for c in incumbent) else 0.0

    top1 = min(valid_cands, key=lambda c: (int(c["rank"]), -float(c["cosine"])))
    any_useful = any(float(c["p_useful"]) >= useful_threshold for c in valid_cands)
    gate_fires = float(top1["cosine"]) >= s4_dense_gate
    if not any_useful:
        dense_top1_gate = 1.0 if (not gate_fires) else 0.0
    else:
        dense_top1_gate = 1.0 if (gate_fires and float(top1["p_useful"]) >= useful_threshold) else 0.0

    return {
        "dense_incumbent_useful": incumbent_useful,
        "dense_top1_high_conf_gate": dense_top1_gate,
    }


def _safe_binary_metrics(y_true: list[float], scores: list[float]) -> tuple[float | None, float | None]:
    if len(y_true) < 4 or len(set(y_true)) < 2:
        return None, None
    from sklearn.metrics import average_precision_score, roc_auc_score

    yt = np.array(y_true, dtype=np.float64)
    sc = np.array(scores, dtype=np.float64)
    return round(float(roc_auc_score(yt, sc)), 4), round(float(average_precision_score(yt, sc)), 4)


def _judge_metrics(prompts: int, y: list[float], owm: list[float], cos: list[float]) -> dict[str, Any]:
    """Prospective quality of the ranker against the labels of ONE judge model."""
    owm_auc, owm_ap = _safe_binary_metrics(y, owm)
    cos_auc, cos_ap = _safe_binary_metrics(y, cos)
    useful = int(sum(y))
    reason = None
    if owm_auc is None:
        reason = (
            f"too few labels to measure: {useful} useful of {len(y)} candidates "
            "(needs 4 or more, with both useful and not useful)"
        )
    return {
        "reason": reason,
        "prompts": prompts,
        "candidates": len(y),
        "useful_candidates": useful,
        "owm_auroc": owm_auc,
        "cosine_auroc": cos_auc,
        "owm_prauc": owm_ap,
        "cosine_prauc": cos_ap,
    }


def _select_reported_judge(by_judge: dict[str, dict[str, Any]], training_judge: str | None) -> dict[str, Any]:
    """Pick the one judge whose numbers the memory status shows, and say which it is.

    Each node logs whatever judge model it runs, so the training filter can name a judge
    that never scored a row here. The training judge wins when it scored candidates;
    otherwise the judge with the most prompts does. Judges are never pooled: their labels
    are not comparable. `reason` is set whenever a quality number is missing.
    """
    scored = {name: block for name, block in by_judge.items() if block["candidates"]}
    if not scored:
        return {
            "judge": None,
            "is_training_judge": False,
            **_judge_metrics(0, [], [], []),
            "reason": "no scored prompts in this node's evaluation log",
        }
    if training_judge in scored:
        judge = str(training_judge)
    else:
        judge = max(sorted(scored), key=lambda name: scored[name]["prompts"])
    # An empty filter means the online update trains on every judge's rows.
    trains = not training_judge or judge == training_judge
    return {"judge": judge, "is_training_judge": trains, **scored[judge]}


def _load_recoverable_state(state_dir: Path) -> tuple[NeuralMemoryController | None, dict[str, Any]]:
    """Load checkpoint and cursor state from the single atomic `.npz` generation first.

    Fails closed if a trained checkpoint exists with NEITHER embedded cursor state NOR
    a legacy `shadow_state.json` sidecar, so trained weights can never replay the log
    from byte 0 as prospective evidence.
    """
    ckpt_path = state_dir / "controller_checkpoint.npz"
    state_path = state_dir / "shadow_state.json"
    if not ckpt_path.is_file():
        return None, {}
    ctrl, meta = NeuralMemoryController.load_with_meta(state_dir)
    embedded = (meta.get("extra_meta") or {}).get("shadow_state")
    if isinstance(embedded, dict) and embedded:
        return ctrl, embedded
    if state_path.is_file():
        legacy = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(legacy, dict) and "shadow_offset" in legacy:
            return ctrl, legacy
    raise RuntimeError(
        f"Checkpoint exists at {ckpt_path} without recoverable cursor state; "
        "refusing to reset shadow_offset to 0 and replay training data as prospective."
    )


def compute_prospective_status(
    state_dir: Path,
    *,
    useful_threshold: float | None = None,
    noise_threshold: float = 0.30,
    model_filter: str | None = None,
) -> dict[str, Any]:
    """Summarize strictly out-of-sample prospective shadow metrics from committed `shadow_eval.jsonl`."""
    eval_path = state_dir / "shadow_eval.jsonl"
    ckpt_path = state_dir / "controller_checkpoint.npz"

    ctrl, state = _load_recoverable_state(state_dir)
    saved_cfg = state.get("config") or {}
    if useful_threshold is None:
        useful_threshold = float(saved_cfg.get("useful_threshold", 0.50))
    if model_filter is None:
        model_filter = saved_cfg.get("model_filter", DEFAULT_MODEL_FILTER)
    telemetry: dict[str, Any] = ctrl.health_telemetry() if ctrl is not None else {}

    y_all, owm_all, cos_all = [], [], []
    y_filt, owm_filt, cos_filt = [], [], []
    judge_rows: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    head_a_latencies: list[float] = []
    prompts_total = 0
    prompts_filtered = 0
    inc_noise_total = 0
    inc_useful_total = 0

    regime_dist: dict[str, int] = {}
    sub_sel_counts: dict[str, int] = {s: 0 for s in SUBSTRATES}
    subs_called_lens: list[int] = []
    s4_strat_hits = 0
    s4_lookups_ran = 0
    proxy_y_filt: dict[str, list[float]] = {
        "dense_incumbent_useful": [],
        "dense_top1_high_conf_gate": [],
    }

    committed_bytes = state.get("eval_log_committed_bytes")
    if eval_path.is_file():
        with eval_path.open("rb") as fh:
            while True:
                if isinstance(committed_bytes, int) and committed_bytes >= 0 and fh.tell() >= committed_bytes:
                    break
                raw_line = fh.readline()
                if not raw_line:
                    break
                if isinstance(committed_bytes, int) and committed_bytes >= 0 and fh.tell() > committed_bytes:
                    break
                try:
                    d = json.loads(raw_line.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                prompts_total += 1
                is_target_model = _model_filter_matches(d.get("model"), model_filter)
                rec_threshold = calibrated_useful_threshold(d.get("model"), default=useful_threshold)
                if is_target_model:
                    prompts_filtered += 1
                jr = judge_rows.setdefault(
                    str(d.get("model") or "unknown"), {"prompts": 0, "y": [], "owm": [], "cos": []}
                )
                jr["prompts"] += 1
                if isinstance(d.get("owm_latency_ms"), (int, float)):
                    latencies.append(float(d["owm_latency_ms"]))
                if isinstance(d.get("head_a_latency_ms"), (int, float)):
                    head_a_latencies.append(float(d["head_a_latency_ms"]))
                reg = str(d.get("regime") or "unknown")
                regime_dist[reg] = regime_dist.get(reg, 0) + 1
                sels = d.get("selected_substrates")
                if isinstance(sels, list):
                    subs_called_lens.append(len(sels))
                    for s in sels:
                        if s in sub_sel_counts:
                            sub_sel_counts[s] += 1
                if d.get("s4_strategy_lookup_ran") is True:
                    s4_lookups_ran += 1
                    if isinstance(d.get("s4_strategy_hit"), dict):
                        s4_strat_hits += 1
                proxies = d.get("dense_policy_proxies")
                if is_target_model and isinstance(proxies, dict):
                    for pname in ("dense_incumbent_useful", "dense_top1_high_conf_gate"):
                        if pname in proxies:
                            proxy_y_filt[pname].append(float(proxies[pname]))
                for c in d.get("candidates") or []:
                    if not isinstance(c, dict):
                        continue
                    pt = c.get("p_teacher")
                    po = c.get("p_owm")
                    cs = c.get("cosine")
                    if pt is None or po is None or cs is None:
                        continue
                    yb = 1.0 if float(pt) >= rec_threshold else 0.0
                    y_all.append(yb)
                    owm_all.append(float(po))
                    cos_all.append(float(cs))
                    jr["y"].append(yb)
                    jr["owm"].append(float(po))
                    jr["cos"].append(float(cs))
                    if is_target_model:
                        y_filt.append(yb)
                        owm_filt.append(float(po))
                        cos_filt.append(float(cs))
                        if c.get("incumbent"):
                            if float(pt) < min(noise_threshold, rec_threshold):
                                inc_noise_total += 1
                            elif float(pt) >= rec_threshold:
                                inc_useful_total += 1

    owm_auc_f, owm_ap_f = _safe_binary_metrics(y_filt, owm_filt)
    cos_auc_f, cos_ap_f = _safe_binary_metrics(y_filt, cos_filt)
    owm_auc_a, owm_ap_a = _safe_binary_metrics(y_all, owm_all)
    cos_auc_a, cos_ap_a = _safe_binary_metrics(y_all, cos_all)
    by_judge = {
        name: _judge_metrics(r["prompts"], r["y"], r["owm"], r["cos"]) for name, r in sorted(judge_rows.items())
    }

    latencies.sort()
    p50_ms = round(latencies[len(latencies) // 2], 4) if latencies else None
    p95_ms = round(latencies[int(len(latencies) * 0.95)], 4) if latencies else None
    head_a_latencies.sort()
    ha_p50 = round(head_a_latencies[len(head_a_latencies) // 2], 4) if head_a_latencies else None
    ha_p95 = round(head_a_latencies[int(len(head_a_latencies) * 0.95)], 4) if head_a_latencies else None

    dense_proxy_eval: dict[str, Any] = {
        "prompts_with_proxies": len(proxy_y_filt["dense_incumbent_useful"]),
        "live_head_a_online_updates": (
            "enabled via substrate_outcomes.jsonl (multi-substrate MCP outcomes; dense-only recall_shadow never trains Head A)"
        ),
        "dense_incumbent_useful_rate": (
            round(float(np.mean(proxy_y_filt["dense_incumbent_useful"])), 4)
            if proxy_y_filt["dense_incumbent_useful"]
            else None
        ),
        "dense_top1_high_conf_gate_rate": (
            round(float(np.mean(proxy_y_filt["dense_top1_high_conf_gate"])), 4)
            if proxy_y_filt["dense_top1_high_conf_gate"]
            else None
        ),
    }

    state_summary = {k: v for k, v in state.items() if k != "seen_eval_keys"}
    state_summary["seen_eval_keys_count"] = len(state.get("seen_eval_keys") or [])

    return {
        "ts": _now_iso(),
        "state_dir": str(state_dir),
        "checkpoint_exists": ckpt_path.is_file(),
        "state": state_summary,
        "prospective_filtered": {
            "model_filter": model_filter,
            "prompts": prompts_filtered,
            "candidates": len(y_filt),
            "positive_rate": round(float(np.mean(y_filt)), 4) if y_filt else None,
            "owm_auroc": owm_auc_f,
            "cosine_auroc": cos_auc_f,
            "auroc_lift": round(owm_auc_f - cos_auc_f, 4) if (owm_auc_f is not None and cos_auc_f is not None) else None,
            "owm_prauc": owm_ap_f,
            "cosine_prauc": cos_ap_f,
            "incumbent_noise_count": inc_noise_total,
            "incumbent_useful_count": inc_useful_total,
        },
        "prospective_reported": _select_reported_judge(by_judge, model_filter),
        "prospective_by_judge": by_judge,
        "prospective_all_models": {
            "prompts": prompts_total,
            "candidates": len(y_all),
            "owm_auroc": owm_auc_a,
            "cosine_auroc": cos_auc_a,
            "owm_prauc": owm_ap_a,
            "cosine_prauc": cos_ap_a,
        },
        "head_a_telemetry": {
            "prompts_routed": prompts_total,
            "regime_distribution": regime_dist,
            "substrate_selection_counts": sub_sel_counts,
            "avg_substrates_called": round(float(np.mean(subs_called_lens)), 3) if subs_called_lens else None,
            "s4_strategy_lookups_ran": s4_lookups_ran,
            "s4_strategy_lookup_coverage": round(s4_lookups_ran / prompts_total, 4) if prompts_total > 0 else None,
            "s4_distilled_strategy_hits": s4_strat_hits,
            "s4_strategy_hit_rate": round(s4_strat_hits / s4_lookups_ran, 4) if s4_lookups_ran > 0 else None,
            "dense_policy_proxy_eval": dense_proxy_eval,
            "latency_ms": {"p50": ha_p50, "p95": ha_p95},
        },
        "latency_ms": {"p50": p50_ms, "p95": p95_ms},
        "controller_telemetry": telemetry,
    }


def _consolidate_head_c_prototypes(
    ctrl: NeuralMemoryController,
    db_path: Path,
    last_entity_id: int,
    *,
    max_entities: int = 200,
) -> tuple[int, int]:
    """Incrementally consolidate live non-CFGI entities into Head C write-surprise prototypes."""
    if not db_path.is_file():
        return last_entity_id, 0
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        has_scope = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_scope'"
            ).fetchone()
        )
        cfgi_names: set[str] = set()
        if has_scope:
            cfgi_names = {
                str(r[0])
                for r in conn.execute(
                    "SELECT entity_name FROM memory_scope WHERE LOWER(scope) = ?", ("cfgi",)
                ).fetchall()
            }
        rows = conn.execute(
            """
            SELECT e.id, e.name, e.entity_type,
                   COALESCE((SELECT o.content FROM observations o WHERE o.entity_id = e.id ORDER BY o.id LIMIT 1), '')
            FROM entities e
            WHERE e.id > ?
              AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
              AND e.archived_at IS NULL
              AND e.superseded_by IS NULL
            ORDER BY e.id ASC
            LIMIT ?
            """,
            (int(last_entity_id), int(max_entities)),
        ).fetchall()
        max_id = int(last_entity_id)
        indexed = 0
        for eid, name, etype, obs in rows:
            eid_i = int(eid)
            max_id = max(max_id, eid_i)
            nm = str(name or "")
            if nm in cfgi_names or "cfgi" in nm.lower():
                continue
            blob = f"{nm} ({etype or ''}): {str(obs or '')[:400]}".strip()
            if len(blob) < 12:
                continue
            ctrl.evaluate_write_surprise(blob, update_prototypes=True)
            indexed += 1
        return max_id, indexed
    except sqlite3.Error:
        return last_entity_id, 0
    finally:
        conn.close()


def _train_head_c_from_citations(
    ctrl: NeuralMemoryController,
    matched_records: list[tuple[dict[str, Any], float]],
    *,
    lr: float = 0.03,
) -> int:
    """Online OWM update for Head C write-utility prior from real citation outcomes."""
    if not matched_records:
        return 0
    feats_list: list[np.ndarray] = []
    y_list: list[float] = []
    for cand_t, cited_val in matched_records:
        blob = f"{cand_t.get('name', '')}: {str(cand_t.get('text') or '')[:300]}".strip()
        if not blob:
            continue
        vec = _hashed_bow(blob, ctrl.bow_dim)
        proto_sim = max((float(np.dot(vec, p)) for p in ctrl.prototypes), default=0.0)
        nn_sim = float(cand_t.get("cosine", proto_sim))
        novelty = max(0.0, min(1.0, 1.0 - max(proto_sim, nn_sim)))
        feats = np.concatenate(
            [vec, np.array([novelty, proto_sim, nn_sim, math.log1p(len(blob)) / 8.0], dtype=np.float32)]
        )
        feats_list.append(feats)
        y_list.append(float(cited_val))
    if not feats_list:
        return 0
    ctrl.head_c_write.step(
        np.stack(feats_list, axis=0),
        np.array(y_list, dtype=np.float32).reshape(-1, 1),
        lr=float(lr),
        loss_type="bce",
        use_owm=True,
        consolidate_projector=True,
    )
    return 1


def _update_head_a_from_substrate_log(
    ctrl: NeuralMemoryController,
    state_dir: Path,
    prev_offset: int,
    prev_inode: int | None,
    *,
    prev_head_sha: str | None = None,
    prev_head_len: int = 0,
    lr: float = 0.015,
    max_events: int = 200,
) -> tuple[int, int, int | None, str | None, int]:
    """Online OWM updates for Head A strictly from real multi-substrate `substrate_outcomes.jsonl`.

    Unlike dense-only `recall_shadow.jsonl`, `substrate_outcomes.jsonl` logs genuine multi-substrate
    execution outcomes from `semantic_recall` (`s1_hits`, `s2_hits`, `s3_hits`, `s4_hit`, `top_rrf`).
    Counterfactual safety: `S3_graph_expanded` is updated ONLY when it was actually selected/executed.
    Returns `(updates_applied, new_offset, cur_inode, cur_head_sha, cur_head_len)`.
    """
    sub_path = state_dir / "substrate_outcomes.jsonl"
    if not sub_path.is_file():
        return 0, prev_offset, prev_inode, prev_head_sha, prev_head_len
    with sub_path.open("rb") as fh:
        lines, new_offset, cur_inode, _ = _read_complete_lines_fd(
            fh,
            prev_offset,
            prev_inode,
            expected_head_sha=prev_head_sha,
            expected_head_len=prev_head_len,
        )
        cur_head_sha, cur_head_len = _fd_head_fingerprint(fh, new_offset)
    if not lines:
        return 0, new_offset, cur_inode, cur_head_sha, cur_head_len
    updates = 0
    for raw in lines[-max_events:]:
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        regime = str(rec.get("regime") or "factual_qa")
        client = str(rec.get("client") or "unknown")
        selected = rec.get("selected_substrates")
        sel_set = set(selected) if isinstance(selected, list) else set()
        s1_hits = int(_safe_int(rec.get("s1_hits"), 0) or 0)
        s2_hits = int(_safe_int(rec.get("s2_hits"), 0) or 0)
        s3_hits = int(_safe_int(rec.get("s3_hits"), 0) or 0)
        s4_hit = bool(rec.get("s4_hit"))
        top_rrf = float(rec.get("top_rrf") or 0.0)
        if not math.isfinite(top_rrf):
            top_rrf = 0.0

        # Privacy-preserving synthetic query key anchored purely on (regime, client); zero raw prompt text.
        ctx_prompt = f"{regime} {client}"
        outcomes: list[tuple[str, float]] = [
            ("S1_bm25", 1.0 if s1_hits > 0 else 0.0),
            ("S2_fused_hybrid", 1.0 if (s2_hits > 0 and top_rrf >= 0.015) else 0.0),
            ("S4_distilled_top1", 1.0 if s4_hit else 0.0),
        ]
        if "S3_graph_expanded" in sel_set:
            outcomes.append(("S3_graph_expanded", 1.0 if s3_hits > 0 else 0.0))

        for sub_name, label in outcomes:
            ctrl.update_substrate_outcome(
                ctx_prompt,
                sub_name,
                label,
                client=client,
                regime=regime,
                lr=float(lr),
                consolidate_projector=True,
                projector_alpha=25.0,
            )
            updates += 1
    return updates, new_offset, cur_inode, cur_head_sha, cur_head_len


def _apply_online_owm_batches(
    ctrl: NeuralMemoryController,
    x_arr: np.ndarray,
    c_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    lr: float,
    batch_size: int,
) -> int:
    if len(x_arr) == 0:
        return 0
    u_in = ctrl._utility_input(x_arr, c_arr)
    y_col = y_arr.reshape(-1, 1).astype(np.float32)
    steps = 0
    for i in range(0, len(u_in), max(1, batch_size)):
        ctrl.head_b_utility.step(
            u_in[i : i + batch_size],
            y_col[i : i + batch_size],
            lr=lr,
            loss_type="bce",
            use_owm=True,
            consolidate_projector=True,
        )
        steps += 1
    return steps


def _last_scorer_run(state_dir: Path, report: dict[str, Any] | None) -> dict[str, Any] | None:
    """What `shadow_status.json` keeps of the scorer: this run's counts, or the stored ones when it did not run."""
    if report is not None:
        return {"ts": _now_iso(), **report}
    try:
        stored = json.loads((state_dir / "shadow_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stored.get("citation_feedback") if isinstance(stored, dict) else None


def _eval_event_key(prompt_sha: str, session_id: str | None, shadow_ts: Any) -> str:
    return f"{prompt_sha}|{session_id or ''}|{str(shadow_ts or '')[:40]}"


def run_cycle(
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    shadow_log: Path = DEFAULT_SHADOW_LOG,
    db_path: Path | None = None,
    ledger_path: Path = DEFAULT_LEDGER,
    transcript_roots: tuple[Path, ...] = cf.DEFAULT_TRANSCRIPT_ROOTS,
    cfg: dict[str, Any] | None = None,
    dry_run: bool = False,
    skip_citation_feedback: bool = False,
) -> dict[str, Any]:
    """Run one atomic shadow-scoring + citation-feedback + online-OWM update cycle."""
    c = {**DEFAULT_CFG, **(cfg or {})}
    db = Path(db_path) if db_path is not None else get_db_path()
    state_dir = Path(state_dir)

    if (state_dir / "SHADOW_OFF").exists():
        return {"ok": True, "skipped": "kill_switch", "state_dir": str(state_dir)}

    if not dry_run:
        state_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = None
    if not dry_run:
        lock_fh = open(state_dir / "shadow_daemon.lock", "w", encoding="utf-8")
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_fh.close()
            return {"ok": True, "skipped": "locked", "state_dir": str(state_dir)}

    shadow_fh: BinaryIO | None = None
    try:
        # 1. Close post-injection citation feedback loop first so new labels are available.
        citation_report: dict[str, Any] | None = None
        if not skip_citation_feedback and ledger_path.is_file() and db.is_file():
            citation_report = cf.evaluate_ledger(
                db_path=db,
                ledger_path=ledger_path,
                transcript_roots=transcript_roots,
                apply=not dry_run,
            )

        state_path = state_dir / "shadow_state.json"
        eval_path = state_dir / "shadow_eval.jsonl"

        if shadow_log.is_file():
            shadow_fh = shadow_log.open("rb")

        existing_ctrl, existing_state = _load_recoverable_state(state_dir)

        # 2. Initial bootstrap (only when no checkpoint exists yet).
        if existing_ctrl is None:
            if shadow_fh is not None:
                lines, eof_offset, inode, _ = _read_complete_lines_fd(shadow_fh, 0, None)
                head_sha, head_len = _fd_head_fingerprint(shadow_fh, eof_offset)
            else:
                lines, eof_offset, inode, head_sha, head_len = [], 0, 0, None, 0
            x_parts, c_parts, y_parts = [], [], []
            seen_keys_list: list[str] = []
            seen_keys_set: set[str] = set()
            max_seen_ts: float | None = None
            boot_prompts = 0
            for line in lines:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or rec.get("status") != "ok":
                    continue
                if str(rec.get("session_id")) in TEST_SESSIONS:
                    continue
                rec_ep = _parse_ts_epoch(rec.get("ts"))
                if rec_ep is not None and (max_seen_ts is None or rec_ep > max_seen_ts):
                    max_seen_ts = rec_ep
                psha = _sanitize_sha(rec.get("prompt_sha"), str(rec.get("prompt") or ""))
                sid = _sanitize_session_id(rec.get("session_id"))
                ekey = _eval_event_key(psha, sid, rec.get("ts"))
                if ekey not in seen_keys_set:
                    seen_keys_set.add(ekey)
                    seen_keys_list.append(ekey)
                if not _model_filter_matches(rec.get("model"), c["model_filter"]):
                    continue
                xp, cp, yp, _, _, _ = _extract_prompt_batch(
                    rec,
                    bow_dim=c["bow_dim"],
                    ctx_dim=c["ctx_dim"],
                    useful_threshold=c["useful_threshold"],
                )
                if len(xp) > 0:
                    x_parts.append(xp)
                    c_parts.append(cp)
                    y_parts.append(yp)
                    boot_prompts += 1

            ctrl = NeuralMemoryController(
                bow_dim=c["bow_dim"],
                ctx_dim=c["ctx_dim"],
                hidden_dim=c["hidden_dim"],
                owm_alpha=c["owm_alpha"],
                owm_beta=c["owm_beta"],
                forget_lambda=c["forget_lambda"],
                seed=c["seed"],
            )
            boot_cands = 0
            if x_parts:
                x_all = np.concatenate(x_parts, axis=0)
                c_all = np.concatenate(c_parts, axis=0)
                y_all = np.concatenate(y_parts, axis=0)
                boot_cands = int(len(x_all))
                ctrl.fit_utility_batch(
                    x_all,
                    c_all,
                    y_all,
                    lr=c["bootstrap_lr"],
                    epochs=c["bootstrap_epochs"],
                    batch_size=c["bootstrap_batch_size"],
                    use_owm=True,
                    consolidate_after=True,
                    seed=c["seed"],
                )

            # Incorporate matched citation outcomes strictly within [0, eof_offset) of open fd.
            trained_utility: dict[str, int] = {}
            util_rows = _fetch_pending_utility_rows(db, trained_utility)
            cit_updates = 0
            cit_unmatched = 0
            max_util_id = 0
            if util_rows:
                target_pairs = {(r["session_id"], r["entity_id"]) for r in util_rows}
                matched_map = _index_shadow_pairs_bounded(shadow_fh, eof_offset, target_pairs)
                cx_list, cc_list, cy_list = [], [], []
                matched_records: list[dict[str, Any]] = []
                for r in util_rows:
                    key = (r["session_id"], r["entity_id"])
                    if key not in matched_map:
                        cit_unmatched += 1
                        continue
                    chosen = _select_closest_presentation(matched_map[key], r["evaluated_at"])
                    if chosen is None:
                        cit_unmatched += 1
                        continue
                    prompt_t, client_t, cand_t = chosen
                    reg_t = classify_regime(prompt_t)
                    cx_list.append(extract_candidate_features(prompt_t, cand_t, bow_dim=c["bow_dim"]))
                    cc_list.append(build_context_vector(client=client_t, regime=reg_t, ctx_dim=c["ctx_dim"]))
                    cy_list.append(float(r["cited"]))
                    matched_records.append(r)
                if cx_list:
                    cit_updates = _apply_online_owm_batches(
                        ctrl,
                        np.stack(cx_list, axis=0),
                        np.stack(cc_list, axis=0),
                        np.array(cy_list, dtype=np.float32),
                        lr=c["online_lr"] * c["citation_lr_multiplier"],
                        batch_size=c["online_batch_size"],
                    )
                    for r in matched_records:
                        trained_utility[str(r["id"])] = int(r["cited"])
                        max_util_id = max(max_util_id, r["id"])

            new_state = {
                "format_version": 2,
                "bootstrapped_at": _now_iso(),
                "last_run_ts": _now_iso(),
                "shadow_inode": inode,
                "shadow_offset": eof_offset,
                "shadow_head_sha256": head_sha,
                "shadow_head_len": head_len,
                "max_seen_shadow_ts_epoch": max_seen_ts,
                "eval_log_committed_bytes": 0,
                "last_utility_id": max_util_id,
                "trained_utility": trained_utility,
                "seen_eval_keys": seen_keys_list[-MAX_SEEN_EVAL_KEYS:],
                "bootstrap_prompts": boot_prompts,
                "bootstrap_candidates": boot_cands,
                "prospective_prompts_scored": 0,
                "prospective_candidates_scored": 0,
                "online_teacher_updates": 0,
                "online_head_a_updates": 0,
                "online_citation_updates": cit_updates,
                "config": c,
            }
            if not dry_run:
                # Publish weights + cursor state atomically in ONE single .npz generation!
                ctrl.save(state_dir, extra_meta={"shadow_state": new_state})
                _atomic_write_json(state_path, new_state, mode=0o600)
                status_payload = compute_prospective_status(
                    state_dir, useful_threshold=c["useful_threshold"], model_filter=c["model_filter"]
                )
                status_payload["citation_feedback"] = _last_scorer_run(state_dir, citation_report)
                _atomic_write_json(state_dir / "shadow_status.json", status_payload, mode=0o600)

            return {
                "ok": True,
                "mode": "dry-run" if dry_run else "apply",
                "action": "bootstrap",
                "bootstrap_prompts": boot_prompts,
                "bootstrap_candidates": boot_cands,
                "citation_feedback": citation_report,
                "online_citation_updates": cit_updates,
                "unmatched_utility_rows": cit_unmatched,
                "shadow_offset": eof_offset,
                "telemetry": ctrl.health_telemetry(),
            }

        # 3. Incremental cycle: STRICT PROSPECTIVE SCORING BEFORE ANY ONLINE UPDATE.
        ctrl = existing_ctrl
        state = existing_state
        saved_cfg = {**c, **(state.get("config") or {})}

        committed_eval_bytes = state.get("eval_log_committed_bytes")
        if not dry_run:
            cur_eval_bytes = _reconcile_eval_log_boundary(
                eval_path, int(committed_eval_bytes) if isinstance(committed_eval_bytes, int) else None
            )
        else:
            cur_eval_bytes = int(eval_path.stat().st_size) if eval_path.is_file() else 0

        prev_offset = int(state.get("shadow_offset", 0))
        prev_inode = state.get("shadow_inode")
        prev_head_sha = state.get("shadow_head_sha256")
        prev_head_len = int(state.get("shadow_head_len", 0) or 0)
        if shadow_fh is not None:
            new_lines, new_offset, cur_inode, rotated = _read_complete_lines_fd(
                shadow_fh,
                prev_offset,
                int(prev_inode) if prev_inode is not None else None,
                expected_head_sha=str(prev_head_sha) if isinstance(prev_head_sha, str) else None,
                expected_head_len=prev_head_len,
            )
            cur_head_sha, cur_head_len = _fd_head_fingerprint(shadow_fh, new_offset)
        else:
            new_lines, new_offset, cur_inode, rotated = [], prev_offset, int(prev_inode or 0), False
            cur_head_sha = str(prev_head_sha) if isinstance(prev_head_sha, str) else None
            cur_head_len = prev_head_len

        prev_max_ts = state.get("max_seen_shadow_ts_epoch")
        max_seen_ts = float(prev_max_ts) if isinstance(prev_max_ts, (int, float)) else None
        seen_keys_list = list(state.get("seen_eval_keys") or [])
        seen_keys_set = set(seen_keys_list)
        eval_rows: list[dict[str, Any]] = []
        tx_parts, tc_parts, ty_parts = [], [], []
        prospective_cands = 0
        malformed_skipped = 0
        duplicates_skipped = 0
        test_rows_skipped = 0
        s4_strategy_hits = 0

        strat_ro_conn: sqlite3.Connection | None = None
        if db.is_file():
            strat_ro_conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10)

        try:
            for line in new_lines:
                try:
                    rec = json.loads(line)
                except ValueError:
                    malformed_skipped += 1
                    continue
                if not isinstance(rec, dict):
                    malformed_skipped += 1
                    continue
                if rec.get("status") != "ok":
                    continue
                if str(rec.get("session_id")) in TEST_SESSIONS:
                    test_rows_skipped += 1
                    continue

                prompt_text = str(rec.get("prompt") or "")
                psha = _sanitize_sha(rec.get("prompt_sha"), prompt_text)
                sid = _sanitize_session_id(rec.get("session_id"))
                ekey = _eval_event_key(psha, sid, rec.get("ts"))
                rec_ep = _parse_ts_epoch(rec.get("ts"))
                # Prevent replay after log rotation even for events older than the 10k key ring.
                if ekey in seen_keys_set or (
                    rotated
                    and prev_max_ts is not None
                    and rec_ep is not None
                    and rec_ep < float(prev_max_ts) - 60.0
                ):
                    duplicates_skipped += 1
                    continue
                if rec_ep is not None and (max_seen_ts is None or rec_ep > max_seen_ts):
                    max_seen_ts = rec_ep

                xp, cp, yp, valid_cands, client, regime = _extract_prompt_batch(
                    rec,
                    bow_dim=ctrl.bow_dim,
                    ctx_dim=ctrl.ctx_dim,
                    useful_threshold=saved_cfg["useful_threshold"],
                )
                if len(xp) == 0:
                    continue

                t0 = time.perf_counter()
                route = ctrl.route_query(prompt_text, client=client, regime=regime)
                p_owm = ctrl.score_candidates_batch(xp, cp)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)

                s4_lookup_ran = strat_ro_conn is not None
                s4_hit_meta: dict[str, Any] | None = None
                if strat_ro_conn is not None:
                    strat_hit = retrieve_top1_strategy(strat_ro_conn, prompt_text)
                    if strat_hit is not None:
                        s4_strategy_hits += 1
                        s4_hit_meta = {
                            "strategy_id": int(strat_hit["strategy_id"]),
                            "signature_key": str(strat_hit["signature_key"]),
                            "domain": str(strat_hit["domain"]),
                            "score": float(strat_hit["score"]),
                            "confidence": float(strat_hit["confidence"]),
                        }

                dense_proxies = _compute_dense_policy_proxies(
                    valid_cands,
                    useful_threshold=calibrated_useful_threshold(
                        rec.get("model"), default=saved_cfg["useful_threshold"]
                    ),
                    s4_dense_gate=float(saved_cfg.get("s4_dense_gate", 0.54)),
                )

                scored_cands = []
                for cand, prob in zip(valid_cands, p_owm.tolist()):
                    scored_cands.append(
                        {
                            "entity_id": _safe_int(cand.get("entity_id")),
                            "rank": int(cand["rank"]),
                            "cosine": round(float(cand["cosine"]), 4),
                            "incumbent": bool(cand.get("incumbent")),
                            "p_teacher": round(float(cand["p_useful"]), 4),
                            "p_owm": round(float(prob), 4),
                        }
                    )
                prospective_cands += len(scored_cands)
                seen_keys_set.add(ekey)
                seen_keys_list.append(ekey)

                # Privacy: omit raw prompt text AND candidate names; validate identifiers.
                eval_rows.append(
                    {
                        "ts": _now_iso(),
                        "shadow_ts": str(rec.get("ts") or "")[:40] or None,
                        "prompt_sha": psha,
                        "session_id": sid,
                        "client": client if client in ("claude", "codex", "antigravity", "unknown") else "unknown",
                        "model": str(rec.get("model") or "unknown")[:64],
                        "regime": route.regime,
                        "k_cap": route.k_cap,
                        "selected_substrates": route.selected_substrates,
                        "substrate_probs": route.substrate_probs,
                        "head_a_latency_ms": route.latency_ms,
                        "s4_strategy_lookup_ran": s4_lookup_ran,
                        "s4_strategy_hit": s4_hit_meta,
                        "dense_policy_proxies": dense_proxies,
                        "owm_latency_ms": lat_ms,
                        "head_b_spare_rank_before": round(ctrl.head_b_utility.spare_rank_ratio(), 4),
                        "candidates": scored_cands,
                    }
                )

                if _model_filter_matches(rec.get("model"), saved_cfg["model_filter"]):
                    tx_parts.append(xp)
                    tc_parts.append(cp)
                    ty_parts.append(yp)
        finally:
            if strat_ro_conn is not None:
                strat_ro_conn.close()

        # 4a. Online OWM update for Head B from newly scored teacher labels (AFTER prospective eval).
        # Head A is intentionally NOT updated from recall_shadow.jsonl because the producer logs
        # dense Qdrant candidates only, not counterfactual BM25/graph/strategy outcomes.
        teacher_steps = 0
        teacher_cands = 0
        if tx_parts:
            tx = np.concatenate(tx_parts, axis=0)
            tc = np.concatenate(tc_parts, axis=0)
            ty = np.concatenate(ty_parts, axis=0)
            teacher_cands = int(len(tx))
            teacher_steps = _apply_online_owm_batches(
                ctrl,
                tx,
                tc,
                ty,
                lr=saved_cfg["online_lr"],
                batch_size=saved_cfg["online_batch_size"],
            )
        # 4a-bis. Online OWM update for Head A strictly from real multi-substrate `substrate_outcomes.jsonl`
        # (never from dense-only `recall_shadow.jsonl`, preserving counterfactual validity).
        prev_sub_offset = int(state.get("substrate_log_offset", 0))
        prev_sub_inode = state.get("substrate_log_inode")
        prev_sub_head_sha = state.get("substrate_log_head_sha256")
        prev_sub_head_len = int(state.get("substrate_log_head_len", 0) or 0)
        (
            head_a_steps,
            new_sub_offset,
            new_sub_inode,
            new_sub_head_sha,
            new_sub_head_len,
        ) = _update_head_a_from_substrate_log(
            ctrl,
            state_dir,
            prev_sub_offset,
            prev_sub_inode,
            prev_head_sha=str(prev_sub_head_sha) if isinstance(prev_sub_head_sha, str) else None,
            prev_head_len=prev_sub_head_len,
            lr=saved_cfg["head_a_online_lr"],
        )

        # 4b. Online OWM update from citation outcomes strictly bounded by [0, new_offset) on open fd.
        last_util_id = int(state.get("last_utility_id", 0))
        trained_utility = {str(k): int(v) for k, v in (state.get("trained_utility") or {}).items()}
        new_util_rows = _fetch_pending_utility_rows(db, trained_utility)
        cit_steps = 0
        cit_matched = 0
        cit_unmatched = 0
        new_max_util_id = last_util_id
        if new_util_rows:
            target_pairs = {(r["session_id"], r["entity_id"]) for r in new_util_rows}
            matched_map = _index_shadow_pairs_bounded(shadow_fh, new_offset, target_pairs)
            cx_list, cc_list, cy_list = [], [], []
            matched_records = []
            head_c_pairs: list[tuple[dict[str, Any], float]] = []
            for r in new_util_rows:
                key = (r["session_id"], r["entity_id"])
                if key not in matched_map:
                    # Do NOT mark unmatched rows as trained; retry if their shadow event arrives later.
                    cit_unmatched += 1
                    continue
                chosen = _select_closest_presentation(matched_map[key], r["evaluated_at"])
                if chosen is None:
                    # Never train on a future presentation after evaluated_at; leave pending.
                    cit_unmatched += 1
                    continue
                prompt_t, client_t, cand_t = chosen
                reg_t = classify_regime(prompt_t)
                cx_list.append(extract_candidate_features(prompt_t, cand_t, bow_dim=ctrl.bow_dim))
                cc_list.append(build_context_vector(client=client_t, regime=reg_t, ctx_dim=ctrl.ctx_dim))
                cy_list.append(float(r["cited"]))
                matched_records.append(r)
                head_c_pairs.append((cand_t, float(r["cited"])))
            head_c_cit_steps = 0
            if cx_list:
                cit_matched = len(cx_list)
                cit_steps = _apply_online_owm_batches(
                    ctrl,
                    np.stack(cx_list, axis=0),
                    np.stack(cc_list, axis=0),
                    np.array(cy_list, dtype=np.float32),
                    lr=saved_cfg["online_lr"] * saved_cfg["citation_lr_multiplier"],
                    batch_size=saved_cfg["online_batch_size"],
                )
                head_c_cit_steps = _train_head_c_from_citations(
                    ctrl, head_c_pairs, lr=saved_cfg["online_lr"]
                )
                for r in matched_records:
                    trained_utility[str(r["id"])] = int(r["cited"])
                    new_max_util_id = max(new_max_util_id, r["id"])
        else:
            head_c_cit_steps = 0

        # 4c. Incremental Head C write-surprise prototype consolidation over live non-CFGI entities.
        prev_hc_id = int(state.get("last_head_c_entity_id", 0))
        new_hc_id, hc_indexed = _consolidate_head_c_prototypes(ctrl, db, prev_hc_id, max_entities=200)

        # 5. Append eval rows (fsynced), then publish weights + cursor + committed eval byte boundary
        # atomically in ONE `.npz` generation so a mid-write crash cleanly truncates uncommitted tails.
        new_eval_bytes = cur_eval_bytes
        if not dry_run and eval_rows:
            new_eval_bytes = _append_jsonl_private(eval_path, eval_rows)

        updated_state = {
            **state,
            "format_version": 2,
            "last_run_ts": _now_iso(),
            "shadow_inode": cur_inode,
            "shadow_offset": new_offset,
            "shadow_head_sha256": cur_head_sha,
            "shadow_head_len": cur_head_len,
            "max_seen_shadow_ts_epoch": max_seen_ts,
            "eval_log_committed_bytes": new_eval_bytes,
            "last_utility_id": new_max_util_id,
            "trained_utility": trained_utility,
            "seen_eval_keys": seen_keys_list[-MAX_SEEN_EVAL_KEYS:],
            "prospective_prompts_scored": int(state.get("prospective_prompts_scored", 0)) + len(eval_rows),
            "prospective_candidates_scored": int(state.get("prospective_candidates_scored", 0)) + prospective_cands,
            "online_teacher_updates": int(state.get("online_teacher_updates", 0)) + teacher_steps,
            "online_head_a_updates": int(state.get("online_head_a_updates", 0)) + head_a_steps,
            "substrate_log_offset": new_sub_offset,
            "substrate_log_inode": new_sub_inode,
            "substrate_log_head_sha256": new_sub_head_sha,
            "substrate_log_head_len": new_sub_head_len,
            "online_citation_updates": int(state.get("online_citation_updates", 0)) + cit_steps,
            "online_head_c_updates": int(state.get("online_head_c_updates", 0)) + head_c_cit_steps,
            "last_head_c_entity_id": new_hc_id,
            "head_c_entities_indexed": int(state.get("head_c_entities_indexed", 0)) + hc_indexed,
            "config": saved_cfg,
        }

        state_changed = bool(
            eval_rows
            or teacher_steps > 0
            or head_a_steps > 0
            or new_sub_offset != prev_sub_offset
            or new_sub_inode != prev_sub_inode
            or new_sub_head_sha != prev_sub_head_sha
            or new_sub_head_len != prev_sub_head_len
            or cit_steps > 0
            or head_c_cit_steps > 0
            or hc_indexed > 0
            or new_hc_id != prev_hc_id
            or new_offset != prev_offset
            or cur_inode != prev_inode
            or cur_head_sha != prev_head_sha
            or cur_head_len != prev_head_len
            or new_eval_bytes != committed_eval_bytes
            or state.get("format_version") != 2
        )
        if not dry_run:
            if state_changed:
                ctrl.save(state_dir, extra_meta={"shadow_state": updated_state})
            _atomic_write_json(state_path, updated_state, mode=0o600)
            status_payload = compute_prospective_status(
                state_dir,
                useful_threshold=saved_cfg["useful_threshold"],
                model_filter=saved_cfg["model_filter"],
            )
            status_payload["citation_feedback"] = _last_scorer_run(state_dir, citation_report)
            _atomic_write_json(state_dir / "shadow_status.json", status_payload, mode=0o600)

        return {
            "ok": True,
            "mode": "dry-run" if dry_run else "apply",
            "action": "incremental",
            "new_lines_read": len(new_lines),
            "malformed_skipped": malformed_skipped,
            "duplicates_skipped": duplicates_skipped,
            "test_rows_skipped": test_rows_skipped,
            "prospective_prompts_scored": len(eval_rows),
            "prospective_candidates_scored": prospective_cands,
            "online_teacher_candidates": teacher_cands,
            "online_teacher_steps": teacher_steps,
            "online_head_a_steps": head_a_steps,
            "s4_strategy_hits": s4_strategy_hits,
            "online_citation_matched": cit_matched,
            "online_citation_unmatched": cit_unmatched,
            "online_citation_steps": cit_steps,
            "online_head_c_steps": head_c_cit_steps,
            "head_c_entities_indexed": hc_indexed,
            "citation_feedback": citation_report,
            "shadow_offset": new_offset,
            "telemetry": ctrl.health_telemetry(),
        }
    finally:
        if shadow_fh is not None:
            shadow_fh.close()
        if lock_fh is not None:
            lock_fh.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default=os.environ.get("EM_NEURAL_STATE_DIR", str(DEFAULT_STATE_DIR)))
    ap.add_argument("--shadow-log", default=os.environ.get("EM_SHADOW_LOG", str(DEFAULT_SHADOW_LOG)))
    ap.add_argument("--db", default=os.environ.get("ENHANCED_MEMORY_DB_PATH", str(get_db_path())))
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--dry-run", action="store_true", help="score without writing checkpoint or state")
    ap.add_argument("--status", action="store_true", help="print prospective evaluation summary and exit")
    ap.add_argument("--skip-citation-feedback", action="store_true")
    ap.add_argument(
        "--model-filter",
        default=os.environ.get("EM_SHADOW_MODEL_FILTER"),
        help="optional teacher model filter (single or comma-separated names)",
    )
    args = ap.parse_args(argv)

    sdir = Path(args.state_dir).expanduser()
    if args.status:
        rep = compute_prospective_status(sdir, model_filter=args.model_filter)
        print(json.dumps(rep, indent=2, allow_nan=False))
        return 0

    cfg_override = {"model_filter": args.model_filter} if args.model_filter is not None else None
    rep = run_cycle(
        state_dir=sdir,
        shadow_log=Path(args.shadow_log).expanduser(),
        db_path=Path(args.db).expanduser(),
        ledger_path=Path(args.ledger).expanduser(),
        cfg=cfg_override,
        dry_run=args.dry_run,
        skip_citation_feedback=args.skip_citation_feedback,
    )
    print(json.dumps(rep, indent=2, allow_nan=False))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
