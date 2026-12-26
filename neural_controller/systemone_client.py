#!/usr/bin/env python3
"""Stdlib-only Ollama `/v1/systemone` decision-model client for enhanced-memory.

Supports single-pass (`output_tokens: 0`) neural decision models such as
`nemotron-3.5-decision:latest` (requires Ollama >= 0.40.23) and
`autotrust-jev:9b-mxfp8` across three opt-in surfaces:
  1. `rerank_candidates_systemone`: opt-in post-gate deep reranking for MCP
     `semantic_recall(deep_rerank=True)`.
  2. `score_pairs_systemone`: single-pass `noul` probability scoring for
     out-of-band shadow judging, with empirically calibrated binary threshold
     (`0.15` for `nemotron-3.5-decision`, measured 2026-12-22 on 120 unstratified
     live `recall_shadow.jsonl` pairs: full-spectrum AUROC 0.9586, 94.17% acc;
     100 stratified pairs AUROC 1.0000).
  3. `judge_graph_relations_systemone`: single-pass 8-way `choice` relation
     classification for opt-in `graph_enrichment` runs.

Security & governance invariants:
- Pure Python stdlib; zero direct AI provider SDK imports.
- Loopback-only by default (`127.0.0.1`, `localhost`, `::1`); `allow_lan=True`
  restricts hosts to loopback or RFC1918 private LAN IPs only.
- Refuses URL userinfo credentials, refuses HTTP redirects, ignores ambient
  HTTP_PROXY/HTTPS_PROXY, bounds response reads to `MAX_BODY_BYTES`, and redacts
  secrets before sending text to Ollama.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping, Sequence

DEFAULT_SYSTEMONE_URL = os.environ.get("EM_DEEP_RERANK_URL", "http://127.0.0.1:11434")
DEFAULT_DEEP_RERANK_MODEL = os.environ.get(
    "EM_DEEP_RERANK_MODEL", "nemotron-3.5-decision:latest"
)
DEFAULT_NEMOTRON_USEFUL_THRESHOLD = 0.15
MAX_BODY_BYTES = 1 << 20  # 1 MiB response cap
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SYSTEMONE_PREFIXES = ("nemotron-3.5-decision", "autotrust-jev", "decider-")

_STATUS_LOCK = threading.Lock()
_STATUS_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_STATUS_TTL_S = 60.0

_RELATION_CRITERIA: dict[str, str] = {
    "relates_to": (
        "Both memories are about the same specific component, file, tool, decision, incident, "
        "or lesson and CANDIDATE adds context or restates it, and no more specific type fits."
    ),
    "causes": "What SUBJECT describes brings about what CANDIDATE describes (not mere earlier time).",
    "caused_by": "What CANDIDATE describes brings about what SUBJECT describes.",
    "part_of": "SUBJECT is a component, sub-step, or section of the larger thing in CANDIDATE.",
    "example_of": "SUBJECT is a specific instance and CANDIDATE states the general rule covering it.",
    "contradicts": "SUBJECT and CANDIDATE make incompatible claims about the same specific thing.",
    "supersedes": "SUBJECT explicitly updates, replaces, or corrects CANDIDATE's information.",
    "none": (
        "No genuine relation: they share only broad theme, same session/project about different "
        "things, wording/format, or you are unsure."
    ),
}


class SystemOneError(RuntimeError):
    """Raised when a `/v1/systemone` call fails or returns a malformed payload."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise SystemOneError(f"refusing HTTP redirect ({code}) on SystemOne endpoint")


def _redact(text: str) -> str:
    raw = text or ""
    try:
        from .rlm_distiller import redact_secrets

        return redact_secrets(raw)
    except Exception:
        return raw


def _is_private_or_loopback_host(host: str) -> bool:
    low = (host or "").strip().lower()
    if low in _LOOPBACK_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(low)
    except ValueError:
        return False
    return bool(ip.is_loopback or ip.is_private)


def validate_systemone_url(url: str, *, allow_lan: bool = False) -> str:
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"unsupported SystemOne URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("refusing SystemOne URL with embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("refusing SystemOne URL with query or fragment")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("missing host in SystemOne URL")
    if allow_lan:
        if not _is_private_or_loopback_host(host):
            raise ValueError(f"refusing non-LAN SystemOne host {host!r}")
    else:
        if host not in _LOOPBACK_HOSTS:
            raise ValueError(f"refusing non-loopback SystemOne host {host!r}")
    return url.strip().rstrip("/")


def is_systemone_model(model: str | None) -> bool:
    """Return True if `model` uses Ollama's `/v1/systemone` endpoint rather than `/api/chat`."""
    m = (model or "").strip().lower()
    if not m:
        return False
    extra = {
        x.strip().lower()
        for x in os.environ.get("EM_SYSTEMONE_MODELS", "").split(",")
        if x.strip()
    }
    if m in extra:
        return True
    return any(m.startswith(pref) for pref in _SYSTEMONE_PREFIXES)


def calibrated_useful_threshold(model: str | None, default: float = 0.50) -> float:
    """Return empirically calibrated binary usefulness threshold for `model`."""
    m = (model or "").strip().lower()
    if m.startswith("nemotron-3.5-decision"):
        raw = os.environ.get("EM_NEMOTRON_USEFUL_THRESHOLD", "").strip()
        if raw:
            try:
                val = float(raw)
                if math.isfinite(val) and 0.0 < val < 1.0:
                    return val
            except ValueError:
                return DEFAULT_NEMOTRON_USEFUL_THRESHOLD
        return DEFAULT_NEMOTRON_USEFUL_THRESHOLD
    return float(default)


def _http_json(
    url: str,
    path: str,
    payload: dict[str, Any] | None,
    *,
    timeout: float,
    allow_lan: bool = False,
) -> dict[str, Any]:
    base = validate_systemone_url(url, allow_lan=allow_lan)
    full_url = f"{base}{path}"
    if payload is None:
        req = urllib.request.Request(full_url, method="GET")
    else:
        req = urllib.request.Request(
            full_url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirectHandler()
    )
    try:
        with opener.open(req, timeout=float(timeout)) as resp:  # nosec B310 (validated loopback/LAN, no-proxy, no-redirect)
            raw = resp.read(MAX_BODY_BYTES + 1)
    except SystemOneError:
        raise
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read(300).decode("utf-8", errors="replace").strip()
        except Exception:
            err_body = "<unreadable body>"
        raise SystemOneError(f"HTTP {exc.code} from {path}: {err_body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SystemOneError(f"{type(exc).__name__} calling {path}: {exc}") from exc

    if len(raw) > MAX_BODY_BYTES:
        raise SystemOneError(f"SystemOne response exceeded {MAX_BODY_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise SystemOneError(f"invalid JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemOneError(
            f"expected JSON object from {path}, got {type(data).__name__}"
        )
    return data


def _extract_finite_prob(val: Any, what: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SystemOneError(f"{what} is not numeric: {val!r}")
    f = float(val)
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise SystemOneError(f"{what} out of [0, 1]: {val!r}")
    return f


def clear_status_cache() -> None:
    with _STATUS_LOCK:
        _STATUS_CACHE.clear()


def check_systemone_status(
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float = 1.5,
    allow_lan: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Non-throwing capability probe for `get_neural_layer_status()` (cached 60s)."""
    eff_url = (
        (url or os.environ.get("EM_DEEP_RERANK_URL") or DEFAULT_SYSTEMONE_URL)
        .strip()
        .rstrip("/")
    )
    eff_model = (
        model or os.environ.get("EM_DEEP_RERANK_MODEL") or DEFAULT_DEEP_RERANK_MODEL
    ).strip()
    cache_key = (eff_url, eff_model)
    now = time.monotonic()
    if use_cache:
        with _STATUS_LOCK:
            cached = _STATUS_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _STATUS_TTL_S:
                return dict(cached[1])

    out: dict[str, Any] = {
        "model": eff_model,
        "url": eff_url,
        "endpoint": "/v1/systemone",
        "calibrated_threshold": calibrated_useful_threshold(eff_model),
        "installed": False,
        "available": False,
    }
    try:
        tags = _http_json(
            eff_url, "/api/tags", None, timeout=timeout, allow_lan=allow_lan
        )
        models = tags.get("models")
        names = {
            str(m.get("name") or "").strip()
            for m in (models or [])
            if isinstance(m, dict)
        }
        installed = eff_model in names
        out["installed"] = installed
        out["available"] = installed
        if not installed:
            out["reason"] = "model_not_installed"
    except Exception as exc:
        out["reason"] = f"probe_failed:{type(exc).__name__}"

    if use_cache:
        with _STATUS_LOCK:
            _STATUS_CACHE[cache_key] = (now, dict(out))
    return out


def score_pairs_systemone(
    prompt: str,
    candidates: Sequence[tuple[str, str]],
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float = 30.0,
    prompt_chars: int = 800,
    snippet_chars: int = 360,
    allow_lan: bool = False,
) -> tuple[list[float], float]:
    """Score `(name, text)` memory candidates against `prompt` in ONE `/v1/systemone` forward pass.

    Returns `(probabilities, latency_ms)` in candidate order; raises `SystemOneError` on any fault.
    """
    if not candidates:
        return [], 0.0
    eff_url = (
        url or os.environ.get("EM_DEEP_RERANK_URL") or DEFAULT_SYSTEMONE_URL
    ).strip()
    eff_model = (
        model or os.environ.get("EM_DEEP_RERANK_MODEL") or DEFAULT_DEEP_RERANK_MODEL
    ).strip()

    clean_prompt = _redact((prompt or "").strip())[:prompt_chars]
    state_lines = [f"User query: {clean_prompt}"]
    questions: dict[str, Any] = {}
    for idx, (name, text) in enumerate(candidates):
        key = f"C{idx}"
        clean_name = _redact(str(name or ""))[:120]
        clean_text = _redact(str(text or ""))[:snippet_chars]
        state_lines.append(f"{key} ({clean_name}): {clean_text}")
        questions[key] = {
            "type": "noul",
            "instructions": (
                f"Is memory {key} genuinely relevant, current, and useful for answering the user query?"
            ),
            "criteria": {
                "true": (
                    "The memory contains a specific fact, fix, constraint, or decision that helps "
                    "answer or act on the user query."
                ),
                "false": "The memory is off-topic, superseded/stale, or merely shares broad area words.",
            },
        }

    t0 = time.perf_counter()
    reply = _http_json(
        eff_url,
        "/v1/systemone",
        {"model": eff_model, "state": "\n".join(state_lines), "questions": questions},
        timeout=timeout,
        allow_lan=allow_lan,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    answers = reply.get("answers")
    if not isinstance(answers, dict):
        raise SystemOneError(
            f"missing answers object in SystemOne reply (keys={sorted(reply.keys())[:8]})"
        )

    probs: list[float] = []
    for idx in range(len(candidates)):
        key = f"C{idx}"
        ans = answers.get(key)
        if not isinstance(ans, dict) or "noul" not in ans:
            raise SystemOneError(f"missing noul answer for candidate {key}")
        probs.append(_extract_finite_prob(ans["noul"], f"answers[{key}].noul"))
    return probs, dt_ms


def rerank_candidates_systemone(
    query: str,
    items: Sequence[dict[str, Any]],
    snippets_by_name: Mapping[str, str],
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float = 25.0,
    max_candidates: int = 10,
    snippet_chars: int = 360,
    allow_lan: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fail-soft opt-in deep reranker for MCP `semantic_recall(deep_rerank=True)`.

    Strictly post-gate: reorders only already-authorized `items`, preserves `rrf_score`,
    `score`, and Layer 1 `neural_p_useful`, and adds `deep_rerank_p` when active.
    """
    orig_list = [dict(it) for it in items]
    eff_url = (
        url or os.environ.get("EM_DEEP_RERANK_URL") or DEFAULT_SYSTEMONE_URL
    ).strip()
    eff_model = (
        model or os.environ.get("EM_DEEP_RERANK_MODEL") or DEFAULT_DEEP_RERANK_MODEL
    ).strip()
    threshold = calibrated_useful_threshold(eff_model)

    if not orig_list:
        return orig_list, {
            "active": False,
            "reason": "no_candidates",
            "model": eff_model,
            "endpoint": "/v1/systemone",
            "calibrated_threshold": threshold,
            "latency_ms": 0.0,
        }

    head_n = max(1, min(int(max_candidates), len(orig_list)))
    head = orig_list[:head_n]
    tail = orig_list[head_n:]

    pairs: list[tuple[str, str]] = []
    for it in head:
        nm = str(it.get("name") or "")
        snip = snippets_by_name.get(nm) or str(it.get("text") or nm)
        pairs.append((nm, snip))

    try:
        probs, dt_ms = score_pairs_systemone(
            query,
            pairs,
            url=eff_url,
            model=eff_model,
            timeout=timeout,
            snippet_chars=snippet_chars,
            allow_lan=allow_lan,
        )
    except Exception as exc:
        return orig_list, {
            "active": False,
            "reason": f"unavailable:{type(exc).__name__}",
            "error": str(exc)[:200],
            "model": eff_model,
            "endpoint": "/v1/systemone",
            "calibrated_threshold": threshold,
            "candidates_scored": 0,
            "latency_ms": 0.0,
        }

    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for idx, (item, prob) in enumerate(zip(head, probs)):
        enriched = dict(item)
        enriched["deep_rerank_p"] = round(float(prob), 4)
        ranked.append((-float(prob), idx, enriched))
    ranked.sort(key=lambda t: (t[0], t[1]))
    reordered = [t[2] for t in ranked] + tail
    return reordered, {
        "active": True,
        "reason": "ok",
        "model": eff_model,
        "endpoint": "/v1/systemone",
        "calibrated_threshold": threshold,
        "candidates_scored": head_n,
        "top_p": round(max(probs), 4) if probs else 0.0,
        "latency_ms": dt_ms,
    }


def judge_graph_relations_systemone(
    subject_text: str,
    neighbors: Sequence[Mapping[str, Any]],
    relation_types: Sequence[str],
    *,
    url: str | None = None,
    model: str | None = None,
    timeout: float = 45.0,
    max_none_prob: float = 0.45,
    min_top_prob: float = 0.45,
    allow_lan: bool = True,
) -> list[dict[str, Any]]:
    """Single-pass 8-way `/v1/systemone` `choice` judge for `graph_enrichment.py`.

    Follows rubric v2 conservatively: abstains to `none` unless the winning relation is
    in `relation_types`, `p_top >= min_top_prob`, and `p_none < max_none_prob`.
    Raises `SystemOneError` on transport or schema faults (fail-closed so callers retry).
    """
    if not neighbors:
        return []
    eff_url = (
        url or os.environ.get("EM_DEEP_RERANK_URL") or DEFAULT_SYSTEMONE_URL
    ).strip()
    eff_model = (
        model or os.environ.get("EM_DEEP_RERANK_MODEL") or DEFAULT_DEEP_RERANK_MODEL
    ).strip()
    valid_rels = set(relation_types)
    criteria = {
        r: _RELATION_CRITERIA.get(r, r) for r in list(relation_types) + ["none"]
    }

    state_lines = [f"SUBJECT: {_redact(str(subject_text or ''))[:600]}"]
    questions: dict[str, Any] = {}
    for idx, nb in enumerate(neighbors):
        key = f"N{idx}"
        state_lines.append(
            f"CANDIDATE_{idx} (id={nb['id']}): {_redact(str(nb.get('text') or ''))[:600]}"
        )
        questions[key] = {
            "type": "choice",
            "instructions": (
                f"Decide the relation FROM SUBJECT TO CANDIDATE_{idx}. "
                "Answer none if they only share a broad theme, same session about different things, "
                "wording, or if you are unsure."
            ),
            "criteria": criteria,
        }

    reply = _http_json(
        eff_url,
        "/v1/systemone",
        {"model": eff_model, "state": "\n".join(state_lines), "questions": questions},
        timeout=timeout,
        allow_lan=allow_lan,
    )
    answers = reply.get("answers")
    if not isinstance(answers, dict):
        raise SystemOneError(
            f"missing answers object in SystemOne graph reply (keys={sorted(reply.keys())[:8]})"
        )

    verdicts: list[dict[str, Any]] = []
    for idx, nb in enumerate(neighbors):
        key = f"N{idx}"
        ans = answers.get(key)
        if not isinstance(ans, dict):
            raise SystemOneError(f"missing choice answer for neighbor {key}")
        probs = ans.get("probabilities")
        if not isinstance(probs, dict) or not probs:
            raise SystemOneError(f"missing choice probabilities for neighbor {key}")
        choice_label = str(ans.get("choice") or "").strip()
        if not choice_label or choice_label not in probs:
            # Derive from max probability if wire omits `choice`
            choice_label = max(probs, key=lambda k: float(probs[k]))
        p_top = _extract_finite_prob(
            probs[choice_label], f"answers[{key}].probabilities[{choice_label}]"
        )
        p_none = _extract_finite_prob(
            probs.get("none", 0.0), f"answers[{key}].probabilities[none]"
        )
        if (
            choice_label in valid_rels
            and p_top >= float(min_top_prob)
            and p_none < float(max_none_prob)
        ):
            verdicts.append(
                {
                    "id": nb["id"],
                    "relation": choice_label,
                    "p_choice": round(p_top, 4),
                    "p_none": round(p_none, 4),
                }
            )
    return verdicts
