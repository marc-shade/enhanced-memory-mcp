#!/usr/bin/env python3
"""Privacy-gated Text + Worked QA dataset builder for Layer 3 SDFT / Norm-Layer WSS.

Grounded in Shenfeld et al. (arXiv:2601.19897): consolidating new knowledge into model
weights via SDFT requires `Text + Worked QA` pairs (89% strict accuracy vs 75% text-only).

Hard Safety & Privacy Invariants:
- Reads ONLY `entity_visibility.visibility IN ('cluster', 'public')` non-archived,
  non-superseded `auto_memory/*` entities plus active `distilled_strategies`.
- NEVER reads `visibility = 'private'` or untagged entities (enforced in SQL + audit check).
- NEVER reads CFGI-related content or the sealed held-out `evals/memory_recall` test split.
- Scrubs secrets via `rlm_distiller.redact_secrets()` and rejects any text still matching
  credential / high-entropy token patterns before synthesis or disk write (mode `0600`).
- Zero direct AI provider SDK imports: synthesis uses local loopback Ollama HTTP only
  (with redirect blocking) or deterministic `--no-llm` extraction for offline testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_paths import get_db_path  # noqa: E402
from neural_controller.rlm_distiller import (  # noqa: E402
    _NoRedirectHandler,
    _validate_loopback_url,
    redact_secrets,
)

DEFAULT_OLLAMA_URL = os.environ.get("EM_LAYER3_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_SYNTH_MODEL = os.environ.get("EM_LAYER3_SYNTH_MODEL", "qwen2.5-coder:latest")
DEFAULT_OUT_DIR = (
    Path(os.environ.get("MEMORY_WORK_TMP", str(Path.home() / "work-tmp"))).expanduser()
    / "em-layer3"
    / "dataset"
)

# Hard personal-node boundary: never bake work-laptop / CFGI records into personal weights.
_CFGI_BLOCK_RE = re.compile(r"(?i)\bcfgi\b")
# Residual secret check applied AFTER redact_secrets() to fail closed on any unredacted credential.
_RESIDUAL_SECRET_RE = re.compile(
    r"(?:-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{16,})\b)"
)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n?", re.DOTALL)


@dataclass
class CuratedSource:
    source_id: str
    source_kind: str  # "auto_memory" | "distilled_strategy"
    domain: str
    title: str
    content: str
    content_sha256: str


def _write_jsonl_private(path: Path, rows: list[dict[str, Any]], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_private(path: Path, payload: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _strip_frontmatter(text: str) -> str:
    return _FRONTMATTER_RE.sub("", text or "").strip()


def _sanitize_or_reject(text: str) -> tuple[str | None, bool]:
    """Scrub secrets and enforce personal-node + residual-secret boundaries.

    Returns `(cleaned_text_or_None, was_redacted)`.
    """
    raw = text or ""
    if _CFGI_BLOCK_RE.search(raw):
        return None, False
    cleaned = redact_secrets(raw)
    if _RESIDUAL_SECRET_RE.search(cleaned):
        return None, True
    return cleaned, (cleaned != raw)


def load_eligible_sources(
    db_path: Path,
    *,
    max_entities: int = 60,
    min_strategy_confidence: float = 0.40,
    include_strategies: bool = True,
) -> tuple[list[CuratedSource], dict[str, int]]:
    """Load strictly visibility-approved curated memories and active distilled strategies."""
    ro_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=15)
    try:
        ent_cols = {r[1] for r in conn.execute("PRAGMA table_info(entities)").fetchall()}
        has_valid_until = "valid_until" in ent_cols
        has_scope_tbl = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_scope'"
            ).fetchone()
        )
        has_origin_tbl = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_origin'"
            ).fetchone()
        )

        # Load exclusion sets using purely static parameterized queries (zero SQL string concat).
        cfgi_scoped_names: set[str] = set()
        if has_scope_tbl:
            cfgi_scoped_names = {
                str(r[0])
                for r in conn.execute(
                    "SELECT entity_name FROM memory_scope WHERE LOWER(scope) = ?",
                    ("cfgi",),
                ).fetchall()
            }
        blocked_origin_ids: set[int] = set()
        if has_origin_tbl:
            blocked_origin_ids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT entity_id FROM entity_origin "
                    "WHERE agent = ? OR channel LIKE ?",
                    ("unknown", "external:%"),
                ).fetchall()
            }
        expired_ids: set[int] = set()
        if has_valid_until:
            expired_ids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT id FROM entities "
                    "WHERE valid_until IS NOT NULL AND datetime(valid_until) <= datetime('now')"
                ).fetchall()
            }

        # Audit how many private / untagged auto_memory rows exist so manifest proves exclusion.
        private_or_untagged = conn.execute(
            """
            SELECT COUNT(DISTINCT e.id)
            FROM entities e
            LEFT JOIN entity_visibility v ON v.entity_id = e.id
            WHERE e.entity_type LIKE 'auto\\_memory/%' ESCAPE '\\'
              AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
              AND e.archived_at IS NULL AND e.superseded_by IS NULL
              AND (v.visibility IS NULL OR v.visibility NOT IN ('cluster', 'public'))
            """
        ).fetchone()[0]

        rows = conn.execute(
            """
            SELECT e.id, e.name, e.entity_type,
                   GROUP_CONCAT(o.content, char(10)) AS body
            FROM entities e
            JOIN entity_visibility v
              ON v.entity_id = e.id AND v.visibility IN ('cluster', 'public')
            JOIN observations o ON o.entity_id = e.id
            WHERE e.entity_type LIKE 'auto\\_memory/%' ESCAPE '\\'
              AND COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
              AND e.archived_at IS NULL
              AND e.superseded_by IS NULL
            GROUP BY e.id
            ORDER BY e.id DESC
            LIMIT ?
            """,
            (int(max_entities) * 4,),
        ).fetchall()

        sources: list[CuratedSource] = []
        cfgi_skipped = 0
        expired_or_origin_skipped = 0
        secret_redacted = 0
        secret_rejected = 0
        short_skipped = 0
        strategies_unclassified_skipped = 0

        for eid, name, etype, body in rows:
            if len(sources) >= max_entities:
                break
            raw_name = str(name or "")
            raw_body = str(body or "")
            if raw_name in cfgi_scoped_names:
                cfgi_skipped += 1
                continue
            if int(eid) in expired_ids or int(eid) in blocked_origin_ids:
                expired_or_origin_skipped += 1
                continue
            # Classify the FULL raw record (including frontmatter and beyond 2,400 chars) BEFORE
            # stripping or truncating so CFGI tags in metadata or tail text always reject the record.
            if _CFGI_BLOCK_RE.search(f"{raw_name}\n{raw_body}"):
                cfgi_skipped += 1
                continue
            plain = _strip_frontmatter(raw_body)
            if len(plain) < 80:
                short_skipped += 1
                continue
            clean_title, t_red = _sanitize_or_reject(raw_name)
            clean_body, b_red = _sanitize_or_reject(plain[:2400])
            if clean_title is None or clean_body is None:
                secret_rejected += 1
                continue
            if t_red or b_red:
                secret_redacted += 1
            dom = str(etype or "auto_memory/general").split("/", 1)[-1]
            sha = hashlib.sha256(f"{clean_title}\n{clean_body}".encode("utf-8")).hexdigest()[:16]
            sources.append(
                CuratedSource(
                    source_id=f"entity:{int(eid)}",
                    source_kind="auto_memory",
                    domain=dom,
                    title=clean_title,
                    content=clean_body,
                    content_sha256=sha,
                )
            )

        strat_loaded = 0
        if include_strategies:
            has_strat = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='distilled_strategies'"
            ).fetchone()
            if has_strat:
                strat_cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(distilled_strategies)").fetchall()
                }
                if "visibility" not in strat_cols:
                    # Fail closed: never train on strategies lacking explicit sharing eligibility.
                    strategies_unclassified_skipped = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM distilled_strategies WHERE active = 1"
                        ).fetchone()[0]
                    )
                else:
                    if "scope" in strat_cols:
                        srows = conn.execute(
                            """
                            SELECT strategy_id, signature_key, domain, title, trigger_pattern,
                                   strategy_text, anti_pattern, confidence, COALESCE(scope, '')
                            FROM distilled_strategies
                            WHERE active = 1 AND confidence >= ?
                              AND visibility IN ('cluster', 'public')
                            ORDER BY confidence DESC, support_count DESC
                            """,
                            (float(min_strategy_confidence),),
                        ).fetchall()
                    else:
                        srows = [
                            (*r, "")
                            for r in conn.execute(
                                """
                                SELECT strategy_id, signature_key, domain, title, trigger_pattern,
                                       strategy_text, anti_pattern, confidence
                                FROM distilled_strategies
                                WHERE active = 1 AND confidence >= ?
                                  AND visibility IN ('cluster', 'public')
                                ORDER BY confidence DESC, support_count DESC
                                """,
                                (float(min_strategy_confidence),),
                            ).fetchall()
                        ]
                    for sid, sig, dom, title, trig, stext, anti, conf, s_scope in srows:
                        if str(s_scope or "").strip().lower() == "cfgi":
                            cfgi_skipped += 1
                            continue
                        raw_blob = (
                            f"Procedure ({sig}): {title}\n"
                            f"When to apply: {trig}\n"
                            f"Verified steps: {stext}\n"
                            f"Avoid: {anti}"
                        )
                        if _CFGI_BLOCK_RE.search(raw_blob):
                            cfgi_skipped += 1
                            continue
                        clean_blob, red = _sanitize_or_reject(raw_blob)
                        if clean_blob is None:
                            secret_rejected += 1
                            continue
                        if red:
                            secret_redacted += 1
                        sha = hashlib.sha256(clean_blob.encode("utf-8")).hexdigest()[:16]
                        sources.append(
                            CuratedSource(
                                source_id=f"strategy:{int(sid)}",
                                source_kind="distilled_strategy",
                                domain=f"strategy_{dom}",
                                title=redact_secrets(str(title or sig)),
                                content=clean_blob,
                                content_sha256=sha,
                            )
                        )
                        strat_loaded += 1

        audit = {
            "private_or_untagged_excluded": int(private_or_untagged),
            "cfgi_skipped": cfgi_skipped,
            "expired_or_origin_skipped": expired_or_origin_skipped,
            "short_skipped": short_skipped,
            "secret_redacted": secret_redacted,
            "secret_rejected": secret_rejected,
            "strategies_unclassified_skipped": strategies_unclassified_skipped,
            "auto_memory_loaded": sum(1 for s in sources if s.source_kind == "auto_memory"),
            "strategies_loaded": strat_loaded,
        }
        return sources, audit
    finally:
        conn.close()


def _ollama_synthesize_qa(
    url: str,
    model: str,
    source: CuratedSource,
    *,
    pairs_per_source: int = 2,
    timeout: float = 45.0,
) -> str:
    """Loopback-only local Ollama JSON call generating concrete Text+Worked QA pairs."""
    base = _validate_loopback_url(url, allow_lan=False)
    n_pairs = max(2, min(8, int(pairs_per_source)))
    eff_timeout = max(float(timeout), 75.0 if n_pairs > 2 else float(timeout))
    num_predict = max(520, 240 * n_pairs)
    multi_clause = (
        f" Cover all major distinct facts, values, paths, commands, and rules across the first {n_pairs - 1} pairs, "
        "and make the final pair an unseen differently-phrased verification question testing recall of those core operational facts."
        if n_pairs > 2
        else ""
    )
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_predict": num_predict},
        "messages": [
            {
                "role": "system",
                "content": (
                    f"You convert an internal engineering note into {n_pairs} concrete, self-contained "
                    "question-answer pairs for continual learning. Output ONE JSON object: "
                    '{"pairs": [{"question": "...", "answer": "...", "key_facts": ["exact_fact_1", "exact_fact_2"]}]}. '
                    "Rules: (1) Every question must name the specific system, tool, path, or rule so it is answerable "
                    "without seeing the source document. (2) Every answer must be 1-3 direct sentences with concrete "
                    "values/commands from the note, NEVER saying 'based on the text/note/context'. "
                    "(3) key_facts must be 2-4 short exact literal tokens/phrases (ports, paths, rules, numbers, names) "
                    f"that appear verbatim in the answer and verify correctness.{multi_clause}"
                ),
            },
            {
                "role": "user",
                "content": f"Title: {source.title}\nDomain: {source.domain}\nNote:\n{source.content[:1800]}",
            },
        ],
    }
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    # Explicitly disable proxy inheritance (`ProxyHandler({})`) so local notes cannot
    # leak to an HTTP_PROXY/HTTPS_PROXY even when loopback lacks NO_PROXY coverage.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    with opener.open(req, timeout=eff_timeout) as resp:  # nosec B310 (loopback + no-proxy + no-redirect)
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    msg = payload.get("message") if isinstance(payload, dict) else None
    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
        return msg["content"]
    keys = sorted(payload.keys())[:8] if isinstance(payload, dict) else [type(payload).__name__]
    raise ValueError(f"unexpected Ollama response shape (keys={keys})")


def _norm_question(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _question_jaccard(q1: str, q2: str) -> float:
    t1 = set(_norm_question(q1).split())
    t2 = set(_norm_question(q2).split())
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def _fact_in_text(fact: str, text: str) -> bool:
    pat = re.escape((fact or "").strip().lower())
    if not pat:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", (text or "").lower()))


def _ollama_synthesize_paraphrase_qa(
    url: str,
    model: str,
    source: CuratedSource,
    *,
    timeout: float = 75.0,
) -> str:
    """Loopback-only local Ollama JSON call generating fact-aligned train paraphrases + unseen eval."""
    base = _validate_loopback_url(url, allow_lan=False)
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.25, "num_predict": 1100},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You convert an internal engineering note into ONE self-contained factual consolidation unit. "
                    "Pick ONE core operational fact, rule, path, port, or command from the note and output ONE JSON object:\n"
                    '{"canonical_answer": "1-2 concise direct sentences stating that core fact/rule with exact values.", '
                    '"key_facts": ["exact_token_1", "exact_token_2"], '
                    '"train_questions": ["Direct question...", "Operational scenario question...", "Verification check question..."], '
                    '"eval_question": "Unseen differently-phrased question with the same canonical_answer."}\n'
                    "Strict rules:\n"
                    "(1) key_facts must be 2 short exact literal words/numbers/paths/flags (2-40 chars, no angle brackets) that appear verbatim inside canonical_answer.\n"
                    "(2) canonical_answer must NEVER say 'based on the text/note/context'.\n"
                    "(3) Every question must name the specific system, tool, path, or rule so it is answerable without seeing the note.\n"
                    "(4) All 3 train_questions and eval_question must ask for the EXACT SAME canonical_answer using genuinely different wording "
                    "(eval_question must share fewer than 40% of its words with every train_question)."
                ),
            },
            {
                "role": "user",
                "content": f"Title: {source.title}\nDomain: {source.domain}\nNote:\n{source.content[:1800]}",
            },
        ],
    }
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:  # nosec B310 (loopback + no-proxy + no-redirect)
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    msg = payload.get("message") if isinstance(payload, dict) else None
    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
        return msg["content"]
    keys = sorted(payload.keys())[:8] if isinstance(payload, dict) else [type(payload).__name__]
    raise ValueError(f"unexpected Ollama response shape (keys={keys})")


def _validate_paraphrase_payload(
    raw: str,
    *,
    max_train_eval_jaccard: float = 0.65,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None]:
    """Validate fact-aligned train_pairs + strictly unseen eval_pair (anti-Goodhart checked)."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
    except ValueError as exc:
        return [], None, f"invalid JSON: {exc}"
    if not isinstance(obj, dict):
        return [], None, "root payload is not an object"

    raw_kfs = obj.get("key_facts")
    raw_train = obj.get("train_pairs")
    raw_eval = obj.get("eval_pair")
    # Also accept canonical_answer + train_questions + eval_question schema
    if (
        raw_train is None
        and raw_eval is None
        and isinstance(obj.get("canonical_answer"), str)
        and isinstance(obj.get("train_questions"), list)
        and isinstance(obj.get("eval_question"), str)
    ):
        canon = obj["canonical_answer"]
        raw_train = [{"question": q, "answer": canon} for q in obj["train_questions"] if isinstance(q, str)]
        raw_eval = {"question": obj["eval_question"], "answer": canon}
    if not isinstance(raw_kfs, list) or not isinstance(raw_train, list) or not isinstance(raw_eval, dict):
        return [], None, "missing key_facts, train_pairs, or eval_pair"

    eq_raw, ea_raw = raw_eval.get("question"), raw_eval.get("answer")
    if not isinstance(eq_raw, str) or not isinstance(ea_raw, str):
        return [], None, "invalid eval_pair fields"
    eq, _ = _sanitize_or_reject(eq_raw.strip())
    ea, _ = _sanitize_or_reject(ea_raw.strip())
    if not eq or not ea or len(eq) < 15 or len(ea) < 15 or len(eq) > 360 or len(ea) > 900:
        return [], None, "eval_pair failed length or safety validation"

    facts: list[str] = []
    for f in raw_kfs[:4]:
        if isinstance(f, str):
            fc, _ = _sanitize_or_reject(f.strip())
            if fc and 2 <= len(fc) <= 80 and _fact_in_text(fc, ea) and fc.lower() not in {x.lower() for x in facts}:
                facts.append(fc)
    if not facts:
        return [], None, "no key_facts grounded in eval answer"

    train_valid: list[dict[str, Any]] = []
    seen_q: set[str] = {_norm_question(eq)}
    for item in raw_train[:5]:
        if not isinstance(item, dict):
            continue
        q_raw, a_raw = item.get("question"), item.get("answer")
        if not isinstance(q_raw, str) or not isinstance(a_raw, str):
            continue
        q_clean, _ = _sanitize_or_reject(q_raw.strip())
        a_clean, _ = _sanitize_or_reject(a_raw.strip())
        if not q_clean or not a_clean or len(q_clean) < 15 or len(a_clean) < 15:
            continue
        if len(q_clean) > 360 or len(a_clean) > 900:
            continue
        qn = _norm_question(q_clean)
        if not qn or qn in seen_q:
            continue
        # Anti-Goodhart separation: eval question must not be a near-copy of any train question.
        if _question_jaccard(q_clean, eq) >= float(max_train_eval_jaccard):
            continue
        # Each train answer must ground at least one eval key_fact; full union coverage is verified below.
        if not any(_fact_in_text(f, a_clean) for f in facts):
            continue
        seen_q.add(qn)
        train_valid.append({"question": q_clean, "answer": a_clean, "key_facts": facts})

    if len(train_valid) < 2:
        return [], None, f"need >=2 distinct fact-aligned train pairs with Jaccard<{max_train_eval_jaccard}, got {len(train_valid)}"
    train_union = "\n".join(tp["answer"] for tp in train_valid)
    missing_facts = [f for f in facts if not _fact_in_text(f, train_union)]
    if missing_facts:
        return [], None, f"eval key_facts missing from train answers: {missing_facts}"

    eval_valid = {"question": eq, "answer": ea, "key_facts": facts}
    return train_valid[:3], eval_valid, None


def _programmatic_paraphrase_qa(source: CuratedSource) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Offline deterministic fact-aligned train + low-overlap held-out eval paraphrase bundle."""
    base = _programmatic_qa_pair(source, pairs_per_source=2)[0]
    ans = base["answer"]
    facts = base["key_facts"]
    train_qs = [
        f"What are the documented facts and operational rules for {source.title}?",
        f"During troubleshooting on {source.title}, which exact paths, ports, or settings must be enforced?",
        f"List the mandatory values and configuration details specified in {source.title} ({source.domain}).",
    ]
    eval_q = f"Explain how an engineer should configure or operate {source.title} correctly without referring to notes."
    return (
        [{"question": q, "answer": ans, "key_facts": facts} for q in train_qs],
        {"question": eval_q, "answer": ans, "key_facts": facts},
    )


def _validate_qa_payload(raw: str, *, max_pairs: int = 3) -> tuple[list[dict[str, Any]], str | None]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
    except ValueError as exc:
        return [], f"invalid JSON: {exc}"
    if not isinstance(obj, dict) or not isinstance(obj.get("pairs"), list):
        return [], "missing pairs list"

    valid: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    limit = max(3, int(max_pairs))
    for item in obj["pairs"][:limit]:
        if not isinstance(item, dict):
            continue
        q = item.get("question")
        a = item.get("answer")
        kf = item.get("key_facts")
        if not isinstance(q, str) or not isinstance(a, str) or not isinstance(kf, list):
            continue
        q_clean, _ = _sanitize_or_reject(q.strip())
        a_clean, _ = _sanitize_or_reject(a.strip())
        if not q_clean or not a_clean or len(q_clean) < 15 or len(a_clean) < 15:
            continue
        if len(q_clean) > 360 or len(a_clean) > 900:
            continue
        qn = _norm_question(q_clean)
        if not qn or qn in seen_q:
            continue
        facts: list[str] = []
        a_low = a_clean.lower()
        for f in kf[:4]:
            if isinstance(f, str):
                fc, _ = _sanitize_or_reject(f.strip())
                if fc and 2 <= len(fc) <= 80 and fc.lower() in a_low:
                    facts.append(fc)
        if not facts:
            continue
        seen_q.add(qn)
        valid.append({"question": q_clean, "answer": a_clean, "key_facts": facts})
    if not valid:
        return [], "no schema-valid pairs with grounded key_facts"
    return valid, None


def _programmatic_qa_pair(source: CuratedSource, *, pairs_per_source: int = 2) -> list[dict[str, Any]]:
    """Deterministic offline Text+QA fallback emitting distinct questions for train + consolidation eval."""
    lines = [ln.strip() for ln in source.content.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    summary = " ".join(lines[:3])[:420].strip()
    if not summary:
        summary = source.content[:320].strip()
    # Extract concrete technical tokens (paths, ports, identifiers) verified against boundary matching.
    cand_facts = re.findall(r"(?:(?<![A-Za-z0-9:/])/[A-Za-z0-9_./-]+|\b[A-Za-z0-9_]+(?:_[A-Za-z0-9_]+)+\b|\b\d{4,5}\b)", summary)
    facts: list[str] = []
    for tok in cand_facts:
        if tok not in facts and len(tok) <= 64 and _fact_in_text(tok, summary):
            facts.append(tok)
        if len(facts) >= 3:
            break
    if not facts:
        words = [
            w for w in re.findall(r"[A-Za-z0-9_-]{5,}", summary)
            if w.lower() not in ("about", "which", "where", "there", "their", "should")
            and _fact_in_text(w, summary)
        ]
        facts = words[:2] or [source.title[:40]]
    templates = [
        f"What are the documented facts and operational rules for {source.title} ({source.domain})?",
        f"Which exact paths, ports, or identifiers govern {source.title}?",
        f"State the operational requirements recorded in {source.title} ({source.domain}).",
        f"Summarize the exact configuration values and constraints recorded for {source.title}.",
    ]
    n_pairs = max(2, min(len(templates), int(pairs_per_source)))
    chosen = [templates[0], templates[-1]] if n_pairs == 2 else templates[:n_pairs]
    return [{"question": q, "answer": summary, "key_facts": facts} for q in chosen]


def build_sdft_dataset(
    *,
    db_path: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_entities: int = 36,
    pairs_per_source: int = 2,
    split_mode: str = "standard",
    max_train_eval_jaccard: float = 0.65,
    use_llm: bool = True,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    synth_model: str = DEFAULT_SYNTH_MODEL,
    min_strategy_confidence: float = 0.40,
    train_frac: float = 0.70,
    val_frac: float = 0.10,
    seed: int = 42,
    subcall_fn: Callable[[str, str, CuratedSource], str] | None = None,
) -> dict[str, Any]:
    """Build privacy-gated train/val/holdout Text + Worked QA JSONL files for Layer 3."""
    if split_mode not in ("standard", "paraphrase_aligned"):
        raise ValueError(f"Unsupported split_mode: {split_mode!r}")
    db = Path(db_path) if db_path is not None else get_db_path()
    out_dir = Path(out_dir)
    n_pairs = max(2, min(8, int(pairs_per_source)))
    sources, audit = load_eligible_sources(
        db,
        max_entities=max_entities,
        min_strategy_confidence=min_strategy_confidence,
        include_strategies=True,
    )

    if split_mode == "paraphrase_aligned":
        caller = subcall_fn or (lambda u, m, src: _ollama_synthesize_paraphrase_qa(u, m, src))
    else:
        caller = subcall_fn or (
            lambda u, m, src: _ollama_synthesize_qa(u, m, src, pairs_per_source=n_pairs)
        )
    records: list[dict[str, Any]] = []
    synth_errors: list[dict[str, str]] = []

    def _make_record(src: CuratedSource, idx: int, pair: dict[str, Any], role: str) -> dict[str, Any]:
        rec_id = hashlib.sha256(f"{src.source_id}:{role}:{idx}:{pair['question']}".encode("utf-8")).hexdigest()[:16]
        demo_context = (
            f"Reference note ({src.title}):\n{src.content[:1400]}\n\n"
            f"Worked reference answer:\n{pair['answer']}"
        )
        return {
            "id": rec_id,
            "source_id": src.source_id,
            "source_kind": src.source_kind,
            "domain": src.domain,
            "title": src.title,
            "content_sha256": src.content_sha256,
            "split_role": role,
            "prompt_x": pair["question"],
            "demo_context_c": demo_context,
            "text_only_c": f"Reference note ({src.title}):\n{src.content[:1400]}",
            "reference_answer": pair["answer"],
            "key_facts": pair["key_facts"],
        }

    for src in sources:
        if split_mode == "paraphrase_aligned":
            if use_llm:
                try:
                    raw = caller(ollama_url, synth_model, src)
                    tr_pairs, ev_pair, err = _validate_paraphrase_payload(
                        raw, max_train_eval_jaccard=max_train_eval_jaccard
                    )
                except Exception as exc:
                    tr_pairs, ev_pair, err = [], None, f"{type(exc).__name__}: {redact_secrets(str(exc))[:140]}"
                if err or not tr_pairs or ev_pair is None:
                    synth_errors.append({"source_id": src.source_id, "error": err or "invalid paraphrase qa"})
                    continue
            else:
                tr_pairs, ev_pair = _programmatic_paraphrase_qa(src)
            for idx, pair in enumerate(tr_pairs):
                records.append(_make_record(src, idx, pair, "train"))
            records.append(_make_record(src, len(tr_pairs), ev_pair, "eval"))
        else:
            if use_llm:
                try:
                    raw = caller(ollama_url, synth_model, src)
                    pairs, err = _validate_qa_payload(raw, max_pairs=max(3, n_pairs + 1))
                except Exception as exc:
                    pairs, err = [], f"{type(exc).__name__}: {redact_secrets(str(exc))[:140]}"
                if err or not pairs:
                    synth_errors.append({"source_id": src.source_id, "error": err or "invalid qa"})
                    continue
            else:
                pairs = _programmatic_qa_pair(src, pairs_per_source=n_pairs)
            for idx, pair in enumerate(pairs):
                records.append(_make_record(src, idx, pair, "any"))

    # Deduplicate normalized questions globally before splitting so train and eval splits
    # can never share identical prompts even across sources.
    by_src: dict[str, list[dict[str, Any]]] = {}
    seen_global_q: set[str] = set()
    for r in records:
        qn = _norm_question(r["prompt_x"])
        if not qn or qn in seen_global_q:
            continue
        seen_global_q.add(qn)
        by_src.setdefault(r["source_id"], []).append(r)

    source_ids_sorted = sorted(
        by_src.keys(),
        key=lambda sid: hashlib.sha256(f"{seed}:{sid}".encode("utf-8")).hexdigest(),
    )
    n_src = len(source_ids_sorted)
    n_cons = max(1, int(round(n_src * max(0.5, min(0.90, train_frac + val_frac))))) if n_src >= 2 else n_src
    if n_src >= 4 and n_cons >= n_src:
        n_cons = n_src - 1

    cons_sids = set(source_ids_sorted[:n_cons])
    unseen_sids = set(source_ids_sorted[n_cons:])

    train_rows: list[dict[str, Any]] = []
    consolidation_eval_rows: list[dict[str, Any]] = []
    unseen_eval_rows: list[dict[str, Any]] = []

    for sid in source_ids_sorted:
        grp = by_src[sid]
        if sid in cons_sids:
            if split_mode == "paraphrase_aligned":
                tr_g = [r for r in grp if r.get("split_role") == "train"]
                ev_g = [r for r in grp if r.get("split_role") == "eval"]
                if tr_g and ev_g:
                    train_rows.extend(tr_g)
                    consolidation_eval_rows.extend(ev_g[:1])
            else:
                if len(grp) >= 2:
                    train_rows.extend(grp[:-1])
                    consolidation_eval_rows.append(grp[-1])
                else:
                    train_rows.extend(grp)
        else:
            if split_mode == "paraphrase_aligned":
                ev_g = [r for r in grp if r.get("split_role") == "eval"]
                tr_g = [r for r in grp if r.get("split_role") == "train"]
                unseen_eval_rows.extend(ev_g[:1] + tr_g[:1])
            else:
                unseen_eval_rows.extend(grp)

    # Audit fact coverage & max train-vs-eval question Jaccard across consolidated sources.
    tr_by_sid: dict[str, list[dict[str, Any]]] = {}
    for r in train_rows:
        tr_by_sid.setdefault(r["source_id"], []).append(r)
    cov_full = 0
    max_jacc = 0.0
    for er in consolidation_eval_rows:
        t_list = tr_by_sid.get(er["source_id"], [])
        t_ans = "\n".join(x["reference_answer"] for x in t_list)
        if er["key_facts"] and all(_fact_in_text(f, t_ans) for f in er["key_facts"]):
            cov_full += 1
        for x in t_list:
            max_jacc = max(max_jacc, _question_jaccard(x["prompt_x"], er["prompt_x"]))

    _write_jsonl_private(out_dir / "train.jsonl", train_rows, mode=0o600)
    _write_jsonl_private(out_dir / "consolidation_eval.jsonl", consolidation_eval_rows, mode=0o600)
    _write_jsonl_private(out_dir / "unseen_eval.jsonl", unseen_eval_rows, mode=0o600)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "db_path": str(db),
        "out_dir": str(out_dir),
        "use_llm": use_llm,
        "synth_model": synth_model if use_llm else None,
        "split_mode": split_mode,
        "pairs_per_source": n_pairs,
        "seed": seed,
        "privacy_audit": audit,
        "alignment_audit": {
            "eval_items_with_all_key_facts_in_train": cov_full,
            "eval_items_total": len(consolidation_eval_rows),
            "eval_key_fact_train_coverage": round(cov_full / max(1, len(consolidation_eval_rows)), 4),
            "max_train_eval_question_jaccard": round(max_jacc, 4),
        },
        "sources_processed": len(sources),
        "sources_with_valid_qa": n_src,
        "synth_errors_count": len(synth_errors),
        "synth_errors": synth_errors[:20],
        "counts": {
            "total_records": len(records),
            "train": len(train_rows),
            "consolidation_eval": len(consolidation_eval_rows),
            "unseen_eval": len(unseen_eval_rows),
            "consolidated_sources": len(cons_sids),
            "unseen_sources": len(unseen_sids),
        },
        "sealed_memory_recall_test_split_touched": False,
        "delta_hashes": {s.source_id: s.content_sha256 for s in sources},
    }
    _write_json_private(out_dir / "manifest.json", manifest, mode=0o600)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=os.environ.get("ENHANCED_MEMORY_DB_PATH", str(get_db_path())))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--max-entities", type=int, default=36)
    ap.add_argument("--pairs-per-source", type=int, default=2)
    ap.add_argument("--split-mode", choices=("standard", "paraphrase_aligned"), default="standard")
    ap.add_argument("--max-train-eval-jaccard", type=float, default=0.65)
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--model", default=DEFAULT_SYNTH_MODEL)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    man = build_sdft_dataset(
        db_path=Path(a.db).expanduser(),
        out_dir=Path(a.out_dir).expanduser(),
        max_entities=a.max_entities,
        pairs_per_source=a.pairs_per_source,
        split_mode=a.split_mode,
        max_train_eval_jaccard=a.max_train_eval_jaccard,
        use_llm=not a.no_llm,
        ollama_url=a.ollama_url,
        synth_model=a.model,
        seed=a.seed,
    )
    print(json.dumps(man, indent=2, allow_nan=False))
    counts = man["counts"]
    ok = counts["train"] > 0 and (man["sources_with_valid_qa"] < 2 or counts["consolidation_eval"] > 0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
