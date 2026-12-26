#!/usr/bin/env python3
"""Bounded depth=1 RLM cross-corpus scan escape hatch (`memory_deep_scan`).

Grounded in Zhang et al. (arXiv:2512.24601, Recursive Language Models) and Section 4.3.2
of `NEURAL_MEMORY_GAP_ANALYSIS_AND_AUDIT_2026-12-19.md`:
- Deterministic depth=0 read-only SQLite scoping, visibility/origin filtering,
  secret redaction, and atomic `0600` corpus export under `$EM_DEEP_SCAN_DIR`
  (or `~/work-tmp/em-deep-scan`).
- Bounded depth=1 map-reduce synthesis over chunks via loopback local Ollama `/api/chat`
  (`format="json"`, `think=False`, no redirects, no proxy inheritance) OR pure deterministic
  lexical/contradiction scan when `use_llm=False`.
- Hard subcall budget (`HARD_MAX_SUBCALLS = 20`) enforced fail-closed; never passes DB or
  model text to dynamic code execution (`exec`/`eval`), zero direct provider SDK imports.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_paths import get_db_path  # noqa: E402
from neural_controller.rlm_distiller import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    _NoRedirectHandler,
    _resolve_available_ollama_model,
    _validate_loopback_url,
    redact_secrets,
)

HARD_MAX_SUBCALLS = 20
HARD_MAX_ENTITIES = 600
DEFAULT_CHUNK_CHARS = 6000
_CFGI_RE = re.compile(r"(?i)\bcfgi\b")
_WORD_RE = re.compile(r"[a-z0-9_.-]{3,}")
_STOP = frozenset(
    "the and for that this with from have has had are was were not but you your our can "
    "will would should could what when where which who how why all any its into than then "
    "them they there here been being about also just more most some such only over under "
    "after before does did done use used using make made need needs".split()
)


def _default_scan_root() -> Path:
    env = os.environ.get("EM_DEEP_SCAN_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    work_tmp = Path(os.environ.get("MEMORY_WORK_TMP", str(Path.home() / "work-tmp"))).expanduser()
    if work_tmp.is_dir():
        return work_tmp / "em-deep-scan"
    return Path.home() / ".local" / "state" / "enhanced-memory" / "deep-scan"


def _write_text_private(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return bool(
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    )


def _entity_cols(conn: sqlite3.Connection) -> set[str]:
    return {str(r[1]) for r in conn.execute("PRAGMA table_info(entities)").fetchall()}


def _load_lookup_map(conn: sqlite3.Connection, table_name: str) -> dict[Any, str]:
    if not _table_exists(conn, table_name):
        return {}
    if table_name == "entity_visibility":
        rows = conn.execute("SELECT entity_id, visibility FROM entity_visibility").fetchall()
        return {int(r[0]): str(r[1] or "") for r in rows}
    if table_name == "memory_scope":
        rows = conn.execute("SELECT entity_name, scope FROM memory_scope").fetchall()
        return {str(r[0]): str(r[1] or "") for r in rows}
    if table_name == "entity_origin":
        rows = conn.execute("SELECT entity_id, channel FROM entity_origin").fetchall()
        return {int(r[0]): str(r[1] or "") for r in rows}
    return {}


def load_scoped_corpus(
    db_path: Path,
    *,
    entity_type_prefix: str | None = None,
    name_contains: str | None = None,
    scope: str | None = None,
    since_days: int | None = None,
    max_entities: int = 200,
    include_cfgi: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load redacted, visibility-enforced active memories from SQLite read-only."""
    cap = max(1, min(int(max_entities), HARD_MAX_ENTITIES))
    audit = {
        "rows_scanned": 0,
        "loaded": 0,
        "skipped_visibility": 0,
        "skipped_cfgi": 0,
        "skipped_external_origin": 0,
        "skipped_scope": 0,
    }
    if not db_path.is_file():
        return [], audit

    conn = _connect_ro(db_path)
    try:
        if not _table_exists(conn, "entities") or not _table_exists(conn, "observations"):
            return [], audit

        e_cols = _entity_cols(conn)
        vis_map = _load_lookup_map(conn, "entity_visibility")
        scope_map = _load_lookup_map(conn, "memory_scope")
        origin_map = _load_lookup_map(conn, "entity_origin")

        type_like: str | None = None
        if entity_type_prefix:
            escaped = entity_type_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            type_like = escaped + "%"
        name_like: str | None = None
        if name_contains:
            escaped_n = name_contains.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            name_like = f"%{escaped_n.lower()}%"

        cutoff_str: str | None = None
        if since_days is not None and int(since_days) > 0:
            cutoff_str = (datetime.now(timezone.utc) - timedelta(days=int(since_days))).strftime("%Y-%m-%d %H:%M:%S")
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        # Static parameterized query (zero f-string SQL)
        rows = conn.execute(
            """
            SELECT e.*, GROUP_CONCAT(o.content, char(10)) AS body
            FROM entities e
            JOIN observations o ON o.entity_id = e.id
            WHERE (? IS NULL OR e.entity_type LIKE ? ESCAPE '\\')
              AND (? IS NULL OR LOWER(e.name) LIKE ? ESCAPE '\\')
            GROUP BY e.id
            ORDER BY e.id DESC
            LIMIT ?
            """,
            (type_like, type_like, name_like, name_like, min(cap * 6, HARD_MAX_ENTITIES * 6)),
        ).fetchall()
    finally:
        conn.close()

    records: list[dict[str, Any]] = []
    for r in rows:
        keys = set(r.keys())
        if "archived_at" in keys and r["archived_at"] is not None:
            continue
        if "superseded_by" in keys and r["superseded_by"] is not None:
            continue
        if "tier" in keys and str(r["tier"] or "").strip().lower() == "quarantine":
            continue
        if "valid_until" in keys and r["valid_until"] is not None and str(r["valid_until"]) <= now_str:
            continue
        if cutoff_str is not None and "created_at" in keys and r["created_at"] is not None:
            if str(r["created_at"]) < cutoff_str:
                continue

        audit["rows_scanned"] += 1
        eid = int(r["id"])
        raw_name = str(r["name"] or "")
        raw_body = str(r["body"] or "")
        vis = vis_map.get(eid, "").strip().lower()
        if vis not in ("cluster", "public"):
            audit["skipped_visibility"] += 1
            continue
        origin = origin_map.get(eid, "").strip().lower()
        if origin.startswith("external:"):
            audit["skipped_external_origin"] += 1
            continue
        row_scope = scope_map.get(raw_name, "").strip().lower()
        if not include_cfgi and (
            row_scope == "cfgi" or _CFGI_RE.search(raw_name) or _CFGI_RE.search(raw_body)
        ):
            audit["skipped_cfgi"] += 1
            continue
        if scope and row_scope and row_scope != scope.strip().lower():
            audit["skipped_scope"] += 1
            continue

        clean_body = redact_secrets(raw_body).strip()
        if not clean_body:
            continue
        records.append(
            {
                "entity_id": eid,
                "name": redact_secrets(raw_name),
                "entity_type": str(r["entity_type"] or ""),
                "scope": row_scope or None,
                "updated_at": r["updated_at"] if "updated_at" in keys else None,
                "content": clean_body[:2400],
            }
        )
        if len(records) >= cap:
            break

    audit["loaded"] = len(records)
    return records, audit


def partition_corpus_chunks(
    records: list[dict[str, Any]],
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
) -> list[list[dict[str, Any]]]:
    """Deterministic character-bounded depth=0 chunk partitioning."""
    limit = max(800, int(chunk_chars))
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for rec in records:
        est = len(rec.get("name", "")) + len(rec.get("content", "")) + 64
        if cur and (cur_len + est > limit):
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(rec)
        cur_len += est
    if cur:
        chunks.append(cur)
    return chunks


def _ollama_scan_json(
    url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: float = 45.0,
    num_predict: int = 1024,
    allow_lan: bool = False,
) -> dict[str, Any]:
    """Single bounded depth=1 loopback Ollama /api/chat JSON subcall (no redirects, no proxy)."""
    base = _validate_loopback_url(url, allow_lan=allow_lan)
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0.1, "num_predict": int(num_predict)},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": redact_secrets(user_prompt)},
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
    raw = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty Ollama content")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("expected JSON object from Ollama subcall")
    return parsed


def _query_terms(query: str) -> set[str]:
    return {w for w in _WORD_RE.findall((query or "").lower()) if w not in _STOP}


def _programmatic_scan_chunk(query: str, chunk: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic zero-LLM lexical match scan over one chunk."""
    q_terms = _query_terms(query)
    findings: list[dict[str, Any]] = []
    for rec in chunk:
        blob = f"{rec['name']} {rec['content']}".lower()
        r_terms = _query_terms(blob)
        overlap = sorted(q_terms & r_terms) if q_terms else []
        if q_terms and not overlap:
            continue
        score = round(len(overlap) / max(1, len(q_terms)), 4) if q_terms else 1.0
        findings.append(
            {
                "entity_name": rec["name"],
                "score": score,
                "matched_terms": overlap[:8],
                "evidence": rec["content"][:220],
            }
        )
    findings.sort(key=lambda f: (-float(f["score"]), f["entity_name"]))
    return {
        "relevant_findings": findings[:10],
        "contradictions": [],
        "chunk_summary": f"Matched {len(findings)}/{len(chunk)} entities programmatically.",
    }


def run_memory_deep_scan(
    db_path: Path,
    query: str,
    *,
    entity_type_prefix: str | None = None,
    name_contains: str | None = None,
    scope: str | None = None,
    since_days: int | None = None,
    max_entities: int = 200,
    max_subcalls: int = 12,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    use_llm: bool = True,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    scan_root: Path | None = None,
    subcall_fn: Callable[[str, str, str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute bounded depth=1 cross-corpus memory scan with atomic 0600 evidence export."""
    clean_query = redact_secrets((query or "").strip())
    if not clean_query:
        return {"ok": False, "error": "query must be non-empty"}

    budget = max(1, min(int(max_subcalls), HARD_MAX_SUBCALLS))
    records, filter_audit = load_scoped_corpus(
        db_path,
        entity_type_prefix=entity_type_prefix,
        name_contains=name_contains,
        scope=scope,
        since_days=since_days,
        max_entities=max_entities,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (scan_root or _default_scan_root()) / f"scan_{stamp}_{os.getpid()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.jsonl"
    _write_text_private(
        corpus_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        mode=0o600,
    )

    if not records:
        out = {
            "ok": True,
            "mode": "empty_corpus",
            "query": clean_query,
            "entities_scanned": 0,
            "chunks_total": 0,
            "chunks_scanned": 0,
            "subcalls_used": 0,
            "subcall_budget": budget,
            "truncated": False,
            "filter_audit": filter_audit,
            "synthesis": "No eligible shared memories matched the requested scope.",
            "key_findings": [],
            "contradictions": [],
            "cited_entities": [],
            "artifact_dir": str(out_dir),
        }
        _write_text_private(out_dir / "result.json", json.dumps(out, indent=2) + "\n", mode=0o600)
        return out

    chunks = partition_corpus_chunks(records, chunk_chars=chunk_chars)
    resolved_model = model
    caller = subcall_fn
    if use_llm and caller is None:
        resolved_model = _resolve_available_ollama_model(ollama_url, model)
        caller = lambda u, m, sp, up: _ollama_scan_json(u, m, sp, up)

    # Reserve 1 subcall for reduce when multiple chunks are mapped via LLM and budget >= 2.
    map_budget = (budget - 1) if (use_llm and len(chunks) > 1 and budget >= 2) else budget
    selected_chunks = chunks[:map_budget]
    truncated = len(chunks) > len(selected_chunks)

    map_sys = (
        "You are a grounded memory corpus auditor. Given a user query and a chunk of memory records, "
        "return ONE compact JSON object with keys: "
        "relevant_findings (at most 5 items of {entity_name, claim (<=120 chars), evidence (<=140 chars)} "
        "ONLY for records directly relevant to the user query; return [] if nothing in this chunk matches), "
        "contradictions (list of {entity_a, entity_b, detail} for genuine conflicts), "
        "chunk_summary (<=160 chars). Invent nothing; cite only entity names present in the chunk."
    )

    all_findings: list[dict[str, Any]] = []
    all_contradictions: list[dict[str, Any]] = []
    chunk_summaries: list[str] = []
    subcalls_used = 0
    subcall_errors: list[str] = []
    known_names = {r["name"] for r in records}

    for idx, ch in enumerate(selected_chunks):
        if use_llm and caller is not None:
            chunk_lines = [f"Query: {clean_query}\nChunk {idx + 1}/{len(selected_chunks)}:"]
            for rec in ch:
                chunk_lines.append(f"- [{rec['name']}] ({rec['entity_type']}): {rec['content']}")
            try:
                subcalls_used += 1
                res = caller(ollama_url, resolved_model, map_sys, "\n".join(chunk_lines))
            except Exception as exc:
                subcall_errors.append(f"chunk_{idx}:{type(exc).__name__}:{str(exc)[:120]}")
                res = _programmatic_scan_chunk(clean_query, ch)
        else:
            res = _programmatic_scan_chunk(clean_query, ch)

        _write_text_private(out_dir / f"chunk_{idx:02d}.json", json.dumps(res, indent=2) + "\n", mode=0o600)
        for f in (res.get("relevant_findings") or []):
            if isinstance(f, dict) and str(f.get("entity_name") or "") in known_names:
                all_findings.append(f)
        for c in (res.get("contradictions") or []):
            if isinstance(c, dict):
                all_contradictions.append(c)
        csum = str(res.get("chunk_summary") or "").strip()
        if csum:
            chunk_summaries.append(csum[:240])

    # Bounded depth=1 reduce step (strictly within `budget`, never > HARD_MAX_SUBCALLS)
    synthesis = ""
    if use_llm and caller is not None and len(selected_chunks) > 1 and subcalls_used < budget and (all_findings or all_contradictions):
        reduce_sys = (
            "You are a concise cross-corpus synthesizer. Merge the chunk findings and contradictions into ONE JSON object: "
            "{synthesis (<=600 chars), top_contradictions (list of {entity_a, entity_b, detail})}. "
            "Cite only entities present in the findings. Invent nothing."
        )
        reduce_prompt = json.dumps(
            {
                "query": clean_query,
                "findings": all_findings[:30],
                "contradictions": all_contradictions[:15],
                "chunk_summaries": chunk_summaries[:15],
            },
            ensure_ascii=False,
        )
        try:
            subcalls_used += 1
            red = caller(ollama_url, resolved_model, reduce_sys, reduce_prompt)
            synthesis = str(red.get("synthesis") or "").strip()
            if isinstance(red.get("top_contradictions"), list) and red["top_contradictions"]:
                all_contradictions = [c for c in red["top_contradictions"] if isinstance(c, dict)][:15]
        except Exception as exc:
            subcall_errors.append(f"reduce:{type(exc).__name__}:{str(exc)[:120]}")

    if not synthesis:
        if all_findings:
            top_names = ", ".join(dict.fromkeys(str(f.get("entity_name")) for f in all_findings[:8]))
            synthesis = (
                f"Scanned {sum(len(c) for c in selected_chunks)}/{len(records)} eligible memories across "
                f"{len(selected_chunks)}/{len(chunks)} chunks; found {len(all_findings)} relevant items "
                f"(top: {top_names}) and {len(all_contradictions)} contradictions."
            )
        else:
            synthesis = (
                f"Scanned {sum(len(c) for c in selected_chunks)}/{len(records)} eligible memories across "
                f"{len(selected_chunks)}/{len(chunks)} chunks; no matching findings for query."
            )

    cited = list(dict.fromkeys(str(f.get("entity_name")) for f in all_findings if f.get("entity_name")))[:30]
    result = {
        "ok": True,
        "mode": "rlm_depth1_ollama" if (use_llm and not subcall_errors) else ("rlm_depth1_partial_fallback" if use_llm else "programmatic_depth0"),
        "model": resolved_model if use_llm else None,
        "query": clean_query,
        "entities_eligible": len(records),
        "entities_scanned": sum(len(c) for c in selected_chunks),
        "chunks_total": len(chunks),
        "chunks_scanned": len(selected_chunks),
        "subcalls_used": subcalls_used,
        "subcall_budget": budget,
        "truncated": truncated,
        "filter_audit": filter_audit,
        "synthesis": synthesis[:800],
        "key_findings": all_findings[:25],
        "contradictions": all_contradictions[:15],
        "cited_entities": cited,
        "subcall_errors": subcall_errors,
        "artifact_dir": str(out_dir),
    }
    _write_text_private(out_dir / "result.json", json.dumps(result, indent=2) + "\n", mode=0o600)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None)
    ap.add_argument("--query", required=True)
    ap.add_argument("--type-prefix", default=None)
    ap.add_argument("--name-contains", default=None)
    ap.add_argument("--scope", default=None)
    ap.add_argument("--since-days", type=int, default=None)
    ap.add_argument("--max-entities", type=int, default=200)
    ap.add_argument("--max-subcalls", type=int, default=12)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args(argv)

    db = Path(args.db).expanduser() if args.db else Path(get_db_path())
    out = run_memory_deep_scan(
        db,
        args.query,
        entity_type_prefix=args.type_prefix,
        name_contains=args.name_contains,
        scope=args.scope,
        since_days=args.since_days,
        max_entities=args.max_entities,
        max_subcalls=args.max_subcalls,
        use_llm=not args.no_llm,
        ollama_url=args.ollama_url,
        model=args.model,
    )
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
