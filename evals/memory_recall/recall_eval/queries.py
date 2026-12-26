"""Query-file loading with a hard dev / test split.

Format (JSON Lines, one object per line, UTF-8):

  {"id": "q001",
   "category": "paraphrase" | "knowledge_update" | "temporal" | "abstention",
   "split": "dev" | "test",
   "query": "text sent to the system",
   "relevant": ["memory-id", ...],      # empty for abstention
   "stale": ["memory-id", ...]}         # superseded memories; knowledge_update
                                        # needs >= 1, other categories may add

A memory id is the markdown file stem in the plain-files corpus and the entity
name on the server; seed the server with the same names so one query file
scores every system. Lines starting with '#' and blank lines are skipped.

The loader reads the file once and keeps ONLY rows of the requested split; rows
of the other split are parsed for validation but never retained or returned, so
code that loads 'dev' (tuning, floor calibration) cannot see the held-out rows.
Loading 'test' needs confirm_test=True so a tuning loop cannot reach it by
accident.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = ("paraphrase", "knowledge_update", "temporal", "abstention")
SPLITS = ("dev", "test")


@dataclass(frozen=True)
class Query:
    id: str
    category: str
    split: str
    text: str
    relevant: tuple[str, ...] = field(default_factory=tuple)
    stale: tuple[str, ...] = field(default_factory=tuple)


class QueryFileError(ValueError):
    pass


def _parse(line: str, lineno: int) -> Query:
    try:
        o = json.loads(line)
    except ValueError as exc:
        raise QueryFileError(f"line {lineno}: not JSON ({exc})") from exc
    for key in ("id", "category", "split", "query"):
        if not isinstance(o.get(key), str) or not o[key].strip():
            raise QueryFileError(f"line {lineno}: missing or empty '{key}'")
    if o["category"] not in CATEGORIES:
        raise QueryFileError(f"line {lineno}: category {o['category']!r} not in {CATEGORIES}")
    if o["split"] not in SPLITS:
        raise QueryFileError(f"line {lineno}: split {o['split']!r} not in {SPLITS}")
    rel = tuple(o.get("relevant", []))
    stale = tuple(o.get("stale", []))
    if o["category"] == "abstention" and rel:
        raise QueryFileError(f"line {lineno}: abstention query must have no relevant ids")
    if o["category"] != "abstention" and not rel:
        raise QueryFileError(f"line {lineno}: {o['category']} query needs relevant ids")
    if o["category"] == "knowledge_update" and not stale:
        raise QueryFileError(f"line {lineno}: knowledge_update query needs stale ids")
    if set(rel) & set(stale):
        raise QueryFileError(f"line {lineno}: an id cannot be both relevant and stale")
    return Query(o["id"], o["category"], o["split"], o["query"], rel, stale)


def load_queries(path: str | Path, split: str, confirm_test: bool = False) -> list[Query]:
    if split not in SPLITS:
        raise QueryFileError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and not confirm_test:
        raise QueryFileError("refusing to read the held-out test split without confirm_test=true")
    p = Path(path)
    if not p.is_file():
        raise QueryFileError(f"query file not found: {p}")
    kept: list[Query] = []
    seen: set[str] = set()
    with p.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            q = _parse(line, n)
            if q.id in seen:
                raise QueryFileError(f"line {n}: duplicate id {q.id!r}")
            seen.add(q.id)
            if q.split == split:
                kept.append(q)
    if not kept:
        raise QueryFileError(f"no queries in split {split!r} of {p}")
    return kept
