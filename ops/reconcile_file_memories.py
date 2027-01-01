#!/usr/bin/env python3
"""Reconcile the DB's auto_memory/* entities with the memory file tree.

The markdown memory files are the source of truth; the DB is a derived index.
One idempotent pass:

  add      a promotable file whose entity name is not in the DB
  update   an entity whose observations (context observations ignored) or type
           differ from what the file now says
  retire   a live auto_memory/* entity that this tooling can PROVE came from a
           file (a memory_scope row or a .sync_state.json entry) whose name no
           longer appears in any promotable file. Retired = archived_at set,
           tier 'archive', vector_indexed_at cleared: the same suppression the
           recall hook gate and search paths already honor. Never deleted; an
           audit line with the reversing UPDATE goes to the state dir.

Entities with no link to a file (not in memory_scope, not in .sync_state.json)
and whose name is not in the tree are reported as `unmatched` and NEVER retired.

A new text wins, whoever writes it. An
archived or replaced entity whose file says something new for it is written like any
update, and the server shows it again. A file that says what the entity said before
changes nothing: the entity can hold a newer text. An entity
that holds a newer text than its file ever gave it (a version later than the last write
of this tooling, `memory_scope.updated_at`) is neither retired nor marked as replaced:
it is reported as `kept_new_text`.

The `visibility` of a file holds for its entity, also when this pass leaves the text of
the entity alone. Three kinds take only `private` from their file: one reported as
`kept_new_text` (its text is not that of the file, so the file cannot open it), one that is
replaced or becomes it (a search with include_superseded still finds it, and a mark that
could not be set leaves it live), and one that came from a file but got another type from a
program. So does an archived one:
a new text or a promotion brings it back at once, and the graph tools show an entity in
tier 'archive' that has no archived_at. A quarantined entity is in no search, and no
program takes it out: it takes the visibility when it is back.

Entities another node shared through the replica pull are reported as
`pulled_kept` and NEVER retired. The proof is a row in replica_pull_origin_v2
keyed by the entity's id: the pull writes it in the same transaction as the
entity and keeps it forever, and the entities table is AUTOINCREMENT, so the id
is never reused by a local entity. The pull also copies the peer's
memory_scope row, which made such an entity look like it came from a file here;
archiving it changed the hub copy, and the pull then counted it as a hub veto
(2026-12-20: 20 entities from two nodes). This holds even after a local file of
the same name updated the entity: removing that file leaves the entity live.

Supersession marker: a file whose frontmatter carries `superseded_by: <name>`
(the `name:` of the memory that replaces it; `[[name]]` also accepted) stays in
the tree as history, but its entity gets `superseded_by` = the successor's id
and a `valid_until`, which the recall paths and the prompt hook already exclude.
Added because orphaned entities turned out NOT to be why stale memories
surface: a held-out eval found a stale item in the top five on 75% of
knowledge-update queries while this pass found one orphan to retire; the
retired rules still exist as files with nothing marking them replaced
(measured 2026-11-12). A marker naming an unknown memory, or the file itself,
is reported under `supersede_unknown_target` and otherwise ignored. Removing
the marker does not un-supersede: that row then shows under `name_conflicts`.

Naming/type mapping is the SessionStart hook's (~/.claude/hooks/memory_promotion.py):
name = frontmatter `name` else file stem; type = `auto_memory/<type>`; body =
description + blank line + body split on blank lines into observations; reserved
filenames (MEMORY.md, index.md, log.md, any case) and archive/ quarantine/
_scratch/ _probe_scope/ directories never promote.

Writes: new/changed content goes through the server's real write path
(create_entities over MCP, so it is enriched and vector-indexed). create_entities
APPENDS observations to an existing name, so each write asks the memory service to
replace them (`replace_observations`). Nobody else can: the service looks for a ticket that
the job puts into the database file for the time of its call. It replaces in the transaction
of the write: when a write fails or is refused, the entity keeps all that it had, and its
visibility is not widened. Only a confirmed write revives an entity (--revive).

The plan can be old when its write comes. So the service looks once more, under its write
lock: a hidden entity that had the text of its file before keeps its present text, and
the job reports it as `kept_at_write`. For a live entity the file wins, also over a text
that a program wrote a moment ago, as it would in the next pass. --revive is an order to
write the text of the file, and is not checked. An entity that went into quarantine or got
another type from a program since the plan was made is left alone in each case.

A service that is older than this job only adds the texts. The job then takes the former
observations away itself, in one transaction after the write, and reports the names under
`replaced_after_write`. It looks for a newer text just before such a write, not under its
lock: a text written in between is then only in the version history of the entity.

Retire and the memory_scope side table are direct parameterized SQL (the server has no
archive tool). Dry-run is the default and opens the DB read-only; --apply is
required to write. A retire count above the threshold (default: the larger of
25 and 10% of live curated entities, not counting pulled ones) refuses the WHOLE apply
unless --force.

Exit: 0 ok / dry run; 2 bad arguments; 3 refused (retire threshold); 4 a write
failed or could not be verified.

Gaps / not covered: --apply was never run against the live stack by the author
(the contract forbids it), so the MCP write path and re-indexing are exercised only
against fakes and temp DBs. When the connection ends after the service has stored a
write, the entity has the whole new text, but the job does not know it: it reports a
failure, and memory_scope keeps the time of the write before.
Retired entities keep their Qdrant point (the recall gate checks the DB, but a vector
query still returns the point; eviction is not done here).
Entities archived by other jobs while their file exists and says nothing new are reported
as `stale_archived` and only revived with --revive, which writes the text of the file.
The hook's own direct writes
and .sync_state.json are untouched: until the hook's promotion step is retired
it can overwrite content this tool wrote through the server (without re-index).
Observation comparison ignores "[Context:" observations only; a server-side
near-duplicate skip policy of `skip` could make an entity re-update each pass.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import secrets
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

RESERVED = {"memory.md", "index.md", "log.md"}
EXCLUDED_DIRS = {"archive", "quarantine", "_scratch", "_probe_scope"}
NON_SCOPE_DIRS = {"attachments", "assets"}
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---[ \t]*(?:\n(.*))?$", re.DOTALL)
CONTEXT_PREFIX = "[Context:"
DEFAULT_ROOT = Path.home() / ".claude/projects/-Users-marc/memory"
DEFAULT_DB = Path.home() / ".claude/enhanced_memories/memory.db"
DEFAULT_STATE = Path.home() / ".local/state/enhanced-memory"
BATCH = 20


VALID_VISIBILITIES = ("private", "cluster", "public")
# Written by the replica pull (memory_replica/pull_import.py) for every entity it imports.
PULL_ORIGIN_TABLE = "replica_pull_origin_v2"


@dataclass
class Desired:
    name: str
    entity_type: str
    observations: list[str]
    rel: str
    scope: str
    subpath: str
    superseded_by: str | None = None
    visibility: str | None = None  # None = omitted in frontmatter (preserve existing private)
    invalid_visibility: str | None = None


@dataclass
class Plan:
    add: list[str] = field(default_factory=list)
    update: list[str] = field(default_factory=list)
    retire: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    stale_archived: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    name_conflicts: list[str] = field(default_factory=list)
    duplicate_names: list[str] = field(default_factory=list)
    supersede: list[list[str]] = field(default_factory=list)  # [name, successor]
    supersede_unknown_target: list[str] = field(default_factory=list)
    visibility_update: list[list[str]] = field(default_factory=list)  # [name, target_visibility]
    invalid_visibility: list[list[str]] = field(default_factory=list)  # [name, raw_value]
    pulled_kept: list[str] = field(default_factory=list)  # pulled from another node, no file: kept live
    kept_new_text: list[str] = field(default_factory=list)  # a program wrote after the file did
    unchanged: int = 0
    curated: int = 0


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if ":" in line:
            k, _, v = line.partition(":")
            key = k.strip().strip("'\"")
            meta[key] = v.strip().strip("'\"")
    return meta, (m.group(2) or "").strip()


def _extract_raw_frontmatter_value(text: str, field_name: str) -> tuple[bool, str]:
    """Return (key_present, raw_unstripped_value) for a YAML frontmatter key.

    Matches both bare and quoted keys (`visibility:` / `"visibility":` / `'visibility':`)
    without stripping quotes from the value, so quoted strings containing `#` are not
    misclassified as inline YAML comments.
    """
    m = FRONTMATTER_RE.match(text)
    if not m:
        return False, ""
    found = False
    raw_val = ""
    for line in m.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, _, v = stripped.partition(":")
        if k.strip().strip("'\"") == field_name:
            found = True
            raw_val = v.strip()
    return found, raw_val


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _parse_visibility(present: bool, raw: str) -> tuple[str | None, str | None]:
    """Parse optional YAML visibility value strictly.

    - Only an ABSENT `visibility` key returns (None, None) (omission path).
    - A PRESENT key with an empty value, comment-only value, or unrecognized scalar
      (including quoted values containing `#`, e.g. `"cluster # local"`) fails closed
      to `'private'` and records the raw value in `invalid_visibility`.
    - Valid unquoted values with inline YAML comments (`private # local only`) and
      quoted valid values (`'private' # note`, `"cluster"`) parse cleanly.
    """
    if not present:
        return None, None
    s = raw.strip()
    if not s:
        return "private", "<empty>"
    if s[0] in ("'", '"'):
        q = s[0]
        end = s.find(q, 1)
        if end == -1:
            return "private", raw.strip()
        scalar = s[1:end].strip().lower()
        rest = s[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return "private", raw.strip()
    else:
        scalar = re.sub(r"(?:^|\s+)#.*$", "", s).strip().lower()
    if scalar in VALID_VISIBILITIES:
        return scalar, None
    return "private", raw.strip() or "<empty>"


def desired_from_file(root: Path, md: Path) -> Desired | None:
    """The hook's mapping for one file; None when the file must not promote."""
    if md.name.lower() in RESERVED:
        return None
    rel = md.relative_to(root)
    if any(p in EXCLUDED_DIRS for p in rel.parts[:-1]):
        return None
    text = md.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"<system-reminder>.*?</system-reminder>\n?", "", text, flags=re.DOTALL).strip()
    meta, body = parse_frontmatter(text)
    name = meta.get("name", md.stem)
    etype = meta.get("type", "auto_memory")
    tagged = etype if etype.startswith("auto_memory") else "auto_memory/" + etype
    desc = meta.get("description", "")
    content = desc + "\n\n" + body if desc and not body.startswith(desc) else body
    obs = [p.strip() for p in re.split(r"\n\n+", content) if p.strip()]
    if not obs:
        obs = [content or "Memory from " + md.name]
    parts = rel.parts[:-1]
    if not parts or parts[0] in NON_SCOPE_DIRS:
        scope, subpath = "global", (str(rel.parent) if parts else "")
    else:
        scope, subpath = parts[0], str(rel.parent)
    successor = meta.get("superseded_by", "").strip()
    if successor.startswith("[[") and successor.endswith("]]"):
        successor = successor[2:-2].strip()
    vis_present, vis_raw = _extract_raw_frontmatter_value(text, "visibility")
    vis, bad_vis = _parse_visibility(vis_present, vis_raw)
    return Desired(name, tagged, obs, str(rel), scope, subpath, successor or None, vis, bad_vis)


def _raise(exc: OSError) -> None:
    raise exc


def _memory_files(root: Path) -> list[Path]:
    """Every *.md under root, sorted. A folder that cannot be listed raises: a glob
    passes over it in silence, and its memories would then be planned as deleted
    files and archived."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise):
        # Excluded folders never promote, so one of them being unreadable is not an error.
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
        found.extend(Path(dirpath) / f for f in filenames if f.endswith(".md"))
    return sorted(found)


def scan_tree(root: Path) -> tuple[dict[str, Desired], list[str]]:
    desired: dict[str, Desired] = {}
    dups: list[str] = []
    for md in _memory_files(root):
        d = desired_from_file(root, md)
        if d is None:
            continue
        if d.name in desired:
            dups.append(d.name)  # last file wins, as in the hook
        desired[d.name] = d
    return desired, sorted(set(dups))


@dataclass
class DbState:
    entities: dict[str, dict[str, Any]]  # name -> row (all types)
    observations: dict[int, list[str]]  # entity id -> contents (auto_memory only)
    linked_names: set[str]  # names proven to come from a file
    visibilities: dict[int, str] = field(default_factory=dict)  # entity id -> visibility
    has_visibility_table: bool = False
    pulled_ids: set[int] = field(default_factory=set)  # entity ids the replica pull imported
    newer_than_file: set[str] = field(default_factory=set)  # names with a version after the file's
    nothing_new: set[str] = field(default_factory=set)  # hidden names whose file says an old text


def ro_connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def load_db(conn: sqlite3.Connection, root: Path) -> DbState:
    ents = {
        r["name"]: dict(r)
        for r in conn.execute(
            "SELECT id, name, entity_type, tier, archived_at, superseded_by FROM entities"
        )
    }
    obs: dict[int, list[str]] = {}
    for r in conn.execute(
        "SELECT o.entity_id, o.content FROM observations o "
        "JOIN entities e ON e.id = o.entity_id "
        "WHERE e.entity_type LIKE 'auto_memory%' ORDER BY o.id"
    ):
        obs.setdefault(r[0], []).append(r[1])
    linked: set[str] = set()
    try:
        linked |= {r[0] for r in conn.execute("SELECT entity_name FROM memory_scope")}
    except sqlite3.OperationalError:
        pass  # table absent: no scope links
    newer: set[str] = set()
    try:
        newer = {
            r[0]
            for r in conn.execute(
                "SELECT s.entity_name FROM memory_scope s JOIN entities e ON e.name = s.entity_name "
                "WHERE EXISTS (SELECT 1 FROM memory_versions v WHERE v.entity_id = e.id "
                "AND datetime(v.created_at) > datetime(s.updated_at))"
            )
        }
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):  # absent: nothing says that a program wrote
            raise
    state_file = root / ".sync_state.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        linked |= {v["name"] for v in state.values() if isinstance(v, dict) and v.get("name")}
    except (OSError, ValueError):
        pass
    visibilities: dict[int, str] = {}
    has_vis_table = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_visibility'"
        ).fetchone()
        is not None
    )
    if has_vis_table:
        for r in conn.execute("SELECT entity_id, visibility FROM entity_visibility"):
            visibilities[int(r[0])] = str(r[1])
    # Only an absent table means "nothing was pulled"; a table that is present but
    # cannot be read raises, so the pass fails instead of retiring pulled entities.
    # SQLite table names ignore case, so the lookup must too: a differently spelled
    # table is still the pull's, never "nothing was pulled".
    has_pull_table = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ? COLLATE NOCASE",
            (PULL_ORIGIN_TABLE,),
        ).fetchone()
        is not None
    )
    pulled: set[int] = set()
    if has_pull_table:
        pulled = {int(r[0]) for r in conn.execute("SELECT entity_id FROM replica_pull_origin_v2")}
    return DbState(ents, obs, linked, visibilities, has_vis_table, pulled, newer)


def _is_live(row: dict[str, Any]) -> bool:
    return (
        row["archived_at"] is None
        and row["superseded_by"] is None
        and (row["tier"] or "") not in ("archive", "quarantine")
    )


def _use_service_code() -> None:
    """The service cleans texts and shows entries again. Its modules are one folder up."""
    folder = str(Path(__file__).resolve().parent.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)


def _as_stored(d: Desired, action: str | None = None) -> list[str] | None:
    """The texts of a file as the service stores them, or None: it refuses a secret."""
    _use_service_code()
    from memory_sanitization import clean_observations
    from secret_scrubber import scrub_entity

    sent, _ = scrub_entity({"observations": d.observations}, action=action)
    return None if sent is None else clean_observations(sent["observations"])


def nothing_new(conn: sqlite3.Connection, desired: dict[str, Desired], db: DbState) -> set[str]:
    """The hidden entities to which the file gives no text that they never had.

    The server decides the same way whether a write shows an entity again. An update
    could only put the old text of the file in the place of a newer one.
    """
    hidden = {
        n: db.entities[n]["id"]
        for n in desired
        if n in db.entities
        and db.entities[n]["entity_type"].startswith("auto_memory")
        and not _is_live(db.entities[n])
    }
    if not hidden:
        return set()
    _use_service_code()
    from write_gate import comes_back

    found = set()
    for name, entity_id in hidden.items():
        texts = _as_stored(desired[name])
        try:
            if texts is None or not comes_back(conn.cursor(), entity_id, texts):
                found.add(name)
        except sqlite3.OperationalError as exc:
            if "no such" not in str(exc):  # absent: nothing says what the entity held
                raise
    return found


def _comparable(obs: list[str]) -> list[str]:
    return _dedupe([o for o in obs if not o.startswith(CONTEXT_PREFIX)])


def _effective_visibility(d: Desired, current_vis: str | None) -> str:
    """Resolve target visibility without silently widening an operator-set private tag.

    - Explicit frontmatter `visibility:` (or fail-closed invalid -> 'private') wins.
    - When frontmatter omits `visibility:`, preserve an existing `private` restriction;
      otherwise default untagged curated files to `cluster`.
    """
    if d.visibility is not None:
        return d.visibility
    if current_vis == "private":
        return "private"
    return current_vis or "cluster"


def build_plan(desired: dict[str, Desired], dups: list[str], db: DbState) -> Plan:
    p = Plan(duplicate_names=dups)

    def plan_visibility(d: Desired, row: dict[str, Any], only_restrict: bool = False) -> None:
        current = db.visibilities.get(row["id"]) if db.has_visibility_table else None
        target = _effective_visibility(d, current)
        if current != target and (target == "private" or not only_restrict):
            p.visibility_update.append([d.name, target])

    for name, d in sorted(desired.items()):
        if d.invalid_visibility is not None:
            p.invalid_visibility.append([name, d.invalid_visibility])
        row = db.entities.get(name)
        successor = d.superseded_by
        if successor and (
            successor == name
            or (successor not in desired and successor not in db.entities)
        ):
            p.supersede_unknown_target.append(name)
            successor = None
        if row is None:
            p.add.append(name)
            if successor:
                p.supersede.append([name, successor])
            continue
        if successor and row["entity_type"].startswith("auto_memory"):
            target = db.entities.get(successor)
            keeps_text = row["superseded_by"] is None and name in db.newer_than_file
            if (
                target is not None
                and row["superseded_by"] is not None
                and row["superseded_by"] == target["id"]
            ):
                p.unchanged += 1
            elif keeps_text:
                p.kept_new_text.append(name)
            else:
                p.supersede.append([name, successor])
            plan_visibility(d, row, only_restrict=True)
            continue
        if not row["entity_type"].startswith("auto_memory"):
            p.name_conflicts.append(name)
            if name in db.linked_names:  # it came from a file, then a program changed its type
                plan_visibility(d, row, only_restrict=True)
            continue
        if row["tier"] == "quarantine":
            p.quarantined.append(name)
            continue
        same_text = name in db.nothing_new or (
            _comparable(db.observations.get(row["id"], [])) == _dedupe(d.observations)
        )
        if row["superseded_by"] is not None and same_text:
            p.name_conflicts.append(name)
            plan_visibility(d, row, only_restrict=True)
            continue
        if not _is_live(row) and same_text:
            p.stale_archived.append(name)
            plan_visibility(d, row, only_restrict=True)
            continue
        same = row["entity_type"] == d.entity_type and same_text
        plan_visibility(d, row)
        if same:
            p.unchanged += 1
        else:
            p.update.append(name)
    for name, row in sorted(db.entities.items()):
        if not row["entity_type"].startswith("auto_memory") or not _is_live(row):
            continue
        if row["id"] in db.pulled_ids:
            # another node's entity: its file was never ours to watch. It can never be
            # retired, so it does not raise the refusal limit for own entities either.
            if name not in desired:
                p.pulled_kept.append(name)
            continue
        p.curated += 1
        if name in desired:
            continue
        if name not in db.linked_names:
            p.unmatched.append(name)
        else:
            (p.kept_new_text if name in db.newer_than_file else p.retire).append(name)
    return p


def retire_limit(curated: int, override: int | None) -> int:
    return override if override is not None else max(25, math.ceil(0.10 * curated))


# --- writers ----------------------------------------------------------------


class McpWriter:
    """Writes through the server's create_entities tool."""

    def __init__(self, url: str):
        self.url = url

    async def create_entities(self, entities: list[dict[str, Any]]) -> Any:
        from memory_canary import McpSession  # sibling module in ops/

        async with McpSession(self.url) as mcp:
            return await mcp.call("create_entities", {"entities": entities})


def _by_name(res: Any, key: str) -> dict[str, dict[str, Any]]:
    """One list of the server's answer: the entities that have an id in it."""
    entries = (res.get(key) if isinstance(res, dict) else None) or []
    return {r.get("name"): r for r in entries if isinstance(r, dict) and r.get("id") is not None}


def _check_create_result(res: Any, names: list[str]) -> list[str]:
    """Names of which the server said neither that it stored nor that it kept them."""
    if not isinstance(res, dict):
        return names
    ok = {*_by_name(res, "results"), *_by_name(res, "kept")}
    missing = [n for n in names if n not in ok]
    if res.get("failed") or res.get("success") is False:
        return missing or names
    return missing


def rw_connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS memory_scope (
               entity_name TEXT PRIMARY KEY, scope TEXT NOT NULL, subpath TEXT,
               source_file TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS entity_visibility (
               entity_id INTEGER PRIMARY KEY,
               visibility TEXT NOT NULL CHECK (visibility IN ('private', 'cluster', 'public')),
               set_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
               set_by TEXT DEFAULT 'system',
               owner_agent TEXT)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS file_job_tickets (
               ticket TEXT PRIMARY KEY, issued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""
    )
    return conn


@contextmanager
def _ticket(conn: sqlite3.Connection) -> Iterator[str]:
    """Shows the service that this job asks for a replacement, and not any caller of its tools:
    only a program that can write the database file can put a ticket there. It is valid for
    one call. One that a killed job left goes after a day."""
    ticket = secrets.token_hex(16)
    conn.execute("DELETE FROM file_job_tickets WHERE issued_at < datetime('now', '-1 day')")
    conn.execute("INSERT INTO file_job_tickets (ticket) VALUES (?)", (ticket,))
    conn.commit()
    try:
        yield ticket
    finally:
        conn.execute("DELETE FROM file_job_tickets WHERE ticket = ?", (ticket,))
        conn.commit()


def _entities_now(conn: sqlite3.Connection, names: list[str]) -> dict[str, dict[str, Any]]:
    """The entities of these names at this moment, each with the id of its last observation."""
    columns = ("id", "name", "entity_type", "tier", "archived_at", "superseded_by", "last")
    found = {}
    for name in names:
        row = conn.execute(
            "SELECT id, name, entity_type, tier, archived_at, superseded_by, "
            "(SELECT MAX(o.id) FROM observations o WHERE o.entity_id = e.id) "
            "FROM entities e WHERE name = ?",
            (name,),
        ).fetchone()
        if row:
            found[name] = dict(zip(columns, row))
    return found


def _take_former_rows(
    conn: sqlite3.Connection, entity_id: int, texts: list[str], last: int
) -> None:
    """Finish the write of a service that only added the texts: the observations up to the
    id `last` go, in one transaction.

    The texts get the order of the file, which the next pass compares. What else came since
    (the context line of the write) stays, behind them.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(
            "SELECT id, content FROM observations WHERE entity_id = ? ORDER BY id", (entity_id,)
        ).fetchall()
        later = [row_id for row_id, content in rows if row_id > last and content not in texts]
        conn.executemany(
            "DELETE FROM observations WHERE id = ?",
            [(row_id,) for row_id, _ in rows if row_id not in later],
        )
        conn.executemany(
            "INSERT INTO observations (entity_id, content) VALUES (?, ?)",
            [(entity_id, text) for text in texts],
        )
        conn.executemany(
            "UPDATE observations SET id = (SELECT MAX(id) + 1 FROM observations) WHERE id = ?",
            [(row_id,) for row_id in later],
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def apply_plan(
    plan: Plan,
    desired: dict[str, Desired],
    db: DbState,
    db_path: Path,
    state_dir: Path,
    writer: Any,
    revive: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "written": 0,
        "retired": 0,
        "revived": 0,
        "visibility_updated": 0,
        "write_failures": [],
    }
    conn = rw_connect(db_path)
    audit: list[dict[str, Any]] = []
    ts = datetime.now(timezone.utc).isoformat()

    def _apply_vis(target_map: dict[str, tuple[str, bool]]) -> None:
        """Apply visibility updates.

        When `explicit` is False (frontmatter omitted `visibility:`), uses
        INSERT OR IGNORE so a concurrent operator setting `private` while
        reconciliation is in flight can never be overwritten with `cluster`.
        """
        if not target_map:
            return
        for n, (target_vis, explicit) in sorted(target_map.items()):
            id_row = conn.execute(
                "SELECT id FROM entities WHERE name = ?", (n,)
            ).fetchone()
            if id_row is None:
                continue
            eid = int(id_row[0])
            prior_vis = conn.execute(
                "SELECT visibility FROM entity_visibility WHERE entity_id = ?", (eid,)
            ).fetchone()
            if not explicit:
                if prior_vis is not None:
                    continue
                cur = conn.execute(
                    """INSERT OR IGNORE INTO entity_visibility (entity_id, visibility, set_at, set_by)
                       VALUES (?, ?, CURRENT_TIMESTAMP, 'reconcile_file_memories')""",
                    (eid, target_vis),
                )
                if cur.rowcount == 0:
                    continue
            else:
                if prior_vis and prior_vis[0] == target_vis:
                    continue
                conn.execute(
                    """INSERT INTO entity_visibility (entity_id, visibility, set_at, set_by)
                       VALUES (?, ?, CURRENT_TIMESTAMP, 'reconcile_file_memories')
                       ON CONFLICT(entity_id) DO UPDATE SET
                         visibility = excluded.visibility,
                         set_at = CURRENT_TIMESTAMP,
                         set_by = excluded.set_by""",
                    (eid, target_vis),
                )
            out["visibility_updated"] += 1
            audit.append(
                {
                    "ts": ts,
                    "id": eid,
                    "name": n,
                    "visibility": target_vis,
                    "prior_visibility": prior_vis[0] if prior_vis else None,
                    "reversal": (
                        "UPDATE entity_visibility SET visibility=? WHERE entity_id=?"
                        if prior_vis
                        else "DELETE FROM entity_visibility WHERE entity_id=?"
                    ),
                    "reversal_args": [prior_vis[0], eid] if prior_vis else [eid],
                }
            )
        conn.commit()

    try:
        upserts = plan.add + plan.update + (plan.stale_archived if revive else [])
        # Security ordering: apply restrictive visibility ('private') BEFORE deleting
        # or replacing entity observations, so an interruption or concurrent reader
        # can never observe private body text under a previous 'cluster'/'public' tag.
        pre_restrict: dict[str, tuple[str, bool]] = {
            n: (v, desired[n].visibility is not None)
            for n, v in plan.visibility_update
            if v == "private" and n in desired
        }
        if revive:
            for n in plan.stale_archived:
                row = db.entities.get(n)
                cur_vis = db.visibilities.get(row["id"]) if (row and db.has_visibility_table) else None
                if _effective_visibility(desired[n], cur_vis) == "private":
                    pre_restrict[n] = ("private", desired[n].visibility is not None)
        _apply_vis(pre_restrict)
        confirmed: set[str] = set()  # the entity holds the text of its file now
        to_revive = set(plan.stale_archived) if revive else set()  # written in any case
        for i in range(0, len(upserts), BATCH):
            batch = upserts[i : i + BATCH]
            now = _entities_now(conn, batch)
            not_ours = {}  # since the plan was made
            for n, row in sorted(now.items()):
                if row["tier"] == "quarantine":
                    not_ours[n] = "in quarantine"
                elif not row["entity_type"].startswith("auto_memory"):
                    not_ours[n] = f"a program gave it the type {row['entity_type']!r}"
            # The service checks this under its lock. One that is older than this job does not.
            kept = nothing_new(
                conn,
                {n: desired[n] for n in batch if n not in to_revive and n not in not_ours},
                DbState(now, {}, set()),
            )
            for n, reason in not_ours.items():
                out.setdefault("kept_at_write", []).append({"name": n, "reason": reason})
            for n in sorted(kept):
                out.setdefault("kept_at_write", []).append(
                    {"name": n, "reason": "hidden, and its file says nothing new any more"}
                )
            names = [n for n in batch if n not in kept and n not in not_ours]
            if not names:
                continue
            payload = [
                {
                    "name": n,
                    "entityType": desired[n].entity_type,
                    "observations": desired[n].observations,
                    "replace_observations": "always" if n in to_revive else "if_new",
                    "origin": {
                        "agent": "reconcile_file_memories",
                        "channel": "file:" + desired[n].rel,
                    },
                }
                for n in names
            ]
            try:
                with _ticket(conn) as ticket:
                    signed = [{**entity, "replace_ticket": ticket} for entity in payload]
                    res = asyncio.run(writer.create_entities(signed))
                missing = _check_create_result(res, names)
            except Exception as exc:  # reported, never swallowed
                out["write_failures"].append({"names": names, "error": str(exc)[:300]})
                continue
            if missing:
                out["write_failures"].append({"names": missing, "error": "server did not confirm"})
            for n, answer in _by_name(res, "kept").items():
                out.setdefault("kept_at_write", []).append(
                    {"name": n, "reason": answer.get("reason")}
                )
            stored = _by_name(res, "results")
            for n in names:
                if n in missing or n not in stored:
                    continue
                d = desired[n]
                last = now[n]["last"] if n in now else None
                if last is not None and "replaced" not in stored[n]:
                    texts = _as_stored(d) or _as_stored(d, "redact") or []
                    try:
                        _take_former_rows(conn, now[n]["id"], _dedupe(texts), last)
                    except sqlite3.Error as exc:  # the next pass tries again
                        out["write_failures"].append(
                            {"names": [n], "error": f"former observations still there: {exc}"}
                        )
                        continue
                    out.setdefault("replaced_after_write", []).append(n)
                conn.execute(
                    """INSERT INTO memory_scope (entity_name, scope, subpath, source_file, updated_at)
                       VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                       ON CONFLICT(entity_name) DO UPDATE SET scope=excluded.scope,
                         subpath=excluded.subpath, source_file=excluded.source_file,
                         updated_at=CURRENT_TIMESTAMP""",
                    (n, d.scope, d.subpath, d.rel),
                )
                conn.commit()
                confirmed.add(n)
                out["written"] += 1
        revived_names: set[str] = set()
        for n in sorted(to_revive & confirmed):
            cur = conn.execute(
                "UPDATE entities SET archived_at = NULL, tier = 'reference', "
                "vector_indexed_at = NULL WHERE id = ? AND COALESCE(tier, '') != 'quarantine'",
                (db.entities[n]["id"],),
            )
            if cur.rowcount:
                revived_names.add(n)
            out["revived"] += cur.rowcount
        conn.commit()
        for n in plan.retire:
            row = db.entities[n]
            cur = conn.execute(
                "UPDATE entities SET archived_at = CURRENT_TIMESTAMP, tier = 'archive', "
                "vector_indexed_at = NULL WHERE id = ? AND archived_at IS NULL",
                (row["id"],),
            )
            if cur.rowcount:
                out["retired"] += 1
                audit.append(
                    {
                        "ts": ts,
                        "id": row["id"],
                        "name": n,
                        "prior_tier": row["tier"],
                        "reversal": "UPDATE entities SET archived_at=NULL, tier=? WHERE id=?",
                        "reversal_args": [row["tier"] or "reference", row["id"]],
                    }
                )
        conn.commit()
        post_vis: dict[str, tuple[str, bool]] = {
            n: (v, desired[n].visibility is not None)
            for n, v in plan.visibility_update
            if v != "private" and n in desired and (n in confirmed or n not in upserts)
        }
        for n in upserts:
            if n in confirmed and (n not in to_revive or n in revived_names):
                row = db.entities.get(n)
                cur_vis = db.visibilities.get(row["id"]) if (row and db.has_visibility_table) else None
                post_vis[n] = (_effective_visibility(desired[n], cur_vis), desired[n].visibility is not None)
        _apply_vis(post_vis)
        out["superseded"] = 0
        out["supersede_failures"] = []
        for name, successor in plan.supersede:
            ids = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT name, id FROM entities WHERE name IN (?, ?)", (name, successor)
                )
            }
            if name not in ids or successor not in ids:
                out["supersede_failures"].append([name, successor])
                continue
            prior = conn.execute(
                "SELECT superseded_by, valid_until FROM entities WHERE id = ?", (ids[name],)
            ).fetchone()
            cur = conn.execute(
                "UPDATE entities SET superseded_by = ?, "
                "valid_until = COALESCE(valid_until, CURRENT_TIMESTAMP), "
                "vector_indexed_at = NULL "
                "WHERE id = ? AND (superseded_by IS NULL OR superseded_by != ?)",
                (ids[successor], ids[name], ids[successor]),
            )
            if cur.rowcount:
                out["superseded"] += 1
                audit.append(
                    {
                        "ts": ts,
                        "id": ids[name],
                        "name": name,
                        "superseded_by": successor,
                        "reversal": "UPDATE entities SET superseded_by=?, valid_until=? WHERE id=?",
                        "reversal_args": [prior[0], prior[1], ids[name]],
                    }
                )
        conn.commit()
    finally:
        conn.close()
    if audit:
        state_dir.mkdir(parents=True, exist_ok=True)
        with open(state_dir / "reconcile_audit.jsonl", "a", encoding="utf-8") as fh:
            for a in audit:
                fh.write(json.dumps(a) + "\n")
    # Verify: every written name is now in the DB.
    ro = ro_connect(db_path)
    try:
        want = plan.add
        have = {r[0] for r in ro.execute("SELECT name FROM entities")}
        out["verify_missing_after_add"] = [n for n in want if n not in have]
    finally:
        ro.close()
    return out


def run(
    root: Path,
    db_path: Path,
    apply: bool = False,
    force: bool = False,
    revive: bool = False,
    max_retire: int | None = None,
    state_dir: Path = DEFAULT_STATE,
    writer: Any = None,
) -> tuple[dict[str, Any], int]:
    desired, dups = scan_tree(root)
    conn = ro_connect(db_path)
    try:
        db = load_db(conn, root)
        db.nothing_new = nothing_new(conn, desired, db)
    finally:
        conn.close()
    plan = build_plan(desired, dups, db)
    limit = retire_limit(plan.curated, max_retire)
    over = len(plan.retire) > limit
    report: dict[str, Any] = {
        "mode": "apply" if apply else "dry-run",
        "root": str(root),
        "db": str(db_path),
        "files_promotable": len(desired),
        "curated_live_entities": plan.curated,
        "counts": {
            "add": len(plan.add),
            "update": len(plan.update),
            "retire": len(plan.retire),
            "unmatched": len(plan.unmatched),
            "stale_archived": len(plan.stale_archived),
            "quarantined": len(plan.quarantined),
            "name_conflicts": len(plan.name_conflicts),
            "duplicate_names": len(plan.duplicate_names),
            "supersede": len(plan.supersede),
            "supersede_unknown_target": len(plan.supersede_unknown_target),
            "visibility_update": len(plan.visibility_update),
            "invalid_visibility": len(plan.invalid_visibility),
            "pulled_kept": len(plan.pulled_kept),
            "kept_new_text": len(plan.kept_new_text),
            "unchanged": plan.unchanged,
        },
        "retire_threshold": limit,
        "would_refuse_without_force": over,
        "add": plan.add,
        "update": plan.update,
        "retire": plan.retire,
        "unmatched": plan.unmatched,
        "stale_archived": plan.stale_archived,
        "quarantined": plan.quarantined,
        "name_conflicts": plan.name_conflicts,
        "duplicate_names": plan.duplicate_names,
        "supersede": plan.supersede,
        "supersede_unknown_target": plan.supersede_unknown_target,
        "visibility_update": plan.visibility_update,
        "invalid_visibility": plan.invalid_visibility,
        "pulled_kept": plan.pulled_kept,
        "kept_new_text": plan.kept_new_text,
    }
    if not apply:
        return report, 0
    if over and not force:
        report["refused"] = f"{len(plan.retire)} retires exceeds threshold {limit}; pass --force"
        return report, 3
    result = apply_plan(plan, desired, db, db_path, state_dir, writer, revive)
    report["applied"] = result
    # A supersede mark that could not be set leaves a replaced memory in recall.
    bad = (
        result["write_failures"]
        or result.get("supersede_failures")
        or result["verify_missing_after_add"]
    )
    return report, 4 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reconcile file memories into the DB (dry-run unless --apply).")
    ap.add_argument("--root", default=os.environ.get("EM_MEMORY_ROOT", str(DEFAULT_ROOT)))
    ap.add_argument("--db", default=os.environ.get("EM_RECONCILE_DB", str(DEFAULT_DB)))
    ap.add_argument(
        "--mcp-url",
        default=os.environ.get("EM_RECONCILE_MCP_URL")
        or os.environ.get("EM_CANARY_MCP_URL", "http://127.0.0.1:9106/mcp"),
    )
    ap.add_argument("--state-dir", default=os.environ.get("EM_STATE_DIR", str(DEFAULT_STATE)))
    ap.add_argument("--apply", action="store_true", help="write (default is a dry run)")
    ap.add_argument("--force", action="store_true", help="allow retires above the threshold")
    ap.add_argument("--revive", action="store_true", help="un-archive entities whose file exists")
    ap.add_argument("--max-retire", type=int, default=None)
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="print the full report even when an --apply pass changed nothing",
    )
    a = ap.parse_args(argv)
    root, db_path = Path(a.root).expanduser(), Path(a.db).expanduser()
    sd = Path(a.state_dir).expanduser()
    mode = "apply" if a.apply else "dry-run"
    report: dict[str, Any] = {}
    code = 2
    try:
        # Inside the try: a folder that cannot be read raises here, it does not answer False.
        missing = not root.is_dir() or not db_path.is_file()
        if not missing:
            report, code = run(
                root,
                db_path,
                apply=a.apply,
                force=a.force,
                revive=a.revive,
                max_retire=a.max_retire,
                state_dir=sd,
                writer=McpWriter(a.mcp_url) if a.apply else None,
            )
    except BaseException as exc:  # a cancelled server call is not an Exception
        if a.apply:  # recorded, then raised: the traceback still reaches the job's log
            err = f"{type(exc).__name__}: {exc}"[:500]
            _write_last(sd, {"mode": mode, "root": str(root), "db": str(db_path), "error": err, "exit_code": 1})
        raise
    if missing:
        msg = f"root or db missing: {root} {db_path}"
        print(msg, file=sys.stderr)
        if a.apply:  # a pass that could not start must not leave the last good result standing
            _write_last(sd, {"mode": mode, "root": str(root), "db": str(db_path), "error": msg, "exit_code": 2})
        return 2
    report["exit_code"] = code
    # When this pass finished, in the record itself: a copied or restored file keeps
    # this even though its modification time changes.
    report["ts"] = datetime.now(timezone.utc).isoformat()
    if a.apply:
        _write_last(sd, report)
    # Under launchd this runs every minute with stdout appended to a log file.
    # A pass that changed nothing prints nothing (about 2 MB a day otherwise);
    # reconcile_last.json is rewritten every pass and is the heartbeat.
    if a.verbose or not a.apply or code != 0 or _changed(report):
        print(json.dumps(report, indent=2))
    return code


def _write_last(sd: Path, report: dict[str, Any]) -> None:
    """Write reconcile_last.json whole. It is written beside the result and moved into
    place: the canary and the session hook read this file while a pass may be writing
    it, and half a record would be reported as an unreadable result."""
    report.setdefault("ts", datetime.now(timezone.utc).isoformat())
    sd.mkdir(parents=True, exist_ok=True)
    tmp = sd / f"reconcile_last.json.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp, sd / "reconcile_last.json")
    except BaseException:
        tmp.unlink(missing_ok=True)  # a full disk must not leave one file per pass behind
        raise


def _changed(report: dict[str, Any]) -> bool:
    applied = report.get("applied") or {}
    return bool(
        report.get("refused")
        or any(applied.get(k) for k in ("written", "retired", "revived", "superseded", "visibility_updated"))
        or any(applied.get(k) for k in ("kept_at_write", "replaced_after_write"))
        or applied.get("write_failures")
        or applied.get("supersede_failures")
        or applied.get("verify_missing_after_add")
    )


if __name__ == "__main__":
    sys.exit(main())
