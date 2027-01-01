#!/usr/bin/env python3
"""Give the pattern entries that were stored without a text the text that a new one gets.

Until 2026-12-31 agi/consolidation.py stored a row for each pattern but no text, so a search
returned a bare name. The job history (consolidation_jobs) still holds what each run found.

    fill_pattern_texts.py look  STORE                  counts only, opens the store read-only
    fill_pattern_texts.py apply STORE --backup PATH    PATH: a new file, gets a full copy first
    fill_pattern_texts.py undo  STORE                  removes the texts that apply added

An entry is filled when its name starts with `pattern_`, it has no row in `observations`, and one
completed run of this store made it: the run stored at least one new entry, the entry was created
between the start and the end of the run, its name and type are those of a pattern in the result of
the run, and where the store recorded who made the entry (since 2026-12-23) it names this run.
Count and window come from that run. Any other entry stays as it is and is counted under `stay`:
  no_run         no run of this store made it, or the run kept no result or no window
  runs_disagree  more than one run fits, and they give different texts; or more entries fit a run
                 than it stored, with and without a text, so some have another maker
  imported       the replica pull brought it from another computer (a changed copy ends its updates)
A run whose record cannot be read is left out and counted as `runs_unreadable`; so is a run in the
hour that the clock repeats in autumn, because its time is not known.

apply copies the store with SQLite's backup API and checks the copy. Then it adds all texts in one
transaction, together with a record of each in the table `pattern_text_fill`. With nothing to fill
it writes nothing, no copy either. undo removes a text only while it is unchanged; one that was
changed since stays, with its record, and is counted. The table remains. The way back is undo: the
copy lacks what others wrote after it was made.

Nothing else changes: not the rank, the dates or the hidden state of an entry. The index of words
follows by the triggers of the store, at once. The vector index follows by the sweep that server.py
runs each 5 minutes (vector_write_indexer.sweep): it makes a vector again when a text is newer than
the vector, and it leaves hidden entries out. No service has to be told or started again. A vector
from the same second as the text would not count as older, so apply clears its `vector_indexed_at`.
`waiting_for_index` in the output of look says how many vectors are still to be made. undo clears
`vector_indexed_at` of an entry whose vector holds the text, so the sweep makes it again.

Run it on the computer whose store it is, with the Python of the memory service: the history has
local times, the entries have UTC. With another time zone the times of the runs are wrong.
Output is counts only.

Exit: 0 ok; 2 bad arguments, or not a store of the present service; 3 the copy failed; 4 rolled
back. After 2, 3 and 4 the store is as it was.

Gaps / not covered: the count and the window are those that the run recorded. It recorded the window
when it was planned, some milliseconds before the time that a new text has, and the program from
before 2026-06-09 read a shorter window. If the sweep makes the vector of an entry during apply or
undo, that vector can keep the state from before the change: run either one when
`waiting_for_index` is 0. The sweep is not run here: where no server.py runs, the vectors wait
for the next one.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agi.consolidation import pattern_text  # noqa: E402

_COLUMNS = {
    "entities": {"id", "name", "entity_type", "tier", "created_at", "compressed_data",
                 "archived_at", "superseded_by", "vector_indexed_at"},
    "observations": {"id", "entity_id", "content", "created_at"},
}
_PATTERNS = """
    SELECT e.id, e.name, e.entity_type, e.created_at, e.compressed_data IS NOT NULL,
           EXISTS (SELECT 1 FROM observations o WHERE o.entity_id = e.id)
    FROM entities e
    WHERE substr(e.name, 1, 8) = 'pattern_'
    ORDER BY e.id"""
_RUNS = """
    SELECT job_id, memories_promoted, results_summary,
           started_at, completed_at, time_window_start, time_window_end
    FROM consolidation_jobs
    WHERE job_type = 'pattern_extraction' AND status = 'completed'
      AND started_at IS NOT NULL AND completed_at IS NOT NULL
      AND time_window_start IS NOT NULL AND time_window_end IS NOT NULL
      AND results_summary IS NOT NULL"""
_RECORD = """
    CREATE TABLE IF NOT EXISTS pattern_text_fill (
        observation_id INTEGER PRIMARY KEY,
        entity_id INTEGER NOT NULL,
        content TEXT NOT NULL,
        filled_at TIMESTAMP NOT NULL
    )"""
_FILLED = """
    SELECT COUNT(*) FROM pattern_text_fill f
      JOIN observations o ON o.id = f.observation_id AND o.entity_id = f.entity_id
      JOIN entities e ON e.id = f.entity_id"""
# Of these, the ones that vector_write_indexer.pending_ids takes.
_WAITING = _FILLED + """
    WHERE COALESCE(e.tier, '') NOT IN ('archive', 'quarantine')
      AND e.superseded_by IS NULL AND e.archived_at IS NULL
      AND (e.vector_indexed_at IS NULL OR e.vector_indexed_at < f.filled_at)"""


def connect(db: Path, mode: str) -> sqlite3.Connection:
    return sqlite3.connect(f"{db.as_uri()}?mode={mode}", uri=True, timeout=30, isolation_level=None)


def has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


def check_store(conn: sqlite3.Connection) -> None:
    for table, needed in _COLUMNS.items():
        missing = needed - {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if missing:
            raise sqlite3.DatabaseError(f"table {table} lacks {', '.join(sorted(missing))}")


def _utc(moment: datetime) -> str:
    """A local time of the job history as entities.created_at has it."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _found_by(job_id: int, promoted: int, summary: str, *times: str) -> list[tuple]:
    """(name, type, start, end, job, stored, text) of each entry that this run can have made."""
    started, completed, start, end = map(datetime.fromisoformat, times)
    hours = (end - start).total_seconds() / 3600
    if hours <= 0 or any(_utc(t) != _utc(t.replace(fold=1)) for t in (started, completed, start, end)):
        raise ValueError("the times of this run are not known")
    result = json.loads(summary)
    stored = promoted - result.get("semantic_concepts_created", 0)
    if stored < 1:
        return []  # it met only entries that were there already
    # A new text has the offset of the end for both times.
    local_end = end.astimezone()
    local_start = local_end - (end - start)
    found = []
    for pattern in result.get("patterns") or []:
        kind, count = pattern["type"], pattern["frequency"]
        if type(kind) is not str or type(count) is not int or count < 1:
            raise TypeError("a pattern without a type or a count")
        text = pattern_text(
            count, kind, int(hours) if hours.is_integer() else hours, local_start, local_end
        )
        for day in {f"{started:%Y%m%d}", f"{completed:%Y%m%d}"}:
            found.append((f"pattern_{kind}_{day}", f"pattern_{kind}",
                          _utc(started), _utc(completed), f"job:{job_id}", stored, text))
    return found


def runs(conn: sqlite3.Connection) -> tuple[dict[tuple[str, str], list[tuple]], int]:
    """(name, type) of an entry -> the runs that can have made it; and the unreadable runs."""
    made, unreadable = defaultdict(list), 0
    if has_table(conn, "consolidation_jobs"):
        for row in conn.execute(_RUNS):
            try:
                found = _found_by(*row)
            except (ValueError, KeyError, TypeError, AttributeError):
                unreadable += 1
                continue
            for name, entity_type, *run in found:
                made[name, entity_type].append(run)
    return made, unreadable


def makers(conn: sqlite3.Connection) -> dict[int, str]:
    """Entry -> the run that the store recorded as its maker, or "" for any other maker."""
    if not has_table(conn, "entity_origin"):
        return {}
    return {
        entity_id: session if agent == "agi/consolidation" else ""
        for entity_id, agent, session in conn.execute(
            "SELECT entity_id, agent, session FROM entity_origin WHERE action = 'create' ORDER BY id DESC"
        )
    }


def plan(conn: sqlite3.Connection) -> tuple[list[tuple[int, str]], dict[str, object]]:
    """The entries to fill, each with its text, and how many stay as they are."""
    imported = set()
    if has_table(conn, "replica_pull_origin_v2"):
        imported = {row[0] for row in conn.execute("SELECT entity_id FROM replica_pull_origin_v2")}
    made, unreadable = runs(conn)
    maker = makers(conn)
    fits, has_text = {}, set()
    fill, stay = [], {"no_run": 0, "runs_disagree": 0, "imported": 0}
    for entity_id, name, entity_type, created_at, packed, text in conn.execute(_PATTERNS):
        if text:
            has_text.add(entity_id)
        if entity_id in imported:
            stay["imported"] += not text
            continue
        fits[entity_id] = [
            run for first, last, *run in made.get((name, entity_type), ())
            if first <= str(created_at) <= last and maker.get(entity_id, run[0]) == run[0]
            and not packed  # the extraction never packs an entry
        ]
    entries = Counter(job for found in fits.values() for job, _, _ in found)
    for entity_id, found in fits.items():
        if entity_id in has_text:
            continue  # it only counts as one that its run stored
        if not found:
            stay["no_run"] += 1
        elif len({text for *_, text in found}) > 1 or any(entries[job] > n for job, n, _ in found):
            stay["runs_disagree"] += 1
        else:
            fill.append((entity_id, found[0][-1]))
    return fill, {"stay": stay, "runs_unreadable": unreadable}


def counts(conn: sqlite3.Connection) -> dict[str, object]:
    fill, stay = plan(conn)
    recorded = has_table(conn, "pattern_text_fill")
    return {
        "to_fill": len(fill),
        **stay,
        "filled_by_this_tool": conn.execute(_FILLED).fetchone()[0] if recorded else 0,
        "waiting_for_index": conn.execute(_WAITING).fetchone()[0] if recorded else 0,
    }


def back_up(conn: sqlite3.Connection, dest: Path) -> None:
    """Copy the store to the new file `dest` and check the copy."""
    os.close(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        with closing(sqlite3.connect(str(dest))) as copy:
            conn.backup(copy)
            if copy.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("the copy did not pass quick_check")
    except BaseException:
        dest.unlink()
        raise


def add_texts(conn: sqlite3.Connection) -> dict[str, object]:
    fill, _ = plan(conn)
    if fill:
        conn.execute(_RECORD)
    now = conn.execute("SELECT CURRENT_TIMESTAMP").fetchone()[0]
    for entity_id, text in fill:
        # It has no text now, so a record from before is of one that somebody removed.
        conn.execute("DELETE FROM pattern_text_fill WHERE entity_id = ?", (entity_id,))
        observation_id = conn.execute(
            "INSERT INTO observations (entity_id, content, created_at) VALUES (?, ?, ?)",
            (entity_id, text, now),
        ).lastrowid
        conn.execute(
            "INSERT INTO pattern_text_fill (observation_id, entity_id, content, filled_at) "
            "VALUES (?, ?, ?, ?)",
            (observation_id, entity_id, text, now),
        )
        conn.execute(
            "UPDATE entities SET vector_indexed_at = NULL WHERE id = ? AND vector_indexed_at >= ?",
            (entity_id, now),
        )
    return {"filled": len(fill), **counts(conn)}


def remove_texts(conn: sqlite3.Connection) -> dict[str, object]:
    result = {"removed": 0, "changed_since": 0, "already_gone": 0}
    if not has_table(conn, "pattern_text_fill"):
        return result
    for observation_id, entity_id, text, filled_at in conn.execute(
        "SELECT observation_id, entity_id, content, filled_at FROM pattern_text_fill"
    ).fetchall():
        there = conn.execute(
            "SELECT content = ? AND created_at = ? FROM observations WHERE id = ? AND entity_id = ?",
            (text, filled_at, observation_id, entity_id),
        ).fetchone()
        if there and not there[0]:
            result["changed_since"] += 1
            continue
        result["removed" if there else "already_gone"] += 1
        if there:
            conn.execute("DELETE FROM observations WHERE id = ?", (observation_id,))
        conn.execute(
            "UPDATE entities SET vector_indexed_at = NULL WHERE id = ? AND vector_indexed_at >= ?",
            (entity_id, filled_at),
        )
        conn.execute("DELETE FROM pattern_text_fill WHERE observation_id = ?", (observation_id,))
    return result


def in_one_write(db: Path, change) -> dict[str, object]:
    with closing(connect(db, "rw")) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            result = change(conn)
            conn.execute("COMMIT")
            return result
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("look", "apply", "undo"))
    ap.add_argument("store", type=Path, help="the memory.db of this computer")
    ap.add_argument("--backup", type=Path, help="with apply: a new file for a full copy of the store")
    args = ap.parse_args(argv)
    db = args.store.expanduser().resolve()
    report: dict[str, object] = {"mode": args.mode, "store": str(db)}

    def say(code: int, **more: object) -> int:
        print(json.dumps({**report, **more}, indent=2))
        return code

    if (args.mode == "apply") != (args.backup is not None):
        return say(2, error="apply needs --backup PATH, look and undo do not take it")
    if not db.is_file():
        return say(2, error="no such store")
    try:
        with closing(connect(db, "ro")) as conn:
            check_store(conn)
            if args.mode != "undo":
                conn.execute("BEGIN")  # all counts, and the copy, of one moment
                found = counts(conn)
                if args.mode == "look" or not found["to_fill"]:
                    return say(0, **found)
                try:
                    back_up(conn, args.backup.expanduser())
                except (OSError, sqlite3.Error) as exc:
                    return say(3, error=f"no copy, nothing changed: {type(exc).__name__}: {exc}")
                report["backup"] = str(args.backup)
    except sqlite3.Error as exc:
        return say(2, error=f"{type(exc).__name__}: {exc}")
    try:
        return say(0, **in_one_write(db, add_texts if args.mode == "apply" else remove_texts))
    except sqlite3.Error as exc:
        return say(4, error=f"nothing changed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
