#!/usr/bin/env python3
"""Take back the citation marks that were made on whole sessions, before the limit of 2026-12-30.

Until then ops/citation_feedback.py scored everything an agent wrote after an injection, and in a
long session nearly every note got the mark. This removes
  - retrieval_utility rows with source 'recall_gate_transcript' whose evidence does not begin with
    citation_feedback.MARK_PREFIX;
  - retrieval_log rows with source 'recall_gate' (written by the same job, never by a search) whose
    pair of session and note has no row with that prefix.
Marks made with the limit, all rows of searches and all notes stay as they are.

Install the repaired citation_feedback.py first: the old one writes the marks again within 15
minutes. The repaired one scores the pairs again at its next run, as far as their transcripts still
exist; until then the report shows less citation coverage.

    take_back_marks.py [--db PATH]                          counts only, opens the store read-only
    take_back_marks.py [--db PATH] --apply --backup PATH    PATH: a new file, gets a full copy first

--apply copies the store with SQLite's backup API, checks the copy, and removes the rows in one
transaction. It rolls back when the store no longer holds exactly the rows that the copy holds
(the scheduled job wrote in between): run it again. To undo, put the copy back while the memory
service is stopped. Output is counts only.

Exit: 0 ok; 2 bad arguments or no such store or tables; 3 the backup failed; 4 rolled back.

Gaps / not covered: about half of the utility rows are older than the merge of 2026-12-30. They are
removed too: every run sets their time anew, so a date cannot tell them apart, and the same scorer
made them. What the learner took from the marks stays in its weights
(~/.local/state/enhanced-memory/neural_controller, shared between nodes by sync_neural_cluster.py).
A mark on a search row (source not 'recall_gate') is counted, not removed; on 2026-12-30 there was none.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory_paths import get_db_path  # noqa: E402
from ops.citation_feedback import MARK_PREFIX  # noqa: E402

_ARGS = {"n": len(MARK_PREFIX), "prefix": MARK_PREFIX}
_COUNT_UTILITY = (
    "SELECT COUNT(*), COALESCE(SUM(cited), 0) FROM retrieval_utility "
    "WHERE source = 'recall_gate_transcript' "
    "AND substr(COALESCE(evidence, ''), 1, :n) <> :prefix"
)
_COUNT_LOG = (
    "SELECT COUNT(*), COALESCE(SUM(cited), 0) FROM retrieval_log "
    "WHERE source = 'recall_gate' AND NOT EXISTS ("
    "SELECT 1 FROM retrieval_utility u "
    "WHERE u.session_id = retrieval_log.session_id AND u.entity_id = retrieval_log.entity_id "
    "AND u.source = 'recall_gate_transcript' "
    "AND substr(COALESCE(u.evidence, ''), 1, :n) = :prefix)"
)
_DELETE_UTILITY = (
    "DELETE FROM retrieval_utility "
    "WHERE source = 'recall_gate_transcript' "
    "AND substr(COALESCE(evidence, ''), 1, :n) <> :prefix"
)
_DELETE_LOG = (
    "DELETE FROM retrieval_log "
    "WHERE source = 'recall_gate' AND NOT EXISTS ("
    "SELECT 1 FROM retrieval_utility u "
    "WHERE u.session_id = retrieval_log.session_id AND u.entity_id = retrieval_log.entity_id "
    "AND u.source = 'recall_gate_transcript' "
    "AND substr(COALESCE(u.evidence, ''), 1, :n) = :prefix)"
)


def old_marks(conn: sqlite3.Connection) -> dict[str, int]:
    u_rows, u_cited = conn.execute(_COUNT_UTILITY, _ARGS).fetchone()
    l_rows, l_cited = conn.execute(_COUNT_LOG, _ARGS).fetchone()
    return {"utility_rows": u_rows, "utility_cited": u_cited, "log_rows": l_rows, "log_cited": l_cited}


def _back_up(src: sqlite3.Connection, dest: Path) -> dict[str, int]:
    """Copy the store to the new file `dest`, check the copy, and return the marks it holds."""
    os.close(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        copy = sqlite3.connect(str(dest))
        try:
            src.backup(copy)
            verdict = copy.execute("PRAGMA quick_check").fetchone()[0]
            if verdict != "ok":
                raise sqlite3.DatabaseError("the copy did not pass quick_check")
            return old_marks(copy)
        finally:
            copy.close()
    except BaseException:
        dest.unlink()
        raise


def _remove(db: Path, expected: dict[str, int]) -> bool:
    """Remove the marks in one transaction, or nothing when they are not the expected ones."""
    conn = sqlite3.connect(str(db), timeout=30, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            found = old_marks(conn)
            log_rows = conn.execute(_DELETE_LOG, _ARGS).rowcount
            utility_rows = conn.execute(_DELETE_UTILITY, _ARGS).rowcount
            fits = found == expected and (log_rows, utility_rows) == (found["log_rows"], found["utility_rows"])
            conn.execute("COMMIT" if fits else "ROLLBACK")
            return fits
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(get_db_path()))
    ap.add_argument("--apply", action="store_true", help="remove the marks; needs --backup")
    ap.add_argument("--backup", help="with --apply: a new file for a full copy of the store")
    args = ap.parse_args(argv)
    db = Path(args.db).expanduser().resolve()
    report: dict = {"mode": "apply" if args.apply else "dry-run", "db": str(db)}

    def say(code: int, **more: object) -> int:
        print(json.dumps({**report, **more}, indent=2))
        return code

    if args.apply and not args.backup:
        return say(2, error="--apply needs --backup PATH")
    if not db.is_file():
        return say(2, error="no such store")
    try:
        conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=30)
        try:
            report["old_marks"] = old_marks(conn)
            report["cited_search_rows_not_touched"] = conn.execute(
                "SELECT COUNT(*) FROM retrieval_log WHERE cited = 1 AND COALESCE(source, '') <> 'recall_gate'"
            ).fetchone()[0]
            if not args.apply:
                return say(0)
            dest = Path(args.backup).expanduser()
            try:
                expected = _back_up(conn, dest)
            except (OSError, sqlite3.Error) as exc:
                return say(3, error=f"backup failed, nothing removed: {type(exc).__name__}: {exc}")
        finally:
            conn.close()
        report["backup"] = str(dest)
        if not _remove(db, expected):
            return say(4, error="the store changed after the backup, nothing removed; run it again")
    except sqlite3.Error as exc:
        return say(4 if "backup" in report else 2, error=f"{type(exc).__name__}: {exc}")
    return say(0, removed=expected)


if __name__ == "__main__":
    sys.exit(main())
