#!/usr/bin/env python3
"""Undo reconcile retires of entities the replica pull imported from another node.

Before the pulled_kept rule, reconcile_file_memories archived pulled entities as
deleted files (2026-12-20: 20 entities, 13 from one node and 7 from another). The
pull then saw a changed hub copy and stopped updating them (hub_veto). This
reverses those retires and nothing else.

Selection, from reconcile_audit.jsonl: retire lines (they carry `prior_tier`)
whose entity id has a replica_pull_origin_v2 row. When one id was retired more
than once, the last line counts. An id is restored only when its row still
looks exactly as that retire left it, and the pull still shares it:
  - same name, archived, tier 'archive', not superseded;
  - archived_at is the retire's own time: reconcile writes CURRENT_TIMESTAMP in
    the same pass that logs the line, so archived_at lies between the line's
    second and RETIRE_WINDOW_S after it (a later archive is someone's decision);
  - the origin row is neither withdrawn nor revoked, and its origin_id is
    positive (the pull revokes, or renumbers to a negative id, an entity its
    peer stopped sharing);
  - prior_tier is one of the importer's live tiers, or exactly "" or null,
    which mean reference (what reconcile's own reversal uses).
Any other id is listed as skipped with a reason, and --apply then refuses the
whole run.

Output is ids and counts only, never names or observation text.

Dry run is the default and opens the database read-only. --apply needs
--expect N (the count the dry run printed), --backup PATH (a new file) and
--check-pull-dir DIR (the folder holding the hub's pull_import.py). Then:
  1. the state folder and its two files are checked, without creating anything:
     each file, if present, is a regular file that ends in a newline;
  2. the database is copied to PATH with SQLite's backup API; PATH is created
     exclusively, and the copy must pass integrity_check and hold every planned
     row as planned (name, archive time, tier, not superseded, origin live), or
     it is removed and the run refused;
  3. only then the state folder and restore_audit.jsonl are created or opened;
  4. in ONE transaction (BEGIN IMMEDIATE) each UPDATE re-checks name, archive
     time, tier, superseded_by and the origin row, and must change exactly one
     row; then the importer's own veto test must pass for every id (the digest
     recorded at import, compared the way the importer compares it, including
     its older digest form); the reversal lines are written and fsynced; only
     then COMMIT. Anything else rolls back (exit 4) and cuts the audit file back
     to where it was;
  5. after COMMIT one line in restore_runs.jsonl marks the run committed, with
     the database's identity (resolved path, device and inode), its ids and the
     entity count of the backup (recorded only: the live hub keeps growing).
--undo RUN replays one committed run in one transaction, with a fixed UPDATE
built from each line's checked fields (the id, the archive time and a known
tier); the SQL text in a line is never run. It refuses a run without its
committed line, another database, or any damaged line, and rolls back unless
each reversal changes one row. A reversal matches only a row still as the
restore left it (live, the restored tier, not superseded).

Exit: 0 ok; 2 bad arguments or missing files; 3 refused (skips, count, backup,
state folder, a database read error, an undo that does not fit); 4 the
transaction was rolled back; 5 restored, but the committed line could not be
written (the restore stands; --undo then refuses it; the backup holds the rows
before).

Gaps / not covered:
  - A deliberate re-archive of a restored entity within RETIRE_WINDOW_S of its
    retire line, with every other field unchanged, cannot be told from the
    retire and would be restored (Codex round 2 H1). The audit line does not
    record the archive time itself; RETIRE_WINDOW_S is a bound on one reconcile
    pass, measured on the incident (the 20 were archived in the same second as
    their line), not a proof.
  - The read-only open does not stop SQLite from creating -wal and -shm files
    beside a cleanly closed WAL database (Codex round 2 H5). The live hub is
    open by the server, so its sidecars already exist.
  - vector_indexed_at stays NULL (the retire cleared it), so the indexer must
    pick the rows up again; this is not checked here. The digest check proves
    the importer's veto test passes, not a full pull.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

PULL_ORIGIN_TABLE = "replica_pull_origin_v2"
DEFAULT_DB = Path.home() / ".claude/enhanced_memories/memory.db"
DEFAULT_STATE = Path.home() / ".local/state/enhanced-memory"
AUDIT_NAME = "restore_audit.jsonl"
RUNS_NAME = "restore_runs.jsonl"
# The importer's LIVE_TIERS (memory_replica/pull_import.py): the tiers a pulled entity can hold.
KNOWN_TIERS = frozenset({"core", "working", "long_term", "reference", "semantic", "episodic", "procedural"})
RETIRE_WINDOW_S = 300
ARCHIVE_FORMAT = "%Y-%m-%d %H:%M:%S"
_ORIGIN_LIVE = (
    "EXISTS (SELECT 1 FROM replica_pull_origin_v2 o WHERE o.entity_id = entities.id"
    " AND o.withdrawn_at IS NULL AND o.revoked_at IS NULL AND o.origin_id > 0)"
)
_UNDO_SQL = (
    "UPDATE entities SET archived_at = ?, tier = 'archive', vector_indexed_at = NULL "
    "WHERE id = ? AND archived_at IS NULL AND tier = ? AND superseded_by IS NULL"
)


class Refused(RuntimeError):
    """Messages carry ids and counts only."""


class RolledBack(RuntimeError):
    """Messages carry ids and counts only."""


def _uri(path: Path, mode: str) -> str:
    return "file:" + quote(str(path.resolve())) + "?mode=" + mode


def connect(path: Path, mode: str) -> sqlite3.Connection:
    conn = sqlite3.connect(_uri(path, mode), uri=True, isolation_level=None, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _identity(db: Path) -> dict:
    st = os.stat(db)
    return {"path": str(db.resolve()), "dev": st.st_dev, "ino": st.st_ino}


def read_retires(audit: Path) -> dict[int, dict]:
    """id -> the last retire line for it."""
    out: dict[int, dict] = {}
    with open(audit, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)  # a damaged audit file is an error, not a skip
            if isinstance(rec, dict) and "prior_tier" in rec and type(rec.get("id")) is int:
                out[rec["id"]] = rec
    return out


def _tier(prior) -> str | None:
    """The tier to restore: a known live tier; "" or null mean reference; anything else is None."""
    if prior is None or prior == "":
        return "reference"
    if type(prior) is str and prior in KNOWN_TIERS:
        return prior
    return None


def _has_origin(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ? COLLATE NOCASE", (PULL_ORIGIN_TABLE,)
    ).fetchone() is not None


def _retire_time_ok(archived_at, ts) -> bool:
    """archived_at (reconcile's CURRENT_TIMESTAMP) lies in the pass that wrote the line."""
    if type(archived_at) is not str or type(ts) is not str:
        return False
    try:
        at = datetime.strptime(archived_at, ARCHIVE_FORMAT).replace(tzinfo=timezone.utc)
        logged = datetime.fromisoformat(ts)
    except ValueError:
        return False
    if logged.tzinfo is None:
        return False
    start = logged.astimezone(timezone.utc).replace(microsecond=0)
    return start <= at <= start + timedelta(seconds=RETIRE_WINDOW_S)


def plan(conn: sqlite3.Connection, retires: dict[int, dict]) -> tuple[list[dict], dict[str, list[int]]]:
    if not _has_origin(conn):
        return [], {}
    pulled = {
        r[0]: (r[1], r[2], r[3])
        for r in conn.execute(
            "SELECT entity_id, withdrawn_at, revoked_at, origin_id FROM replica_pull_origin_v2"
        )
    }
    restore: list[dict] = []
    skipped: dict[str, list[int]] = {}
    for eid in sorted(retires):
        if eid not in pulled:
            continue  # an own entity: its retire stands
        rec = retires[eid]
        withdrawn, revoked, origin_id = pulled[eid]
        row = conn.execute(
            "SELECT name, archived_at, tier, superseded_by FROM entities WHERE id = ?", (eid,)
        ).fetchone()
        tier = _tier(rec["prior_tier"])
        reason = None
        if row is None:
            reason = "entity_gone"
        elif row[0] != rec.get("name"):
            reason = "renamed"
        elif row[1] is None:
            reason = "already_live"
        elif row[2] != "archive":
            reason = "tier_changed"
        elif row[3] is not None:
            reason = "superseded"
        elif withdrawn is not None:
            reason = "withdrawn_by_pull"
        elif revoked is not None:
            reason = "revoked_by_pull"
        elif type(origin_id) is not int or origin_id <= 0:
            reason = "not_shared_by_peer"
        elif tier is None:
            reason = "bad_prior_tier"
        elif not _retire_time_ok(row[1], rec.get("ts")):
            reason = "archived_after_retire"
        if reason:
            skipped.setdefault(reason, []).append(eid)
            continue
        restore.append({"id": eid, "name": row[0], "tier": tier, "archived_at": row[1], "retired_ts": rec.get("ts")})
    return restore, skipped


def load_importer(pull_dir: Path):
    """The hub's pull_import.py, loaded without writing a bytecode cache anywhere."""
    spec = importlib.util.spec_from_file_location("pull_import_check", pull_dir / "pull_import.py")
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def check_digests(conn: sqlite3.Connection, ids: list[int], mod) -> dict[str, list[int]]:
    """The importer's hub_veto test for each id, version-aware like the importer: a row recorded
    under older digest rules (rules_v below RULES_V, or none) is compared with its older fields."""
    hcols = mod._cols(conn, "entities")
    scope_ok = {"entity_name", "scope"} <= mod._cols(conn, "memory_scope")
    rules_now = getattr(mod, "RULES_V", None)
    legacy_fields = getattr(mod, "_R5_FIELDS", None)
    out: dict[str, list[int]] = {"digest_match": [], "digest_mismatch": []}
    for eid in ids:
        rec = conn.execute(
            "SELECT hub_digest, rules_v FROM replica_pull_origin_v2 WHERE entity_id = ?", (eid,)
        ).fetchone()
        if rec is None:
            out["digest_mismatch"].append(eid)
            continue
        legacy = rules_now is not None and (rec[1] is None or rec[1] < rules_now)
        if legacy and legacy_fields is None:
            out["digest_mismatch"].append(eid)  # an older row and no way to compare it: refuse
            continue
        cur = (mod._hub_digest(conn, eid, hcols, scope_ok, legacy_fields) if legacy
               else mod._hub_digest(conn, eid, hcols, scope_ok))
        out["digest_match" if cur == rec[0] else "digest_mismatch"].append(eid)
    return out


def _integrity_ok(conn: sqlite3.Connection) -> bool:
    """True only for SQLite's single "ok"; a file too damaged to check is not ok."""
    try:
        return conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    except sqlite3.DatabaseError:
        return False


def backup(db: Path, dest: Path, restore: list[dict]) -> int:
    """Copy db to a new file dest and check the copy itself; remove it if the check fails."""
    try:
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        raise Refused("backup path exists") from None
    except OSError as e:
        raise Refused(f"backup path cannot be created: {e.strerror}") from None
    os.close(fd)
    try:
        src = connect(db, "ro")
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
        finally:
            src.close()
            dst.close()
        chk = connect(dest, "ro")
        try:
            ok = _integrity_ok(chk)
            n = chk.execute("SELECT count(*) FROM entities").fetchone()[0]
            bad = [
                r["id"] for r in restore
                if chk.execute(
                    "SELECT name, archived_at, tier, superseded_by IS NULL, "
                    "EXISTS (SELECT 1 FROM replica_pull_origin_v2 o WHERE o.entity_id = entities.id "
                    "AND o.withdrawn_at IS NULL AND o.revoked_at IS NULL AND o.origin_id > 0) "
                    "FROM entities WHERE id = ?",
                    (r["id"],),
                ).fetchone() != (r["name"], r["archived_at"], "archive", 1, 1)
            ]
        finally:
            chk.close()
        if not ok or bad:
            raise Refused(f"backup check failed: integrity {'ok' if ok else 'not ok'}; "
                          f"planned rows not in the copy as planned: {bad}")
        return n
    except BaseException:
        dest.unlink()
        raise


def _reversal(run: str, r: dict) -> dict:
    return {"ts": run, "run": run, "id": r["id"], "restored_tier": r["tier"], "archived_at": r["archived_at"],
            "retired_ts": r["retired_ts"]}


def _rollback(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        conn.execute("ROLLBACK")


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def apply(db: Path, restore: list[dict], mod, audit_fh, run: str) -> dict[str, int]:
    """Restore in one transaction; the reversals reach disk before COMMIT, and a
    failure before COMMIT cuts the audit file back to where it was."""
    fd = audit_fh.fileno()
    start = os.fstat(fd).st_size
    conn = connect(db, "rw")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for r in restore:
                cur = conn.execute(
                    "UPDATE entities SET archived_at = NULL, tier = ? "
                    "WHERE id = ? AND name = ? AND archived_at = ? AND tier = 'archive' "
                    "AND superseded_by IS NULL "
                    "AND EXISTS (SELECT 1 FROM replica_pull_origin_v2 o WHERE o.entity_id = entities.id "
                    "AND o.withdrawn_at IS NULL AND o.revoked_at IS NULL AND o.origin_id > 0)",
                    (r["tier"], r["id"], r["name"], r["archived_at"]),
                )
                if cur.rowcount != 1:
                    raise RolledBack(f"id {r['id']} changed since the plan")
            dig = check_digests(conn, [r["id"] for r in restore], mod)
            if dig["digest_mismatch"]:
                raise RolledBack(f"the importer would still veto ids {dig['digest_mismatch']}")
            _write_all(fd, "".join(json.dumps(_reversal(run, r)) + "\n" for r in restore).encode())
            os.fsync(fd)
            conn.execute("COMMIT")
        except BaseException:
            _rollback(conn)
            if os.fstat(fd).st_size != start:
                os.ftruncate(fd, start)
                os.fsync(fd)
            raise
    finally:
        conn.close()
    return {k: len(v) for k, v in dig.items()}


def _lines(path: Path) -> list[dict]:
    """Every line of a state file as an object; any damaged line refuses."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                raise Refused(f"{path.name} line {n} is damaged") from None
            if not isinstance(rec, dict):
                raise Refused(f"{path.name} line {n} is damaged")
            out.append(rec)
    return out


def _undo_args(rec: dict) -> tuple:
    eid, at, tier = rec.get("id"), rec.get("archived_at"), rec.get("restored_tier")
    if type(eid) is not int or type(tier) is not str or tier not in KNOWN_TIERS or type(at) is not str:
        raise Refused("a reversal line has fields that do not fit")
    try:
        datetime.strptime(at, ARCHIVE_FORMAT)
    except ValueError:
        raise Refused(f"the reversal for id {eid} has no valid archive time") from None
    return at, eid, tier


def undo(db: Path, state: Path, run: str, expect: int) -> int:
    runs = [r for r in _lines(state / RUNS_NAME) if r.get("run") == run and r.get("committed") is True]
    if len(runs) != 1:
        raise Refused("this run has no committed line")
    if runs[0].get("db") != _identity(db):
        raise Refused("this run restored another database")
    lines = [r for r in _lines(state / AUDIT_NAME) if r.get("run") == run]
    args = [_undo_args(r) for r in lines]
    if sorted(a[1] for a in args) != sorted(runs[0].get("ids") or []):
        raise Refused("the reversal lines do not match the committed run")
    if len(args) != expect:
        raise Refused(f"run has {len(args)} reversals, expected {expect}")
    conn = connect(db, "rw")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            for a in args:
                cur = conn.execute(_UNDO_SQL, a)
                if cur.rowcount != 1:
                    raise RolledBack(f"reversal for id {a[1]} matched {cur.rowcount} rows")
            conn.execute("COMMIT")
        except BaseException:
            _rollback(conn)
            raise
    finally:
        conn.close()
    return len(args)


def _state_ready(state: Path) -> str | None:
    """Why the state folder cannot take the two files, or None. Creates nothing."""
    if state.exists() or state.is_symlink():
        if not state.is_dir():
            return "state folder is not a folder"
        if not os.access(state, os.W_OK | os.X_OK):
            return "state folder is not writable"
        for name in (AUDIT_NAME, RUNS_NAME):
            p = state / name
            if p.is_symlink() or (p.exists() and not p.is_file()):
                return f"state folder cannot take {name}"
            if p.exists():
                if not os.access(p, os.W_OK):
                    return f"state folder cannot take {name}: not writable"
                with open(p, "rb") as fh:
                    if fh.seek(0, 2) and (fh.seek(-1, 2), fh.read(1))[1] != b"\n":
                        return f"{name} does not end with a newline"
        return None
    parent = state.parent
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        return "state folder cannot be created"
    return None


def _open_append(path: Path):
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, "ab", buffering=0)


def _say(report: dict, code: int) -> int:
    print(json.dumps(report, indent=2))
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Restore pulled entities that reconcile retired (dry run unless --apply).")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE))
    ap.add_argument("--audit", default=None, help="default: <state-dir>/reconcile_audit.jsonl")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--expect", type=int, default=None, help="with --apply or --undo: the count the dry run printed")
    ap.add_argument("--backup", default=None, help="with --apply: a new file to copy the database to first")
    ap.add_argument("--check-pull-dir", default=None, help="folder holding the hub's pull_import.py")
    ap.add_argument("--undo", default=None, metavar="RUN", help="replay the reversals of committed restore run RUN")
    a = ap.parse_args(argv)
    db = Path(a.db).expanduser()
    state = Path(a.state_dir).expanduser()
    if a.undo is not None:
        if a.expect is None or a.apply:
            return _say({"error": "--undo needs --expect and no --apply"}, 2)
        if not db.is_file() or not (state / AUDIT_NAME).is_file() or not (state / RUNS_NAME).is_file():
            return _say({"error": "db or restore state files missing"}, 2)
        try:
            return _say({"mode": "undo", "undone": undo(db, state, a.undo, a.expect)}, 0)
        except Refused as exc:
            return _say({"mode": "undo", "refused": str(exc)}, 3)
        except (RolledBack, sqlite3.Error) as exc:
            return _say({"mode": "undo", "rolled_back": str(exc) if isinstance(exc, RolledBack)
                         else type(exc).__name__}, 4)
    audit = Path(a.audit).expanduser() if a.audit else state / "reconcile_audit.jsonl"
    if not db.is_file() or not audit.is_file():
        return _say({"error": "db or audit file missing"}, 2)
    if a.apply and (a.expect is None or not a.backup or not a.check_pull_dir):
        return _say({"error": "--apply needs --expect, --backup and --check-pull-dir"}, 2)
    pull_dir = Path(a.check_pull_dir).expanduser() if a.check_pull_dir else None
    if pull_dir and not (pull_dir / "pull_import.py").is_file():
        return _say({"error": "no pull_import.py in --check-pull-dir"}, 2)
    mod = load_importer(pull_dir) if pull_dir else None
    retires = read_retires(audit)
    ro = connect(db, "ro")
    try:
        restore, skipped = plan(ro, retires)
        ids = [r["id"] for r in restore]
        report: dict = {
            "mode": "apply" if a.apply else "dry-run",
            "retire_lines": len(retires),
            "restore": len(ids),
            "restore_ids": ids,
            "restore_by_tier": {t: sum(1 for r in restore if r["tier"] == t) for t in sorted({r["tier"] for r in restore})},
            "skipped": {k: v for k, v in sorted(skipped.items())},
        }
        if mod:
            report["before"] = {k: len(v) for k, v in check_digests(ro, ids, mod).items()}
    except sqlite3.Error as exc:
        return _say({"refused": f"database read failed: {type(exc).__name__}"}, 3)
    finally:
        ro.close()
    if not a.apply:
        return _say(report, 0)
    if skipped or len(ids) != a.expect:
        report["refused"] = f"restore {len(ids)} vs expect {a.expect}; skipped {sum(map(len, skipped.values()))}"
        return _say(report, 3)
    why = _state_ready(state)
    if why:
        report["refused"] = why
        return _say(report, 3)
    dest = Path(a.backup).expanduser()
    try:
        report["backup_entities"] = backup(db, dest, restore)
    except Refused as exc:
        report["refused"] = str(exc)
        return _say(report, 3)
    except (OSError, sqlite3.Error) as exc:
        report["refused"] = f"backup failed: {type(exc).__name__}"
        return _say(report, 3)
    try:
        state.mkdir(parents=True, exist_ok=True)
        audit_fh = _open_append(state / AUDIT_NAME)
    except OSError as exc:
        dest.unlink()
        report["refused"] = f"state folder cannot take {AUDIT_NAME}: {exc.strerror}"
        return _say(report, 3)
    run = datetime.now(timezone.utc).isoformat()
    with audit_fh:
        try:
            report["after"] = apply(db, restore, mod, audit_fh, run)
        except RolledBack as exc:
            report["rolled_back"] = str(exc)
            return _say(report, 4)
        except (OSError, sqlite3.Error) as exc:
            report["rolled_back"] = type(exc).__name__
            return _say(report, 4)
    report["restored"] = len(restore)
    report["run"] = run
    try:
        with _open_append(state / RUNS_NAME) as fh:
            _write_all(fh.fileno(), (json.dumps({"run": run, "committed": True, "ids": ids, "db": _identity(db),
                                                 "entities_at_backup": report["backup_entities"]})
                                     + "\n").encode())
            os.fsync(fh.fileno())
    except OSError as exc:
        report["undo_record"] = f"not written: {exc.strerror}; --undo will refuse this run; the backup holds the rows before"
        return _say(report, 5)
    return _say(report, 0)


if __name__ == "__main__":
    sys.exit(main())
