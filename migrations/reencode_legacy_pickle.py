#!/usr/bin/env python3
"""One-shot: re-encode zlib+pickle payloads as zlib+JSON.

Targets entities.compressed_data and memory_versions.compressed_data. Reads go
through payload_codec's no-globals unpickler, so a payload that would import
or call anything is reported and left alone, never executed. A row is only
rewritten when the decoded object survives a JSON round trip unchanged
(tuples, sets, non-string keys would not), so no value silently changes.

DRY RUN BY DEFAULT: without --apply nothing is written and the database is
opened read-only. --db is required (no default path, so a bare invocation can
never touch the live store). With --apply: batched transactions
(--batch rows each) under the connection's busy timeout, entities.checksum
and compressed_size are refreshed to match the new blob, and a second pass
verifies every rewritten row decodes to the same object it did before.

After a clean --apply, set ENHANCED_MEMORY_LEGACY_PICKLE=0 on the daemon and the
server; payload_codec then raises on any pickled row instead of reading it,
and the guarded read path can be deleted.

Usage:
    python3 migrations/reencode_legacy_pickle.py --db /path/memory.db            # dry run
    python3 migrations/reencode_legacy_pickle.py --db /path/memory.db --apply

Gaps / not covered: does not stop a concurrent writer (take the daemon down or
accept that rows written meanwhile are JSON already); memory_versions rows are
rewritten in place, so a restored older backup would carry pickles again.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import payload_codec  # noqa: E402

TABLES = ("entities", "memory_versions")


def _classify(blob):
    """('pickle', obj, new_blob) | ('skip', reason, None) | ('other', None, None)."""
    if not blob:
        return ("other", None, None)
    try:
        raw = payload_codec.inflate(blob)
    except Exception:
        return ("other", None, None)
    if not payload_codec.is_pickle_payload(raw):
        return ("other", None, None)
    try:
        obj = payload_codec.load_legacy_pickle(raw)
    except payload_codec.LegacyPickleError as exc:
        return ("skip", f"undecodable: {exc}", None)
    new_blob = payload_codec.encode_payload(obj)
    if json.loads(zlib.decompress(new_blob).decode("utf-8")) != obj:
        return ("skip", "not JSON round-trip safe", None)
    return ("pickle", obj, new_blob)


def run(db_path: str, apply: bool, batch: int = 500) -> dict:
    uri = f"file:{db_path}?mode={'rw' if apply else 'ro'}"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    report = {"apply": apply, "tables": {}}
    for table in TABLES:
        found = rewritten = 0
        skipped = []
        pending = []
        if table == "entities":
            ids = [r[0] for r in conn.execute("SELECT id FROM entities")]
        elif table == "memory_versions":
            ids = [r[0] for r in conn.execute("SELECT id FROM memory_versions")]
        else:
            raise ValueError(f"unsupported table: {table!r}")
        for start in range(0, len(ids), 2000):
            chunk = ids[start : start + 2000]
            chunk_json = json.dumps(chunk)
            if table == "entities":
                chunk_rows = conn.execute(
                    "SELECT id, compressed_data FROM entities "
                    "WHERE id IN (SELECT value FROM json_each(?))",
                    (chunk_json,),
                )
            else:
                chunk_rows = conn.execute(
                    "SELECT id, compressed_data FROM memory_versions "
                    "WHERE id IN (SELECT value FROM json_each(?))",
                    (chunk_json,),
                )
            for rid, blob in chunk_rows:
                kind, obj, new_blob = _classify(blob)
                if kind == "other":
                    continue
                found += 1
                if kind == "skip":
                    skipped.append({"id": rid, "reason": obj})
                    continue
                pending.append((rid, obj, new_blob))
        if apply:
            for i in range(0, len(pending), batch):
                part = pending[i : i + batch]
                with conn:
                    for rid, _obj, new_blob in part:
                        if table == "entities":
                            conn.execute(
                                "UPDATE entities SET compressed_data = ?, "
                                "compressed_size = ?, checksum = ? WHERE id = ?",
                                (new_blob, len(new_blob),
                                 hashlib.sha256(new_blob).hexdigest(), rid),
                            )
                        else:
                            conn.execute(
                                "UPDATE memory_versions SET compressed_data = ? WHERE id = ?",
                                (new_blob, rid),
                            )
                        rewritten += 1
            # verify: every rewritten row decodes to the object it held before
            bad = 0
            for rid, obj, _nb in pending:
                if table == "entities":
                    (blob,) = conn.execute(
                        "SELECT compressed_data FROM entities WHERE id = ?", (rid,)
                    ).fetchone()
                else:
                    (blob,) = conn.execute(
                        "SELECT compressed_data FROM memory_versions WHERE id = ?", (rid,)
                    ).fetchone()
                if payload_codec.decode_payload(blob) != obj:
                    bad += 1
            report["tables"][table] = {
                "pickled_found": found, "rewritten": rewritten,
                "skipped": skipped[:20], "skipped_count": len(skipped),
                "verify_mismatches": bad,
            }
        else:
            report["tables"][table] = {
                "pickled_found": found, "would_rewrite": len(pending),
                "skipped": skipped[:20], "skipped_count": len(skipped),
            }
    conn.close()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="path to memory.db")
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    ap.add_argument("--batch", type=int, default=500)
    args = ap.parse_args(argv)
    report = run(args.db, args.apply, args.batch)
    print(json.dumps(report, indent=2))
    mismatches = sum(t.get("verify_mismatches", 0) for t in report["tables"].values())
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
