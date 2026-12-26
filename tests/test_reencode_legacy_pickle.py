"""migrations/reencode_legacy_pickle.py: dry run by default, --apply rewrites.

Gaps / not covered: runs on a tiny synthetic database; the live-copy run
(2,680 entities + 2,931 memory_versions rows, 0 skipped, 0 verify mismatches)
was done by hand on a scratch copy, not here.
"""

import importlib.util
import pathlib
import pickle
import sqlite3
import zlib

import pytest

import payload_codec

MIG = pathlib.Path(__file__).resolve().parent.parent / "migrations" / "reencode_legacy_pickle.py"


@pytest.fixture()
def mig():
    spec = importlib.util.spec_from_file_location("reencode_legacy_pickle", MIG)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def dbfile(tmp_path):
    path = tmp_path / "m.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE entities (id INTEGER PRIMARY KEY, compressed_data BLOB, compressed_size INTEGER, checksum TEXT)")
    c.execute("CREATE TABLE memory_versions (id INTEGER PRIMARY KEY, compressed_data BLOB)")
    good = zlib.compress(pickle.dumps({"name": "a", "observations": ["x"]}, protocol=4))
    js = zlib.compress(b'{"observations": []}')
    c.execute("INSERT INTO entities VALUES (1, ?, 1, 'old')", (good,))
    c.execute("INSERT INTO entities VALUES (2, ?, 1, 'old')", (js,))
    c.execute("INSERT INTO entities VALUES (3, NULL, 0, NULL)")
    c.execute("INSERT INTO memory_versions VALUES (1, ?)", (good,))
    c.commit()
    c.close()
    return path


def _blob(path, table, rid):
    c = sqlite3.connect(path)
    try:
        return c.execute(f"SELECT compressed_data FROM {table} WHERE id=?", (rid,)).fetchone()[0]
    finally:
        c.close()


def test_dry_run_changes_nothing(mig, dbfile):
    before = _blob(dbfile, "entities", 1)
    report = mig.run(str(dbfile), apply=False)
    assert report["tables"]["entities"]["pickled_found"] == 1
    assert report["tables"]["entities"]["would_rewrite"] == 1
    assert _blob(dbfile, "entities", 1) == before


def test_apply_rewrites_to_json_and_refreshes_checksum(mig, dbfile):
    report = mig.run(str(dbfile), apply=True)
    assert report["tables"]["entities"]["rewritten"] == 1
    assert report["tables"]["memory_versions"]["rewritten"] == 1
    assert report["tables"]["entities"]["verify_mismatches"] == 0
    blob = _blob(dbfile, "entities", 1)
    assert not payload_codec.is_pickle_payload(zlib.decompress(blob))
    assert payload_codec.decode_payload(blob) == {"name": "a", "observations": ["x"]}
    c = sqlite3.connect(dbfile)
    size, checksum = c.execute("SELECT compressed_size, checksum FROM entities WHERE id=1").fetchone()
    assert size == len(blob) and checksum != "old"
    assert mig.run(str(dbfile), apply=False)["tables"]["entities"]["pickled_found"] == 0


def test_lossy_row_is_skipped_not_rewritten(mig, dbfile):
    lossy = zlib.compress(pickle.dumps({"observations": ("t", "u")}, protocol=4))
    c = sqlite3.connect(dbfile)
    c.execute("UPDATE entities SET compressed_data=? WHERE id=1", (lossy,))
    c.commit()
    c.close()
    report = mig.run(str(dbfile), apply=True)
    assert report["tables"]["entities"]["skipped_count"] == 1
    assert _blob(dbfile, "entities", 1) == lossy


def test_db_argument_is_required(mig):
    with pytest.raises(SystemExit):
        mig.main([])
