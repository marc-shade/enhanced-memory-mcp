"""reconcile_file_memories never retires an entity the replica pull imported;
restore_pulled_retires undoes the retires made before that rule.

Real throwaway SQLite databases and real files in tmp_path; names and text are
made up. The pull is imitated the way it writes the hub: an entity row, its
observations, a memory_scope row with the peer's scope and no source_file, and
a replica_pull_origin_v2 row keyed by the hub entity id.

Gaps / not covered: the real pull (memory_replica/pull_import.py) is not run
here; the digest check is exercised with a stand-in module that has the same
two functions. The live hub database is never opened.
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parent.parent / "ops"
sys.path.insert(0, str(OPS))
import reconcile_file_memories as rf  # noqa: E402
import restore_pulled_retires as rs  # noqa: E402

from test_reconcile_file_memories import FakeServer, env, rows, seed_entity, write_mem  # noqa: E402,F401

ORIGIN_DDL = (
    "CREATE TABLE replica_pull_origin_v2 (entity_id INTEGER PRIMARY KEY, node TEXT NOT NULL,"
    " origin_id INTEGER NOT NULL, origin_name TEXT NOT NULL, imported_at TEXT NOT NULL,"
    " peer_digest TEXT NOT NULL, hub_digest TEXT NOT NULL, withdrawn_at TEXT, validated_at TEXT,"
    " revoked_at TEXT, origin_created TEXT, rules_v INTEGER, failed_at TEXT, ambiguous_at TEXT,"
    " UNIQUE(node, origin_id))"
)


def origin_table(db):
    conn = sqlite3.connect(db)
    conn.execute(ORIGIN_DDL)
    conn.commit()
    conn.close()


def pull(db, name, node, origin_id, typ="auto_memory/project", tier="episodic", record_origin=True):
    """Insert an entity the way the pull does; returns its hub id."""
    conn = sqlite3.connect(db)
    eid = conn.execute(
        "INSERT INTO entities (name, entity_type, tier) VALUES (?,?,?)", (name, typ, tier)
    ).lastrowid
    conn.execute("INSERT INTO observations (entity_id, content) VALUES (?,?)", (eid, f"made-up note {origin_id}"))
    conn.execute("INSERT INTO memory_scope (entity_name, scope) VALUES (?, 'global')", (name,))
    if record_origin:
        conn.execute(
            "INSERT INTO replica_pull_origin_v2 (entity_id, node, origin_id, origin_name, imported_at,"
            " peer_digest, hub_digest) VALUES (?,?,?,?,?,?,?)",
            (eid, node, origin_id, name, "2026-12-20T22:18:39Z", "p" * 64, "h" * 64),
        )
    conn.commit()
    conn.close()
    return eid


# The incident's mix (counts only): 13 from one node, 7 from another;
# tiers 12 episodic / 5 long_term / 3 reference; types 13 project / 5 reference / 2 feedback.
TIERS = ["episodic"] * 12 + ["long_term"] * 5 + ["reference"] * 3
TYPES = ["auto_memory/project"] * 13 + ["auto_memory/reference"] * 5 + ["auto_memory/feedback"] * 2


def seed_incident(db, record_origin=True):
    ids = {}
    for i in range(20):
        node = "node-a.local" if i < 13 else "node-b.local"
        name = f"shared-note-{i:02d}"
        ids[name] = pull(db, name, node, 100 + i, TYPES[i], TIERS[i], record_origin)
    return ids


def live(db, name):
    return rows(db, "SELECT archived_at FROM entities WHERE name=?", (name,))[0][0] is None


def go(root, db, state, **kw):
    return rf.run(root, db, state_dir=state, writer=FakeServer(db), **kw)


# --- reconcile ----------------------------------------------------------------


def test_the_twenty_pulled_entities_stay_live_and_own_deleted_file_still_retires(env):
    root, db, state = env
    origin_table(db)
    seed_entity(db, "own-gone")  # a hub file memory whose file was deleted
    write_mem(root, "kept.md", "own-kept")
    ids = seed_incident(db)
    report, code = go(root, db, state, apply=True)
    assert code == 0
    assert report["retire"] == ["own-gone"] and report["applied"]["retired"] == 1
    assert report["pulled_kept"] == sorted(ids) and report["counts"]["pulled_kept"] == 20
    assert all(live(db, n) for n in ids)
    assert not live(db, "own-gone")
    assert rows(db, "SELECT tier FROM entities WHERE name='own-gone'")[0][0] == "archive"
    audit = [json.loads(x) for x in (state / "reconcile_audit.jsonl").read_text().splitlines()]
    assert [a["name"] for a in audit if "prior_tier" in a] == ["own-gone"]
    # a second pass changes nothing
    report, code = go(root, db, state, apply=True)
    assert code == 0 and report["retire"] == [] and all(live(db, n) for n in ids)


def test_pulled_entity_later_written_from_a_local_file_is_kept_when_that_file_goes(env):
    root, db, state = env
    origin_table(db)
    eid = pull(db, "both-places", "node-a.local", 7)
    f = write_mem(root, "harness/both.md", "both-places", body="Local text.")
    report, code = go(root, db, state, apply=True)
    assert code == 0 and report["update"] == ["both-places"]  # the hub's file wins while it exists
    obs = [r[0] for r in rows(db, "SELECT content FROM observations WHERE entity_id=?", (eid,))]
    assert "Local text." in obs and "made-up note 7" not in obs
    assert rows(db, "SELECT source_file FROM memory_scope WHERE entity_name='both-places'")[0][0] == "harness/both.md"
    f.unlink()
    report, code = go(root, db, state, apply=True)
    assert code == 0 and report["retire"] == [] and report["pulled_kept"] == ["both-places"]
    assert live(db, "both-places")


def test_without_an_origin_row_a_scope_row_alone_still_means_a_file(env):
    """The rule keys on the pull's own record, not on a missing source_file."""
    root, db, state = env
    origin_table(db)
    pull(db, "scope-only", "node-a.local", 1, record_origin=False)
    report, _ = go(root, db, state, apply=True)
    assert report["retire"] == ["scope-only"] and not live(db, "scope-only")


def test_an_origin_table_that_cannot_be_read_fails_the_pass(env):
    root, db, state = env
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE replica_pull_origin_v2 (node TEXT)")  # no entity_id column
    conn.commit()
    conn.close()
    seed_entity(db, "own-gone")
    with pytest.raises(sqlite3.OperationalError):
        go(root, db, state, apply=True)
    assert live(db, "own-gone")


def test_pulled_entities_do_not_count_toward_the_fixed_threshold(env):
    root, db, state = env
    origin_table(db)
    for i in range(30):
        pull(db, f"p{i:02d}", "node-a.local", i)
    for i in range(10):
        seed_entity(db, f"own{i:02d}")
    report, code = go(root, db, state, apply=True)
    assert report["retire_threshold"] == 25  # max(25, 10% of 40)
    assert code == 0 and report["applied"]["retired"] == 10 and len(report["pulled_kept"]) == 30


def test_threshold_of_25_still_refuses_own_retires(env):
    root, db, state = env
    origin_table(db)
    for i in range(5):
        pull(db, f"p{i}", "node-a.local", i)
    for i in range(26):
        seed_entity(db, f"own{i:02d}")
    report, code = go(root, db, state, apply=True)
    assert code == 3 and "refused" in report and report["retire_threshold"] == 25
    assert rows(db, "SELECT count(*) FROM entities WHERE archived_at IS NOT NULL")[0][0] == 0


@pytest.mark.parametrize("deleted,refused", [(25, False), (26, True)])
def test_ten_percent_threshold_counts_only_own_retires(env, deleted, refused):
    root, db, state = env
    origin_table(db)
    for i in range(30):
        pull(db, f"p{i:02d}", "node-a.local", i)
    for i in range(250):
        seed_entity(db, f"own{i:03d}")
        if i >= deleted:
            write_mem(root, f"own{i:03d}.md", f"own{i:03d}")
    report, code = rf.run(root, db, state_dir=state, apply=False)
    assert report["curated_live_entities"] == 250 and report["retire_threshold"] == 25
    assert report["counts"]["retire"] == deleted and report["counts"]["pulled_kept"] == 30
    assert report["would_refuse_without_force"] is refused


def test_force_retires_own_entities_but_never_pulled_ones(env):
    root, db, state = env
    origin_table(db)
    ids = seed_incident(db)
    for i in range(26):
        seed_entity(db, f"own{i:02d}")
    report, code = go(root, db, state, apply=True, force=True)
    assert code == 0 and report["applied"]["retired"] == 26
    assert all(live(db, n) for n in ids)


# --- restore ------------------------------------------------------------------


FAKE_PULL = '''
import hashlib, json
def _cols(conn, table):
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
def _hub_digest(hub, eid, hcols, scope_ok):
    # the caller must pass what the real importer computes from the hub itself
    assert hcols == _cols(hub, "entities") and scope_ok is ({"entity_name", "scope"} <= _cols(hub, "memory_scope"))
    row = hub.execute("SELECT name, archived_at, superseded_by, entity_type, tier FROM entities WHERE id = ?",
                      (eid,)).fetchone()
    if row is None:
        return None
    scope = [r[0] for r in hub.execute("SELECT scope FROM memory_scope WHERE entity_name = ?", (row[0],))]
    obs = [r[0] for r in hub.execute("SELECT content FROM observations WHERE entity_id = ? ORDER BY id", (eid,))]
    return hashlib.sha256(json.dumps([list(row), scope, obs]).encode()).hexdigest()
'''


def fake_pull_dir(state):
    """A stand-in for the hub's memory_replica folder with the importer's two functions."""
    pdir = Path(state).parent / "fake-pull"
    pdir.mkdir(exist_ok=True)
    (pdir / "pull_import.py").write_text(FAKE_PULL)
    return pdir


def incident_on_old_rules(env):
    """Reproduce the incident: the pull imports the 20 and records each one's hub
    digest while it is live; a pass without the origin table archives them; then
    the table appears holding their rows (as on the hub, where the old code never
    read it)."""
    root, db, state = env
    seed_entity(db, "own-gone")
    ids = seed_incident(db, record_origin=False)
    mod = rs.load_importer(fake_pull_dir(state))
    conn = sqlite3.connect(db)
    hcols = mod._cols(conn, "entities")
    digests = {eid: mod._hub_digest(conn, eid, hcols, True) for eid in ids.values()}
    conn.close()
    report, code = go(root, db, state, apply=True)
    assert code == 0 and report["applied"]["retired"] == 21
    origin_table(db)
    conn = sqlite3.connect(db)
    for i, (name, eid) in enumerate(sorted(ids.items())):
        conn.execute(
            "INSERT INTO replica_pull_origin_v2 (entity_id, node, origin_id, origin_name, imported_at,"
            " peer_digest, hub_digest) VALUES (?,?,?,?,?,?,?)",
            (eid, "node-a.local" if i < 13 else "node-b.local", 100 + i, name, "t", "p" * 64, digests[eid]),
        )
    conn.commit()
    conn.close()
    return root, db, state, ids


def restore(db, state, *extra):
    """Run the restore; every run gets the stand-in importer unless a test passes its own."""
    if "--check-pull-dir" not in extra and "--undo" not in extra:
        extra = (*extra, "--check-pull-dir", str(fake_pull_dir(state)))
    return rs.main(["--db", str(db), "--state-dir", str(state), *extra])


def test_restore_dry_run_selects_only_pulled_ids_and_writes_nothing(env, capsys):
    root, db, state, ids = incident_on_old_rules(env)
    before = Path(db).read_bytes()
    assert restore(db, state) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["restore"] == 20 and sorted(out["restore_ids"]) == sorted(ids.values())
    assert out["restore_by_tier"] == {"episodic": 12, "long_term": 5, "reference": 3}
    assert out["skipped"] == {}
    assert Path(db).read_bytes() == before
    assert "shared-note" not in json.dumps(out)  # ids and counts only


def test_restore_apply_reverses_the_twenty_and_the_fixed_reconcile_keeps_them(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    tiers = dict(zip(sorted(ids), TIERS))  # seed order equals sorted order
    bk = tmp_path / "backup.db"
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(bk)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["restored"] == 20 and out["backup_entities"] == 21
    for name in ids:
        assert live(db, name)
        assert rows(db, "SELECT tier FROM entities WHERE name=?", (name,))[0][0] == tiers[name]
    assert not live(db, "own-gone")  # an own retire stands
    assert rows(bk, "SELECT count(*) FROM entities WHERE archived_at IS NOT NULL")[0][0] == 21
    assert len((state / "restore_audit.jsonl").read_text().splitlines()) == 20
    report, code = go(root, db, state, apply=True)
    assert code == 0 and report["retire"] == [] and report["counts"]["pulled_kept"] == 20
    assert all(live(db, n) for n in ids)


def test_restore_apply_refuses_without_expect_and_backup_and_on_a_wrong_count(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    assert restore(db, state, "--apply") == 2
    assert restore(db, state, "--apply", "--expect", "19", "--backup", str(tmp_path / "b.db")) == 3
    assert not (tmp_path / "b.db").exists()
    assert not any(live(db, n) for n in ids)


def test_restore_refuses_whole_run_when_any_id_no_longer_matches(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE entities SET name='renamed-by-hand' WHERE id=?", (ids["shared-note-00"],))
    conn.execute("UPDATE entities SET archived_at=NULL, tier='working' WHERE id=?", (ids["shared-note-01"],))
    conn.execute("UPDATE replica_pull_origin_v2 SET withdrawn_at='t' WHERE entity_id=?", (ids["shared-note-02"],))
    conn.commit()
    conn.close()
    assert restore(db, state) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["restore"] == 17
    assert out["skipped"] == {
        "already_live": [ids["shared-note-01"]],
        "renamed": [ids["shared-note-00"]],
        "withdrawn_by_pull": [ids["shared-note-02"]],
    }
    assert restore(db, state, "--apply", "--expect", "17", "--backup", str(tmp_path / "b.db")) == 3
    assert rows(db, "SELECT count(*) FROM entities WHERE archived_at IS NULL")[0][0] == 1


def test_restore_transaction_rolls_back_when_one_row_changed_after_the_plan(env):
    root, db, state, ids = incident_on_old_rules(env)
    ro = sqlite3.connect(db)
    plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
    ro.close()
    plan[-1]["archived_at"] = "1999-01-01 00:00:00"  # someone touched it since
    with pytest.raises(RuntimeError), open(state / "restore_audit.jsonl", "a") as fh:
        rs.apply(Path(db), plan, rs.load_importer(fake_pull_dir(state)), fh, "run-1")
    assert not any(live(db, n) for n in ids)  # the first 19 updates were rolled back too


def test_digest_check_reports_veto_before_and_clear_after(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)  # records the digests while the 20 are live
    pdir = fake_pull_dir(state)
    assert restore(db, state, "--check-pull-dir", str(pdir)) == 0
    assert json.loads(capsys.readouterr().out)["before"] == {"digest_match": 0, "digest_mismatch": 20}
    assert restore(db, state, "--check-pull-dir", str(pdir), "--apply", "--expect", "20",
                   "--backup", str(tmp_path / "b.db")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["after"] == {"digest_match": 20, "digest_mismatch": 0}


# --- review round 1 (Codex and agy, 2026-12-21) ----------------------------------


def test_an_origin_table_spelled_in_other_case_still_protects_pulled_entities(env):
    root, db, state = env
    conn = sqlite3.connect(db)
    conn.execute(ORIGIN_DDL.replace("replica_pull_origin_v2", "Replica_Pull_Origin_V2"))
    conn.commit()
    conn.close()
    pull(db, "cased", "node-a.local", 3)  # writes through the lower-case name, as SQLite allows
    report, code = go(root, db, state, apply=True)
    assert code == 0 and report["retire"] == [] and report["pulled_kept"] == ["cased"] and live(db, "cased")


def test_many_pulled_entities_do_not_raise_the_limit_for_own_retires(env):
    root, db, state = env
    origin_table(db)
    for i in range(300):
        pull(db, f"p{i:03d}", "node-a.local", i)
    for i in range(30):
        seed_entity(db, f"own{i:02d}")  # all 30 files are gone
    report, code = go(root, db, state, apply=True)
    assert code == 3 and report["retire_threshold"] == 25 and report["curated_live_entities"] == 30
    assert rows(db, "SELECT count(*) FROM entities WHERE archived_at IS NOT NULL")[0][0] == 0


@pytest.mark.parametrize("deleted,refused", [(25, False), (26, True)])
def test_the_ten_percent_limit_counts_own_live_entities_only(env, deleted, refused):
    root, db, state = env
    origin_table(db)
    for i in range(30):
        pull(db, f"p{i:02d}", "node-a.local", i)
    for i in range(250):
        seed_entity(db, f"own{i:03d}")
        if i >= deleted:
            write_mem(root, f"own{i:03d}.md", f"own{i:03d}")
    report, code = rf.run(root, db, state_dir=state, apply=False)
    assert report["curated_live_entities"] == 250 and report["retire_threshold"] == 25
    assert report["counts"]["retire"] == deleted and report["would_refuse_without_force"] is refused


def _main(db, state, *args):
    return rs.main(["--db", str(db), "--state-dir", str(state), *args])


def test_apply_needs_each_of_expect_backup_and_the_importer(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    pdir, bk = str(fake_pull_dir(state)), str(tmp_path / "b.db")
    assert _main(db, state, "--apply", "--expect", "20", "--backup", bk) == 2
    assert _main(db, state, "--apply", "--expect", "20", "--check-pull-dir", pdir) == 2
    assert _main(db, state, "--apply", "--backup", bk, "--check-pull-dir", pdir) == 2
    empty = tmp_path / "no-importer"
    empty.mkdir()
    assert _main(db, state, "--apply", "--expect", "20", "--backup", bk, "--check-pull-dir", str(empty)) == 2
    assert _main(db, state, "--check-pull-dir", str(tmp_path / "missing")) == 2
    assert not (tmp_path / "b.db").exists() and not any(live(db, n) for n in ids)
    assert _main(db, state, "--apply", "--expect", "20", "--backup", bk, "--check-pull-dir", pdir) == 0


def _set(db, sql, args):
    conn = sqlite3.connect(db)
    conn.execute(sql, args)
    conn.commit()
    conn.close()


def _archived(db, ids):
    return rows(db, f"SELECT count(*) FROM entities WHERE archived_at IS NOT NULL AND id IN ({','.join('?' * len(ids))})",
                tuple(ids))[0][0]


@pytest.mark.parametrize("change,reason", [
    ("UPDATE replica_pull_origin_v2 SET revoked_at='t' WHERE entity_id=?", "revoked_by_pull"),
    ("UPDATE replica_pull_origin_v2 SET origin_id=-entity_id WHERE entity_id=?", "not_shared_by_peer"),
    ("UPDATE replica_pull_origin_v2 SET origin_id=0 WHERE entity_id=?", "not_shared_by_peer"),
    ("UPDATE entities SET superseded_by=1 WHERE id=?", "superseded"),
    ("UPDATE entities SET tier='working' WHERE id=?", "tier_changed"),
    ("UPDATE entities SET id=id+100000 WHERE id=?", "entity_gone"),
    ("UPDATE entities SET name='other-name' WHERE id=?", "renamed"),
    ("UPDATE entities SET archived_at=datetime(archived_at, '+1 hour') WHERE id=?", "archived_after_retire"),
    ("UPDATE entities SET archived_at=datetime(archived_at, '-1 second') WHERE id=?", "archived_after_retire"),
    ("UPDATE entities SET archived_at=archived_at || '.5' WHERE id=?", "archived_after_retire"),
])
def test_each_skip_reason_alone_is_reported_and_refuses_the_apply(env, capsys, tmp_path, change, reason):
    root, db, state, ids = incident_on_old_rules(env)
    eid = ids["shared-note-05"]
    _set(db, change, (eid,))
    assert restore(db, state) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["skipped"] == {reason: [eid]} and out["restore"] == 19
    assert restore(db, state, "--apply", "--expect", "19", "--backup", str(tmp_path / "b.db")) == 3
    assert not (tmp_path / "b.db").exists() and _archived(db, [i for i in ids.values() if i != eid]) == 19


def _retire_line(state, eid):
    found = None
    for line in (state / "reconcile_audit.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("id") == eid and "prior_tier" in rec:
            found = rec
    return found


def test_the_last_retire_line_counts_and_a_bad_prior_tier_is_named_by_id_only(env, capsys):
    root, db, state, ids = incident_on_old_rules(env)
    a, b = ids["shared-note-00"], ids["shared-note-19"]  # episodic and reference before
    ra, rb = _retire_line(state, a), _retire_line(state, b)
    with open(state / "reconcile_audit.jsonl", "a") as fh:
        fh.write(json.dumps({**ra, "prior_tier": "working"}) + "\n")  # a later retire line for a
        fh.write(json.dumps({"ts": ra["ts"], "id": a, "action": "revive"}) + "\n")  # no prior_tier: not a retire
        fh.write(json.dumps({**rb, "prior_tier": "secret-title-words"}) + "\n")
        fh.write(json.dumps({**rb, "id": True, "prior_tier": "working"}) + "\n")  # a bool is no id
    assert restore(db, state) == 0
    text = capsys.readouterr().out
    out = json.loads(text)
    assert out["skipped"] == {"bad_prior_tier": [b]}
    assert out["restore_by_tier"] == {"episodic": 11, "long_term": 5, "reference": 2, "working": 1}
    assert "secret-title-words" not in text


def test_a_row_changed_between_plan_and_write_rolls_the_whole_run_back(env):
    root, db, state, ids = incident_on_old_rules(env)
    mod = rs.load_importer(fake_pull_dir(state))
    for change in ("UPDATE entities SET name='renamed-late' WHERE id=?",
                   "UPDATE entities SET superseded_by=1 WHERE id=?",
                   "UPDATE replica_pull_origin_v2 SET revoked_at='t' WHERE entity_id=?",
                   "UPDATE replica_pull_origin_v2 SET withdrawn_at='t' WHERE entity_id=?",
                   "UPDATE replica_pull_origin_v2 SET origin_id=-entity_id WHERE entity_id=?",
                   "UPDATE entities SET tier='working' WHERE id=?"):
        ro = sqlite3.connect(db)
        plan, skipped = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
        ro.close()
        assert len(plan) == 20 and not skipped, change
        saved = rows(db, "SELECT id, name, superseded_by, tier FROM entities ORDER BY id")
        _set(db, change, (plan[-1]["id"],))
        with pytest.raises(rs.RolledBack), open(state / "restore_audit.jsonl", "a") as fh:
            rs.apply(Path(db), plan, mod, fh, "run-x")
        assert _archived(db, list(ids.values())) == 20, change
        assert (state / "restore_audit.jsonl").read_text() == ""  # no reversal for a rollback
        conn = sqlite3.connect(db)  # put the changed row back for the next change
        conn.executemany("UPDATE entities SET name=?, superseded_by=?, tier=? WHERE id=?",
                         [(r[1], r[2], r[3], r[0]) for r in saved])
        conn.execute("UPDATE replica_pull_origin_v2 SET revoked_at=NULL, withdrawn_at=NULL, origin_id=abs(origin_id)")
        conn.commit()
        conn.close()


def test_the_write_rechecks_name_and_supersession_even_when_the_digest_agrees(env):
    """A pull that refreshed a row after the plan also refreshes its hub_digest: the
    digest then agrees, and only the write's own checks see the change."""
    root, db, state, ids = incident_on_old_rules(env)
    mod = rs.load_importer(fake_pull_dir(state))
    for change in ("UPDATE entities SET name='renamed-late' WHERE id=?",
                   "UPDATE entities SET superseded_by=1 WHERE id=?"):
        ro = sqlite3.connect(db)
        plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
        ro.close()
        eid = plan[-1]["id"]
        saved = rows(db, "SELECT name, superseded_by FROM entities WHERE id=?", (eid,))[0]
        _set(db, change, (eid,))
        conn = sqlite3.connect(db)
        digest_now = mod._hub_digest(conn, eid, mod._cols(conn, "entities"), True)
        conn.close()
        _set(db, "UPDATE replica_pull_origin_v2 SET hub_digest=? WHERE entity_id=?", (digest_now, eid))
        with pytest.raises(rs.RolledBack, match=f"id {eid} changed since the plan"), \
                open(state / "restore_audit.jsonl", "a") as fh:
            rs.apply(Path(db), plan, mod, fh, "run-z")
        assert _archived(db, list(ids.values())) == 20, change
        _set(db, "UPDATE entities SET name=?, superseded_by=? WHERE id=?", (*saved, eid))


def test_only_a_real_integer_id_makes_a_retire_line(tmp_path):
    audit = tmp_path / "a.jsonl"
    audit.write_text("\n".join(json.dumps(r) for r in (
        {"id": True, "name": "x", "prior_tier": "working", "ts": "t"},
        {"id": 1.0, "name": "x", "prior_tier": "working", "ts": "t"},
        {"id": "2", "name": "x", "prior_tier": "working", "ts": "t"},
        {"id": 3, "name": "x", "ts": "t"},
        {"id": 4, "name": "x", "prior_tier": None, "ts": "t"},
    )) + "\n")
    assert list(rs.read_retires(audit)) == [4]


def test_a_failing_reversal_write_rolls_back_before_commit(env):
    root, db, state, ids = incident_on_old_rules(env)
    ro = sqlite3.connect(db)
    plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
    ro.close()
    fh = open(state / "restore_audit.jsonl", "a")
    fh.close()  # writing to it raises ValueError
    with pytest.raises(ValueError):
        rs.apply(Path(db), plan, rs.load_importer(fake_pull_dir(state)), fh, "run-y")
    assert not any(live(db, n) for n in ids)


def test_the_importer_veto_rolls_back_through_main_with_exit_4(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    _set(db, "UPDATE observations SET content='edited on the hub' WHERE entity_id=?", (ids["shared-note-07"],))
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 4
    out = json.loads(capsys.readouterr().out)
    assert out["rolled_back"] == f"the importer would still veto ids [{ids['shared-note-07']}]"
    assert not any(live(db, n) for n in ids) and (state / "restore_audit.jsonl").read_text() == ""


def test_a_tier_change_after_the_backup_rolls_back_through_main(env, capsys, tmp_path, monkeypatch):
    root, db, state, ids = incident_on_old_rules(env)
    real = rs.backup

    def backup_then_change(*a):
        n = real(*a)
        _set(db, "UPDATE entities SET tier='quarantine' WHERE id=?", (ids["shared-note-03"],))
        return n

    monkeypatch.setattr(rs, "backup", backup_then_change)
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 4
    assert json.loads(capsys.readouterr().out)["rolled_back"] == f"id {ids['shared-note-03']} changed since the plan"
    assert not any(live(db, n) for n in ids)


def test_the_backup_path_is_never_overwritten_and_a_failed_check_removes_the_copy(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    taken = tmp_path / "taken.db"
    taken.write_bytes(b"keep")
    dangling = tmp_path / "dangling.db"
    dangling.symlink_to(tmp_path / "nowhere")
    for path in (taken, dangling):
        assert restore(db, state, "--apply", "--expect", "20", "--backup", str(path)) == 3
        assert json.loads(capsys.readouterr().out)["refused"] == "backup path exists"
    assert taken.read_bytes() == b"keep" and dangling.is_symlink() and not (tmp_path / "nowhere").exists()
    assert not any(live(db, n) for n in ids)
    ro = sqlite3.connect(db)
    plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
    ro.close()
    plan[4]["archived_at"] = "2000-01-01 00:00:00"  # the copy does not hold this row as planned
    with pytest.raises(rs.Refused, match=rf"planned rows not in the copy as planned: \[{plan[4]['id']}\]"):
        rs.backup(Path(db), tmp_path / "checked.db", plan)
    assert not (tmp_path / "checked.db").exists()
    assert rs.backup(Path(db), tmp_path / "good.db", plan[:4]) == 21


def test_a_state_folder_that_cannot_take_the_reversals_stops_before_any_write(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    (state / "restore_audit.jsonl").mkdir()
    before = Path(db).read_bytes()
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 3
    assert json.loads(capsys.readouterr().out)["refused"].startswith("state folder cannot take restore_audit.jsonl")
    assert Path(db).read_bytes() == before and not (tmp_path / "b.db").exists()


def test_the_reversals_put_back_exactly_the_rows_before_the_restore_and_only_once(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    q = "SELECT id, name, tier, archived_at, superseded_by, vector_indexed_at FROM entities ORDER BY id"
    before = rows(db, q)
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 0
    run = json.loads(capsys.readouterr().out)["run"]
    _set(db, "UPDATE entities SET vector_indexed_at='2026-12-21 10:00:00' WHERE id=?", (ids["shared-note-00"],))
    assert rows(db, q) != before
    lines = [json.loads(x) for x in (state / "restore_audit.jsonl").read_text().splitlines()]
    assert len(lines) == 20 and {r["id"] for r in lines} == set(ids.values()) and {r["run"] for r in lines} == {run}
    assert restore(db, state, "--undo", run, "--expect", "20") == 0
    assert rows(db, q) == before
    assert restore(db, state, "--undo", run, "--expect", "20") == 4  # a second replay matches no row
    assert rows(db, q) == before


def test_a_reversal_never_overrides_a_later_decision(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 0
    run = json.loads(capsys.readouterr().out)["run"]
    _set(db, "UPDATE entities SET tier='quarantine' WHERE id=?", (ids["shared-note-11"],))
    after = rows(db, "SELECT id, tier, archived_at FROM entities ORDER BY id")
    assert restore(db, state, "--undo", run, "--expect", "20") == 4
    assert rows(db, "SELECT id, tier, archived_at FROM entities ORDER BY id") == after
    assert restore(db, state, "--undo", run, "--expect", "19") == 3


def test_dry_run_writes_nothing_anywhere_and_prints_no_name_or_text(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    pdir = fake_pull_dir(state)
    listing = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    Path(db).chmod(0o444)
    try:
        assert restore(db, state) == 0
    finally:
        Path(db).chmod(0o644)
    text = capsys.readouterr().out
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == listing
    assert not (pdir / "__pycache__").exists()
    for word in ("shared-note", "made-up note", "own-gone", "global"):
        assert word not in text


def test_apply_output_and_reversals_hold_no_name_or_text(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 0
    text = capsys.readouterr().out + (state / "restore_audit.jsonl").read_text()
    for word in ("shared-note", "made-up note", "own-gone", "global"):
        assert word not in text


# --- review round 2 (Codex and agy, 2026-12-21) ----------------------------------

Q_ROWS = "SELECT id, name, tier, archived_at, superseded_by, vector_indexed_at FROM entities ORDER BY id"


def _applied(db, state, tmp_path, capsys):
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 0
    return json.loads(capsys.readouterr().out)["run"]


def _rewrite(path, change):
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(change(r)) + "\n" for r in lines))


def test_undo_runs_its_own_fixed_update_never_text_from_the_line(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    before = rows(db, Q_ROWS)
    run = _applied(db, state, tmp_path, capsys)
    after = rows(db, Q_ROWS)
    audit = state / "restore_audit.jsonl"
    good = audit.read_text()
    _rewrite(audit, lambda r: {**r, "reversal": "UPDATE entities SET tier='x'", "reversal_args": []})
    for bad in ({"restored_tier": "secret-tier"}, {"restored_tier": None}, {"id": True},
                {"id": float(ids["shared-note-04"])},  # equal to the id as a number, but no integer
                {"archived_at": "2026-12-20 22:18:39'; --"}, {"archived_at": None}):
        _rewrite(audit, lambda r, bad=bad: {**r, **bad} if r["id"] == ids["shared-note-04"] else r)
        assert restore(db, state, "--undo", run, "--expect", "20") == 3, bad
        assert rows(db, Q_ROWS) == after
        audit.write_text(good)
        _rewrite(audit, lambda r: {**r, "reversal": "UPDATE entities SET tier='x'", "reversal_args": []})
    _rewrite(audit, lambda r: {**r, "id": ids["shared-note-05"]} if r["id"] == ids["shared-note-04"] else r)
    assert restore(db, state, "--undo", run, "--expect", "20") == 3  # ids no longer the committed ones
    audit.write_text(good)
    _rewrite(audit, lambda r: {**r, "reversal": "UPDATE entities SET tier='x'", "reversal_args": []})
    assert restore(db, state, "--undo", run, "--expect", "20") == 0
    assert rows(db, Q_ROWS) == before


def test_undo_refuses_a_run_that_has_no_committed_line(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    run = _applied(db, state, tmp_path, capsys)
    after = rows(db, Q_ROWS)
    (state / "restore_runs.jsonl").write_text("")
    assert restore(db, state, "--undo", run, "--expect", "20") == 3
    assert json.loads(capsys.readouterr().out)["refused"] == "this run has no committed line"
    assert rows(db, Q_ROWS) == after


def test_undo_refuses_another_database(env, capsys, tmp_path):
    import shutil
    root, db, state, ids = incident_on_old_rules(env)
    run = _applied(db, state, tmp_path, capsys)
    other = tmp_path / "other.db"
    shutil.copyfile(db, other)
    assert restore(other, state, "--undo", run, "--expect", "20") == 3
    assert json.loads(capsys.readouterr().out)["refused"] == "this run restored another database"
    assert rows(other, Q_ROWS) == rows(db, Q_ROWS)
    assert restore(db, state, "--undo", run, "--expect", "20") == 0


@pytest.mark.parametrize("name", ["restore_audit.jsonl", "restore_runs.jsonl"])
def test_a_state_file_without_a_final_newline_refuses_before_any_write(env, capsys, tmp_path, name):
    root, db, state, ids = incident_on_old_rules(env)
    (state / name).write_text('{"run": "older"}')
    before = Path(db).read_bytes()
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 3
    assert json.loads(capsys.readouterr().out)["refused"] == f"{name} does not end with a newline"
    assert Path(db).read_bytes() == before and not (tmp_path / "b.db").exists()
    assert (state / name).read_text() == '{"run": "older"}'


def test_a_damaged_state_line_refuses_the_whole_undo(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    run = _applied(db, state, tmp_path, capsys)
    after = rows(db, Q_ROWS)
    with open(state / "restore_audit.jsonl", "a") as fh:
        fh.write('{"run": "' + run + '", "id": 1\n')
    assert restore(db, state, "--undo", run, "--expect", "20") == 3
    assert rows(db, Q_ROWS) == after


@pytest.mark.parametrize("change", [
    "UPDATE entities SET archived_at='2026-12-21 10:00:00' WHERE id=?",  # the pull's withdrawal keeps the tier
    "UPDATE entities SET superseded_by=1 WHERE id=?",
])
def test_undo_touches_only_a_row_still_live_and_not_superseded(env, capsys, tmp_path, change):
    root, db, state, ids = incident_on_old_rules(env)
    run = _applied(db, state, tmp_path, capsys)
    _set(db, change, (ids["shared-note-09"],))
    after = rows(db, Q_ROWS)
    assert restore(db, state, "--undo", run, "--expect", "20") == 4
    assert rows(db, Q_ROWS) == after


def test_a_refused_run_creates_no_state_file_or_folder(env, capsys, tmp_path):
    root, db, state, ids = incident_on_old_rules(env)
    taken = tmp_path / "taken.db"
    taken.write_bytes(b"keep")
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(taken)) == 3
    assert not (state / "restore_audit.jsonl").exists() and not (state / "restore_runs.jsonl").exists()
    fresh = tmp_path / "fresh-state" / "deeper"
    assert rs.main(["--db", str(db), "--state-dir", str(fresh), "--audit", str(state / "reconcile_audit.jsonl"),
                    "--check-pull-dir", str(fake_pull_dir(state)), "--apply", "--expect", "20",
                    "--backup", str(taken)]) == 3
    assert not (tmp_path / "fresh-state").exists()


def test_prior_tier_false_zero_or_list_is_refused_and_empty_text_means_reference(env, capsys):
    root, db, state, ids = incident_on_old_rules(env)
    names = ["shared-note-00", "shared-note-01", "shared-note-02", "shared-note-03"]  # all episodic before
    with open(state / "reconcile_audit.jsonl", "a") as fh:
        for name, value in zip(names, [False, 0, [], ""]):
            fh.write(json.dumps({**_retire_line(state, ids[name]), "prior_tier": value}) + "\n")
    assert restore(db, state) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["skipped"] == {"bad_prior_tier": sorted(ids[n] for n in names[:3])}
    assert out["restore_by_tier"] == {"episodic": 8, "long_term": 5, "reference": 4}


@pytest.mark.parametrize("change", [
    "UPDATE entities SET superseded_by=1 WHERE id=?",
    "UPDATE replica_pull_origin_v2 SET revoked_at='t' WHERE entity_id=?",
    "UPDATE replica_pull_origin_v2 SET origin_id=-entity_id WHERE entity_id=?",
])
def test_the_backup_check_sees_supersession_and_the_origin(env, tmp_path, change):
    root, db, state, ids = incident_on_old_rules(env)
    ro = sqlite3.connect(db)
    plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
    ro.close()
    _set(db, change, (plan[2]["id"],))
    with pytest.raises(rs.Refused, match=rf"planned rows not in the copy as planned: \[{plan[2]['id']}\]"):
        rs.backup(Path(db), tmp_path / "c.db", plan)
    assert not (tmp_path / "c.db").exists()


def test_a_copy_that_fails_integrity_check_is_refused_and_removed(env, tmp_path, monkeypatch):
    root, db, state, ids = incident_on_old_rules(env)
    ro = sqlite3.connect(db)
    plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
    ro.close()
    monkeypatch.setattr(rs, "_integrity_ok", lambda conn: False)
    with pytest.raises(rs.Refused, match=r"integrity not ok; planned rows not in the copy as planned: \[\]"):
        rs.backup(Path(db), tmp_path / "c.db", plan)
    assert not (tmp_path / "c.db").exists()


def test_integrity_ok_is_false_for_a_damaged_index(tmp_path):
    p = tmp_path / "d.db"
    conn = sqlite3.connect(p)
    conn.execute("CREATE TABLE t (a TEXT)")
    conn.execute("CREATE INDEX ta ON t (a)")
    conn.executemany("INSERT INTO t VALUES (?)", [(f"value-{i:05d}",) for i in range(2000)])
    conn.commit()
    assert rs._integrity_ok(conn)
    root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='ta'").fetchone()[0]
    conn.close()
    data = bytearray(p.read_bytes())
    page = (root - 1) * 4096
    data[page + 12:page + 40] = bytes(28)  # cell pointers of the index's root page
    p.write_bytes(bytes(data))
    conn = sqlite3.connect(p)
    assert not rs._integrity_ok(conn)
    conn.close()


def test_a_failed_fsync_rolls_back_and_cuts_the_audit_file_back(env, capsys, tmp_path, monkeypatch):
    root, db, state, ids = incident_on_old_rules(env)
    (state / "restore_audit.jsonl").write_text('{"run": "older"}\n')

    def no_disk(fd):
        raise OSError(5, "made-up I/O error")

    monkeypatch.setattr(rs.os, "fsync", no_disk)
    assert restore(db, state, "--apply", "--expect", "20", "--backup", str(tmp_path / "b.db")) == 4
    monkeypatch.undo()
    assert json.loads(capsys.readouterr().out)["rolled_back"] == "OSError"
    assert not any(live(db, n) for n in ids)
    assert (state / "restore_audit.jsonl").read_text() == '{"run": "older"}\n'
    assert not (state / "restore_runs.jsonl").exists()


FAKE_PULL_VERSIONED = '''
import hashlib, json
RULES_V = 10
_R5_FIELDS = ("entity_type",)
def _cols(conn, table):
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
def _hub_digest(hub, eid, hcols, scope_ok, fields=("entity_type", "tier")):
    row = hub.execute(f"SELECT name, archived_at, superseded_by, {', '.join(fields)} FROM entities WHERE id = ?",
                      (eid,)).fetchone()
    return None if row is None else hashlib.sha256(json.dumps(list(row)).encode()).hexdigest()
'''


def _digest_when_live(db, mod, eid, tier, rename=None, fields=None):
    """The digest the row will have once restored (and renamed), computed and rolled back."""
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("BEGIN")
    conn.execute("UPDATE entities SET archived_at=NULL, tier=?, name=coalesce(?, name) WHERE id=?", (tier, rename, eid))
    args = (conn, eid, mod._cols(conn, "entities"), True) + ((fields,) if fields else ())
    d = mod._hub_digest(*args)
    conn.execute("ROLLBACK")
    conn.close()
    return d


@pytest.mark.parametrize("break_one", [False, True])
def test_a_row_recorded_under_older_digest_rules_is_compared_the_importers_way(env, capsys, tmp_path, break_one):
    root, db, state, ids = incident_on_old_rules(env)
    pdir = tmp_path / "versioned-pull"
    pdir.mkdir()
    (pdir / "pull_import.py").write_text(FAKE_PULL_VERSIONED)
    mod = rs.load_importer(pdir)
    tiers = dict(zip(sorted(ids), TIERS))
    for name, eid in ids.items():
        legacy = _digest_when_live(db, mod, eid, tiers[name], fields=mod._R5_FIELDS)
        if break_one and name == "shared-note-06":
            legacy = "0" * 64
        _set(db, "UPDATE replica_pull_origin_v2 SET hub_digest=?, rules_v=NULL WHERE entity_id=?", (legacy, eid))
    _set(db, "UPDATE replica_pull_origin_v2 SET rules_v=9 WHERE entity_id=?", (ids["shared-note-11"],))
    code = restore(db, state, "--check-pull-dir", str(pdir), "--apply", "--expect", "20",
                   "--backup", str(tmp_path / "b.db"))
    out = json.loads(capsys.readouterr().out)
    if break_one:
        assert code == 4 and out["rolled_back"] == f"the importer would still veto ids [{ids['shared-note-06']}]"
        assert not any(live(db, n) for n in ids)
    else:
        assert code == 0 and out["after"] == {"digest_match": 20, "digest_mismatch": 0}


def test_a_database_read_error_prints_a_fixed_text_and_no_row_text(env, capsys):
    root, db, state, ids = incident_on_old_rules(env)
    _set(db, "UPDATE entities SET name=CAST(x'ff736563726574' AS TEXT) WHERE id=?", (ids["shared-note-08"],))
    assert restore(db, state) == 3
    text = capsys.readouterr().out
    assert json.loads(text) == {"refused": "database read failed: OperationalError"} and "secret" not in text


@pytest.mark.parametrize("change,rename", [
    ("UPDATE entities SET name='renamed-late' WHERE id=?", "renamed-late"),
    ("UPDATE entities SET superseded_by=1 WHERE id=?", None),
])
def test_the_write_alone_catches_a_change_the_recorded_digest_already_agrees_with(env, change, rename):
    """The recorded digest is set to the digest of the row as the restore would leave it,
    so the importer's test passes and only the write's own checks can refuse."""
    root, db, state, ids = incident_on_old_rules(env)
    mod = rs.load_importer(fake_pull_dir(state))
    ro = sqlite3.connect(db)
    plan, _ = rs.plan(ro, rs.read_retires(state / "reconcile_audit.jsonl"))
    ro.close()
    r = plan[-1]
    _set(db, change, (r["id"],))
    _set(db, "UPDATE replica_pull_origin_v2 SET hub_digest=? WHERE entity_id=?",
         (_digest_when_live(db, mod, r["id"], r["tier"], rename), r["id"]))
    with pytest.raises(rs.RolledBack, match=f"id {r['id']} changed since the plan"), \
            open(state / "restore_audit.jsonl", "a") as fh:
        rs.apply(Path(db), plan, mod, fh, "run-w")
    assert _archived(db, list(ids.values())) == 20
