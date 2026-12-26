"""Write-path hygiene: gate for auto-generated types, origin on every write,
reads that do not count as use, and JSON-only payloads.

Each test fails on the code before this change (no gate, no origin table, a
search bumped access_count, pickle.loads on read).

Gaps / not covered: the gate threshold was set from one replay of the live
store's lessons (see write_gate.py), not a held-out set; the socket wire path is
exercised for origin/count_access through _dispatch, not through a live
daemon.
"""

import pickle
import sqlite3
import zlib

import pytest

import payload_codec
import write_gate
from memory_db_service import MemoryDatabase, MemoryDBServer

LESSON = (
    "Schema-constrained entity extraction\nThe assistant correctly extracted entities "
    "matching the declared schema types and properties from the text chunk\n"
    "applies_when: Extracting structured knowledge from unstructured text with schema"
)
LESSON_REWORD = LESSON.replace("correctly extracted", "correctly pulled")
UNRELATED = (
    "Denied tool calls should not be retried without investigation\nWhen a tool call is "
    "denied by a harness guard re-sending the identical command hits the same guard "
    "so investigate which hook registered the guard first"
)
WRITE_PATH_TABLES = (
    "entity_origin", "entity_reinforcement", "entity_fingerprint", "write_counters",
)


@pytest.fixture()
def db(tmp_path):
    return MemoryDatabase(tmp_path / "wp.db")


def _lesson(name, text, etype="reasoning_lesson/x"):
    return {"name": name, "entityType": etype, "observations": [text]}


def _q(db, sql, args=()):
    c = sqlite3.connect(db.db_path)
    try:
        return c.execute(sql, args).fetchall()
    finally:
        c.close()


class TestGate:
    def test_near_duplicate_lesson_is_absorbed_not_stored(self, db):
        db.create_entities([_lesson("lesson-a", LESSON)])
        out = db.create_entities([_lesson("lesson-b", LESSON_REWORD)])
        assert out["success"] and out["absorbed_count"] == 1
        assert out["absorbed"][0]["absorbed_by"] == "lesson-a"
        assert out["results"] == [] and out["created"] == 0
        assert _q(db, "SELECT COUNT(*) FROM entities WHERE name='lesson-b'")[0][0] == 0
        assert _q(db, "SELECT count FROM entity_reinforcement")[0][0] == 1

    def test_second_absorption_raises_count(self, db):
        db.create_entities([_lesson("lesson-a", LESSON)])
        db.create_entities([_lesson("b", LESSON_REWORD)])
        out = db.create_entities([_lesson("c", LESSON_REWORD)])
        assert out["absorbed"][0]["reinforcement_count"] == 2

    def test_unrelated_lesson_is_stored(self, db):
        db.create_entities([_lesson("lesson-a", LESSON)])
        out = db.create_entities([_lesson("lesson-u", UNRELATED)])
        assert out["created"] == 1 and out["absorbed_count"] == 0

    def test_curated_type_is_never_gated(self, db):
        db.create_entities([_lesson("m1", LESSON, "auto_memory/feedback")])
        out = db.create_entities([_lesson("m2", LESSON, "auto_memory/feedback")])
        assert out["created"] == 1 and out["absorbed_count"] == 0

    def test_same_name_update_is_not_gated(self, db):
        db.create_entities([_lesson("lesson-a", LESSON)])
        out = db.create_entities([_lesson("lesson-a", LESSON_REWORD)])
        assert out["updated"] == 1 and out["absorbed_count"] == 0

    def test_short_text_is_not_gated(self, db):
        db.create_entities([_lesson("s1", "tiny lesson")])
        out = db.create_entities([_lesson("s2", "tiny lesson")])
        assert out["created"] == 1

    def test_gate_can_be_disabled(self, db, monkeypatch):
        monkeypatch.setenv(write_gate.ENABLED_ENV, "0")
        db.create_entities([_lesson("lesson-a", LESSON)])
        out = db.create_entities([_lesson("b", LESSON)])
        assert out["created"] == 1

    def test_prefix_list_is_configurable(self, db, monkeypatch):
        monkeypatch.setenv(write_gate.PREFIXES_ENV, "distilled")
        db.create_entities([_lesson("d1", LESSON, "distilled/a")])
        out = db.create_entities([_lesson("d2", LESSON, "distilled/a")])
        assert out["absorbed_count"] == 1
        # the default family is no longer gated
        db.create_entities([_lesson("r1", LESSON)])
        assert db.create_entities([_lesson("r2", LESSON)])["created"] == 1

    def test_same_batch_duplicates_are_absorbed(self, db):
        out = db.create_entities([_lesson("a", LESSON), _lesson("b", LESSON_REWORD)])
        assert out["created"] == 1 and out["absorbed_count"] == 1

    def test_absorbed_counter_in_status(self, db):
        db.create_entities([_lesson("a", LESSON)])
        db.create_entities([_lesson("b", LESSON_REWORD)])
        gate = db.get_memory_status()["write_path"]["gate"]
        assert gate["absorbed"] == 1 and gate["passed"] >= 1

    def test_preexisting_family_member_absorbs_via_lazy_fingerprint(self, db):
        # a row written before the gate existed has no fingerprint row
        db.create_entities([_lesson("old", LESSON)])
        c = sqlite3.connect(db.db_path)
        c.execute("DELETE FROM entity_fingerprint")
        c.commit()
        c.close()
        out = db.create_entities([_lesson("new", LESSON_REWORD)])
        assert out["absorbed"][0]["absorbed_by"] == "old"


class TestOrigin:
    def test_origin_recorded_on_create_and_update(self, db):
        db.create_entities(
            [{"name": "e", "entityType": "t", "observations": ["a"]}],
            origin={"agent": "hook:distiller", "session": "s1", "channel": "mcp"},
        )
        db.create_entities(
            [{"name": "e", "entityType": "t", "observations": ["b"]}], origin="agent-x"
        )
        rows = _q(db, "SELECT action, agent, session, channel FROM entity_origin ORDER BY id")
        assert rows[0] == ("create", "hook:distiller", "s1", "mcp")
        assert rows[1][:2] == ("update", "agent-x")

    def test_missing_origin_is_unknown_and_counted(self, db):
        db.create_entities([{"name": "e", "entityType": "t", "observations": ["a"]}])
        db.create_entities(
            [{"name": "f", "entityType": "t", "observations": ["a"]}], origin="who"
        )
        origin = db.get_memory_status()["write_path"]["origin"]
        assert origin["unknown"] == 1 and origin["known"] == 1
        assert origin["unknown_share"] == 0.5
        assert _q(db, "SELECT agent FROM entity_origin ORDER BY id")[0][0] == "unknown"

    def test_per_entity_origin_overrides_request_origin(self, db):
        db.create_entities(
            [{"name": "e", "entityType": "t", "observations": ["a"], "origin": "own"}],
            origin="request",
        )
        assert _q(db, "SELECT agent FROM entity_origin")[0][0] == "own"

    def test_garbage_origin_degrades_to_unknown(self, db):
        db.create_entities(
            [{"name": "e", "entityType": "t", "observations": ["a"]}], origin=["x"]
        )
        assert _q(db, "SELECT agent FROM entity_origin")[0][0] == "unknown"

    def test_absorbed_write_still_records_origin(self, db):
        db.create_entities([_lesson("a", LESSON)], origin="one")
        db.create_entities([_lesson("b", LESSON_REWORD)], origin="two")
        assert ("absorbed", "two") in _q(db, "SELECT action, agent FROM entity_origin")

    def test_wire_dispatch_carries_origin_and_old_clients_still_work(self, tmp_path):
        srv = MemoryDBServer(str(tmp_path / "s.sock"), tmp_path / "w.db")
        ent = [{"name": "e", "entityType": "t", "observations": ["a"]}]
        assert srv._dispatch("create_entities", {"entities": ent})["success"]
        ent2 = [{"name": "f", "entityType": "t", "observations": ["a"]}]
        assert srv._dispatch("create_entities", {"entities": ent2, "origin": "me"})["success"]
        agents = [r[0] for r in _q(srv.db, "SELECT agent FROM entity_origin ORDER BY id")]
        assert agents == ["unknown", "me"]

    def test_schema_change_is_additive_on_an_existing_db(self, tmp_path):
        path = tmp_path / "old.db"
        MemoryDatabase(path).create_entities(
            [{"name": "keep", "entityType": "t", "observations": ["x"]}]
        )
        c = sqlite3.connect(path)
        for t in WRITE_PATH_TABLES:  # move aside: the db now looks pre-change
            c.execute(f"ALTER TABLE {t} RENAME TO old_{t}")
        c.commit()
        c.close()
        MemoryDatabase(path)  # re-open: additive and idempotent
        db = MemoryDatabase(path)
        names = {r[0] for r in _q(db, "SELECT name FROM sqlite_master")}
        assert set(WRITE_PATH_TABLES) <= names
        assert _q(db, "SELECT COUNT(*) FROM entities WHERE name='keep'")[0][0] == 1


class TestReadsDoNotCountAsUse:
    def _seed(self, db):
        db.create_entities([{"name": "gpu-notes", "entityType": "t", "observations": ["rtx 3060 notes"]}])

    def test_search_does_not_bump_access_count_by_default(self, db):
        self._seed(db)
        out = db.search_nodes("rtx")
        assert out["count"] == 1
        assert _q(db, "SELECT access_count FROM entities WHERE name='gpu-notes'")[0][0] == 0

    def test_opt_in_still_bumps(self, db):
        self._seed(db)
        db.search_nodes("rtx", count_access=True)
        assert _q(db, "SELECT access_count FROM entities WHERE name='gpu-notes'")[0][0] == 1

    def test_wire_default_is_off_and_opt_in_works(self, tmp_path):
        srv = MemoryDBServer(str(tmp_path / "s.sock"), tmp_path / "r.db")
        srv._dispatch("create_entities", {"entities": [{"name": "n", "entityType": "t", "observations": ["zebra facts"]}]})
        srv._dispatch("search_nodes", {"query": "zebra"})
        assert _q(srv.db, "SELECT access_count FROM entities")[0][0] == 0
        srv._dispatch("search_nodes", {"query": "zebra", "count_access": True})
        assert _q(srv.db, "SELECT access_count FROM entities")[0][0] == 1

    def test_rewriting_an_entity_is_not_use_either(self, db):
        self._seed(db)
        db.create_entities([{"name": "gpu-notes", "entityType": "t", "observations": ["more"]}])
        assert _q(db, "SELECT access_count FROM entities WHERE name='gpu-notes'")[0][0] == 0


class TestJsonOnlyPayloads:
    def _pickled(self, obj):
        return zlib.compress(pickle.dumps(obj, protocol=4))

    def test_new_writes_are_json_not_pickle(self, db):
        db.create_entities([{"name": "e", "entityType": "t", "observations": ["a"]}])
        blob = _q(db, "SELECT compressed_data FROM entities")[0][0]
        assert not payload_codec.is_pickle_payload(zlib.decompress(blob))
        blob = _q(db, "SELECT compressed_data FROM memory_versions")[0][0]
        assert not payload_codec.is_pickle_payload(zlib.decompress(blob))

    def test_legacy_pickle_row_still_reads_through_guard(self, db):
        row = {"name": "p", "type": "t", "observations": ["old"]}
        assert db._decompress_data(self._pickled(row)) == row

    def test_pickle_with_globals_is_refused_not_executed(self, db):
        import datetime

        blob = self._pickled({"when": datetime.datetime(2026, 1, 1)})
        with pytest.raises(payload_codec.LegacyPickleError):
            db._decompress_data(blob)

    def test_legacy_pickle_disabled_is_a_clear_error(self, db, monkeypatch):
        monkeypatch.setenv(payload_codec.LEGACY_PICKLE_ENV, "0")
        with pytest.raises(payload_codec.LegacyPickleError, match="reencode_legacy_pickle"):
            db._decompress_data(self._pickled({"observations": []}))

    def test_other_historical_shapes_still_decode(self, db):
        assert db._decompress_data(zlib.compress(b'{"observations": ["j"]}')) == {"observations": ["j"]}
        assert db._decompress_data(zlib.compress(b"Type: pattern\nplain"))["observations"] == ["Type: pattern\nplain"]
        assert db._decompress_data(None) == {"observations": []}

    def test_service_modules_do_not_import_pickle(self):
        import pathlib

        root = pathlib.Path(__file__).resolve().parent.parent
        for name in ("memory_db_service.py", "server.py", "write_gate.py"):
            text = (root / name).read_text()
            assert "import pickle" not in text, name
            assert "pickle.loads" not in text, name
