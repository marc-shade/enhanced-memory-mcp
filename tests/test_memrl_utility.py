"""Tests and machine-checked z3 proofs for MemRL runtime Q-utility and Two-Phase retrieval."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import goal_outcomes  # noqa: E402
import hybrid_recall_tools as hrt  # noqa: E402
import memrl_utility as mu  # noqa: E402


def _run(coro):
    return asyncio.run(coro)


def _table_names(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        return {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    finally:
        conn.close()


def test_memrl_env_defaults_off_and_rejects_blank_or_unknown_values(monkeypatch) -> None:
    monkeypatch.delenv(mu.MEMRL_PHASE_B_ENV, raising=False)
    assert mu.phase_b_enabled() is False
    assert mu.is_memrl_enabled() is False
    for val in ("", " ", "0", "false", "no", "off", "none", "disabled"):
        monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, val)
        assert mu.phase_b_enabled() is False, repr(val)
    for val in ("1", "true", "yes", "on", " TRUE "):
        monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, val)
        assert mu.phase_b_enabled() is True, repr(val)


def test_z3_memrl_math_invariants_proved_unsat() -> None:
    """Machine-check MemRL core algebraic bounds via z3 (negation must be unsat)."""
    z3 = pytest.importorskip("z3")

    def _prove(claim, name: str) -> None:
        solver = z3.Solver()
        solver.add(z3.Not(claim))
        res = solver.check()
        assert res == z3.unsat, f"z3 counterexample for {name}: {solver.model() if res == z3.sat else res}"

    q_old, r, alpha = z3.Reals("q_old r alpha")
    q_new = q_old + alpha * (r - q_old)
    dom = z3.And(q_old >= -1, q_old <= 1, r >= -1, r <= 1, alpha > 0, alpha <= 1)

    # 1. Boundedness: Q_new always remains in [-1, 1].
    _prove(z3.Implies(dom, z3.And(q_new >= -1, q_new <= 1)), "q_bounded")

    # 2. Monotone contraction toward r: |Q_new - r| == (1 - alpha) * |Q_old - r| <= |Q_old - r|.
    abs_old = z3.If(q_old - r >= 0, q_old - r, r - q_old)
    abs_new = z3.If(q_new - r >= 0, q_new - r, r - q_new)
    _prove(
        z3.Implies(dom, z3.And(abs_new == (1 - alpha) * abs_old, abs_new <= abs_old)),
        "monotone_contraction",
    )

    # 3. Inductive variance bound (MemRL Eq. 13/18).
    v, sigma2 = z3.Reals("v sigma2")
    alpha_open = z3.And(alpha > 0, alpha < 1, v >= 0, sigma2 >= 0)
    bound = (alpha / (2 - alpha)) * sigma2
    v_next = (1 - alpha) * (1 - alpha) * v + alpha * alpha * sigma2
    _prove(z3.Implies(z3.And(alpha_open, v <= bound), v_next <= bound), "variance_bound_invariant")

    # 4. Score-to-reward mapping [0, 1] -> [-1, 1] preserves strict sign around 0.5.
    sc = z3.Real("sc")
    rw = 2 * sc - 1
    _prove(
        z3.Implies(
            z3.And(sc >= 0, sc <= 1),
            z3.And(rw >= -1, rw <= 1, (sc > z3.Q(1, 2)) == (rw > 0), (sc < z3.Q(1, 2)) == (rw < 0)),
        ),
        "reward_sign_symmetry",
    )

    # 5. Phase-B monotonicity in Q for equal similarity (lambda in (0, 1]).
    lam, sim_a, sim_b, qa, qb = z3.Reals("lam sim_a sim_b qa qb")
    sa = (1 - lam) * sim_a + lam * qa
    sb = (1 - lam) * sim_b + lam * qb
    _prove(
        z3.Implies(z3.And(lam > 0, lam <= 1, sim_a == sim_b, qa > qb), sa > sb),
        "phase_b_q_monotonicity",
    )

    # 6. Phase-B endpoint preservation: at lambda == 0 or equal Q, higher similarity strictly wins.
    _prove(
        z3.Implies(z3.And(lam >= 0, lam < 1, z3.Or(lam == 0, qa == qb), sim_a > sim_b), sa > sb),
        "phase_b_cold_start_and_lambda0_equivalence",
    )


def test_default_off_creates_no_memrl_tables_and_preserves_original_response_keys(
    tmp_path: Path, monkeypatch
) -> None:
    """Finding #1: with env unset, recording and reconciliation create no MemRL tables or extra keys."""
    monkeypatch.delenv(mu.MEMRL_PHASE_B_ENV, raising=False)
    db_path = tmp_path / "default_off.db"
    sqlite3.connect(db_path).close()

    expected_record_keys = {
        "success",
        "inserted",
        "outcome_id",
        "goal_id",
        "status",
        "score",
        "action_rows_backfilled",
        "strategies_adjusted",
    }
    expected_reconcile_keys = {
        "success",
        "dry_run",
        "candidates",
        "outcomes_recorded",
        "skipped_existing",
        "action_rows_backfilled",
        "strategies_adjusted",
        "sources_scanned",
    }

    r1 = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-off-1",
        title="Ordinary outcome",
        status="succeeded",
        score=1.0,
        external_key="k-off-1",
        linked_entities=["some_entity"],
    )
    assert set(r1.keys()) == expected_record_keys
    assert "entity_q_utility" not in _table_names(db_path)
    assert "memrl_applied_events" not in _table_names(db_path)

    # Duplicate replay with env unset also preserves exact original keys and tables.
    r1_dup = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-off-1",
        title="Ordinary outcome",
        status="succeeded",
        score=1.0,
        external_key="k-off-1",
        linked_entities=["some_entity"],
    )
    assert set(r1_dup.keys()) == {"success", "inserted", "outcome_id", "external_key"}

    empty_checks = tmp_path / "checks"
    empty_checks.mkdir()
    missing_durable = tmp_path / "no_durable.db"

    rec_dry = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=empty_checks, durable_db_path=missing_durable, dry_run=True
    )
    assert set(rec_dry.keys()) == expected_reconcile_keys
    rec_run = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=empty_checks, durable_db_path=missing_durable, dry_run=False
    )
    assert set(rec_run.keys()) == expected_reconcile_keys
    assert "entity_q_utility" not in _table_names(db_path)
    assert "memrl_applied_events" not in _table_names(db_path)


def test_goal_outcomes_updates_q_idempotently_and_separates_failure_from_unvisited(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    db_path = tmp_path / "memrl_outcomes.db"

    r_fail = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-ssh-1",
        title="Naive sed missed commented SSH Port line",
        status="failed",
        score=0.0,
        external_key="ext-ssh-1",
        linked_entities=["bad_sed_recipe"],
        domain="ssh_cluster",
    )
    assert r_fail["success"] is True
    assert r_fail["inserted"] is True
    assert r_fail["q_entities_updated"] == 1

    q_after_fail = mu.load_q_map(db_path, ["bad_sed_recipe", "unvisited_recipe"], domain="ssh_cluster")
    assert q_after_fail["bad_sed_recipe"]["q_value"] == pytest.approx(-0.3, abs=1e-6)
    assert q_after_fail["bad_sed_recipe"]["failure_count"] == 1
    assert "unvisited_recipe" not in q_after_fail

    # Idempotent replay with same external_key MUST NOT double-update Q.
    r_dup = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-ssh-1",
        title="Naive sed missed commented SSH Port line",
        status="failed",
        score=0.0,
        external_key="ext-ssh-1",
        linked_entities=["bad_sed_recipe"],
        domain="ssh_cluster",
    )
    assert r_dup["inserted"] is False
    assert r_dup["q_entities_updated"] == 0
    q_after_dup = mu.load_q_map(db_path, ["bad_sed_recipe"], domain="ssh_cluster")
    assert q_after_dup["bad_sed_recipe"]["update_count"] == 1
    assert q_after_dup["bad_sed_recipe"]["q_value"] == pytest.approx(-0.3, abs=1e-6)

    for i in range(3):
        r_ok = goal_outcomes.record_goal_outcome(
            db_path,
            goal_id=f"g-ssh-win-{i}",
            title=f"Uncomment-or-append SSH config fix #{i}",
            status="succeeded",
            score=1.0,
            external_key=f"ext-ssh-win-{i}",
            linked_entities=["failure_reflection_sed_comments"],
            domain="ssh_cluster",
        )
        assert r_ok["q_entities_updated"] == 1

    q_dom = mu.load_q_map(db_path, ["failure_reflection_sed_comments"], domain="ssh_cluster")
    q_other = mu.load_q_map(db_path, ["failure_reflection_sed_comments"], domain="git_ops")
    expected_q = 1.0 - (0.7 ** 3)
    assert q_dom["failure_reflection_sed_comments"]["domain"] == "ssh_cluster"
    assert q_dom["failure_reflection_sed_comments"]["q_value"] == pytest.approx(expected_q, abs=1e-5)
    assert q_other["failure_reflection_sed_comments"]["domain"] == "global"
    assert q_other["failure_reflection_sed_comments"]["q_value"] == pytest.approx(expected_q, abs=1e-5)

    stats = mu.get_memrl_stats(db_path, domain="ssh_cluster")
    assert stats["tracked_rows"] == 2
    assert stats["total_updates"] == 4
    assert stats["top_utility"][0]["entity_name"] == "failure_reflection_sed_comments"
    assert stats["bottom_utility"][0]["entity_name"] == "bad_sed_recipe"


def test_memrl_schema_has_no_implicit_commit_and_savepoint_isolates_q_failure_with_retry(
    tmp_path: Path, monkeypatch
) -> None:
    """Finding #3: no executescript implicit commit; bad alpha preserves primary write and retry recovers Q."""
    # Part A: ensure_memrl_schema / apply_outcome_q_updates NEVER implicitly commits caller's transaction.
    tx_db = tmp_path / "tx_isolation.db"
    conn = sqlite3.connect(str(tx_db))
    try:
        conn.execute("CREATE TABLE outer_probe (id INTEGER PRIMARY KEY, label TEXT)")
        conn.commit()
        conn.execute("INSERT INTO outer_probe (label) VALUES ('uncommitted_row')")
        assert conn.in_transaction is True
        mu.apply_outcome_q_updates(conn, entity_names=["ent_tx"], score=1.0, outcome_id=99)
        assert conn.in_transaction is True
        conn.rollback()
        assert conn.execute("SELECT COUNT(*) FROM outer_probe").fetchone()[0] == 0
    finally:
        conn.close()

    # Part B: with MemRL enabled and bad alpha, primary goal_outcome still succeeds and commits,
    # savepoint rolls back optional Q work, and retrying same external_key after fixing alpha learns ONCE.
    db3 = tmp_path / "bad_alpha_retry.db"
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    monkeypatch.setenv(mu.MEMRL_ALPHA_ENV, "bad")
    r1 = goal_outcomes.record_goal_outcome(
        db3,
        goal_id="g3",
        title="Primary goal must persist despite bad alpha",
        status="succeeded",
        score=1.0,
        external_key="k3",
        linked_entities=["ent_retry"],
        domain="ops",
    )
    assert r1["success"] is True
    assert r1["inserted"] is True
    assert r1["q_entities_updated"] == 0
    assert "memrl_error" in r1

    conn = sqlite3.connect(str(db3))
    try:
        assert conn.execute("SELECT COUNT(*) FROM goal_outcomes").fetchone()[0] == 1
    finally:
        conn.close()
    assert mu.load_q_map(db3, ["ent_retry"], domain="ops") == {}

    # Fix alpha and retry with same external_key -> goal not duplicated, missing Q update now applied ONCE.
    monkeypatch.delenv(mu.MEMRL_ALPHA_ENV, raising=False)
    r2 = goal_outcomes.record_goal_outcome(
        db3,
        goal_id="g3",
        title="Primary goal must persist despite bad alpha",
        status="succeeded",
        score=1.0,
        external_key="k3",
        linked_entities=["ent_retry"],
        domain="ops",
    )
    assert r2["success"] is True
    assert r2["inserted"] is False
    assert r2["q_entities_updated"] == 1
    q_after_retry = mu.load_q_map(db3, ["ent_retry"], domain="ops")
    assert q_after_retry["ent_retry"]["update_count"] == 1
    assert q_after_retry["ent_retry"]["q_value"] == pytest.approx(0.3, abs=1e-6)

    # Third call is strictly idempotent (already recorded in memrl_applied_events).
    r3 = goal_outcomes.record_goal_outcome(
        db3,
        goal_id="g3",
        title="Primary goal must persist despite bad alpha",
        status="succeeded",
        score=1.0,
        external_key="k3",
        linked_entities=["ent_retry"],
        domain="ops",
    )
    assert r3["inserted"] is False
    assert r3["q_entities_updated"] == 0
    assert mu.load_q_map(db3, ["ent_retry"], domain="ops")["ent_retry"]["update_count"] == 1


def test_hybrid_search_fails_open_to_plain_rrf_on_bad_config_corrupt_q_or_sqlite_error(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Finding #2: invalid config, malformed stored Q values, and SQLite errors fall back to plain limited RRF."""
    db_path = tmp_path / "corrupt_q.db"
    conn = sqlite3.connect(str(db_path))
    mu.ensure_memrl_schema(conn)
    conn.execute(
        "INSERT INTO entity_q_utility (entity_name, domain, q_value, update_count) VALUES ('a', 'global', 'not_a_float', 2)"
    )
    conn.commit()
    conn.close()

    async def lex(q, n):
        return ["a", "b", "c"], None, {}

    async def den(q, n):
        return ["a", "b", "c"], None, {"a": {"score": 0.2}, "b": {"score": 0.9}, "c": {"score": 0.8}}

    plain = _run(hrt.hybrid_search("q", 3, lex, den))
    plain_names = [r["name"] for r in plain["results"]]
    assert plain_names == ["a", "b", "c"]

    # 1. Invalid ENHANCED_MEMORY_MEMRL_LAMBDA=bad fails open to plain limited RRF (never raises) and logs warning.
    monkeypatch.setenv(mu.MEMRL_LAMBDA_ENV, "bad")
    with caplog.at_level("WARNING", logger="enhanced-memory"):
        bad_lam = _run(hrt.hybrid_search("q", 3, lex, den, use_memrl=True, db_path=db_path))
    assert bad_lam["fusion"] == "rrf(k=60)"
    assert "memrl" not in bad_lam
    assert [r["name"] for r in bad_lam["results"]] == plain_names
    assert any("MemRL optional ranking failed" in rec.message for rec in caplog.records)
    monkeypatch.delenv(mu.MEMRL_LAMBDA_ENV, raising=False)

    # 2. Malformed stored numeric value raises inside load_q_map, and hybrid_search fails open cleanly.
    with pytest.raises(ValueError, match="malformed"):
        mu.load_q_map(db_path, ["a", "b", "c"])
    bad_stored = _run(hrt.hybrid_search("q", 3, lex, den, use_memrl=True, db_path=db_path))
    assert bad_stored["fusion"] == "rrf(k=60)"
    assert "memrl" not in bad_stored
    assert [r["name"] for r in bad_stored["results"]] == plain_names

    # 3. SQLite schema error is NOT silently swallowed in load_q_map; hybrid_search catches and returns plain RRF.
    broken_db = tmp_path / "broken_schema.db"
    bconn = sqlite3.connect(str(broken_db))
    bconn.execute("CREATE TABLE entity_q_utility (only_one_col TEXT)")
    bconn.commit()
    bconn.close()
    with pytest.raises(sqlite3.Error):
        mu.load_q_map(broken_db, ["a", "b", "c"])
    broken_out = _run(hrt.hybrid_search("q", 3, lex, den, use_memrl=True, db_path=broken_db))
    assert broken_out["fusion"] == "rrf(k=60)"
    assert "memrl" not in broken_out
    assert [r["name"] for r in broken_out["results"]] == plain_names


def test_phase_a_gate_bypassed_at_lambda_zero_and_cold_start_for_top_k_below_threshold(
    tmp_path: Path, monkeypatch
) -> None:
    """Finding #8: below-threshold top-k result is preserved when lambda == 0 or Q DB has no learned signal."""
    monkeypatch.delenv(mu.MEMRL_PHASE_B_ENV, raising=False)

    async def lex(q, n):
        return ["a", "b", "c"], None, {}

    async def den(q, n):
        return ["a", "b", "c"], None, {"a": {"score": 0.2}, "b": {"score": 0.9}, "c": {"score": 0.8}}

    plain = _run(hrt.hybrid_search("q", 3, lex, den))
    expected = [r["name"] for r in plain["results"]]
    assert expected == ["a", "b", "c"]

    # 1. Cold-start DB (empty Q table) with non-zero lambda=0.5 MUST NOT drop 'a' (dense=0.2 < 0.25).
    cold_db = tmp_path / "cold.db"
    sqlite3.connect(cold_db).close()
    cold_res = _run(
        hrt.hybrid_search("q", 3, lex, den, use_memrl=True, db_path=cold_db, memrl_lambda=0.5, sim_threshold=0.25)
    )
    assert [r["name"] for r in cold_res["results"]] == expected
    assert cold_res["memrl"]["phase_a_bypassed"] is True
    assert cold_res["memrl"]["phase_a_bypass_reason"] == "no_q_signal"

    # 2. Populated Q DB with lambda=0.0 MUST STILL NOT drop 'a' (dense=0.2 < 0.25).
    pop_db = tmp_path / "populated.db"
    goal_outcomes.record_goal_outcome(
        pop_db,
        goal_id="g-pop",
        title="Populated Q",
        status="succeeded",
        score=1.0,
        linked_entities=["b"],
        use_memrl=True,
    )
    lam0_res = _run(
        hrt.hybrid_search("q", 3, lex, den, use_memrl=True, db_path=pop_db, memrl_lambda=0.0, sim_threshold=0.25)
    )
    assert [r["name"] for r in lam0_res["results"]] == expected
    assert lam0_res["memrl"]["phase_a_bypassed"] is True
    assert lam0_res["memrl"]["phase_a_bypass_reason"] == "lambda_zero"


def test_hybrid_search_memrl_phase_a_gate_phase_b_rerank_and_cold_start_safety(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "memrl_hybrid.db"
    monkeypatch.delenv(mu.MEMRL_PHASE_B_ENV, raising=False)

    for i in range(3):
        goal_outcomes.record_goal_outcome(
            db_path,
            goal_id=f"fail-{i}",
            title="Distractor failed",
            status="failed",
            score=0.0,
            linked_entities=["distractor_high_sim"],
            domain="ops",
            use_memrl=True,
        )
        goal_outcomes.record_goal_outcome(
            db_path,
            goal_id=f"win-{i}",
            title="Verified fix succeeded",
            status="succeeded",
            score=1.0,
            linked_entities=["verified_fix_mid_sim"],
            domain="ops",
            use_memrl=True,
        )
    for i in range(5):
        goal_outcomes.record_goal_outcome(
            db_path,
            goal_id=f"ood-{i}",
            title="Unrelated topic succeeded",
            status="succeeded",
            score=1.0,
            linked_entities=["unrelated_high_q"],
            domain="ops",
            use_memrl=True,
        )

    async def lex(q, n):
        names = ["distractor_high_sim", "verified_fix_mid_sim", "neutral_unvisited"]
        return names, None, {x: {"entity_type": "reasoning_lesson/ops"} for x in names}

    async def den(q, n):
        rows = [
            ("distractor_high_sim", 0.91),
            ("verified_fix_mid_sim", 0.84),
            ("neutral_unvisited", 0.78),
            ("unrelated_high_q", 0.12),
        ]
        return [r[0] for r in rows], None, {r[0]: {"entity_type": "reasoning_lesson/ops", "score": r[1]} for r in rows}

    off_out = _run(hrt.hybrid_search("fix ssh config", 3, lex, den, db_path=db_path, domain="ops"))
    assert off_out["fusion"] == "rrf(k=60)"
    assert "memrl" not in off_out
    assert [r["name"] for r in off_out["results"]] == [
        "distractor_high_sim",
        "verified_fix_mid_sim",
        "neutral_unvisited",
    ]

    on_out = _run(
        hrt.hybrid_search(
            "fix ssh config",
            3,
            lex,
            den,
            use_memrl=True,
            db_path=db_path,
            domain="ops",
            memrl_lambda=0.5,
            sim_threshold=0.25,
        )
    )
    assert on_out["fusion"] == "rrf(k=60)+memrl(lambda=0.5)"
    assert on_out["memrl"]["phase_a_filtered_out"] == 1
    assert on_out["memrl"]["q_backed_candidates"] == 2
    ranked = [r["name"] for r in on_out["results"]]
    assert "unrelated_high_q" not in ranked
    assert ranked[0] == "verified_fix_mid_sim"
    assert on_out["results"][0]["q_value"] > 0.6
    by_name = {r["name"]: r for r in on_out["results"]}
    assert by_name["distractor_high_sim"]["q_value"] < -0.6
    assert by_name["verified_fix_mid_sim"]["memrl_score"] > by_name["distractor_high_sim"]["memrl_score"]

    assert mu.zscore_normalize([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]
    assert mu.zscore_normalize([0.5]) == [0.0]
    assert mu.zscore_normalize([]) == []


def test_direct_goal_recording_and_session_reconciliation_share_event_key_without_double_reward(
    tmp_path: Path, monkeypatch
) -> None:
    """Finding #7: direct record_goal_outcome followed by sync/reconcile updates Q exactly ONCE."""
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    db_path = tmp_path / "no_double_reward.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_name TEXT NOT NULL,
            cited INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited) VALUES ('sess-dup', 'cited_once_mem', 1)"
    )
    conn.commit()
    conn.close()

    # 1. Direct recording with session_id and no linked_entities updates cited_once_mem once.
    rec = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-dup-1",
        title="Session goal succeeded",
        status="succeeded",
        score=1.0,
        session_id="sess-dup",
        domain="ops",
    )
    assert rec["success"] is True
    assert rec["q_entities_updated"] == 1
    q1 = mu.load_q_map(db_path, ["cited_once_mem"], domain="ops")
    assert q1["cited_once_mem"]["update_count"] == 1
    assert q1["cited_once_mem"]["q_value"] == pytest.approx(0.3, abs=1e-6)

    # 2. Subsequent session sync and reconcile MUST see the shared event key and apply 0 extra updates.
    sync_rep = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert sync_rep["events_applied"] == 0
    assert sync_rep["skipped_existing"] == 1

    empty_checks = tmp_path / "empty_checks"
    empty_checks.mkdir()
    reconcile_rep = goal_outcomes.reconcile_goal_outcomes(
        db_path,
        outcome_checks_dir=empty_checks,
        durable_db_path=tmp_path / "absent.db",
        dry_run=False,
    )
    assert reconcile_rep["success"] is True
    assert reconcile_rep["session_q_events_applied"] == 0

    q2 = mu.load_q_map(db_path, ["cited_once_mem"], domain="ops")
    assert q2["cited_once_mem"]["update_count"] == 1
    assert q2["cited_once_mem"]["q_value"] == pytest.approx(0.3, abs=1e-6)


def test_session_sync_supports_statusline_action_outcomes_id_schema_and_isolates_reconcile_errors(
    tmp_path: Path, monkeypatch
) -> None:
    """Finding #9: statusline schema (id column, no action_id) works via COUNT(*); sync errors don't abort reconcile."""
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    db_path = tmp_path / "statusline_schema.db"
    conn = sqlite3.connect(str(db_path))
    # Exact statusline schema: `id` primary key (NO `action_id` column).
    conn.executescript(
        """
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_name TEXT NOT NULL,
            cited INTEGER NOT NULL
        );
        CREATE TABLE action_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            action_type TEXT,
            success_score REAL NOT NULL
        );
        INSERT INTO retrieval_utility (session_id, entity_name, cited) VALUES ('sl-1', 'statusline_mem', 1);
        INSERT INTO action_outcomes (session_id, action_type, success_score) VALUES ('sl-1', 'bash', 1.0);
        """
    )
    conn.commit()
    conn.close()

    sync_res = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert sync_res["success"] is True
    assert sync_res["events_applied"] == 1
    q_sl = mu.load_q_map(db_path, ["statusline_mem"])
    assert q_sl["statusline_mem"]["q_value"] == pytest.approx(0.3, abs=1e-6)

    # Reconciliation isolates optional session sync failures and still records new goal outcomes.
    checks_dir = tmp_path / "checks"
    checks_dir.mkdir()
    (checks_dir / "notices.jsonl").write_text(
        json.dumps({"id": "disk-health", "kind": "passed", "at": 1766900000, "message": "all green"}) + "\n",
        encoding="utf-8",
    )

    def _boom(*args, **kwargs):
        raise sqlite3.OperationalError("simulated sync failure")

    monkeypatch.setattr(mu, "sync_q_from_session_outcomes", _boom)
    rec = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=checks_dir, durable_db_path=tmp_path / "absent.db", dry_run=False
    )
    assert rec["success"] is True
    assert rec["outcomes_recorded"] == 1
    assert "session_q_error" in rec


def test_session_sync_pages_past_applied_and_unsettled_rows_across_consecutive_runs(
    tmp_path: Path,
) -> None:
    """Finding #10: LIMIT applies AFTER filtering unsettled and already-applied citations."""
    db_path = tmp_path / "paging_sync.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_name TEXT NOT NULL,
            cited INTEGER NOT NULL
        );
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            success_score REAL NOT NULL
        );
        """
    )
    # Seed 6 unsettled citations FIRST (would completely fill a limit=5 window if not filtered before LIMIT).
    for i in range(6):
        conn.execute(
            "INSERT INTO retrieval_utility (session_id, entity_name, cited) VALUES (?, ?, 1)",
            (f"unsettled-{i}", f"unsettled_ent_{i}"),
        )
    # Seed 12 settled citations after them.
    for i in range(12):
        sid = f"settled-{i}"
        conn.execute(
            "INSERT INTO retrieval_utility (session_id, entity_name, cited) VALUES (?, ?, 1)",
            (sid, f"settled_ent_{i}"),
        )
        conn.execute(
            "INSERT INTO action_outcomes (session_id, success_score) VALUES (?, 1.0)",
            (sid,),
        )
    conn.commit()
    conn.close()

    r1 = mu.sync_q_from_session_outcomes(db_path, dry_run=False, limit=5)
    r2 = mu.sync_q_from_session_outcomes(db_path, dry_run=False, limit=5)
    r3 = mu.sync_q_from_session_outcomes(db_path, dry_run=False, limit=5)
    r4 = mu.sync_q_from_session_outcomes(db_path, dry_run=False, limit=5)

    assert r1["events_applied"] == 5
    assert r2["events_applied"] == 5
    assert r3["events_applied"] == 2
    assert r4["events_applied"] == 0
    assert r4["skipped_existing"] == 12

    all_q = mu.load_q_map(db_path, [f"settled_ent_{i}" for i in range(12)])
    assert len(all_q) == 12
    assert all(rec["update_count"] == 1 for rec in all_q.values())


def test_memrl_multi_epoch_simulation_beats_passive_similarity_on_distractors(tmp_path: Path) -> None:
    """Empirical multi-epoch check: MemRL (lambda=0.5) escapes high-similarity distractors that trap lambda=0."""
    db_path = tmp_path / "sim_eval.db"
    tasks = [
        {
            "id": f"task_{i}",
            "good": f"verified_fix_{i}",
            "bad": f"stale_distractor_{i}",
            "ood": f"unrelated_high_q_{i}",
        }
        for i in range(8)
    ]

    def run_policy(lam: float, eval_db: Path) -> tuple[float, float]:
        solved_ever: set[str] = set()
        last_epoch_hits = 0
        for epoch in range(6):
            epoch_hits = 0
            for t in tasks:
                candidates = [
                    {"name": t["bad"], "rrf_score": 0.0328, "dense_score": 0.90},
                    {"name": t["good"], "rrf_score": 0.0315, "dense_score": 0.85},
                    {"name": t["ood"], "rrf_score": 0.0200, "dense_score": 0.15},
                ]
                q_map = mu.load_q_map(eval_db, [c["name"] for c in candidates], domain="ops")
                picked, _ = mu.phase_b_rerank(
                    candidates, q_map, limit=1, lam=lam, sim_threshold=0.25
                )
                chosen = picked[0]["name"]
                succeeded = chosen == t["good"]
                if succeeded:
                    epoch_hits += 1
                    solved_ever.add(t["id"])
                goal_outcomes.record_goal_outcome(
                    eval_db,
                    goal_id=f"{t['id']}_ep{epoch}",
                    title=f"Sim {t['id']} epoch {epoch}",
                    status="succeeded" if succeeded else "failed",
                    score=1.0 if succeeded else 0.0,
                    linked_entities=[chosen],
                    domain="ops",
                    use_memrl=True,
                )
            last_epoch_hits = epoch_hits
        return last_epoch_hits / len(tasks), len(solved_ever) / len(tasks)

    sr_sim, csr_sim = run_policy(0.0, tmp_path / "sim_only.db")
    sr_memrl, csr_memrl = run_policy(0.5, db_path)
    assert sr_sim == 0.0 and csr_sim == 0.0
    assert sr_memrl == 1.0 and csr_memrl == 1.0


def test_sync_q_from_session_outcomes_uses_only_cited_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "session_sync.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_id INTEGER,
            entity_name TEXT NOT NULL,
            cited INTEGER NOT NULL,
            utility_score REAL
        );
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            success_score REAL NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-fail', 'bad_hint', 1, 0.4)"
    )
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-fail', 'uncited_mem', 0, 0.05)"
    )
    conn.execute("INSERT INTO action_outcomes (session_id, success_score) VALUES ('sess-fail', 0.0)")
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-win', 'good_hint', 1, 0.8)"
    )
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-win', 'cfgi_internal_note', 1, 0.8)"
    )
    conn.execute("INSERT INTO action_outcomes (session_id, success_score) VALUES ('sess-win', 1.0)")
    conn.commit()
    conn.close()

    dry = mu.sync_q_from_session_outcomes(db_path, dry_run=True)
    assert dry["success"] is True and dry["dry_run"] is True
    assert dry["candidates"] == 2 and dry["events_applied"] == 0

    first = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert first["success"] is True
    assert first["events_applied"] == 2
    assert first["entities_touched"] == 2

    q_map = mu.load_q_map(db_path, ["bad_hint", "good_hint", "uncited_mem", "cfgi_internal_note"])
    assert q_map["bad_hint"]["q_value"] == pytest.approx(-0.3, abs=1e-6)
    assert q_map["good_hint"]["q_value"] == pytest.approx(0.3, abs=1e-6)
    assert "uncited_mem" not in q_map
    assert "cfgi_internal_note" not in q_map

    second = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert second["events_applied"] == 0
    assert second["skipped_existing"] == 2
    q_map2 = mu.load_q_map(db_path, ["bad_hint", "good_hint"])
    assert q_map2["bad_hint"]["update_count"] == 1
    assert q_map2["good_hint"]["update_count"] == 1

    rec = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-sess-win",
        title="Session win goal",
        status="succeeded",
        score=1.0,
        session_id="sess-win",
        domain="ops",
        use_memrl=True,
    )
    assert rec["success"] is True and rec["q_entities_updated"] == 1
    q_after_goal = mu.load_q_map(db_path, ["good_hint"], domain="ops")
    assert q_after_goal["good_hint"]["domain"] == "ops"
    assert q_after_goal["good_hint"]["q_value"] == pytest.approx(0.3, abs=1e-6)


def test_reconcile_catches_up_missed_q_update_for_outcome_without_session_id(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 2 #4: nightly reconciliation recovers missed Q updates for session-less notices without replaying strategy feedback."""
    db_path = tmp_path / "catchup_nosess.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE distilled_strategies (
            strategy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            signature_key TEXT NOT NULL,
            domain TEXT NOT NULL,
            confidence REAL NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            updated_at TIMESTAMP
        )
        """
    )
    conn.execute(
        "INSERT INTO distilled_strategies (signature_key, domain, confidence, active) VALUES ('k1', 'sqlite_qdrant', 0.50, 1)"
    )
    conn.commit()
    conn.close()

    checks_dir = tmp_path / "checks"
    checks_dir.mkdir()
    (checks_dir / "notices.jsonl").write_text(
        json.dumps(
            {
                "id": "sqlite-canary",
                "kind": "passed",
                "at": 1766900000,
                "message": "SQLite canary green. See recovery.md",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # First reconcile runs with MemRL enabled and bad alpha: outcome persists (session_id=None), Q fails.
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    monkeypatch.setenv(mu.MEMRL_ALPHA_ENV, "bad")
    r1 = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=checks_dir, durable_db_path=tmp_path / "absent.db", dry_run=False
    )
    assert r1["success"] is True
    assert r1["outcomes_recorded"] == 1
    assert mu.load_q_map(db_path, ["recovery.md"], domain="sqlite_qdrant") == {}

    conn = sqlite3.connect(str(db_path))
    conf_after_r1 = float(conn.execute("SELECT confidence FROM distilled_strategies WHERE signature_key='k1'").fetchone()[0])
    conn.close()
    assert conf_after_r1 > 0.50

    # Repair alpha and reconcile again -> outcomes_recorded stays 0, strategy confidence does NOT replay,
    # and missing Q update for recovery.md IS applied cleanly!
    monkeypatch.delenv(mu.MEMRL_ALPHA_ENV, raising=False)
    r2 = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=checks_dir, durable_db_path=tmp_path / "absent.db", dry_run=False
    )
    assert r2["success"] is True
    assert r2["outcomes_recorded"] == 0
    assert r2["goal_q_catchup_applied"] == 1
    q_rec = mu.load_q_map(db_path, ["recovery.md"], domain="sqlite_qdrant")
    assert q_rec["recovery.md"]["update_count"] == 1
    assert q_rec["recovery.md"]["q_value"] == pytest.approx(0.3, abs=1e-6)

    conn = sqlite3.connect(str(db_path))
    conf_after_r2 = float(conn.execute("SELECT confidence FROM distilled_strategies WHERE signature_key='k1'").fetchone()[0])
    conn.close()
    assert conf_after_r2 == pytest.approx(conf_after_r1, abs=1e-6)


def test_reconcile_learns_durable_outcomes_in_chronological_order(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 2 #5: failure followed by recovery in one nightly batch learns failure first, recovery second."""
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    db_path = tmp_path / "chrono_mem.db"
    durable_db = tmp_path / "durable.db"

    mconn = sqlite3.connect(str(db_path))
    mconn.execute(
        """
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_name TEXT NOT NULL,
            cited INTEGER NOT NULL
        )
        """
    )
    mconn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited) VALUES ('sess-chrono', 'shared_recipe', 1)"
    )
    mconn.commit()
    mconn.close()

    dconn = sqlite3.connect(str(durable_db))
    dconn.executescript(
        """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE submissions (
            id INTEGER PRIMARY KEY,
            session_id TEXT NOT NULL,
            status TEXT NOT NULL,
            content TEXT,
            answer TEXT,
            settled_at REAL,
            created_at REAL
        );
        INSERT INTO sessions VALUES ('sess-chrono', 'ops-worker');
        -- Older failure (t=1000) followed by newer recovery (t=2000).
        INSERT INTO submissions VALUES (1, 'sess-chrono', 'failed', 'step 1', 'err', 1000.0, 999.0);
        INSERT INTO submissions VALUES (2, 'sess-chrono', 'done', 'step 2', 'ok', 2000.0, 1999.0);
        """
    )
    dconn.commit()
    dconn.close()

    checks_dir = tmp_path / "empty_checks"
    checks_dir.mkdir()
    rec = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=checks_dir, durable_db_path=durable_db, dry_run=False
    )
    assert rec["success"] is True
    assert rec["outcomes_recorded"] == 2

    # Chronological EMA (alpha=0.3):
    #   step 1 fail (-1.0): Q = -0.3
    #   step 2 win  (+1.0): Q = -0.3 + 0.3 * (1.0 - (-0.3)) = +0.09
    # Reverse order would wrongly yield -0.09!
    q_map = mu.load_q_map(db_path, ["shared_recipe"])
    assert q_map["shared_recipe"]["update_count"] == 2
    assert q_map["shared_recipe"]["q_value"] == pytest.approx(0.09, abs=1e-5)


def test_hybrid_search_offloads_q_lookup_from_event_loop_with_bounded_timeout(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Round 2 #6: slow/blocked load_q_map never stalls the event loop and times out cleanly to plain RRF."""
    import time

    db_path = tmp_path / "timeout.db"
    sqlite3.connect(db_path).close()

    def _slow_load_q_map(*args, **kwargs):
        time.sleep(0.25)
        return {}

    monkeypatch.setattr(mu, "load_q_map", _slow_load_q_map)
    monkeypatch.setenv(mu.MEMRL_DB_TIMEOUT_ENV, "0.05")

    async def lex(q, n):
        return ["a", "b"], None, {}

    async def den(q, n):
        return ["a", "b"], None, {"a": {"score": 0.9}, "b": {"score": 0.8}}

    async def _run_with_heartbeat():
        ticks = 0
        stop = False

        async def _heartbeat():
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0.01)

        hb = asyncio.create_task(_heartbeat())
        try:
            res = await hrt.hybrid_search("q", 2, lex, den, use_memrl=True, db_path=db_path)
        finally:
            stop = True
            await hb
        return res, ticks

    with caplog.at_level("WARNING", logger="enhanced-memory"):
        res, ticks = _run(_run_with_heartbeat())

    assert ticks >= 2, f"Event loop appeared stalled during Q lookup (ticks={ticks})"
    assert res["fusion"] == "rrf(k=60)"
    assert "memrl" not in res
    assert [r["name"] for r in res["results"]] == ["a", "b"]
    assert any("MemRL optional ranking failed" in r.message for r in caplog.records)


def test_two_opposing_goals_in_one_session_credit_only_their_linked_entities(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 2 #7: two opposing goals in one session with distinct linked_entities never cross-credit."""
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    db_path = tmp_path / "opposing_goals.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE retrieval_utility (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            entity_name TEXT NOT NULL,
            cited INTEGER NOT NULL
        )
        """
    )
    conn.executemany(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited) VALUES (?, ?, 1)",
        [("sess-opp", "ent_A"), ("sess-opp", "ent_B")],
    )
    conn.commit()
    conn.close()

    goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-opp-1",
        title="Goal A failed",
        status="failed",
        score=0.0,
        session_id="sess-opp",
        linked_entities=["ent_A"],
        domain="ops",
    )
    goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-opp-2",
        title="Goal B succeeded",
        status="succeeded",
        score=1.0,
        session_id="sess-opp",
        linked_entities=["ent_B"],
        domain="ops",
    )

    sync_rep = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert sync_rep["events_applied"] == 0

    empty_checks = tmp_path / "empty_checks"
    empty_checks.mkdir()
    rec_rep = goal_outcomes.reconcile_goal_outcomes(
        db_path, outcome_checks_dir=empty_checks, durable_db_path=tmp_path / "absent.db", dry_run=False
    )
    assert rec_rep["goal_q_catchup_applied"] == 0
    assert rec_rep["session_q_events_applied"] == 0

    q = mu.load_q_map(db_path, ["ent_A", "ent_B"], domain="ops")
    assert q["ent_A"]["update_count"] == 1
    assert q["ent_A"]["q_value"] == pytest.approx(-0.3, abs=1e-6)
    assert q["ent_B"]["update_count"] == 1
    assert q["ent_B"]["q_value"] == pytest.approx(0.3, abs=1e-6)


def test_long_entity_names_over_200_chars_preserved_losslessly(
    tmp_path: Path, monkeypatch
) -> None:
    """Round 2 nit: entity names >200 chars sharing a 200-char prefix stay distinct across write and lookup."""
    monkeypatch.setenv(mu.MEMRL_PHASE_B_ENV, "1")
    db_path = tmp_path / "long_names.db"
    prefix = "long_memory_entity_prefix_" + ("x" * 190)
    name_fail = prefix + "_tail_fail"
    name_win = prefix + "_tail_win"
    assert len(name_fail) > 210 and name_fail[:200] == name_win[:200]

    goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-long-1",
        title="Long fail",
        status="failed",
        score=0.0,
        linked_entities=[name_fail],
    )
    goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-long-2",
        title="Long win",
        status="succeeded",
        score=1.0,
        linked_entities=[name_win],
    )

    q = mu.load_q_map(db_path, [name_fail, name_win])
    assert q[name_fail]["q_value"] == pytest.approx(-0.3, abs=1e-6)
    assert q[name_win]["q_value"] == pytest.approx(0.3, abs=1e-6)
