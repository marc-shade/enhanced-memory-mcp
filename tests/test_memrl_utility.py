"""Tests and machine-checked z3 proofs for MemRL runtime Q-utility and Two-Phase retrieval."""

from __future__ import annotations

import asyncio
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


def test_memrl_env_defaults_off_and_rejects_blank_or_unknown_values(monkeypatch) -> None:
    monkeypatch.delenv(mu.MEMRL_PHASE_B_ENV, raising=False)
    assert mu.phase_b_enabled() is False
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

    # 3. Inductive variance bound (MemRL Eq. 13/18):
    # If v <= (alpha / (2 - alpha)) * sigma2, then (1 - alpha)^2 * v + alpha^2 * sigma2 <= (alpha / (2 - alpha)) * sigma2.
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


def test_goal_outcomes_updates_q_idempotently_and_separates_failure_from_unvisited(tmp_path: Path) -> None:
    db_path = tmp_path / "memrl_outcomes.db"

    # 1. Failed outcome pushes entity Q strictly below unvisited 0.0 (-0.3 after 1 failure at alpha=0.3).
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

    # 2. Idempotent replay with same external_key MUST NOT double-update Q.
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
    q_after_dup = mu.load_q_map(db_path, ["bad_sed_recipe"], domain="ssh_cluster")
    assert q_after_dup["bad_sed_recipe"]["update_count"] == 1
    assert q_after_dup["bad_sed_recipe"]["q_value"] == pytest.approx(-0.3, abs=1e-6)

    # 3. Near-miss failure reflection later helps 3 subsequent tasks succeed -> Q climbs strongly positive.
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

    # Domain lookup returns domain-specific Q; unrelated domain falls back to global Q.
    q_dom = mu.load_q_map(db_path, ["failure_reflection_sed_comments"], domain="ssh_cluster")
    q_other = mu.load_q_map(db_path, ["failure_reflection_sed_comments"], domain="git_ops")
    expected_q = 1.0 - (0.7 ** 3)  # 0.657
    assert q_dom["failure_reflection_sed_comments"]["domain"] == "ssh_cluster"
    assert q_dom["failure_reflection_sed_comments"]["q_value"] == pytest.approx(expected_q, abs=1e-5)
    assert q_other["failure_reflection_sed_comments"]["domain"] == "global"
    assert q_other["failure_reflection_sed_comments"]["q_value"] == pytest.approx(expected_q, abs=1e-5)

    stats = mu.get_memrl_stats(db_path, domain="ssh_cluster")
    assert stats["tracked_rows"] == 2
    assert stats["total_updates"] == 4
    assert stats["top_utility"][0]["entity_name"] == "failure_reflection_sed_comments"
    assert stats["bottom_utility"][0]["entity_name"] == "bad_sed_recipe"


def test_hybrid_search_memrl_phase_a_gate_phase_b_rerank_and_cold_start_safety(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "memrl_hybrid.db"
    monkeypatch.delenv(mu.MEMRL_PHASE_B_ENV, raising=False)

    # Populate Q-values: distractor failed 3x (-0.657), good_fix succeeded 3x (+0.657),
    # ood_high_q succeeded 5x (+0.83193) but has low dense similarity (0.12 < delta=0.25).
    for i in range(3):
        goal_outcomes.record_goal_outcome(
            db_path,
            goal_id=f"fail-{i}",
            title="Distractor failed",
            status="failed",
            score=0.0,
            linked_entities=["distractor_high_sim"],
            domain="ops",
        )
        goal_outcomes.record_goal_outcome(
            db_path,
            goal_id=f"win-{i}",
            title="Verified fix succeeded",
            status="succeeded",
            score=1.0,
            linked_entities=["verified_fix_mid_sim"],
            domain="ops",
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
        )

    async def lex(q, n):
        names = ["distractor_high_sim", "verified_fix_mid_sim", "neutral_unvisited"]
        return names, None, {x: {"entity_type": "reasoning_lesson/ops"} for x in names}

    async def den(q, n):
        rows = [
            ("distractor_high_sim", 0.91),
            ("verified_fix_mid_sim", 0.84),
            ("neutral_unvisited", 0.78),
            ("unrelated_high_q", 0.12),  # Below sim_threshold=0.25 -> must be dropped in Phase A
        ]
        return [r[0] for r in rows], None, {r[0]: {"entity_type": "reasoning_lesson/ops", "score": r[1]} for r in rows}

    # 1. Default OFF: pure RRF ordering preserved identically.
    off_out = _run(hrt.hybrid_search("fix ssh config", 3, lex, den, db_path=db_path, domain="ops"))
    assert off_out["fusion"] == "rrf(k=60)"
    assert "memrl" not in off_out
    assert [r["name"] for r in off_out["results"]] == [
        "distractor_high_sim",
        "verified_fix_mid_sim",
        "neutral_unvisited",
    ]

    # 2. Phase B ON (lambda=0.5, sim_threshold=0.25):
    # - verified_fix_mid_sim overtakes distractor_high_sim
    # - unrelated_high_q is filtered out in Phase A despite having highest Q (+0.83193)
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
    # Distractor Q is strictly negative while verified_fix is strictly positive and overtakes it.
    by_name = {r["name"]: r for r in on_out["results"]}
    assert by_name["distractor_high_sim"]["q_value"] < -0.6
    assert by_name["verified_fix_mid_sim"]["memrl_score"] > by_name["distractor_high_sim"]["memrl_score"]

    # 3. Cold-start DB (no entity_q_utility table yet): Phase B fails open and preserves pure similarity order.
    cold_db = tmp_path / "cold_empty.db"
    sqlite3.connect(cold_db).close()
    cold_out = _run(
        hrt.hybrid_search(
            "fix ssh config",
            3,
            lex,
            den,
            use_memrl=True,
            db_path=cold_db,
            domain="ops",
            sim_threshold=0.25,
        )
    )
    assert [r["name"] for r in cold_out["results"]] == [
        "distractor_high_sim",
        "verified_fix_mid_sim",
        "neutral_unvisited",
    ]

    # 4. Zero-variance z-score edge case never produces NaN or division error.
    assert mu.zscore_normalize([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]
    assert mu.zscore_normalize([0.5]) == [0.0]
    assert mu.zscore_normalize([]) == []


def test_memrl_multi_epoch_simulation_beats_passive_similarity_on_distractors(tmp_path: Path) -> None:
    """Empirical multi-epoch check: MemRL (lambda=0.5) escapes high-similarity distractors that trap lambda=0."""
    db_path = tmp_path / "sim_eval.db"

    # 8 recurring operational intents; each has a high-similarity distractor (wrong/stale fix, r=0)
    # and a slightly lower-similarity verified fix (r=1).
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
                )
            last_epoch_hits = epoch_hits
        return last_epoch_hits / len(tasks), len(solved_ever) / len(tasks)

    sr_sim, csr_sim = run_policy(0.0, tmp_path / "sim_only.db")
    sr_memrl, csr_memrl = run_policy(0.5, db_path)

    # Pure similarity (lambda=0) stays trapped on the 0.90-sim distractor forever (0% SR).
    assert sr_sim == 0.0 and csr_sim == 0.0
    # MemRL (lambda=0.5) demotes the distractor after epoch 0 failure and solves 100% by epoch 1+.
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
    # Session A failed (0.0) after citing bad_hint; uncited_mem must NOT be penalized.
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-fail', 'bad_hint', 1, 0.4)"
    )
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-fail', 'uncited_mem', 0, 0.05)"
    )
    conn.execute("INSERT INTO action_outcomes (session_id, success_score) VALUES ('sess-fail', 0.0)")

    # Session B succeeded (1.0) after citing good_hint; CFGI-named entity must be skipped.
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-win', 'good_hint', 1, 0.8)"
    )
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_name, cited, utility_score) VALUES ('sess-win', 'cfgi_internal_note', 1, 0.8)"
    )
    conn.execute("INSERT INTO action_outcomes (session_id, success_score) VALUES ('sess-win', 1.0)")
    conn.commit()
    conn.close()

    # Dry-run reads cleanly without creating tables or writing.
    dry = mu.sync_q_from_session_outcomes(db_path, dry_run=True)
    assert dry["success"] is True and dry["dry_run"] is True
    assert dry["candidates"] == 2 and dry["events_applied"] == 0

    # First apply updates exactly the 2 cited non-CFGI entities.
    first = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert first["success"] is True
    assert first["events_applied"] == 2
    assert first["entities_touched"] == 2

    q_map = mu.load_q_map(db_path, ["bad_hint", "good_hint", "uncited_mem", "cfgi_internal_note"])
    assert q_map["bad_hint"]["q_value"] == pytest.approx(-0.3, abs=1e-6)
    assert q_map["good_hint"]["q_value"] == pytest.approx(0.3, abs=1e-6)
    assert "uncited_mem" not in q_map
    assert "cfgi_internal_note" not in q_map

    # Second apply is strictly idempotent (0 new updates, Q values unchanged).
    second = mu.sync_q_from_session_outcomes(db_path, dry_run=False)
    assert second["events_applied"] == 0
    assert second["skipped_existing"] == 2
    q_map2 = mu.load_q_map(db_path, ["bad_hint", "good_hint"])
    assert q_map2["bad_hint"]["update_count"] == 1
    assert q_map2["good_hint"]["update_count"] == 1

    # Also test record_goal_outcome automatic fallback to session cited entities when linked_entities omitted.
    rec = goal_outcomes.record_goal_outcome(
        db_path,
        goal_id="g-sess-win",
        title="Session win goal",
        status="succeeded",
        score=1.0,
        session_id="sess-win",
        domain="ops",
    )
    assert rec["success"] is True and rec["q_entities_updated"] == 1
    q_after_goal = mu.load_q_map(db_path, ["good_hint"], domain="ops")
    assert q_after_goal["good_hint"]["domain"] == "ops"
    assert q_after_goal["good_hint"]["q_value"] == pytest.approx(0.3, abs=1e-6)

