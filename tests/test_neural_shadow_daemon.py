"""Tests for Layer 1 prospective shadow daemon and online OWM continual updates."""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import stat
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_controller.controller import (  # noqa: E402
    NeuralMemoryController,
    build_context_vector,
    classify_regime,
    extract_candidate_features,
)
from neural_controller.shadow_daemon import (  # noqa: E402
    DEFAULT_MODEL_FILTER,
    compute_prospective_status,
    run_cycle,
)
from ops import citation_feedback as cf  # noqa: E402
from ops import retrieval_log as rl  # noqa: E402


def _make_shadow_line(
    *,
    prompt: str,
    prompt_sha: str,
    session_id: str,
    ts: str = "2026-12-19T18:00:00-0500",
    client: str = "claude",
    model: str = DEFAULT_MODEL_FILTER,
    cands: list[dict],
) -> str:
    return json.dumps(
        {
            "ts": ts,
            "session_id": session_id,
            "model": model,
            "backend": "typed",
            "client": client,
            "prompt_sha": prompt_sha,
            "prompt": prompt,
            "status": "ok",
            "candidates": cands,
        }
    )


def _make_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        INSERT INTO entities VALUES (101, 'reference-thunderbolt-bridge', 'auto_memory/hardware', 'reference');
        INSERT INTO observations VALUES (1, 101, 'Thunderbolt bridge 198.51.100.1 and 198.51.100.2 between node-a and node-b.');
        INSERT INTO entities VALUES (102, 'unrelated-shopping-note', 'auto_memory/misc', 'reference');
        INSERT INTO observations VALUES (2, 102, 'Grocery list bananas milk coffee.');
        """
    )
    conn.commit()
    conn.close()
    rl.init_schema(str(db_path))


def test_bootstrap_then_strict_prospective_scoring_and_online_owm_updates(tmp_path, monkeypatch):
    # One pair is too few to be told apart from chance; that check has its own tests.
    monkeypatch.setattr(cf, "told_apart", lambda *_counts: True)
    state_dir = tmp_path / "neural_state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    ledger_path = tmp_path / "ledger.jsonl"
    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    _make_db(db_path)

    # Seed historical shadow records for initial bootstrap (2 classes).
    boot_lines = []
    for i in range(6):
        boot_lines.append(
            _make_shadow_line(
                prompt=f"Check thunderbolt bridge IP address for mac-studio {i}",
                prompt_sha=f"boot_pos_{i}",
                session_id=f"s_boot_{i}",
                cands=[
                    {"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.62, "incumbent": True, "text": "Thunderbolt bridge 198.51.100.1", "p_useful": 0.85},
                    {"entity_id": 102, "name": "unrelated-shopping-note", "rank": 1, "cosine": 0.51, "incumbent": True, "text": "Grocery list bananas", "p_useful": 0.08},
                ],
            )
        )
    shadow_log.write_text("\n".join(boot_lines) + "\n", encoding="utf-8")

    # 1. Bootstrap cycle: creates checkpoint, advances watermark to EOF, writes ZERO prospective eval rows.
    r_boot = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        ledger_path=ledger_path,
        transcript_roots=(tdir,),
        cfg={"bow_dim": 32, "ctx_dim": 16, "hidden_dim": 48, "bootstrap_epochs": 4},
    )
    assert r_boot["ok"] is True
    assert r_boot["action"] == "bootstrap"
    assert r_boot["bootstrap_prompts"] == 6
    assert r_boot["bootstrap_candidates"] == 12
    assert (state_dir / "controller_checkpoint.npz").is_file()
    assert not (state_dir / "shadow_eval.jsonl").exists()

    # Snapshot pre-update prediction on a brand-new incoming prompt BEFORE appending it!
    pre_ctrl = NeuralMemoryController.load(state_dir)
    new_prompt = "What IP does the thunderbolt bridge use on mbp-max?"
    new_cands = [
        {"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.65, "incumbent": True, "text": "Thunderbolt bridge 198.51.100.1", "p_useful": 0.91},
        {"entity_id": 102, "name": "unrelated-shopping-note", "rank": 1, "cosine": 0.49, "incumbent": False, "text": "Grocery list bananas", "p_useful": 0.05},
    ]
    reg = classify_regime(new_prompt)
    ctx = build_context_vector(client="codex", regime=reg, ctx_dim=pre_ctrl.ctx_dim)
    xp = np.stack([extract_candidate_features(new_prompt, c, bow_dim=pre_ctrl.bow_dim) for c in new_cands], axis=0)
    cp = np.repeat(ctx[None, :], 2, axis=0)
    expected_pre_scores = [round(float(v), 4) for v in pre_ctrl.score_candidates_batch(xp, cp)]
    w_before = pre_ctrl.head_b_utility.w.copy()

    # Append new live record AND a matching post-injection citation in ledger + transcript!
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write(
            _make_shadow_line(
                prompt=new_prompt,
                prompt_sha="live_001",
                session_id="sess-live-1",
                client="codex",
                cands=new_cands,
            )
            + "\n"
        )
    ledger_path.write_text(
        json.dumps({"ts": "2026-12-19T18:01:00Z", "decision": "inject", "session_id": "sess-live-1", "name": "reference-thunderbolt-bridge"}) + "\n",
        encoding="utf-8",
    )
    (tdir / "sess-live-1.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-19T18:02:00Z", "role": "assistant", "content": "Using reference-thunderbolt-bridge on 198.51.100.1."}) + "\n",
        encoding="utf-8",
    )

    # 2. Incremental cycle: scores prospectively with pre_ctrl, THEN updates with teacher + citation!
    r_inc = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        ledger_path=ledger_path,
        transcript_roots=(tdir,),
    )
    assert r_inc["ok"] is True
    assert r_inc["action"] == "incremental"
    assert r_inc["prospective_prompts_scored"] == 1
    assert r_inc["prospective_candidates_scored"] == 2
    assert r_inc["online_teacher_steps"] == 1
    assert r_inc["online_citation_matched"] == 1
    assert r_inc["online_citation_steps"] == 1

    # Verify strict prospective scoring (recorded p_owm MUST equal pre-update scores, NOT post-update!)
    eval_path = state_dir / "shadow_eval.jsonl"
    assert stat.S_IMODE(eval_path.stat().st_mode) == 0o600
    eval_raw = eval_path.read_text(encoding="utf-8")
    assert new_prompt not in eval_raw, "Raw prompt text leaked into shadow_eval.jsonl!"
    assert "reference-thunderbolt-bridge" not in eval_raw, "Candidate name leaked into shadow_eval.jsonl!"
    ev_row = json.loads(eval_raw.strip())
    assert all("name" not in c for c in ev_row["candidates"])
    assert len(ev_row["prompt_sha"]) == 16 and all(ch in "0123456789abcdef" for ch in ev_row["prompt_sha"])
    assert ev_row["session_id"] == "sess-live-1"
    got_scores = [c["p_owm"] for c in ev_row["candidates"]]
    assert got_scores == expected_pre_scores

    # Crash recovery check: deleting shadow_state.json MUST still recover exact watermark
    # and seen_eval_keys from controller_checkpoint.npz (never resetting offset to 0!).
    (state_dir / "shadow_state.json").unlink()
    r_recover = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        ledger_path=ledger_path,
        transcript_roots=(tdir,),
    )
    assert r_recover["ok"] is True
    assert r_recover["action"] == "incremental"
    assert r_recover["prospective_prompts_scored"] == 0
    assert r_recover["shadow_offset"] == r_inc["shadow_offset"]

    # Verify online OWM actually updated weights and respected spectral bound <= 1/beta.
    post_ctrl = NeuralMemoryController.load(state_dir)
    assert not np.allclose(w_before, post_ctrl.head_b_utility.w)
    eigs = np.linalg.eigvalsh(post_ctrl.head_b_utility.p.astype(np.float64))
    assert float(np.max(eigs)) <= (1.0 / post_ctrl.owm_beta) + 1e-5

    # Verify strict RFC-8259 status summary JSON.
    status_rep = compute_prospective_status(state_dir)
    assert status_rep["prospective_filtered"]["prompts"] == 1
    assert status_rep["prospective_filtered"]["candidates"] == 2
    json.dumps(status_rep, allow_nan=False)


def _eval_row(model: str | None, cands: list[tuple[float, float, float]]) -> str:
    """One committed eval row; each candidate is (judge label, ranker score, cosine)."""
    return json.dumps(
        {"model": model, "candidates": [{"p_teacher": t, "p_owm": o, "cosine": c} for t, o, c in cands]}
    )


# The ranker orders these perfectly and cosine orders them exactly backwards.
_RANKER_RIGHT = [(0.9, 0.8, 0.1), (0.8, 0.7, 0.2), (0.1, 0.3, 0.8), (0.2, 0.2, 0.9)]
# The reverse: the ranker is always wrong and cosine is always right.
_RANKER_WRONG = [(0.9, 0.2, 0.9), (0.8, 0.3, 0.8), (0.1, 0.7, 0.2), (0.2, 0.8, 0.1)]


def _status_for(tmp_path: Path, rows: list[str], model_filter: str = DEFAULT_MODEL_FILTER) -> dict:
    state_dir = tmp_path / "state"
    state_dir.mkdir(exist_ok=True)
    (state_dir / "shadow_eval.jsonl").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    status = compute_prospective_status(state_dir, model_filter=model_filter)
    json.dumps(status, allow_nan=False)
    return status


def test_node_with_another_judge_reports_that_judges_numbers_and_names_it(tmp_path):
    status = _status_for(tmp_path, [_eval_row("gemma4:e2b", _RANKER_RIGHT)] * 2)
    rep = status["prospective_reported"]
    assert (rep["judge"], rep["is_training_judge"], rep["reason"]) == ("gemma4:e2b", False, None)
    assert (rep["prompts"], rep["candidates"], rep["useful_candidates"]) == (2, 8, 4)
    assert (rep["owm_auroc"], rep["cosine_auroc"], rep["owm_prauc"]) == (1.0, 0.0, 1.0)
    assert rep["cosine_prauc"] == 0.4167
    # The training filter's own block stays honest: that judge scored nothing here.
    assert status["prospective_filtered"]["prompts"] == 0
    assert status["prospective_filtered"]["owm_auroc"] is None


def test_mixed_judges_are_never_pooled_and_the_training_judge_wins(tmp_path):
    rows = [_eval_row("gemma4:e2b", _RANKER_WRONG)] * 3 + [_eval_row(DEFAULT_MODEL_FILTER, _RANKER_RIGHT)]
    status = _status_for(tmp_path, rows)
    rep = status["prospective_reported"]
    assert (rep["judge"], rep["is_training_judge"]) == (DEFAULT_MODEL_FILTER, True)
    assert (rep["prompts"], rep["owm_auroc"], rep["cosine_auroc"]) == (1, 1.0, 0.0)
    assert set(status["prospective_by_judge"]) == {"gemma4:e2b", DEFAULT_MODEL_FILTER}
    other = status["prospective_by_judge"]["gemma4:e2b"]
    assert (other["prompts"], other["owm_auroc"], other["cosine_auroc"]) == (3, 0.0, 1.0)
    # The two older blocks keep their meaning: one judge, and everything together.
    assert status["prospective_filtered"]["prompts"] == 1
    assert status["prospective_filtered"]["owm_auroc"] == 1.0
    assert (status["prospective_all_models"]["prompts"], status["prospective_all_models"]["candidates"]) == (4, 16)


def test_a_training_judge_that_scored_nothing_does_not_hide_the_real_judge(tmp_path):
    rows = [_eval_row(DEFAULT_MODEL_FILTER, []), _eval_row("gemma4:e2b", _RANKER_RIGHT)]
    rep = _status_for(tmp_path, rows)["prospective_reported"]
    assert (rep["judge"], rep["prompts"], rep["owm_auroc"]) == ("gemma4:e2b", 1, 1.0)


def test_without_the_training_judge_the_judge_with_most_prompts_is_reported(tmp_path):
    # The winner is neither first nor last by name, so only the count can pick it.
    rows = [_eval_row("a", _RANKER_WRONG), _eval_row("c", _RANKER_WRONG)] + [_eval_row("b", _RANKER_RIGHT)] * 2
    rep = _status_for(tmp_path, rows)["prospective_reported"]
    assert (rep["judge"], rep["prompts"], rep["owm_auroc"]) == ("b", 2, 1.0)


def test_empty_training_filter_means_every_judge_trains(tmp_path):
    rep = _status_for(tmp_path, [_eval_row("judge-a", _RANKER_RIGHT)], model_filter="")["prospective_reported"]
    assert (rep["judge"], rep["is_training_judge"]) == ("judge-a", True)


def test_missing_quality_numbers_always_carry_a_reason(tmp_path):
    for rows in ([], [_eval_row("gemma4:e2b", [])]):
        empty = _status_for(tmp_path, rows)["prospective_reported"]
        assert (empty["judge"], empty["is_training_judge"], empty["prompts"]) == (None, False, 0)
        assert empty["owm_auroc"] is None
        assert "no scored prompts" in empty["reason"]

    none_useful = [(0.1, 0.8, 0.1), (0.2, 0.7, 0.2), (0.1, 0.3, 0.8), (0.2, 0.2, 0.9)]
    status = _status_for(tmp_path, [_eval_row(None, none_useful)])
    few = status["prospective_reported"]
    assert (few["judge"], few["prompts"], few["owm_auroc"]) == ("unknown", 1, None)
    assert "0 useful of 4 candidates" in few["reason"]
    assert status["prospective_by_judge"]["unknown"]["reason"] == few["reason"]


def test_partial_line_log_rotation_kill_switch_dry_run_and_lock(tmp_path):
    state_dir = tmp_path / "state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    _make_db(db_path)

    line1 = _make_shadow_line(
        prompt="Restart launchd daemon on port 9106",
        prompt_sha="p1",
        session_id="s1",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.55, "incumbent": True, "text": "tb", "p_useful": 0.8}],
    )
    shadow_log.write_text(line1 + "\n", encoding="utf-8")

    # Dry-run writes nothing.
    r_dry = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        skip_citation_feedback=True,
        dry_run=True,
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )
    assert r_dry["ok"] is True and r_dry["mode"] == "dry-run"
    assert not (state_dir / "controller_checkpoint.npz").exists()

    # Real bootstrap.
    run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        skip_citation_feedback=True,
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )

    # Append a PARTIAL line without trailing newline: offset must NOT advance past it!
    line2 = _make_shadow_line(
        prompt="Fix pytest import bug in server.py",
        prompt_sha="p2",
        session_id="s2",
        cands=[{"entity_id": 102, "name": "unrelated-shopping-note", "rank": 0, "cosine": 0.52, "incumbent": True, "text": "note", "p_useful": 0.1}],
    )
    half = line2[: len(line2) // 2]
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write(half)

    r_part = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_part["prospective_prompts_scored"] == 0

    # Complete the line -> now scored cleanly!
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write(line2[len(line2) // 2 :] + "\n")
    r_done = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_done["prospective_prompts_scored"] == 1

    # Log rotation (truncate/replace with smaller file):
    # Replaying already-scored line2 MUST be deduplicated; brand-new line3 MUST be scored!
    line3 = _make_shadow_line(
        prompt="Verify Qdrant boolean payload filter on mac-studio",
        prompt_sha="abcdef0123456789",
        session_id="s3",
        ts="2026-12-19T18:05:00-0500",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.61, "incumbent": True, "text": "tb", "p_useful": 0.72}],
    )
    shadow_log.unlink()
    shadow_log.write_text(line2 + "\n" + line3 + "\n", encoding="utf-8")
    r_rot = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_rot["duplicates_skipped"] == 1
    assert r_rot["prospective_prompts_scored"] == 1

    # Same-inode, larger-file rotation (reproduces Linux ext4 inode reuse on unlink+create):
    # Rewrite in-place (preserving exact st_ino) with a larger file whose first line changed.
    line4 = _make_shadow_line(
        prompt="Verify Linux ext4 inode-reuse log rotation detection with longer payload text",
        prompt_sha="fedcba9876543210",
        session_id="s4",
        ts="2026-12-19T18:06:00-0500",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.63, "incumbent": True, "text": "tb-ext4-rotation-test-padding", "p_useful": 0.74}],
    )
    prev_ino = shadow_log.stat().st_ino
    with shadow_log.open("r+", encoding="utf-8") as fh:
        fh.seek(0)
        fh.truncate(0)
        fh.write(line3 + "\n" + line4 + "\n")
    assert shadow_log.stat().st_ino == prev_ino
    r_rot_same_ino = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_rot_same_ino["duplicates_skipped"] == 1
    assert r_rot_same_ino["prospective_prompts_scored"] == 1

    # Lock contention skips cleanly.
    lock_fh = open(state_dir / "shadow_daemon.lock", "w", encoding="utf-8")
    fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        r_lock = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
        assert r_lock["skipped"] == "locked"
    finally:
        lock_fh.close()

    # Kill switch skips cleanly.
    (state_dir / "SHADOW_OFF").write_text("1", encoding="utf-8")
    r_off = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_off["skipped"] == "kill_switch"


def test_utility_row_flipping_from_uncited_to_cited_triggers_exact_single_update(tmp_path, monkeypatch):
    # One pair is too few to be told apart from chance; that check has its own tests.
    monkeypatch.setattr(cf, "told_apart", lambda *_counts: True)
    state_dir = tmp_path / "state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    ledger_path = tmp_path / "ledger.jsonl"
    tdir = tmp_path / "transcripts"
    tdir.mkdir()
    _make_db(db_path)

    shadow_log.write_text(
        _make_shadow_line(
            prompt="Check thunderbolt bridge IP between mbp-max and mac-studio",
            prompt_sha="flip_p1",
            session_id="sess-flip",
            cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.61, "incumbent": True, "text": "Thunderbolt bridge 198.51.100.1", "p_useful": 0.75}],
        )
        + "\n",
        encoding="utf-8",
    )
    ledger_path.write_text(
        json.dumps({"ts": "2026-12-19T18:00:00Z", "decision": "inject", "session_id": "sess-flip", "name": "reference-thunderbolt-bridge"}) + "\n",
        encoding="utf-8",
    )
    # Initially assistant replies WITHOUT citing the memory -> cited=0.
    tfile = tdir / "sess-flip.jsonl"
    tfile.write_text(
        json.dumps({"timestamp": "2026-12-19T18:01:00Z", "role": "assistant", "content": "Unrelated reply first."}) + "\n",
        encoding="utf-8",
    )

    r1 = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        ledger_path=ledger_path,
        transcript_roots=(tdir,),
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )
    assert r1["action"] == "bootstrap"
    assert r1["online_citation_updates"] == 1

    # Later turn in the SAME session cites the memory -> existing retrieval_utility row flips cited 0 -> 1!
    with tfile.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"timestamp": "2026-12-19T18:03:00Z", "role": "assistant", "content": "Checking reference-thunderbolt-bridge now."}) + "\n"
        )
    r2 = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        ledger_path=ledger_path,
        transcript_roots=(tdir,),
    )
    assert r2["online_citation_matched"] == 1
    assert r2["online_citation_steps"] == 1

    # Re-running with no further change MUST NOT double-train that row!
    r3 = run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        ledger_path=ledger_path,
        transcript_roots=(tdir,),
    )
    assert r3["online_citation_matched"] == 0
    assert r3["online_citation_steps"] == 0


def test_malformed_lines_bounded_citation_watermark_delayed_match_and_closest_presentation(tmp_path):
    state_dir = tmp_path / "state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    _make_db(db_path)

    # Seed bootstrap with 1 valid line.
    boot = _make_shadow_line(
        prompt="Bootstrap prompt thunderbolt",
        prompt_sha="aaaa1111bbbb2222",
        session_id="sess-boot",
        ts="2026-12-19T17:00:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.6, "incumbent": True, "text": "tb", "p_useful": 0.8}],
    )
    shadow_log.write_text(boot + "\n", encoding="utf-8")
    run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        skip_citation_feedback=True,
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )

    # Insert an unmatched retrieval_utility row BEFORE its shadow line exists.
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO retrieval_utility (session_id, entity_id, entity_name, cited, utility_score, evaluated_at) "
        "VALUES ('sess-delayed', 101, 'reference-thunderbolt-bridge', 1, 1.0, '2026-12-19T18:10:00Z')"
    )
    conn.commit()
    conn.close()

    # Append malformed JSON array, non-numeric rank candidate, invalid session_id,
    # PLUS a complete JSON object for sess-delayed WITHOUT trailing newline!
    bad_rank_line = _make_shadow_line(
        prompt="Bad rank test",
        prompt_sha="cccc3333dddd4444",
        session_id="bad session id with spaces!!",
        ts="2026-12-19T18:01:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": "not-an-int", "cosine": 0.58, "incumbent": True, "text": "tb", "p_useful": 0.7}],
    )
    delayed_line = _make_shadow_line(
        prompt="Delayed matching thunderbolt query",
        prompt_sha="eeee5555ffff6666",
        session_id="sess-delayed",
        ts="2026-12-19T18:09:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.64, "incumbent": True, "text": "tb", "p_useful": 0.9}],
    )
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write("[1, 2, 3]\n")
        fh.write("{corrupt json\n")
        fh.write(bad_rank_line + "\n")
        # Intentionally NO trailing newline: must NOT be read by scoring OR bounded citation lookup!
        fh.write(delayed_line)

    r_step1 = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_step1["ok"] is True
    assert r_step1["malformed_skipped"] == 2
    assert r_step1["prospective_prompts_scored"] == 1
    # sess-delayed row MUST stay unmatched (not peeking past watermark AND not permanently marked trained!)
    assert r_step1["online_citation_matched"] == 0
    assert r_step1["online_citation_unmatched"] == 1

    # Check invalid session_id was sanitized in shadow_eval.jsonl.
    ev = json.loads((state_dir / "shadow_eval.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert ev["session_id"] == "invalid"
    assert ev["prompt_sha"] == "cccc3333dddd4444"

    # Now finish the newline for delayed_line AND add a later presentation AFTER evaluated_at (18:15 > 18:10).
    later_line = _make_shadow_line(
        prompt="Much later presentation after evaluation",
        prompt_sha="1111222233334444",
        session_id="sess-delayed",
        ts="2026-12-19T18:15:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.51, "incumbent": True, "text": "tb", "p_useful": 0.2}],
    )
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write("\n" + later_line + "\n")

    # Verify _select_closest_presentation chooses 18:09 (<= 18:10) over 18:15 (> 18:10).
    from neural_controller.shadow_daemon import _index_shadow_pairs_bounded, _select_closest_presentation

    with shadow_log.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        eof = fh.tell()
        m = _index_shadow_pairs_bounded(fh, eof, {("sess-delayed", 101)})
    chosen_prompt, _, _ = _select_closest_presentation(m[("sess-delayed", 101)], "2026-12-19T18:10:00Z")
    assert chosen_prompt == "Delayed matching thunderbolt query"

    # Unmatched utility row now matches and trains exactly once!
    r_step2 = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_step2["prospective_prompts_scored"] == 2
    assert r_step2["online_citation_matched"] == 1
    assert r_step2["online_citation_steps"] == 1
    assert r_step2["online_citation_unmatched"] == 0


def test_head_a_prospective_telemetry_s4_strategy_lookup_and_proxy_discipline(tmp_path):
    from neural_controller.rlm_distiller import DistilledStrategy, persist_strategies

    state_dir = tmp_path / "state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    _make_db(db_path)

    # Persist one active distilled strategy so shadow scoring exercises live S4 strategy lookup.
    persist_strategies(
        db_path,
        [
            DistilledStrategy(
                signature_key="testing_pytest:pytest",
                domain="testing_pytest",
                title="Run pytest via project venv",
                trigger_pattern="When bare pytest fails with ModuleNotFoundError",
                strategy_text="Use .venv/bin/pytest from project root",
                anti_pattern="Running bare pytest",
                support_count=4,
                recovery_rate=0.75,
                confidence=0.68,
                distiller_mode="rlm_ollama_depth1",
                model_name="qwen2.5-coder:latest",
                source_action_ids=[1, 2, 3, 4],
            )
        ],
    )

    boot = _make_shadow_line(
        prompt="Initial thunderbolt bridge check",
        prompt_sha="a1b2c3d4e5f6a1b2",
        session_id="sess-ha-0",
        ts="2026-12-19T18:00:00Z",
        cands=[
            {"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.62, "incumbent": True, "text": "tb", "p_useful": 0.85},
            {"entity_id": 102, "name": "unrelated-shopping-note", "rank": 1, "cosine": 0.48, "incumbent": True, "text": "note", "p_useful": 0.05},
        ],
    )
    shadow_log.write_text(boot + "\n", encoding="utf-8")
    run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        skip_citation_feedback=True,
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )

    # Append 2 live prompts:
    # 1) matches distilled strategy; useful candidate is rank 4 with incumbent=False -> dense_incumbent_useful MUST be 0.0!
    # 2) abstention noise prompt -> dense_top1_high_conf_gate == 1.0!
    p_hit = _make_shadow_line(
        prompt="pytest failed with ModuleNotFoundError in project venv",
        prompt_sha="c3d4e5f6a1b2c3d4",
        session_id="sess-ha-1",
        ts="2026-12-19T19:00:00Z",
        cands=[
            {"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 4, "cosine": 0.49, "incumbent": False, "text": "tb", "p_useful": 0.88},
        ],
    )
    p_abs = _make_shadow_line(
        prompt="What is the lunar weather tomorrow?",
        prompt_sha="e5f6a1b2c3d4e5f6",
        session_id="sess-ha-2",
        ts="2026-12-19T19:01:00Z",
        cands=[
            {"entity_id": 102, "name": "unrelated-shopping-note", "rank": 0, "cosine": 0.44, "incumbent": True, "text": "note", "p_useful": 0.04},
        ],
    )
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write(p_hit + "\n" + p_abs + "\n")

    r = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r["ok"] is True
    assert r["prospective_prompts_scored"] == 2
    assert r["s4_strategy_hits"] == 1
    # Codex H1: Head A MUST NOT train on dense-only proxy labels from recall_shadow.jsonl!
    assert r["online_head_a_steps"] == 0
    assert all(v == 0 for v in r["telemetry"]["head_a_updates"].values())

    status = compute_prospective_status(state_dir)
    hat = status["head_a_telemetry"]
    assert hat["prompts_routed"] == 2
    assert hat["s4_strategy_lookups_ran"] == 2
    assert hat["s4_strategy_lookup_coverage"] == 1.0
    assert hat["s4_distilled_strategy_hits"] == 1
    assert hat["s4_strategy_hit_rate"] == 0.5
    proxy = hat["dense_policy_proxy_eval"]
    assert proxy["prompts_with_proxies"] == 2
    assert proxy["dense_incumbent_useful_rate"] == 0.0  # rank-4 non-incumbent did NOT count as incumbent!
    assert proxy["dense_top1_high_conf_gate_rate"] == 0.5
    json.dumps(status, allow_nan=False)


def test_crash_eval_boundary_truncation_future_citation_rejection_and_missing_v1_cursor(tmp_path):
    import pytest
    from neural_controller.shadow_daemon import _load_recoverable_state, _select_closest_presentation

    state_dir = tmp_path / "state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    _make_db(db_path)

    boot = _make_shadow_line(
        prompt="Bootstrap thunderbolt check",
        prompt_sha="ab12cd34ef56ab12",
        session_id="sess-0",
        ts="2026-12-19T18:00:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.61, "incumbent": True, "text": "tb", "p_useful": 0.85}],
    )
    shadow_log.write_text(boot + "\n", encoding="utf-8")
    run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        skip_citation_feedback=True,
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )

    p1 = _make_shadow_line(
        prompt="New prompt 1 thunderbolt",
        prompt_sha="cd34ef56ab12cd34",
        session_id="sess-new",
        ts="2026-12-19T19:00:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.62, "incumbent": True, "text": "tb", "p_useful": 0.82}],
    )
    with shadow_log.open("a", encoding="utf-8") as fh:
        fh.write(p1 + "\n")
    run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)

    # Codex H3: Simulate crash immediately after appending an uncommitted eval row BEFORE checkpoint save!
    eval_path = state_dir / "shadow_eval.jsonl"
    committed_text = eval_path.read_text(encoding="utf-8")
    with eval_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"model": DEFAULT_MODEL_FILTER, "candidates": [{"p_teacher": 0.9, "p_owm": 0.9, "cosine": 0.6}]}) + "\n")
    # Status MUST ignore uncommitted tail beyond eval_log_committed_bytes!
    assert compute_prospective_status(state_dir)["prospective_filtered"]["prompts"] == 1
    # Next cycle MUST truncate the uncommitted orphan tail cleanly!
    run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert eval_path.read_text(encoding="utf-8") == committed_text

    # Codex M2: Rotation replay of an OLD event (older than max_seen_shadow_ts_epoch - 60) MUST be
    # skipped even if its key was evicted from seen_eval_keys!
    old_replayed = _make_shadow_line(
        prompt="Ancient replayed event",
        prompt_sha="ef56ab12cd34ef56",
        session_id="sess-ancient",
        ts="2026-12-19T17:00:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.62, "incumbent": True, "text": "tb", "p_useful": 0.82}],
    )
    shadow_log.unlink()
    shadow_log.write_text(old_replayed + "\n", encoding="utf-8")
    r_old = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r_old["duplicates_skipped"] == 1
    assert r_old["prospective_prompts_scored"] == 0

    # Codex M3: Presentation strictly AFTER evaluated_at MUST return None (never train on future!).
    future_only = [(1_766_174_400.0, "future prompt", "claude", {"entity_id": 101, "rank": 0, "cosine": 0.6})]
    assert _select_closest_presentation(future_only, "2025-12-19T18:00:00Z") is None

    # Codex M2: Missing cursor state in BOTH .npz and shadow_state.json MUST fail closed!
    orphan_dir = tmp_path / "orphan_v1"
    NeuralMemoryController(bow_dim=16, ctx_dim=16, hidden_dim=24).save(orphan_dir)
    with pytest.raises(RuntimeError, match="without recoverable cursor state"):
        _load_recoverable_state(orphan_dir)


def test_rows_of_hook_tests_are_neither_scored_nor_trained_on(tmp_path):
    """The live log holds rows of the sessions sess-1, sess-2 and t, which hook tests wrote."""
    state_dir, shadow_log, db_path = tmp_path / "state", tmp_path / "recall_shadow.jsonl", tmp_path / "memory.db"
    _make_db(db_path)

    def rows(ts: str, *sessions: str) -> None:
        with shadow_log.open("a", encoding="utf-8") as fh:
            for i, sid in enumerate(sessions):
                cand = {"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.62,
                        "incumbent": True, "text": "tb", "p_useful": 0.85}  # fmt: skip
                fh.write(_make_shadow_line(prompt=f"Thunderbolt {ts} {i}", prompt_sha=f"{ts}-{i}", session_id=sid, ts=ts, cands=[cand]) + "\n")

    def cycle() -> dict:
        cfg = {"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 1}
        return run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True, cfg=cfg)

    test_sessions = ("sess-1", "sess-2", "t")
    rows("2026-12-19T18:00:00Z", *test_sessions)
    assert cycle()["bootstrap_prompts"] == 0  # nothing to learn from
    rows("2026-12-19T18:10:00Z", "a-chat")
    first = cycle()
    assert (first["prospective_prompts_scored"], first["test_rows_skipped"]) == (1, 0)

    rows("2026-12-19T19:00:00Z", *test_sessions, "a-chat")
    # A mark for a test session must not find its row in the log either.
    for sid in test_sessions:
        rl.record_utility(sid, 101, entity_name="reference-thunderbolt-bridge", cited=True, utility_score=1.0,
                          evidence=cf.MARK_PREFIX + "x", source="recall_gate_transcript", db_path=str(db_path))  # fmt: skip
    second = cycle()
    assert (second["test_rows_skipped"], second["prospective_prompts_scored"]) == (3, 1)
    assert (second["online_teacher_candidates"], second["online_citation_matched"], second["online_citation_unmatched"]) == (1, 0, 3)
    scored = [json.loads(x)["session_id"] for x in (state_dir / "shadow_eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert scored == ["a-chat", "a-chat"]


def test_head_a_online_owm_updates_strictly_from_substrate_outcomes_log(tmp_path):
    state_dir = tmp_path / "state"
    shadow_log = tmp_path / "recall_shadow.jsonl"
    db_path = tmp_path / "memory.db"
    _make_db(db_path)

    boot = _make_shadow_line(
        prompt="Bootstrap thunderbolt",
        prompt_sha="1122334455667788",
        session_id="sess-0",
        ts="2026-12-19T18:00:00Z",
        cands=[{"entity_id": 101, "name": "reference-thunderbolt-bridge", "rank": 0, "cosine": 0.62, "incumbent": True, "text": "tb", "p_useful": 0.85}],
    )
    shadow_log.write_text(boot + "\n", encoding="utf-8")
    run_cycle(
        state_dir=state_dir,
        shadow_log=shadow_log,
        db_path=db_path,
        skip_citation_feedback=True,
        cfg={"bow_dim": 16, "ctx_dim": 16, "hidden_dim": 24, "bootstrap_epochs": 2},
    )

    # Append 2 real multi-substrate records: event 1 selected S3 (hit), event 2 did NOT select S3!
    sub_log = state_dir / "substrate_outcomes.jsonl"
    events = [
        {
            "ts": "2026-12-21T12:00:00Z",
            "prompt_sha": "aaaabbbbccccdddd",
            "client": "antigravity",
            "regime": "factual_qa",
            "selected_substrates": ["S2_fused_hybrid", "S3_graph_expanded"],
            "s1_hits": 3,
            "s2_hits": 5,
            "s3_hits": 2,
            "s4_hit": False,
            "top_rrf": 0.032,
        },
        {
            "ts": "2026-12-21T12:01:00Z",
            "prompt_sha": "bbbbccccddddeeee",
            "client": "claude",
            "regime": "code_edit",
            "selected_substrates": ["S1_bm25", "S2_fused_hybrid"],
            "s1_hits": 2,
            "s2_hits": 4,
            "s3_hits": 0,
            "s4_hit": True,
            "top_rrf": 0.029,
        },
    ]
    sub_log.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    r1 = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r1["ok"] is True
    # Event 1 updates S1, S2, S4, S3 (4 updates); event 2 updates S1, S2, S4 only (3 updates) -> 7 total!
    assert r1["online_head_a_steps"] == 7
    ha = r1["telemetry"]["head_a_updates"]
    assert ha["S1_bm25"] == 2
    assert ha["S2_fused_hybrid"] == 2
    assert ha["S3_graph_expanded"] == 1  # counterfactual-safe: only updated when S3 ran!
    assert ha["S4_distilled_top1"] == 2

    # Second run with no new lines must perform 0 duplicate updates (cursor persisted in .npz)
    r2 = run_cycle(state_dir=state_dir, shadow_log=shadow_log, db_path=db_path, skip_citation_feedback=True)
    assert r2["online_head_a_steps"] == 0
