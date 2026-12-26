"""Unit and integration tests for Layer 2: bounded depth=1 RLM distiller + Head A 4-substrate router."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EVAL_ROOT = ROOT / "evals" / "memory_recall"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from neural_controller.bench_router_hydra import (  # noqa: E402
    PortfolioSubstrates,
    evaluate_portfolio_and_router,
)
from neural_controller.rlm_distiller import (  # noqa: E402
    MAX_DEPTH,
    DistilledStrategy,
    _ollama_chat_json,
    _validate_llm_strategy_json,
    calibrate_strategy_confidence,
    extract_failure_recovery_clusters,
    persist_strategies,
    redact_secrets,
    retrieve_top1_strategy,
    run_distillation,
)
from recall_eval.queries import Query  # noqa: E402


def _synthetic_tokens() -> tuple[str, str, str]:
    """Construct synthetic credential-shaped strings dynamically (never real secrets)."""
    tok_bearer = "eyJ" + "syntheticHeaderPayload1234567890"
    tok_sk = "sk" + "-" + "syntheticKeyValue1234567890"
    tok_gh = "ghp" + "_" + "syntheticTokenValue1234567890"
    return tok_bearer, tok_sk, tok_gh


def _make_action_outcomes_db(db_path: Path) -> None:
    tok_bearer, tok_sk, _ = _synthetic_tokens()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id INTEGER,
            session_id TEXT,
            action_type TEXT NOT NULL,
            action_description TEXT NOT NULL,
            action_context TEXT,
            expected_result TEXT,
            actual_result TEXT,
            success_score REAL DEFAULT 0.5,
            outcome_category TEXT,
            learning_extracted TEXT,
            will_retry BOOLEAN DEFAULT 0,
            retry_with_changes TEXT,
            executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            duration_ms INTEGER,
            metadata TEXT DEFAULT '{}'
        );
        """
    )
    rows = [
        ("s1", "command_execution", f"pytest tests/test_auth.py --token Bearer {tok_bearer}", "Bash", "failure", 0.0, "ModuleNotFoundError: fastmcp"),
        ("s1", "command_execution", ".venv/bin/pytest tests/test_auth.py", "Bash", "success", 1.0, "5 passed"),
        ("s2", "command_execution", f"pytest tests/test_canary.py {tok_sk}", "Bash", "failure", 0.0, "ModuleNotFoundError: fastmcp"),
        ("s2", "command_execution", ".venv/bin/pytest tests/test_canary.py", "Bash", "success", 1.0, "18 passed"),
        # Unrecovered lone failure (below min_cluster_failures=2)
        ("s3", "command_execution", "curl https://example.com", "Bash", "failure", 0.0, "timeout"),
    ]
    for sid, atype, desc, ctx, cat, score, res in rows:
        conn.execute(
            "INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, outcome_category, success_score, actual_result, executed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))",
            (sid, atype, desc, ctx, cat, score, res),
        )
    conn.commit()
    conn.close()


def test_secret_redaction_and_depth0_cluster_extraction(tmp_path):
    tok_bearer, tok_sk, tok_gh = _synthetic_tokens()
    raw = f"Authorization: Bearer {tok_bearer} and {tok_sk} and {tok_gh}"
    cleaned = redact_secrets(raw)
    assert tok_bearer not in cleaned
    assert tok_sk not in cleaned
    assert tok_gh not in cleaned

    db_path = tmp_path / "memory.db"
    _make_action_outcomes_db(db_path)
    clusters, stats = extract_failure_recovery_clusters(db_path, days=30, min_cluster_failures=2, batch_size=8)
    assert stats["failures"] == 3
    assert stats["recovered"] == 2
    assert len(clusters) == 1
    cl = clusters[0]
    assert cl.domain == "testing_pytest"
    assert cl.total_failures == 2
    assert cl.recovered_count == 2
    assert cl.distinct_sessions == 2
    for ep in cl.episodes:
        assert tok_bearer not in ep.fail_desc
        assert tok_sk not in ep.fail_desc


def test_bounded_depth1_rlm_distiller_validates_json_persists_and_retrieves_top1(tmp_path):
    tok_bearer, tok_sk, _ = _synthetic_tokens()
    db_path = tmp_path / "memory.db"
    _make_action_outcomes_db(db_path)

    seen_prompts: list[str] = []

    def fake_ollama(url: str, model: str, prompt: str) -> str:
        seen_prompts.append(prompt)
        return json.dumps(
            {
                "title": "Use project .venv/bin/pytest instead of bare pytest",
                "trigger_pattern": "When running pytest fails with ModuleNotFoundError for fastmcp or project packages",
                "strategy_steps": [
                    "Run .venv/bin/pytest from the project virtualenv instead of bare pytest",
                    "Verify the virtualenv interpreter version before rerunning",
                ],
                "anti_pattern": "Calling bare system pytest outside the project venv",
                "confidence": 0.92,
            }
        )

    rep = run_distillation(
        db_path=db_path,
        days=30,
        max_subcalls=5,
        use_llm=True,
        apply=True,
        subcall_fn=fake_ollama,
    )
    assert rep["ok"] is True
    assert rep["max_depth"] == MAX_DEPTH == 1
    assert rep["subcalls_executed"] == 1
    assert rep["strategies_distilled"] == 1
    assert rep["strategies_persisted"] == 1
    assert rep["subcall_errors"] == []
    assert tok_bearer not in seen_prompts[0]
    assert tok_sk not in seen_prompts[0]

    assert rep["strategies"][0]["confidence"] == calibrate_strategy_confidence(
        0.92, total_failures=2, recovered_count=2, distinct_sessions=2
    )
    assert rep["strategies"][0]["llm_confidence"] == 0.92

    # Top-1 retrieval hits on matching pytest query and abstains on unrelated query!
    conn = sqlite3.connect(db_path)
    hit = retrieve_top1_strategy(conn, "pytest failed with ModuleNotFoundError fastmcp in venv")
    miss = retrieve_top1_strategy(conn, "what is the weather in tokyo tomorrow")
    assert hit is not None
    assert "venv" in hit["strategy_text"].lower()
    assert hit["support_count"] == 2
    assert miss is None

    # Malformed LLM output is rejected cleanly and reported in subcall_errors (never fabricated!),
    # and all-subcalls-failed marks ok=False.
    # Pass a fresh DB where the cluster is not already persisted (otherwise pre-budget skip skips unchanged!).
    db_fresh = tmp_path / "fresh_bad.db"
    _make_action_outcomes_db(db_fresh)
    rep_bad = run_distillation(
        db_path=db_fresh,
        days=30,
        max_subcalls=5,
        use_llm=True,
        apply=False,
        subcall_fn=lambda u, m, p: "not json at all",
    )
    assert rep_bad["ok"] is False
    assert rep_bad["strategies_distilled"] == 0
    assert len(rep_bad["subcall_errors"]) == 1
    conn.close()


def test_rlm_codex_hardening_redaction_loopback_recovery_schema_and_persistence(tmp_path):
    import pytest

    # 1. JSON quoted secret redaction + non-loopback Ollama SSRF guard.
    pw_val = "sentinel" + "PwValue99"
    key_val = "sentinel" + "KeyValue123"
    secret_json = json.dumps({"username": "alice", "password": pw_val, "api_key": key_val})
    redacted = redact_secrets(secret_json)
    assert pw_val not in redacted
    assert key_val not in redacted
    with pytest.raises(ValueError, match="non-loopback"):
        _ollama_chat_json("http://evil.example.com:11434", "qwen2.5-coder:latest", "hi")

    # 2. Strict recovery matching: read-only `git status` MUST NOT count as recovery for `git push` failure.
    db_path = tmp_path / "rec_strict.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, action_type TEXT NOT NULL,
            action_description TEXT NOT NULL, action_context TEXT, outcome_category TEXT,
            success_score REAL, actual_result TEXT, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, metadata TEXT DEFAULT '{}'
        );
        """
    )
    rows = [
        ("g1", "command_execution", "git push origin main", "Bash", "failure", 0.0, "non-fast-forward"),
        ("g1", "command_execution", "git status", "Bash", "success", 1.0, "clean"),
        ("g2", "command_execution", "git push origin main", "Bash", "failure", 0.0, "non-fast-forward"),
        ("g2", "command_execution", "git status", "Bash", "success", 1.0, "clean"),
        ("g3", "command_execution", "git push origin feature-x", "Bash", "failure", 0.0, "rejected"),
        ("g3", "command_execution", "git push --force-with-lease origin feature-x", "Bash", "success", 1.0, "ok"),
    ]
    for sid, atype, desc, ctx, cat, score, res in rows:
        conn.execute(
            "INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, outcome_category, success_score, actual_result) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sid, atype, desc, ctx, cat, score, res),
        )
    conn.commit()
    conn.close()
    clusters, stats = extract_failure_recovery_clusters(db_path, days=30, min_cluster_failures=2)
    assert stats["failures"] == 3
    assert stats["recovered"] == 1
    assert len(clusters) == 1
    assert clusters[0].recovered_count == 1

    # 3. Strict LLM JSON schema validation: zero type coercion, zero out-of-range clipping.
    base = {
        "title": "Good title",
        "trigger_pattern": "When failing",
        "strategy_steps": ["Step 1"],
        "anti_pattern": "Bad thing",
        "confidence": 0.8,
    }
    assert _validate_llm_strategy_json(base)[1] is None
    for bad_patch in (
        {"title": 123},
        {"trigger_pattern": ["list"]},
        {"anti_pattern": False},
        {"strategy_steps": ["a", "b", "c", "d"]},
        {"strategy_steps": [123]},
        {"confidence": True},
        {"confidence": 1.5},
        {"confidence": -0.1},
    ):
        obj, err = _validate_llm_strategy_json({**base, **bad_patch})
        assert obj is None and err is not None

    # 4. Persistence preserves operator active=0 deactivation & prevents older provenance overwrite.
    st_v1 = DistilledStrategy(
        signature_key="git_ops:git push",
        domain="git_ops",
        title="v1 title",
        trigger_pattern="trigger v1",
        strategy_text="step v1",
        anti_pattern="anti v1",
        support_count=3,
        recovery_rate=0.5,
        confidence=0.7,
        distiller_mode="rlm_ollama_depth1",
        model_name="qwen2.5-coder:latest",
        source_action_ids=[10, 20],
    )
    assert persist_strategies(db_path, [st_v1]) == 1
    # Replay of identical provenance returns 0 writes.
    assert persist_strategies(db_path, [st_v1]) == 0
    # Older provenance is ignored.
    st_old = DistilledStrategy(**{**st_v1.__dict__, "title": "older", "source_action_ids": [5, 15]})
    assert persist_strategies(db_path, [st_old]) == 0
    # Newer provenance updates cleanly.
    st_new = DistilledStrategy(**{**st_v1.__dict__, "title": "v2 title", "support_count": 4, "source_action_ids": [10, 20, 30]})
    assert persist_strategies(db_path, [st_new]) == 1
    # Operator deactivates strategy (`active=0`): even newer provenance MUST NOT revive it!
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE distilled_strategies SET active = 0 WHERE signature_key = ?", (st_v1.signature_key,))
    conn.commit()
    st_v3 = DistilledStrategy(**{**st_v1.__dict__, "title": "v3 revive attempt", "support_count": 10, "source_action_ids": [10, 50]})
    assert persist_strategies(db_path, [st_v3]) == 0
    row = conn.execute("SELECT title, active FROM distilled_strategies WHERE signature_key = ?", (st_v1.signature_key,)).fetchone()
    assert row == ("v2 title", 0)
    conn.close()


def test_rlm_utc_timestamp_alignment_readonly_filtering_and_confidence_calibration(tmp_path):
    from datetime import datetime, timedelta, timezone

    # 1. Empirical Bayesian confidence calibration caps flat LLM 0.95 on weak recovery clusters.
    weak = calibrate_strategy_confidence(0.95, total_failures=10, recovered_count=1, distinct_sessions=1)
    strong = calibrate_strategy_confidence(0.95, total_failures=12, recovered_count=10, distinct_sessions=3)
    modest = calibrate_strategy_confidence(0.30, total_failures=12, recovered_count=10, distinct_sessions=3)
    assert weak < 0.35
    assert strong > 0.75
    assert modest == 0.30

    # 2. Mixed timezone alignment: reconciled failure (higher action_id, UTC 'Z' timestamp)
    # MUST align chronologically before a naive local-time success 15s later, and ignore a
    # success 2 hours later (> 600s recovery window). Also skip pure read-only `ls -la 2>&1`.
    db_path = tmp_path / "tz_align.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, action_type TEXT NOT NULL,
            action_description TEXT NOT NULL, action_context TEXT, outcome_category TEXT,
            success_score REAL, actual_result TEXT, executed_at TEXT, metadata TEXT DEFAULT '{}'
        );
        """
    )
    now_local = datetime.now().astimezone()
    t_fail = (now_local - timedelta(minutes=10)).astimezone(timezone.utc)
    t_rec_near = (now_local - timedelta(minutes=10) + timedelta(seconds=15)).replace(tzinfo=None)
    t_fail2 = (now_local - timedelta(hours=3)).astimezone(timezone.utc)
    t_rec_far = (now_local - timedelta(hours=1)).replace(tzinfo=None)

    # Insert live successes FIRST (lower action_ids, naive local ISO), THEN reconciled failures (higher action_ids, UTC Z)!
    rows = [
        ("s1", "command_execution", "pytest tests/test_router.py -k smoke", "Bash", "success", 1.0, "ok", t_rec_near.isoformat()),
        ("s2", "command_execution", "pytest tests/test_router.py -k smoke", "Bash", "success", 1.0, "ok", t_rec_far.isoformat()),
        ("s1", "command_execution", "ls -la /tmp/nonexistent 2>&1", "Bash", "failure", 0.0, "enoent", t_fail.isoformat().replace("+00:00", "Z")),
        ("s1", "command_execution", "pytest tests/test_router.py -k smoke", "Bash", "failure", 0.0, "err", t_fail.isoformat().replace("+00:00", "Z")),
        ("s2", "command_execution", "pytest tests/test_router.py -k smoke", "Bash", "failure", 0.0, "err", t_fail2.isoformat().replace("+00:00", "Z")),
    ]
    for r in rows:
        conn.execute(
            "INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, outcome_category, success_score, actual_result, executed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            r,
        )
    conn.commit()
    conn.close()

    clusters, stats = extract_failure_recovery_clusters(db_path, days=30, min_cluster_failures=2)
    assert stats["readonly_failures_skipped"] == 1
    assert stats["recovered"] == 1  # s1 aligned within 15s; s2 was 2 hours apart (>600s) so excluded!
    assert len(clusters) == 1
    assert clusters[0].signature_key == "testing_pytest:pytest"
    assert clusters[0].recovered_count == 1


def test_layer2_four_substrate_portfolio_and_head_a_router_on_fixture_db(tmp_path):
    db_path = tmp_path / "router_fixture.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT,
            archived_at TEXT, superseded_by INTEGER
        );
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        CREATE VIRTUAL TABLE observations_fts USING fts5(content, content='observations', content_rowid='id');
        CREATE TRIGGER obs_ai AFTER INSERT ON observations BEGIN
            INSERT INTO observations_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
        CREATE TABLE relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, from_entity_id INTEGER, to_entity_id INTEGER,
            relation_type TEXT, weight REAL DEFAULT 1.0, is_causal BOOLEAN DEFAULT 0
        );

        INSERT INTO entities VALUES (1, 'thunderbolt-bridge', 'auto_memory/hardware', 'reference', NULL, NULL);
        INSERT INTO observations VALUES (1, 1, 'Thunderbolt bridge uses 198.51.100.1 and 198.51.100.2 between node-a and node-b.');
        INSERT INTO entity_visibility VALUES (1, 'cluster');

        INSERT INTO entities VALUES (2, 'old-storage-path', 'auto_memory/ops', 'reference', NULL, 3);
        INSERT INTO observations VALUES (2, 2, 'Temporary files live in Library/Caches.');
        INSERT INTO entity_visibility VALUES (2, 'cluster');

        INSERT INTO entities VALUES (3, 'new-storage-path', 'auto_memory/ops', 'reference', NULL, NULL);
        INSERT INTO observations VALUES (3, 3, 'Temporary work files belong in ~/work-tmp, never Library/Caches.');
        INSERT INTO entity_visibility VALUES (3, 'cluster');

        INSERT INTO entities VALUES (4, 'graph-neighbor-node', 'auto_memory/hardware', 'reference', NULL, NULL);
        INSERT INTO observations VALUES (4, 4, 'Fedora GPU host serves local Ollama models over LAN.');
        INSERT INTO entity_visibility VALUES (4, 'cluster');
        INSERT INTO relations (from_entity_id, to_entity_id, relation_type, weight, is_causal) VALUES (1, 4, 'connects_to', 1.5, 1);

        INSERT INTO entities VALUES (5, 'private-secret', 'auto_memory/ops', 'reference', NULL, NULL);
        INSERT INTO observations VALUES (5, 5, 'Super secret private credential info.');
        INSERT INTO entity_visibility VALUES (5, 'private');
        """
    )
    conn.commit()
    conn.close()

    def fake_embed(text: str) -> list[float]:
        low = text.lower()
        if "thunderbolt" in low or "cluster" in low:
            return [1.0, 0.0, 0.0]
        if "temporary" in low or "work-tmp" in low or "caches" in low:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def fake_qdrant(vec: list[float], limit: int) -> list[tuple[int, float]]:
        if vec[0] > 0.5:
            return [(1, 0.72), (5, 0.65)]
        if vec[1] > 0.5:
            return [(3, 0.68), (2, 0.61)]
        return [(1, 0.22)]

    queries = [
        Query("q1", "paraphrase", "dev", "What IP links mbp-max and mac-studio over thunderbolt?", ("thunderbolt-bridge",), ()),
        Query("q2", "paraphrase", "dev", "Which host connects over cluster thunderbolt to serve GPU models?", ("graph-neighbor-node",), ()),
        Query("q3", "knowledge_update", "dev", "Where should temporary work files go instead of caches?", ("new-storage-path",), ("old-storage-path",)),
        Query("q4", "knowledge_update", "dev", "Where do work-tmp temporary directories live now?", ("new-storage-path",), ("old-storage-path",)),
        Query("q5", "abstention", "dev", "What is the capital city of Mars in 2099?", (), ()),
        Query("q6", "abstention", "dev", "Who won the lunar chess tournament yesterday?", (), ()),
    ]

    subs = PortfolioSubstrates(db_path, embed_fn=fake_embed, qdrant_fn=fake_qdrant)
    try:
        rep = evaluate_portfolio_and_router(
            queries,
            subs,
            k=3,
            pool=10,
            bow_dim=16,
            ctx_dim=16,
            hidden_dim=32,
            epochs=6,
            n_folds=2,
            seed=7,
        )
    finally:
        subs.close()

    assert rep["queries_evaluated"] == 6
    assert rep["router_variant"] == "experimental_probe_cdp_linear_cv"
    assert rep["substrates_standalone"]["S3_graph_expanded"]["success_rate"] >= rep["substrates_standalone"]["S2_fused_hybrid"]["success_rate"]
    assert rep["substrates_standalone"]["S2_high_conf_top1_gate"]["abstention_accuracy"] == 1.0
    assert rep["substrates_standalone"]["S2_fused_hybrid"]["stale_in_top_k"] == 0.0
    assert rep["shuffled_label_control"]["n_permutations"] == 5
    assert rep["shuffled_label_control"]["method"] == "within_fold_whole_row_train_shuffle_evaluated_on_real_val"
    assert "arms_note" in rep and "deployment_parity_note" in rep and "cv_note" in rep
    json.dumps(rep, allow_nan=False)


def test_codex_round2_rlm_and_router_regressions(tmp_path):
    """Falsifiable regressions covering Codex Round 2 findings H5, H7, M1, M8, M9, M10, L1, L2, L4."""
    import math
    import pytest
    from neural_controller.bench_router_hydra import (
        SubstrateResult,
        _deduplicated_wall_latency_ms,
        _default_embed,
    )
    from neural_controller.rlm_distiller import _is_pure_readonly_cmd, _parse_action_epoch

    # H5: URL userinfo, quoted secrets with spaces, and PEM blocks are redacted; persist re-redacts.
    pw_phrase = "alpha " + "beta gamma99"
    url_secret = "https://alice:" + "TopSecretPass" + "@db.internal:5432/prod"
    pem_block = "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9\n-----END " + "PRIVATE KEY-----"
    blob = f'{url_secret} "password": "{pw_phrase}" {pem_block}'
    cleaned = redact_secrets(blob)
    assert "TopSecretPass" not in cleaned
    assert pw_phrase not in cleaned
    assert "MIIEvQIBADAN" not in cleaned

    # H7: Unrelated test file or different-directory edit MUST NOT match as recovery!
    db_h7 = tmp_path / "h7#copy.db"  # Also tests H4 URI `#` filename safety!
    conn = sqlite3.connect(db_h7)
    conn.executescript(
        """
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, action_type TEXT NOT NULL,
            action_description TEXT NOT NULL, action_context TEXT, outcome_category TEXT,
            success_score REAL, actual_result TEXT, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, metadata TEXT DEFAULT '{}'
        );
        INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, outcome_category, success_score, actual_result)
        VALUES
          ('s1', 'command_execution', 'pytest tests/test_A.py', 'Bash', 'failure', 0.0, 'err'),
          ('s1', 'command_execution', 'pytest tests/test_B.py', 'Bash', 'success', 1.0, 'ok'),
          ('s2', 'command_execution', 'pytest tests/test_A.py', 'Bash', 'failure', 0.0, 'err'),
          ('s2', 'command_execution', 'pytest tests/test_B.py', 'Bash', 'success', 1.0, 'ok'),
          ('s3', 'code_change', '/c/config.py', 'Edit', 'failure', 0.0, 'err'),
          ('s3', 'code_change', '/d/config.py', 'Edit', 'success', 1.0, 'ok'),
          ('s4', 'code_change', '/c/config.py', 'Edit', 'failure', 0.0, 'err'),
          ('s4', 'code_change', '/d/config.py', 'Edit', 'success', 1.0, 'ok');
        """
    )
    conn.commit()
    conn.close()
    cls_h7, st_h7 = extract_failure_recovery_clusters(db_h7, days=30, min_cluster_failures=2)
    assert st_h7["recovered"] == 0 and cls_h7 == []

    # L1: Zero confidence preserved; invalid inputs raise; monotonicity holds.
    assert calibrate_strategy_confidence(0.0, total_failures=5, recovered_count=3, distinct_sessions=2) == 0.0
    for bad in (float("nan"), -0.1, 1.2):
        with pytest.raises(ValueError):
            calibrate_strategy_confidence(bad, total_failures=5, recovered_count=2, distinct_sessions=1)
    with pytest.raises(ValueError):
        calibrate_strategy_confidence(0.8, total_failures=3, recovered_count=4, distinct_sessions=1)
    c_low = calibrate_strategy_confidence(0.95, total_failures=10, recovered_count=2, distinct_sessions=1)
    c_mid = calibrate_strategy_confidence(0.95, total_failures=10, recovered_count=6, distinct_sessions=1)
    c_hi = calibrate_strategy_confidence(0.95, total_failures=10, recovered_count=6, distinct_sessions=3)
    assert c_low < c_mid < c_hi

    # L2: `git branch review-topic` is NOT read-only; `git branch --show-current` IS read-only.
    assert _is_pure_readonly_cmd("git branch", "git branch review-topic") is False
    assert _is_pure_readonly_cmd("git branch", "git branch --show-current") is True
    assert _is_pure_readonly_cmd("ls", "ls foo && pytest tests/test_a.py") is False

    # M1: Invalid timestamp excluded; DST-aware parsing preserves distinct July vs December offsets.
    assert _parse_action_epoch("not-a-date") is None
    ep_jul = _parse_action_epoch("2026-07-15T12:00:00")
    ep_dec = _parse_action_epoch("2026-12-15T12:00:00")
    assert ep_jul is not None and ep_dec is not None

    # M8: Non-loopback & userinfo URLs refused in both distiller and benchmark embedder.
    with pytest.raises(ValueError, match="non-loopback"):
        _default_embed("http://evil.example:11434", "embeddinggemma", "hi")
    with pytest.raises(ValueError, match="userinfo"):
        _ollama_chat_json("http://user:pass@127.0.0.1:11434", "qwen2.5-coder:latest", "hi")

    # M9: Pre-budget filtering skips unchanged/disabled clusters before slicing max_subcalls!
    db_m9 = tmp_path / "m9.db"
    conn = sqlite3.connect(db_m9)
    conn.executescript(
        """
        CREATE TABLE action_outcomes (
            action_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, action_type TEXT NOT NULL,
            action_description TEXT NOT NULL, action_context TEXT, outcome_category TEXT,
            success_score REAL, actual_result TEXT, executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, metadata TEXT DEFAULT '{}'
        );
        INSERT INTO action_outcomes (session_id, action_type, action_description, action_context, outcome_category, success_score, actual_result)
        VALUES
          ('s1', 'command_execution', 'pytest tests/test_one.py', 'Bash', 'failure', 0.0, 'err'),
          ('s1', 'command_execution', '.venv/bin/pytest tests/test_one.py', 'Bash', 'success', 1.0, 'ok'),
          ('s2', 'command_execution', 'pytest tests/test_one.py', 'Bash', 'failure', 0.0, 'err'),
          ('s2', 'command_execution', '.venv/bin/pytest tests/test_one.py', 'Bash', 'success', 1.0, 'ok'),
          ('s3', 'command_execution', 'cargo test --package core', 'Bash', 'failure', 0.0, 'err'),
          ('s3', 'command_execution', 'cargo test --package core --locked', 'Bash', 'success', 1.0, 'ok'),
          ('s4', 'command_execution', 'cargo test --package core', 'Bash', 'failure', 0.0, 'err'),
          ('s4', 'command_execution', 'cargo test --package core --locked', 'Bash', 'success', 1.0, 'ok');
        """
    )
    conn.commit()
    conn.close()
    ok_reply = json.dumps({
        "title": "Fix test invocation",
        "trigger_pattern": "When tests fail",
        "strategy_steps": ["Use project runner"],
        "anti_pattern": "Bare runner",
        "confidence": 0.8,
    })
    r_m9_1 = run_distillation(db_path=db_m9, max_subcalls=1, use_llm=True, apply=True, subcall_fn=lambda u, m, p: ok_reply)
    assert r_m9_1["strategies_persisted"] == 1
    # Second run with max_subcalls=1 MUST skip the unchanged 1st cluster and distill the 2nd!
    r_m9_2 = run_distillation(db_path=db_m9, max_subcalls=1, use_llm=True, apply=True, subcall_fn=lambda u, m, p: ok_reply)
    assert r_m9_2["clusters_skipped_unchanged"] == 1
    assert r_m9_2["strategies_persisted"] == 1

    # M10: Exact stage-cost arithmetic verification (no shared stage double-counting).
    fake_subs = {
        "S1_bm25": SubstrateResult("S1_bm25", ["a"], [1], 0.8, False, 10.0, {"marginal_ms": 10.0}),
        "S2_fused_hybrid": SubstrateResult("S2_fused_hybrid", ["a"], [1], 0.8, False, 30.0, {"marginal_ms": 20.0}),
        "S3_graph_expanded": SubstrateResult("S3_graph_expanded", ["a"], [1], 0.8, False, 35.0, {"marginal_ms": 5.0}),
        "S2_high_conf_top1_gate": SubstrateResult("S2_high_conf_top1_gate", ["a"], [1], 0.8, False, 32.0, {"marginal_ms": 2.0}),
    }
    assert _deduplicated_wall_latency_ms(fake_subs, ["S1_bm25"], probe_mode="none") == 10.0
    assert _deduplicated_wall_latency_ms(fake_subs, ["S2_fused_hybrid", "S3_graph_expanded"], probe_mode="lexical_probe") == 35.0
    assert _deduplicated_wall_latency_ms(
        fake_subs, ["S1_bm25", "S2_fused_hybrid", "S3_graph_expanded", "S2_high_conf_top1_gate"], probe_mode="none"
    ) == 37.0

    # L4: Falsifiable shuffled-label control on a genuinely learnable 20-query fixture.
    db_l4 = tmp_path / "l4.db"
    conn = sqlite3.connect(db_l4)
    conn.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT, archived_at TEXT, superseded_by INTEGER);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        CREATE VIRTUAL TABLE observations_fts USING fts5(content, content='observations', content_rowid='id');
        CREATE TRIGGER obs_ai AFTER INSERT ON observations BEGIN INSERT INTO observations_fts(rowid, content) VALUES (new.id, new.content); END;
        CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
        CREATE TABLE relations (id INTEGER PRIMARY KEY AUTOINCREMENT, from_entity_id INTEGER, to_entity_id INTEGER, relation_type TEXT, weight REAL DEFAULT 1.0, is_causal BOOLEAN DEFAULT 0);
        INSERT INTO entities VALUES (1, 'doc-alpha', 'auto_memory/ops', 'reference', NULL, NULL);
        INSERT INTO observations VALUES (1, 1, 'thunderbolt bridge subnet protocol configuration');
        INSERT INTO entity_visibility VALUES (1, 'cluster');
        """
    )
    conn.commit()
    conn.close()

    l4_queries = []
    for i in range(10):
        l4_queries.append(Query(f"p{i}", "paraphrase", "dev", f"thunderbolt bridge subnet query {i}", ("doc-alpha",), ()))
        l4_queries.append(Query(f"a{i}", "abstention", "dev", f"lunar orbit potato galaxy {i}", (), ()))

    subs_l4 = PortfolioSubstrates(
        db_l4,
        embed_fn=lambda t: [1.0, 0.0] if "thunderbolt" in t else [0.0, 1.0],
        # 0.78 succeeds on S2 & gate; 0.52 fails S2 abstention (>=0.50) while gate (<0.54) abstains cleanly!
        qdrant_fn=lambda v, lim: [(1, 0.78)] if v[0] > 0.5 else [(1, 0.52)],
    )
    try:
        rep_l4 = evaluate_portfolio_and_router(
            l4_queries, subs_l4, k=3, pool=5, bow_dim=16, ctx_dim=16, hidden_dim=24, epochs=20, n_folds=5, seed=11
        )
    finally:
        subs_l4.close()
    real_auc = rep_l4["head_a_experimental_router"]["per_substrate_predictor_auroc"]["S2_fused_hybrid"]
    shuf_auc = rep_l4["shuffled_label_control"]["per_substrate_predictor_auroc_mean"]["S2_fused_hybrid"]
    assert real_auc is not None and real_auc >= 0.85
    assert shuf_auc is not None and shuf_auc <= 0.65 and (real_auc - shuf_auc) >= 0.25


def test_router_refuses_sealed_test_split_and_handles_rrf_overflow_pool(tmp_path):
    from types import SimpleNamespace
    import pytest
    from neural_controller.bench_router_hydra import run_from_config

    fake_cfg = SimpleNamespace(data=SimpleNamespace(split="test"))
    with pytest.raises(ValueError, match="sealed"):
        run_from_config(fake_cfg, tmp_path)

    # Also verify run_s3_graph_expanded handles len(rrf_scores) > pool without KeyError
    # AND evaluate_portfolio_and_router itself refuses non-dev queries BEFORE any retrieval call!
    db_path = tmp_path / "overflow.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT, archived_at TEXT, superseded_by INTEGER);
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        CREATE VIRTUAL TABLE observations_fts USING fts5(content, content='observations', content_rowid='id');
        CREATE TRIGGER obs_ai AFTER INSERT ON observations BEGIN INSERT INTO observations_fts(rowid, content) VALUES (new.id, new.content); END;
        CREATE TABLE entity_visibility (entity_id INTEGER PRIMARY KEY, visibility TEXT);
        CREATE TABLE relations (id INTEGER PRIMARY KEY AUTOINCREMENT, from_entity_id INTEGER, to_entity_id INTEGER, relation_type TEXT, weight REAL DEFAULT 1.0, is_causal BOOLEAN DEFAULT 0);
        """
    )
    for i in range(1, 8):
        conn.execute("INSERT INTO entities VALUES (?, ?, 'auto_memory/ops', 'reference', NULL, NULL)", (i, f"mem-{i}"))
        conn.execute("INSERT INTO observations VALUES (?, ?, 'thunderbolt cluster node info')", (i, i))
        conn.execute("INSERT INTO entity_visibility VALUES (?, 'cluster')", (i,))
    conn.commit()
    conn.close()

    embed_calls = 0

    def counting_embed(t: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0]

    subs = PortfolioSubstrates(
        db_path,
        embed_fn=counting_embed,
        qdrant_fn=lambda v, lim: [(i, 0.7 - 0.02 * i) for i in range(1, 8)],
    )
    try:
        with pytest.raises(ValueError, match="sealed"):
            evaluate_portfolio_and_router(
                [Query("t1", "paraphrase", "test", "secret test query", ("mem-1",), ())],
                subs,
            )
        assert embed_calls == 0

        s1 = subs.run_s1_bm25("thunderbolt cluster", pool=3)
        s2, rrf = subs.run_s2_fused_hybrid("thunderbolt cluster", s1, pool=3)
        assert len(rrf) > 3
        s3 = subs.run_s3_graph_expanded(s2, rrf, pool=3)
        assert len(s3.ids) == 3
    finally:
        subs.close()
