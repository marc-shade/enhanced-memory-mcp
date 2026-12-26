"""Tests for evals/memory_recall: the harness must be able to fail.

Covers query validation and the dev/test firewall, hand-computed metric values,
bootstrap behavior, the read-only plain-files baseline, server-system parsing
and loud failure on a dead or degraded backend, and a real Hydra run that must
leave a resolved config snapshot.

Gaps / not covered: server systems are exercised against a call_tool double
(shapes copied from the server's tool code), not a live server; retrieval
quality on a real corpus is not tested.
"""

import asyncio
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parent.parent / "evals" / "memory_recall"
sys.path.insert(0, str(EVAL))

from recall_eval.metrics import Retrieval, bootstrap_mean, calibrate_floor, score_query  # noqa: E402
from recall_eval.queries import Query, QueryFileError, load_queries  # noqa: E402
from recall_eval.runner import evaluate  # noqa: E402
from recall_eval.systems import (  # noqa: E402
    PlainFilesSystem, ServerError, ServerSystem, load_corpus, seed_server,
)

FIX_Q = EVAL / "fixtures" / "queries.jsonl"
FIX_C = EVAL / "fixtures" / "corpus"
_FALLBACK_HYDRA_PY = Path("/opt/homebrew/Caskroom/miniconda/base/bin/python3")


def _hydra_python() -> str:
    try:
        hydra_spec = importlib.util.find_spec("hydra")
    except (ModuleNotFoundError, ValueError):
        hydra_spec = None
    if hydra_spec is not None:
        return sys.executable
    if _FALLBACK_HYDRA_PY.is_file():
        return str(_FALLBACK_HYDRA_PY)
    pytest.skip("hydra-core not installed in active interpreter")


def run(coro):
    return asyncio.run(coro)


# --- queries / split --------------------------------------------------------


def test_dev_load_never_returns_test_rows():
    ids = {q.id for q in load_queries(FIX_Q, "dev")}
    assert ids and all(i.startswith("d-") for i in ids)


def test_test_split_requires_explicit_confirmation():
    with pytest.raises(QueryFileError, match="confirm_test"):
        load_queries(FIX_Q, "test")
    ids = {q.id for q in load_queries(FIX_Q, "test", confirm_test=True)}
    assert ids and all(i.startswith("t-") for i in ids)


@pytest.mark.parametrize("line,msg", [
    ('{"id":"a","category":"knowledge_update","split":"dev","query":"q","relevant":["x"]}', "needs stale"),
    ('{"id":"a","category":"abstention","split":"dev","query":"q","relevant":["x"]}', "no relevant"),
    ('{"id":"a","category":"paraphrase","split":"dev","query":"q"}', "needs relevant"),
    ('{"id":"a","category":"weird","split":"dev","query":"q","relevant":["x"]}', "category"),
    ('{"id":"a","category":"paraphrase","split":"holdout","query":"q","relevant":["x"]}', "split"),
    ('{"id":"a","category":"paraphrase","split":"dev","query":"q","relevant":["x"],"stale":["x"]}', "both"),
    ("not json", "not JSON"),
])
def test_invalid_query_rows_are_rejected(tmp_path, line, msg):
    p = tmp_path / "q.jsonl"
    p.write_text(line + "\n")
    with pytest.raises(QueryFileError, match=msg):
        load_queries(p, "dev")


def test_duplicate_ids_rejected(tmp_path):
    row = '{"id":"a","category":"paraphrase","split":"dev","query":"q","relevant":["x"]}\n'
    p = tmp_path / "q.jsonl"
    p.write_text(row + row)
    with pytest.raises(QueryFileError, match="duplicate"):
        load_queries(p, "dev")


# --- metrics ----------------------------------------------------------------


def Q(cat, rel=(), stale=()):
    return Query("q", cat, "dev", "text", tuple(rel), tuple(stale))


def test_recall_mrr_hand_computed():
    s = score_query(Q("paraphrase", ["a", "b"]), Retrieval(("x", "a", "y", "z", "w", "b"), 0.9), k=3, floor=0.5)
    assert s["recall"] == 0.5          # only a is within top 3
    assert s["mrr"] == 0.5             # first relevant at rank 2
    assert s["confident"] == 1.0
    miss = score_query(Q("paraphrase", ["a"]), Retrieval(("x",), 0.1), k=3, floor=0.5)
    assert miss["recall"] == 0.0 and miss["mrr"] == 0.0 and miss["confident"] == 0.0


def test_knowledge_update_requires_current_above_stale_and_stale_out_of_topk():
    q = Q("knowledge_update", ["new"], ["old"])
    good = score_query(q, Retrieval(("new", "x", "y"), 0.9), k=3, floor=None)
    assert good["update_ok"] == 1.0 and good["stale_in_topk"] == 0.0
    stale_above = score_query(q, Retrieval(("old", "new"), 0.9), k=3, floor=None)
    assert stale_above["update_ok"] == 0.0 and stale_above["stale_in_topk"] == 1.0
    stale_below_cutoff = score_query(q, Retrieval(("new", "a", "b", "old"), 0.9), k=3, floor=None)
    assert stale_below_cutoff["update_ok"] == 1.0 and stale_below_cutoff["stale_in_topk"] == 0.0
    both_in_topk = score_query(q, Retrieval(("new", "old"), 0.9), k=3, floor=None)
    assert both_in_topk["update_ok"] == 0.0   # current ranks first but stale is still in top-k
    absent = score_query(q, Retrieval(("x", "y"), 0.9), k=3, floor=None)
    assert absent["update_ok"] == 0.0


def test_abstention_scores_against_floor():
    a = Q("abstention")
    assert score_query(a, Retrieval(("x",), 0.30), 5, 0.5)["abstain_ok"] == 1.0
    assert score_query(a, Retrieval(("x",), 0.50), 5, 0.5)["abstain_ok"] == 0.0
    assert score_query(a, Retrieval((), 0.0), 5, 0.5)["abstain_ok"] == 1.0


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    vals = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    a = bootstrap_mean(vals, 500, 0.95, seed=3)
    assert a == bootstrap_mean(vals, 500, 0.95, seed=3)
    assert a["ci_low"] <= a["mean"] <= a["ci_high"] and a["ci_low"] < a["ci_high"]
    assert bootstrap_mean([1.0] * 6, 200, 0.95, 0)["ci_low"] == 1.0


def test_calibrate_floor_separates_dev_scores():
    f = calibrate_floor([0.1, 0.2, 0.3], [0.7, 0.8, 0.9])
    assert 0.3 < f <= 0.7


def test_metric_is_able_to_tell_oracle_from_null_system():
    qs = load_queries(FIX_Q, "dev")

    class Oracle:
        name = "oracle"

        async def retrieve(self, query, pool):
            q = next(x for x in qs if x.text == query)
            return Retrieval(tuple(q.relevant), 1.0 if q.relevant else 0.0)

    class Null:
        name = "null"

        async def retrieve(self, query, pool):
            return Retrieval((), 0.0)

    o = run(evaluate(Oracle(), qs, 5, 50, 0.5, 200, 0.95, 0))["summary"]["all"]
    n = run(evaluate(Null(), qs, 5, 50, 0.5, 200, 0.95, 0))["summary"]["all"]
    assert o["recall@k"]["mean"] == 1.0 and o["mrr"]["mean"] == 1.0
    assert n["recall@k"]["mean"] == 0.0
    assert o["abstention_accuracy"]["mean"] == 1.0
    assert o["update_accuracy"]["mean"] == 1.0 and n["update_accuracy"]["mean"] == 0.0


# --- plain files baseline ---------------------------------------------------


def _digest(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))}


def test_plain_files_finds_exact_terms_and_does_not_write():
    before = _digest(FIX_C)
    sys_ = PlainFilesSystem(FIX_C)
    r = run(sys_.retrieve("Bellwether 40 machine", 10))
    assert r.ids[0] == "honey-extractor-model" and r.top_score > 0.9
    assert _digest(FIX_C) == before


def test_plain_files_returns_nothing_for_unrelated_query():
    r = run(PlainFilesSystem(FIX_C).retrieve("sourdough starter recipe", 10))
    assert r.ids == () and r.top_score == 0.0


def test_plain_files_cannot_tell_current_from_superseded():
    r = run(PlainFilesSystem(FIX_C).retrieve("hive inspections", 10))
    assert {"hive-inspection-schedule", "hive-inspection-schedule-old"} <= set(r.ids[:2])


def test_plain_files_missing_tree_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PlainFilesSystem(tmp_path / "nope")


# --- server systems ---------------------------------------------------------


def fake_tools(lex=None, dense=None, hybrid=None):
    async def call(tool, args):
        if tool == "search_nodes":
            return lex
        if tool == "semantic_recall":
            return dense
        if tool == "hybrid_recall":
            return hybrid
        raise AssertionError(tool)

    return call


LEX = {"results": [{"name": "a", "confidence": 0.8}, {"name": "b", "confidence": 0.5}]}
DEN = json.dumps({"results": [{"name": "b", "score": 0.71}, {"name": "a", "score": 0.6}]})
HYB = {"mode": "hybrid", "results": [{"name": "b", "rrf_score": 0.03}, {"name": "a", "rrf_score": 0.02}]}


def test_server_systems_parse_their_tool_shapes():
    call = fake_tools(LEX, DEN, HYB)
    lex = run(ServerSystem("lexical", call).retrieve("q", 10))
    assert lex.ids == ("a", "b") and lex.top_score == 0.8
    den = run(ServerSystem("dense", call).retrieve("q", 10))
    assert den.ids == ("b", "a") and den.top_score == 0.71
    fus = run(ServerSystem("fused", call).retrieve("q", 10))
    assert fus.ids == ("b", "a") and fus.top_score == 0.8   # larger component confidence


def test_server_aliases_map_entity_names_to_query_file_ids_all_modes():
    lex = {"results": [{"name": "Entity A", "confidence": 0.8}, {"name": "other", "confidence": 0.5}]}
    den = {"results": [{"name": "Entity A", "score": 0.7}]}
    hyb = {"mode": "hybrid", "results": [{"name": "Entity A", "rrf_score": 0.03}, {"name": "other", "rrf_score": 0.02}]}
    call = fake_tools(lex, den, hyb)
    al = {"Entity A": "file_a"}
    for kind in ("lexical", "dense", "fused"):
        got = run(ServerSystem(kind, call, aliases=al).retrieve("q", 10))
        assert got.ids[0] == "file_a", kind          # mapped
    assert run(ServerSystem("lexical", call, aliases=al).retrieve("q", 10)).ids[1] == "other"  # unmapped passes through
    assert run(ServerSystem("lexical", call).retrieve("q", 10)).ids[0] == "Entity A"           # no map: unchanged


def test_null_score_or_confidence_rows_are_scored_as_zero_not_a_crash():
    # semantic_recall (dense+FTS fused) returns "score": null for some rows on the real server
    den = {"results": [{"name": "a", "score": None}, {"name": "b", "score": 0.4}]}
    lex = {"results": [{"name": "a", "confidence": None}]}
    call = fake_tools(lex, den, None)
    assert run(ServerSystem("dense", call).retrieve("q", 5)).top_score == 0.4
    assert run(ServerSystem("lexical", call).retrieve("q", 5)).top_score == 0.0


def test_server_error_raises_instead_of_scoring_a_miss():
    with pytest.raises(ServerError, match="failed"):
        run(ServerSystem("lexical", fake_tools(lex={"error": "daemon down", "success": False})).retrieve("q", 5))
    with pytest.raises(ServerError, match="non-JSON"):
        run(ServerSystem("dense", fake_tools(dense="<html>")).retrieve("q", 5))


def test_degraded_fusion_raises_unless_allowed():
    deg = {"mode": "lexical-only", "degraded": "dense down", "results": [{"name": "a"}]}
    with pytest.raises(ServerError, match="degraded"):
        run(ServerSystem("fused", fake_tools(LEX, DEN, deg)).retrieve("q", 5))
    ok = run(ServerSystem("fused", fake_tools(LEX, DEN, deg), allow_degraded=True).retrieve("q", 5))
    assert ok.ids == ("a",)


def test_seed_server_writes_one_entity_per_document():
    seen = []

    async def call(tool, args):
        seen.append((tool, args["entities"][0]["name"]))
        return {"success": True}

    n = run(seed_server(call, load_corpus(FIX_C)))
    assert n == len(list(FIX_C.glob("*.md"))) == len(seen)
    assert {t for t, _ in seen} == {"create_entities"}


# --- Hydra end to end -------------------------------------------------------


def _hydra(tmp_path, *overrides):
    out = tmp_path / "out"
    return subprocess.run(
        [_hydra_python(), str(EVAL / "run_eval.py"), f"hydra.run.dir={out}", *overrides],
        capture_output=True, text=True, cwd=tmp_path, timeout=120,
    ), out


def test_hydra_run_writes_resolved_config_snapshot_and_dev_only_rows(tmp_path):
    p, out = _hydra(tmp_path, "k=3", "n_boot=100")
    assert p.returncode == 0, p.stderr
    snap = (out / ".hydra" / "config.yaml").read_text()
    assert "kind: plain_files" in snap and "k: 3" in snap and "split: dev" in snap
    res = json.loads((out / "results.json").read_text())
    assert res["split"] == "dev" and res["read_test_split"] is False
    assert all(r["id"].startswith("d-") for r in res["rows"])
    summ = json.loads((out / "summary.json").read_text())
    assert summ["config"]["k"] == 3
    assert "ci_low" in summ["summary"]["all"]["recall@k"]


def test_hydra_test_split_refused_without_confirmation(tmp_path):
    p, _ = _hydra(tmp_path, "split=test")
    assert p.returncode != 0 and "confirm_test" in (p.stderr + p.stdout)
    p2, out2 = _hydra(tmp_path, "split=test", "confirm_test=true", "n_boot=50")
    assert p2.returncode == 0, p2.stderr
    res = json.loads((out2 / "results.json").read_text())
    assert res["read_test_split"] is True and all(r["id"].startswith("t-") for r in res["rows"])


def test_tune_floor_only_sees_dev(tmp_path):
    p, _ = _hydra(tmp_path, "split=test", "confirm_test=true", "tune_floor=true")
    assert p.returncode != 0 and "tune_floor reads dev only" in (p.stderr + p.stdout)
    p2, out = _hydra(tmp_path, "tune_floor=true", "n_boot=50")
    assert p2.returncode == 0, p2.stderr
    assert "suggested_floor" in json.loads((out / "results.json").read_text())
