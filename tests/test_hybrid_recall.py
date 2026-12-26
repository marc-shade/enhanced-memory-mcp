"""hybrid_recall: RRF arithmetic and the honesty contract.

The fusion tests pin exact scores (1/(60+rank)), so an off-by-one in rank, a
wrong k, a max/sum mixup or a score-weighted variant all fail. The mode tests
pin that "hybrid" is never reported unless BOTH paths answered.

Gaps / not covered: nothing here talks to Qdrant, ollama or the daemon; the
real-data comparison lives in evals/hybrid_recall/run_eval.py.
"""

import asyncio
import json

import pytest

from hybrid_recall_tools import (
    hybrid_search,
    make_dense_path,
    make_lexical_path,
    rrf_fuse,
)


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_rrf_exact_scores_k60():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)


def test_rrf_order_agreement_beats_single_top():
    # "b" is 2nd in both lists, "a"/"x" are 1st in only one: b must win.
    order = [k for k, _ in rrf_fuse([["a", "b"], ["x", "b"]])]
    assert order[0] == "b"


def test_rrf_default_k_is_60():
    assert rrf_fuse([["a"]])[0][1] == pytest.approx(1 / 61)


def test_rrf_k_parameter_changes_scores():
    assert rrf_fuse([["a"]], k=10)[0][1] == pytest.approx(1 / 11)


def test_rrf_duplicate_in_one_ranking_counts_once_at_best_rank():
    fused = dict(rrf_fuse([["a", "a", "b"]]))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)  # rank 2, not 3


def test_rrf_tie_break_deterministic_by_first_ranking():
    # symmetric swap: scores tie, the first ranking's leader goes first
    assert [k for k, _ in rrf_fuse([["a", "b"], ["b", "a"]])] == ["a", "b"]


def test_rrf_empty():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def _path(names, err=None, etype="t"):
    async def p(q, n):
        return list(names), err, {x: {"entity_type": etype} for x in names}

    return p


def test_hybrid_mode_only_when_both_answer():
    out = run(hybrid_search("q", 5, _path(["a", "b"]), _path(["b", "c"])))
    assert out["mode"] == "hybrid"
    assert "degraded" not in out
    assert out["results"][0]["name"] == "b"
    assert out["results"][0]["lexical_rank"] == 2
    assert out["results"][0]["dense_rank"] == 1


def test_dense_down_reports_lexical_only_never_hybrid():
    out = run(hybrid_search("q", 5, _path(["a", "b"]), _path([], err="conn refused")))
    assert out["mode"] == "lexical-only"
    assert "conn refused" in out["degraded"]
    assert [r["name"] for r in out["results"]] == ["a", "b"]
    assert all(r["dense_rank"] is None for r in out["results"])


def test_lexical_down_reports_dense_only():
    out = run(hybrid_search("q", 5, _path([], err="db locked"), _path(["x"])))
    assert out["mode"] == "dense-only"
    assert "db locked" in out["degraded"]


def test_both_down_is_an_error_not_an_empty_hybrid():
    out = run(hybrid_search("q", 5, _path([], err="l"), _path([], err="d")))
    assert "error" in out
    assert out.get("mode") is None
    assert out["results"] == []


def test_limit_truncates_fused_list():
    out = run(hybrid_search("q", 2, _path(["a", "b", "c"]), _path(["d", "e"])))
    assert out["count"] == 2


def test_dense_adapter_maps_error_json_to_failure():
    async def fn(q, n, v, s):
        return json.dumps({"query": q, "error": "ConnectError: x", "results": []})

    names, err, _ = run(make_dense_path(fn)("q", 5))
    assert names == [] and "ConnectError" in err


def test_dense_adapter_maps_exception_to_failure():
    async def fn(q, n, v, s):
        raise RuntimeError("boom")

    names, err, _ = run(make_dense_path(fn)("q", 5))
    assert names == [] and "boom" in err


def test_dense_adapter_parses_results():
    async def fn(q, n, v, s):
        return json.dumps(
            {"results": [{"name": "a", "entity_type": "t", "score": 0.9}]}
        )

    names, err, detail = run(make_dense_path(fn)("q", 5))
    assert names == ["a"] and err is None and detail["a"]["entity_type"] == "t"


def test_lexical_adapter_failure_and_success():
    async def bad(q, n, v, s):
        return {"success": False, "error": "no fts"}

    async def good(q, n, v, s):
        return {"success": True, "results": [{"name": "a", "entityType": "t"}]}

    assert run(make_lexical_path(bad)("q", 5))[1] == "no fts"
    names, err, _ = run(make_lexical_path(good)("q", 5))
    assert names == ["a"] and err is None


def test_lexical_empty_but_ok_still_hybrid():
    # zero lexical hits is an answer, not a failure
    out = run(hybrid_search("q", 5, _path([]), _path(["x"])))
    assert out["mode"] == "hybrid"
    assert out["results"][0]["name"] == "x"
