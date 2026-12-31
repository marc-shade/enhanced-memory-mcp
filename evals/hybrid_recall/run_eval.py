"""Measure lexical vs dense vs RRF-fused retrieval on the labeled query set.

Read-only against live data:
  - lexical = MemoryDatabase.search_nodes on a COPY of memory.db (search_nodes
    bumps access counters, so it never touches the live file);
  - dense   = semantic_recall_json (Qdrant reads only) with the same copy for
    the suppression set; query embeddings come from MEMORY_OLLAMA_URL;
  - fused   = hybrid_recall_tools.hybrid_search over the two memoised outputs.

Usage:
  ENHANCED_MEMORY_DB_PATH=<copy> MEMORY_OLLAMA_URL=<ollama> \
    HYBRID_EVAL_QUERIES=<private queries.py> python run_eval.py --out <private dir>

Metrics: recall@5 (target in top 5) and MRR (1/rank within the 50-deep pool,
0 if absent), per query kind and overall.

Gaps / not covered: one query set (68 queries, 68 distinct targets) written by
the same author who wrote the fusion; no confidence intervals; lexical is the
production search_nodes behaviour as-is (implicit-AND FTS over every token),
not a tuned bm25.
"""

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import importlib.util  # noqa: E402


def load_queries():
    """The query set holds private memory titles, so it lives outside the repo.
    HYBRID_EVAL_QUERIES points at a python file defining Q = [(kind, query, target)]."""
    path = os.environ.get("HYBRID_EVAL_QUERIES")
    if not path or not Path(path).is_file():
        sys.exit("set HYBRID_EVAL_QUERIES to the private queries.py (kept outside the repo)")
    spec = importlib.util.spec_from_file_location("hybrid_eval_queries", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Q


Q = load_queries()

POOL = 50
K_CUT = 5


def metrics(ranked: list[str], target: str) -> tuple[int, float, int | None]:
    r = ranked.index(target) + 1 if target in ranked else None
    return (1 if r and r <= K_CUT else 0), (1.0 / r if r else 0.0), r


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="private directory; gets results.json (per query) and summary.json")
    args = ap.parse_args()
    db = os.environ.get("ENHANCED_MEMORY_DB_PATH")
    if not db or not Path(db).exists():
        sys.exit("set ENHANCED_MEMORY_DB_PATH to a COPY of memory.db")
    if "enhanced_memories" in db:
        sys.exit("refusing to run against the live memory directory")

    from hybrid_recall_tools import hybrid_search, make_dense_path, make_lexical_path
    from memory_db_service import MemoryDatabase
    from semantic_vector_tools import semantic_recall_json

    mdb = MemoryDatabase(Path(db))

    async def search_nodes(q, n, v, s):
        return mdb.search_nodes(q, n, v, s, record_telemetry=False)

    async def dense_json(q, n, v, s):
        return await semantic_recall_json(Path(db), q, n, v, s, record_telemetry=False)

    lex = make_lexical_path(search_nodes)
    den = make_dense_path(dense_json)
    memo: dict[tuple[str, str], tuple] = {}

    def memoised(tag, fn):
        async def f(q, n):
            if (tag, q) not in memo:
                memo[(tag, q)] = await fn(q, n)
            return memo[(tag, q)]

        return f

    lex_m, den_m = memoised("lex", lex), memoised("den", den)

    rows = []
    for kind, q, target in Q:
        lnames, lerr, _ = await lex_m(q, POOL)
        dnames, derr, _ = await den_m(q, POOL)
        fused = await hybrid_search(q, POOL, lex_m, den_m, pool=POOL)
        fnames = [r["name"] for r in fused.get("results", [])]
        row = {
            "kind": kind,
            "query": q,
            "target": target,
            "lex_err": lerr,
            "dense_err": derr,
            "fused_mode": fused.get("mode"),
            "lex_n": len(lnames),
            "dense_n": len(dnames),
        }
        for tag, names in (("lexical", lnames), ("dense", dnames), ("fused", fnames)):
            h, rr, r = metrics(names, target)
            row[tag] = {"hit5": h, "rr": rr, "rank": r}
        rows.append(row)

    agg: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for scope in (r["kind"], "all"):
            for tag in ("lexical", "dense", "fused"):
                agg[scope][tag].append((r[tag]["hit5"], r[tag]["rr"]))
    summary = {}
    for scope, d in agg.items():
        summary[scope] = {
            tag: {
                "n": len(v),
                "recall@5": round(sum(h for h, _ in v) / len(v), 4),
                "mrr": round(sum(m for _, m in v) / len(v), 4),
            }
            for tag, v in d.items()
        }
    out = {
        "pool": POOL,
        "k_rrf": 60,
        "modes": sorted({r["fused_mode"] or "none" for r in rows}),
        "summary": summary,
        "rows": rows,
    }
    outdir = Path(args.out)
    outdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (outdir / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    agg_only = {k: out[k] for k in ("pool", "k_rrf", "modes", "summary")}
    (outdir / "summary.json").write_text(json.dumps(agg_only, indent=1))
    print(
        f"{'scope':6} {'n':>3} | "
        + " | ".join(f"{t:>8} R@5   MRR" for t in ("lexical", "dense", "fused"))
    )
    for scope in ("a", "b", "c", "all"):
        s = summary[scope]
        print(
            f"{scope:6} {s['lexical']['n']:>3} | "
            + " | ".join(
                f"{s[t]['recall@5']:>12.3f} {s[t]['mrr']:.3f}"
                for t in ("lexical", "dense", "fused")
            )
        )
    print(
        "fused modes:",
        out["modes"],
        "| errors:",
        sum(1 for r in rows if r["lex_err"] or r["dense_err"]),
    )


if __name__ == "__main__":
    asyncio.run(main())
