#!/usr/bin/env python3
"""Score retrieval systems on a query file: recall@k, MRR, stale-in-top-k and
abstention accuracy, each with a bootstrap confidence interval, per category
(paraphrase, knowledge_update, temporal, abstention) and overall.

Why it exists: "the memory server is better than plain files" was never
measured, and the only earlier eval was written by the author of the code it
scored, with no holdout. Here the plain-files baseline runs behind the same
interface as the server's lexical, dense and fused paths, the query file is
split into dev and a held-out test split that tuning code cannot read, and
every number carries an interval so a difference inside the noise is visible.

Run (Hydra; `.hydra/config.yaml` in the output dir is the resolved snapshot):
  python run_eval.py                                  # fixture corpus, plain files, dev
  python run_eval.py system=server_dense data=fixture system.seed=true   # SCRATCH server only
  MEMORY_RECALL_QUERIES=/private/queries.jsonl python run_eval.py data=private system=plain_files
  python run_eval.py data=private split=test confirm_test=true          # once, after dev work is done
  python run_eval.py tune_floor=true                  # dev only: prints a suggested floor

Interpreter: Hydra 1.3.4 is in the miniconda base python
(/opt/homebrew/Caskroom/miniconda/base/bin/python3); the project has no venv.

Query file format: see recall_eval/queries.py and README.md. The real query file
stays OUTSIDE the repo (it names private memories), as with evals/hybrid_recall.
Output (results.json holds per-query rows, i.e. private text for a private
file) goes under hydra.run.dir, default outputs/memory_recall/<timestamp>
relative to the launch directory: launch from outside the repo for private runs.

Gaps / not covered: the bundled fixtures are synthetic and tiny, so they test
the harness, not retrieval quality; no real-corpus number comes from this repo.
Server systems read whatever a running server holds: the harness checks only
that call results parse, not that the server was seeded with the query file's
corpus. 'temporal' queries are scored like paraphrase queries (no time
arithmetic is checked). Bootstrap resamples queries, so it ignores correlation
between queries that share a target memory. The abstention floor is a per-system
setting; scores are not comparable across systems, and server_fused borrows the
component confidences because hybrid_recall reports none. The plain-files
baseline has no notion of superseded memories, by design.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from recall_eval.queries import load_queries  # noqa: E402
from recall_eval.runner import evaluate, suggest_floor  # noqa: E402
from recall_eval.systems import (  # noqa: E402
    HindsightSystem, PlainFilesSystem, ServerSystem, load_corpus, open_server, seed_server,
)


def _path(p: str) -> Path:
    q = Path(str(p)).expanduser()
    return q if q.is_absolute() else HERE / q


async def run(cfg: DictConfig) -> dict:
    split = cfg.split
    if cfg.tune_floor and split != "dev":
        raise SystemExit("tune_floor reads dev only: set split=dev")
    queries = load_queries(_path(cfg.data.queries), split, confirm_test=bool(cfg.confirm_test))
    floor = cfg.system.confidence_floor
    corpus_root = _path(cfg.data.corpus_root)

    async def go(system):
        return await evaluate(
            system, queries, int(cfg.k), int(cfg.pool), floor,
            int(cfg.n_boot), float(cfg.ci), int(cfg.seed),
        )

    if cfg.system.kind == "plain_files":
        result = await go(PlainFilesSystem(corpus_root))
    elif cfg.system.kind == "memory_md":
        result = await go(PlainFilesSystem(corpus_root, indexed_only=True))
    elif cfg.system.kind == "hindsight":
        aliases = json.loads(_path(cfg.data.aliases).read_text()) if cfg.data.get("aliases") else None
        result = await go(
            HindsightSystem(
                str(cfg.system.url),
                str(cfg.system.bank),
                timeout_s=float(cfg.system.get("timeout_s", 10.0)),
                aliases=aliases,
            )
        )
    elif cfg.system.kind == "server":
        async with open_server(cfg.system.url) as call:
            if cfg.system.seed:
                await seed_server(call, load_corpus(corpus_root))
            aliases = json.loads(_path(cfg.data.aliases).read_text()) if cfg.data.get("aliases") else None
            result = await go(ServerSystem(cfg.system.mode, call, bool(cfg.system.allow_degraded), aliases))
    else:
        raise SystemExit(f"unknown system.kind {cfg.system.kind!r}")

    result["split"] = split
    result["read_test_split"] = split == "test"
    if cfg.tune_floor:
        result["suggested_floor"] = suggest_floor(result)
    result.pop("dev_floor_candidates")
    return result


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    result = asyncio.run(run(cfg))
    out = Path(HydraConfig.get().runtime.output_dir)
    traces = result.pop("traces", [])
    (out / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    if traces:
        (out / "traces.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False, separators=(",", ":")) + "\n" for t in traces)
        )
    summary = {k: v for k, v in result.items() if k != "rows"}
    summary["config"] = OmegaConf.to_container(cfg, resolve=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lat = result.get("latency_ms", {})
    print(
        f"system={result['system']} split={result['split']} n={result['n_queries']} "
        f"lat_p50={lat.get('p50')}ms lat_p95={lat.get('p95')}ms -> {out}"
    )
    for scope, ms in result["summary"].items():
        parts = [f"{m}={v['mean']:.3f}[{v['ci_low']:.3f},{v['ci_high']:.3f}]n={v['n']}" for m, v in ms.items()]
        print(f"  {scope:17} " + "  ".join(parts))
    if "suggested_floor" in result:
        print(f"  suggested_floor (dev): {result['suggested_floor']}")


if __name__ == "__main__":
    main()
