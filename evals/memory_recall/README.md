# memory_recall eval

Scores retrieval systems on a query file. Systems: `plain_files` (read-only
term matching over a markdown tree), `server_lexical` (search_nodes),
`server_dense` (semantic_recall), `server_fused` (hybrid_recall).

Metrics, each with a 95% percentile-bootstrap interval, per category and overall:
recall@k, MRR, stale-in-top-k rate, update accuracy, abstention accuracy,
answerable-confident rate (definitions: `recall_eval/metrics.py`).

## Private query file (kept outside the repo)

JSON Lines, UTF-8. One object per line; `#` comment lines allowed.

    {"id": "q001", "category": "paraphrase", "split": "dev",
     "query": "text sent to every system", "relevant": ["memory-id"], "stale": []}

- category: paraphrase | knowledge_update | temporal | abstention
- split: dev | test. Tune only on dev. The loader drops the other split's rows
  at read time; test needs `confirm_test=true`.
- relevant: ids that answer the query (empty for abstention).
- stale: superseded memories (required for knowledge_update): the current one
  must rank above them and they must not be in the top k.
- id = markdown file stem for plain files = entity name on the server.

Run: `MEMORY_RECALL_QUERIES=/path/outside/repo/queries.jsonl python run_eval.py data=private`.
Server systems need a server holding the same corpus; seed a SCRATCH instance
with `system.seed=true` (it writes entities), never the live store.

Interpreter: miniconda base python (Hydra 1.3.4); no installs.
Tests: `tests/test_memory_recall_eval.py`.
