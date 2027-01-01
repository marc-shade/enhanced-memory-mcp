# enhanced-memory lifecycle jobs (per node, launchd)

Memory FILES are the source of truth; each node's DB is a derived index. Three
launchd jobs keep it that way with no always-on scheduler and no dependency on
another host. All are ProcessType Standard and bind no ports. State dir:
`~/.local/state/enhanced-memory/` (override `EM_STATE_DIR`).

| Job (label) | Runs | What it does | Last result |
|---|---|---|---|
| `com.phoenix.em-reconcile` | on change in the memory tree (WatchPaths: root + each subfolder) and every 60 s | `ops/reconcile_file_memories.py --apply`: add/update changed file memories through the server's `create_entities`, retire entities whose file is gone (archived, never deleted; audit in `reconcile_audit.jsonl`). Refuses above the retire threshold without `--force` | `reconcile_last.json`, `reconcile.err.log` |
| `com.phoenix.em-lifecycle` | nightly 03:15 local (runs at wake if the laptop slept) | `ops/lifecycle_run.py`: pattern extraction, causal discovery, curation, outcome reconciliation, graph enrichment, forgetting, stats. Lock prevents overlap; per-step timeout; steps that ran but produced nothing are reported `empty`, not `ok` | `lifecycle_last.json`, `lifecycle_history.json` (per-step empty/never_produced) |
| `com.phoenix.em-canary` | every 30 min | `ops/canary_job.py -- --live`: writes the canary entity through the front door and checks it is findable | `canary_last.json`; `canary_last_failure.json` is kept after the last failure |

Check: `jq '.counts, .produced_nothing, .failed' ~/.local/state/enhanced-memory/lifecycle_last.json`.
Preview reconcile without writing: `.venv/bin/python ops/reconcile_file_memories.py` (dry run is the default).
Preview lifecycle: `.venv/bin/python ops/lifecycle_run.py --dry-run`.

Install (renders paths, `plutil -lint`, loads; idempotent; refuses without a flag):
`ops/launchd/install.sh --install`. Render and lint only, loading nothing:
`ops/launchd/install.sh --render-only <dir>`.

Watching other nodes: `EM_CANARY_PEERS="fedora ai-lab" ops/launchd/install.sh --install`
makes this node's canary also read each peer's `canary_last.json` over ssh
(`canary_job.py --peer HOST`). A peer that is red, stale (over 90 min), missing
or unreadable turns this canary red with exit 31 and names the peer in `error`,
which the session-start health line prints. A peer that cannot be reached is
recorded as `unreachable` and is not a failure; one that connects and then does
not answer is `timeout`, which is. Only the peer's own health counts
(`local_exit_code` in its record), so two nodes that watch each other cannot
hold each other red. Set it on the node people work from; a peer needs nothing
installed beyond its own canary.

Linux (`ops/systemd/install.sh`): when `EM_DB` is not the default store, also
set `EM_QDRANT_COLLECTION` to the vector collection that belongs to that store
(ai-lab: `EM_DB=/data/agentic-system/databases/enhanced_memory/memory.db
EM_QDRANT_COLLECTION=enhanced_memory__embeddinggemma`). Without it the nightly
`lesson_dedup` and `forgetting` steps refuse to run, which is what stops a unit
rendered for a copy of the store from deleting live vectors.

Optional check of what the local model writes (off by default): with
`EM_SYNTHESIS_GUARD=1` in the environment of the lifecycle job, the step
`living_page_refresh` checks the values and plain negations of each sentence that
the model writes. It does not check the meaning. The first line of the observation
that the sentence was written from takes the place of a refused one. When an entity
has later observations, the line shows its date and the newest observation. Each
refused sentence is in `lifecycle_last.json` with the reason (`llm_bullets_rejected`).
The rules and their limits: `synthesis_verifier.py`.

Stop: `ops/launchd/install.sh --uninstall`, or one job:
`launchctl bootout gui/$(id -u)/com.phoenix.em-reconcile`.

Undo a retire: each line of `reconcile_audit.jsonl` carries the prior tier and
the reversing UPDATE (`reversal` and `reversal_args`).

Entities another node shared through the replica pull (a `replica_pull_origin_v2`
row) are never retired and do not count toward the retire threshold; reconcile
lists them under `pulled_kept`. Retires made before that rule are undone with
`ops/restore_pulled_retires.py` (dry run by default; `--apply --expect N --backup
PATH --check-pull-dir <hub memory_replica folder>`; `--undo RUN --expect N` replays
one run's reversals; ids and counts only in its output).

Gaps / not covered: none of this has been installed or run live by its author.
