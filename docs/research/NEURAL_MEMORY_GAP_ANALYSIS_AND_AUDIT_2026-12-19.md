# Enhanced-Memory Audit, 12-Paper Gap Analysis, and Neural Integration Architecture

**Date:** 2026-12-19  
**Scope:** Live audit of `enhanced-memory-mcp` (shared by Claude Code, Codex, and Antigravity via `http://127.0.0.1:9106/mcp`), full-text synthesis of all 12 papers in [`docs/research/papers/`](./papers/INDEX.md), gap analysis, and concrete integration architecture for a neural network component working alongside the existing memory stack.

---

## Executive Conclusion

1. **The live memory spine is healthy at the storage/index layer, but automatic per-prompt recall has suffered a silent 30-day blackout covering 66.2% of curated memories, masked by a dead canary gate (VERIFIED).** Every curated `auto_memory/*` entity created after `2026-07-02` (`355 / 536`) has no row in `entity_visibility`. After `system_router_userprompt.py` added `EXISTS (SELECT 1 FROM entity_visibility ...)` on `2026-11-19`, zero untagged entities have been injected into prompts (`without_vis=0` daily since `2026-11-19T14:09:59Z`). Meanwhile `ops/memory_canary.py` still passes (`exit 0`) because its copied `HOOK_GATE_SQL` omits both `entity_visibility` and `entity_origin`.
2. **Do not replace SQLite + FTS5 + Qdrant with FWEM (`2612.27029`) or parametric LoRA (`2608.15008` M9) (VERIFIED from paper benchmarks).** FWEM requires white-box `inputs_embeds` and per-step hidden-state hooks (impossible on hosted Claude Code, Codex, and Antigravity), costs ~521 B200 GPU-hours + 14.4M host LoRA weights per backbone, runs a 14,336-token prefill plus 10,240-token full-attention FWP on every 4K write, hits 58.2% top-5% neuron collision across 126 writes, and collapses to the sliding-window floor on verbatim lookup (RULER 512K: `1.7%` vs `73.7%` full context; QuALITY: `39.9%` vs `40.9%` no-document). Parametric LoRA (`M9`) collapses on factual recall (`LoCoMo EM < 0.025`, `LME-S SubEM <= 0.10`), conflict resolution (`0.16`), and MoE backbones (`Gemma-4`).
3. **The highest-leverage neural integration that works with BOTH closed frontier CLIs and local open-weights models is a compact, online-learning `OWM + CDP` Neural Memory Controller (`1810.01256` + `2608.15008` + `2612.27029`) sitting on top of our existing 768-d `embeddinggemma` vectors (~1.5M-3M params, <15 MB, <2 ms CPU inference), paired with an RLM-style `depth=1` batch-subcall distiller (`2512.24601`) and sleep-time `SDFT` (`2601.19897`) for local `>=7B-14B` models (UNVERIFIED design, grounded in verified paper results).** Fixing the four live P0/P1 defects (visibility blackout, Qdrant pre-filter starvation, zero `cited` feedback signal, and dead nightly steps) is a mandatory prerequisite before deploying any neural layer.

---

## 1. Live System Audit of `enhanced-memory-mcp` (Measured 2026-12-19)

All figures in this section are **VERIFIED** directly from read-only SQLite queries against `~/.claude/enhanced_memories/memory.db`, live launchd state JSONs under `~/.local/state/enhanced-memory/`, `~/.local/state/recall-gate/ledger.jsonl`, `~/.local/state/decider/recall_shadow.jsonl`, hook/server source files, and `.venv/bin/pytest`.

### 1.1 Shared Multi-Client Topology (VERIFIED)

| Client | Config Path | Transport / Target |
|---|---|---|
| Claude Code | `~/.claude.json` | Streamable HTTP `http://127.0.0.1:9106/mcp` |
| Codex | `~/.codex/config.toml` | Streamable HTTP `http://127.0.0.1:9106/mcp` |
| Antigravity (`agy`) | `~/.gemini/config/plugins/phoenix-harness/mcp_config.json` | Streamable HTTP `http://127.0.0.1:9106/mcp` |
| Backing Daemon | `~/Library/LaunchAgents/com.phoenix.mcp-enhanced-memory.plist` | `~/agentic-system/mcp-servers/enhanced-memory-mcp/server.py` (port `9106`) |

### 1.2 Live Store & Operational Health Snapshot (VERIFIED)

| Surface | Measured State (2026-12-19) | Verdict |
|---|---|---|
| SQLite store (`memory.db`) | `242.52 MB`, `91` tables (`21` zero-row tables), `15,152` total entities (`8,958` archive, `3,978` reference, `1,591` quarantine, `239` core, `216` episodic, `99` semantic, `69` long_term, `2` working), `91,197` observations, `6,064` relations (`1,035` added in last 30d), `223,812` `action_outcomes` (`5,446` in last 7d). | Storage & action logging active; high archive/lesson ratio. |
| Live indexed corpus | `4,090` live entities (non-archive, non-quarantine, `archived_at IS NULL`, not superseded). **`4,090 / 4,090` (100.0%)** vector-indexed in Qdrant (`enhanced_memory__embeddinggemma`, 768-d local Ollama). Composition: `2,520` `reasoning_lesson/*` (61.6%), `536` curated `auto_memory/*` (13.1%), `348` `session_episode/*` (8.5%), `686` other (16.8%). | Vector coverage fixed since Nov 12; corpus heavily diluted by hook-excluded lessons. |
| File reconcile (`em-reconcile`, 60s) | `reconcile_last.json` (`22:24:16Z`): `exit_code=0`, `537` promotable files, `536` curated live entities, `533` unchanged, `0` add/update/retire failures. Residual debt: `4` `stale_archived` files and `10` `unmatched` legacy entities (`arc-agi3-index`, `macpro51`, etc.). | Steady; minor stale/unmatched cleanup remains. |
| Fleet canary (`em-canary`, 30m) | `canary_last.json` (`22:11:34Z`): `exit_code=0` across local (7/7 stages) + `fedora` (8m old) + `ai-lab` (13m old) + `mac-studio` (7m old). Last transient alert: `canary_last_failure.json` at `20:41:23Z` (`ai-lab` `hook_embed` timeout, exit 31). | Transport & peers up, **but `hook_query` is a dead gate (see Finding #1)**. |
| Nightly lifecycle (`em-lifecycle`, 39 runs since Nov 12) | `lifecycle_history.json`: **Working:** `graph_enrichment` (`35/39` ok; 27 relations in 208.8s on `ai-lab` `gemma4:e4b-it-q8_0`, backlog down to 23), `lesson_dedup` (`31/40` ok at 0.85 sim), `outcome_reconciliation` (`31/39` ok; 37 failure rows last night), `forgetting` (`19/39` ok; 8 archived & evicted). **Dead/Starved:** `causal_discovery` (`0/39` ok), `memory_curation` (`0/39` ok), `pattern_extraction` (`12/39` ok, last produced `2026-12-02`). | Half of consolidation runs nightly and produces zero state change. |
| Shadow neural decider (`recall_shadow.py`) | `~/.local/state/decider/recall_shadow.jsonl`: `4,725` real prompts scored asynchronously by local `autotrust-jev:9b-mxfp8` (`127.0.0.1:11434`). Last 500: median `187 ms`, p95 `2,047 ms`. Last 1,000: `700` ok, `10` busy_skip, `290` error/other. | Real neural scorer already running in shadow, but inherits the visibility blackout and never affects live recall. |
| Recall eval baseline (prior verified runs) | `evals/memory_recall` (69-query dev split; 70-query test split still sealed): plain files `0.597-0.614` R@5 / `0.373` MRR; fused `semantic_recall` `0.912-0.930` R@5 / `0.836-0.837` MRR; stale-in-top-5 `0.583`, update accuracy `0.455`. | Strong explicit MCP search ranking; stale/update supply limited (6 `superseded_by` files). |
| Unit tests (`pytest tests/`) | `.venv/bin/pytest tests/ -q` (run inside sandbox): `505 passed, 1 skipped, 31 failed, 2 errors` in 142s. Failure inspection confirmed the 31+2 failures are sandbox `Operation not permitted` on Unix sockets (`memory_client`) and `Direct IP access is not allowed` / HTTP 400 on `127.0.0.1` test fixtures. | Core in-process logic green; socket/loopback test subset unverified outside sandbox in this pass. |

### 1.3 Verified Live Defects & Structural Bottlenecks

#### Defect 1 (P0 - CRITICAL): 30-Day Per-Prompt Recall Blackout on All Post-July-2 Memories + Dead Canary Gate
- **Root cause (VERIFIED):** `memory_db_service.py` defines `entity_visibility` (`private` / `cluster` / `public`, where untagged rows default to `private`). Neither `ops/reconcile_file_memories.py` (`0` references), `hooks/memory_promotion.py` (`0` references), nor `create_entities()` inserts `entity_visibility` rows. The highest `entity_id` in `entity_visibility` is `10021` (curated rows stop at `created_at = 2026-07-02 10:12:38`), while `entities` has reached `id = 15409`.
- **Trigger (VERIFIED):** On `2026-11-19`, `hooks/system_router_userprompt.py` (lines 246-247) and `harness/decider/recall_shadow.py --local-typed` added:
  `AND EXISTS (SELECT 1 FROM entity_visibility v WHERE v.entity_id = e.id AND v.visibility IN ('cluster','public'))`.
- **Measured impact (VERIFIED):**
  - Only **`181 / 536` (33.8%)** curated `auto_memory/*` entities and **`680 / 4,090` (16.6%)** total Qdrant points survive the hook's SQL gate. All **`355` curated memories created since `2026-07-02`** (66.2%) are silently barred from automatic per-prompt injection.
  - In `~/.local/state/recall-gate/ledger.jsonl` (`1,567` rows, `2026-11-17` to `2026-12-19`), the last injection of an entity without `entity_visibility` was `2026-11-19T14:09:59.665Z`. Across every single active day since (`2026-11-20` through `2026-12-19`), **`without_vis = 0`**. Distinct memories ever injected caps at `182`, dominated by June/July 2026 files (`project_autoharness_dead_loops_2026_06_28` 48x, `reference-local-model-audit-2026-07-01` 29x, `project-autonomy-ladder-2026-06-22` 28x).
  - Observed live on the operator's own prompt today (`2026-12-19T17:23:32` in `recall_shadow.jsonl`): asking to audit `enhanced-memory` surfaced only June/July 2026 entities (`id=224, 10020, 9668, 1211, 9697`) and missed the November 12 gap analysis and November 13 Omnigraph eval completely.
- **Why the canary missed it (VERIFIED Dead Gate):** `canary:memory-pipeline-probe` (`id=14131`, created `2026-11-12`) has **`entity_visibility = None`**, yet `ops/memory_canary.py` reports `hook_query: ok (sim 0.632)` every 30 minutes because its copied `HOOK_GATE_SQL` (lines 97-105) lacks BOTH `entity_visibility` and `entity_origin`.

#### Defect 2 (P0/P1): Qdrant Pre-Filter Starvation (`limit=3` Over 83.4% Ineligible Points) and Low Precision of the Static 0.50 Cosine Floor
- **Starvation (VERIFIED):** `system_router_userprompt.py` queries Qdrant for `"limit": 3` at `score_threshold: 0.50` (dense-only, no BM25/RRF) *before* SQL filtering. Currently **83.4%** (`3,410 / 4,090`) of Qdrant points fail the hook's SQL filter; even after fixing `entity_visibility`, **70.1%** (`2,520` `reasoning_lesson/*` + `348` `session_episode/*`) remain ineligible. Whenever three excluded lessons or episodes outrank a curated memory in cosine similarity, the hook returns zero results.
- **Low precision of static cosine floor (VERIFIED):** Across the last `1,000` prompts in `recall_shadow.jsonl` (`1,835` scored candidates), the local neural decider (`autotrust-jev:9b-mxfp8`) rated the `302` incumbent cosine injections (`cosine >= 0.50`, top-3) at a mean `p_useful = 0.460`: **only `32.5%` (`98 / 302`) scored `p_useful >= 0.5`**, and **`16.2%` (`49 / 302`) scored `< 0.3`** (noise). Meanwhile `26 / 1,533` (`1.7%`) non-incumbent candidates (ranks 4-10 or `< 0.50`) scored `p_useful >= 0.7`.

#### Defect 3 (P1): Open Feedback Loop (`cited = 0` on 100% of Rows) and 96.4% Canary Pollution in `retrieval_log`
- **Zero utility feedback (VERIFIED):** Across all `176,446` rows in `retrieval_log` (`2026-06-21` to `2026-12-19`), **`cited = 0` on all `176,446` rows (0.00%)**. Neither `search_nodes`, `semantic_recall`, nor `recall_gate` closes the loop on whether a retrieved memory was actually used or helpful.
- **Canary pollution & low explicit MCP use (VERIFIED):** In the last 30 days (`121,770` rows), **`117,358` rows (96.4%)** are the 30-minute canary query (`"Who recalibrates the copper kettle in the lighthouse annex, and how often?"`). Real explicit MCP calls totaled only **`87` calls (`23` distinct queries)** in 30 days, and **`3` distinct queries (`22` rows)** in the last 7 days.
- **Dormant corpus utilization (VERIFIED):** `90.9%` of live entities (`3,719 / 4,090`) and `97.1%` of all entities (`14,714 / 15,152`) have `access_count == 0`.

#### Defect 4 (P1): Half of Nightly Consolidation Is Starved (39 Straight Empty Runs)
- **VERIFIED in `lifecycle_history.json` & SQLite:**
  - `causal_discovery`: `0 / 39` ok runs (`causal_links` last written `2026-07-18`).
  - `memory_curation`: `0 / 39` ok runs (`working_memory` has `0` rows).
  - `pattern_extraction`: `12 / 39` ok runs, last produced `2026-12-02` (`episodic_memory` last received a row `2026-11-04`, and `entities.tier='episodic'` had only `3` rows in the last 7 days).
  - By contrast, `action_outcomes` receives ~`5,446` rows/week (`3,598` `command_execution`, `1,184` `code_change` in the last 2 days), yet nothing distills those tool trajectories into compact retrievable strategies (`M7`).

#### Defect 5 (P2): Dormant "Neural" and RAG Sprawl Over Empty Stores
- **VERIFIED:**
  - `nmf.db` ("Neural Memory Fabric") is **not a neural network** (it is a multi-backend SQLite/Qdrant/Graph/Redis wrapper) and has **`0` rows in every table** (`nmf_entities=0`, `nmf_links=0`, `nmf_memory_blocks=0`, `nmf_access_log=0`). Consequently, all **7 NMF-backed RAG tool suites** registered in `server.py` (reranking, NMF hybrid, query expansion, multi-query, contextual retrieval, hierarchical RAG, agentic RAG) operate over an empty store.
  - `SurpriseBasedMemory` (`surprise_memory.py`, Titans/MIRAS-inspired): **`0` live callers** in `enhanced-memory-mcp` or `~/.claude/hooks/`.
  - `FuzzyART` (`art_core.py`, Grossberg/Carpenter prototype neural net): registered in `art_tools.py`, **`0` saved state files on disk**, **`0` automatic callers** on write or recall.
  - Frozen learning tables: `routing_outcomes` (66 rows, last `2025-12-25`), `learned_routing_bias` (15 rows, last `2025-12-25`), `activation_field_log` (36 rows, last `2025-12-29`), `memory_blocks` (2 rows, last `2026-01-03`), `activation_spreading_log` (14 rows, last `2026-04-30`), `attention_weights` (`0` rows), `working_memory` (`0` rows).

---

## 2. Synthesis of All 12 Research Papers (VERIFIED from Full-Text Reads)

| Group | Paper | Core Verified Mechanism & Numbers | Hard Prerequisite / Failure Mode | Direct Lesson for `enhanced-memory-mcp` |
|---|---|---|---|---|
| **Fast Weights & Neural Memory** | **FWEM** (`2612.27029`, Yuan et al., MIT, Dec 2026) | External 2-layer residual MLP (`52.4M` params, `200 MiB` fp32) coupled to `Qwen3.5-4B` (`d=2560, n=10240`). Evicted 4K chunks concatenated with 10,240 weight embeddings (`14,336`-tok prefill) feed a 2-layer full-attention FWP head (`289.7M` params + `14.4M` host LoRA; ~521 B200 GPU-h). Linear gate emits latent tokens $m_t$ into `inputs_embeds` (read rate jumps 17x with LM entropy). Flat `12.4 GB` VRAM to 1M tok; BABILong QA1 512K `14.0` (matches YaRN collapse from `47.0` at 256K), LongHealth `45.2` (+6.2 vs no-doc), LME-S `17.0`, LME-M `11.0`. | **White-box only** (needs `inputs_embeds`, per-step $h_t$, custom decode loop, host LoRA; non-portable across models). **58.2%** top-5% neuron collision across 126 writes; **RULER 512K `1.7%`** (sliding-window floor, no verbatim recall); **QuALITY `39.9` < `40.9` no-doc**; date/count/name drift. | Cannot attach to closed CLIs or replace SQLite/RAG. Transfer: **CLS 3-tier split**, **uncertainty-gated reads**, **per-project store partitioning**, and **empty/mismatched memory eval gates**. Only viable as an experimental local-4B episodic-gist sidecar. |
| **Fast Weights & Neural Memory** | **Fast-Weight Memories** (`FKI-147-91` / *Neural Comp.* 1992, Schmidhuber) | Two feedforward nets: slow controller $S$ outputs fast weight updates $Dw_{ab}(t)$ for $F$ via direct 1-to-1 or FROM/TO outer product $s_a s_b$, bounded via sum-and-squash. Stores temporal state in $O(N^2)$ weights vs $O(N)$ recurrent units. Solved toy flip-flop (300-800 steps) and variable binding (6,000 steps) with 0 hidden units. | No explicit decay/delta rule in `FKI-147-91`; RTRL training scales as $O(\|W_F\|\|W_S\|)$; controller blind to existing $W_F$. | Historical foundation; confirms why modern fast-weight systems need weight-conditioned writes, chunked amortized updates, and explicit interference control. |
| **Memory Harness & RLM** | **Harness the Memory** (`2608.15008`, Huang et al., NeurIPS 2026) | Evaluates **11 substrates** across **26 metrics**, 3 backbones (`Qwen3-8B`, `Qwen3-32B-AWQ`, `Gemma-4-26B-A4B-IT`), and 4 benchmarks (`LoCoMo`, `MAB`, `ALFWorld`, `BCB-Hard`). **Regime reversals:** M5 (Graph) leads QA (`0.648-0.719` LC, `0.537-0.667` LME-S) at 10-30x latency & lowest `P6` Recall@k (`0.455`), but **hurts 32B code** (`16.2%` vs NoMem `17.6%`, 8x latency). **M2 (BM25)** wins 32B code (`19.6%`) and stays `<10s` at 262K. **M7 (top-1 distilled strategies)** wins 32B ALFWorld (`32.1%` vs NoMem `22.4%`, `p=0.016`), whereas bulk-prefill M8 drops `-9.7` pts and hits `~98s` at 262K. **Attention probe:** `k=1->5` siphons attention out of live task `Context`/`Cue` into `Retrieved`, dropping ALFWorld ~7 pts. **Routing:** Per-substrate binary logistic router beats best fixed (`+0.023`, `p=0.032`) on recurring conversations; 2-3 mixed-family substrates close **54%-100%** of full oracle gap. | Multi-class winner routing fails (`-0.057`); binary router vanishes on unseen conversations (`+0.001` LOCO-CV). **M9 (LoRA)** collapses on factual recall (`EM < 0.025`), TTL (`0.22-0.25`), CR (`0.16`), and is MoE-incompatible. M4 note-rewrites erase recency (`CR P12 0.08-0.14`). Per-write LLM systems (Mem0/Zep) burn 7.6K-9.0K aux calls. | **Blueprint for `enhanced-memory-mcp`:** Run a small 3-4 substrate portfolio (BM25 + Fused Hybrid + Opt-in Graph + Top-1 Distilled Strategies), enforce **regime-adaptive `k`** (`k=1..2` for active agent loops, broad `k` for QA/code), and deploy **per-substrate binary routers** trained on Marc's recurring workspace traffic. |
| **Memory Harness & RLM** | **Recursive Language Models** (`2512.24601`, Zhang, Kraska, Khattab, MIT CSAIL, May 2026) | Loads unbounded prompt `P` (10M+ tok) as Python REPL variable `context`; root LM inspects/slices programmatically and invokes symbolic `llm_query`/`llm_batch`, returning via `FINAL_VAR`. On GPT-5: median `+26%` vs compaction, `+130%` vs CodeAct+sub-calls, `+13%` vs Claude Code; OOLONG-Pairs (`O(N^2)`) `76.0` (depth=3) vs Claude Code+offload `6.5` & Compaction `0.1`. `RLM-Qwen3-8B` (1,072 filtered trajectories, 48 H100h) lifts base Qwen3-8B by `+28.3%` median and runs `>3x` faster. LongCoT-mini + DAG orchestration hints: `38.7 -> 65.6`. | High tail-cost variance (`$1.10 ± $3.25`); `depth>=2` hurts weaker coders (`Qwen3-Coder` CodeQA `66->44`); sub-call explosion (~500 1-line calls without batching warnings); `FINAL_VAR` parsing fragility (13%-16% teacher error). | Orthogonal to persistent indexed memory: do NOT wrap routine lookups in RLM. Use a bounded **`depth=1` REPL + `llm_batch` escape hatch** for dense `O(N)`/`O(N^2)` corpus audits and offline sleep-time strategy distillation. |
| **Weight-Space & Continual Learning** | **OWM + CDP** (`1810.01256`, Zeng et al., CASIA, 2018/2021) | **Orthogonal Weights Modification:** projects gradients via recursive RLS projector $P_l$ orthogonal to all prior task input subspaces (zero replay buffer). Achieves `97.64%` on 10-task Shuffled MNIST, `~92%` on 3,755 sequential Chinese characters (`<10` samples/class) with frozen features. **CDP Module:** fixed random rotator $W^{\text{in}}$ gated by non-negative context encoder $C$ rotates identical inputs into context-specific subspaces (`90.38%` across 40 sequential CelebA attributes, plateaus in `~20` samples). Tracks spare capacity directly via $\mathrm{rank}_{\text{tot}} = \sum \mathrm{rank}(P_l)/\mathrm{rank}(\beta I)$. | $O(s_l^2)$ projector memory (tiny `0.6-9 MB` for $s \in [384,1536]$, intractable for full LLM); finite rank saturates without forgetting factor $\lambda$ or widening; requires strong frozen features (end-to-end CIFAR-10 only `52.83%`). | **Ideal core neural memory controller** inside `enhanced-memory-mcp`: sits directly on frozen `embeddinggemma` 768-d vectors, adapts in 10-20 online turns with zero replay and zero forgetting, uses CDP to separate project/repo/agent contexts, and exposes exact rank-capacity telemetry. |
| **Weight-Space & Continual Learning** | **SDFT** (`2601.19897`, Shenfeld et al., MIT & ETH, Aug 2026) | On-policy Self-Distillation Fine-Tuning: EMA teacher $\pi_\phi(\cdot \mid x, c)$ conditioned on demo $c$ teaches unconditioned student $\pi_\theta(\cdot \mid x)$ via analytic per-token Forward KL (1 rollout/prompt). Outperforms SFT on Science (`70.2%` vs `66.2%`), Tool Use (`70.6%` vs `63.2%`), Medical (`40.2%` vs `35.5%`) with **-0.1 to -1.0 pp** prior forgetting (vs SFT `-5.3` to `-12.1` pp). Post-cutoff knowledge: Strict **`89%`** (vs CPT `9%`, SFT `80%`, Oracle RAG `91%`). Preserves CoT on `Olmo-3-7B-Think` (`31.2 -> 43.7%` vs SFT `23.5%`). | **Hard `>=7B` scale floor** (fails at 3B: `-3.3` pp vs SFT); `~2.5x` FLOPs / `~4x` wall-clock vs SFT; **only full FT on H200 tested (LoRA unverified)**; requires **Text + QA demos** (`89%` vs `75%` Text-only vs `37%` Answers-only); teacher-prefix leakage requires initial-token loss masking. | Best path for **sleep-time parametric consolidation into local `>=7B-14B` models** (`ai-lab`/`mac-studio`) from curated `auto_memory/*` + synthesized QA pairs, gated by an explicit LoRA-retention benchmark before automation. |
| **Weight-Space & Continual Learning** | **Weight-Space Sampling** (`2612.27227`, Gupta et al., Dec 2026) | Isotropic scale-relative weight perturbation $\tilde{W} = W + s\,\mathrm{RMS}(W)\varepsilon$ + greedy decode matches token-space pass@16 (`+1.56` to `+3.54` pp on Qwen3-8B coding; joint WSS+temperature adds `+1.23` to `+2.34` pp). **Norm-Layer WSS (<0.01% params)** reproduces full-weight sampling (`0.000-0.047` nats median JSD) at $s_{\text{norm}} \approx 2 s_{\text{full}}$. | Pure greedy WSS loops on math (`28.6%` truncation on Qwen3-8B MathArena -> `-6.02` pp); sharp cliff above $s_{\text{norm}} \approx 0.10$; open weights required; Population Serving ES is conceptual, not run. | Proves **norm-layer gain vectors (<0.01% params, KB-sized)** are a high-leverage per-domain adapter and ES exploration surface for local models or our neural controller, always paired with $T>0$. |
| **Weight-Space & Continual Learning** | **Sparks of WSP** (Takehi et al., MIT CSAIL, Nov 2026) | Frontier LLM (`GPT-6 Astra`) reads/writes raw tensors: reads 17K-24K MLP policies/DDPMs 100%, repairs Kinetix RL (`0% -> 100%` editing 3.5% weights), compiles MinAtar Breakout (`517.4` vs PPO `25.3`) and 1.5M Go nets from zero, and removes `Qwen3.5-0.8B` thinking loops via 131K weights (`0.016%`: MATH-500 `7.9 -> 48.1%`, GSM8K `13.8 -> 67.1%`). | **Negative control (`Gemma 3 270M`):** `6.8% -> 7.0%` MATH-500. **Cannot add missing knowledge or capabilities**; weights-only audit fails `0/4` at 270M until attention probes are added. Offline & white-box only. | Never use WSP as a knowledge writer. Use strictly for **cold-starting compact `<200K` routing MLPs** and **offline attention-probe auditing** of local consolidated models for sycophancy or loop regressions. |
| **Normalization & Geometry** | **LayerNorm** (`1607.06450`), **RMSNorm** (`1910.07467`), **Pre-LN vs Post-LN** (`2002.04745`), **Unseen Bias** (`2512.08374`) | LN stabilizes batch-1 recurrent dynamics with weight re-scaling & re-centering invariance; RMSNorm drops re-centering for `7%-64%` speedup on a $\sqrt{n}$ sphere (raw unit L2-norm fails). Pre-LN removes warmup sensitivity (`40%` BERT speedup) but causes linear residual variance growth $\mathbb{E}\|x_l\|_2^2 \propto l\cdot d$. `2512.08374` proves a 5x-66x norm gap between external encoders (30-72) and Pre-Norm LLM text tokens (`0.8-1.4`) induces **representational inertia** ($\theta_{\text{ext}} \ll \theta_{\text{txt}}$), lag $\Delta\phi$, and attention SNR collapse $\le \cos(\Delta\phi)$. Fix: post-projector **LayerNorm** with $g_{\text{init}} = T/\sqrt{D}$ + **GWC** backward hook ($1/\max(\mu_g, 10^{-3})$), raising Qwen2.5-7B across all 9 benchmarks (`+0.92` avg, `+2.40` OCRBench) and Llama-3.2-3B (`+3.03` w/o GWC, `+8.02` MMLU). | Default-init LN (`g=1`) leaves norm $\sqrt{D} \approx 55\text{--}64$ (fails to fix inertia); $g_{\text{init}} \approx 0.01\text{--}0.02$ causes vanishing gradients without GWC; GWC can oscillate on smaller backbones; never normalize final routing/softmax logits (`1607.06450` §6.6). | Exact mathematical checklist for **any latent-stream neural memory projector** coupled to a local Pre-Norm LLM (target-$T$ or depth-matched $T(l)$ LN + GWC + Pre-RMSNorm internal blocks + layer-wise norm-ratio & inter-layer cosine CI probes). Text-injected MCP recall avoids this automatically by re-tokenizing through $W_e$. |

---

## 3. Gap Analysis: Current `enhanced-memory-mcp` vs. Research Frontier

| Capability Axis | Current Live State (VERIFIED) | Research Requirement (from the 12 Papers) | Gap Severity & Impact |
|---|---|---|---|
| **1. Automatic Recall Coverage & Safety Parity** | `66.2%` of curated memories (`355/536`) silently blocked by missing `entity_visibility` rows; `limit=3` Qdrant pre-filter starved by `70.1%` excluded lessons/episodes; canary SQL drifted from hook SQL. | Every safety/visibility gate must be enforced uniformly across writers, retrievers, and canaries; recall must never drop valid curated targets before ranking. | **Critical (P0)** - Current automatic recall is blind to all knowledge written since July 2, 2026. |
| **2. Regime- & Horizon-Adaptive Substrate Routing** | Single dense top-3 cosine gate in hook; single static RRF (`semantic_recall`) in MCP; 7 NMF RAG suites wired to empty `nmf.db`; `routing_outcomes`/`learned_routing_bias` frozen since Dec 2025. | Small 3-4 substrate portfolio (BM25 + Fused Hybrid + Opt-in Graph + Top-1 Distilled Strategies) routed by observable regime + per-substrate binary outcome predictor (`2608.15008` Tables 12-14); `k=1..2` on sequential action loops vs broad `k` on factual QA/code (`2608.15008` Figs. 4-5). | **High (P1)** - Static broad retrieval hurts sequential loops while single-vector hook misses exact code/symbol matches. |
| **3. Uncertainty-Gated Read Policy & Closed-Loop Feedback** | Static `0.50` cosine floor (local 9B shadow decider rates `67.5%` of current injections `< 0.5` useful); `retrieval_log.cited = 0` on `176,446 / 176,446` rows; `96.4%` of recent log rows are canary probes. | Gate reads on predicted utility/missing context (`2612.27029` Table 5 & Fig. 4; `2608.15008` §5.2); log real post-turn citation/utility outcomes to train online routing and reranking. | **High (P1)** - No online neural learner can improve without a clean utility signal. |
| **4. Online Non-Forgetting Neural Adaptation** | No active neural network learns from session history: `FuzzyART` (0 state files, 0 callers), `SurpriseBasedMemory` (0 callers), `nmf.db` (0 rows, not neural). | Compact `OWM + CDP` neural module over frozen `embeddinggemma` embeddings (`1810.01256`): replay-free continual learning in 10-20 turns, context-rotated per repo/client/regime, with measurable rank capacity $\mathrm{rank}_{\text{tot}}$. | **High (P1)** - Core missing neural component compatible with all 3 clients (Claude Code, Codex, Antigravity). |
| **5. Sleep-Time Synthesis & Consolidation** | `causal_discovery` (0/39) and `memory_curation` (0/39) produce zero output; `pattern_extraction` dead since Dec 2; `episodic_memory` stalled since Nov 4; `action_outcomes` (5,446/wk) never distilled into strategies. | Batched `depth=1` RLM-style offline distillation (`2512.24601`) producing compact `M7` procedural strategies (`2608.15008`) from real `action_outcomes` + trajectories, retrieved at `top-1..2`. | **Medium-High (P1/P2)** - Existing nightly pipeline wastes cycles on empty tables while leaving rich trajectory data unexploited. |
| **6. Local Model Parametric Consolidation & Latent Coupling** | Local models (`autotrust-jev:9b`, `gemma4:e4b`, Qwen3/3.5 on `ai-lab`/`fedora`/`mac-studio`) are static; no sleep-time SDFT, no norm-layer adapters, no FWEM sidecar. | Offline `SDFT` (`2601.19897`) on `>=7B-14B` local models using curated text + synthesized QA pairs; `<0.01%` norm-layer delta adapters (`2612.27227`); optional partitioned FWEM sidecar (`2612.27029`) obeying target-$T$ LN + GWC geometry (`2512.08374`). | **Medium (P2/P3)** - Applies strictly to local open-weights models, not closed frontier CLIs. |

---

## 4. Target Hybrid Neural-Symbolic Integration Architecture

Because `enhanced-memory-mcp` serves **closed-weight frontier CLIs** (Claude Code, Codex, Antigravity) AND **local open-weights nodes** (`mac-studio`, `mbp-max`, `fedora`, `ai-lab`), the neural integration must split cleanly into a **model-agnostic Neural Control Plane** (works everywhere today) and an **open-weights Local Parametric Tier** (runs on local GPU/unified-memory nodes only).

```mermaid
flowchart TB
    subgraph Clients["Clients (Shared MCP :9106 + Hooks)"]
        CC["Claude Code"]
        CX["Codex"]
        AG["Antigravity"]
        LM["Local Open Models (mac-studio / ai-lab / fedora)"]
    end

    subgraph Control["Layer 1: OWM+CDP Neural Memory Controller (~2M params, <2 ms CPU)"]
        EMB["Frozen embeddinggemma (768-d)"]
        CDP["CDP Context Rotator (repo + client + regime)"]
        HA["Head A: Binary Substrate & k Router"]
        HB["Head B: Utility Gate & Reranker (distilled from autotrust-jev:9b)"]
        HC["Head C: Write Surprise & Cluster Prior"]
        OWM["Recursive RLS OWM Updater + rank_tot Telemetry"]
        EMB --> CDP
        CDP --> HA
        CDP --> HB
        CDP --> HC
        OWM -. "orthogonal updates" .-> HA
        OWM -. "orthogonal updates" .-> HB
        OWM -. "orthogonal updates" .-> HC
    end

    subgraph Substrates["Existing Persistent Substrates (Source of Truth = Markdown + SQLite)"]
        S1["S1: SQLite FTS5 / BM25 (Code & Exact Symbols)"]
        S2["S2: Fused Hybrid RRF (Dense Qdrant + FTS5 + Superseded Filter)"]
        S3["S3: Opt-in 1-Hop Graph Expansion (relations: supersedes/contradicts/relates_to)"]
        S4["S4: Top-1..2 Distilled Procedural Strategies (M7)"]
    end

    subgraph Async["Layer 2 & 3: Async Sleep-Time & Local Parametric Tiers"]
        RLM["Depth-1 RLM Batch Distiller (action_outcomes -> S4 Strategies & Heavy Scans)"]
        FB["Closed-Loop Utility Extractor (updates retrieval_log.cited -> OWM)"]
        SDFT["Local Sleep-Time SDFT (>=7B-14B) + Norm-Layer WSS Adapters"]
        FWEM["Optional Partitioned FWEM Sidecar (Qwen3.5-4B + 200 MiB/project MLP, target-T LN)"]
    end

    Clients --> EMB
    HA --> S1
    HA --> S2
    HA --> S3
    HA --> S4
    S1 --> HB
    S2 --> HB
    S3 --> HB
    S4 --> HB
    HB --> Clients
    Clients --> FB
    FB --> OWM
    Substrates --> RLM
    RLM --> S4
    Substrates --> SDFT
    SDFT --> LM
    RLM -. "optional >256K raw logs" .-> FWEM
    FWEM -. "gist text / local latent" .-> LM
```

### 4.1 Phase 0: Mandatory Spine Fixes (Prerequisite Before Any Neural Work)

1. **Restore visibility for curated memories and eliminate canary drift:**
   - Update `ops/reconcile_file_memories.py` (and `hooks/memory_promotion.py`) to upsert `entity_visibility(entity_id, visibility='cluster', set_by='reconcile')` for every promotable `auto_memory/*` file unless its YAML frontmatter declares `visibility: private`.
   - One-time audited backfill of the `355` post-July-2 curated entities currently stuck at `NO_ROW` (with SQLite backup first).
   - Extract a single shared SQL predicate helper (imported by `system_router_userprompt.py`, `recall_shadow.py`, and `ops/memory_canary.py`) so `HOOK_GATE_SQL` can never drift again. Tag `canary:memory-pipeline-probe` with `visibility='cluster'` (or test both a visible probe that must pass AND a private/external probe that must be rejected, enforcing the falsifiable-gate rule).
2. **Eliminate Qdrant pre-filter starvation & canary telemetry noise:**
   - Add a boolean `hook_eligible` payload field maintained by `vector_write_indexer.py` (filtering Qdrant at query time to exclude `reasoning_lesson%` and `session_episode/%`) OR raise pre-filter `limit` from `3` to `25` while keeping SQLite as the authoritative safety gate.
   - Exclude canary queries from `retrieval_log` (or isolate under `source='canary'`) so production retrieval stats reflect real traffic.
3. **Close the `retrieval_log.cited` feedback loop:**
   - Implement a lightweight post-turn/session-end scorer (extending `recall_gate` ledger + session transcripts) that records `cited ∈ {0, 1}` and a weak utility label (referenced by name/fact, tool call matching recalled command/path, or contradiction/ignore) back into `retrieval_log`.
4. **Clean dead sprawl:**
   - Pause or fix `causal_discovery` and `memory_curation` in `ops/lifecycle_run.py` (stop logging 39 empty runs) and explicitly mark/retire the 7 empty NMF-backed tool groups so clients do not waste tool-selection budget on `nmf.db` (`0` rows).

### 4.2 Layer 1 (Core Neural Component for All Clients): `OWM + CDP` Neural Memory Controller

Lives inside `enhanced-memory-mcp/neural_controller/` (invoked both by `semantic_recall` and via a fast local loopback endpoint / in-process load for `system_router_userprompt.py`; CPU-only, `<2 ms` forward pass, `<15 MB` checkpoint on disk):

1. **Inputs (Zero extra model calls on the hot path):**
   - Query vector $F \in \mathbb{R}^{768}$ from the `embeddinggemma` call the hook/server *already* makes.
   - Context vector $c_{\text{ctx}} \in \mathbb{R}^{768}$: cached embedding of `(workspace_repo, client_id, system_router_tier, task_regime)` where `task_regime` is cheaply classified from observable signals (`code_edit`, `sequential_ops`, `factual_qa`, `planning`).
2. **CDP Subspace Rotator (`1810.01256` Eq. 3 + `1910.07467`):**
   - Fixed random projection $W^{\text{in}} \in \mathbb{R}^{768 \times 1024}$ (seeded, immutable) + OWM-trained context encoder $C = \mathrm{ReLU}(W_{\text{ctx}} c_{\text{ctx}}) \in \mathbb{R}^{1024}_{\ge 0}$ -> rotated representation $h = \mathrm{RMSNorm}(\mathrm{ReLU}((W^{\text{in}})^\top F) \odot C)$.
   - Guarantees the same query string can learn different routing and relevance weights across `agentic-system`, `DataAgentBench`, and `uOS` without aliasing.
3. **Three Lightweight Heads (No normalization on output logits per `1607.06450` §6.6):**
   - **Head A (Per-Substrate Binary Outcome Router, `2608.15008` Tables 12-14):** Four independent binary sigmoids predicting success probability for `(S1_bm25, S2_fused_hybrid, S3_graph_expanded, S4_distilled_top1)` plus a regime-capped `k` selector (`k=1..2` for `sequential_ops`/`code_edit` to prevent `2608.15008` Fig. 5 attention dilution; `k=5..8` for `factual_qa`). Selects the top 1-2 substrates whose expected gain clears latency cost.
   - **Head B (Fast Neural Utility Gate & Reranker):** Replaces the static `0.50` cosine floor in `system_router_userprompt.py`. Features: `[h; e_cand; cosine; bm25_norm; shared_terms; log_age_days; is_curated; has_supersedes_edge]`. **Bootstrapped immediately via offline distillation from the `4,725` already-logged `autotrust-jev:9b-mxfp8` shadow scores** (capturing ~9B-judge discrimination at `<2 ms` instead of `187-2,047 ms`), then continuously refined online via OWM from real `retrieval_log.cited` labels!
   - **Head C (Write-Time Surprise & Consolidation Gate):** Replaces unwired `surprise_memory.py` + `FuzzyART`. Computes novelty against the top-3 nearest neighbors + online cluster prototypes so repetitive filler lessons are rejected at write time, while novel/contradictory observations trigger immediate `supersedes`/`contradicts` candidate checks.
4. **Online Continual Update via OWM (`1810.01256` Eq. 2):**
   - Maintains recursive RLS projectors $P_l \in \mathbb{R}^{1024 \times 1024}$ (`4 MB` fp32 per layer, persisted atomically to `~/.local/state/enhanced-memory/neural_controller.npz`).
   - Updates nightly (or every $N=16$ labeled turns) with zero replay buffer and zero forgetting of earlier workspaces.
   - **Built-in Capacity Guard:** Reports $\mathrm{rank}_{\text{tot}} = \sum_l \mathrm{rank}(P_l)/\mathrm{rank}(\beta I)$ in `get_memory_status` and `canary_job.py`. Below `0.15` spare rank, enables bounded RLS forgetting factor ($\lambda = 0.995$) or snapshots and widens hidden width (`1024 -> 1536`).
   - **Safe Exploration:** Optionally perturbs only the controller's internal RMSNorm gains (`Norm-Layer WSS`, `2612.27227`) in shadow mode to explore routing policies without destabilizing foreground recall.

### 4.3 Layer 2: RLM-Style Batch Distiller & Heavy-Read Escape Hatch (`2512.24601` + `2608.15008` M7)

1. **Nightly Strategy Distillation (`S4`, replacing dead `pattern_extraction`):**
   - Runs inside `ops/lifecycle_run.py` over the last 24h of `action_outcomes` (`~780` rows/day) + failed/recovered tool sequences.
   - Uses a bounded **`depth=1` Python script + `llm_batch`** on `ai-lab` (`gemma4:e4b-it-q8_0` / `ornith-9b`) with explicit batching caps and deduplication to distill concise, reusable procedural strategies (`M7` format: trigger condition + failure trap + verified fix, `<= 120` tokens each).
   - Stored as `entity_type = 'procedural_strategy'` with `visibility='cluster'`, surfaced strictly at **`k=1..2`** during matching action loops (never bulk-prefilled like `M8`).
2. **Dense Cross-Corpus Scan Escape Hatch (MCP tool `memory_deep_scan`):**
   - For queries requiring exhaustive $O(N)$ or $O(N^2)$ comparison across hundreds of memories (e.g., auditing contradictions across all 536 files or synthesizing a 30-day workstream), exports the scoped slice to `~/work-tmp/` and runs a `depth=1` sandboxed REPL + `llm_batch` pass (capped at max 20 sub-calls, file-based answer extraction instead of brittle `FINAL_VAR`), returning a compact verified synthesis to the caller.

### 4.4 Layer 3: Local Open-Weights Parametric Memory (`ai-lab` / `mac-studio` / `fedora` ONLY)

Strictly scoped to local open-weights models (`>=7B-14B`); never coupled to closed frontier CLIs:

1. **Sleep-Time `SDFT` Consolidation (`2601.19897`):**
   - Nightly/weekly job on `ai-lab` (or `mac-studio`) targeting local `>=7B-14B` specialist models (`autotrust-jev:9b`, local Qwen3/3.5-8B+). Enforce hard **`>=7B` gate** (3B regresses `-3.3` pp).
   - Converts newly added/updated high-salience curated `auto_memory/*` + `S4` strategies into **`Text + Worked QA` pairs** (`89%` strict accuracy vs `75%` text-only).
   - Runs single-rollout EMA-teacher SDFT ($\alpha \in [0.01, 0.05]$, analytic per-token Forward KL, **initial-token loss masking** to eliminate `"Based on the text..."` artifacts).
   - **Mandatory Pre-Automation Gate:** Because `2601.19897` only tested full FT on H200, run a pre-registered Hydra experiment comparing SDFT+LoRA vs base on a 6-benchmark retention suite + WSP-style attention probe (`Takehi et al.` Exp 7) to confirm `<1` pp forgetting and zero induced sycophancy/looping before enabling scheduled updates.
2. **Lightweight Norm-Layer Domain Adapters (`2612.27227`):**
   - Store per-project LayerNorm/RMSNorm gain deltas (`<0.01%` params, tens of KB per project!) in `enhanced-memory-mcp` for local serving nodes, paired with moderate $T>0$ decoding (avoiding the `28.6%` greedy math truncation cliff) and periodic ES refinement from verified `action_outcomes`.
3. **Optional Experimental Research Track: Partitioned FWEM Sidecar (`2612.27029`):**
   - Only if we want an $O(1)$-VRAM episodic-gist store over >256K raw session transcripts on a local `Qwen3.5-4B` node:
     - Store one `200 MiB` fp32 MLP checkpoint per project/epoch in `enhanced-memory-mcp` (capping write depth `<50` chunks per file to stay well below Fig. 7b's `58.2%` collision cliff at 126 writes).
     - Execute writes asynchronously off the interactive path (14,336-token prefill + 10,240-token full-attention FWP).
     - **Hard Normalization & Geometry Invariants for Any Custom Latent-Stream Memory Projector (`1607.06450`, `1910.07467`, `2002.04745`, `2512.08374`):**
       1. Post-projector **LayerNorm** (with re-centering, not RMSNorm) initialized to $g_{\text{init}} = T/\sqrt{D}$ matching Layer-0 token embedding norm $T$ (or depth-matched $T(l) = \mathbb{E}\|x_l^{\text{pre}}\|_2$ for layer $l>0$).
       2. **GWC gradient hook** ($1/\max(\mu_g, 10^{-3})$) during training to prevent 50x-100x vanishing gradients, monitoring for oscillation.
       3. **Pre-RMSNorm + Final Norm** inside the external memory block; never raw unit L2-norm inside hidden layers; never normalize final routing/gate logits.
       4. Automated CI diagnostics logging **layer-wise L2 norm ratio** $\|h_{\text{mem}}^{(l)}\|_2 / \|h_{\text{txt}}^{(l)}\|_2$ and **inter-layer cosine similarity** $\cos(h^{(l-1)}, h^{(l)})$ across all decoder layers to detect representational inertia early.

---

## 5. Pre-Registered Verification Plan (No-Theater Gates)

Every phase must pass an objective, falsifiable gate on an isolated DB/Qdrant copy before touching live traffic (managed via Hydra configs per standing directive, keeping the 70-query `evals/memory_recall` test split sealed until final sign-off):

| Phase | Gate & Success Criterion | Mandatory Negative / Falsification Test |
|---|---|---|
| **Phase 0** (Spine Fixes) | Reconcile sets `visibility='cluster'` on all non-private curated files; post-July-2 curated recall coverage rises `33.8% -> 100%`; canary uses shared hook SQL predicate. | Canary **must fail** (exit 15) on an intentionally untagged (`visibility=None`) or `external:*` probe entity; private-frontmatter file must remain uninjected. |
| **Layer 1** (`OWM+CDP` Controller) | Offline 5-fold CV on the `4,725` logged `recall_shadow.jsonl` prompts + `evals/memory_recall` dev split: Head B matches `autotrust-jev:9b` AUROC within `0.03` at `<5 ms` latency; Head A+B cuts low-utility injections (`p_useful < 0.3`) by `>=50%` without regressing dev R@5 (`>=0.912`); OWM sequential replay over 3 workspace slices shows `<2%` forgetting on earlier slices and live `rank_tot` telemetry decreases monotonically. | Shuffled-label control drops AUROC to `~0.50`; empty-memory & mismatched-project CDP checks confirm context rotation changes top-k routing; static-cosine ablation proves neural gate beats fixed threshold. |
| **Layer 2** (`RLM` Distiller) | Nightly `S4` strategy distiller replaces 0/39 dead `pattern_extraction` with non-zero deduplicated strategies; paired ablation on historical agent tasks shows `k=1..2` strategy injection beats `k=5` and NoMem without latency blowup. | Bulk-prefill (`M8`-style) control verifies attention-dilution guard; call-cap test forces clean abort at max sub-calls. |
| **Layer 3** (Local `SDFT` / `FWEM`) | `SDFT+LoRA` on local `>=7B` model achieves `>=80%` strict accuracy on curated knowledge QA with `<=1.5` pp average drop across 6 prior-capability benchmarks and passes WSP attention-probe sycophancy/loop audit. Any local `FWEM` prototype reports measured local VRAM, 4K-write wall-clock, and empty/mismatched-memory ablations on `mac-studio`/`ai-lab`. | `Text-only` vs `Text+QA` ablation; unmasked-prefix check for context leakage; `RULER` verbatim check documenting exact lookup boundary. |

---

## 6. Gaps / Not Covered

- **No production files, hooks, DB rows, or services were modified:** This was a read-only audit, literature synthesis, and architecture design pass; all proposed components in Sections 4 and 5 are **UNVERIFIED** until implemented and measured against the Section 5 gates.
- **Sandbox boundary on live service tests:** `.venv/bin/pytest tests/` passed `505 / 539` tests in sandbox, while `31 failed / 2 errors` failed solely on Unix-socket `Operation not permitted` and localhost HTTP sandbox rules; those 33 socket/HTTP integration tests were not re-run outside the sandbox in this pass. Likewise, `http://127.0.0.1:6333/collections` was not queried directly from sandbox (Qdrant point count `4,090` and health were verified via SQLite `vector_indexed_at`, `canary_last.json`, and `enhanced-memory.err.log`).
- **Companion paper repositories not executed:** Neither `https://github.com/sdkyuanpanda/FWEM`, `Jasonya/SubMem`, nor `alexzhang13/rlm` was cloned or benchmarked locally. Actual FWEM VRAM and write latency (14,336-tok prefill + 10,240-tok full-attention FWP) on local Apple Silicon (`mbp-max`/`mac-studio`) or Linux RTX 3060 / 16 GB GPUs (`fedora`/`ai-lab`) are **UNVERIFIED** (paper timings are NVIDIA B200/H100).
- **Text extraction limits across the 12 papers:** Plot-only coordinates lacking underlying tables (such as `2612.27029` Figs. 3/5/6/7a, `2608.15008` Figs. 3-6, `2512.24601` Figs. 1/3/4/7/9-16, `2612.27227` Figs. 2/3b/4, `2601.19897` Figs. 3/5-right/6/8), 3 OCR-dropped equations in Schmidhuber `FKI-147-91` (Eqs. 3, 5, 7), Supplementary Tables 1-7 of `1810.01256` (absent from arXiv PDF), and 5 benchmarks named in `WSP` Exp 8 setup absent from the blog HTML text were not visually extracted.
- **Eval test split preserved:** The 70-query held-out test split in `~/.claude/evals/memory_recall/` was intentionally NOT touched or run.
- **Unverified cross-node `entity_visibility` state:** The `entity_visibility` blackout was measured live on this Mac (`mbp-max`); whether `mac-studio`, `fedora`, and `ai-lab` have the exact same post-July-2 `entity_visibility` gap in their local SQLite stores was not probed over SSH in this pass.
