# Repo-Scout Evaluation: MIT Fast Weight External Memory (`sdkyuanpanda/FWEM`)

**Date:** 2026-12-23  
**Repository:** https://github.com/sdkyuanpanda/FWEM (commit `34175c7`, Apache 2.0, 21 stars, 5 forks, 0 open issues)  
**Pretrained Weights:** https://huggingface.co/sdkyuan/FWEM-Qwen3.5-4B-v1 (`model.safetensors`, 1.216 GB, step 400, LoRA r=16, Apache 2.0)  
**Base Model:** `Qwen/Qwen3.5-4B` (revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, 9.32 GB bf16)  
**Paper & Video:** [2612.27029_fast_weight_external_memory.pdf](./papers/2612.27029_fast_weight_external_memory.pdf) | Part II transcript: [transcript_discover_ai_0EX_L0qZHzk.md](./papers/transcript_discover_ai_0EX_L0qZHzk.md)  
**Test Environment (VERIFIED):** `mbp-max` (Apple Silicon, 128 GB unified memory), isolated Python `3.11.11` venv (`~/work-tmp/fwem-eval-20261223/.venv311`), `torch==2.16.0` (`mps: True`), `transformers==5.27.1`, `peft==0.22.0`, `safetensors==0.8.0`.

---

## Verdict: SKIP (for production `enhanced-memory-mcp`) / WATCH (research baseline)

FWEM is a clean, reproducible research implementation (`253 passed in 9.82s`, native Apple Silicon MPS support, `0.73s` gradient-free fast-weight write, `152ms` reload of a 200 MB `.safetensors` Store). However, live testing against our real curated operational memories shows **severe precision loss and fluent confabulation** (`1/20 = 5%` key-fact accuracy across 6 memories vs `18/20 = 90%` for the same `Qwen3.5-4B` backbone with retrieved text in context; digit corruption even on single-fact stores such as `33 MB/s -> 3 MB/s`, `5900 -> 5200`, `1.19.2 -> 1.7.1`, `1.58.0 -> 1.9.17`; confident hallucination of `TCP port 443` on an unanswerable query). Do not integrate FWEM into `enhanced-memory-mcp`; keep our verified SQLite + FTS5 + Qdrant + OWM/RLM pipeline for Layers 0-2 and prioritize SDFT / Norm-Layer WSS (`>=7B` dense backbones) for Layer 3.

---

## Live Verification & Benchmark Results (VERIFIED)

### 1. Codebase, Quickstart, and Store I/O

| Check | Command / Artifact | Measured Result |
|---|---|---|
| Official unit/eval test suite | `.venv311/bin/pytest -q` | **253 passed, 148 warnings in 9.82s** (`exit 0`) |
| Official `examples/quickstart.py` | `.venv311/bin/python examples/quickstart.py` on `mps:0` | Blind hallucinated `Observatory Alpha`; FWEM recalled **`Vault 7B`** (`Writes: 1, Reads: 4, p0=0.666`, `exit 0`) |
| Warm model load (`mps:0`) | `bench_enhanced_memory.py` | **`4.24s`**, RSS after load `1,976.7 MB` (peak RSS `2,033.5 MB`; MPS unified GPU holds model tensors) |
| Fast-weight write (360 tokens, 6 memories) | `runner.write(corpus_ids, chunk=4096)` | **`0.73s`** (1 write into `[10240, 2560]` + `[2560, 10240]` fp32 Store) |
| `.safetensors` Store I/O | `save_file` / `load_file` | **`200.0 MB`** on disk; save `3.546s`, reload to `mps:0` **`0.152s`** |

### 2. Suite A: 6 Real Curated Phoenix Memories in One Store (360 Tokens)

Memories written: M1 (`/Volumes/orange` 5400 rpm / 33 MB/s / 8 failures), M2 (`ai-laptop` wayvnc 5900 / xrdp 3389 / neatvnc 1.0.3-1), M3 (`Watchpost` exit 78 LWCR / scheduler uninstall+install), M4 (`cmux` vertical split under chat), M5 (`dev-mods/<session>/` shadowing COMMS), M6 (`fedora` `:28010` tunnel / `decider-4b` 8.8 GB).

| Probe | Type | Blind | FWEM (`gate`) | FWEM (`fixed=16`) | Full Context (same `Qwen3.5-4B`) | Observed FWEM (`gate`) Failure Mode |
|---|---|---:|---:|---:|---:|---|
| `A1` | Exact numbers | `0/3` | `0/3` (`reads=128`, `p0=0.719`) | `0/3` | **`3/3`** (`p0=0.309`) | Claimed text only listed `aiohttp`/`pydantic` packages |
| `A2` | Ports & versions | `0/4` | `1/4` (`reads=13`, `p0=0.706`) | `1/4` | **`4/4`** (`p0=0.331`) | Got standard RDP `3389`, corrupted `5900 -> 5200` and `neatvnc 1.0.3-1 -> 1.1.1` |
| `A3` | Incident fix | `0/3` | `0/3` (`reads=128`, `p0=0.603`) | `0/3` | **`3/3`** (`p0=0.263`) | Hallucinated `com.apple.security.application-groups` entitlement |
| `A4` | Standing rule | `1/4` | `0/4` (`reads=105`, `p0=0.541`) | `0/4` | **`3/4`** (`p0=0.306`) | Reverted to generic prior ("opened in the background") |
| `A5` | Root cause | `0/3` | `0/3` (`reads=128`, `p0=0.726`) | `0/3` | **`3/3`** (`p0=0.240`) | Hallucinated `systemctl status comms` service failure |
| `A6` | Cluster incident | `0/3` | `0/3` (`reads=13`, `p0=0.721`) | `0/3` | **`2/3`** (`p0=0.299`) | Refused on 2026 date cutoff instead of reading stored M6 |
| **Total** | **20 key facts** | **`1/20` (5%)** | **`1/20` (5%)** | **`1/20` (5%)** | **`18/20` (90%)** | **Text-in-context beats FWEM by +85 percentage points** |

### 3. Suite B (Sequential State Update), Suite C (Negative Calibration), and 1-Fact-Per-Store Control

- **Suite B (Inngest `1.19.2 -> 1.58.0` appended into Store, `1.06s` + `0.71s`):**
  - After Write 1 (`1.19.2`): answered **`1.7.1`** (`reads=4, p0=0.750`).
  - After Write 2 (`1.58.0`): answered **`1.9.17`** (`reads=4, p0=0.750`).
  - Earlier memory A1 after 3 writes: `0/3` (hallucinated a generic benchmark table).
- **Suite C (Unanswerable Mars rover query):** gate fired high (`p0=0.782, reads=128`) and confidently invented **`TCP port 443`** for `"Mars In-Situ Science Operations Center (MISO)"`.
- **1-Fact-Per-Store Control (blank Store per single memory, ruling out multi-fact packing artifacts):**
  - `single_M4_cmux` (`reads=61, p0=0.570`): recovered coarse gist (**"below the main terminal"**), but invented a nonexistent `helper = below` config option.
  - `single_M1_orange` (`reads=78, p0=0.668`): recovered coarse gist (**"too slow"**), but corrupted **`33 MB/s` -> `3 MB/s`**.
  - `single_M3_watchpost` (`reads=80, p0=0.603`): failed completely, hallucinating a **GLIBC compatibility issue**.
  - `single_mary_update` (2-write narrative move kitchen -> greenhouse, `reads=16, p0=0.856`): updated location to **Greenhouse**, while confabulating `"Library of the Greenhouse"` and `"Mrs. Greenhouse"`.

### 4. Positive Signal Observed

The learned read gate `p0` reliably distinguished missing context (`0.54` to `0.75` across Suites A-C) from present context (`0.24` to `0.33` on all 6 Full-Context prompts). This confirms the uncertainty-gated read mechanism even though the fast-weight storage substrate itself is too lossy for operational facts.

---

## Feature Comparison

| Repo Feature (`sdkyuanpanda/FWEM`) | Our Equivalent (`enhanced-memory-mcp`) | Gap | Effort |
|---|---|---|---|
| Gradient-free neural write (`0.73s`, 52.4M fast weights) | SQLite + FTS5 + Qdrant + OWM online reranker | FWEM avoids text tokens in prompt, but drops exact recall from 90% to 5% on technical memories | High (would require retraining FWP head on domain data + white-box serving) |
| Learned read gate (`Reader.logit`) | Layer 1 OWM reranker + local shadow decider | FWEM gate is well-calibrated for in-prompt vs missing context, but tied to `Qwen3.5-4B` hidden states | N/A (not portable to Claude Code / Codex / Antigravity) |
| Serializable `200 MB` `.safetensors` per-project Store | Scoped SQLite/Qdrant visibility tags + Living Wiki Pages | Text/vector stores give exact provenance, auditability, deletion/supersession, and `<1 MB` per project | N/A |
| Cross-client support | Shared MCP `:9106` serving Claude Code, Codex, Antigravity, Hermes | FWEM requires white-box `inputs_embeds` and cannot serve hosted frontier CLIs | Blocked by frontier API boundary |

---

## Recommendation

1. **SKIP FWEM for production integration.** Silent hallucination of wrong ports (`5200`), wrong versions (`1.9.17`), wrong throughput (`3 MB/s`), and invented error causes (`GLIBC`) makes FWEM unsuitable for technical operational memory, where exactness and abstention are mandatory.
2. **Keep FWEM as a reproducible local research baseline only.** If revisiting later, test on a future `>=8B` FWEM release trained on structured technical/code corpora, and always keep `HF_HOME` outside `~/Library/Caches` (which CleanMyMac X wipes).
3. **Prioritize our existing roadmap:** Layers 0-2 (`enhanced-memory-mcp` hybrid retrieval + OWM + RLM distillation + Living Wiki Pages) remain the verified primary substrate; proceed to Layer 3 SDFT / Norm-Layer WSS (`>=7B` dense models) when ready for local parametric skill consolidation.

---

## Gaps / Not Covered

- **CUDA execution on `ai-lab`:** Not run because `ai-lab`'s RTX 5060 Ti had only `4,849 MiB` free VRAM (`kev` held ~9.5 GiB) and `/data/venvs/storm` runs `torch 2.12.1+cu130` vs FWEM's `torch>=2.14`; all inference ran on `mbp-max` MPS using PyTorch reference fallbacks for `causal_conv1d` and `chunk_gated_delta_rule` (slower than CUDA kernels, numerically equivalent per transformers warning).
- **Official paper benchmarks (`BABILong`, `RULER`, `LongMemEval`, `LongHealth`):** Not re-run; only `examples/quickstart.py`, the 253 unit tests, our 6-memory curated suite, sequential update suite, negative query test, and 4 single-fact controls were executed.
- **Fine-tuning / retraining the FWP head:** Not attempted; the published repository includes inference and evaluation code only, not the ~521 B200 GPU-hour training pipeline.
- **Artifact storage location:** Temporary evaluation repo and raw JSON output remain in `~/work-tmp/fwem-eval-20261223/bench_enhanced_memory_results.json`; cached HuggingFace downloads landed in `~/Library/Caches/huggingface/hub/` during quickstart execution.
