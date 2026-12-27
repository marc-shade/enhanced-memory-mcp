# Neural Memory, Fast Weights, and Normalization Research Papers

Research papers gathered from Discover AI's two-part series *External NEURAL Memory for AI* (Part I: `https://www.youtube.com/watch?v=tSRAlpWwH-Y`, uploaded 2026-12-19; Part II: *Qwen Learns to Write Neural Memory for AI*, `https://www.youtube.com/watch?v=0EX_L0qZHzk`, uploaded 2026-12-20), stored under `enhanced-memory-mcp/docs/research/papers/` for reference across Claude Code, Codex, and Antigravity.

Source transcripts:
- Part I: [transcript_discover_ai_tSRAlpWwH-Y.md](./transcript_discover_ai_tSRAlpWwH-Y.md)
- Part II: [transcript_discover_ai_0EX_L0qZHzk.md](./transcript_discover_ai_0EX_L0qZHzk.md)

## Verified Local Copies

All 12 PDFs were verified locally with `pdfinfo` (exit 0, valid PDF headers and page counts; first 11 on 2026-12-19, `2601.03192` MemRL on 2026-12-27). On 2026-12-20/21 MIT published the official FWEM PyTorch repo (`https://github.com/sdkyuanpanda/FWEM`) and pretrained weights (`https://huggingface.co/sdkyuan/FWEM-Qwen3.5-4B-v1`, `1.216 GB`) under Apache 2.0.

| File | Paper / Report | Authors | Date | Pages | Size | Source |
|---|---|---|---:|---:|---:|---|
| [2612.27029_fast_weight_external_memory.pdf](./2612.27029_fast_weight_external_memory.pdf) | **Fast Weight External Memory** (FWEM) | Samuel Yuan, Hongning Wang, Kaku Benti (MIT) | 2026-12-16 | 26 | 680 KB | [arXiv:2612.27029](https://arxiv.org/abs/2612.27029) / [Code](https://github.com/sdkyuanpanda/FWEM) |
| [1992_schmidhuber_fast_weight_memories.pdf](./1992_schmidhuber_fast_weight_memories.pdf) | **Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks** (TU Munich FKI-147-91; published *Neural Computation* 4(1), Jan 1992) | Jürgen Schmidhuber | 1991-03 / 1992-01 | 7 | 1.72 MB | [IDSIA FKI-147-91 OCR PDF](https://people.idsia.ch/~juergen/FKI-147-91ocr.pdf) |
| [1607.06450_layer_normalization.pdf](./1607.06450_layer_normalization.pdf) | **Layer Normalization** | Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton | 2016-07-21 | 14 | 612 KB | [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) |
| [1910.07467_rmsnorm.pdf](./1910.07467_rmsnorm.pdf) | **Root Mean Square Layer Normalization** | Biao Zhang, Rico Sennrich | 2019-10-16 | 14 | 555 KB | [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) |
| [2002.04745_on_layer_norm_in_transformer.pdf](./2002.04745_on_layer_norm_in_transformer.pdf) | **On Layer Normalization in the Transformer Architecture** | Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu | 2020-02-12 | 17 | 780 KB | [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) |
| [2512.08374_unseen_bias_prenorm_mllms.pdf](./2512.08374_unseen_bias_prenorm_mllms.pdf) | **The Unseen Bias: How Norm Discrepancy in Pre-Norm MLLMs Leads to Visual Information Loss** | Bozhou Li, Xinda Xue, Sihan Yang, Yang Shi, Xinlong Chen, Yushuo Guan, Yuanxing Zhang, Wentao Zhang (Peking Univ. et al.) | 2025-12-09 | 24 | 18.29 MB | [arXiv:2512.08374](https://arxiv.org/abs/2512.08374) |
| [2612.27227_sampling_lm_by_perturbing_weights.pdf](./2612.27227_sampling_lm_by_perturbing_weights.pdf) | **Sampling a Language Model by Perturbing Its Weights** (Weight-Space Sampling) | Akshat Gupta, Alexander Lu, Janice May Lin, Marquita Ellis, Leshem Choshen, Gopala Anumanchipalli, Chun-Liang Li | 2026-12-16 | 18 | 1.30 MB | [arXiv:2612.27227](https://arxiv.org/abs/2612.27227) |
| [2601.19897_self_distillation_continual_learning.pdf](./2601.19897_self_distillation_continual_learning.pdf) | **Self-Distillation Enables Continual Learning** (SDFT) | Idan Shenfeld, Mehul Damani, Jonas Hübotter, Pulkit Agrawal (MIT & ETH) | 2026-01-27 | 22 | 1.10 MB | [arXiv:2601.19897](https://arxiv.org/abs/2601.19897) |
| [2512.24601_recursive_language_models.pdf](./2512.24601_recursive_language_models.pdf) | **Recursive Language Models** (RLM) | Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL) | 2025-12-31 | 43 | 9.94 MB | [arXiv:2512.24601](https://arxiv.org/abs/2512.24601) |
| [1810.01256_orthogonal_weights_modification.pdf](./1810.01256_orthogonal_weights_modification.pdf) | **Continual Learning of Context-dependent Processing in Neural Networks** (OWM) | Guanxiong Zeng, Yang Chen, Bo Cui, Shan Yu | 2018-09-29 | 18 | 1.10 MB | [arXiv:1810.01256](https://arxiv.org/abs/1810.01256) |
| [2608.15008_harness_the_memory.pdf](./2608.15008_harness_the_memory.pdf) | **Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents** | Wei-Chieh Huang, Weizhi Zhang, Yuchen Wu, Yankai Chen et al. | 2026-08-15 | 54 | 3.13 MB | [arXiv:2608.15008](https://arxiv.org/abs/2608.15008) |
| [2601.03192_memrl.pdf](./2601.03192_memrl.pdf) | **MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory** (MemRL) | Shengtao Zhang, Jiaqian Wang, Ruiwen Zhou, Junwei Liao, Yuchen Feng, Zhuo Li, Yujie Zheng, Weinan Zhang, Ying Wen, Zhiyu Li, Feiyu Xiong, Yutao Qi, Bo Tang, Muning Wen | 2026-02-12 | 41 | 4.86 MB | [arXiv:2601.03192](https://arxiv.org/abs/2601.03192) / [Code](https://github.com/MemTensor/MemRL) |
| [sparks_of_weight_space_programming.html](./sparks_of_weight_space_programming.html) | **Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights** | Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab (MIT CSAIL) | 2026 | HTML | 93 KB | [Project Post](https://rikiyat.github.io/blog/weight-space-programming/) |

## How They Map to `enhanced-memory-mcp`

1. **External neural memory vs. structured/vector substrates:** `2612.27029` (FWEM) and `1992` (Schmidhuber) explore encoding episodic state into external fast weights for local open-weights models without test-time gradients. `2608.15008` (*Harness the Memory*) directly benchmarks 11 memory substrates (dense/sparse indices, text, structured stores, hierarchical stores, parametric updates, activation mechanisms) across 26 metrics inside a controlled harness, which maps directly onto `enhanced-memory-mcp`'s own substrate and routing design.
2. **Continual learning without forgetting:** `2601.19897` (SDFT) and `1810.01256` (OWM) address parametric continual learning alternatives when updating model weights directly rather than storing external records.
3. **Long-horizon retrieval and context scaling:** `2512.24601` (RLM) treats large contexts as an external programmatic environment with recursive sub-calls (related to the local `/rlm` skill).
4. **Weight-space editing and normalization geometry:** `sparks_of_weight_space_programming.html` and `2612.27227` (Weight-Space Sampling) provide the weight-space manipulation mechanics, while `1607.06450` (LayerNorm), `1910.07467` (RMSNorm), `2002.04745` (Pre-LN vs Post-LN), and `2512.08374` (Unseen Bias) cover the activation-norm geometry required when coupling external neural modules into a Transformer residual stream.
5. **Non-parametric runtime RL on episodic memory (frozen backbones):** `2601.03192` (*MemRL*) decouples frozen LLM reasoning from plastic episodic utility `(z_i, e_i, Q_i)` via Two-Phase Retrieval (Phase-A semantic trust-region gate `delta` + Phase-B z-score blend `(1 - lambda) * sim + lambda * Q`) and Monte Carlo Q-updates (`Q <- Q + alpha * (r - Q)`). Mapped cleanly into `memrl_utility.py`, `goal_outcomes.py` (`entity_q_utility`), and opt-in `hybrid_recall_tools.py` so Claude Code, Codex, Antigravity, and local Ollama share one utility-evolving memory bank without weight updates.

## Checksums (SHA-256)

```text
c464f839fb8d59f7fde92f9b4caa67c2d1f2f196b88f93fb60502249df0aaef7  1607.06450_layer_normalization.pdf
16b32512ec283c1c43f2a9c654162c1eaf77d207b6f70cc0a67a3130ea132fe2  1810.01256_orthogonal_weights_modification.pdf
a38ab771022fc10525d2b6b23de40307b2ca7b2bf463f5219da6a0ba1c41225f  1910.07467_rmsnorm.pdf
7ff0a7e7f721b8a1663f1cde0fbe9586c9f50c01df83c3f9193f8c1023e94e14  1992_schmidhuber_fast_weight_memories.pdf
e1fa0519ed8e09a676d56c983e99ead5effd7ef840ae86a186729287469bf883  2002.04745_on_layer_norm_in_transformer.pdf
318c774331bb31b0b49e941dbe230cb4bec7b9403115f17caf892a9041369932  2512.08374_unseen_bias_prenorm_mllms.pdf
8567362c22768d9b50d4a4a8d63bb28dda2c2b2051be30d67f70f645170429ca  2512.24601_recursive_language_models.pdf
4567d8e740a56d72d242e0038f54c20db76dee5716876b8c4afd5cc91d469571  2601.03192_memrl.pdf
8e79ea6fc872f599b7076ab6d05a0037ed9e7f2e504c8610aea129546e497e14  2601.19897_self_distillation_continual_learning.pdf
45ad40d11259ee3955c5a4b2cfee268bc4fa9305ee1b1b233c06a166295f231a  2608.15008_harness_the_memory.pdf
1e96b5488f9936cc69546bd46009d1af73e2e7eb96ab5370c826d454cdfd7494  2612.27029_fast_weight_external_memory.pdf
54ff473160cb1c01cd84b66e696aee9cdd846c9bcd721e19d0ba7c01c9ebd236  2612.27227_sampling_lm_by_perturbing_weights.pdf
0a9b767e47662d11cfc60e1039ddcdf1ad36206c1f6c9b382de2b9405b76bc72  sparks_of_weight_space_programming.html
```

## Gaps / Not Covered

- Only paper metadata, abstracts, PDF validity (`pdfinfo`), and page 1 of Schmidhuber (1991/1992) and FWEM (`2612.27029`) were verified; full bodies and experimental code were not read or executed.
- The Schmidhuber copy is the original TU Munich Technical Report (`FKI-147-91`, March 1991 OCR scan from IDSIA) because the MIT Press *Neural Computation* (Jan 1992) typeset PDF is paywalled.
- `2608.15008` (*Harness the Memory*) was matched from the video's brief reference to a frozen-LLM multi-layer agentic memory harness evaluation and included for its direct relevance to `enhanced-memory-mcp`; the video did not display its arXiv ID verbally.
- These PDFs are untracked local files in `~/agentic-system`; note that the root `.gitignore` ignores `docs/research/*.pdf` (root level) to keep binary blobs out of Git, not `mcp-servers/enhanced-memory-mcp/docs/research/papers/*.pdf`.
