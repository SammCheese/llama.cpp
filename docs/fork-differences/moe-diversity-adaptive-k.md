# Anti-Redundancy & Adaptive-K MoE Routing

[Back to Fork Differences Index](../fork-differences.md)

Extends `llm_graph_context::build_moe_ffn()` for any MoE architecture to reduce redundant expert selection and adapt active expert count per token based on router probability mass, fully in-graph with zero CUDA-graph breaks.

- **Anti-redundancy router selection (`--moe-diversity`):**
  - Lazily precomputes each layer's `[n_expert, n_expert]` positive router-weight cosine similarity matrix (`S[i, j] = lambda * max(0, cos(r_i, r_j))`, diagonal `1e6`) when `moe_diversity > 0`.
  - Runs greedy MMR selection on normalized router probabilities (always preserving the top-1 expert, penalizing redundant neighbors for slots `2..K`), then weights the chosen experts using their true unpenalized softmax probabilities.
- **Adaptive-K routing (`--moe-adaptive-k`, `--moe-adaptive-p`):**
  - `--moe-adaptive-k N` overrides the maximum active experts per layer (e.g. `10` or `12` on Gemma 4's 128-expert MoE, with matching `llama_moe_cache` buffer sizing).
  - `--moe-adaptive-p F` applies a strictly lower-triangular prefix-sum mask (`ggml_mul_mat` + `ggml_step`) that always keeps at least `K_min = min(4, K_max)` experts and zeroes excess tail experts once cumulative router mass reaches `F`, renormalizing the active subset. On the `llama_moe_cache` host-lookup path, zero-weighted experts also skip host transfer and compute (see [Cache-Aware MoE Cold-Miss Pruning](moe-miss-prune.md)).
- **New CLI options & environment variables:**
  - `--moe-diversity F` (`LLAMA_ARG_MOE_DIVERSITY`) - anti-redundancy penalty `lambda >= 0.0` (default: `0.0`).
  - `--moe-adaptive-k N` (`LLAMA_ARG_MOE_ADAPTIVE_K`) - max active experts per layer, `0` = model default, `1..32` (default: `0`).
  - `--moe-adaptive-p F` (`LLAMA_ARG_MOE_ADAPTIVE_P`) - cumulative probability mass threshold in `[0.0, 1.0)` (default: `0.0`).
- **New C API (`include/llama.h`):**
  - `llama_context_params::{moe_diversity, moe_adaptive_k, moe_adaptive_p}`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.
