# Cache-Aware MoE Cold-Miss Pruning

[Back to Fork Differences Index](../fork-differences.md)

Extends `llama_moe_cache` (host-lookup path) and `llm_graph_context::build_moe_ffn()` to skip low-weight cold MoE cache misses during decode, avoiding unnecessary host-to-GPU transfers and CPU fallback matmuls while keeping all VRAM-resident cache hits. Also enables true host-path transfer and compute skipping for zero-weighted experts pruned by `--moe-adaptive-p`.

- **Cache-aware pruning (`llama_moe_cache::copy()`):**
  - On host-lookup decode ubatches (`ubatch <= 8`, `!in_graph`, when `!weight_before_ffn`), piggybacks an async D2H copy of router `weights` alongside `selected_experts`.
  - Inspects current VRAM slot residency before `moe_cache_lru::plan()`, preserves every VRAM cache hit and at least `kmin` experts per token, and drops cold misses whose normalized weight is `< w` or whose cumulative sorted router mass exceeds `p`.
- **Zero-kernel-change skipping and safe slot restore:**
  - Marks pruned entries with `-1` in `slot_map` (skipped natively by CUDA `mul_mat_id` kernels and CPU fallback).
  - Tracks `(expert, old_slot)` pairs in `pruned_experts` so temporary `-1` entries restore cleanly without orphaning cached VRAM slots (also covers cache-blind `--moe-adaptive-p` zero-weight entries).
- **Layer-edge protection (`--moe-miss-prune-edge`):**
  - Skips cold-miss pruning on the first `N` and last `N` MoE layers (`il < edge || il >= n_layer_main - edge`).
- **GPU weight renormalization:**
  - When `norm_w` is enabled and `--moe-miss-prune-no-renorm` is not set, masks dropped slots (`slots_all >= 0`) and renormalizes surviving router weights in-graph in `build_moe_ffn()` to minimize KLD shift.
- **New CLI options & environment variables:**
  - `--moe-miss-prune-p F` (`LLAMA_ARG_MOE_MISS_PRUNE_P`) - cumulative MoE router probability threshold in `[0.0, 1.0)` for cold-miss pruning (default: `0.0`).
  - `--moe-miss-prune-w F` (`LLAMA_ARG_MOE_MISS_PRUNE_W`) - normalized MoE router weight threshold in `[0.0, 1.0)` below which cold misses are pruned (default: `0.0`).
  - `--moe-miss-prune-kmin N` (`LLAMA_ARG_MOE_MISS_PRUNE_KMIN`) - minimum experts kept per token before cold-miss pruning applies, `>= 1` (default: `2`).
  - `--moe-miss-prune-edge N` (`LLAMA_ARG_MOE_MISS_PRUNE_EDGE`) - skip cold-miss pruning on the first `N` and last `N` layers, `>= 0` (default: `0`).
  - `--moe-miss-prune-no-renorm` (`LLAMA_ARG_MOE_MISS_PRUNE_NO_RENORM`) - disable GPU weight renormalization after cold-miss pruning (default: `false`).
  - Note: Legacy `LLAMA_MOE_MISS_PRUNE_{P,W,KMIN,EDGE,RENORM}` environment variable overrides are also honored.
- **New C API (`include/llama.h`):**
  - `llama_context_params::{moe_miss_prune_p, moe_miss_prune_w, moe_miss_prune_kmin, moe_miss_prune_edge, moe_miss_prune_no_renorm}`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-graph.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.
