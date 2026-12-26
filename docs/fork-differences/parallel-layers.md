# Parallel Multi-Branch Layer Execution (`--parallel-layers`)

[Back to Fork Differences Index](../fork-differences.md)

Forks a configurable contiguous range of Gemma 4 layers (`il_start..il_end`) into `B` parallel streams on decode (`n_tokens * B <= 8`), lets each stream run independent attention queries and MoE expert routing in a single batched pass, and recombines them with a norm-preserving merge before continuing to `il_end + 1`.

- **How it works (`src/models/gemma4.cpp`):**
  - Branch `0` runs as an unperturbed anchor stream and writes its `K/V` to the KV cache normally (zero extra KV memory or KV collisions).
  - Explorer branches (`1..B-1`) can each be assigned an optional per-layer control vector GGUF (`--parallel-cvec FILE[:SCALE]`), applied norm-preserving at every layer in `il_start..il_end`.
  - Any explorer branch without an assigned `cvec` automatically falls back to a deterministic, Gram-Schmidt-orthogonalized hypersphere perturbation seeded from `--parallel-seed` (scaled relative to `||h||` via `--parallel-noise-scale`, either fixed per branch or re-seeded every step with `--parallel-noise-dynamic`).
  - After `il_end`, all `B` branches merge via `normalize(w0 * b0 + sum(wb * bi)) * ||b0||`. Setting `--parallel-repeats R > 1` loops the fork-merge block `R` times with residual damping (`--parallel-repeat-alpha`), restoring entry norm `||h_before||` between repeats.
- **New CLI options & environment variables:**
  - `--parallel-layers START-END` (`LLAMA_ARG_PARALLEL_LAYERS`) - inclusive layer range to run in parallel (disabled by default).
  - `--parallel-branches N` (`LLAMA_ARG_PARALLEL_BRANCHES`) - number of parallel streams, `2..8` (default: `3`).
  - `--parallel-repeats N` (`LLAMA_ARG_PARALLEL_REPEATS`) - how many times to repeat the parallel block, `1..8` (default: `1`).
  - `--parallel-seed S` (`LLAMA_ARG_PARALLEL_SEED`) - base RNG seed for unsteered branches (default: `42`).
  - `--parallel-noise-scale F` (`LLAMA_ARG_PARALLEL_NOISE_SCALE`) - relative hypersphere perturbation scale for seeded branches (default: `0.05`).
  - `--parallel-noise-dynamic` (`LLAMA_ARG_PARALLEL_NOISE_DYNAMIC`) - re-seed orthogonal branch perturbations every token step (default: disabled / fixed subspace per branch).
  - `--parallel-anchor-weight F` (`LLAMA_ARG_PARALLEL_ANCHOR_WEIGHT`) - anchor branch 0 merge weight in `[0, 1]` (default: `0.50`).
  - `--parallel-repeat-alpha F` (`LLAMA_ARG_PARALLEL_REPEAT_ALPHA`) - residual damping between repeats when `repeats > 1` (default: `0.50`).
  - `--parallel-cvec FNAME[:SCALE]` - repeatable optional control vector GGUF assigned to explorer branches `1, 2, ...` (unassigned branches fall back to seeded orthogonal exploration).
- **New C API (`include/llama.h`):**
  - `llama_context_params::{parallel_layer_start, parallel_layer_end, parallel_n_branches, parallel_n_repeats, parallel_seed, parallel_noise_scale, parallel_anchor_weight, parallel_repeat_alpha, parallel_noise_dynamic}`
  - `LLAMA_API int32_t llama_set_parallel_branch_cvec(struct llama_context * ctx, int32_t branch_idx, const float * data, size_t len, int32_t n_embd);`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.
