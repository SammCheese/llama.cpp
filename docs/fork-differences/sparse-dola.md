# Sparse DoLa (Decoding by Contrasting Layers, `--dola-layers`)

[Back to Fork Differences Index](../fork-differences.md)

Contrasts final-layer logits against dynamically selected premature layers inside the Gemma 4 graph using only the top-K candidate rows of `lm_head`, avoiding full-vocabulary early-exit projections and preserving CUDA graph reuse.

- **How it works (`src/models/gemma4.cpp`, `src/llama-context.cpp`):**
  - Captures up to 6 evenly spaced premature residual states from `dola_layer_start..dola_layer_end` (active when `1 <= n_outputs <= 8`).
  - Selects the top-K final candidate token IDs via `ggml_top_k`, gathers only those K rows of `output.weight`, projects the stacked `output_norm`-normalized premature states onto those K candidates with Gemma 4 final logit softcapping, and outputs `[K, M, n_outputs]`.
  - In `llama_context::decode()`, picks the premature layer with maximum Jensen-Shannon divergence from the final layer on the top-K support and adjusts plausible candidates (`p >= dola_min_p * p_max`) via `logit += dola_alpha * (log P_final - log P_early)`. Setting `--dola-alpha 0` is an exact identity.
- **New CLI options & environment variables:**
  - `--dola-layers START-END` (`LLAMA_ARG_DOLA_LAYERS`) - inclusive premature layer range (e.g. `18-24` or `22`; disabled by default).
  - `--dola-alpha F` (`LLAMA_ARG_DOLA_ALPHA`) - contrast strength `>= 0.0` (default: `0.50`).
  - `--dola-min-p F` (`LLAMA_ARG_DOLA_MIN_P`) - adaptive plausibility threshold in `[0.0, 1.0]` (default: `0.10`).
  - `--dola-top-k N` (`LLAMA_ARG_DOLA_TOP_K`) - number of top candidate rows projected per premature layer, `8..256` (default: `64`).
- **New C API (`include/llama.h`):**
  - `llama_context_params::{dola_layer_start, dola_layer_end, dola_top_k, dola_alpha, dola_min_p}`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.
