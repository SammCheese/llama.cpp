# Smooth Sampling (`--smoothing-factor`)

[Back to Fork Differences Index](../fork-differences.md)

Implements Kalomaze's `smooth-sampling-v1` sigmoid logit rescaling sampler as a zero-overhead opt-in `llama_sampler` in the standard sampler chain (`smooth` / short code `o`), allowing smoother probability redistribution without hard truncation cutoffs.

- **How it works (`src/llama-sampler.cpp`):**
  - Normalizes finite candidate logits into `[0, 1]` using the current `[min_logit, max_logit]` range (leaving `-INFINITY` masked tokens untouched).
  - Applies `sigmoid(k * (u - 0.5))` with steepness `k = smoothing_factor`, then rescales the sigmoid output back onto `[min_logit, max_logit]`.
  - Compresses gaps among top candidate logits (raising good-choice variety at lower temperatures) while squashing low-probability tail logits toward `min_logit`; commutes algebraically with temperature scaling and becomes a zero-overhead empty sampler when `smoothing_factor <= 0.0`.
- **New CLI options, env vars & server JSON:**
  - `--smoothing-factor <N>` (`LLAMA_ARG_SMOOTHING_FACTOR`, default `0.00` = disabled, typical `2.5..7.5`).
  - Sampler chain name `smooth` (alias `smoothing`, short char `o`), placed after `dry` and before truncation samplers in the default chain so it operates on the full vocabulary range.
  - `llama-server` exposes per-request `"smoothing_factor"` in completion/chat-completion JSON.
- **New C API (`include/llama.h`):**
  - `LLAMA_API struct llama_sampler * llama_sampler_init_smooth(float smoothing_factor);`
- **Modified files:** `include/llama.h`, `src/llama-sampler.cpp`, `common/common.h`, `common/sampling.cpp`, `common/arg.cpp`, `tools/server/server-schema.cpp`, `tools/server/server-task.cpp`, `tests/test-sampling.cpp`.
