# ADHD Inference & Sampling Mode (`--adhd`, `--adhd-safe`)

[Back to Fork Differences Index](../fork-differences.md)

Coherent, tunable neurodivergent-style decode perturbation (`--adhd F`, `0.0..2.0`, default `0.0` = disabled with zero overhead) combining soft KV attention drift, MoE router restlessness, and a dynamic boredom/tangent sampler, plus a safer variant (`--adhd-safe F`) without KV fog and with tighter temperature/jitter caps.

- **Attention working-memory fog, hyperfocus anchor & time-blur (`src/llama-kv-cache.{h,cpp}`, `src/llama-graph.cpp`):**
  - Decode-only (`ubatch->n_tokens == 1`, leaving prompt prefill untouched) and protects attention sinks (`p0 < 8`) plus the immediate local window (`p1 - p0 <= 10`) so grammar and syntax stay intact.
  - Applies a positive additive bias (`+2.2 * s`, capped at `+3.8`) to a drifting 6-token hyperfocus span every ~22 decode steps, soft negative working-memory fog (`-2.2 * s` / `-4.5 * s`, never `-inf`) to rotating mid-context chunks every ~8 steps, and a subtle sinusoidal distance wave in `kq_mask`.
  - Bypassed when `cparams.adhd_no_kv_fog` is set (`--adhd-safe`), preserving exact KV attention while retaining MoE router restlessness.
- **MoE router restlessness (`src/llama-graph.{h,cpp}`, `src/llama-context.cpp`):**
  - Lazily attaches a single `[n_expert, n_layers]` F32 input tensor (`llm_graph_input_adhd_moe`, zero graph nodes when disabled) that injects decode-only AR(1) temporally smoothed Gaussian noise (`decay = 0.70`, `sigma = 0.40 * s`) into MoE router logits so secondary experts drift across short multi-token tangents.
- **ADHD samplers (`src/llama-sampler.cpp`, `common/sampling.cpp`):**
  - `llama_sampler_init_adhd(vocab, strength, seed)` tracks top-1 predictability (`boredom`) and an Ornstein-Uhlenbeck `focus_state` wave to dynamically sharpen temperature during hyperfocus bursts (`down to 0.72x`) and warm/jitter top plausible candidates when bored (`up to 1.75x`, jitter `0.28 * s`).
  - `llama_sampler_init_adhd_safe(vocab, strength, seed)` keeps the same novelty pressure, early EOG reluctance, and boundary-gated tangent pivots while tightening the temperature wave (`0.80x..1.28x`, gentler boredom warm-up `0.24` vs `0.45`) and lowering top-candidate jitter (`0.16 * s`).
  - Precomputes tokenizer-agnostic vocab flags at init to apply mild novelty pressure on recent 4+ char content words, tapering early EOG reluctance, and cooldown/paren-depth-gated tangent nudges only at real sentence or clause boundaries (capitalized sentence pivots like `Wait`, `Actually`, `Oh`, `Speaking`, `Honestly`, `Side`, or parenthetical/dash markers like ` (`, ` --`), while skipping all control and special tokens (`is_control` or zero-length non-special piece) so chat tags cannot leak.
- **CLI, env & server JSON (`common/arg.cpp`, `common/common.{h,cpp}`, `tools/server/server-{schema,task}.cpp`):**
  - `--adhd F` (`LLAMA_ARG_ADHD`) enables both model-side KV/MoE perturbations and the `adhd` sampler (`0.5` = subtle/chatty, `0.8..1.0` = tangential callbacks, `1.2..1.5` = stronger working-memory lapses and CoT outline loops).
  - `--adhd-safe F` (`LLAMA_ARG_ADHD_SAFE`) enables MoE router drift (no KV fog) and the `adhd_safe` sampler.
  - `llama-server` exposes per-request `"adhd"` and `"adhd_safe"` in sampling JSON for sampler-level control.
- **New C API fields & symbols (`include/llama.h`):**
  - `llama_context_params::{adhd, adhd_seed, adhd_no_kv_fog}`
  - `llama_sampler_init_adhd`, `llama_sampler_init_adhd_safe`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-sampler.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`, `common/sampling.cpp`, `tools/server/server-schema.cpp`, `tools/server/server-task.cpp`.
