# Extended Control Vector (`cvec`) Engine & Live Steering C APIs

[Back to Fork Differences Index](../fork-differences.md)

Extends `llama.cpp`'s control vector support for zero-stall, token-by-token live steering and residual-stream inspection (used by `llama-sensory-forge` and external runtime bridges such as `sensory_engine`).

- **Zero-stall in-place `llama_set_adapter_cvec` updates:**
  - When `llama_set_adapter_cvec()` is called repeatedly with the same `n_embd` and layer range (`il_start..=il_end`), existing backend tensors are updated in place via `ggml_backend_tensor_set` / `ggml_backend_tensor_memset` without reallocating buffers or invalidating CUDA graphs (`sched_reserve()`).
- **Native steering modes (`enum llama_cvec_mode` & `llama_set_adapter_cvec_mode`):**
  - `LLAMA_CVEC_MODE_ADD` (`0`) - standard upstream additive steering (`h + v`).
  - `LLAMA_CVEC_MODE_NORM_PRESERVING` (`1`) - spherical on-manifold rotation preserving the original residual norm `||h||`: `||h|| * (h + v) / ||h + v||`.
  - `LLAMA_CVEC_MODE_CLAMPED` (`2`) - homeostatic ceiling that pushes along `unit(v)` only up to the target magnitude `||v||` without overshooting if the hidden state is already aligned with `v`.
  - `LLAMA_CVEC_MODE_REL_NORM_PRESERVING` (`3`) - relative-norm spherical rotation `||h|| * unit(h + ||h|| * v)`, keeping steering angle invariant to per-layer residual scale (`layer_output_scale`).
- **Runtime eval callback (`llama_set_eval_callback`):**
  - `LLAMA_API void llama_set_eval_callback(struct llama_context * ctx, ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);`
  - Allows attaching or detaching a `ggml_backend_sched_eval_callback` on an existing `llama_context` at runtime (for live activation harvesting or proprioception telemetry).
- **Batch metadata helpers (`llama_batch_ext_*`):**
  - `LLAMA_API int32_t llama_batch_ext_n_tokens(const struct llama_batch_ext * batch);`
  - `LLAMA_API llama_seq_id llama_batch_ext_get_seq_id(const struct llama_batch_ext * batch, int32_t idx);`
  - Enables external hooks on `llama_process()` to distinguish prompt prefill (`n_tokens > 1`) from single-token decode and gate steering per server slot `seq_id`.
- **Modified files:** `include/llama.h`, `src/llama-adapter.h`, `src/llama-adapter.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-batch.cpp`.
