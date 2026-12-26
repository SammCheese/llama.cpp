# Independent SWA KV Cache Types (`-ctks` / `-ctvs`) & Quantized KV Rotation Defaults

[Back to Fork Differences Index](../fork-differences.md)

Hybrid Sliding-Window Attention (SWA) + global attention models (such as Gemma 4) often tolerate different quantization precision on short-window SWA layers versus long-range global layers.

- **New CLI options & environment variables:**
  - `-ctks, --cache-type-k-swa <TYPE>` (`LLAMA_ARG_CACHE_TYPE_K_SWA`) - KV cache data type for SWA K layers (defaults to inheriting `-ctk`).
  - `-ctvs, --cache-type-v-swa <TYPE>` (`LLAMA_ARG_CACHE_TYPE_V_SWA`) - KV cache data type for SWA V layers (defaults to inheriting `-ctv`).
- **Quantized KV rotation defaults (`src/llama-kv-cache.cpp`):**
  - Enables randomized Rademacher signs (`attn_rot_signs = true`) by default whenever quantized KV Hadamard rotation is active (override with `LLAMA_ATTN_ROT_SIGNS=0`).
  - Expands default non-compact V Hadamard block size from `64` up to `256` when `n_embd_head_v` is divisible by it (e.g. Gemma 4 SWA `d_head = 256`; override with `LLAMA_ATTN_ROT_V=...`).
- **New C API fields (`include/llama.h`):**
  - `llama_context_params::type_k_swa` (default `GGML_TYPE_COUNT` = inherit `type_k`)
  - `llama_context_params::type_v_swa` (default `GGML_TYPE_COUNT` = inherit `type_v`)
- **Example:** Keep global KV cache in `f16` while quantizing SWA KV layers to `q8_0`:
  ```sh
  llama-server -m gemma4.gguf -ctk f16 -ctv f16 -ctks q8_0 -ctvs q8_0
  ```
- **Modified files:** `include/llama.h`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`, `src/llama-memory.h`, `src/llama-context.cpp`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.cpp`, `src/llama-memory-hybrid-iswa.h`, `src/llama-memory-hybrid-iswa.cpp`, `src/llama-model.cpp`, `src/llama-graph.cpp`.
