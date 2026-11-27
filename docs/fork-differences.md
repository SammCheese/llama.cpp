# Differences From Upstream `ggml-org/llama.cpp`

> **AI Disclaimer:** The fork-specific features, tooling, and documentation described in this document were largely written and iterated on with AI assistance. They are experimental extensions built for personal research and local inference workflows.

This fork (`SammCheese/llama.cpp`) tracks upstream `ggml-org/llama.cpp` and adds five groups of extensions:

1. **Compact K=V Global KV Cache for Gemma 4 & Gemma 4 Assistant**
2. **Independent SWA KV Cache Quantization Types (`-ctks` / `-ctvs`)**
3. **Declarative Attention Dynamic KV Chunk Masking (`--declarative-attn`)**
4. **Extended Control Vector (`cvec`) Steering Engine & Live Bridge C APIs**
5. **Native `llama-sensory-forge` Control Vector Harvester & Optimizer Tool**

---

## 1. Compact K=V Global KV Cache (Gemma 4 & Gemma 4 Assistant)

Gemma 4 global attention layers share K and V projections (`wv == nullptr`) and apply partial RoPE only to a quarter of the head dimensions (`n_rot = n_embd_head_k_full / 4`, e.g. 128 of 512 dimensions), leaving the remaining 384 dimensions unrotated and identical between K and V.

- **What changed:** Instead of storing separate full K and V cache tensors (`2 x 512 = 1024` values per KV head), global layers pack `[K_rot | V_unrot | V_rot]` (`512 + 128 = 640` values per KV head) into a single compact KV buffer (~37.5% global KV memory reduction).
  - `K` views `[0..511]` (`[K_rot | V_unrot]`), and `V` views `[128..639]` (`[V_unrot | V_rot]`), sharing the unrotated middle slice directly in memory.
  - Queries and attention outputs are permuted around attention so the mathematical result matches standard attention (including folding scalar or per-channel `attn_k_norm` on the unrotated slice).
- **CUDA FlashAttention support:** `ggml/src/ggml-cuda/fattn-common.cuh` detects overlapping offset K/V views (`ggml_cuda_fattn_is_overlapping_kv_view`) so quantized KV caches dequantize the compact buffer once into FP16 scratch space instead of duplicating K and V.
- **Gemma 4 Assistant support:** `src/models/gemma4-assistant.cpp` applies the matching query/output permutation when cross-attending against a compact Gemma 4 global KV cache.
- **Activation:** Automatic for compatible Gemma 4 models (`wv == nullptr && wqkv == nullptr && rope_freqs != nullptr` on global layers).
- **Modified files:** `src/llama-hparams.h`, `src/llama-model.h`, `src/llama-model.cpp`, `src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.h`, `src/llama-kv-cache-iswa.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `ggml/src/ggml-cuda/fattn-common.cuh`.

---

## 2. Independent SWA KV Cache Types (`-ctks` / `-ctvs`)

Hybrid Sliding-Window Attention (SWA) + global attention models (such as Gemma 4) often tolerate different quantization precision on short-window SWA layers versus long-range global layers.

- **New CLI options & environment variables:**
  - `-ctks, --cache-type-k-swa <TYPE>` (`LLAMA_ARG_CACHE_TYPE_K_SWA`) - KV cache data type for SWA K layers (defaults to inheriting `-ctk`).
  - `-ctvs, --cache-type-v-swa <TYPE>` (`LLAMA_ARG_CACHE_TYPE_V_SWA`) - KV cache data type for SWA V layers (defaults to inheriting `-ctv`).
- **New C API fields (`include/llama.h`):**
  - `llama_context_params::type_k_swa` (default `GGML_TYPE_COUNT` = inherit `type_k`)
  - `llama_context_params::type_v_swa` (default `GGML_TYPE_COUNT` = inherit `type_v`)
- **Example:** Keep global KV cache in `f16` while quantizing SWA KV layers to `q8_0`:
  ```sh
  llama-server -m gemma4.gguf -ctk f16 -ctv f16 -ctks q8_0 -ctvs q8_0
  ```
- **Modified files:** `include/llama.h`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`, `src/llama-memory.h`, `src/llama-context.cpp`, `src/llama-kv-cache-iswa.cpp`.

---

## 3. Declarative Attention Dynamic KV Chunk Masking

Implements Declarative Attention (arXiv:2609.02737), allowing a reasoning model to dynamically focus or hide chunks of its prompt in global KV attention layers during generation without evicting or recomputing KV cache entries.

- **How it works:**
  1. When a prompt is evaluated in `llama-server`, `common_da_state::init_from_prompt` indexes either explicit `<chunk id="N">...</chunk>` spans or auto-partitions prompts longer than `2 * da_chunk_size`.
  2. During generation, `common_da_state::feed_token` incrementally scans emitted text across token boundaries for `<global>`, `<focus ...>`, and `<local>` control tags.
  3. On mode transitions, `llama_memory_seq_mask_set()` restricts global KV cell visibility to active `[p0, p1)` position ranges while keeping the system prefix and generated tokens visible; switching back to `<global>` restores full visibility with zero re-prefill.
- **New CLI options & environment variables:**
  - `--declarative-attn` (`LLAMA_ARG_DECLARATIVE_ATTN`) - enable Declarative Attention dynamic KV chunk masking on global layers (default: disabled).
  - `--da-chunk-size <N>` (`LLAMA_ARG_DA_CHUNK_SIZE`) - target token count per auto-partitioned chunk (default: `2000`, minimum `256`).
- **New C API (`include/llama.h`):**
  - `struct llama_pos_range { llama_pos p0; llama_pos p1; };` (`p1 < 0` means open-ended to `+inf`).
  - `LLAMA_API bool llama_memory_seq_mask_set(llama_memory_t mem, llama_seq_id seq_id, const struct llama_pos_range * ranges, size_t n_ranges);` (pass `NULL` / `0` to clear).
- **Files & tests:** `common/declarative-attn.h`, `common/declarative-attn.cpp`, `tools/server/server-context.cpp`, `src/llama-memory.h`, `src/llama-kv-cells.h`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.h`, `src/llama-kv-cache-iswa.cpp`, `src/llama-context.cpp`, `tests/test-declarative-attn.cpp`.

---

## 4. Extended Control Vector (`cvec`) Engine & Live Steering C APIs

Extends `llama.cpp`'s control vector support for zero-stall, token-by-token live steering and residual-stream inspection (used by `llama-sensory-forge` and external runtime bridges such as `sensory_engine`).

- **Zero-stall in-place `llama_set_adapter_cvec` updates:**
  - When `llama_set_adapter_cvec()` is called repeatedly with the same `n_embd` and layer range (`il_start..=il_end`), existing backend tensors are updated in place via `ggml_backend_tensor_set` / `ggml_backend_tensor_memset` without reallocating buffers or invalidating CUDA graphs (`sched_reserve()`).
- **Native steering modes (`enum llama_cvec_mode` & `llama_set_adapter_cvec_mode`):**
  - `LLAMA_CVEC_MODE_ADD` (`0`) - standard upstream additive steering (`h + v`).
  - `LLAMA_CVEC_MODE_NORM_PRESERVING` (`1`) - spherical on-manifold rotation preserving the original residual norm `||h||`: `||h|| * (h + v) / ||h + v||`.
  - `LLAMA_CVEC_MODE_CLAMPED` (`2`) - homeostatic ceiling that pushes along `unit(v)` only up to the target magnitude `||v||` without overshooting if the hidden state is already aligned with `v`.
- **Runtime eval callback (`llama_set_eval_callback`):**
  - `LLAMA_API void llama_set_eval_callback(struct llama_context * ctx, ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);`
  - Allows attaching or detaching a `ggml_backend_sched_eval_callback` on an existing `llama_context` at runtime (for live activation harvesting or proprioception telemetry).
- **Batch metadata helpers (`llama_batch_ext_*`):**
  - `LLAMA_API int32_t llama_batch_ext_n_tokens(const struct llama_batch_ext * batch);`
  - `LLAMA_API llama_seq_id llama_batch_ext_get_seq_id(const struct llama_batch_ext * batch, int32_t idx);`
  - Enables external hooks on `llama_process()` to distinguish prompt prefill (`n_tokens > 1`) from single-token decode and gate steering per server slot `seq_id`.
- **Modified files:** `include/llama.h`, `src/llama-adapter.h`, `src/llama-adapter.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-batch.cpp`.

---

## 5. `llama-sensory-forge` Tool

Adds a standalone C++ tool (`tools/sensory-forge/`) for harvesting, auditing, scrubbing, orthogonalizing, combining, and causally optimizing GGUF control vectors directly on `llama.cpp` without Python dependencies.

- See [tools/sensory-forge/README.md](../tools/sensory-forge/README.md) for full documentation, examples, and CLI reference.
- **Added files:** `tools/sensory-forge/CMakeLists.txt`, `tools/sensory-forge/sensory-forge.cpp`, `tools/sensory-forge/README.md`, wired into `tools/CMakeLists.txt`.

---

## Summary of New CLI Flags & C APIs

| Area | New CLI Flags / Env Vars | New Public C API Symbols (`include/llama.h`) |
| --- | --- | --- |
| Compact Gemma 4 K=V | Automatic on compatible Gemma 4 models | *(internal KV & CUDA FlashAttention optimization)* |
| SWA KV Cache Types | `-ctks` / `--cache-type-k-swa`, `-ctvs` / `--cache-type-v-swa` (`LLAMA_ARG_CACHE_TYPE_{K,V}_SWA`) | `llama_context_params::{type_k_swa, type_v_swa}` |
| Declarative Attention | `--declarative-attn`, `--da-chunk-size` (`LLAMA_ARG_DECLARATIVE_ATTN`, `LLAMA_ARG_DA_CHUNK_SIZE`) | `struct llama_pos_range`, `llama_memory_seq_mask_set` |
| Extended cvec & Hooks | Used by `llama-sensory-forge` and runtime steering bridges | `enum llama_cvec_mode`, `llama_set_adapter_cvec_mode`, `llama_set_eval_callback`, `llama_batch_ext_n_tokens`, `llama_batch_ext_get_seq_id` |
| Sensory Forge | `llama-sensory-forge` CLI (see [README](../tools/sensory-forge/README.md)) | *(uses above C APIs)* |
