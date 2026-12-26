# Partial CPU KV Cache Offloading (`-nckv` / `--n-cpu-kv`)

[Back to Fork Differences Index](../fork-differences.md)

Replaces `llama.cpp`'s all-or-nothing KV cache placement (`-nkvo`) with per-layer CPU KV offloading, allowing a configurable number of GPU-resident layers to store and attend over their KV cache in host RAM while keeping model weights in VRAM.

- **Per-layer CPU KV budget (`src/llama-memory.{h,cpp}`, `src/llama-model.cpp`, `src/llama-kv-cache.cpp`):**
  - Introduces a thread-local RAII budget (`llama_kv_cpu_budget_scope`) scoped to `llama_model::create_memory()` so every KV-backed architecture (dense, MoE, hybrid recurrent+attention, ISWA, MLA) supports partial CPU KV without changing memory-class constructors.
  - Moves the first `N` GPU-eligible KV cache layers to `CPU` (skipping layers already assigned to CPU via `-ngl`, and preserving KV reuse mappings).
  - For hybrid ISWA models (such as Gemma 4), `kv_base` is constructed before `kv_swa`, so non-SWA global layers (which hold the bulk of KV VRAM) are moved to CPU first while sliding-window SWA layers remain in VRAM unless `N` exceeds the global layer count.
  - Works with `--fit` (`no_alloc` dry runs report the exact split across `CUDA0` and `Host`, allowing `--fit` to offload additional weight layers into the freed VRAM) and splits quantized KV Hadamard rotation buffers automatically per layer buffer type.
- **Zero-copy CPU FlashAttention & scheduler resolution (`src/llama-graph.cpp`, `src/llama-context.cpp`):**
  - `llm_graph_context::build_attn_mha()` detects host-backed KV cache tensors (`kv_on_cpu`) and pins both `ggml_flash_attn_ext[_rows]` and non-FA attention to `backend_cpu`, preventing `ggml_backend_sched` from copying CPU KV caches back into GPU compute buffers (only `Q`, `K_new`, `V_new`, and `O` cross PCIe).
  - `llama_context::resolve_fused_ops()` checks each `FLASH_ATTN` / `FLASH_ATTN_KV_ROWS` node against the layer's actual KV buffer device instead of `model.dev_layer(il)`, keeping FlashAttention enabled on GPU-KV layers when `-fa auto` is used (and disables `pipeline_parallel` when `n_cpu_kv > 0`).
- **New CLI options & environment variables (`common/common.{h,cpp}`, `common/arg.cpp`):**
  - `-nckv, --n-cpu-kv <N>` (`LLAMA_ARG_N_CPU_KV`) - keep the KV cache of the first `N` offloaded layers in CPU RAM (default: `0`, disabled).
- **New C API fields (`include/llama.h`):**
  - `llama_context_params::n_cpu_kv` (default `0`)
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-memory.h`, `src/llama-memory.cpp`, `src/llama-model.cpp`, `src/llama-kv-cache.cpp`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.
