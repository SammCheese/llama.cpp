# CUDA Inference & Transfer Optimizations

[Back to Fork Differences Index](../fork-differences.md)

Three general CUDA backend optimizations targeting quantized matrix multiplications, rotated KV-cache writes, and MoE host-to-device expert transfers (CUDA 12.8/13.x).

- **Single-entry `Q8_1` activation quantization cache (`ggml/src/ggml-cuda/common.cuh`, `mmvq.cu`, `mmq.cu`, `ggml-cuda.cu`):**
  - Caches the quantized `Q8_1` activation buffer in a dedicated per-device pool (`q8_1_pools[device]`) across consecutive stream-0 `MUL_MAT` / `MUL_MAT_ID` ops that share the same input tensor (e.g. `wq`/`wk`/`wv`/`attn_rel`/`attn_sink_proj`/`wqkv_gate`).
  - Keys `mmvq` hits by input pointer, type, shape, and strides (independent of `src0->type`), and keys `mmq` hits by `src0->type` as well; automatically invalidates on overlapping writes, CUDA graph chunk boundaries, concurrent-stream entry, and ephemeral `MUL_MAT_ID` sorted-input loops.
- **Fused Rademacher signs + FWHT + KV `SET_ROWS` (`ggml/src/ggml-cuda/fwht.{cu,cuh}`, `fusion.cu`, `src/llama-graph.cpp`):**
  - Extends `fwht_cuda` with optional in-register pre/post Rademacher sign multiplies for `N in {64, 128, 256, 512}`, and adds `fwht_set_rows_cuda` to fuse `[pre_signs *] FWHT -> warp-level quantize + scatter` directly into `Q8_0`, `Q4_0`, `F16`, or `F32` KV cache rows in a single kernel launch.
  - Expands `cpy_k`/`cpy_v` directly after `q_cur` during inference in `build_attn` / `build_attn_iswa_impl` so `MUL -> RESHAPE -> MUL_MAT(HADAMARD) -> RESHAPE -> VIEW -> [RESHAPE] -> SET_ROWS` stays adjacent for fusion, with matching `add_alloc_deps` guards in `ggml_cuda_fusion_add_alloc_deps`.
- **CUDA 12.8/13.x `cudaMemcpyBatchAsync` for MoE H2D transfers (`ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-moe-cache.cpp`, `src/llama-context.{h,cpp}`):**
  - Adds optional `ggml_backend_tensor_set_batch_async()` (with fallback loop on backends without batch support) and implements it on CUDA (`CUDART_VERSION >= 12080`) using `cudaMemcpyBatchAsync` with `cudaMemcpySrcAccessOrderStream` and `cudaMemcpyFlagPreferOverlapWithCompute`.
  - Batches all missing expert weights, scales, and `slot_map` updates in `llama_moe_cache::copy()` and all non-cached expert spans in `llama_context::sched_copy_experts()` into a single driver submission per layer.
- **Modified files:** `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/fwht.cu`, `ggml/src/ggml-cuda/fwht.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/mmvq.cu`, `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-graph.cpp`, `src/llama-moe-cache.cpp`.
