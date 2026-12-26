# Looped-MoE & Inkling2-Loop Engine Optimizations

[Back to Fork Differences Index](../fork-differences.md)

Eliminates severe compute-buffer bloat, MoE cache duplication, missing hybrid-ISWA KV features, and per-token kernel overhead on looped MoE architectures (such as `inkling2_loop`, `metis16`, and `nanbeige`).

- **Per-split cross-backend weight copies (`ggml/src/ggml-backend.cpp`, `src/llama-context.cpp`):**
  - `ggml_backend_sched_split_graph()` now allocates a fresh copy in `split->input_copies` per split for cross-backend weights (`GGML_BACKEND_BUFFER_USAGE_WEIGHTS`) instead of caching one graph-wide copy in `hv_tensor_copies`.
  - Prevents `gallocr` from holding all looped core layers' host-weight copies live across loop passes (cutting `-ub 256` CUDA compute buffer on `Inkling-2-Mini` from `6523.89 MiB` to `550.13 MiB`, removing the `-ub <= 300` OOM ceiling), re-enables sparse `sched_copy_experts()` on `LLM_ARCH_INKLING2_LOOP`, and ensures copy callbacks (including shared MoE cache slot maps) fire on every loop pass.
- **Physical-layer deduplication & visit-normalized LRU in MoE cache (`src/llama-moe-cache.cpp`):**
  - Deduplicates aliased virtual layers sharing the same `experts[0]` tensor via `phys_of[il]`, fixing 2x-3x host-expert overcounting and duplicate VRAM slot allocations on looped models (`25272 MiB` -> `12636 MiB` across 24 physical layers on `Inkling-2-Mini`).
  - Normalizes `moe_cache_lru` CRF decay and eviction age by per-layer `visits[il]` (number of virtual passes aliasing each physical layer; `1` for non-looped models), preventing looped core layers from suffering 3x faster decay and 3x inflated eviction age in the shared slot bank.
- **Hybrid-ISWA KV, Declarative Attention & Steering parity (`src/llama-memory-hybrid-iswa.{h,cpp}`, `src/llama-model.cpp`, `src/llama-graph.cpp`, `src/models/inkling2.cpp`):**
  - Forwards `type_k_swa` / `type_v_swa` (`-ctks` / `-ctvs`) and `seq_mask_set()` (`--declarative-attn`) through `llama_memory_hybrid_iswa`.
  - Wires Rademacher rotation signs (`self_k_signs`, `self_v_signs`, `self_k_signs_swa`, `self_v_signs_swa`) in `build_inp_mem_hybrid_iswa` and `build_inp_mem_hybrid_iswa_rel` so quantized KV caches (`q8_0`, `q4_0`) benefit from full sign-randomized Hadamard rotation.
  - Adds `build_cvec(cur, il)` at layer output in `inkling2.cpp` for control vector and `llama-sensory-forge` steering across all virtual layer slots.
- **Inkling2 graph & fused CUDA kernel optimizations (`src/models/inkling2.cpp`, `src/models/models.h`, `ggml/src/ggml-cuda/inkling2.{cu,cuh}`, `ggml/src/ggml-cuda/fusion.cu`):**
  - Changes `mix()` and fused `depth_mix_f32` output layout from `[Q, n_embd, T]` to `[n_embd, Q, T]` with `float4` vectorization, coalesced stores, zero SWA copies, and zero decode-time `ggml_cont` query slices (~240 `ggml_cont` ops eliminated per token).
  - Caches `ggml_pad(attn_rel_bias)` per physical layer (48 -> 24 pads per graph) and passes per-head `sinks` directly to FlashAttention on single-token decode (skipping 48 `[1025, 24]` bias subtractions per token).
  - Vectorizes `loop_ctrl_down_f32` (`float4`, 2 rank rows/block, halving `cur`/`msg` reads and RMS reductions) and adds `loop_ctrl_up_f32_fast` (shared gate cache, 8-thread sub-warps, coalesced 32-channel stores).
- **Modified files:** `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`, `src/llama-context.cpp`, `src/llama-graph.cpp`, `src/llama-memory-hybrid-iswa.h`, `src/llama-memory-hybrid-iswa.cpp`, `src/llama-model.cpp`, `src/llama-moe-cache.cpp`, `src/models/inkling2.cpp`, `src/models/models.h`.
