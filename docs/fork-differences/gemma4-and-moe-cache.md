# Gemma 4, Qwen 4 & MoE Cache (`--moe-cache-mib`) Optimizations

[Back to Fork Differences Index](../fork-differences.md)

Reduces per-token kernel launch overhead and KV/indexer VRAM in `gemma4.cpp` and `qwen4exp.cpp`, and improves hybrid GPU/CPU throughput when running offloaded MoE models with `--moe-cache-mib` and `--moe-cache-cpu-share`.

- **Gemma 4 graph optimizations (`src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`):**
  - Guarded `ggml_cont` on fused `wqkv` Q/K/V slices with `if (!ggml_is_contiguous(...))` so single-token decode avoids redundant copies on SWA layers with fused `attn_qkv.weight`.
  - Made `ffn_gate_inp.scale` optional (`TENSOR_NOT_REQUIRED`): GGUFs with `ffn_gate_inp.scale / sqrt(n_embd)` pre-folded into `ffn_gate_inp.weight` skip both `ggml_mul` and `ggml_scale`; unmodified GGUFs use the stock router scaling order to preserve bit-exact routing logits.
- **Qwen 4 & hybrid-indexer optimizations (`src/models/qwen4exp.cpp`, `src/models/glm5-next.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`):**
  - **Shared-expert GPU/CPU overlap:** Passes `ffn_shexp` into `build_moe_ffn()` as `gpu_overlap` across all 40 Qwen 4 layers so shared experts execute on GPU concurrently with CPU MoE cache misses (`+5.6%` decode, `+3.4%` 4k prefill on RTX 2070).
  - **`FWHT + SET_ROWS` fusion ordering:** Leaves `k_cur` and `v_cur` unexpanded until `cpy_k`/`cpy_v` in `build_attn_qsa()` so Hadamard rotation stays adjacent to `SET_ROWS` for `fwht_set_rows_cuda` fusion (`+2.7%` decode).
  - **Compact QSA `k-pool` storage:** Moves pooled indexer keys out of the full-length `mem_idx` cache into a separate compact `[idx_dim, (n_cells / kpool) + 1024]` GPU table with an O(1) free-list allocator and drops the per-step `pzero` + `ggml_concat` ops in `qwen4exp.cpp` and `glm5-next.cpp` (`-126.2 MiB` VRAM at 131k `q8_0`, `-237 MiB` in `f16`, bit-exact PPL).
  - **Indexer `q8_0` precision floor:** Keeps `mem_idx` `type_k` at minimum `GGML_TYPE_Q8_0` when `-ctk` uses lower-precision 4/5-bit types, cutting `-ctk q4_0 -ctv q4_0` Max KLD from `2.48` down to `1.09-1.28` while cutting total 131k KV+indexer VRAM to `933.8 MiB`.
- **MoE cache improvements (`src/llama-moe-cache.{h,cpp}`, `ggml/src/ggml-cuda/internal-ops.cu`, `src/llama-graph.{h,cpp}`):**
  - **Dynamic prefill batch cap:** Replaces the fixed `max_batch = 32` lookup limit in `get_slot_map()` with `min(max_batch, max(8, slots_per_layer * 2 / n_expert_used))`, preventing medium prompt prefills (e.g. 9-32 tokens) from thrashing a small VRAM cache while keeping single-token decode and speculative verification (`n_tokens <= 8`) cached.
  - **TinyLFU 1-hit-wonder admission filter:** When the cache is full and a CPU fallback path is active (`carry != nullptr`), both host `moe_cache_lru::plan()` and CUDA `cache_assign` route first-seen cold misses (`CRF <= 1.0001f`) straight to CPU instead of evicting warmer cached experts (`+7.1%` decode, `+3.83%` hit rate, `-13.4%` PCIe uploads on Qwen 4).
  - **Pinned host buffers:** Allocates `slot_map`, `cpu_map`, and D2H `selected_experts` ID readback in pinned device host memory (`ggml_backend_dev_host_buffer_type`) when supported.
  - **GPU/CPU shared-MLP overlap:** Adds an optional `gpu_overlap` tensor parameter to `build_moe_ffn()` and `llama_moe_cache::build_experts()` used by both `gemma4.cpp` and `qwen4exp.cpp`.
- **Modified files:** `ggml/src/ggml-cuda/internal-ops.cu`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-memory-hybrid-idx.h`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`, `src/models/qwen4exp.cpp`, `src/models/glm5-next.cpp`.
