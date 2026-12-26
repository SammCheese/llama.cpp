# Gemma 4 Graph & MoE Cache (`--moe-cache-mib`) Optimizations

[Back to Fork Differences Index](../fork-differences.md)

Reduces per-token kernel launch overhead in `gemma4.cpp` and improves hybrid GPU/CPU throughput when running offloaded MoE models with `--moe-cache-mib` and `--moe-cache-cpu-share`.

- **Gemma 4 graph optimizations (`src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`):**
  - Guarded `ggml_cont` on fused `wqkv` Q/K/V slices with `if (!ggml_is_contiguous(...))` so single-token decode avoids redundant copies on SWA layers with fused `attn_qkv.weight`.
  - Made `ffn_gate_inp.scale` optional (`TENSOR_NOT_REQUIRED`): GGUFs with `ffn_gate_inp.scale / sqrt(n_embd)` pre-folded into `ffn_gate_inp.weight` skip both `ggml_mul` and `ggml_scale`; unmodified GGUFs use the stock router scaling order to preserve bit-exact routing logits.
- **MoE cache improvements (`src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`):**
  - **Dynamic prefill batch cap:** Replaces the fixed `max_batch = 32` lookup limit in `get_slot_map()` with `min(max_batch, max(8, slots_per_layer * 2 / n_expert_used))`, preventing medium prompt prefills (e.g. 9-32 tokens) from thrashing a small VRAM cache while keeping single-token decode and speculative verification (`n_tokens <= 8`) cached.
  - **Pinned host buffers:** Allocates `slot_map`, `cpu_map`, and D2H `selected_experts` ID readback in pinned device host memory (`ggml_backend_dev_host_buffer_type`) when supported.
  - **GPU/CPU shared-MLP overlap:** Adds an optional `gpu_overlap` tensor parameter to `build_moe_ffn()` and `llama_moe_cache::build_experts()`. `gemma4.cpp` passes the dense shared MLP (`cur_mlp`) so it executes in the GPU cached-experts split concurrently with CPU-computed MoE cache misses.
- **Modified files:** `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`.
