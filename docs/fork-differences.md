# Differences From Upstream `ggml-org/llama.cpp`

> **AI Disclaimer:** The fork-specific features, tooling, and documentation described in this document were largely written and iterated on with AI assistance. They are experimental extensions built for personal research and local inference workflows.

This fork (`SammCheese/llama.cpp`) tracks upstream `ggml-org/llama.cpp` and adds twenty-two groups of extensions:

1. **Compact K=V Global KV Cache for Gemma 4 & Gemma 4 Assistant**
2. **Independent SWA KV Cache Types (`-ctks` / `-ctvs`) & Quantized KV Rotation Defaults**
3. **Declarative Attention Dynamic KV Chunk Masking (`--declarative-attn`)**
4. **Extended Control Vector (`cvec`) Steering Engine & Live Bridge C APIs**
5. **Native `llama-sensory-forge` Control Vector Harvester & Optimizer Tool**
6. **Gemma 4 Graph & MoE Cache (`--moe-cache-mib`) Optimizations**
7. **Parallel Multi-Branch Layer Execution (`--parallel-layers`) for Gemma 4**
8. **Sparse DoLa (Decoding by Contrasting Layers, `--dola-layers`) for Gemma 4**
9. **Anti-Redundancy & Adaptive-K MoE Routing (`--moe-diversity`, `--moe-adaptive-k`, `--moe-adaptive-p`)**
10. **Entropy-Gated MTP Lookahead Mini-Beam (`--mtp-beam-width`)**
11. **Looped-MoE & Inkling2-Loop Engine Optimizations**
12. **CUDA Inference & Transfer Optimizations**
13. **ADHD Inference & Sampling Mode (`--adhd`)**
14. **Partial `mmproj` Offloading & Zero-Idle-VRAM GPU Streaming (`--mmproj-gpu-layers`, `--mmproj-ot`, `--mmproj-stream`)**
15. **Partial CPU KV Cache Offloading (`-nckv` / `--n-cpu-kv`)**
16. **MoE Cache Prefill VRAM Borrowing (`--moe-cache-borrow`) & Physical P-Core Pinning (`-cpc` / `--cpu-p-cores`)**
17. **Dense Model Partial-Offload, Async H2D Streaming, `CPU_REPACK` GPU Unpack & Prefill VRAM Borrowing (`--dense-borrow`)**
18. **Visual Grounding: PAI Attention Boost (`--vision-attn-bias`), SWA Image Pinning (`--vision-swa-pin`) & 1-Pass Batched VCD (`--vision-vcd-alpha`)**
19. **Smooth Sampling (`--smoothing-factor`, Kalomaze `smooth-sampling-v1`)**
20. **GGUF Tensor Alignment & Metadata-Only First Split (`--alignment`, `--no-tensor-first-split`)**
21. **`gguf-refine` Patches: CUDA GPU Weight Quantizer, `--load-mode dio+map`, Parallel MoE `imatrix`, `--tokens-file` & `--target-tie-experts`**
22. **Attention Matching KV-Cache Compaction (`--kv-compact`)**

---

## 1. Compact K=V Global KV Cache (Gemma 4 & Gemma 4 Assistant)

Gemma 4 global attention layers share K and V projections (`wv == nullptr`) and apply partial RoPE only to a quarter of the head dimensions (`n_rot = n_embd_head_k_full / 4`, e.g. 128 of 512 dimensions), leaving the remaining 384 dimensions unrotated and identical between K and V.

- **What changed:** Instead of storing separate full K and V cache tensors (`2 x 512 = 1024` values per KV head), global layers pack `[K_rot | V_unrot | V_rot]` (`512 + 128 = 640` values per KV head) into a single compact KV buffer (~37.5% global KV memory reduction).
  - `K` views `[0..511]` (`[K_rot | V_unrot]`), and `V` views `[128..639]` (`[V_unrot | V_rot]`), sharing the unrotated middle slice directly in memory.
  - Queries and attention outputs are permuted around attention so the mathematical result matches standard attention; unrotated query channels are scaled by `attn_k_norm` in FP32 while keeping `kq_scale = f_attention_scale` exact.
- **Pre-permuted zero-overhead fast path (`*.attention.compact_kv_prepermuted`):**
  - Optional GGUF boolean key (`LLM_KV_ATTENTION_COMPACT_KV_PREPERMUTED`, e.g. `gemma4.attention.compact_kv_prepermuted` / `gemma4-assistant.attention.compact_kv_prepermuted`) for GGUFs whose global `wq`/`wk` rows and `wo` columns are pre-permuted so rotated channels occupy `[0..n_rot-1]`.
  - Eliminates all runtime Q and O permute `ggml_concat` ops, reduces KV packing to a single `ggml_concat(K_pos, Vcur[0..n_rot-1])`, makes `rope_freqs.weight` optional, and computes exact equivalent RoPE frequencies in `get_rope_params()` via `n_rot = n_embd_head_k_eq_v_rot` and `freq_base = powf(freq_base, n_rot / d_head)`.
- **CUDA / ROCm FlashAttention support:** `ggml/src/ggml-cuda/fattn-common.cuh` detects overlapping offset K/V views (`ggml_cuda_fattn_is_overlapping_kv_view`) so quantized KV caches dequantize the compact buffer once into FP16 scratch space instead of duplicating K and V.
- **Vulkan FlashAttention support:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` and `flash_attn{,_cm1,_cm1_flip,_cm2}.comp` pack misaligned K/V block offsets into `mask_n_head_log2` so quantized compact K=V caches (whose V view starts at non-power-of-two byte offsets like 136 B for `Q8_0` or 72 B for `Q4_0`) stay on GPU instead of falling back to CPU, and dequantize/copy overlapping compact KV views in a single pass during prefill (`use_dequant_kv`).
- **Gemma 4 Assistant support:** `src/models/gemma4-assistant.cpp` applies the matching query/output permutation (or the zero-permute fast path when `compact_kv_prepermuted` is set) when cross-attending against a compact Gemma 4 global KV cache.
- **Activation:** Automatic for compatible Gemma 4 models (`wv == nullptr && wqkv == nullptr`, and either `rope_freqs != nullptr` or `compact_kv_prepermuted == true` on global layers). Set `LLAMA_KV_COMPACT_DISABLE=1` to disable on unpermuted models.
- **Modified files:** `src/llama-arch.h`, `src/llama-arch.cpp`, `src/llama-hparams.h`, `src/llama-model.h`, `src/llama-model.cpp`, `src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.h`, `src/llama-kv-cache-iswa.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `ggml/src/ggml-cuda/fattn-common.cuh`.

---

## 2. Independent SWA KV Cache Types (`-ctks` / `-ctvs`) & Quantized KV Rotation Defaults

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
- **Files & tests:** `common/declarative-attn.h`, `common/declarative-attn.cpp`, `tools/server/server-context.cpp`, `src/llama-memory.h`, `src/llama-kv-cells.h`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.h`, `src/llama-kv-cache-iswa.cpp`, `src/llama-memory-hybrid-iswa.h`, `src/llama-memory-hybrid-iswa.cpp`, `src/llama-context.cpp`, `tests/test-declarative-attn.cpp`.

---

## 4. Extended Control Vector (`cvec`) Engine & Live Steering C APIs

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

---

## 5. `llama-sensory-forge` Tool

Adds a standalone C++ tool (`tools/sensory-forge/`) for harvesting, auditing, scrubbing, orthogonalizing, combining, and causally optimizing GGUF control vectors directly on `llama.cpp` without Python dependencies.

- See [tools/sensory-forge/README.md](../tools/sensory-forge/README.md) for full documentation, examples, and CLI reference.
- **Added files:** `tools/sensory-forge/CMakeLists.txt`, `tools/sensory-forge/sensory-forge.cpp`, `tools/sensory-forge/README.md`, wired into `tools/CMakeLists.txt`.

---

## 6. Gemma 4 Graph & MoE Cache (`--moe-cache-mib`) Optimizations

Reduces per-token kernel launch overhead in `gemma4.cpp` and improves hybrid GPU/CPU throughput when running offloaded MoE models with `--moe-cache-mib` and `--moe-cache-cpu-share`.

- **Gemma 4 graph optimizations (`src/models/gemma4.cpp`, `src/models/gemma4-assistant.cpp`):**
  - Guarded `ggml_cont` on fused `wqkv` Q/K/V slices with `if (!ggml_is_contiguous(...))` so single-token decode avoids redundant copies on SWA layers with fused `attn_qkv.weight`.
  - Made `ffn_gate_inp.scale` optional (`TENSOR_NOT_REQUIRED`): GGUFs with `ffn_gate_inp.scale / sqrt(n_embd)` pre-folded into `ffn_gate_inp.weight` skip both `ggml_mul` and `ggml_scale`; unmodified GGUFs use the stock router scaling order to preserve bit-exact routing logits.
- **MoE cache improvements (`src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`):**
  - **Dynamic prefill batch cap:** Replaces the fixed `max_batch = 32` lookup limit in `get_slot_map()` with `min(max_batch, max(8, slots_per_layer * 2 / n_expert_used))`, preventing medium prompt prefills (e.g. 9-32 tokens) from thrashing a small VRAM cache while keeping single-token decode and speculative verification (`n_tokens <= 8`) cached.
  - **Pinned host buffers:** Allocates `slot_map`, `cpu_map`, and D2H `selected_experts` ID readback in pinned device host memory (`ggml_backend_dev_host_buffer_type`) when supported.
  - **GPU/CPU shared-MLP overlap:** Adds an optional `gpu_overlap` tensor parameter to `build_moe_ffn()` and `llama_moe_cache::build_experts()`. `gemma4.cpp` passes the dense shared MLP (`cur_mlp`) so it executes in the GPU cached-experts split concurrently with CPU-computed MoE cache misses.
- **Modified files:** `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`.

---

## 7. Parallel Multi-Branch Layer Execution (`--parallel-layers`)

Forks a configurable contiguous range of Gemma 4 layers (`il_start..il_end`) into `B` parallel streams on decode (`n_tokens * B <= 8`), lets each stream run independent attention queries and MoE expert routing in a single batched pass, and recombines them with a norm-preserving merge before continuing to `il_end + 1`.

- **How it works (`src/models/gemma4.cpp`):**
  - Branch `0` runs as an unperturbed anchor stream and writes its `K/V` to the KV cache normally (zero extra KV memory or KV collisions).
  - Explorer branches (`1..B-1`) can each be assigned an optional per-layer control vector GGUF (`--parallel-cvec FILE[:SCALE]`), applied norm-preserving at every layer in `il_start..il_end`.
  - Any explorer branch without an assigned `cvec` automatically falls back to a deterministic, Gram-Schmidt-orthogonalized hypersphere perturbation seeded from `--parallel-seed` (scaled relative to `||h||` via `--parallel-noise-scale`, either fixed per branch or re-seeded every step with `--parallel-noise-dynamic`).
  - After `il_end`, all `B` branches merge via `normalize(w0 * b0 + sum(wb * bi)) * ||b0||`. Setting `--parallel-repeats R > 1` loops the fork-merge block `R` times with residual damping (`--parallel-repeat-alpha`), restoring entry norm `||h_before||` between repeats.
- **New CLI options & environment variables:**
  - `--parallel-layers START-END` (`LLAMA_ARG_PARALLEL_LAYERS`) - inclusive layer range to run in parallel (disabled by default).
  - `--parallel-branches N` (`LLAMA_ARG_PARALLEL_BRANCHES`) - number of parallel streams, `2..8` (default: `3`).
  - `--parallel-repeats N` (`LLAMA_ARG_PARALLEL_REPEATS`) - how many times to repeat the parallel block, `1..8` (default: `1`).
  - `--parallel-seed S` (`LLAMA_ARG_PARALLEL_SEED`) - base RNG seed for unsteered branches (default: `42`).
  - `--parallel-noise-scale F` (`LLAMA_ARG_PARALLEL_NOISE_SCALE`) - relative hypersphere perturbation scale for seeded branches (default: `0.05`).
  - `--parallel-noise-dynamic` (`LLAMA_ARG_PARALLEL_NOISE_DYNAMIC`) - re-seed orthogonal branch perturbations every token step (default: disabled / fixed subspace per branch).
  - `--parallel-anchor-weight F` (`LLAMA_ARG_PARALLEL_ANCHOR_WEIGHT`) - anchor branch 0 merge weight in `[0, 1]` (default: `0.50`).
  - `--parallel-repeat-alpha F` (`LLAMA_ARG_PARALLEL_REPEAT_ALPHA`) - residual damping between repeats when `repeats > 1` (default: `0.50`).
  - `--parallel-cvec FNAME[:SCALE]` - repeatable optional control vector GGUF assigned to explorer branches `1, 2, ...` (unassigned branches fall back to seeded orthogonal exploration).
- **New C API (`include/llama.h`):**
  - `llama_context_params::{parallel_layer_start, parallel_layer_end, parallel_n_branches, parallel_n_repeats, parallel_seed, parallel_noise_scale, parallel_anchor_weight, parallel_repeat_alpha, parallel_noise_dynamic}`
  - `LLAMA_API int32_t llama_set_parallel_branch_cvec(struct llama_context * ctx, int32_t branch_idx, const float * data, size_t len, int32_t n_embd);`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.

---

## 8. Sparse DoLa (Decoding by Contrasting Layers, `--dola-layers`)

Contrasts final-layer logits against dynamically selected premature layers inside the Gemma 4 graph using only the top-K candidate rows of `lm_head`, avoiding full-vocabulary early-exit projections and preserving CUDA graph reuse.

- **How it works (`src/models/gemma4.cpp`, `src/llama-context.cpp`):**
  - Captures up to 6 evenly spaced premature residual states from `dola_layer_start..dola_layer_end` (active when `1 <= n_outputs <= 8`).
  - Selects the top-K final candidate token IDs via `ggml_top_k`, gathers only those K rows of `output.weight`, projects the stacked `output_norm`-normalized premature states onto those K candidates with Gemma 4 final logit softcapping, and outputs `[K, M, n_outputs]`.
  - In `llama_context::decode()`, picks the premature layer with maximum Jensen-Shannon divergence from the final layer on the top-K support and adjusts plausible candidates (`p >= dola_min_p * p_max`) via `logit += dola_alpha * (log P_final - log P_early)`. Setting `--dola-alpha 0` is an exact identity.
- **New CLI options & environment variables:**
  - `--dola-layers START-END` (`LLAMA_ARG_DOLA_LAYERS`) - inclusive premature layer range (e.g. `18-24` or `22`; disabled by default).
  - `--dola-alpha F` (`LLAMA_ARG_DOLA_ALPHA`) - contrast strength `>= 0.0` (default: `0.50`).
  - `--dola-min-p F` (`LLAMA_ARG_DOLA_MIN_P`) - adaptive plausibility threshold in `[0.0, 1.0]` (default: `0.10`).
  - `--dola-top-k N` (`LLAMA_ARG_DOLA_TOP_K`) - number of top candidate rows projected per premature layer, `8..256` (default: `64`).
- **New C API (`include/llama.h`):**
  - `llama_context_params::{dola_layer_start, dola_layer_end, dola_top_k, dola_alpha, dola_min_p}`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/gemma4.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.

---

## 9. Anti-Redundancy & Adaptive-K MoE Routing

Extends `llm_graph_context::build_moe_ffn()` for any MoE architecture to reduce redundant expert selection and adapt active expert count per token based on router probability mass, fully in-graph with zero CUDA-graph breaks.

- **Anti-redundancy router selection (`--moe-diversity`):**
  - Lazily precomputes each layer's `[n_expert, n_expert]` positive router-weight cosine similarity matrix (`S[i, j] = lambda * max(0, cos(r_i, r_j))`, diagonal `1e6`) when `moe_diversity > 0`.
  - Runs greedy MMR selection on normalized router probabilities (always preserving the top-1 expert, penalizing redundant neighbors for slots `2..K`), then weights the chosen experts using their true unpenalized softmax probabilities.
- **Adaptive-K routing (`--moe-adaptive-k`, `--moe-adaptive-p`):**
  - `--moe-adaptive-k N` overrides the maximum active experts per layer (e.g. `10` or `12` on Gemma 4's 128-expert MoE, with matching `llama_moe_cache` buffer sizing).
  - `--moe-adaptive-p F` applies a strictly lower-triangular prefix-sum mask (`ggml_mul_mat` + `ggml_step`) that always keeps at least `K_min = min(4, K_max)` experts and zeroes excess tail experts once cumulative router mass reaches `F`, renormalizing the active subset.
- **New CLI options & environment variables:**
  - `--moe-diversity F` (`LLAMA_ARG_MOE_DIVERSITY`) - anti-redundancy penalty `lambda >= 0.0` (default: `0.0`).
  - `--moe-adaptive-k N` (`LLAMA_ARG_MOE_ADAPTIVE_K`) - max active experts per layer, `0` = model default, `1..32` (default: `0`).
  - `--moe-adaptive-p F` (`LLAMA_ARG_MOE_ADAPTIVE_P`) - cumulative probability mass threshold in `[0.0, 1.0)` (default: `0.0`).
- **New C API (`include/llama.h`):**
  - `llama_context_params::{moe_diversity, moe_adaptive_k, moe_adaptive_p}`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.

---

## 10. Entropy-Gated MTP Lookahead Mini-Beam (`--mtp-beam-width`)

Extends `llama-speculative-simple` (`--spec-type draft-mtp`) so easy, low-entropy tokens decode at full MTP speculative speed while high-entropy fork tokens trigger a target-verified lookahead mini-beam using the MTP assistant model.

- **How it works (`examples/speculative-simple/speculative-simple.cpp`):**
  - Computes next-token Shannon entropy `H` and top-W plausible candidate tokens (`p >= mtp_beam_min_p * p_max`) from target logits.
  - When `H < mtp_beam_entropy` or fewer than 2 candidates qualify, runs standard fast MTP draft acceptance with zero overhead.
  - At high-entropy forks (`H >= mtp_beam_entropy`), snapshots the target's `h_nextn` hidden state, trims the KV cache to `pos_fork`, uses the MTP assistant (`ctx_dft`) to draft `D` continuation tokens for each competing branch, scores all `W` full `[candidate, continuation...]` paths with the real target model, rolls back temporary KV entries, and commits the highest mean log-probability branch.
- **New CLI options & environment variables:**
  - `--mtp-beam-width N` (`LLAMA_ARG_MTP_BEAM_WIDTH`) - beam width `1` = disabled, `2..4` = active (default: `1`).
  - `--mtp-beam-depth N` (`LLAMA_ARG_MTP_BEAM_DEPTH`) - MTP lookahead continuation tokens per branch, `1..4` (default: `2`).
  - `--mtp-beam-entropy F` (`LLAMA_ARG_MTP_BEAM_ENTROPY`) - minimum Shannon entropy in nats to trigger beam (default: `0.75`).
  - `--mtp-beam-min-p F` (`LLAMA_ARG_MTP_BEAM_MIN_P`) - minimum candidate probability relative to top-1 prob (default: `0.15`).
- **Modified files:** `common/common.h`, `common/arg.cpp`, `examples/speculative-simple/speculative-simple.cpp`.

---

## 11. Looped-MoE & Inkling2-Loop Engine Optimizations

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

---

## 12. CUDA Inference & Transfer Optimizations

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

---

## 13. ADHD Inference & Sampling Mode (`--adhd`, `--adhd-safe`)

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

---

## 14. Partial `mmproj` Offloading & Zero-Idle-VRAM GPU Streaming

Replaces `tools/mtmd`'s all-or-nothing GPU/CPU projector placement with multi-buffer per-layer / per-tensor weight offloading and a zero-idle-VRAM pinned-host streaming mode.

- **Multi-buffer `mtmd_model` placement (`tools/mtmd/mtmd-model.{h,cpp}`):**
  - Replaces the single `ctx_data`/`buf` in `mtmd_model` with per-buffer-type contexts and buffers (`ctxs_data`, `bufs`, `mtmd_model_buft_policy`), tracking per-device weight memory in `mem_weights` so `mtmd_get_memory_usage()` and `--fit` reflect partial GPU splits accurately.
  - Supports block-level offloading (`--mmproj-gpu-layers N`, routing `*.blk.<il>.*` with `il < N` to GPU and remaining layers to host) and arbitrary regex overrides (`--mmproj-ot PATTERN=BUFT`, reusing `-ot` syntax, e.g. `--mmproj-ot "v\.position_embd=CPU"` to offload large lookup tables).
  - Automatically disables `op_offload` on `mtmd_backends` during static partial offloading so CPU-assigned layers execute on CPU instead of being silently copied back into the GPU compute buffer.
- **Zero-idle-VRAM per-op GPU streaming (`tools/mtmd/mtmd-subcontext.{h,cpp}`, `tools/mtmd/mtmd.cpp`):**
  - `--mmproj-stream` allocates non-GPU-resident `mmproj` weights in pinned host RAM (`CUDA_Host` via `ggml_backend_dev_host_buffer_type`, falling back to plain `CPU` if pinned allocation fails), defaulting `--mmproj-gpu-layers` to `0` when unspecified (combinable with `--mmproj-gpu-layers N` for hybrid resident + streamed execution).
  - Keeps `op_offload = true` so `ggml_backend_sched` automatically splits per host weight tensor on GPU, DMA-streaming one matrix at a time onto CUDA Tensor Cores and reusing a single small staging slab across all layers.
  - Releases the temporary GPU compute buffer (`mtmd_backends::release_compute()`) immediately after warmup and after the outermost `encode()` returns (keeping `audio_preproc->mel_config.sched` synced), reducing idle VRAM to `0 MiB` between media inputs while preserving near-full GPU encode speed (`Gemma4-26B` `mmproj-gemma4-26b-F16.gguf`: `375 ms` encode vs `248 ms` Full GPU and `3948 ms` CPU-only, with `0 MiB` idle VRAM vs `1288 MiB` Full GPU).
- **New CLI options & environment variables (`common/common.h`, `common/arg.cpp`):**
  - `--mmproj-gpu-layers N` (`LLAMA_ARG_MMPROJ_GPU_LAYERS`) - number of `mmproj` blocks to keep on GPU (`-1` = all, `0` = none).
  - `--mmproj-ot, --mmproj-override-tensor <PATTERN>=<BUFT>` (`LLAMA_ARG_MMPROJ_TENSOR_OVERRIDE`) - regex buffer overrides for `mmproj` tensors.
  - `--mmproj-stream` / `--no-mmproj-stream` (`LLAMA_ARG_MMPROJ_STREAM`) - stream host-resident `mmproj` weights onto GPU and release GPU compute buffers when idle.
- **New C API fields (`tools/mtmd/mtmd.h`):**
  - `mtmd_context_params::{n_gpu_layers, tensor_buft_overrides, stream}`
- **Modified files:** `tools/mtmd/mtmd.h`, `tools/mtmd/mtmd.cpp`, `tools/mtmd/mtmd-model.h`, `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/mtmd-subcontext.h`, `tools/mtmd/mtmd-subcontext.cpp`, `tools/mtmd/mtmd-cli.cpp`, `tools/server/server-context.cpp`, `tools/tts/tts.cpp`, `common/common.h`, `common/arg.cpp`.

---

## 15. Partial CPU KV Cache Offloading (`-nckv` / `--n-cpu-kv`)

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

---

## 16. MoE Cache Prefill VRAM Borrowing (`--moe-cache-borrow`) & Physical P-Core Pinning (`-cpc` / `--cpu-p-cores`)

Two low-VRAM and hybrid-CPU throughput optimizations inspired by Strata's engine design, targeting large-prompt prefill speed alongside `--moe-cache-mib` and CPU MoE miss computation on hybrid Intel/ARM/SMT processors.

- **MoE cache VRAM borrowing during prefill (`src/llama-moe-cache.{h,cpp}`, `src/llama-context.cpp`):**
  - When `--moe-cache-borrow` is enabled alongside `--moe-cache-mib`, `llama_context::sched_reserve()` reserves only the small decode compute buffer (`n_tokens <= moe_cache->max_cached_tokens()`, e.g. `~25 MiB` instead of `550-2200 MiB`), leaving more VRAM for hot decode experts and allowing large `-b 2048 -ub 2048` prefill chunks without OOMing small GPUs.
  - When a large prefill ubatch arrives (`ubatch.n_tokens > moe_cache->max_cached_tokens()`), `llama_context::process_ubatch()` syncs the scheduler, calls `llama_moe_cache::borrow_release()` to free the device cache bank while keeping host slot maps and `moe_cache_lru` intact, and lets `ggml_backend_sched` allocate the large prefill compute buffer inside the freed VRAM.
  - On return to decode (`ubatch.n_tokens <= max_cached_tokens()`), it frees the large prefill compute buffer first, restores the MoE cache bank via `llama_moe_cache::borrow_restore()`, and warm-refills previously occupied LRU slots via batched async transfers (`ggml_backend_tensor_set_batch_async` or direct I/O) so multi-turn chats stay warm. Short follow-up turns (`<= max_cached_tokens()`) never borrow or evict.
  - Measured on an RTX 2070 (8 GB) with `Gemma4-26B-A4B` (`-cmoe --moe-cache-mib 4200 --moe-cache-cpu-share 0.85`): prefill rises from `398.5 t/s` (`-ub 512`) to `667.0 t/s` (`-ub 2048`, +67% at 8K tokens; `379.1` -> `581.3 t/s`, +53% at 3.5K tokens) while cutting startup compute VRAM from `556.8 MiB` to `25.0 MiB`.
- **Physical P-core detection & thread confinement (`common/common.{h,cpp}`, `common/arg.cpp`):**
  - Adds `common_cpu_get_p_cores()` and `common_cpu_apply_p_cores()` using `GetLogicalProcessorInformationEx(RelationProcessorCore)` (`EfficiencyClass` + primary logical processor per core) on Windows and `/sys/devices/cpu_core/cpus` / `cpu_capacity` / `CPUID 0x1A` + `(physical_package_id, core_id)` SMT deduplication on Linux.
  - Upgrades Windows `common_cpu_get_num_math()` to return the true physical P-core count instead of mixing in E-cores.
  - `-cpc` / `--cpu-p-cores` (`LLAMA_ARG_CPU_P_CORES`) confines `ggml`'s CPU worker mask to physical P-cores only (excluding E-cores and SMT siblings while keeping `strict_cpu = false` so workers avoid lockstep stalls around OS/driver interrupts; combine with `--cpu-strict 1` for 1-to-1 pinning).
- **New CLI options & environment variables:**
  - `--moe-cache-borrow` (`LLAMA_ARG_MOE_CACHE_BORROW`) - borrow `--moe-cache-mib` VRAM during large prefills and warm-restore for decode (default: disabled).
  - `-cpc, --cpu-p-cores` (`LLAMA_ARG_CPU_P_CORES`) - restrict CPU threads to physical performance cores (default: disabled).
- **New C API fields (`include/llama.h`):**
  - `llama_context_params::moe_cache_borrow` (default `false`)
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.

---

## 17. Dense Model Partial-Offload, Async H2D Streaming, `CPU_REPACK` GPU Unpack & Prefill VRAM Borrowing (`--dense-borrow`)

Optimizes large dense models running with partial GPU offloading (e.g. `Gemma4-31B-Q4_K_M`, 17.39 GiB on an 8 GiB RTX 2070 + i7-9700) across default `-lm auto`, `-lm none`, `--no-host` (`CPU_REPACK`), `--fit`, and speculative decoding.

- **KV-rotation `op_offload` split-fragmentation fix (`ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-backend.cpp`):**
  - Guards per-head elementwise ops (`MUL`/`ADD` with `ne[0] <= 512`) and small square F32 rotation matrices (`ne[0] == ne[1] <= 512`) in `ggml_backend_cuda_device_offload_op()` with a higher row threshold (`max(512, 16 * min_batch_size)`), preventing `n_head` on `tg=1` from triggering `op_offload` and dragging CPU attention + KV cache onto GPU.
  - Skips cross-backend weight split breaks in `ggml_backend_sched_split_graph()` for tiny `< 1 MiB` weights (norms, biases, scales) so `RMS_NORM+MUL` fusions stay intact. Reduces `Gemma4-31B` decode splits from `363` to `2` and prefill splits from `1032` to `448`.
- **In-place host weight pinning & double-buffered async H2D weight streaming (`ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-moe-cache.{h,cpp}`, `src/llama-context.{h,cpp}`):**
  - Adds `ggml_backend_i::{prefetch_tensor_async, prefetch_tensor_wait, prefetch_record_ready}` backed by a dedicated non-blocking CUDA H2D stream with ping-pong events (`ready_events[2]` / `done_events[2]`).
  - Hoists `split[i+1]`'s eligible non-view host weights (`>= 1 MiB`) before `split[i]`'s nodes in `graph_copy` so `gallocr` allocates them disjointly, overlapping next-split PCIe H2D DMA with current-split GPU compute.
  - Exposes `llama_host_pins` (sharing `moe_cache_pins`'s refcounted table and safe RAM budget) to page-lock mmap'd dense host weights in place under default `-lm auto` and whole `CPU_REPACK` buffers under `--no-host`.
  - Uses async `set_tensor_async` without host sync for immutable host weights on stream 0.
- **`CPU_REPACK` GPU un-repack-on-stream & AVX2 `Q6_K` 8x8 repacking (`ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-cpu/repack.cpp`, `ggml/src/ggml-cpu/arch-fallback.h`, `ggml/src/ggml-cpu/arch/x86/repack.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-backend.cpp`):**
  - Implements AVX2 `ggml_gemv_q6_K_8x8_q8_K` and 4-row `ggml_gemm_q6_K_8x8_q8_K` for x86_64 so `Q6_K` matrices (such as `ffn_down` and `token_embd`/`output`) join `Q4_K` in `CPU_REPACK`.
  - Adds `ggml_backend_buffer_i::get_repack_layout` and `ggml_backend_i::{supports_repack_layout, set_repacked_tensor_async}` with CUDA on-stream un-repack kernels for `Q4_K_8x8`, `Q6_K_8x8`, `Q4_0_8x8`, and `IQ4_NL_8x8` using a per-context staging buffer, allowing `CPU_REPACK` weights (`--no-host`) to stream over PCIe and run on GPU Tensor Cores during prefill (`pp512`: `14.56 -> 194.10 t/s`, `13.3x`) while keeping fast repacked AVX2 execution for decode and small speculative batches.
  - Caps `CPU_REPACK` buffer `get_max_size` at `2 GiB` on tensor boundaries for clean whole-buffer host pinning.
- **Dense boundary-layer splitting in `--fit` (`common/fit.cpp`):**
  - Extends `llama-fit-params` / `--fit` to pack a partial boundary layer for dense models (`n_expert == 0`), placing the partial layer at the CPU/GPU boundary (`il0`) and trying `ffn_down` -> `ffn_up` -> `ffn_gate` CPU overrides instead of leaving hundreds of MiB of spare VRAM unused (e.g. `Gemma4-31B` `-c 8192`: `-ngl 15` -> `-ngl 16 -ot "blk\.45\.ffn_down.*=CPU"`).
- **Dense prefill VRAM borrowing (`--dense-borrow` / `llama_dense_cache`):**
  - When `--dense-borrow` is enabled, `llama_context::sched_reserve()` reserves only the decode compute buffer (`n_seqs` tokens instead of full `-ub`), allowing `llama_dense_cache` to cache extra CPU-resident dense FFN tensors (`ffn_down`, `ffn_up`, `ffn_gate`) in spare/borrowed GPU VRAM (leaving a `256 MiB` reserve margin).
  - On large prefill ubatches (`ubatch.n_tokens > 15`), `process_ubatch()` releases the cached VRAM bank so large `-b 2048 -ub 2048` prefills run without OOM (`273.68 t/s` on `Gemma4-31B`, vs `2239.67 MiB` compute buffer OOMing without borrow), then frees the prefill compute buffer and restores the cached FFN tensors (`~1.11 GiB` in `130.6 ms`) via `ggml_backend_tensor_copy_weight_async` (supporting both host and `CPU_REPACK` weights) for `+6.7%` to `+7.9%` faster decode (`2.03 -> 2.19 t/s`).
- **Adaptive `op_offload` batch thresholds (`ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-backend.cpp`):**
  - Lowers CUDA's default `GGML_OP_OFFLOAD_MIN_BATCH` from `32` to `16` for non-repacked host weights (measured `1.48x-2.42x` faster at `pp16..pp31`), while keeping `CPU_REPACK` weights on fast AVX2 CPU below `24` tokens unless `GGML_OP_OFFLOAD_MIN_BATCH` is explicitly set.
- **Measured summary on RTX 2070 (8 GiB) + i7-9700 (`Gemma4-31B-Q4_K_M`, `-ngl 15 -fa 1 -ctk q8_0 -ctv q8_0`):**
  - Default `-lm auto`: `pp512` `90.77 -> 226.39 t/s` (`2.49x`), `pp256` `110.37 -> 141.24 t/s`, `tg16` `1.89 -> 2.19 t/s` (`+15.9%`).
  - `-lm none --no-host 0`: `pp512` `175.48 -> 244.15 t/s` (`+39.1%`), `pp256` `111.29 -> 155.56 t/s`, `tg16` `1.96 -> 2.11 t/s`.
  - `-lm none --no-host 1` (`CPU_REPACK`): `pp512` `14.56 -> 194.10 t/s` (`13.3x`), `pp256` `15.04 -> 118.10 t/s` (`7.85x`), `tg16` `1.98 -> 2.08 t/s`.
  - `--dense-borrow -b 2048 -ub 2048`: `pp614` `187.07 -> 273.68 t/s` (`+46.3%`), `tg` `2.03 -> 2.16-2.19 t/s` (`+6.7-7.9%`); with zero-VRAM `--spec-type ngram-mod --spec-draft-n-max 8` on C++ code editing: `2.3 -> 10.5 t/s` (`4.57x` lossless).
- **New CLI options & environment variables:**
  - `--dense-borrow` (`LLAMA_ARG_DENSE_BORROW`) - borrow large prefill compute VRAM to cache extra CPU-resident dense FFN tensors on GPU during decode (default: disabled).
- **New C API fields / functions:**
  - `llama_context_params::dense_borrow` (`include/llama.h`, default `false`)
  - `ggml_backend_tensor_copy_weight_async` (`ggml/include/ggml-backend.h`)
- **Modified files:** `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cpu/repack.cpp`, `ggml/src/ggml-cpu/arch-fallback.h`, `ggml/src/ggml-cpu/arch/x86/repack.cpp`, `include/llama.h`, `src/llama-cparams.h`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`, `common/fit.cpp`.

---

## 18. Visual Grounding: PAI Attention Boost, SWA Image Pinning & 1-Pass Batched VCD

Engine-level anti-confabulation and visual grounding extensions that work automatically across `llama-server`, `llama-cli`, `llama-mtmd-cli`, and C API callers with zero changes to frontend sampling loops.

- **Automatic multimodal KV cell tracking (`src/llama-kv-cells.h`, `src/llama-kv-cache.cpp`):**
  - Tracks a per-cell `mm` flag (populated automatically whenever `apply_ubatch()` writes a multimodal embedding cell where `!ubatch.token || (ubatch.is_mixed() && ubatch.type[i])`) plus O(1) per-sequence counts (`seq_has_mm`), preserved across `seq_cp`/`seq_rm`/`seq_add`/`cp`/`set` without altering `llama_kv_cell_ext` state-file layout.
  - Pure-text chats automatically bypass all vision logic with zero overhead.
- **PAI Attention Logit Boost (`--vision-attn-bias`) & SWA Image Pinning (`--vision-swa-pin`):**
  - `--vision-attn-bias <FLOAT>` adds a tunable positive logit bias (typical `0.4..0.8`) directly onto multimodal KV columns in `set_input_attn_mask_impl()` during causal text queries (`0%` extra compute).
  - `--vision-swa-pin` (experimental) keeps multimodal KV cells visible inside Sliding-Window Attention (SWA) layers beyond `sliding_window` and protects them from SWA slot eviction in `find_slot()` (respecting `--no-swa-full` so SWA stays compact, gracefully evicting oldest SWA-masked image cells only if the SWA buffer fills up). Note: on models whose SWA layers use short-range RoPE (`theta = 10,000`, e.g. Gemma 4 `sliding_window = 1024`), unmasking image tokens far past `sliding_window` degrades long-context reasoning; prefer `--vision-attn-bias` + `--vision-vcd-alpha` without `--vision-swa-pin` for reasoning workloads.
- **1-Pass Batched Visual Contrastive Decoding (`--vision-vcd-alpha`, `--vision-vcd-beta`):**
  - On decode and speculative verification steps (up to 32 tokens) where an active sequence has multimodal KV cells, `llama_context::decode()` automatically pairs each grounded token `(seq = s, pos = p)` with an ephemeral image-masked blind shadow token `(seq = s_blind, pos = p)` inside a **single forward pass** so model weights are read once.
  - Auxiliary / draft / MTP / EAGLE3 / DFlash / Gemma4-Assistant contexts (`ctx_other != nullptr` or `LLAMA_CONTEXT_TYPE_MTP`) automatically disable VCD so they keep GPU backend sampling and state-embedding inputs untouched, while the target context runs batched VCD across verified tokens.
  - In `set_input_attn_mask_impl()`, `s_blind` attends to `s`'s prior non-multimodal text cells (`p0 < seq_pos_min[s_blind] && !mm_get(j)`) plus its own causal batch cells across both global and SWA layers; its scratch KV cells are removed immediately after the step.
  - Contrasts grounded and blind log-probabilities on plausible non-control tokens (`lp_g >= max(lp_g) + log(beta)`) via soft-clamped `lp_g + alpha * 2.0 * tanh((lp_g - lp_b) / 2.0)` and re-normalizes the plausible subset back to its exact grounded probability mass, so control/EOG tokens (`<channel|>`, `<turn|>`) keep their exact probability and temperature/top-p/reasoning-budget sampling stays calibrated. Also runs a 1-token blind shadow at end-of-prefill when target hidden-state extraction is inactive so generated token #0 gets VCD too.
  - Measured on `Gemma4-26B-A4B-Q5_K_P` (`-cmoe --moe-cache-mib 2200 --moe-cache-borrow --mmproj-stream --image-max-tokens 560`): Baseline `15.4 t/s`, PAI `16.2 t/s` (`0%` overhead), 1-pass Batched VCD (`alpha=0.8`) `13.3 t/s` (`86%` of baseline vs `50%` for naive 2-pass VCD), PAI + VCD combined `13.0 t/s`.
- **New CLI options & environment variables:**
  - `--vision-attn-bias <N>` (`LLAMA_ARG_VISION_ATTN_BIAS`, default `0.0`)
  - `--vision-swa-pin` (`LLAMA_ARG_VISION_SWA_PIN`, default `false`)
  - `--vision-vcd-alpha <N>` (`LLAMA_ARG_VISION_VCD_ALPHA`, default `0.0`)
  - `--vision-vcd-beta <N>` (`LLAMA_ARG_VISION_VCD_BETA`, default `0.1`)
- **New C API fields (`include/llama.h`):**
  - `llama_context_params::{vision_attn_bias, vision_swa_pin, vision_vcd_alpha, vision_vcd_beta}`
- **Modified files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-kv-cells.h`, `src/llama-memory.h`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.h`, `src/llama-kv-cache-iswa.cpp`, `src/llama-memory-hybrid.h`, `src/llama-memory-hybrid.cpp`, `src/llama-memory-hybrid-iswa.h`, `src/llama-memory-hybrid-iswa.cpp`, `src/llama-graph.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`.

---

## 19. Smooth Sampling (`--smoothing-factor`)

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

---

## 20. GGUF Tensor Alignment & Metadata-Only First Split (`llama-quantize`)

Supports block-level filesystem deduplication (e.g. ZFS `recordsize`, Btrfs/XFS reflinks, ReFS) across quant variants of the same base model using standard GGUF metadata and split conventions, remaining 100% loadable by stock `llama.cpp`.

- **GGUF alignment propagation (`ggml/src/gguf.cpp`):**
  - `gguf_set_val_u32()` and `gguf_remove_key()` now update `ctx->alignment` and recompute stored tensor offsets whenever `general.alignment` is set or removed.
- **New `llama-quantize` flags (`tools/quantize/quantize.cpp`, `src/llama-quant.cpp`):**
  - `--alignment <N>` (power of 2 >= 32; supports `b`, `k`/`kib`, `m`/`mib`, e.g. `4096`, `64K`, `128K`): sets GGUF `general.alignment` on every output file and zero-pads both the data section start and every tensor to a multiple of `N` bytes.
  - `--no-tensor-first-split`: writes all metadata into split `00001-of-NNNNN` with 0 tensors and places all tensors in split `00002-of-NNNNN` (or shifts existing splits when combined with `--keep-split`, without duplicating an already empty first split).
- **`llama-gguf-split` preservation (`tools/gguf-split/gguf-split.cpp`):**
  - `--split` and `--merge` now preserve non-default `general.alignment` across all split shards and pad tensors to that alignment instead of hardcoding 32 bytes.
- **New C API fields (`include/llama.h`):**
  - `llama_model_quantize_params::tensor_alignment` (default `0` = inherit input or 32)
  - `llama_model_quantize_params::no_tensor_first_split` (default `false`)
- **Modified files:** `ggml/src/gguf.cpp`, `include/llama.h`, `src/llama-quant.cpp`, `tools/quantize/quantize.cpp`, `tools/gguf-split/gguf-split.cpp`.

---

## 21. `gguf-refine` Patches (CUDA Weight Quantizer, `--load-mode dio+map`, Parallel MoE `imatrix`, `--tokens-file`)

Ports six standalone patches from `gguf-refine` (credits: `@AesSedai` and `@ServeurpersoCom`), integrated cleanly with upstream `--target-scoring` / `dkl_probes` and this fork's GGUF alignment flags.

- **CUDA GPU weight quantizer & `--target-tie-experts` (`ggml/src/ggml-cuda/quantize-weights.{cu,cuh}`, `src/llama-quant.cpp`, `tools/quantize/quantize.cpp`, `tests/test-quantize-cuda.cpp`):**
  - Offloads `llama-quantize` weight quantization (`F16`/`BF16`/`F32` -> all K-quants, IQ1/2/3/4, `MXFP4`, legacy, `F16`, `BF16`) to CUDA with batched GPU execution, verified at `287 / 287` exact CPU-vs-CUDA parity (`0` diffs across `4M` elements; `29x-166x` speedups on RTX 2070, `14x-58x` faster `--target-bpw` sweeps).
  - Adds `--target-tie-experts` to tie routed MoE expert tensor quant choices across a layer, adds `MXFP4` candidates to BPW targeting, and writes `BPW-V3` unpruned state files.
- **Hybrid DirectIO + mmap loader (`--load-mode dio+map`, `src/llama-mmap.{h,cpp}`, `src/llama-model-loader.{h,cpp}`, `src/llama-model.cpp`):**
  - Uses DirectIO for GPU-destined tensors (avoiding OS page-cache pollution on large VRAM uploads) while keeping host-resident CPU/MoE tensors memory-mapped.
- **Parallel OpenMP MoE `llama-imatrix` (`tools/imatrix/imatrix.cpp`, `tools/imatrix/CMakeLists.txt`):**
  - Buckets routed token rows per expert and accumulates importance-matrix statistics in parallel across OpenMP threads.
- **Raw token-ID perplexity evaluation (`llama-perplexity --tokens-file`, `tools/perplexity/perplexity.cpp`, `common/arg.cpp`):**
  - Scores pre-tokenized `int32` token files directly so chat-template markup and special tokens stay exact.
- **Configurable CUDA pinned host buffer cap & `--fit` underflow fix (`ggml/src/ggml-cuda/ggml-cuda.cu`, `common/fit.cpp`):**
  - Exposes `GGML_CUDA_HOST_MAX_BUFFER_SIZE_MB` (default `4 GiB` on Windows, `8 GiB` on non-Windows) for pinned host buffer chunk caps, and guards `n_layer`/`n_part` underflow in `common/fit.cpp`.
- **New CLI options, env vars & C API fields:**
  - `--load-mode dio+map` (`LLAMA_LOAD_MODE_DIO_MAP` in `include/llama.h`)
  - `llama-quantize`: `--target-tie-experts` (`llama_model_quantize_params::target_tie_experts`)
  - `llama-perplexity`: `--tokens-file <FNAME>` (`common_params::tokens_file`)
  - `GGML_CUDA_HOST_MAX_BUFFER_SIZE_MB` env var
- **Modified / added files:** `ggml/src/ggml-cuda/quantize-weights.cu`, `ggml/src/ggml-cuda/quantize-weights.cuh`, `ggml/src/ggml-cuda/CMakeLists.txt`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-quants.h`, `ggml/src/ggml-quants.c`, `include/llama.h`, `src/llama-mmap.h`, `src/llama-mmap.cpp`, `src/llama-model-loader.h`, `src/llama-model-loader.cpp`, `src/llama-model.cpp`, `src/llama-quant.cpp`, `src/llama.cpp`, `common/common.h`, `common/arg.cpp`, `common/fit.cpp`, `tools/imatrix/CMakeLists.txt`, `tools/imatrix/imatrix.cpp`, `tools/perplexity/perplexity.cpp`, `tools/quantize/quantize.cpp`, `tools/quantize/README.md`, `tests/test-quantize-cuda.cpp`, `tests/CMakeLists.txt`.

---

## 22. Attention Matching KV-Cache Compaction (`--kv-compact`)

Compacts full-attention KV caches directly in place via training-free Attention Matching (key selection + NNLS attention-mass bias `beta` + closed-form Ridge LS value refit `V'`) without external summarization models or text re-prefill, freeing physical KV slots while preserving original RoPE positions and logical prefix cache alignment.

- **How it works (`src/llama-kv-compaction.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`, `src/llama-graph.{h,cpp}`):**
  - Captures per-sequence stratified post-RoPE/post-norm reference queries `Q_ref` (50% deterministic reservoir sample of history + 50% recent ring buffer, plus optional virtual `attn_sinks` and relative-position `bias` tables) directly off `fattn-<il>` nodes during normal prefill/decode with zero extra forward pass, using a reusable scratch buffer and 8x strided single-token decode capture (detaching `eval_cb` on non-capture steps to preserve async weight DMA overlap and CUDA graphs).
  - Protects initial sink tokens (`--kv-compact-sink`, automatically extended in `llama-server` to cover the full system prompt `[0, n_system)` up to 1/3 of context), recent tail tokens (`--kv-compact-recent`), and an optional protected position range (`protect_p0`..`protect_p1`, used by `llama-server` to keep the active turn's user message and media untouched during mid-reasoning compaction), then compacts the remaining `T` full-attention KV cells down to `M = min(target, ceil(T / ratio))` per KV head across full-attention layers.
  - Supports `llama_kv_cache`, `llama_kv_cache_iswa`, `llama_memory_hybrid`, `llama_memory_hybrid_iswa` (including looped `inkling2-loop` with relative-position bias folding into 3D `kq_mask` and median-position updates via `pos_replace`), `llama_memory_hybrid_idx` (`qwen4exp`, `glm5-next`, `kimi-k31`, `nemochonk`), `llama_kv_cache_dsa`, `llama_kv_cache_dsa_iswa` (`deepseek32`, `glm-dsa`, `dots3note`, `hy-v4`, `hy-v4-flash`, `mistral-large4`), `llama_kv_cache_msa` (`minimax-m3`), MLA models (`deepseek2`, `bailingmoe3`, `kimi-k3`, etc.), virtual `attn_sinks` models (`openai-moe`, `mimo2`, `granite-swa`, etc.), and Gemma 4 `compact_k_eq_v` directly via raw head-block copy in `evict-only` (`mode=1`) and `AM-beta` (`mode=2`) with automatic `AM-full -> AM-beta` fallback when K and V share storage (disabling `compact_k_eq_v` on unpermuted GGUFs only when `mode=0` is selected).
  - Computes exact full-context causal softmax denominators `Z_tot(q)` across all visible cells (including sinks, protected spans, recent tokens, and virtual `attn_sinks`) using L2-tiled `32x64` query-key blocks with a runtime-dispatched `4x3` AVX2/FMA micro-kernel, single-pass vectorized `exp` with sparsity skip, sparse active-index Gram accumulation for NNLS `beta` and Ridge LS `V'`, and AVX2 Cholesky (with strict scalar fallback).
  - Stores per-layer `F32` `kq_bias` lazily in `llama_kv_cache` (zero overhead when unused) and adds it into the 3D per-head `kq_mask` (`mask->ne[2] == n_head`) before `ggml_flash_attn_ext` (works on CUDA and CPU with zero kernel changes).
  - Supports multimodal KV caches (never shifts RoPE or M-RoPE positions; keeps untouched sink/recent `mm` flags intact while clearing stale `mm` flags on compacted mixed middle slots so PAI/VCD stay consistent).
- **`llama-server` integration (`tools/server/server-context.cpp`):**
  - Automatically compacts a slot in place during generation, between chunked prefill batches, and before media chunks whenever physical KV fill reaches `--kv-compact-trigger`.
  - Tracks physical freed cells (`kv_compact_freed`) separately from logical `prompt.tokens` so multi-turn chat histories longer than `n_ctx` keep hitting the slot prefix cache without re-prefilling, automatically resets for clean re-prefill if a request edits inside the compacted prefix, disables prompt-cache/checkpoint saves on compacted slots, and reports `n_kv_compacted_freed` on `/slots`.
- **Measured on RTX 2070 (F16 KV, zero extra forward pass, `tests/test-kv-compact.cpp`):**
  - `Gemma4-26B-A4B-Q5_K_P` (5 global layers x 2 KV heads, 6 threads): KLD `0.00631` (`97.3%` top-1, PPLx `1.012x`) at `2x`, `0.03175` (`94.5%` top-1, PPLx `1.024x`) at `4x`, `0.06960` at `8x`; multi-turn buried needle recall (7 facts outside SWA): `7/7` at `2x`, `4x`, and `8x` (`87.5%` freed; `AM-beta` `2.49 s`, `AM-full` `6.34 s`), `6/7` at `16x` (`AM-beta` `2.60 s`).
  - `Qwen3.5-2B-Q4_K_M` (6 full-attn layers x 2 KV heads, 8 threads): `0.39-3.03 s` solve; `7/7` multi-turn recall at `2x`, `4x`, and `8x` (`AM-beta` `0.67 s`), `AM-full` beats `evict-only` on KLD at `8x` (`0.0868` vs `0.1078`) and `16x` (`0.1144` vs `0.1278`).
- **New CLI options & env vars (`common/common.{h,cpp}`, `common/arg.cpp`):**
  - `--kv-compact` (`LLAMA_ARG_KV_COMPACT`, default `false`)
  - `--kv-compact-ratio <F>` (`LLAMA_ARG_KV_COMPACT_RATIO`, default `4.0`)
  - `--kv-compact-target <N>` (`LLAMA_ARG_KV_COMPACT_TARGET`, default `0`)
  - `--kv-compact-trigger <F>` (`LLAMA_ARG_KV_COMPACT_TRIGGER`, default `0.85`; `(0, 1]` = fraction of slot context, `> 1` = token count)
  - `--kv-compact-mode <N>` (`LLAMA_ARG_KV_COMPACT_MODE`, default `0`: `0` = `AM-full`, `1` = `evict-only`, `2` = `AM-beta`)
  - `--kv-compact-sink <N>` (`LLAMA_ARG_KV_COMPACT_SINK`, default `8`)
  - `--kv-compact-recent <N>` (`LLAMA_ARG_KV_COMPACT_RECENT`, default `64`)
  - `--kv-compact-qref <N>` (`LLAMA_ARG_KV_COMPACT_QREF`, default `256`)
- **New C API (`include/llama.h`):**
  - `llama_context_params::{kv_compact, kv_compact_mode}`
  - `struct llama_kv_compact_params`, `llama_kv_compact_default_params`, `llama_kv_compact_qref_enable`, `llama_kv_compact_qref_clear`, `llama_kv_compact_qref_clear_seq`, `llama_kv_compact_seq_used`, `llama_kv_compact_seq`
- **Modified / added files:** `include/llama.h`, `src/CMakeLists.txt`, `src/llama-cparams.h`, `src/llama-memory.h`, `src/llama-memory.cpp`, `src/llama-memory-hybrid-idx.h`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`, `src/models/glm5-next.cpp`, `src/models/kimi-k31.cpp`, `src/models/hy-v4-flash.cpp`, `src/models/glm-dsa.cpp`, `src/models/minimax-m3.cpp`, `src/llama-kv-cells.h`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-kv-compaction.h`, `src/llama-kv-compaction.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `common/arg.cpp`, `tools/server/server-context.cpp`, `tests/test-kv-compact.cpp`, `tests/CMakeLists.txt`.

---

## Summary of New CLI Flags & C APIs

| Area | New CLI Flags / Env Vars | New Public C API Symbols (`include/llama.h`) |
| --- | --- | --- |
| Compact Gemma 4 K=V | Automatic (`*.attention.compact_kv_prepermuted` GGUF opt-in, `LLAMA_KV_COMPACT_DISABLE=1` to disable) | *(internal KV & CUDA/ROCm/Vulkan FlashAttention optimization)* |
| SWA KV Cache Types & Rotation | `-ctks` / `--cache-type-k-swa`, `-ctvs` / `--cache-type-v-swa` (`LLAMA_ARG_CACHE_TYPE_{K,V}_SWA`), default Rademacher signs & `n_rot_v <= 256` | `llama_context_params::{type_k_swa, type_v_swa}` |
| Declarative Attention | `--declarative-attn`, `--da-chunk-size` (`LLAMA_ARG_DECLARATIVE_ATTN`, `LLAMA_ARG_DA_CHUNK_SIZE`) | `struct llama_pos_range`, `llama_memory_seq_mask_set` |
| Extended cvec & Hooks | Used by `llama-sensory-forge` and runtime steering bridges | `enum llama_cvec_mode`, `llama_set_adapter_cvec_mode`, `llama_set_eval_callback`, `llama_batch_ext_n_tokens`, `llama_batch_ext_get_seq_id` |
| Sensory Forge | `llama-sensory-forge` CLI (see [README](../tools/sensory-forge/README.md)) | *(uses above C APIs)* |
| Gemma 4 & MoE Cache | Automatic with `-cmoe` / `--moe-cache-mib` | *(internal graph & MoE cache scheduler optimizations)* |
| Parallel Multi-Branch | `--parallel-layers`, `--parallel-branches`, `--parallel-repeats`, `--parallel-seed`, `--parallel-noise-scale`, `--parallel-noise-dynamic`, `--parallel-anchor-weight`, `--parallel-repeat-alpha`, `--parallel-cvec` | `llama_context_params::parallel_*`, `llama_set_parallel_branch_cvec` |
| Sparse DoLa | `--dola-layers`, `--dola-alpha`, `--dola-min-p`, `--dola-top-k` | `llama_context_params::dola_*` |
| MoE Diversity & Adaptive-K | `--moe-diversity`, `--moe-adaptive-k`, `--moe-adaptive-p` | `llama_context_params::{moe_diversity, moe_adaptive_k, moe_adaptive_p}` |
| MTP Lookahead Mini-Beam | `--mtp-beam-width`, `--mtp-beam-depth`, `--mtp-beam-entropy`, `--mtp-beam-min-p` | *(CLI / `common_params` in `llama-speculative-simple`)* |
| Looped-MoE & Inkling2-Loop | Automatic (plus `-ctks`/`-ctvs`, `--declarative-attn`, `cvec`, `--moe-cache-mib`) | *(internal scheduler, MoE cache, hybrid-ISWA & CUDA kernel optimizations)* |
| CUDA Inference & Transfers | Automatic (`CUDART_VERSION >= 12080` for `cudaMemcpyBatchAsync`) | `ggml_backend_tensor_set_batch_async` (`ggml-backend.h`) |
| ADHD Inference & Sampling | `--adhd` (`LLAMA_ARG_ADHD`), `--adhd-safe` (`LLAMA_ARG_ADHD_SAFE`), server JSON `"adhd"` / `"adhd_safe"` | `llama_context_params::{adhd, adhd_seed, adhd_no_kv_fog}`, `llama_sampler_init_adhd`, `llama_sampler_init_adhd_safe` |
| Partial `mmproj` Offload & Stream | `--mmproj-gpu-layers`, `--mmproj-ot`, `--mmproj-stream` (`LLAMA_ARG_MMPROJ_{GPU_LAYERS,TENSOR_OVERRIDE,STREAM}`) | `mtmd_context_params::{n_gpu_layers, tensor_buft_overrides, stream}` (`tools/mtmd/mtmd.h`) |
| Partial CPU KV Cache Offload | `-nckv` / `--n-cpu-kv` (`LLAMA_ARG_N_CPU_KV`) | `llama_context_params::n_cpu_kv` |
| MoE Cache Prefill Borrow & P-Cores | `--moe-cache-borrow` (`LLAMA_ARG_MOE_CACHE_BORROW`), `-cpc` / `--cpu-p-cores` (`LLAMA_ARG_CPU_P_CORES`) | `llama_context_params::moe_cache_borrow` |
| Dense Offload, Streaming & Borrow | `--dense-borrow` (`LLAMA_ARG_DENSE_BORROW`), `GGML_OP_OFFLOAD_MIN_BATCH` (default `16`, `24` for `CPU_REPACK`) | `llama_context_params::dense_borrow`, `ggml_backend_tensor_copy_weight_async` (`ggml-backend.h`) |
| Visual Grounding (PAI & Batched VCD) | `--vision-attn-bias`, `--vision-swa-pin`, `--vision-vcd-alpha`, `--vision-vcd-beta` (`LLAMA_ARG_VISION_*`) | `llama_context_params::{vision_attn_bias, vision_swa_pin, vision_vcd_alpha, vision_vcd_beta}` |
| Smooth Sampling (`smooth-sampling-v1`) | `--smoothing-factor` (`LLAMA_ARG_SMOOTHING_FACTOR`), sampler `smooth` (`o`), server JSON `"smoothing_factor"` | `llama_sampler_init_smooth` |
| GGUF Alignment & Metadata Split | `llama-quantize`: `--alignment <N>`, `--no-tensor-first-split` (stock GGUF `general.alignment` compatible) | `llama_model_quantize_params::{tensor_alignment, no_tensor_first_split}` |
| `gguf-refine` Patches | `--load-mode dio+map`, `llama-quantize --target-tie-experts`, `llama-perplexity --tokens-file`, `GGML_CUDA_HOST_MAX_BUFFER_SIZE_MB` | `LLAMA_LOAD_MODE_DIO_MAP`, `llama_model_quantize_params::target_tie_experts` |
| Attention Matching KV Compaction | `--kv-compact`, `--kv-compact-ratio`, `--kv-compact-target`, `--kv-compact-trigger`, `--kv-compact-mode`, `--kv-compact-sink`, `--kv-compact-recent`, `--kv-compact-qref` (`LLAMA_ARG_KV_COMPACT*`) | `llama_context_params::{kv_compact, kv_compact_mode}`, `struct llama_kv_compact_params`, `llama_kv_compact_{default_params,qref_enable,qref_clear,qref_clear_seq,seq_used,seq}` |
