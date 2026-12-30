# Differences From Upstream `ggml-org/llama.cpp`

> **AI Disclaimer:** The fork-specific features, tooling, and documentation described in this document were largely written and iterated on with AI assistance. They are experimental extensions built for personal research and local inference workflows.

This fork (`SammCheese/llama.cpp`) tracks upstream `ggml-org/llama.cpp` and adds twenty-four groups of extensions. Each feature is documented in detail under [`docs/fork-differences/`](fork-differences/).

## Feature Index

### KV Cache & Context Management
1. [Compact K=V Global KV Cache (Gemma 4 & Gemma 4 Assistant)](fork-differences/compact-kv-gemma4.md) - Packs shared Gemma 4 global K/V projections into a single buffer (~37.5% global KV savings) with pre-permuted fast path and CUDA/ROCm/Vulkan FA support.
2. [Independent SWA KV Cache Types (`-ctks` / `-ctvs`) & Quantized KV Rotation Defaults](fork-differences/swa-kv-types-and-rotation.md) - Separate SWA vs global KV quantization types, default Rademacher signs, and wider V Hadamard blocks.
3. [Declarative Attention Dynamic KV Chunk Masking (`--declarative-attn`)](fork-differences/declarative-attention.md) - Tag-driven dynamic KV visibility ranges (`<global>`, `<focus>`, `<local>`) without evicting or re-prefilling KV entries.
4. [Partial CPU KV Cache Offloading (`-nckv` / `--n-cpu-kv`)](fork-differences/partial-cpu-kv-offload.md) - Offloads the first `N` GPU-eligible KV cache layers to host RAM with zero-copy CPU FlashAttention.
5. [Attention Matching KV-Cache Compaction (`--kv-compact`)](fork-differences/kv-compaction.md) - Training-free in-place KV compaction (NNLS `beta` + Ridge LS `V'`) across GQA, ISWA, hybrid, MLA, DSA, MSA, looped, and compact K=V models.

### Steering, Sampling & Decoding
6. [Extended Control Vector (`cvec`) Engine & Live Steering C APIs](fork-differences/cvec-steering-engine.md) - Zero-stall in-place `cvec` updates, norm-preserving/clamped steering modes, runtime `eval_cb`, and `llama_batch_ext` helpers.
7. [`llama-sensory-forge` Tool](fork-differences/sensory-forge.md) - Standalone C++ tool for harvesting, auditing, orthogonalizing, and causally optimizing GGUF control vectors (see also [tools/sensory-forge/README.md](../tools/sensory-forge/README.md)).
8. [Parallel Multi-Branch Layer Execution (`--parallel-layers`)](fork-differences/parallel-layers.md) - Forks a Gemma 4 layer range into `B` parallel steered or orthogonal-noise streams and merges them norm-preservingly.
9. [Sparse DoLa (`--dola-layers`)](fork-differences/sparse-dola.md) - Top-K sparse premature-layer logit contrasting inside the Gemma 4 graph with zero CUDA graph breaks.
10. [Anti-Redundancy & Adaptive-K MoE Routing (`--moe-diversity`, `--moe-adaptive-k`, `--moe-adaptive-p`)](fork-differences/moe-diversity-adaptive-k.md) - In-graph MMR expert diversity selection and cumulative-mass adaptive expert routing.
11. [Entropy-Gated MTP Lookahead Mini-Beam (`--mtp-beam-width`)](fork-differences/mtp-lookahead-beam.md) - Triggers target-verified MTP lookahead mini-beam only on high-entropy fork tokens in `llama-speculative-simple` and `llama-server`.
12. [ADHD Inference & Sampling Mode (`--adhd`, `--adhd-safe`)](fork-differences/adhd-mode.md) - Tunable decode-only KV working-memory fog, MoE router restlessness, and boredom/tangent samplers.
13. [Visual Grounding: PAI Attention Boost, SWA Image Pinning & 1-Pass Batched VCD](fork-differences/visual-grounding-pai-vcd.md) - Automatic multimodal KV tracking, PAI logit bias, SWA image pinning, and single-pass batched Visual Contrastive Decoding.
14. [Smooth Sampling (`--smoothing-factor`)](fork-differences/smooth-sampling.md) - Kalomaze `smooth-sampling-v1` sigmoid logit rescaling sampler (`smooth` / `o`).

### Performance, Offloading & Hardware Optimizations
15. [Gemma 4, Qwen 4 & MoE Cache (`--moe-cache-mib`) Optimizations](fork-differences/gemma4-and-moe-cache.md) - Redundant copy elision, optional pre-folded router scale, Qwen 4 shared-expert overlap, `FWHT + SET_ROWS` fusion, compact QSA `k-pool` table + `q8_0` indexer floor, dynamic prefill cache cap, TinyLFU 1-hit-wonder admission, and pinned host maps.
16. [Looped-MoE & Inkling2-Loop Engine Optimizations](fork-differences/looped-moe-inkling2.md) - Per-split weight copies, physical-layer MoE cache deduplication and visit-normalized LRU, hybrid-ISWA parity, and fused Inkling2 CUDA kernels.
17. [CUDA Inference & Transfer Optimizations](fork-differences/cuda-inference-transfers.md) - Single-entry `Q8_1` activation cache, fused Rademacher + FWHT + KV `SET_ROWS`, and CUDA 12.8+ `cudaMemcpyBatchAsync` MoE transfers.
18. [Partial `mmproj` Offloading & Zero-Idle-VRAM GPU Streaming](fork-differences/mmproj-offload-stream.md) - Block-level and regex `mmproj` offloading plus `--mmproj-stream` for 0 MiB idle VRAM with GPU Tensor Core encode speed.
19. [MoE Cache Prefill VRAM Borrowing (`--moe-cache-borrow`) & Physical P-Core Pinning (`-cpc`)](fork-differences/moe-cache-borrow-p-cores.md) - Borrows MoE cache VRAM during large prefills with warm restore for decode, and confines CPU threads to physical P-cores.
20. [Dense Model Partial-Offload, Async H2D Streaming, `CPU_REPACK` GPU Unpack & `--dense-borrow`](fork-differences/dense-offload-streaming-borrow.md) - Split-fragmentation fixes, double-buffered async H2D weight streaming, `Q6_K` 8x8 AVX2 repack + GPU un-repack, `--fit` boundary splitting, and dense prefill VRAM borrowing.
21. [Windows Async Direct-IO PLE Row Reader & `PrefetchVirtualMemory` Guard](fork-differences/windows-async-ple-reader.md) - Replaces slow Windows `PrefetchVirtualMemory` stalls with `QD=256` async IOCP Direct-IO gathers and a 36 MiB hot-row cache for lazy PLE tables.
22. [Cache-Aware MoE Cold-Miss Pruning (`--moe-miss-prune-p`, `--moe-miss-prune-w`)](fork-differences/moe-miss-prune.md) - Skips low-weight cold MoE cache misses on the host-lookup decode path while keeping all VRAM hits, with layer-edge protection, GPU weight renormalization, and host-path `--moe-adaptive-p` skipping.

### Quantization & GGUF Tooling
23. [GGUF Tensor Alignment & Metadata-Only First Split (`llama-quantize`)](fork-differences/gguf-alignment-metadata-split.md) - `--alignment` and `--no-tensor-first-split` for block-level deduplication across quant variants (100% stock-compatible).
24. [`gguf-refine` Patches (CUDA Weight Quantizer, `--load-mode dio+map`, Parallel MoE `imatrix`, `--tokens-file`)](fork-differences/gguf-refine-patches.md) - Ports six `gguf-refine` patches including 29x-166x CUDA weight quantization, `--target-tie-experts`, hybrid `dio+map` loading, and raw token-ID perplexity.

---

## Summary of New CLI Flags & C APIs

| Feature | New CLI Flags / Env Vars | New Public C API Symbols (`include/llama.h`) |
| --- | --- | --- |
| [Compact Gemma 4 K=V](fork-differences/compact-kv-gemma4.md) | Automatic (`*.attention.compact_kv_prepermuted` GGUF opt-in, `LLAMA_KV_COMPACT_DISABLE=1` to disable) | *(internal KV & CUDA/ROCm/Vulkan FlashAttention optimization)* |
| [SWA KV Types & Rotation](fork-differences/swa-kv-types-and-rotation.md) | `-ctks` / `--cache-type-k-swa`, `-ctvs` / `--cache-type-v-swa` (`LLAMA_ARG_CACHE_TYPE_{K,V}_SWA`), default Rademacher signs & `n_rot_v <= 256` | `llama_context_params::{type_k_swa, type_v_swa}` |
| [Declarative Attention](fork-differences/declarative-attention.md) | `--declarative-attn`, `--da-chunk-size` (`LLAMA_ARG_DECLARATIVE_ATTN`, `LLAMA_ARG_DA_CHUNK_SIZE`) | `struct llama_pos_range`, `llama_memory_seq_mask_set` |
| [Extended cvec & Hooks](fork-differences/cvec-steering-engine.md) | Used by `llama-sensory-forge` and runtime steering bridges | `enum llama_cvec_mode`, `llama_set_adapter_cvec_mode`, `llama_set_eval_callback`, `llama_batch_ext_n_tokens`, `llama_batch_ext_get_seq_id` |
| [Sensory Forge](fork-differences/sensory-forge.md) | `llama-sensory-forge` CLI (see [README](../tools/sensory-forge/README.md)) | *(uses above C APIs)* |
| [Gemma 4 & MoE Cache](fork-differences/gemma4-and-moe-cache.md) | Automatic with `-cmoe` / `--moe-cache-mib` | *(internal graph & MoE cache scheduler optimizations)* |
| [Parallel Multi-Branch](fork-differences/parallel-layers.md) | `--parallel-layers`, `--parallel-branches`, `--parallel-repeats`, `--parallel-seed`, `--parallel-noise-scale`, `--parallel-noise-dynamic`, `--parallel-anchor-weight`, `--parallel-repeat-alpha`, `--parallel-cvec` | `llama_context_params::parallel_*`, `llama_set_parallel_branch_cvec` |
| [Sparse DoLa](fork-differences/sparse-dola.md) | `--dola-layers`, `--dola-alpha`, `--dola-min-p`, `--dola-top-k` | `llama_context_params::dola_*` |
| [MoE Diversity & Adaptive-K](fork-differences/moe-diversity-adaptive-k.md) | `--moe-diversity`, `--moe-adaptive-k`, `--moe-adaptive-p` | `llama_context_params::{moe_diversity, moe_adaptive_k, moe_adaptive_p}` |
| [MTP Lookahead Mini-Beam](fork-differences/mtp-lookahead-beam.md) | `--mtp-beam-width`, `--mtp-beam-depth`, `--mtp-beam-entropy`, `--mtp-beam-min-p` | *(CLI / `common_params` in `llama-speculative-simple` & `llama-server`)* |
| [Looped-MoE & Inkling2-Loop](fork-differences/looped-moe-inkling2.md) | Automatic (plus `-ctks`/`-ctvs`, `--declarative-attn`, `cvec`, `--moe-cache-mib`) | *(internal scheduler, MoE cache, hybrid-ISWA & CUDA kernel optimizations)* |
| [CUDA Inference & Transfers](fork-differences/cuda-inference-transfers.md) | Automatic (`CUDART_VERSION >= 12080` for `cudaMemcpyBatchAsync`) | `ggml_backend_tensor_set_batch_async` (`ggml-backend.h`) |
| [ADHD Inference & Sampling](fork-differences/adhd-mode.md) | `--adhd` (`LLAMA_ARG_ADHD`), `--adhd-safe` (`LLAMA_ARG_ADHD_SAFE`), server JSON `"adhd"` / `"adhd_safe"` | `llama_context_params::{adhd, adhd_seed, adhd_no_kv_fog}`, `llama_sampler_init_adhd`, `llama_sampler_init_adhd_safe` |
| [Partial `mmproj` Offload & Stream](fork-differences/mmproj-offload-stream.md) | `--mmproj-gpu-layers`, `--mmproj-ot`, `--mmproj-stream` (`LLAMA_ARG_MMPROJ_{GPU_LAYERS,TENSOR_OVERRIDE,STREAM}`) | `mtmd_context_params::{n_gpu_layers, tensor_buft_overrides, stream}` (`tools/mtmd/mtmd.h`) |
| [Partial CPU KV Cache Offload](fork-differences/partial-cpu-kv-offload.md) | `-nckv` / `--n-cpu-kv` (`LLAMA_ARG_N_CPU_KV`) | `llama_context_params::n_cpu_kv` |
| [MoE Cache Prefill Borrow & P-Cores](fork-differences/moe-cache-borrow-p-cores.md) | `--moe-cache-borrow` (`LLAMA_ARG_MOE_CACHE_BORROW`), `-cpc` / `--cpu-p-cores` (`LLAMA_ARG_CPU_P_CORES`) | `llama_context_params::moe_cache_borrow` |
| [Dense Offload, Streaming & Borrow](fork-differences/dense-offload-streaming-borrow.md) | `--dense-borrow` (`LLAMA_ARG_DENSE_BORROW`), `GGML_OP_OFFLOAD_MIN_BATCH` (default `16`, `24` for `CPU_REPACK`) | `llama_context_params::dense_borrow`, `ggml_backend_tensor_copy_weight_async` (`ggml-backend.h`) |
| [Visual Grounding (PAI & Batched VCD)](fork-differences/visual-grounding-pai-vcd.md) | `--vision-attn-bias`, `--vision-swa-pin`, `--vision-vcd-alpha`, `--vision-vcd-beta` (`LLAMA_ARG_VISION_*`) | `llama_context_params::{vision_attn_bias, vision_swa_pin, vision_vcd_alpha, vision_vcd_beta}` |
| [Smooth Sampling (`smooth-sampling-v1`)](fork-differences/smooth-sampling.md) | `--smoothing-factor` (`LLAMA_ARG_SMOOTHING_FACTOR`), sampler `smooth` (`o`), server JSON `"smoothing_factor"` | `llama_sampler_init_smooth` |
| [GGUF Alignment & Metadata Split](fork-differences/gguf-alignment-metadata-split.md) | `llama-quantize`: `--alignment <N>`, `--no-tensor-first-split` (stock GGUF `general.alignment` compatible) | `llama_model_quantize_params::{tensor_alignment, no_tensor_first_split}` |
| [`gguf-refine` Patches](fork-differences/gguf-refine-patches.md) | `--load-mode dio+map`, `llama-quantize --target-tie-experts`, `llama-perplexity --tokens-file`, `GGML_CUDA_HOST_MAX_BUFFER_SIZE_MB` | `LLAMA_LOAD_MODE_DIO_MAP`, `llama_model_quantize_params::target_tie_experts` |
| [Attention Matching KV Compaction](fork-differences/kv-compaction.md) | `--kv-compact`, `--kv-compact-ratio`, `--kv-compact-target`, `--kv-compact-trigger`, `--kv-compact-mode`, `--kv-compact-sink`, `--kv-compact-recent`, `--kv-compact-qref` (`LLAMA_ARG_KV_COMPACT*`) | `llama_context_params::{kv_compact, kv_compact_mode}`, `struct llama_kv_compact_params`, `llama_kv_compact_{default_params,qref_enable,qref_clear,qref_clear_seq,seq_used,seq}` |
| [Async Direct-IO PLE Reader (Windows)](fork-differences/windows-async-ple-reader.md) | Automatic with `--lazy-mode on` / `auto` on `per_layer_token_embd.weight` | *(internal `llama_lazy_row_reader` IOCP gather + `PrefetchVirtualMemory` guard)* |
| [Cache-Aware MoE Cold-Miss Pruning](fork-differences/moe-miss-prune.md) | `--moe-miss-prune-p`, `--moe-miss-prune-w`, `--moe-miss-prune-kmin`, `--moe-miss-prune-edge`, `--moe-miss-prune-no-renorm` (`LLAMA_ARG_MOE_MISS_PRUNE_*`) | `llama_context_params::{moe_miss_prune_p, moe_miss_prune_w, moe_miss_prune_kmin, moe_miss_prune_edge, moe_miss_prune_no_renorm}` |
