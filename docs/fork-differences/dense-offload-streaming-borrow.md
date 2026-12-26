# Dense Model Partial-Offload, Async H2D Streaming, `CPU_REPACK` GPU Unpack & Prefill VRAM Borrowing (`--dense-borrow`)

[Back to Fork Differences Index](../fork-differences.md)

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
