# Partial `mmproj` Offloading & Zero-Idle-VRAM GPU Streaming

[Back to Fork Differences Index](../fork-differences.md)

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
