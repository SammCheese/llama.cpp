# `gguf-refine` Patches (CUDA Weight Quantizer, `--load-mode dio+map`, Parallel MoE `imatrix`, `--tokens-file`)

[Back to Fork Differences Index](../fork-differences.md)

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
