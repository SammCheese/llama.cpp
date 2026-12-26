# Windows Async Direct-IO PLE Row Reader & `PrefetchVirtualMemory` Guard

[Back to Fork Differences Index](../fork-differences.md)

Eliminates severe random page-fault stalls when streaming large lazy-mapped per-layer embedding (PLE) tables (such as Qwen 4's `per_layer_token_embd.weight`) from NVMe SSDs on Windows.

- **Why:** On Windows, `PrefetchVirtualMemory()` serializes large scattered range lists and triggers OS cluster read-ahead amplification, slowing random lazy PLE gathers by ~3x compared to plain demand paging and ~16x compared to direct async NVMe reads.
- **`llama_prefetch` guard (`src/llama-mmap.cpp`):**
  - Caps Windows `PrefetchVirtualMemory()` calls to small lists (`<= 64` merged ranges) so large scattered gathers across all lazy-mapped models avoid kernel serialization stalls.
- **`llama_lazy_row_reader` (`src/llama-mmap.h`, `src/llama-mmap.cpp`, `src/llama-model.h`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`):**
  - On Windows (`_WIN32`), opens the lazy `per_layer_token_embd.weight` shard with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS` and an I/O Completion Port (`QD = 256`, `GetQueuedCompletionStatusEx` batching up to 64 completions per syscall).
  - Deduplicates repeated row indices per ubatch, sorts misses by file offset, coalesces adjacent rows that fall in the same aligned sector read, and keeps a direct-mapped 36 MiB raw-row cache (262,144 slots for 136-byte Q8_0 rows) to absorb repeated n-grams across turns with zero OS page-cache pollution.
  - Wired into all lazy-PLE models (`qwen4exp`, `deepseek41`, `hy-v4-flash`, and `gemma4`, including Gemma 4's multimodal padding path) so PLE rows are gathered and dequantized directly into the F32 graph input tensor (bit-exact parity, automatic fallback to `ggml_get_rows` if direct I/O is unavailable).
- **Measured on RTX 2070 + Kingston NVMe (`Qwen4-35B-A3B`, 20.75 GiB `Q8_0` PLE, 4k unique prompt):**
  - `b=1024, ub=1024`: `196.7 -> 259.0 t/s` (`+31.7%`).
  - `b=2048, ub=2048`: `236.2 -> 337.6 t/s` (`+42.9%`).
  - `b=4096, ub=4096`: `259.5 -> 392.6 t/s` (`+51.3%`).
  - `llama-perplexity` (`-c 4096`, `b=1024`): `22.17 -> 16.31 s/pass` (`+35.9%`), bit-exact `PPL = 8.4277 +/- 0.49141`.
- **Modified files:** `src/llama-mmap.h`, `src/llama-mmap.cpp`, `src/llama-model.h`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`, `src/models/deepseek41.cpp`, `src/models/hy-v4-flash.cpp`, `src/models/gemma4.cpp`.
