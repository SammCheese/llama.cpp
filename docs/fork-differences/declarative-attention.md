# Declarative Attention Dynamic KV Chunk Masking (`--declarative-attn`)

[Back to Fork Differences Index](../fork-differences.md)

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
