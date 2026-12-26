# GGUF Tensor Alignment & Metadata-Only First Split (`llama-quantize`)

[Back to Fork Differences Index](../fork-differences.md)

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
