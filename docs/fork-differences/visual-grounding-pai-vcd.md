# Visual Grounding: PAI Attention Boost, SWA Image Pinning & 1-Pass Batched VCD

[Back to Fork Differences Index](../fork-differences.md)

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
