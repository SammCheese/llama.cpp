# Entropy-Gated MTP Lookahead Mini-Beam (`--mtp-beam-width`)

[Back to Fork Differences Index](../fork-differences.md)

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
