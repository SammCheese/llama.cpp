#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

// Declarative Attention (arXiv:2609.02737) dynamic KV chunk masking state.
// Tracks prompt chunk boundaries and incrementally parses <global>, <focus ...>,
// and <local> control tags emitted during chain-of-thought generation to apply
// reversible position masks on global KV layers via llama_memory_seq_mask_set.

struct common_da_chunk {
    int32_t   id = 0;
    llama_pos p0 = 0;
    llama_pos p1 = 0;
};

enum common_da_mode {
    COMMON_DA_MODE_GLOBAL = 0,
    COMMON_DA_MODE_FOCUS  = 1,
    COMMON_DA_MODE_LOCAL  = 2,
};

struct common_da_state {
    bool enabled    = false;
    int32_t chunk_size = 2000;

    llama_pos pos_prefix_end = 0;
    llama_pos pos_gen_start  = 0;

    std::vector<common_da_chunk> chunks;

    common_da_mode       mode = COMMON_DA_MODE_GLOBAL;
    std::vector<int32_t> active_ids;

    // bounded rolling buffer for tag parsing across token boundaries
    std::string scan_buf;
    int32_t     n_transitions = 0;

    void reset();

    bool is_active() const {
        return enabled && !chunks.empty();
    }

    // Build chunk index from prompt tokens. Detects explicit <chunk id="N">...</chunk>
    // spans if present; otherwise auto-partitions prompts longer than 2 * chunk_size.
    void init_from_prompt(
            const llama_vocab * vocab,
            const std::vector<llama_token> & tokens,
            int32_t target_chunk_size);

    // Feed newly generated text piece. Returns true if the visibility mode or active chunk set changed.
    bool feed_token(const std::string & piece);

    // Apply current mask to global KV cache for seq_id.
    bool apply_mask(llama_memory_t mem, llama_seq_id seq_id) const;

    // Human-readable description of the active mode for server debug logs.
    std::string describe_mode() const;
};
