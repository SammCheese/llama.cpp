#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_context;
class llama_kv_cache;

// Per-layer stratified buffer of post-RoPE, post-norm, post-scale attention queries Q_ref:
// first cap_hist slots hold a deterministic reservoir sample across the full history;
// remaining cap_recent slots hold a circular ring buffer of the most recent queries.
struct llama_kv_qref_layer {
    int32_t            n_head        = 0;
    int32_t            d_k           = 0;
    float              kq_scale      = 0.0f;
    float              logit_softcap = 0.0f;
    int32_t            capacity      = 0;
    int32_t            cap_hist      = 0;
    int32_t            cap_recent    = 0;
    int32_t            hist_count    = 0;
    int32_t            recent_count  = 0;
    int32_t            recent_pos    = 0;
    uint64_t           total_seen    = 0;
    std::vector<int32_t> slot_pos;        // [capacity] token pos of each recorded query
    std::vector<float> data;              // [capacity, n_head, d_k]
};

struct llama_kv_qref_recorder {
    int32_t max_qref = 0;
    std::vector<int32_t>      cur_pos;
    std::vector<llama_seq_id> cur_seq;

    std::unordered_set<int32_t>                                                 target_layers;
    std::unordered_map<llama_seq_id, std::unordered_map<int32_t, llama_kv_qref_layer>> seq_layers;

    // chained user eval callback
    ggml_backend_sched_eval_callback user_cb = nullptr;
    void *                           user_ud = nullptr;

    void clear();
    void clear_seq(llama_seq_id seq_id);

    static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data);
};

llama_kv_cache * llama_kv_compact_find_cache(llama_context * ctx);

int32_t llama_kv_compact_seq_used_impl(llama_context * ctx, llama_seq_id seq_id);

int32_t llama_kv_compact_run(
        llama_context * ctx,
         llama_seq_id   seq_id,
        const llama_kv_compact_params & params,
        const llama_kv_qref_recorder * recorder);
