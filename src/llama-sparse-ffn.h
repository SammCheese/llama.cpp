#pragma once

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

struct llama_sparse_ffn_layer {
    int32_t il     = -1;
    int32_t n_embd = 0;
    int32_t n_ff   = 0;
    ggml_type down_t_type = GGML_TYPE_Q8_0;
    size_t    down_t_row_bytes = 0;
    std::vector<uint8_t> down_t; // [n_embd, n_ff] column-major quantized ffn_down
    std::vector<float>   neuron_scale; // [n_ff] ||W_down[:, j]||_2 * ||W_up[j]||_2

    // runtime config shared with custom op
    int32_t act_op      = 0; // 0 = GELU (tanh approx), 1 = SiLU, 2 = GELU_ERF
    float   keep_energy = 0.0f;
    class llama_sparse_ffn_cache * parent = nullptr;
};

class llama_sparse_ffn_cache {
public:
    llama_sparse_ffn_cache(const llama_model & model, float keep_energy, int32_t n_threads);
    ~llama_sparse_ffn_cache();

    bool empty() const { return n_cached_layers == 0; }
    bool has_layer(int32_t il) const;
    int32_t max_batch() const { return n_max_batch; }
    size_t total_bytes() const { return n_total_bytes; }

    llama_sparse_ffn_layer * get_layer(int32_t il, int32_t act_op);

    // custom3 op: dst[n_embd, n_tok] = sparse_ffn(cur=a, gate=b, up=c)
    static void compute_op(
            struct ggml_tensor * dst,
            const struct ggml_tensor * a,
            const struct ggml_tensor * b,
            const struct ggml_tensor * c,
            int ith,
            int nth,
            void * userdata);

    // shared scratch for multi-threaded n_tokens < nth reduction
    static constexpr int MAX_THREADS = 64;
    std::vector<float> thread_y;
    std::atomic<int>   done_count { 0 };
    std::atomic<uint64_t> stat_neurons_active { 0 };
    std::atomic<uint64_t> stat_neurons_total  { 0 };

private:
    std::vector<std::unique_ptr<llama_sparse_ffn_layer>> layers;
    int32_t n_cached_layers = 0;
    int32_t n_max_batch     = 8;
    int32_t max_n_embd      = 0;
    size_t  n_total_bytes   = 0;
};

using llama_sparse_ffn_cache_ptr = std::unique_ptr<llama_sparse_ffn_cache>;
