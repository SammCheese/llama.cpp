#include "models.h"
#include "../llama-mmap.h"
#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"

#include <cmath>
#include <cstring>

void llama_model_gemma4::load_arch_hparams(llama_model_loader & ml) {
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_kv_shared_layers = 0;
    ml.get_key(LLM_KV_ATTENTION_SHARED_KV_LAYERS, n_kv_shared_layers, false);

    hparams.n_layer_kv_from_start = hparams.n_layer_all - (int32_t)n_kv_shared_layers;
    hparams.f_attention_scale     = 1.0f; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)

    // shared layers read the KV of the last layer with own KV and the same SWA type
    GGML_ASSERT(hparams.n_layer_kv_from_start >= 2);
    for (uint32_t il = hparams.n_layer_kv_from_start; il < hparams.n_layer_all; il++) {
        hparams.kv_source_impl[il] = hparams.n_layer_kv_from_start - (hparams.is_swa(il) ? 2 : 1);
    }

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,    hparams.n_embd_head_k_swa);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,  hparams.n_embd_head_v_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_ATTENTION_COMPACT_KV_PREPERMUTED, hparams.compact_kv_prepermuted, false);

    // when non_causal is set, the model will use bidirectional attention on SWA layers only, while dense layers will remain causal
    // ref: use_bidirectional_attention == "vision" in HF config
    // note: E2B/E4B are always causal, bypassing this logic
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_ONLY;

    switch (hparams.n_layer()) {
        case 30: type = LLM_TYPE_26B_A4B; break;
        case 35: type = LLM_TYPE_E2B; break;
        case 42: type = LLM_TYPE_E4B; break;
        case 48: type = LLM_TYPE_12B; break;
        case 60: type = LLM_TYPE_31B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_gemma4::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const uint32_t n_embd_per_layer = hparams.n_embd_per_layer;
    const int64_t  n_ff_exp         = hparams.n_ff_exp();

    if (n_embd_head_k != n_embd_head_v) {
        throw std::runtime_error("Gemma 4 requires n_embd_head_k == n_embd_head_v");
    }
    if (hparams.n_embd_head_k_swa != hparams.n_embd_head_v_swa) {
        throw std::runtime_error("Gemma 4 requires n_embd_head_k_swa == n_embd_head_v_swa");
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    if (n_embd_per_layer > 0) {
        per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),    {n_embd_per_layer * n_layer, n_vocab}, TENSOR_READ_LAZY);
        per_layer_model_proj = create_tensor(tn(LLM_TENSOR_PER_LAYER_MODEL_PROJ, "weight", 0), {n_embd, n_embd_per_layer * n_layer}, 0);
        per_layer_proj_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ_NORM,  "weight", 0), {n_embd_per_layer}, 0);
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    int rope_freqs_flag = 0;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_embd_k    = hparams.n_embd_k_gqa(i);
        const int64_t n_embd_v    = hparams.n_embd_v_gqa(i);
        const int     kv_flags    = hparams.has_kv(i) ? 0 : TENSOR_NOT_REQUIRED;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // note: use_alternative_attention (v_proj is optional, if it's not present, use k_proj)
        layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i),
            {n_embd, n_embd_head * n_head + n_embd_k + n_embd_v}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        if (!layer.wqkv) {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head * n_head}, 0);
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, n_embd_k}, kv_flags);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_v}, TENSOR_NOT_REQUIRED);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head * n_head, n_embd}, 0);

        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), {n_embd_head}, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), {n_embd_head}, kv_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.out_scale = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), {1u}, TENSOR_NOT_REQUIRED);

        if (!hparams.is_swa(i)) {
            // full_attention layers use rope_freqs for proportional rope (optional when pre-permuted)
            const int rf_flags = rope_freqs_flag | (hparams.compact_kv_prepermuted ? TENSOR_NOT_REQUIRED : 0);
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_embd_head/2}, rf_flags);
            if (layer.rope_freqs) {
                rope_freqs_flag = TENSOR_DUPLICATED;
            }
        }

        // handle use_double_wide_mlp
        int64_t n_ff_cur = hparams.n_ff(i);

        // for expert layers, we use normal FFN as shared expert (same as python code)
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff_cur}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff_cur}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_cur, n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // MoE router
        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED | TENSOR_NO_SCALE);
        bool has_expert = layer.ffn_gate_inp != nullptr;

        // norm
        if (has_expert) {
            layer.ffn_gate_inp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "scale", i), {n_embd}, TENSOR_NOT_REQUIRED);

            layer.ffn_pre_norm_2  = create_tensor(tn(LLM_TENSOR_FFN_PRE_NORM_2,  "weight", i), {n_embd}, 0);
            layer.ffn_post_norm_1 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_1, "weight", i), {n_embd}, 0);
            layer.ffn_post_norm_2 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_2, "weight", i), {n_embd}, 0);

            // MoE FFN
            layer.ffn_gate_up_exps  = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS,  "weight", i), {n_embd, n_ff_exp * 2, n_expert}, TENSOR_NOT_REQUIRED);

            if (layer.ffn_gate_up_exps == nullptr) {
                layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            }

            layer.ffn_down_exps     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,     "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

            // per-expert scale will be loaded as down_exps_s at the end of the current switch case
        }

        // per-layer embeddings
        if (n_embd_per_layer > 0) {
            layer.per_layer_inp_gate   = create_tensor(tn(LLM_TENSOR_PER_LAYER_INP_GATE,  "weight", i), {n_embd, n_embd_per_layer}, 0);
            layer.per_layer_proj       = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ,      "weight", i), {n_embd_per_layer, n_embd}, 0);
            layer.per_layer_post_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_POST_NORM, "weight", i), {n_embd}, 0);
        }
    }

    // enable compact K=V cache when all global KV layers share K/V (no wv/wqkv) with proportional RoPE
    {
        const char * env_compact_disable = getenv("LLAMA_KV_COMPACT_DISABLE");
        bool can_compact = (env_compact_disable == nullptr || atoi(env_compact_disable) == 0) &&
                           hparams.n_embd_head_k_full == hparams.n_embd_head_v_full &&
                           hparams.n_embd_head_k_full >= 256 &&
                           (hparams.n_embd_head_k_full / 4) % 64 == 0;
        bool has_global_kv = false;
        for (int i = 0; i < n_layer && can_compact; ++i) {
            if (!hparams.is_swa(i) && hparams.has_kv(i)) {
                has_global_kv = true;
                if (layers[i].wv != nullptr || layers[i].wqkv != nullptr ||
                        (!hparams.compact_kv_prepermuted && layers[i].rope_freqs == nullptr)) {
                    can_compact = false;
                }
            }
        }
        hparams.n_embd_head_k_eq_v_rot = (can_compact && has_global_kv) ? (hparams.n_embd_head_k_full / 4) : 0;
        if (hparams.compact_kv_prepermuted && hparams.n_embd_head_k_eq_v_rot == 0) {
            throw std::runtime_error("compact_kv_prepermuted model requires compact K=V cache (do not set LLAMA_KV_COMPACT_DISABLE)");
        }
    }
}

llama_model::memory_layers llama_model_gemma4::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.reuse = [this](int32_t il) -> int32_t {
        return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
    };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_gemma4::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// get 2D slice view from a 3D tensor, the idx corresponds to the 3rd dim
static ggml_tensor * gemma4_view_2d_slice(ggml_context * ctx0, ggml_tensor * x, int idx) {
    GGML_ASSERT(idx < (int) x->ne[2]);
    return ggml_view_2d(ctx0, x, x->ne[0], x->ne[1], x->nb[1], idx * x->nb[2]);
}

class llm_graph_input_gemma4_prune : public llm_graph_input_i {
    int64_t n_slices;
    int64_t n_slice_tokens;
    int64_t n_slice_outputs;
public:
    ggml_tensor * full_mask      = nullptr;
    ggml_tensor * full_mask_swa  = nullptr;
    ggml_tensor * out_mask       = nullptr;
    ggml_tensor * out_mask_swa   = nullptr;
    ggml_tensor * inp_prune_ids  = nullptr;
    ggml_tensor * inp_prune_keep = nullptr;
    llm_graph_input_gemma4_prune(int64_t n_slices, int64_t n_slice_tokens, int64_t n_slice_outputs)
            : n_slices(n_slices), n_slice_tokens(n_slice_tokens), n_slice_outputs(n_slice_outputs) {}

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    static int64_t max_outputs_per_slice(
        const llama_ubatch & ubatch, int64_t n_slices, int64_t n_slice_tokens
    );
};

class llm_graph_input_parallel_branch : public llm_graph_input_i {
    int64_t  n_embd;
    int32_t  il_start;
    int32_t  il_end;
    int32_t  n_branches;
    int32_t  n_repeats;
    uint32_t base_seed;
    float    noise_scale;
    bool     noise_dynamic;
    const std::vector<std::vector<float>> * branch_cvecs;
    uint64_t step = 0;
    std::vector<float> seed_buf;
    bool     seed_computed = false;

    static uint64_t splitmix64(uint64_t & x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    static double u01(uint64_t & state) {
        // uniform in (0, 1]
        return ((splitmix64(state) >> 11) + 1.0) * (1.0 / 9007199254740992.0);
    }

    bool branch_has_cvec(int32_t b) const {
        return branch_cvecs != nullptr && (size_t) b < branch_cvecs->size() && !(*branch_cvecs)[b].empty();
    }

public:
    ggml_tensor * seed_dirs = nullptr; // [n_embd, 1, n_branches, n_repeats]
    ggml_tensor * cvec_dirs = nullptr; // [n_embd, 1, n_branches, n_par_layers] (optional)

    llm_graph_input_parallel_branch(
            int64_t n_embd, int32_t il_start, int32_t il_end,
            int32_t n_branches, int32_t n_repeats, uint32_t base_seed,
            float noise_scale, bool noise_dynamic,
            const std::vector<std::vector<float>> * branch_cvecs)
            : n_embd(n_embd), il_start(il_start), il_end(il_end),
              n_branches(n_branches), n_repeats(n_repeats), base_seed(base_seed),
              noise_scale(noise_scale), noise_dynamic(noise_dynamic),
              branch_cvecs(branch_cvecs) {}

    void set_input(const llama_ubatch *) override {
        if (seed_dirs != nullptr) {
            if (noise_dynamic || !seed_computed) {
                seed_buf.assign((size_t) n_embd * n_branches * n_repeats, 0.0f);
                const uint64_t cur_step = noise_dynamic ? step++ : 0ull;

                for (int32_t r = 0; r < n_repeats; ++r) {
                    std::vector<std::vector<double>> basis;
                    basis.reserve((size_t) n_branches);

                    // branch 0 is the unperturbed anchor; generate orthogonal unit directions for seeded branches 1..B-1
                    for (int32_t b = 1; b < n_branches; ++b) {
                        if (branch_has_cvec(b) || noise_scale <= 0.0f) {
                            continue;
                        }
                        uint64_t st = ((uint64_t) base_seed << 32) ^
                                      ((uint64_t) b * 0x9e3779b97f4a7c15ull) ^
                                      ((uint64_t) r * 0xbf58476d1ce4e5b9ull) ^
                                      (cur_step * 0x94d049bb133111ebull);
                        std::vector<double> v((size_t) n_embd);
                        for (int64_t i = 0; i < n_embd; i += 2) {
                            const double r0 = std::sqrt(-2.0 * std::log(u01(st)));
                            const double th = 6.28318530717958647692 * u01(st);
                            v[(size_t) i] = r0 * std::cos(th);
                            if (i + 1 < n_embd) {
                                v[(size_t) i + 1] = r0 * std::sin(th);
                            }
                        }
                        for (const auto & u : basis) {
                            double dot = 0.0;
                            for (int64_t i = 0; i < n_embd; ++i) {
                                dot += v[(size_t) i] * u[(size_t) i];
                            }
                            for (int64_t i = 0; i < n_embd; ++i) {
                                v[(size_t) i] -= dot * u[(size_t) i];
                            }
                        }
                        double n2 = 0.0;
                        for (int64_t i = 0; i < n_embd; ++i) {
                            n2 += v[(size_t) i] * v[(size_t) i];
                        }
                        const double inv = n2 > 1e-12 ? 1.0 / std::sqrt(n2) : 0.0;
                        float * dst = seed_buf.data() + ((size_t) r * n_branches + b) * (size_t) n_embd;
                        for (int64_t i = 0; i < n_embd; ++i) {
                            v[(size_t) i] *= inv;
                            dst[i] = (float) (v[(size_t) i] * (double) noise_scale);
                        }
                        basis.push_back(std::move(v));
                    }
                }
                seed_computed = true;
            }
            // always upload because ggml_gallocr may reuse input tensor memory after consumption
            ggml_backend_tensor_set(seed_dirs, seed_buf.data(), 0, seed_buf.size() * sizeof(float));
        }

        if (cvec_dirs != nullptr) {
            const int32_t n_par = il_end - il_start + 1;
            std::vector<float> buf((size_t) n_embd * n_branches * n_par, 0.0f);
            for (int32_t il = il_start; il <= il_end; ++il) {
                if (il <= 0) {
                    continue; // cvec data starts at layer 1
                }
                const size_t src_off = (size_t) (il - 1) * (size_t) n_embd;
                const int32_t slot = il - il_start;
                for (int32_t b = 0; b < n_branches; ++b) {
                    if (!branch_has_cvec(b)) {
                        continue;
                    }
                    const auto & cv = (*branch_cvecs)[b];
                    if (src_off + (size_t) n_embd <= cv.size()) {
                        float * dst = buf.data() + ((size_t) slot * n_branches + b) * (size_t) n_embd;
                        std::memcpy(dst, cv.data() + src_off, (size_t) n_embd * sizeof(float));
                    }
                }
            }
            ggml_backend_tensor_set(cvec_dirs, buf.data(), 0, buf.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto & cp = params.cparams;
        const int32_t clamped_end = std::min<int32_t>(cp.parallel_layer_end, (int32_t) params.model->hparams.n_layer() - 1);
        if (cp.parallel_layer_start != il_start ||
            clamped_end             != il_end ||
            cp.parallel_n_branches  != n_branches ||
            cp.parallel_n_repeats   != n_repeats ||
            cp.parallel_seed        != base_seed ||
            cp.parallel_noise_scale != noise_scale ||
            cp.parallel_noise_dynamic != noise_dynamic) {
            return false;
        }
        bool any_cv = false;
        if (params.parallel_branch_cvecs != nullptr) {
            for (int32_t b = 0; b < n_branches && (size_t) b < params.parallel_branch_cvecs->size(); ++b) {
                if (!(*params.parallel_branch_cvecs)[b].empty()) {
                    any_cv = true;
                    break;
                }
            }
        }
        return any_cv == (cvec_dirs != nullptr);
    }
};

llama_model_gemma4::graph::graph(const llm_graph_params & params) :
        llm_graph_context(params),
        n_embd_per_layer(model.hparams.n_embd_per_layer) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    // do the PLE first to guarantee it is done in the host buffer
    // ref: https://github.com/ggml-org/llama.cpp/pull/30160
    ggml_tensor * inp_per_layer = nullptr;
    if (model.per_layer_tok_embd) {
        inp_per_layer = build_inp_per_layer();
        ggml_build_forward_expand(gf, inp_per_layer);
    }

    // important: do not normalize weights for raw embeddings input (i.e. encoded image emdeddings)
    inpL = build_inp_embd(model.tok_embd, sqrtf(n_embd));
    cb(inpL, "inp_scaled", -1);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    // TODO: is causal == true correct? might need some changes
    auto * inp_attn = build_attn_inp_kv_iswa();

    auto inp_attn_prune = *inp_attn;

    const bool needs_unmasked_nextn =
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;

    const int32_t dola_start = cparams.dola_layer_start;
    const int32_t dola_end   = dola_start >= 0 ? std::min<int32_t>(cparams.dola_layer_end, n_layer - 2) : -1;
    const bool use_dola =
        dola_start >= 0 && dola_end >= dola_start &&
        !cparams.embeddings &&
        n_outputs >= 1 && n_outputs <= 8;

    std::vector<bool> dola_tap(n_layer, false);
    if (use_dola) {
        const int32_t span = dola_end - dola_start + 1;
        const int32_t step = span > 6 ? 2 : 1;
        int32_t count = 0;
        for (int32_t il = dola_start; il <= dola_end && count < 6; il += step) {
            dola_tap[il] = true;
            ++count;
        }
        dola_tap[dola_end] = true;
    }

    // KV-shared layers do not write to the KV cache, so prune non-output token rows before the first KV-shared layer
    bool prune_shared = !needs_unmasked_nextn &&
                        hparams.n_layer_kv_from_start > 0 && hparams.n_layer_kv_from_start < n_layer &&
                        !cparams.embeddings && !use_dola;
    for (int il = (int) hparams.n_layer_kv_from_start; prune_shared && il <= n_layer; ++il) {
        prune_shared = !cparams.embeddings_layer_inp[il];
    }

    int64_t n_rows = n_tokens;

    ggml_tensor * inp_prune_ids = nullptr;
    ggml_tensor * inp_prune_keep = nullptr;
    ggml_tensor * inp_out_ids = prune_shared ? nullptr : build_inp_out_ids();

    const int32_t par_start = cparams.parallel_layer_start;
    const int32_t par_end   = par_start >= 0 ? std::min<int32_t>(cparams.parallel_layer_end, n_layer - 1) : -1;
    const int32_t par_B     = cparams.parallel_n_branches;
    const int32_t par_R     = std::max<int32_t>(1, cparams.parallel_n_repeats);

    const bool use_parallel =
        par_start >= 0 && par_end >= par_start && par_start < n_layer &&
        par_B >= 2 && par_B <= 8 &&
        !prune_shared &&
        n_tokens >= 1 && n_tokens * par_B <= 8 &&
        ubatch.n_seqs_unq == 1 &&
        inp_attn->self_attn_mask.raw->ne[3] == 1 &&
        inp_attn->self_attn_mask_swa.raw->ne[3] == 1;

    auto run_layer = [&](
            int il,
            ggml_tensor * inpL_in,
            ggml_tensor * inp_pos_cur,
            ggml_tensor * inp_pos_kv,
            llm_graph_input_attn_kv_iswa * attn_cur,
            int64_t n_rows_cur,
            bool record_layer_inp,
            ggml_tensor * branch_cvec_il) -> ggml_tensor * {
        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_v(il));

        const int64_t n_head    = hparams.n_head(il);
        const int64_t n_head_kv = hparams.n_head_kv(il);

        if (record_layer_inp) {
            res->t_layer_inp[il] = (n_rows_cur <= n_tokens)
                ? inpL_in
                : ggml_view_2d(ctx0, inpL_in, n_embd, n_tokens, inpL_in->nb[1], 0);
        }

        if (branch_cvec_il != nullptr) {
            ggml_tensor * h3 = ggml_reshape_3d(ctx0, inpL_in, n_embd, n_tokens, par_B);
            ggml_tensor * h_norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h3)));
            ggml_tensor * steered = ggml_add(ctx0, h3, branch_cvec_il);
            h3 = ggml_mul(ctx0, ggml_l2_norm(ctx0, steered, 1e-6f), h_norm);
            inpL_in = ggml_reshape_2d(ctx0, h3, n_embd, n_rows_cur);
        }

        // norm
        cur = build_norm(inpL_in, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // branch 0 slice used for KV cache writes when running parallel branches
        ggml_tensor * cur_kv = (n_rows_cur <= n_tokens)
            ? cur
            : ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);

        // Q projection (shared for both non-KV and KV layers)
        // this is to mirror Gemma4Attention in pytorch code
        ggml_tensor * qkv_fused = nullptr;
        ggml_tensor * Qcur;
        if (model.layers[il].wqkv) {
            qkv_fused = build_lora_mm(model.layers[il].wqkv, cur);
            cb(qkv_fused, "wqkv", il);
            const int64_t q_dim = n_embd_head * n_head;
            Qcur = ggml_view_2d(ctx0, qkv_fused, q_dim, n_rows_cur, qkv_fused->nb[1], 0);
            if (!ggml_is_contiguous(Qcur)) {
                Qcur = ggml_cont(ctx0, Qcur);
            }
        } else {
            Qcur = build_lora_mm(model.layers[il].wq, cur);
        }
        const int   il_kv      = (int) hparams.kv_source(il);
        const bool  is_compact = !hparams.is_swa(il) && attn_cur->mctx->get_base()->is_compact_k_eq_v();
        const float kq_scale   = hparams.f_attention_scale;

        {
            cb(Qcur, "Qcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_rows_cur);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos_cur, il);
            cb(Qcur, "Qcur_pos", il);
        }

        // self-attention
        if (is_compact) {
            const int64_t n_rot = attn_cur->mctx->get_base()->get_n_rot_k_eq_v();

            auto slice0 = [&](ggml_tensor * x, int64_t off, int64_t len) -> ggml_tensor * {
                return ggml_view_3d(ctx0, x, len, x->ne[1], x->ne[2], x->nb[1], x->nb[2], (size_t) off * ggml_element_size(x));
            };

            if (hparams.compact_kv_prepermuted) {
                // wq/wk/wo are pre-permuted: Q is already [Q_rot(128) | Q_unrot(384)] and wo expects [O_unrot(384) | O_rot(128)]
                if (model.layers[il_kv].attn_k_norm) {
                    ggml_tensor * w = model.layers[il_kv].attn_k_norm;
                    ggml_tensor * q_rot   = slice0(Qcur, 0, n_rot);
                    ggml_tensor * q_unrot = slice0(Qcur, n_rot, n_embd_head - n_rot);
                    q_unrot = ggml_mul(ctx0, ggml_cont(ctx0, q_unrot), ggml_view_1d(ctx0, w, n_embd_head - n_rot, (size_t) n_rot * ggml_element_size(w)));
                    Qcur = ggml_concat(ctx0, q_rot, q_unrot, 0);
                }

                ggml_tensor * KVcur = nullptr;
                if (hparams.has_kv(il)) {
                    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur_kv);
                    cb(Kcur, "Kcur", il);
                    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);

                    ggml_tensor * Vcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
                    cb(Vcur, "Vcur_normed", il);

                    ggml_tensor * K_for_rope = model.layers[il].attn_k_norm ? ggml_mul(ctx0, Vcur, model.layers[il].attn_k_norm) : Vcur;
                    ggml_tensor * K_pos = build_rope(K_for_rope, inp_pos_kv, il);
                    cb(K_pos, "Kcur_pos", il);

                    // K_pos is already [K_rot(128) | V_unrot(384)]; append V_rot(128) for 640 values per KV head
                    KVcur = ggml_concat(ctx0, K_pos, slice0(Vcur, 0, n_rot), 0);
                }

                cur = build_attn(attn_cur, model.layers[il].wo, nullptr,
                        Qcur, KVcur, nullptr, nullptr, nullptr, nullptr, kq_scale, il);
            } else {
                const int64_t half_head  = n_embd_head / 2;
                const int64_t half_rot   = n_rot / 2;
                const int64_t half_unrot = half_head - half_rot;

                // reorder Q to [Q_rot(128) | Q_unrot(384)] matching K view [0..511]
                ggml_tensor * q_a = slice0(Qcur, 0,                    half_rot);
                ggml_tensor * q_b = slice0(Qcur, half_rot,             half_unrot);
                ggml_tensor * q_c = slice0(Qcur, half_head,            half_rot);
                ggml_tensor * q_d = slice0(Qcur, half_head + half_rot, half_unrot);

                if (model.layers[il_kv].attn_k_norm) {
                    ggml_tensor * w = model.layers[il_kv].attn_k_norm;
                    q_b = ggml_mul(ctx0, ggml_cont(ctx0, q_b), ggml_view_1d(ctx0, w, half_unrot, (size_t) half_rot * ggml_element_size(w)));
                    q_d = ggml_mul(ctx0, ggml_cont(ctx0, q_d), ggml_view_1d(ctx0, w, half_unrot, (size_t) (half_head + half_rot) * ggml_element_size(w)));
                }

                Qcur = ggml_concat(ctx0,
                        ggml_concat(ctx0, q_a, q_c, 0),
                        ggml_concat(ctx0, q_b, q_d, 0), 0);

                ggml_tensor * KVcur = nullptr;
                if (hparams.has_kv(il)) {
                    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur_kv);
                    cb(Kcur, "Kcur", il);
                    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);

                    ggml_tensor * Vcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
                    cb(Vcur, "Vcur_normed", il);

                    ggml_tensor * K_for_rope = model.layers[il].attn_k_norm ? ggml_mul(ctx0, Vcur, model.layers[il].attn_k_norm) : Vcur;
                    ggml_tensor * K_pos = build_rope(K_for_rope, inp_pos_kv, il);
                    cb(K_pos, "Kcur_pos", il);

                    // pack [K_rot(128) | V_unrot(384) | V_rot(128)] = 640 values per KV head
                    ggml_tensor * k_rot   = ggml_concat(ctx0, slice0(K_pos, 0, half_rot),        slice0(K_pos, half_head, half_rot), 0);
                    ggml_tensor * v_unrot = ggml_concat(ctx0, slice0(Vcur, half_rot, half_unrot), slice0(Vcur, half_head + half_rot, half_unrot), 0);
                    ggml_tensor * v_rot   = ggml_concat(ctx0, slice0(Vcur, 0, half_rot),         slice0(Vcur, half_head, half_rot), 0);
                    KVcur = ggml_concat(ctx0, ggml_concat(ctx0, k_rot, v_unrot, 0), v_rot, 0);
                }

                cur = build_attn(attn_cur, nullptr, nullptr,
                        Qcur, KVcur, nullptr, nullptr, nullptr, nullptr, kq_scale, il);

                // un-permute attention output [O_B | O_D | O_A | O_C] -> [O_A | O_B | O_C | O_D] before wo
                cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_rows_cur);
                ggml_tensor * o_b = slice0(cur, 0,                         half_unrot);
                ggml_tensor * o_d = slice0(cur, half_unrot,                half_unrot);
                ggml_tensor * o_a = slice0(cur, 2 * half_unrot,            half_rot);
                ggml_tensor * o_c = slice0(cur, 2 * half_unrot + half_rot, half_rot);
                cur = ggml_concat(ctx0,
                        ggml_concat(ctx0, o_a, o_b, 0),
                        ggml_concat(ctx0, o_c, o_d, 0), 0);
                cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_rows_cur);
                cur = build_lora_mm(model.layers[il].wo, cur);
            }
        } else if (hparams.has_kv(il)) {
            ggml_tensor * Kcur;
            ggml_tensor * Vcur;
            if (qkv_fused) {
                const int64_t q_dim = n_embd_head * n_head;
                const int64_t k_dim = n_embd_head * n_head_kv;
                const int64_t v_dim = n_embd_head * n_head_kv;
                const size_t  esize = ggml_element_size(qkv_fused);
                Kcur = ggml_view_2d(ctx0, qkv_fused, k_dim, n_tokens, qkv_fused->nb[1], q_dim * esize);
                Vcur = ggml_view_2d(ctx0, qkv_fused, v_dim, n_tokens, qkv_fused->nb[1], (q_dim + k_dim) * esize);
                if (!ggml_is_contiguous(Kcur)) {
                    Kcur = ggml_cont(ctx0, Kcur);
                }
                if (!ggml_is_contiguous(Vcur)) {
                    Vcur = ggml_cont(ctx0, Vcur);
                }
            } else {
                Kcur = build_lora_mm(model.layers[il].wk, cur_kv);
                Vcur = model.layers[il].wv
                       ? build_lora_mm(model.layers[il].wv, cur_kv)
                       : Kcur; // if v_proj is not present, use Kcur as Vcur
            }
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);

            cb(Kcur, "Kcur_normed", il);
            cb(Vcur, "Vcur_normed", il);

            Kcur = build_rope(Kcur, inp_pos_kv, il);

            cb(Kcur, "Kcur_pos", il);

            cur = build_attn(attn_cur, model.layers[il].wo,
                    nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    kq_scale, il);
        } else {
            // reuse KV cache of earlier layers
            cur = build_attn(attn_cur,
                    model.layers[il].wo, nullptr,
                    Qcur, nullptr, nullptr, nullptr, nullptr, nullptr, kq_scale, il);
        }

        if (il == 0 && inp_per_layer) {
            // fold per_layer_input_scale (1/sqrt(2)) from project_per_layer_inputs() into tok_embd_scale
            const float tok_embd_scale = sqrtf((float) n_embd_per_layer) / sqrtf(2.0f);

            inp_per_layer = ggml_scale     (ctx0, inp_per_layer, tok_embd_scale);
            inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_per_layer, n_layer, inp_per_layer->ne[1]);

            // inp_per_layer shape: [n_embd_per_layer, n_tokens, n_layer]
            inp_per_layer = project_per_layer_inputs(inpL, inp_per_layer);
        }

        // keep all rows when extracting unmasked nextn embeddings (MTP target needs the hidden state for every token)
        if (!prune_shared && n_rows_cur == n_tokens && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur     = ggml_get_rows(ctx0,     cur, inp_out_ids);
            inpL_in = ggml_get_rows(ctx0, inpL_in, inp_out_ids);
        }
        cur = build_norm(cur,
                model.layers[il].attn_post_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * attn_out = ggml_add(ctx0, cur, inpL_in);
        cb(attn_out, "attn_out", il);

        // feed-forward network
        const bool is_moe_layer = model.layers[il].ffn_gate_inp != nullptr;
        if (is_moe_layer) {
            // MLP (shared exp)
            ggml_tensor * cur_mlp = build_norm(attn_out,
                    model.layers[il].ffn_norm, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_mlp, "ffn_norm_1", il);

            cur_mlp = build_ffn(cur_mlp,
                    model.layers[il].ffn_up,   nullptr,
                    model.layers[il].ffn_gate, nullptr,
                    model.layers[il].ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cur_mlp = build_norm(cur_mlp,
                    model.layers[il].ffn_post_norm_1, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_mlp, "ffn_mlp", il);

            // Expert FFN
            ggml_tensor * cur_moe = build_norm(attn_out,
                    model.layers[il].ffn_pre_norm_2, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_moe, "ffn_norm_2", il);

            // custom MoE logits calculation (router operates on attn_out, not cur)
            ggml_tensor * logits;
            if (model.layers[il].ffn_gate_inp_s) {
                ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
                tmp = ggml_scale(ctx0, tmp, 1.0f / sqrtf((float) n_embd));
                tmp = ggml_mul(ctx0, tmp, model.layers[il].ffn_gate_inp_s);
                logits = build_lora_mm(model.layers[il].ffn_gate_inp, tmp);
            } else {
                // ffn_gate_inp.weight already has ffn_gate_inp.scale / sqrt(n_embd) folded in
                ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
                logits = build_lora_mm(model.layers[il].ffn_gate_inp, tmp);
            }
            cb(logits, "ffn_moe_logits", il);

            cur_moe = build_moe_ffn(cur_moe,
                    nullptr, // gate_inp
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    nullptr, // exp_probs_b (not used for gemma4)
                    n_expert, n_expert_used,
                    LLM_FFN_GELU, true,
                    1.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                    il, logits,
                    model.layers[il].ffn_gate_up_exps,
                    nullptr, nullptr, 1e-5f,
                    cur_mlp);
            cur_moe = build_norm(cur_moe,
                    model.layers[il].ffn_post_norm_2, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_moe, "ffn_moe", il);

            cur = ggml_add(ctx0, cur_mlp, cur_moe);
            cb(cur, "ffn_moe_combined", il);
        } else {
            cur = build_norm(attn_out,
                    model.layers[il].ffn_norm, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   nullptr,
                    model.layers[il].ffn_gate, nullptr,
                    model.layers[il].ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }
        cur = build_norm(cur,
                model.layers[il].ffn_post_norm, nullptr,
                LLM_NORM_RMS, -1);
        cb(cur, "ffn_post_norm", il);

        // residual connection
        cur = ggml_add(ctx0, cur, attn_out);

        // per-layer embedding
        if (inp_per_layer) {
            ggml_tensor * pe_in = cur;
            cb(cur, "pe_in", il);

            cur = build_lora_mm(model.layers[il].per_layer_inp_gate, cur); // [n_embd_per_layer, n_rows_cur]
            cur = ggml_gelu(ctx0, cur);

            ggml_tensor * inp_this_layer = gemma4_view_2d_slice(ctx0, inp_per_layer, il); // [n_embd_per_layer, n_tokens]

            if (prune_shared && !hparams.has_kv(il)) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_prune_ids);
            } else if (n_rows_cur == n_tokens && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_out_ids);
            } else if (n_rows_cur > n_tokens) {
                inp_this_layer = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, inp_this_layer, inp_this_layer->ne[0], n_tokens, par_B, 1), inp_this_layer->ne[0], n_rows_cur);
            }

            cur = ggml_mul(ctx0, cur, inp_this_layer);
            cur = build_lora_mm(model.layers[il].per_layer_proj, cur); // [n_embd, n_rows_cur]
            cur = build_norm(cur, model.layers[il].per_layer_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "per_layer_embd_out", il);

            // residual connection
            cur = ggml_add(ctx0, pe_in, cur);
        }

        // layer_scalar
        if (model.layers[il].out_scale) {
            cur = ggml_mul(ctx0, cur, model.layers[il].out_scale);
            cb(cur, "out_scaled", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        return cur;
    };

    std::vector<ggml_tensor *> dola_h;

    if (!use_parallel) {
        for (int il = 0; il < n_layer; ++il) {
            if (prune_shared && il == (int) hparams.n_layer_kv_from_start) {
                ggml_tensor * full     = inp_attn->self_attn_mask.raw;
                ggml_tensor * full_swa = inp_attn->self_attn_mask_swa.raw;

                const int64_t n_slices = full->ne[3], n_slice_tokens = full->ne[1];
                const int64_t n_slice_outputs = llm_graph_input_gemma4_prune::max_outputs_per_slice(ubatch, n_slices, n_slice_tokens);

                n_rows = n_slices * n_slice_outputs;

                auto prune_input = std::make_unique<llm_graph_input_gemma4_prune>(n_slices, n_slice_tokens, n_slice_outputs);
                prune_input->full_mask = full;
                prune_input->full_mask_swa = full_swa;
                prune_input->out_mask = ggml_new_tensor_4d(ctx0, full->type, full->ne[0], n_slice_outputs, 1, n_slices);
                prune_input->out_mask_swa = ggml_new_tensor_4d(ctx0, full_swa->type, full_swa->ne[0], n_slice_outputs, 1, n_slices);
                prune_input->inp_prune_ids  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rows);
                prune_input->inp_prune_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);

                ggml_set_input(prune_input->out_mask);
                ggml_set_input(prune_input->out_mask_swa);
                ggml_set_input(prune_input->inp_prune_ids);
                ggml_set_input(prune_input->inp_prune_keep);

                inp_prune_ids  = prune_input->inp_prune_ids;
                inp_prune_keep = prune_input->inp_prune_keep;

                inpL = ggml_get_rows(ctx0, inpL, inp_prune_ids);
                inp_pos = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inp_pos, 1, n_tokens), inp_prune_ids), n_rows);

                inp_attn_prune.self_attn_mask.raw = prune_input->out_mask;
                inp_attn_prune.self_attn_mask_swa.raw = prune_input->out_mask_swa;
                inp_attn = &inp_attn_prune;

                res->add_input(std::move(prune_input));
            }

            inpL = run_layer(il, inpL, inp_pos, inp_pos, inp_attn, n_rows, true, nullptr);
            if (use_dola && dola_tap[il]) {
                dola_h.push_back(inpL);
            }
        }
    } else {
        for (int il = 0; il < par_start; ++il) {
            inpL = run_layer(il, inpL, inp_pos, inp_pos, inp_attn, n_tokens, true, nullptr);
            if (use_dola && dola_tap[il]) {
                dola_h.push_back(inpL);
            }
        }

        // prepare parallel branch inputs (orthogonal seeded directions and optional per-branch cvecs)
        bool any_branch_cvec = false;
        if (parallel_branch_cvecs != nullptr) {
            for (int32_t b = 0; b < par_B && (size_t) b < parallel_branch_cvecs->size(); ++b) {
                if (!(*parallel_branch_cvecs)[b].empty()) {
                    any_branch_cvec = true;
                    break;
                }
            }
        }

        auto par_input = std::make_unique<llm_graph_input_parallel_branch>(
                n_embd, par_start, par_end, par_B, par_R,
                cparams.parallel_seed, cparams.parallel_noise_scale, cparams.parallel_noise_dynamic,
                parallel_branch_cvecs);
        par_input->seed_dirs = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_embd, 1, par_B, par_R);
        ggml_set_input(par_input->seed_dirs);
        ggml_set_name(par_input->seed_dirs, "inp_parallel_seed_dirs");

        if (any_branch_cvec) {
            par_input->cvec_dirs = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_embd, 1, par_B, par_end - par_start + 1);
            ggml_set_input(par_input->cvec_dirs);
            ggml_set_name(par_input->cvec_dirs, "inp_parallel_cvec_dirs");
        }

        ggml_tensor * seed_dirs_t = par_input->seed_dirs;
        ggml_tensor * cvec_dirs_t = par_input->cvec_dirs;
        res->add_input(std::move(par_input));

        const int64_t n_rows_br = n_tokens * par_B;
        ggml_tensor * inp_pos_br = ggml_reshape_1d(ctx0, ggml_repeat_4d(ctx0, inp_pos, n_tokens, par_B, 1, 1), n_rows_br);

        auto inp_attn_br = *inp_attn;
        {
            ggml_tensor * m_full = inp_attn->self_attn_mask.raw;
            ggml_tensor * m_swa  = inp_attn->self_attn_mask_swa.raw;
            inp_attn_br.self_attn_mask.rows     = nullptr;
            inp_attn_br.self_attn_mask_swa.rows = nullptr;
            inp_attn_br.self_attn_mask.raw      = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, m_full, m_full->ne[0], m_full->ne[1], par_B, m_full->ne[3]), m_full->ne[0], m_full->ne[1] * par_B, 1, m_full->ne[3]);
            inp_attn_br.self_attn_mask_swa.raw  = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, m_swa,  m_swa->ne[0],  m_swa->ne[1],  par_B, m_swa->ne[3]),  m_swa->ne[0],  m_swa->ne[1]  * par_B, 1, m_swa->ne[3]);
        }

        const float w0 = cparams.parallel_anchor_weight;
        const float wb = (1.0f - w0) / (float) (par_B - 1);

        for (int32_t r = 0; r < par_R; ++r) {
            ggml_tensor * h_before = inpL;

            // fork into par_B streams and apply norm-preserving relative seeded perturbations at block entry
            ggml_tensor * h3 = ggml_repeat_4d(ctx0, inpL, n_embd, n_tokens, par_B, 1);
            ggml_tensor * seed_r = ggml_view_3d(ctx0, seed_dirs_t, n_embd, 1, par_B,
                    seed_dirs_t->nb[1], seed_dirs_t->nb[2], (size_t) r * seed_dirs_t->nb[3]);
            if (n_tokens > 1) {
                seed_r = ggml_repeat_4d(ctx0, seed_r, n_embd, n_tokens, par_B, 1);
            }
            ggml_tensor * h_norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h3)));
            ggml_tensor * h_pert = ggml_add(ctx0, h3, ggml_mul(ctx0, seed_r, h_norm));
            h3 = ggml_mul(ctx0, ggml_l2_norm(ctx0, h_pert, 1e-6f), h_norm);

            ggml_tensor * br = ggml_reshape_2d(ctx0, h3, n_embd, n_rows_br);

            for (int il = par_start; il <= par_end; ++il) {
                ggml_tensor * cvec_il = nullptr;
                if (cvec_dirs_t != nullptr) {
                    const int32_t slot = il - par_start;
                    cvec_il = ggml_view_3d(ctx0, cvec_dirs_t, n_embd, 1, par_B,
                            cvec_dirs_t->nb[1], cvec_dirs_t->nb[2], (size_t) slot * cvec_dirs_t->nb[3]);
                }
                br = run_layer(il, br, inp_pos_br, inp_pos, &inp_attn_br, n_rows_br, r == 0, cvec_il);
                if (use_dola && r + 1 == par_R && dola_tap[il]) {
                    dola_h.push_back(ggml_view_2d(ctx0, br, n_embd, n_tokens, br->nb[1], 0));
                }
            }

            // merge all par_B streams back to [n_embd, n_tokens], preserving anchor norm ||b0||
            ggml_tensor * b0 = ggml_view_2d(ctx0, br, n_embd, n_tokens, br->nb[1], 0);
            ggml_tensor * h_mix = ggml_scale(ctx0, b0, w0);
            for (int32_t b = 1; b < par_B; ++b) {
                ggml_tensor * bi = ggml_view_2d(ctx0, br, n_embd, n_tokens, br->nb[1], (size_t) b * (size_t) n_tokens * br->nb[1]);
                h_mix = ggml_add(ctx0, h_mix, ggml_scale(ctx0, bi, wb));
            }
            ggml_tensor * target_norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, b0)));
            ggml_tensor * h_merged = ggml_mul(ctx0, ggml_l2_norm(ctx0, h_mix, 1e-6f), target_norm);

            if (r + 1 < par_R) {
                // damp repeat jump and restore entry norm ||h_before|| before re-entering par_start
                const float alpha = cparams.parallel_repeat_alpha;
                ggml_tensor * prev_norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h_before)));
                ggml_tensor * h_blend = ggml_add(ctx0, ggml_scale(ctx0, h_before, 1.0f - alpha), ggml_scale(ctx0, h_merged, alpha));
                inpL = ggml_mul(ctx0, ggml_l2_norm(ctx0, h_blend, 1e-6f), prev_norm);
            } else {
                inpL = h_merged;
            }
        }

        if (par_end == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        for (int il = par_end + 1; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, inp_pos, inp_pos, inp_attn, n_tokens, true, nullptr);
            if (use_dola && dola_tap[il]) {
                dola_h.push_back(inpL);
            }
        }
    }
    cur = inpL;
    if (prune_shared) {
        cur = ggml_get_rows(ctx0, cur, inp_prune_keep);
    }

    cur = build_norm(cur,
            model.output_norm, nullptr,
            LLM_NORM_RMS, -1);

    // Expose the post-output-norm hidden state (the LM-head input feature) so that
    // MTP draft contexts can read it via llama_get_embeddings_nextn_ith() as the
    // recurrent h input. This matches the reference (transformers/vLLM/SGLang),
    // which feeds the drafter the target's post-final-norm hidden state.
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (use_dola && !dola_h.empty()) {
        const int32_t dola_k = std::min<int32_t>(std::max<int32_t>(cparams.dola_top_k, 8), (int32_t) std::min<int64_t>(256, cur->ne[0]));
        const int64_t n_out  = cur->ne[1];
        const int64_t n_m    = (int64_t) dola_h.size();

        // project premature hidden states only onto the top-K final candidate rows of lm_head
        ggml_tensor * top_ids = ggml_top_k(ctx0, cur, dola_k); // [K, n_out]
        ggml_set_output(top_ids);
        ggml_build_forward_expand(gf, top_ids);

        ggml_tensor * top_ids_flat = ggml_reshape_1d(ctx0, top_ids, dola_k * n_out);
        ggml_tensor * w_sub = ggml_get_rows(ctx0, model.output, top_ids_flat); // [n_embd, K * n_out]
        w_sub = ggml_reshape_3d(ctx0, w_sub, n_embd, dola_k, n_out);

        ggml_tensor * h_stack = nullptr;
        for (int64_t m = 0; m < n_m; ++m) {
            ggml_tensor * hm = dola_h[m];
            if (prune_shared) {
                hm = ggml_get_rows(ctx0, hm, inp_prune_keep);
            }
            if (hm->ne[1] != n_out) {
                GGML_ASSERT(inp_out_ids != nullptr);
                hm = ggml_get_rows(ctx0, hm, inp_out_ids);
            }
            if (!ggml_is_contiguous(hm)) {
                hm = ggml_cont(ctx0, hm);
            }
            hm = ggml_reshape_3d(ctx0, hm, n_embd, 1, n_out);
            h_stack = (h_stack == nullptr) ? hm : ggml_concat(ctx0, h_stack, hm, 1);
        }
        h_stack = build_norm(h_stack, model.output_norm, nullptr, LLM_NORM_RMS, -1); // [n_embd, M, n_out]

        ggml_tensor * dola_logits = ggml_mul_mat(ctx0, w_sub, h_stack); // [K, M, n_out]
        if (hparams.f_final_logit_softcapping) {
            dola_logits = ggml_scale(ctx0, dola_logits, 1.0f / hparams.f_final_logit_softcapping);
            dola_logits = ggml_tanh(ctx0, dola_logits);
            dola_logits = ggml_scale(ctx0, dola_logits, hparams.f_final_logit_softcapping);
        }
        ggml_set_output(dola_logits);
        ggml_build_forward_expand(gf, dola_logits);

        res->t_dola_ids    = top_ids;
        res->t_dola_logits = dola_logits;
    }
}

class llm_graph_input_gemma4_ple : public llm_graph_input_i {
public:
    llm_graph_input_gemma4_ple(const llama_model & model) : model(model) {}

    void set_input(const llama_ubatch * ubatch) override {
        ggml_tensor * ple = model.per_layer_tok_embd;

        if (emb != nullptr || emb0 != nullptr) {
            const int32_t padding = 0;
            const int32_t * ids   = ubatch->token ? ubatch->token : &padding;
            const size_t n_rows   = ubatch->token ? (size_t) ubatch->n_tokens : 1u;
            ggml_tensor * target  = ubatch->token ? emb : emb0;
            const int64_t row_dim = ple->ne[0];

            emb_buf.resize(n_rows * (size_t) row_dim);
            bool ok = model.ple_row_reader &&
                model.ple_row_reader->gather_f32(ids, n_rows, ple->type, row_dim, emb_buf.data());
            if (!ok) {
                const auto * base = (const uint8_t *) ple->data;
                ggml_to_float_t to_float = ggml_get_type_traits(ple->type)->to_float;
                for (size_t i = 0; i < n_rows; ++i) {
                    const uint8_t * raw = base + (size_t) ids[i] * ple->nb[1];
                    float * dst = emb_buf.data() + i * (size_t) row_dim;
                    if (ple->type == GGML_TYPE_F32) {
                        std::memcpy(dst, raw, (size_t) row_dim * sizeof(float));
                    } else {
                        to_float(raw, dst, row_dim);
                    }
                }
            }
            ggml_backend_tensor_set(target, emb_buf.data(), 0, emb_buf.size() * sizeof(float));
            return;
        }

        const bool prefetch = model.can_prefetch.count(ple);

        if (ubatch->token) {
            if (prefetch) {
                llama_prefetch_rows(ple, ubatch->token, ubatch->n_tokens);
            }
            ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens * ggml_element_size(tokens));
        } else {
            const int32_t padding = 0;
            if (prefetch) {
                // [TAG_GEMMA4_IMG_PADDING]
                llama_prefetch_rows(ple, &padding, 1);
            }
            ggml_backend_tensor_set(token0, &padding, 0, ggml_element_size(token0));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (emb != nullptr || emb0 != nullptr) {
            return params.ubatch.token ? (emb && emb->ne[1] == params.ubatch.n_tokens) : (emb == nullptr && emb0 != nullptr);
        }
        return params.ubatch.token ? tokens && tokens->ne[0] == params.ubatch.n_tokens : tokens == nullptr;
    }

    ggml_tensor * tokens = nullptr;
    ggml_tensor * token0 = nullptr;
    ggml_tensor * emb    = nullptr;
    ggml_tensor * emb0   = nullptr;
    std::vector<float> emb_buf;

    const llama_model & model;
};

// equivalent to get_per_layer_inputs() in python code
// output shape: [n_embd_per_layer, n_layer, n_tokens]
ggml_tensor * llama_model_gemma4::graph::build_inp_per_layer() {
    auto inp = std::make_unique<llm_graph_input_gemma4_ple>(model);
    const bool use_ple_reader = model.ple_row_reader && model.ple_row_reader->ok();

    ggml_tensor * inp_per_layer;
    // mixed ubatch: embd rows have token id 0, same padding row as below
    // TODO: use ggml_build_forward_select
    if (ubatch.token) {
        if (use_ple_reader) {
            inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, model.per_layer_tok_embd->ne[0], ubatch.n_tokens);
            ggml_set_input(inp->emb);
            inp_per_layer = inp->emb;
        } else {
            inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
            ggml_set_input(inp->tokens);
            res->t_inp_tokens = inp->tokens;

            inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->tokens);
        }
        cb(inp_per_layer, "inp_per_layer_selected", -1);
    } else {
        // Multimodal embedding path: use padding token (ID=0) embedding
        // TODO: verify if this is the correct behavior in transformers implementation

        // [TAG_GEMMA4_IMG_PADDING]
        if (use_ple_reader) {
            inp->emb0 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, model.per_layer_tok_embd->ne[0], 1);
            ggml_set_input(inp->emb0);
            inp_per_layer = inp->emb0;
        } else {
            inp->token0 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
            ggml_set_input(inp->token0);
            res->t_inp_tokens = inp->token0;

            inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->token0);
        }
        cb(inp_per_layer, "inp_per_layer_multimodal", -1);
    }
    res->add_input(std::move(inp));
    return inp_per_layer;
}

// equivalent to project_per_layer_inputs() in python code
// this calculates the per-layer inputs, so the final tensor shape will have n_layer as the last dim
// inp_batch     shape: [n_embd, n_tokens]
// inp_per_layer shape: [n_embd_per_layer, n_layer, n_tokens] (from build_inp_per_layer)
// output shape: [n_embd_per_layer, n_tokens, n_layer]
ggml_tensor * llama_model_gemma4::graph::project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);

    // note: this matrix multiplication will be performed in the input layer (i.e. on the CPU)
    // fold per_layer_input_scale into proj_norm_w and per_layer_projection_scale into proj_eps
    ggml_tensor * proj_norm_w = ggml_scale(ctx0, model.per_layer_proj_norm, per_layer_input_scale);
    ggml_build_forward_expand(gf, proj_norm_w);

    ggml_tensor * per_layer_proj;
    per_layer_proj = build_lora_mm(model.per_layer_model_proj, inp_batch);
    per_layer_proj = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_per_layer, n_layer, n_tokens);

    const float proj_eps = hparams.f_norm_rms_eps / (per_layer_projection_scale * per_layer_projection_scale);
    per_layer_proj = ggml_rms_norm(ctx0, per_layer_proj, proj_eps);
    per_layer_proj = ggml_mul(ctx0, per_layer_proj, proj_norm_w);
    cb(per_layer_proj, "per_layer_proj", -1);

    inp_per_layer = ggml_add(ctx0, per_layer_proj, inp_per_layer);
    cb(inp_per_layer, "inp_per_layer", -1);

    // permute to shape: [n_embd_per_layer, n_tokens, n_layer]
    // keep contiguous: with a layer split, a strided slice copied to another device also copies the rows of all other layers
    return ggml_cont(ctx0, ggml_permute(ctx0, inp_per_layer, 0, 2, 1, 3));
}

void llm_graph_input_gemma4_prune::set_input(const llama_ubatch * ubatch) {
    std::vector<std::vector<int32_t>> selected(n_slices);

    for (int32_t s = 0; s < n_slices; ++s) {
        for (int32_t t = 0; t < n_slice_tokens; ++t) {
            const int32_t i = s * n_slice_tokens + t;
            if (ubatch->output[i]) {
                selected[s].push_back(i);
            }
        }
    }

    std::vector<int32_t> take, keep;
    for (int32_t s = 0; s < n_slices; ++s) {
        const auto & ids = selected[s];

        for (int32_t j = 0; j < int32_t(ids.size()); ++j) {
            keep.push_back(s * n_slice_outputs + j);
        }

        take.insert(take.end(), ids.begin(), ids.end());
        const int32_t dummy = ids.empty() ? s * n_slice_tokens : ids.back();
        take.insert(take.end(), n_slice_outputs - ids.size(), dummy);
    }

    GGML_ASSERT(take.size() == size_t(inp_prune_ids->ne[0]));
    if (!take.empty()) {
        ggml_backend_tensor_set(inp_prune_ids, take.data(), 0,
                                take.size() * sizeof(int32_t));
    }

    auto copy_mask = [&](const ggml_tensor * full, ggml_tensor * out) {
        if (take.empty() || !out->buffer) {
            return;
        }

        GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer));
        const size_t row_bytes = full->ne[0] * ggml_element_size(full);
        const auto * src = static_cast<const uint8_t *>(full->data);
        std::vector<uint8_t> packed(take.size() * row_bytes);

        for (size_t j = 0; j < take.size(); ++j) {
            memcpy(packed.data() + j * row_bytes,
                        src + take[j] * row_bytes,
                        row_bytes);
        }

        ggml_backend_tensor_set(out, packed.data(), 0, packed.size());
    };

    copy_mask(full_mask, out_mask);
    copy_mask(full_mask_swa, out_mask_swa);

    if (!keep.empty()) {
        ggml_backend_tensor_set(
            inp_prune_keep, keep.data(), 0,
            keep.size() * sizeof(int32_t));
    }
}

bool llm_graph_input_gemma4_prune::can_reuse(const llm_graph_params & params) {
    const auto & ubatch = params.ubatch;

    if (ubatch.n_tokens != n_slices * n_slice_tokens || !ubatch.output) {
        return false;
    }

    return max_outputs_per_slice(ubatch, n_slices, n_slice_tokens) == n_slice_outputs;
}

int64_t llm_graph_input_gemma4_prune::max_outputs_per_slice(const llama_ubatch & ubatch, int64_t n_slices, int64_t n_slice_tokens) {
    int64_t res = 0;

    for (int32_t s = 0; s < n_slices; ++s) {
        int64_t m = 0;
        for (int32_t t = 0; t < n_slice_tokens; ++t) {
            const int32_t i = s * n_slice_tokens + t;
            if (ubatch.output[i]) {
                m++;
            }
        }
        res = std::max(res, m);
    }
    return res;
}
