#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string read_file_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open file: " + path);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<float> split_floats(const std::string & s) {
    std::vector<float> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stof(item));
        }
    }
    return out;
}

static std::vector<int32_t> split_ints(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

static void batch_add(llama_batch & batch, llama_token id, llama_pos pos, llama_seq_id seq_id, bool logits) {
    batch.token   [batch.n_tokens]    = id;
    batch.pos     [batch.n_tokens]    = pos;
    batch.n_seq_id[batch.n_tokens]    = 1;
    batch.seq_id  [batch.n_tokens][0] = seq_id;
    batch.logits  [batch.n_tokens]    = logits;
    batch.n_tokens++;
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0, int32_t n_batch, bool logits_all_last_only) {
    const int32_t n = (int32_t) toks.size();
    for (int32_t i = 0; i < n; i += n_batch) {
        const int32_t cur = std::min(n_batch, n - i);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        for (int32_t j = 0; j < cur; ++j) {
            const bool need_logits = !logits_all_last_only || (i + j == n - 1);
            batch_add(batch, toks[i + j], pos0 + i + j, 0, need_logits);
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "llama_decode failed with rc=%d at pos=%d\n", rc, pos0 + i);
            return false;
        }
    }
    return true;
}

struct eval_dist {
    std::vector<std::vector<float>> log_probs; // [n_eval][n_vocab]
    std::vector<int32_t>            top1;      // [n_eval]
    double                          mean_nll = 0.0;
};

static bool eval_continuation(
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::vector<llama_token> & eval_toks,
        int32_t pos0,
        int32_t n_batch,
        bool save_full_dist,
        const eval_dist * ref,
        eval_dist & out,
        double & kld_out,
        double & same_top_out) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_eval  = (int32_t) eval_toks.size();
    // We predict eval_toks[t] from logits after decoding token eval_toks[t-1] (and eval_toks[0] from the last prefix logit!)
    // So grab the already-computed last logit from prefix first, then decode eval_toks[0..n_eval-2].
    if (save_full_dist) {
        out.log_probs.assign(n_eval, std::vector<float>(n_vocab));
    }
    out.top1.assign(n_eval, -1);

    auto score_logits = [&](int32_t step, const float * logits, llama_token target, double & nll_acc, double & kld_acc, int32_t & same_acc) {
        float mx = logits[0];
        int32_t argmax = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                argmax = v;
            }
        }
        double sum_exp = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            sum_exp += std::exp((double) logits[v] - (double) mx);
        }
        const double lse = (double) mx + std::log(sum_exp);
        out.top1[step] = argmax;
        nll_acc += -(logits[target] - lse);

        if (save_full_dist) {
            auto & lp = out.log_probs[step];
            for (int32_t v = 0; v < n_vocab; ++v) {
                lp[v] = (float) ((double) logits[v] - lse);
            }
        }
        if (ref) {
            if (argmax == ref->top1[step]) {
                same_acc++;
            }
            const auto & lp_ref = ref->log_probs[step];
            double kl = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const double lpr = (double) lp_ref[v];
                if (lpr < -20.0) {
                    continue;
                }
                const double pr  = std::exp(lpr);
                const double lpq = (double) logits[v] - lse;
                kl += pr * (lpr - lpq);
            }
            kld_acc += std::max(0.0, kl);
        }
    };

    double nll_acc = 0.0;
    double kld_acc = 0.0;
    int32_t same_acc = 0;

    // Step 0: from the last prefix token's logits (already computed)
    const float * logits0 = llama_get_logits_ith(ctx, -1);
    if (!logits0) {
        fprintf(stderr, "missing prefix logits\n");
        return false;
    }
    score_logits(0, logits0, eval_toks[0], nll_acc, kld_acc, same_acc);

    // Steps 1..n_eval-1: decode eval_toks[0..n_eval-2] in small chunks requesting all logits
    const int32_t n_rem = n_eval - 1;
    const int32_t step_batch = std::min<int32_t>(n_batch, 64);
    for (int32_t i = 0; i < n_rem; i += step_batch) {
        const int32_t cur = std::min(step_batch, n_rem - i);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        for (int32_t j = 0; j < cur; ++j) {
            batch_add(batch, eval_toks[i + j], pos0 + i + j, 0, true);
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "eval decode failed rc=%d\n", rc);
            return false;
        }
        for (int32_t j = 0; j < cur; ++j) {
            const float * lg = llama_get_logits_ith(ctx, j);
            score_logits(1 + i + j, lg, eval_toks[1 + i + j], nll_acc, kld_acc, same_acc);
        }
    }

    out.mean_nll = nll_acc / (double) n_eval;
    kld_out      = ref ? kld_acc / (double) n_eval : 0.0;
    same_top_out = ref ? 100.0 * (double) same_acc / (double) n_eval : 100.0;
    return true;
}

static std::string greedy_generate(llama_context * ctx, const llama_vocab * vocab, int32_t pos0, int32_t max_tok) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::string out;
    int32_t pos = pos0;
    for (int32_t step = 0; step < max_tok; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        int32_t best = 0;
        float mx = logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                best = v;
            }
        }
        if (llama_vocab_is_eog(vocab, best)) {
            break;
        }
        out += common_token_to_piece(vocab, best, false);
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch_add(batch, best, pos++, 0, true);
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            break;
        }
        llama_batch_free(batch);
    }
    return out;
}

static const char * mode_name(int32_t mode) {
    switch (mode) {
        case 0: return "AM-full";
        case 1: return "evict-only";
        case 2: return "AM-beta";
        default: return "unknown";
    }
}

static std::string to_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

static float det_rand(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return ((float) (state >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

struct fa_case {
    const char * name;
    int32_t d_k;
    int32_t d_v;
    int32_t n_q;
    int32_t n_kv;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t n_stream;
    bool    use_mask;
    bool    use_kv_rows;
    bool    use_bias_indexed;
    bool    use_sinks;
    int32_t n_kv_max;
    float   max_bias;
    float   softcap;
    ggml_type type_kv;
};

static bool run_fa_kv_bias_case(const fa_case & tc, ggml_backend_t backend, const char * bname) {
    uint32_t rng = 0x12345678u ^ (uint32_t) (tc.n_q * 31 + tc.n_kv * 17 + tc.n_head * 7 + (tc.use_kv_rows ? 101 : 0) + (tc.use_bias_indexed ? 211 : 0) + tc.n_kv_max * 13);
    const float scale = 1.0f / std::sqrt((float) tc.d_k);
    const int32_t gqa = tc.n_head / tc.n_head_kv;
    const int32_t n_kv_cols = tc.use_kv_rows ? (tc.n_kv / 2) : tc.n_kv;
    const int32_t n_bins = 16;

    std::vector<float> q_f32((size_t) tc.d_k * tc.n_q * tc.n_head * tc.n_stream);
    std::vector<float> k_f32((size_t) tc.d_k * tc.n_kv * tc.n_head_kv * tc.n_stream);
    std::vector<float> v_f32((size_t) tc.d_v * tc.n_kv * tc.n_head_kv * tc.n_stream);
    std::vector<float> kv_bias_f32((size_t) tc.n_kv * tc.n_head_kv * tc.n_stream);
    std::vector<float> sinks_f32;

    for (float & x : q_f32)       x = det_rand(rng) * 0.5f;
    for (float & x : k_f32)       x = det_rand(rng) * 0.5f;
    for (float & x : v_f32)       x = det_rand(rng) * 0.5f;
    for (float & x : kv_bias_f32) x = det_rand(rng) * 2.5f;
    if (tc.use_sinks) {
        sinks_f32.resize((size_t) tc.n_head);
        for (float & x : sinks_f32) x = det_rand(rng) * 1.5f;
    }

    std::vector<int32_t> kv_rows_i32;
    if (tc.use_kv_rows) {
        kv_rows_i32.resize((size_t) n_kv_cols * tc.n_stream, -1);
        for (int32_t s = 0; s < tc.n_stream; ++s) {
            // keep last 4 entries as -1 padding to exercise OOB / negative row guards
            const int32_t valid = std::max(1, n_kv_cols - 4);
            for (int32_t c = 0; c < valid; ++c) {
                kv_rows_i32[(size_t) s * n_kv_cols + c] = (c * 2 + s) % tc.n_kv;
            }
        }
    }

    std::vector<ggml_fp16_t> mask_f16;
    if (tc.use_mask || tc.use_kv_rows || tc.use_bias_indexed || tc.n_kv_max > 0 || tc.max_bias > 0.0f) {
        mask_f16.resize((size_t) n_kv_cols * tc.n_q * tc.n_stream);
        for (int32_t s = 0; s < tc.n_stream; ++s) {
            for (int32_t iq = 0; iq < tc.n_q; ++iq) {
                int32_t kept = 0;
                for (int32_t ic = 0; ic < n_kv_cols; ++ic) {
                    bool masked = false;
                    if (tc.use_kv_rows && kv_rows_i32[(size_t) s * n_kv_cols + ic] < 0) {
                        masked = true;
                    } else if (tc.n_kv_max > 0) {
                        // deterministic sparse selection with at most n_kv_max visible entries
                        const bool pick = ((ic * 7 + iq * 3 + s) % 4 == 0) && (kept < tc.n_kv_max);
                        masked = !pick;
                        if (pick) kept++;
                    } else if (tc.use_mask && ic > n_kv_cols - tc.n_q + iq) {
                        masked = true;
                    }
                    float mv = masked ? -INFINITY : (tc.max_bias > 0.0f ? (float) (ic - (n_kv_cols - tc.n_q + iq)) : 0.0f);
                    mask_f16[((size_t) s * tc.n_q + iq) * n_kv_cols + ic] = ggml_fp32_to_fp16(mv);
                }
            }
        }
    }

    std::vector<float>   bias_f32;
    std::vector<int32_t> bias_idxs_i32;
    if (tc.use_bias_indexed) {
        bias_f32.resize((size_t) n_bins * tc.n_head * tc.n_q * tc.n_stream);
        for (float & x : bias_f32) x = det_rand(rng) * 0.4f;
        bias_idxs_i32.resize((size_t) n_kv_cols * tc.n_q * tc.n_stream);
        for (int32_t s = 0; s < tc.n_stream; ++s) {
            for (int32_t iq = 0; iq < tc.n_q; ++iq) {
                for (int32_t ic = 0; ic < n_kv_cols; ++ic) {
                    bias_idxs_i32[((size_t) s * tc.n_q + iq) * n_kv_cols + ic] = (iq * 3 + ic + s) % n_bins;
                }
            }
        }
    }

    // Quantize/dequantize K and V to match actual backend storage precision
    std::vector<uint8_t> k_raw(ggml_row_size(tc.type_kv, tc.d_k) * (size_t) tc.n_kv * tc.n_head_kv * tc.n_stream);
    std::vector<uint8_t> v_raw(ggml_row_size(tc.type_kv, tc.d_v) * (size_t) tc.n_kv * tc.n_head_kv * tc.n_stream);
    std::vector<float> k_ref_f32(k_f32.size());
    std::vector<float> v_ref_f32(v_f32.size());
    const size_t k_rb = ggml_row_size(tc.type_kv, tc.d_k);
    const size_t v_rb = ggml_row_size(tc.type_kv, tc.d_v);
    const auto * traits = ggml_get_type_traits(tc.type_kv);
    const size_t n_k_rows = (size_t) tc.n_kv * tc.n_head_kv * tc.n_stream;
    for (size_t r = 0; r < n_k_rows; ++r) {
        if (tc.type_kv == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(k_f32.data() + r * tc.d_k, (ggml_fp16_t *) (k_raw.data() + r * k_rb), tc.d_k);
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) (k_raw.data() + r * k_rb), k_ref_f32.data() + r * tc.d_k, tc.d_k);
            ggml_fp32_to_fp16_row(v_f32.data() + r * tc.d_v, (ggml_fp16_t *) (v_raw.data() + r * v_rb), tc.d_v);
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) (v_raw.data() + r * v_rb), v_ref_f32.data() + r * tc.d_v, tc.d_v);
        } else {
            ggml_quantize_chunk(tc.type_kv, k_f32.data() + r * tc.d_k, k_raw.data() + r * k_rb, 0, 1, tc.d_k, nullptr);
            traits->to_float(k_raw.data() + r * k_rb, k_ref_f32.data() + r * tc.d_k, tc.d_k);
            ggml_quantize_chunk(tc.type_kv, v_f32.data() + r * tc.d_v, v_raw.data() + r * v_rb, 0, 1, tc.d_v, nullptr);
            traits->to_float(v_raw.data() + r * v_rb, v_ref_f32.data() + r * tc.d_v, tc.d_v);
        }
    }

    // Build ggml graph on target backend
    ggml_init_params gparams = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gparams);
    ggml_tensor * t_q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.d_k, tc.n_q, tc.n_head, tc.n_stream);
    // When kv_rows is used, K/V are shared across streams (ne[3] == 1) in unified KV cache layout
    const int32_t kv_s = tc.use_kv_rows ? 1 : tc.n_stream;
    ggml_tensor * t_k = ggml_new_tensor_4d(ctx, tc.type_kv, tc.d_k, tc.n_kv, tc.n_head_kv, kv_s);
    ggml_tensor * t_v = ggml_new_tensor_4d(ctx, tc.type_kv, tc.d_v, tc.n_kv, tc.n_head_kv, kv_s);
    ggml_tensor * t_mask  = !mask_f16.empty() ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_cols, tc.n_q, 1, tc.n_stream) : nullptr;
    ggml_tensor * t_rows  = tc.use_kv_rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_cols, tc.n_stream) : nullptr;
    ggml_tensor * t_bias  = tc.use_bias_indexed ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bins, tc.n_head, tc.n_q * tc.n_stream) : nullptr;
    ggml_tensor * t_bidx  = tc.use_bias_indexed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_cols, tc.n_q * tc.n_stream) : nullptr;
    ggml_tensor * t_sinks = tc.use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n_head) : nullptr;
    ggml_tensor * t_kvb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.n_kv, 1, tc.n_head_kv, kv_s);

    ggml_tensor * out = tc.use_kv_rows
        ? ggml_flash_attn_ext_rows(ctx, t_q, t_k, t_v, t_mask, t_rows, scale, tc.max_bias, tc.softcap)
        : ggml_flash_attn_ext(ctx, t_q, t_k, t_v, t_mask, scale, tc.max_bias, tc.softcap);
    if (tc.use_bias_indexed) {
        ggml_flash_attn_ext_set_bias(out, t_bias, t_bidx);
    }
    if (tc.use_sinks) {
        ggml_flash_attn_ext_set_sinks(out, t_sinks);
    }
    if (tc.n_kv_max > 0) {
        ggml_flash_attn_ext_set_n_kv_max(out, tc.n_kv_max);
    }
    ggml_flash_attn_ext_set_kv_bias(out, t_kvb);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    if (!ggml_backend_supports_op(backend, out)) {
        printf("  [SKIP] %-42s on %-8s (unsupported op)\n", tc.name, bname);
        ggml_free(ctx);
        return true;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q, q_f32.data(), 0, ggml_nbytes(t_q));
    ggml_backend_tensor_set(t_k, k_raw.data(), 0, ggml_nbytes(t_k));
    ggml_backend_tensor_set(t_v, v_raw.data(), 0, ggml_nbytes(t_v));
    if (t_mask)  ggml_backend_tensor_set(t_mask,  mask_f16.data(),      0, ggml_nbytes(t_mask));
    if (t_rows)  ggml_backend_tensor_set(t_rows,  kv_rows_i32.data(),   0, ggml_nbytes(t_rows));
    if (t_bias)  ggml_backend_tensor_set(t_bias,  bias_f32.data(),      0, ggml_nbytes(t_bias));
    if (t_bidx)  ggml_backend_tensor_set(t_bidx,  bias_idxs_i32.data(), 0, ggml_nbytes(t_bidx));
    if (t_sinks) ggml_backend_tensor_set(t_sinks, sinks_f32.data(),     0, ggml_nbytes(t_sinks));
    ggml_backend_tensor_set(t_kvb, kv_bias_f32.data(), 0, ggml_nbytes(t_kvb));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

    // Exact FP64 reference (output shape of flash_attn_ext is [d_v, n_head, n_q, n_stream])
    const uint32_t n_head_log2 = 1u << (uint32_t) std::floor(std::log2((float) tc.n_head));
    const double m0 = std::pow(2.0, -(double) tc.max_bias / (double) n_head_log2);
    const double m1 = std::pow(2.0, -(double) (tc.max_bias * 0.5f) / (double) n_head_log2);

    double max_err = 0.0;
    for (int32_t s = 0; s < tc.n_stream; ++s) {
        const int32_t skv = tc.use_kv_rows ? 0 : s;
        for (int32_t iq = 0; iq < tc.n_q; ++iq) {
            for (int32_t h = 0; h < tc.n_head; ++h) {
                const int32_t hkv = h / gqa;
                const double slope = (tc.max_bias > 0.0f)
                    ? ((uint32_t) h < n_head_log2 ? std::pow(m0, (double) (h + 1)) : std::pow(m1, (double) (2 * (h - (int32_t) n_head_log2) + 1)))
                    : 1.0;
                const float * qp = q_f32.data() + (((size_t) s * tc.n_head + h) * tc.n_q + iq) * tc.d_k;
                std::vector<double> logits(n_kv_cols, -INFINITY);
                double ml = -INFINITY;
                for (int32_t ic = 0; ic < n_kv_cols; ++ic) {
                    const float mv = !mask_f16.empty() ? ggml_fp16_to_fp32(mask_f16[((size_t) s * tc.n_q + iq) * n_kv_cols + ic]) : 0.0f;
                    if (mv == -INFINITY) {
                        continue;
                    }
                    const int32_t krow = tc.use_kv_rows ? kv_rows_i32[(size_t) s * n_kv_cols + ic] : ic;
                    if (krow < 0) {
                        continue;
                    }
                    const float * kp = k_ref_f32.data() + (((size_t) skv * tc.n_head_kv + hkv) * tc.n_kv + krow) * tc.d_k;
                    double dot = 0.0;
                    for (int32_t d = 0; d < tc.d_k; ++d) {
                        dot += (double) qp[d] * (double) kp[d];
                    }
                    double lg = dot * (double) scale;
                    if (tc.softcap > 0.0f) {
                        lg = (double) tc.softcap * std::tanh(lg / (double) tc.softcap);
                    }
                    double m_tot = (double) mv;
                    if (tc.use_bias_indexed) {
                        const int32_t bin = bias_idxs_i32[((size_t) s * tc.n_q + iq) * n_kv_cols + ic];
                        const size_t boff = (((size_t) (s * tc.n_q + iq) * tc.n_head) + h) * n_bins + bin;
                        m_tot += (double) bias_f32[boff];
                    }
                    lg += slope * m_tot + (double) kv_bias_f32[((size_t) skv * tc.n_head_kv + hkv) * tc.n_kv + krow];
                    logits[ic] = lg;
                    if (lg > ml) {
                        ml = lg;
                    }
                }
                if (tc.use_sinks && (double) sinks_f32[h] > ml) {
                    ml = (double) sinks_f32[h];
                }
                double z = 0.0;
                std::vector<double> acc(tc.d_v, 0.0);
                if (std::isfinite(ml)) {
                    for (int32_t ic = 0; ic < n_kv_cols; ++ic) {
                        if (!std::isfinite(logits[ic])) {
                            continue;
                        }
                        const double w = std::exp(logits[ic] - ml);
                        z += w;
                        const int32_t krow = tc.use_kv_rows ? kv_rows_i32[(size_t) s * n_kv_cols + ic] : ic;
                        const float * vp = v_ref_f32.data() + (((size_t) skv * tc.n_head_kv + hkv) * tc.n_kv + krow) * tc.d_v;
                        for (int32_t d = 0; d < tc.d_v; ++d) {
                            acc[d] += w * (double) vp[d];
                        }
                    }
                    if (tc.use_sinks) {
                        z += std::exp((double) sinks_f32[h] - ml);
                    }
                }
                const size_t out_off = (((size_t) s * tc.n_q + iq) * tc.n_head + h) * tc.d_v;
                for (int32_t d = 0; d < tc.d_v; ++d) {
                    const double ref_v = z > 0.0 ? acc[d] / z : 0.0;
                    const double err   = std::fabs((double) got[out_off + d] - ref_v);
                    if (err > max_err || !std::isfinite(got[out_off + d])) {
                        max_err = !std::isfinite(got[out_off + d]) ? INFINITY : err;
                    }
                }
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const double tol = 5e-3;
    const bool ok = std::isfinite(max_err) && max_err <= tol;
    printf("  [%s] %-42s on %-8s max_err=%.6f (tol=%.4f)\n",
           ok ? "PASS" : "FAIL", tc.name, bname, max_err, tol);
    return ok;
}

static int run_unit_tests() {
    printf("\n=== KV COMPACTION UNIT TESTS ===\n");
    int failures = 0;

    // U1: Verify llama_kv_compact_default_params sanity
    {
        const auto p = llama_kv_compact_default_params();
        const bool ok = (p.ratio > 1.0f && p.n_sink >= 0 && p.n_recent > 0 && p.min_keep > 0 &&
                         p.max_chunk >= 64 && p.n_qref > 0 && p.recompact_beta && p.protect_p0 < 0);
        printf("  [%s] default_params (ratio=%.1f sink=%d recent=%d chunk=%d qref=%d)\n",
               ok ? "PASS" : "FAIL", p.ratio, p.n_sink, p.n_recent, p.max_chunk, p.n_qref);
        if (!ok) failures++;
    }

    // U2: ggml_flash_attn_ext_set_kv_bias numerical parity across CPU and GPU backends
    const std::vector<fa_case> cases = {
        { "fa_f16_q1_gqa4_mask",        128, 128,  1, 128, 8, 2, 1, true,  false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q32_gqa4_mask",       128, 128, 32, 128, 8, 2, 1, true,  false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q1_nomask",           128, 128,  1, 128, 8, 2, 1, false, false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q32_nomask",          128, 128, 32, 128, 8, 2, 1, false, false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q1_kv_rows_pad",      128, 128,  1, 128, 8, 2, 2, true,  true,  false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q16_kv_rows_pad",     128, 128, 16, 128, 8, 2, 2, true,  true,  false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q1_bias_indexed",     128, 128,  1, 128, 8, 2, 1, true,  false, true,  false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q16_bias_indexed",    128, 128, 16, 128, 8, 2, 1, true,  false, true,  false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q8_2stream_softcap",  128, 128,  8, 128, 8, 2, 2, true,  false, false, false,  0, 0.0f, 30.0f, GGML_TYPE_F16  },
        { "fa_f16_q16_oob_nkv100",      128, 128, 16, 100, 8, 2, 1, true,  false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q1_alibi_sinks",      128, 128,  1, 128, 8, 2, 1, true,  false, false, true,   0, 8.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q16_alibi_sinks",     128, 128, 16, 128, 8, 2, 1, true,  false, false, true,   0, 8.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_f16_q1_sparse_nkvmax32",  128, 128,  1, 128, 8, 2, 1, true,  false, false, false, 32, 0.0f,  0.0f, GGML_TYPE_F16  },
        { "fa_q8_0_q1_gqa4_mask",       128, 128,  1, 128, 8, 2, 1, true,  false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_Q8_0 },
        { "fa_q8_0_q32_gqa4_mask",      128, 128, 32, 128, 8, 2, 1, true,  false, false, false,  0, 0.0f,  0.0f, GGML_TYPE_Q8_0 },
    };

    ggml_backend_load_all();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t di = 0; di < n_dev; ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_CPU && dtype != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            continue;
        }
        const char * bname = ggml_backend_dev_name(dev);
        for (const auto & tc : cases) {
            if (!run_fa_kv_bias_case(tc, backend, bname)) {
                failures++;
            }
        }
        ggml_backend_free(backend);
    }

    printf("=== UNIT TESTS DONE: %d failure(s) ===\n", failures);
    return failures;
}

static bool decode_tokens_seq(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0, llama_seq_id seq_id, int32_t n_batch, bool logits_last) {
    const int32_t n = (int32_t) toks.size();
    for (int32_t i = 0; i < n; i += n_batch) {
        const int32_t cur = std::min(n_batch, n - i);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        for (int32_t j = 0; j < cur; ++j) {
            batch_add(batch, toks[i + j], pos0 + i + j, seq_id, !logits_last || (i + j == n - 1));
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return false;
        }
    }
    return true;
}

static double max_logit_diff(const float * a, const float * b, int32_t n_vocab) {
    double md = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(a[v]) || !std::isfinite(b[v])) {
            return INFINITY;
        }
        md = std::max(md, std::fabs((double) a[v] - (double) b[v]));
    }
    return md;
}

static int run_regression_tests(llama_model * model, llama_context * ctx, const common_params & params, const llama_vocab * vocab) {
    printf("\n=== KV COMPACTION REGRESSION TESTS ===\n");
    int failures = 0;
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_batch = std::min<int32_t>(params.n_batch, 256);

    // Build deterministic synthetic token sequence (~1600 tokens)
    std::string corpus;
    for (int i = 0; i < 120; ++i) {
        corpus += "Record " + std::to_string(i) + ": The quick brown fox jumps over the lazy dog near sector " +
                  std::to_string((i * 37) % 997) + " with code " + std::to_string(1000 + i * 13) + ".\n";
    }
    auto toks = common_tokenize(vocab, corpus, true, true);
    if ((int32_t) toks.size() < 1200) {
        fprintf(stderr, "not enough tokens for regression suite (%zu)\n", toks.size());
        return 1;
    }

    auto check = [&](const char * name, bool cond, const std::string & detail) {
        printf("  [%s] %-44s %s\n", cond ? "PASS" : "FAIL", name, detail.c_str());
        if (!cond) {
            failures++;
        }
    };

    // R1: Re-compaction (2nd compaction) causality, cell accounting, and KLD stability
    {
        const int32_t n1 = 448;
        const int32_t n2 = 448;
        const int32_t n_eval = 64;
        std::vector<llama_token> p1(toks.begin(), toks.begin() + n1);
        std::vector<llama_token> p2(toks.begin() + n1, toks.begin() + n1 + n2 - 1);
        std::vector<llama_token> plast = { toks[n1 + n2 - 1] };
        std::vector<llama_token> ev(toks.begin() + n1 + n2, toks.begin() + n1 + n2 + n_eval);

        // Baseline uncompacted
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 0);
        std::vector<llama_token> full_pre(toks.begin(), toks.begin() + n1 + n2);
        bool ok = decode_tokens(ctx, full_pre, 0, n_batch, true);
        eval_dist ref_d;
        double dk = 0.0, dt = 0.0;
        ok = ok && eval_continuation(ctx, vocab, ev, n1 + n2, n_batch, true, nullptr, ref_d, dk, dt);

        // Double compaction
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);
        ok = ok && decode_tokens(ctx, p1, 0, n_batch, true);

        llama_kv_compact_params cp = llama_kv_compact_default_params();
        cp.ratio    = 2.0f;
        cp.n_sink   = 8;
        cp.n_recent = 64;
        cp.mode     = 2;
        const int32_t f1 = llama_kv_compact_seq(ctx, 0, cp);
        const int32_t u1 = llama_kv_compact_seq_used(ctx, 0);

        ok = ok && decode_tokens(ctx, p2, n1, n_batch, true);
        const int32_t f2 = llama_kv_compact_seq(ctx, 0, cp);
        const int32_t u2 = llama_kv_compact_seq_used(ctx, 0);
        llama_kv_compact_qref_enable(ctx, 0);

        ok = ok && decode_tokens(ctx, plast, n1 + n2 - 1, 1, true);
        eval_dist comp_d;
        double kld = 0.0, same_top = 0.0;
        ok = ok && eval_continuation(ctx, vocab, ev, n1 + n2, n_batch, false, &ref_d, comp_d, kld, same_top);

        const bool used_ok = (u1 == n1 - f1) && (u2 == (n1 - f1) + (n2 - 1) - f2);
        const bool pass = ok && f1 > 0 && f2 > 0 && used_ok && std::isfinite(kld) && kld < 0.5;
        char buf[256];
        snprintf(buf, sizeof(buf), "f1=%d u1=%d f2=%d u2=%d kld=%.4f top1=%.1f%%", f1, u1, f2, u2, kld, same_top);
        check("R1_recompaction_2x_causality", pass, buf);
    }

    // R2: protect_p0..protect_p1 protects exact middle span and survives re-compaction
    {
        const int32_t n_pre = 512;
        std::vector<llama_token> pre(toks.begin(), toks.begin() + n_pre);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);
        bool ok = decode_tokens(ctx, pre, 0, n_batch, true);

        llama_kv_compact_params cp = llama_kv_compact_default_params();
        cp.ratio      = 4.0f;
        cp.n_sink     = 8;
        cp.n_recent   = 64;
        cp.protect_p0 = 200;
        cp.protect_p1 = 300;
        cp.mode       = 2;
        const int32_t f1 = llama_kv_compact_seq(ctx, 0, cp);
        const int32_t u1 = llama_kv_compact_seq_used(ctx, 0);
        // Expected T = 512 - 8 - 64 - 100 = 340 -> M = ceil(340/4) = 85 -> freed = 255
        const int32_t exp_T = n_pre - cp.n_sink - cp.n_recent - 100;
        const int32_t exp_M = (exp_T + 3) / 4;
        const int32_t exp_f = exp_T - exp_M;
        const bool pass = ok && f1 == exp_f && u1 == n_pre - f1;
        char buf[160];
        snprintf(buf, sizeof(buf), "freed=%d (exp=%d) used=%d", f1, exp_f, u1);
        check("R2_protect_p0_p1_exact_span", pass, buf);
    }

    // R3: Stale / empty active_q must return error (< 0) instead of silent truncation
    {
        std::vector<llama_token> pre_lo(toks.begin(), toks.begin() + 300);
        std::vector<llama_token> pre_hi(toks.begin() + 300, toks.begin() + 360);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);

        // Record Q_ref ONLY on [300..359], then full-remove seq 0 (works on recurrent models too)
        // without clearing qref and decode only [0..299] paused so all recorded Q_ref are > seq_pos_max
        llama_kv_compact_qref_set_paused(ctx, true);
        bool ok = decode_tokens(ctx, pre_lo, 0, n_batch, true);
        llama_kv_compact_qref_set_paused(ctx, false);
        ok = ok && decode_tokens(ctx, pre_hi, 300, n_batch, true);

        llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        llama_kv_compact_qref_set_paused(ctx, true);
        ok = ok && decode_tokens(ctx, pre_lo, 0, n_batch, true);
        llama_kv_compact_qref_set_paused(ctx, false);

        const int32_t used_before = llama_kv_compact_seq_used(ctx, 0);
        llama_kv_compact_params cp = llama_kv_compact_default_params();
        cp.ratio    = 2.0f;
        cp.n_sink   = 8;
        cp.n_recent = 64;
        cp.mode     = 2;
        const int32_t rc = llama_kv_compact_seq(ctx, 0, cp);
        const int32_t used_after = llama_kv_compact_seq_used(ctx, 0);

        const bool pass = ok && rc < 0 && used_after == used_before;
        char buf[160];
        snprintf(buf, sizeof(buf), "rc=%d (expect <0) used=%d->%d", rc, used_before, used_after);
        check("R3_stale_empty_active_q_fails_closed", pass, buf);
    }

    // R4: mode=1 (evict-only) after mode=2 (AM-beta) must clear stale kq_bias on kept cells,
    // and full seq_rm must leave zero residual bias
    {
        std::vector<llama_token> p1(toks.begin(), toks.begin() + 400);
        std::vector<llama_token> probe = { toks[400] };

        // Path X: mode=2 (sets non-zero kq_bias, 328 -> 82), then mode=1 (recompact_beta=false, 82 -> 81)
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);
        bool ok = decode_tokens(ctx, p1, 0, n_batch, true);
        llama_kv_compact_params cp_a = llama_kv_compact_default_params();
        cp_a.ratio = 4.0f; cp_a.n_sink = 8; cp_a.n_recent = 64; cp_a.mode = 2; cp_a.recompact_beta = false;
        const int32_t fX1 = llama_kv_compact_seq(ctx, 0, cp_a);
        llama_kv_compact_params cp_b = cp_a;
        cp_b.ratio = 0.0f; cp_b.target_tokens = 81; cp_b.mode = 1; cp_b.recompact_beta = false;
        const int32_t fX2 = llama_kv_compact_seq(ctx, 0, cp_b);
        llama_kv_compact_qref_enable(ctx, 0);
        ok = ok && decode_tokens(ctx, probe, 400, 1, true);
        std::vector<float> logitsX(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + n_vocab);

        // Path Y: identical key selection via mode=1 -> mode=1 (zero bias throughout)
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);
        ok = ok && decode_tokens(ctx, p1, 0, n_batch, true);
        cp_a.mode = 1;
        const int32_t fY1 = llama_kv_compact_seq(ctx, 0, cp_a);
        const int32_t fY2 = llama_kv_compact_seq(ctx, 0, cp_b);
        llama_kv_compact_qref_enable(ctx, 0);
        ok = ok && decode_tokens(ctx, probe, 400, 1, true);
        std::vector<float> logitsY(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + n_vocab);
        const double diff_m1 = max_logit_diff(logitsX.data(), logitsY.data(), n_vocab);

        // Now do full seq_rm after mode=2 and re-decode p1: must match clean uncompacted baseline
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);
        ok = ok && decode_tokens(ctx, p1, 0, n_batch, true);
        cp_a.mode = 2;
        const int32_t fZ = llama_kv_compact_seq(ctx, 0, cp_a);
        llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        llama_kv_compact_qref_enable(ctx, 0);
        ok = ok && decode_tokens(ctx, p1, 0, n_batch, true);
        std::vector<float> logits_post_rm(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + n_vocab);

        llama_memory_clear(llama_get_memory(ctx), true);
        ok = ok && decode_tokens(ctx, p1, 0, n_batch, true);
        const double diff_rm = max_logit_diff(logits_post_rm.data(), llama_get_logits_ith(ctx, -1), n_vocab);

        const bool pass = ok && fX1 == fY1 && fX2 == 1 && fY2 == 1 && fZ > 0 && diff_m1 < 1e-4 && diff_rm < 1e-4;
        char buf[192];
        snprintf(buf, sizeof(buf), "f1=%d f2=%d m1_stale_diff=%.6f post_seq_rm_diff=%.6f", fX1, fX2, diff_m1, diff_rm);
        check("R4_mode1_and_seq_rm_bias_cleanup", pass, buf);
    }

    // R5: Multi-sequence unified KV isolation + shared-prefix n_seq_id=2 Q_ref capture
    {
        llama_context_params cpar = llama_context_default_params();
        cpar.n_ctx           = std::max<uint32_t>(2048, params.n_ctx);
        cpar.n_batch         = (uint32_t) n_batch;
        cpar.n_ubatch        = (uint32_t) n_batch;
        cpar.n_seq_max       = 2;
        cpar.kv_unified      = true;
        cpar.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cpar.kv_compact      = true;
        cpar.kv_compact_mode = 2;
        llama_context * mctx = llama_init_from_model(model, cpar);
        bool ok = mctx != nullptr;

        double seq1_diff = INFINITY;
        int32_t f_shared = -99;
        if (ok) {
            // Subtest A: reference logits for seq 1 alone, then verify seq 1 logits are unchanged after compacting seq 0
            std::vector<llama_token> s0_toks(toks.begin(), toks.begin() + 360);
            std::vector<llama_token> s1_toks(toks.begin() + 400, toks.begin() + 600);
            std::vector<llama_token> s1_next = { toks[600] };

            ok = ok && decode_tokens_seq(mctx, s1_toks, 0, 1, n_batch, true);
            ok = ok && decode_tokens_seq(mctx, s1_next, 200, 1, 1, true);
            std::vector<float> ref_s1(llama_get_logits_ith(mctx, -1), llama_get_logits_ith(mctx, -1) + n_vocab);

            llama_memory_clear(llama_get_memory(mctx), true);
            llama_kv_compact_qref_enable(mctx, 256);
            ok = ok && decode_tokens_seq(mctx, s0_toks, 0, 0, n_batch, true);
            ok = ok && decode_tokens_seq(mctx, s1_toks, 0, 1, n_batch, true);

            llama_kv_compact_params cp = llama_kv_compact_default_params();
            cp.ratio = 4.0f; cp.n_sink = 8; cp.n_recent = 64; cp.mode = 2;
            const int32_t f0 = llama_kv_compact_seq(mctx, 0, cp);
            ok = ok && f0 > 0;

            ok = ok && decode_tokens_seq(mctx, s1_next, 200, 1, 1, true);
            seq1_diff = max_logit_diff(ref_s1.data(), llama_get_logits_ith(mctx, -1), n_vocab);

            // Subtest B: shared-prefix batch (n_seq_id = 2, seq_id = {0, 1}) must record Q_ref for BOTH seq 0 and seq 1
            llama_memory_clear(llama_get_memory(mctx), true);
            llama_kv_compact_qref_clear(mctx);
            const int32_t n_sh = 360;
            for (int32_t i = 0; i < n_sh; i += n_batch) {
                const int32_t cur = std::min(n_batch, n_sh - i);
                llama_batch b = llama_batch_init(cur, 0, 2);
                for (int32_t j = 0; j < cur; ++j) {
                    b.token   [j]    = toks[i + j];
                    b.pos     [j]    = i + j;
                    b.n_seq_id[j]    = 2;
                    b.seq_id  [j][0] = 0;
                    b.seq_id  [j][1] = 1;
                    b.logits  [j]    = (i + j == n_sh - 1);
                }
                b.n_tokens = cur;
                ok = ok && (llama_decode(mctx, b) == 0);
                llama_batch_free(b);
            }
            // Drop seq 0 so cells are exclusively owned by seq 1, then compact seq 1
            llama_memory_seq_rm(llama_get_memory(mctx), 0, -1, -1);
            f_shared = llama_kv_compact_seq(mctx, 1, cp);

            llama_free(mctx);
        }
        const bool pass = ok && seq1_diff < 1e-4 && f_shared > 0;
        char buf[160];
        snprintf(buf, sizeof(buf), "seq1_diff=%.6f shared_seq1_freed=%d", seq1_diff, f_shared);
        check("R5_multiseq_isolation_and_shared_qref", pass, buf);
    }

    // R6: Post-compaction seq_rm performance regression (no O(kv_size * n_layers * n_head_kv) scan)
    {
        // Use a 2-seq unified context with large n_ctx; compact seq 0 (activating kq_bias_any),
        // then run 500 full seq_rm(1, -1, -1) calls (which always reach kv_cache::seq_rm even on hybrid models)
        llama_context_params cpar = llama_context_default_params();
        cpar.n_ctx           = std::max<uint32_t>(16384, params.n_ctx);
        cpar.n_batch         = (uint32_t) n_batch;
        cpar.n_ubatch        = (uint32_t) n_batch;
        cpar.n_seq_max       = 2;
        cpar.kv_unified      = true;
        cpar.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cpar.kv_compact      = true;
        cpar.kv_compact_mode = 2;
        llama_context * pctx = llama_init_from_model(model, cpar);
        bool ok = pctx != nullptr;
        int32_t f = -1;
        double rm_ms = 9999.0;
        if (ok) {
            std::vector<llama_token> pre(toks.begin(), toks.begin() + 400);
            llama_kv_compact_qref_enable(pctx, 256);
            ok = ok && decode_tokens_seq(pctx, pre, 0, 0, n_batch, true);
            llama_kv_compact_params cp = llama_kv_compact_default_params();
            cp.ratio = 2.0f; cp.n_sink = 8; cp.n_recent = 64; cp.mode = 2;
            f = llama_kv_compact_seq(pctx, 0, cp);

            const int64_t t0 = ggml_time_us();
            for (int it = 0; it < 500; ++it) {
                llama_memory_seq_rm(llama_get_memory(pctx), 1, -1, -1);
            }
            rm_ms = (ggml_time_us() - t0) / 1000.0;
            llama_free(pctx);
        }
        const bool pass = ok && f > 0 && rm_ms < 50.0;
        char buf[160];
        snprintf(buf, sizeof(buf), "500x seq_rm (n_ctx=%u) took %.2f ms (limit 50 ms)", cpar.n_ctx, rm_ms);
        check("R6_post_compact_seq_rm_latency", pass, buf);
    }

    // R7: Non-FlashAttention (-fa off) compaction works end-to-end
    {
        llama_context_params cpar = llama_context_default_params();
        cpar.n_ctx           = 1024;
        cpar.n_batch         = (uint32_t) n_batch;
        cpar.n_ubatch        = (uint32_t) n_batch;
        cpar.n_seq_max       = 1;
        cpar.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cpar.kv_compact      = true;
        cpar.kv_compact_mode = 2;
        llama_context * nfctx = llama_init_from_model(model, cpar);
        bool ok = nfctx != nullptr;
        int32_t f = -99;
        bool finite_ok = false;
        if (ok) {
            std::vector<llama_token> pre(toks.begin(), toks.begin() + 360);
            std::vector<llama_token> nxt = { toks[360] };
            llama_kv_compact_qref_enable(nfctx, 128);
            ok = ok && decode_tokens(nfctx, pre, 0, n_batch, true);
            llama_kv_compact_params cp = llama_kv_compact_default_params();
            cp.ratio = 2.0f; cp.n_sink = 8; cp.n_recent = 64; cp.mode = 2;
            f = llama_kv_compact_seq(nfctx, 0, cp);
            llama_kv_compact_qref_enable(nfctx, 0);
            if (f > 0) {
                ok = ok && decode_tokens(nfctx, nxt, 360, 1, true);
                const float * lg = llama_get_logits_ith(nfctx, -1);
                finite_ok = (lg != nullptr);
                for (int32_t v = 0; v < n_vocab && finite_ok; ++v) {
                    if (!std::isfinite(lg[v])) {
                        finite_ok = false;
                    }
                }
            }
            llama_free(nfctx);
        }
        const bool pass = ok && f > 0 && finite_ok;
        char buf[160];
        snprintf(buf, sizeof(buf), "freed=%d finite=%d", f, (int) finite_ok);
        check("R7_non_flash_attn_compaction", pass, buf);
    }

    // R8: AM-full (mode=0) value refit quality vs AM-beta on longer prefix
    {
        const int32_t n_pre = std::min<int32_t>(1024, (int32_t) toks.size() - 64);
        const int32_t n_ev  = 64;
        std::vector<llama_token> full_pre(toks.begin(), toks.begin() + n_pre);
        std::vector<llama_token> body(toks.begin(), toks.begin() + n_pre - 1);
        std::vector<llama_token> last = { toks[n_pre - 1] };
        std::vector<llama_token> ev(toks.begin() + n_pre, toks.begin() + n_pre + n_ev);

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 0);
        bool ok = decode_tokens(ctx, full_pre, 0, n_batch, true);
        eval_dist ref_d;
        double dk = 0.0, dt = 0.0;
        ok = ok && eval_continuation(ctx, vocab, ev, n_pre, n_batch, true, nullptr, ref_d, dk, dt);

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 256);
        llama_kv_compact_qref_clear(ctx);
        ok = ok && decode_tokens(ctx, body, 0, n_batch, true);
        llama_kv_compact_params cp = llama_kv_compact_default_params();
        cp.ratio = 4.0f; cp.n_sink = 8; cp.n_recent = 64; cp.mode = 0;
        const int32_t f0 = llama_kv_compact_seq(ctx, 0, cp);
        llama_kv_compact_qref_enable(ctx, 0);
        ok = ok && decode_tokens(ctx, last, n_pre - 1, 1, true);
        eval_dist am_d;
        double kld0 = 0.0, top0 = 0.0;
        ok = ok && eval_continuation(ctx, vocab, ev, n_pre, n_batch, false, &ref_d, am_d, kld0, top0);

        const bool pass = ok && f0 > 0 && std::isfinite(kld0) && kld0 < 0.35;
        char buf[160];
        snprintf(buf, sizeof(buf), "freed=%d kld=%.5f top1=%.1f%%", f0, kld0, top0);
        check("R8_am_full_value_refit_stability", pass, buf);
    }

    // R9: Non-FA (-fa off) compacted logits match FA compacted logits closely (verifies exact kq_scale capture)
    {
        std::vector<llama_token> pre(toks.begin(), toks.begin() + 360);
        std::vector<llama_token> nxt = { toks[360] };

        llama_context_params cpar = llama_context_default_params();
        cpar.n_ctx           = 1024;
        cpar.n_batch         = (uint32_t) n_batch;
        cpar.n_ubatch        = (uint32_t) n_batch;
        cpar.n_seq_max       = 1;
        cpar.kv_compact      = true;
        cpar.kv_compact_mode = 2;

        cpar.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * factx = llama_init_from_model(model, cpar);
        cpar.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context * nfctx = llama_init_from_model(model, cpar);

        bool ok = (factx != nullptr && nfctx != nullptr);
        double base_diff = INFINITY, comp_diff = INFINITY, comp_kld = INFINITY;
        int32_t f_fa = -1, f_nf = -1;
        if (ok) {
            // Measure uncompacted FA vs non-FA baseline diff on the same prompt
            ok = ok && decode_tokens(factx, pre, 0, n_batch, true);
            ok = ok && decode_tokens(factx, nxt, 360, 1, true);
            std::vector<float> base_fa(llama_get_logits_ith(factx, -1), llama_get_logits_ith(factx, -1) + n_vocab);

            ok = ok && decode_tokens(nfctx, pre, 0, n_batch, true);
            ok = ok && decode_tokens(nfctx, nxt, 360, 1, true);
            base_diff = max_logit_diff(base_fa.data(), llama_get_logits_ith(nfctx, -1), n_vocab);

            // Now compact both with identical parameters and compare
            llama_memory_clear(llama_get_memory(factx), true);
            llama_memory_clear(llama_get_memory(nfctx), true);
            llama_kv_compact_params cp = llama_kv_compact_default_params();
            cp.ratio = 2.0f; cp.n_sink = 8; cp.n_recent = 64; cp.mode = 2;

            llama_kv_compact_qref_enable(factx, 128);
            ok = ok && decode_tokens(factx, pre, 0, n_batch, true);
            f_fa = llama_kv_compact_seq(factx, 0, cp);
            llama_kv_compact_qref_enable(factx, 0);
            ok = ok && decode_tokens(factx, nxt, 360, 1, true);
            std::vector<float> lg_fa(llama_get_logits_ith(factx, -1), llama_get_logits_ith(factx, -1) + n_vocab);

            llama_kv_compact_qref_enable(nfctx, 128);
            ok = ok && decode_tokens(nfctx, pre, 0, n_batch, true);
            f_nf = llama_kv_compact_seq(nfctx, 0, cp);
            llama_kv_compact_qref_enable(nfctx, 0);
            ok = ok && decode_tokens(nfctx, nxt, 360, 1, true);
            const float * lg_nf = llama_get_logits_ith(nfctx, -1);
            comp_diff = max_logit_diff(lg_fa.data(), lg_nf, n_vocab);

            // Compute symmetric KLD between FA and non-FA compacted distributions
            auto lse = [&](const float * l) {
                float mx = l[0];
                for (int32_t v = 1; v < n_vocab; ++v) mx = std::max(mx, l[v]);
                double s = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) s += std::exp((double) l[v] - (double) mx);
                return (double) mx + std::log(s);
            };
            const double z_fa = lse(lg_fa.data());
            const double z_nf = lse(lg_nf);
            comp_kld = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const double lp_a = (double) lg_fa[v] - z_fa;
                if (lp_a < -20.0) continue;
                const double lp_b = (double) lg_nf[v] - z_nf;
                comp_kld += std::exp(lp_a) * (lp_a - lp_b);
            }
            comp_kld = std::max(0.0, comp_kld);
        }
        if (factx) llama_free(factx);
        if (nfctx) llama_free(nfctx);

        const bool pass = ok && f_fa > 0 && f_fa == f_nf && comp_kld < 1e-3 && comp_diff < std::max(0.15, base_diff * 3.0);
        char buf[192];
        snprintf(buf, sizeof(buf), "f=%d base_diff=%.4f comp_diff=%.4f kld=%.6f", f_fa, base_diff, comp_diff, comp_kld);
        check("R9_non_fa_vs_fa_compact_parity", pass, buf);
    }

    printf("=== REGRESSION TESTS DONE: %d failure(s) ===\n", failures);
    return failures;
}

int main(int argc, char ** argv) {
    std::string kld_file;
    std::string recall_file;
    std::string chat_fmt = "gemma4"; // gemma4 | qwen
    bool unit_tests = false;
    bool regression = false;
    std::vector<float>   ratios = { 2.0f, 4.0f, 8.0f };
    std::vector<int32_t> modes  = { 1, 2, 0 };
    int32_t prefix_len    = 2048;
    int32_t eval_len      = 256;
    int32_t target_tokens = 0;
    int32_t n_sink        = 8;
    int32_t n_recent      = 64;
    int32_t n_qref        = 256;
    int32_t max_chunk     = 512;
    int32_t probe_repeat  = 0; // if > 0, append a short chat-formatted self-study prompt to Q_ref without clearing existing queries
    float   ridge_beta    = 1e-2f;
    float   ridge_v       = 1e-2f;

    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * opt) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", opt);
                std::exit(1);
            }
            return argv[++i];
        };
        if      (a == "--unit-tests")    { unit_tests    = true; }
        else if (a == "--regression")    { regression    = true; }
        else if (a == "--kld-file")      { kld_file      = need("--kld-file"); }
        else if (a == "--recall-file")   { recall_file   = need("--recall-file"); }
        else if (a == "--chat-fmt")      { chat_fmt      = need("--chat-fmt"); }
        else if (a == "--ratios")        { ratios        = split_floats(need("--ratios")); }
        else if (a == "--modes")         { modes         = split_ints(need("--modes")); }
        else if (a == "--prefix-len")    { prefix_len    = std::stoi(need("--prefix-len")); }
        else if (a == "--eval-len")      { eval_len      = std::stoi(need("--eval-len")); }
        else if (a == "--target-tokens") { target_tokens = std::stoi(need("--target-tokens")); }
        else if (a == "--n-sink")        { n_sink        = std::stoi(need("--n-sink")); }
        else if (a == "--n-recent")      { n_recent      = std::stoi(need("--n-recent")); }
        else if (a == "--n-qref")        { n_qref        = std::stoi(need("--n-qref")); }
        else if (a == "--max-chunk")     { max_chunk     = std::stoi(need("--max-chunk")); }
        else if (a == "--probe-repeat")  { probe_repeat  = std::stoi(need("--probe-repeat")); }
        else if (a == "--ridge-beta")    { ridge_beta    = std::stof(need("--ridge-beta")); }
        else if (a == "--ridge-v")       { ridge_v       = std::stof(need("--ridge-v")); }
        else { llama_argv.push_back(argv[i]); }
    }

    int total_failures = 0;
    if (unit_tests) {
        total_failures += run_unit_tests();
        if (!regression && kld_file.empty() && recall_file.empty()) {
            return total_failures == 0 ? 0 : 1;
        }
    }

    common_params params;
    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    params.kv_compact = true;
    const bool wants_am_full = std::find(modes.begin(), modes.end(), 0) != modes.end();
    params.kv_compact_mode = wants_am_full ? 0 : (modes.empty() ? 2 : modes[0]);

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    llama_context * ctx = llama_init->context();
    if (!model || !ctx) {
        fprintf(stderr, "failed to load model/context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_batch = params.n_batch;

    if (regression) {
        total_failures += run_regression_tests(model, ctx, params, vocab);
    }

    auto run_probe_if_requested = [&](const std::vector<llama_token> &, int32_t pos_end) {
        if (probe_repeat <= 0) {
            return;
        }
        // Append a short post-prefix self-study query (do NOT clear real conversation Q_ref!), then remove its KV cells
        std::string probe_txt;
        if (chat_fmt == "gemma4") {
            probe_txt =
                "<|turn>user\nBriefly summarize all key facts, names, pronouns, places, objects, colors, codes, and rules from the earlier scenes.<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>";
        } else {
            probe_txt =
                "<|im_start|>user\nBriefly summarize all key facts, names, pronouns, places, objects, colors, codes, and rules from the earlier scenes.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n";
        }
        auto ptoks = common_tokenize(vocab, probe_txt, false, true);
        decode_tokens(ctx, ptoks, pos_end, n_batch, true);
        llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_end, -1);
    };

    //
    // 1. KLD + PPL benchmark
    //
    if (!kld_file.empty()) {
        std::string text = read_file_text(kld_file);
        auto all_toks = common_tokenize(vocab, text, true, true);
        if ((int32_t) all_toks.size() < prefix_len + eval_len) {
            fprintf(stderr, "kld-file has only %zu tokens, need %d\n", all_toks.size(), prefix_len + eval_len);
            return 1;
        }
        std::vector<llama_token> prefix_toks(all_toks.begin(), all_toks.begin() + prefix_len);
        std::vector<llama_token> eval_toks(all_toks.begin() + prefix_len, all_toks.begin() + prefix_len + eval_len);

        printf("\n=== KLD BENCHMARK: prefix=%d eval=%d n_sink=%d n_recent=%d n_qref=%d probe_repeat=%d ===\n",
               prefix_len, eval_len, n_sink, n_recent, n_qref, probe_repeat);

        // Baseline (uncompacted)
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 0);
        if (!decode_tokens(ctx, prefix_toks, 0, n_batch, true)) {
            return 1;
        }
        eval_dist ref_dist;
        double dummy_kld = 0.0, dummy_top = 0.0;
        if (!eval_continuation(ctx, vocab, eval_toks, prefix_len, n_batch, true, nullptr, ref_dist, dummy_kld, dummy_top)) {
            return 1;
        }
        const double ppl_ref = std::exp(ref_dist.mean_nll);
        printf("BASELINE (uncompacted): PPL=%.4f  NLL=%.5f  (prefix=%d, eval=%d)\n\n", ppl_ref, ref_dist.mean_nll, prefix_len, eval_len);
        printf("%-10s | %6s | %11s | %6s | %8s | %8s | %7s | %10s | %8s\n",
               "mode", "ratio", "middle T->M", "freed", "time_ms", "PPL", "PPLx", "KLD(nats)", "same_top");
        printf("-----------+--------+-------------+--------+----------+----------+---------+------------+---------\n");

        std::vector<llama_token> prefix_body(prefix_toks.begin(), prefix_toks.end() - 1);
        std::vector<llama_token> prefix_last = { prefix_toks.back() };

        for (float ratio : ratios) {
            for (int32_t mode : modes) {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_kv_compact_qref_enable(ctx, n_qref);
                llama_kv_compact_qref_clear(ctx);

                // Prefill all but the last prefix token, compact, then decode the last prefix token
                // through the compacted KV cache (avoids partial seq_rm on hybrid recurrent models).
                if (!decode_tokens(ctx, prefix_body, 0, n_batch, true)) {
                    return 1;
                }
                run_probe_if_requested(prefix_body, prefix_len - 1);

                llama_kv_compact_params cp = llama_kv_compact_default_params();
                cp.ratio         = ratio;
                cp.target_tokens = target_tokens;
                cp.n_sink        = n_sink;
                cp.n_recent      = n_recent;
                cp.max_chunk     = max_chunk;
                cp.n_qref        = n_qref;
                cp.ridge_beta    = ridge_beta;
                cp.ridge_v       = ridge_v;
                cp.mode          = mode;

                const int64_t t0 = ggml_time_us();
                const int32_t freed = llama_kv_compact_seq(ctx, 0, cp);
                const double ms = (ggml_time_us() - t0) / 1000.0;
                if (freed < 0) {
                    fprintf(stderr, "llama_kv_compact_seq failed: %d\n", freed);
                    return 1;
                }

                // Disable qref recording during eval
                llama_kv_compact_qref_enable(ctx, 0);

                if (!decode_tokens(ctx, prefix_last, prefix_len - 1, 1, true)) {
                    return 1;
                }

                eval_dist comp_dist;
                double kld = 0.0, same_top = 0.0;
                if (!eval_continuation(ctx, vocab, eval_toks, prefix_len, n_batch, false, &ref_dist, comp_dist, kld, same_top)) {
                    return 1;
                }
                const int32_t T = (prefix_len - 1) - n_sink - n_recent;
                const int32_t M = T - freed;
                const double ppl = std::exp(comp_dist.mean_nll);
                printf("%-10s | %5.1fx | %5d->%-4d | %6d | %8.1f | %8.4f | %6.3fx | %10.5f | %7.2f%%\n",
                       mode_name(mode), ratio, T, M, freed, ms, ppl, ppl / ppl_ref, kld, same_top);
                fflush(stdout);
            }
        }
    }

    //
    // 2. Multi-turn long-context needle & continuity recall benchmark
    //
    if (!recall_file.empty()) {
        std::string wiki = read_file_text(recall_file);
        std::string f1 = wiki.size() > 9000  ? wiki.substr(1000, 5000) : wiki;
        std::string f2 = wiki.size() > 17000 ? wiki.substr(9500, 5000) : wiki;

        std::string sys_txt =
            "You are a careful, faithful story narrator. Follow these permanent world rules strictly:\n"
            "- Elena uses she/her pronouns. Marcus uses he/him pronouns. Priya uses she/her pronouns.\n"
            "- Elena ALREADY got out of her silver hatchback and locked it in Scene 1.\n"
            "- Marcus bakes sourdough in a brick oven (never a toaster).\n"
            "- The brass key code is 4719. The vault code is 8823.\n"
            "- Answer concisely and accurately based only on prior scenes.";

        std::string u1 =
            "[Scene 1]\nElena stepped out of her silver hatchback, locked the doors, and walked into Marcus's bakery. "
            "Marcus pulled sourdough from the brick oven and handed her brass key 4719.\n"
            "[Archive Log A]\n" + f1 + "\n\nConfirm Scene 1 briefly.";
        std::string a1 = "Elena (she/her) exited and locked her silver hatchback, entered Marcus's bakery where he baked sourdough in his brick oven, and received brass key 4719.";
        std::string u2 =
            "[Scene 2]\nPriya arrived carrying a green satchel containing vault code 8823. Marcus poured chamomile tea into a blue mug.\n"
            "[Archive Log B]\n" + f2 + "\n\nConfirm Scene 2 briefly.";
        std::string a2 = "Priya (she/her) arrived with her green satchel holding vault code 8823 while Marcus poured chamomile tea into a blue mug.";
        std::string u3 =
            "Now answer all 5 questions concisely in one paragraph:\n"
            "1) What are the pronouns for Elena, Marcus, and Priya?\n"
            "2) What color and type of car did Elena already exit?\n"
            "3) What appliance did Marcus use to bake sourdough?\n"
            "4) What are the brass key code and the vault code?\n"
            "5) What colors are Priya's satchel and the tea mug?";

        std::string p_prefix, p_suffix;
        if (chat_fmt == "gemma4") {
            p_prefix =
                "<|turn>system\n" + sys_txt + "<turn|>\n"
                "<|turn>user\n" + u1 + "<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>" + a1 + "<turn|>\n"
                "<|turn>user\n" + u2 + "<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>" + a2 + "<turn|>\n";
            p_suffix =
                "<|turn>user\n" + u3 + "<turn|>\n"
                "<|turn>model\n<|thought>\n<thought|>";
        } else {
            p_prefix =
                "<|im_start|>system\n" + sys_txt + "<|im_end|>\n"
                "<|im_start|>user\n" + u1 + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n" + a1 + "<|im_end|>\n"
                "<|im_start|>user\n" + u2 + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n" + a2 + "<|im_end|>\n";
            p_suffix =
                "<|im_start|>user\n" + u3 + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n";
        }

        auto pre_toks = common_tokenize(vocab, p_prefix, true, true);
        auto suf_toks = common_tokenize(vocab, p_suffix, false, true);
        const int32_t n_pre = (int32_t) pre_toks.size();
        const int32_t n_suf = (int32_t) suf_toks.size();

        auto score_needles = [](const std::string & ans) {
            std::string lo = to_lower(ans);
            const char * needles[] = { "hatchback", "silver", "brick oven", "4719", "8823", "green", "blue" };
            int hits = 0;
            for (const char * nd : needles) {
                if (lo.find(nd) != std::string::npos) {
                    hits++;
                }
            }
            return hits;
        };

        printf("\n=== MULTI-TURN RECALL BENCHMARK (chat=%s, prefix=%d toks, question=%d toks) ===\n",
               chat_fmt.c_str(), n_pre, n_suf);

        // Baseline uncompacted
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_kv_compact_qref_enable(ctx, 0);
        decode_tokens(ctx, pre_toks, 0, n_batch, true);
        decode_tokens(ctx, suf_toks, n_pre, n_batch, true);
        std::string ans_base = greedy_generate(ctx, vocab, n_pre + n_suf, 128);
        printf("[BASELINE] needles=%d/7\n  %s\n\n", score_needles(ans_base), ans_base.c_str());

        for (float ratio : ratios) {
            for (int32_t mode : modes) {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_kv_compact_qref_enable(ctx, n_qref);
                llama_kv_compact_qref_clear(ctx);

                decode_tokens(ctx, pre_toks, 0, n_batch, true);
                run_probe_if_requested(pre_toks, n_pre);

                llama_kv_compact_params cp = llama_kv_compact_default_params();
                cp.ratio         = ratio;
                cp.target_tokens = target_tokens;
                cp.n_sink        = n_sink;
                cp.n_recent      = n_recent;
                cp.max_chunk     = max_chunk;
                cp.n_qref        = n_qref;
                cp.ridge_beta    = ridge_beta;
                cp.ridge_v       = ridge_v;
                cp.mode          = mode;

                const int64_t t0 = ggml_time_us();
                const int32_t freed = llama_kv_compact_seq(ctx, 0, cp);
                const double ms = (ggml_time_us() - t0) / 1000.0;
                llama_kv_compact_qref_enable(ctx, 0);

                decode_tokens(ctx, suf_toks, n_pre, n_batch, true);
                std::string ans = greedy_generate(ctx, vocab, n_pre + n_suf, 128);
                printf("[%-10s ratio=%4.1fx freed=%d time=%.1fms] needles=%d/7\n  %s\n\n",
                       mode_name(mode), ratio, freed, ms, score_needles(ans), ans.c_str());
                fflush(stdout);
            }
        }
    }

    llama_backend_free();
    return total_failures == 0 ? 0 : 1;
}
