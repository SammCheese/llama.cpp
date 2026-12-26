#include "llama-kv-compaction.h"

#include "llama-context.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <unordered_set>
#include <vector>

void llama_kv_qref_recorder::clear() {
    for (auto & sq : seq_layers) {
        for (auto & kv : sq.second) {
            kv.second.hist_count   = 0;
            kv.second.recent_count = 0;
            kv.second.recent_pos   = 0;
            kv.second.total_seen   = 0;
        }
    }
}

void llama_kv_qref_recorder::clear_seq(llama_seq_id seq_id) {
    auto it = seq_layers.find(seq_id);
    if (it == seq_layers.end()) {
        return;
    }
    for (auto & kv : it->second) {
        kv.second.hist_count   = 0;
        kv.second.recent_count = 0;
        kv.second.recent_pos   = 0;
        kv.second.total_seen   = 0;
    }
}

static bool parse_fattn_layer(const char * name, int32_t & il_out) {
    if (!name || std::strncmp(name, "fattn-", 6) != 0) {
        return false;
    }
    char * end = nullptr;
    long val = std::strtol(name + 6, &end, 10);
    if (end == name + 6 || *end != '\0' || val < 0) {
        return false;
    }
    il_out = (int32_t) val;
    return true;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static inline float dot_f32(const float * a, const float * b, int32_t n) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int32_t d = 0;
    for (; d + 3 < n; d += 4) {
        s0 += a[d + 0] * b[d + 0];
        s1 += a[d + 1] * b[d + 1];
        s2 += a[d + 2] * b[d + 2];
        s3 += a[d + 3] * b[d + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; d < n; ++d) {
        s += a[d] * b[d];
    }
    return s;
}

bool llama_kv_qref_recorder::eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * rec = static_cast<llama_kv_qref_recorder *>(user_data);

    bool user_want = false;
    if (rec->user_cb) {
        user_want = rec->user_cb(t, ask, rec->user_ud);
    }

    if (rec->max_qref <= 0) {
        return user_want;
    }

    int32_t il = -1;
    const bool is_target = (t->op == GGML_OP_FLASH_ATTN_EXT) && parse_fattn_layer(t->name, il) &&
                           (rec->target_layers.empty() || rec->target_layers.count(il) > 0);

    if (ask) {
        return user_want || is_target;
    }

    if (!is_target) {
        return user_want;
    }

    const ggml_tensor * q = t->src[0];
    if (!q || q->type != GGML_TYPE_F32 || !q->buffer) {
        return true;
    }

    const int32_t d_k    = (int32_t) q->ne[0];
    const int32_t n_tok  = (int32_t) q->ne[1];
    const int32_t n_head = (int32_t) q->ne[2];
    if (d_k <= 0 || n_tok <= 0 || n_head <= 0) {
        return true;
    }

    float kq_scale = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&kq_scale,      (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) t->op_params + 2, sizeof(float));

    // Copy stream 0 of q safely across any permute strides
    const size_t max_off = (size_t) (d_k - 1) * q->nb[0] + (size_t) (n_tok - 1) * q->nb[1] + (size_t) (n_head - 1) * q->nb[2] + sizeof(float);
    std::vector<uint8_t> raw(max_off);
    ggml_backend_tensor_get(q, raw.data(), 0, max_off);

    const int32_t fallback_pos0 = rec->cur_pos.empty() ? 0 : rec->cur_pos[0];

    auto ensure_layer = [&](llama_seq_id sid) -> llama_kv_qref_layer & {
        auto & dst = rec->seq_layers[sid][il];
        if (dst.capacity != rec->max_qref || dst.n_head != n_head || dst.d_k != d_k) {
            dst.n_head       = n_head;
            dst.d_k          = d_k;
            dst.capacity     = rec->max_qref;
            dst.cap_hist     = rec->max_qref / 2;
            dst.cap_recent   = rec->max_qref - dst.cap_hist;
            dst.hist_count   = 0;
            dst.recent_count = 0;
            dst.recent_pos   = 0;
            dst.total_seen   = 0;
            dst.slot_pos.assign(rec->max_qref, 0);
            dst.data.assign((size_t) rec->max_qref * n_head * d_k, 0.0f);
        }
        dst.kq_scale      = kq_scale;
        dst.logit_softcap = logit_softcap;
        return dst;
    };

    auto copy_tok_to_slot = [&](llama_kv_qref_layer & dst, int32_t tok, int32_t slot) {
        dst.slot_pos[slot] = (tok < (int32_t) rec->cur_pos.size()) ? rec->cur_pos[tok] : (fallback_pos0 + tok);
        float * out_tok = dst.data.data() + (size_t) slot * n_head * d_k;
        for (int32_t h = 0; h < n_head; ++h) {
            float * out_h = out_tok + (size_t) h * d_k;
            const size_t base = (size_t) tok * q->nb[1] + (size_t) h * q->nb[2];
            if (q->nb[0] == sizeof(float)) {
                std::memcpy(out_h, raw.data() + base, (size_t) d_k * sizeof(float));
            } else {
                for (int32_t d = 0; d < d_k; ++d) {
                    std::memcpy(&out_h[d], raw.data() + base + (size_t) d * q->nb[0], sizeof(float));
                }
            }
        }
    };

    for (int32_t tok = 0; tok < n_tok; ++tok) {
        const llama_seq_id sid = (tok < (int32_t) rec->cur_seq.size()) ? rec->cur_seq[tok] : 0;
        auto & dst = ensure_layer(sid);
        const uint64_t idx = dst.total_seen++;

        // Reservoir sample into history half [0, cap_hist)
        if (dst.cap_hist > 0) {
            if (dst.hist_count < dst.cap_hist) {
                copy_tok_to_slot(dst, tok, dst.hist_count++);
            } else {
                const uint64_t r = splitmix64(idx ^ ((uint64_t) il * 0x517cc1b727220a95ull)) % (idx + 1);
                if (r < (uint64_t) dst.cap_hist) {
                    copy_tok_to_slot(dst, tok, (int32_t) r);
                }
            }
        }

        // Keep the tail in recent ring buffer [cap_hist, capacity)
        if (dst.cap_recent > 0) {
            copy_tok_to_slot(dst, tok, dst.cap_hist + dst.recent_pos);
            dst.recent_pos = (dst.recent_pos + 1) % dst.cap_recent;
            if (dst.recent_count < dst.cap_recent) {
                dst.recent_count++;
            }
        }
    }

    return true;
}

llama_kv_cache * llama_kv_compact_find_cache(llama_context * ctx) {
    llama_memory_i * mem = ctx->get_memory();
    if (!mem) {
        return nullptr;
    }
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return kv;
    }
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        return iswa->get_base();
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return hyb->get_mem_attn();
    }
    if (auto * hyb_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        auto * iswa = hyb_iswa->get_mem_attn();
        return iswa ? iswa->get_base() : nullptr;
    }
    return nullptr;
}

int32_t llama_kv_compact_seq_used_impl(llama_context * ctx, llama_seq_id seq_id) {
    if (!ctx) {
        return -1;
    }
    llama_kv_cache * kv = llama_kv_compact_find_cache(ctx);
    if (!kv) {
        return -1;
    }
    const auto & cells = kv->get_cells_mut(seq_id);
    int32_t used = 0;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            used++;
        }
    }
    return used;
}

static void dequant_vec(ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, n);
    } else if (type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, n);
    } else {
        const auto * traits = ggml_get_type_traits(type);
        GGML_ASSERT(traits && traits->to_float);
        traits->to_float(src, dst, n);
    }
}

static void quant_vec(ggml_type type, const float * src, void * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, n);
    } else if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src, (ggml_bf16_t *) dst, n);
    } else {
        ggml_quantize_chunk(type, src, dst, 0, 1, n, nullptr);
    }
}

static void solve_nnls_cd(
        const std::vector<double> & G,
        const std::vector<double> & b,
        int32_t M,
        double w_min,
        double w_max,
        std::vector<double> & w) {
    std::vector<double> g(M, 0.0);
    for (int32_t i = 0; i < M; ++i) {
        double s = -b[i];
        const double * Gi = G.data() + (size_t) i * M;
        for (int32_t j = 0; j < M; ++j) {
            s += Gi[j] * w[j];
        }
        g[i] = s;
    }

    const int max_sweeps = 80;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        double max_delta = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            const double diag = G[(size_t) i * M + i];
            if (diag <= 1e-18) {
                continue;
            }
            double w_new = std::clamp(w[i] - g[i] / diag, w_min, w_max);
            const double dw = w_new - w[i];
            if (std::fabs(dw) > 1e-12) {
                w[i] = w_new;
                max_delta = std::max(max_delta, std::fabs(dw));
                const double * Gi = G.data() + (size_t) i * M;
                for (int32_t j = 0; j < M; ++j) {
                    g[j] += dw * Gi[j];
                }
            }
        }
        if (max_delta < 1e-6) {
            break;
        }
    }
}

static bool solve_cholesky_multi(std::vector<double> & S, std::vector<double> & B, int32_t M, int32_t D) {
    for (int32_t i = 0; i < M; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double sum = S[(size_t) i * M + j];
            const double * Li = S.data() + (size_t) i * M;
            const double * Lj = S.data() + (size_t) j * M;
            for (int32_t k = 0; k < j; ++k) {
                sum -= Li[k] * Lj[k];
            }
            if (i == j) {
                if (sum <= 1e-18) {
                    return false;
                }
                S[(size_t) i * M + j] = std::sqrt(sum);
            } else {
                S[(size_t) i * M + j] = sum / S[(size_t) j * M + j];
            }
        }
    }

    for (int32_t i = 0; i < M; ++i) {
        const double inv_diag = 1.0 / S[(size_t) i * M + i];
        double * Bi = B.data() + (size_t) i * D;
        const double * Li = S.data() + (size_t) i * M;
        for (int32_t k = 0; k < i; ++k) {
            const double lik = Li[k];
            const double * Bk = B.data() + (size_t) k * D;
            for (int32_t d = 0; d < D; ++d) {
                Bi[d] -= lik * Bk[d];
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            Bi[d] *= inv_diag;
        }
    }

    for (int32_t i = M - 1; i >= 0; --i) {
        const double inv_diag = 1.0 / S[(size_t) i * M + i];
        double * Bi = B.data() + (size_t) i * D;
        for (int32_t k = i + 1; k < M; ++k) {
            const double lki = S[(size_t) k * M + i];
            const double * Bk = B.data() + (size_t) k * D;
            for (int32_t d = 0; d < D; ++d) {
                Bi[d] -= lki * Bk[d];
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            Bi[d] *= inv_diag;
        }
    }

    return true;
}

int32_t llama_kv_compact_run(
        llama_context * ctx,
         llama_seq_id   seq_id,
        const llama_kv_compact_params & params,
        const llama_kv_qref_recorder * recorder) {
    if (!ctx) {
        return -1;
    }

    ctx->synchronize();

    llama_kv_cache * kv = llama_kv_compact_find_cache(ctx);
    if (!kv) {
        LLAMA_LOG_ERROR("%s: model has no full-attention KV cache\n", __func__);
        return -1;
    }

    if (kv->is_compact_k_eq_v()) {
        LLAMA_LOG_ERROR("%s: compact K=V cache is active; set LLAMA_KV_COMPACT_DISABLE=1 to use Attention Matching KV compaction\n", __func__);
        return -2;
    }

    if (!recorder || recorder->seq_layers.empty()) {
        LLAMA_LOG_ERROR("%s: no reference queries recorded; call llama_kv_compact_qref_enable() before decoding\n", __func__);
        return -3;
    }
    const auto seq_it = recorder->seq_layers.find(seq_id);
    if (seq_it == recorder->seq_layers.end() || seq_it->second.empty()) {
        LLAMA_LOG_ERROR("%s: no reference queries recorded for seq_id %d\n", __func__, seq_id);
        return -3;
    }
    const auto & rec_layers = seq_it->second;

    const uint32_t strm = kv->get_stream(seq_id);
    auto & cells = kv->get_cells_mut(seq_id);

    struct cell_entry {
        uint32_t  cell_idx;
        llama_pos pos;
    };
    std::vector<cell_entry> seq_cells;
    seq_cells.reserve(cells.get_used());
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            if (cells.seq_count(i) > 1) {
                LLAMA_LOG_ERROR("%s: cell %u is shared by multiple sequences; compacting shared cells is not supported\n", __func__, i);
                return -4;
            }
            seq_cells.push_back({ i, cells.pos_get(i) });
        }
    }

    std::sort(seq_cells.begin(), seq_cells.end(), [](const cell_entry & a, const cell_entry & b) {
        return a.pos < b.pos || (a.pos == b.pos && a.cell_idx < b.cell_idx);
    });

    const int32_t N        = (int32_t) seq_cells.size();
    const int32_t n_sink   = std::max<int32_t>(0, params.n_sink);
    const int32_t n_recent = std::max<int32_t>(0, params.n_recent);
    const int32_t T        = N - n_sink - n_recent;
    if (T <= std::max<int32_t>(2, params.min_keep)) {
        return 0;
    }

    int32_t M_total = 0;
    if (params.target_tokens > 0 && params.ratio > 1.0f) {
        M_total = std::min<int32_t>(params.target_tokens, (int32_t) std::ceil((double) T / (double) params.ratio));
    } else if (params.target_tokens > 0) {
        M_total = params.target_tokens;
    } else if (params.ratio > 1.0f) {
        M_total = (int32_t) std::ceil((double) T / (double) params.ratio);
    } else {
        return 0;
    }
    M_total = std::clamp<int32_t>(M_total, std::max<int32_t>(1, params.min_keep), T - 1);

    const int32_t max_blk = std::max<int32_t>(64, params.max_chunk > 0 ? params.max_chunk : 512);
    const int32_t min_dist = std::max<int32_t>(32, n_recent);

    std::vector<uint32_t> cells_keep(M_total);
    for (int32_t i = 0; i < M_total; ++i) {
        cells_keep[i] = seq_cells[n_sink + i].cell_idx;
    }

    if (params.mode != 1) {
        kv->ensure_kq_bias();
    }

    const auto & hparams   = ctx->get_model().hparams;
    const auto   layer_ids = kv->get_layer_ids();
    const uint64_t kv_size = kv->get_size();
    const bool     v_trans = kv->get_v_trans();

    const int64_t t0_us = ggml_time_us();

    // Span all N cells of the sequence so Step 1 can compute exact full-context Z_tot(q) including sinks and recent
    uint32_t c_min = cells.size();
    uint32_t c_max = 0;
    for (int32_t k = 0; k < N; ++k) {
        c_min = std::min(c_min, seq_cells[k].cell_idx);
        c_max = std::max(c_max, seq_cells[k].cell_idx);
    }
    const uint32_t c_span = c_max - c_min + 1;

    uint32_t c_mid_min = cells.size();
    uint32_t c_mid_max = 0;
    for (int32_t j = 0; j < T; ++j) {
        const uint32_t c = seq_cells[n_sink + j].cell_idx;
        c_mid_min = std::min(c_mid_min, c);
        c_mid_max = std::max(c_mid_max, c);
    }
    const uint32_t c_mid_span = c_mid_max - c_mid_min + 1;

    struct layer_work {
        int32_t il = 0;
        const llama_kv_qref_layer * qrec = nullptr;
        ggml_tensor * k_tensor = nullptr;
        ggml_tensor * v_tensor = nullptr;
        int32_t n_head = 0, n_head_kv = 0, gqa = 0, d_k = 0, d_v = 0;
        int64_t n_embd_k_gqa = 0, n_embd_v_gqa = 0;
        size_t k_row_bytes = 0, k_head_bytes = 0, v_row_bytes = 0, v_head_bytes = 0;
        size_t k_base_off = 0, v_base_off = 0;
        std::vector<uint8_t> k_buf; // covers [c_min .. c_max]
        std::vector<uint8_t> v_buf; // covers [c_mid_min .. c_mid_max] (or full stream if v_trans)
        std::vector<std::vector<float>> beta_out; // [n_head_kv][M_total]
    };

    std::vector<layer_work> lworks(layer_ids.size());
    struct head_job {
        size_t  li;
        int32_t h_kv;
    };
    std::vector<head_job> jobs;

    for (size_t li = 0; li < layer_ids.size(); ++li) {
        auto & lw = lworks[li];
        lw.il = (int32_t) layer_ids[li];
        const auto qit = rec_layers.find(lw.il);
        if (qit == rec_layers.end() || (qit->second.hist_count + qit->second.recent_count) == 0) {
            LLAMA_LOG_ERROR("%s: missing recorded Q_ref for layer %d\n", __func__, lw.il);
            return -5;
        }
        lw.qrec     = &qit->second;
        lw.k_tensor = kv->get_k_storage(lw.il);
        lw.v_tensor = kv->get_v_storage(lw.il);
        if (!lw.k_tensor || !lw.v_tensor) {
            LLAMA_LOG_ERROR("%s: missing K or V storage for layer %d\n", __func__, lw.il);
            return -6;
        }

        lw.n_head       = (int32_t) hparams.n_head(lw.il);
        lw.n_head_kv    = (int32_t) hparams.n_head_kv(lw.il);
        lw.gqa          = lw.n_head / lw.n_head_kv;
        lw.d_k          = (int32_t) hparams.n_embd_head_k(lw.il);
        lw.d_v          = (int32_t) hparams.n_embd_head_v(lw.il);
        lw.n_embd_k_gqa = lw.k_tensor->ne[0];
        lw.n_embd_v_gqa = lw.v_tensor->ne[0];

        lw.k_row_bytes  = ggml_row_size(lw.k_tensor->type, lw.n_embd_k_gqa);
        lw.k_head_bytes = ggml_row_size(lw.k_tensor->type, lw.d_k);
        lw.v_row_bytes  = v_trans ? 0 : ggml_row_size(lw.v_tensor->type, lw.n_embd_v_gqa);
        lw.v_head_bytes = v_trans ? 0 : ggml_row_size(lw.v_tensor->type, lw.d_v);

        lw.k_base_off = (size_t) (strm * kv_size + c_min) * lw.k_row_bytes;
        lw.k_buf.resize((size_t) c_span * lw.k_row_bytes);
        ggml_backend_tensor_get(lw.k_tensor, lw.k_buf.data(), lw.k_base_off, lw.k_buf.size());

        if (!v_trans) {
            lw.v_base_off = (size_t) (strm * kv_size + c_mid_min) * lw.v_row_bytes;
            lw.v_buf.resize((size_t) c_mid_span * lw.v_row_bytes);
            ggml_backend_tensor_get(lw.v_tensor, lw.v_buf.data(), lw.v_base_off, lw.v_buf.size());
        } else {
            const size_t v_strm_bytes = ggml_row_size(lw.v_tensor->type, kv_size * lw.n_embd_v_gqa);
            lw.v_base_off = (size_t) strm * v_strm_bytes;
            lw.v_buf.resize(v_strm_bytes);
            ggml_backend_tensor_get(lw.v_tensor, lw.v_buf.data(), lw.v_base_off, lw.v_buf.size());
        }

        lw.beta_out.assign(lw.n_head_kv, std::vector<float>(M_total, 0.0f));
        for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
            jobs.push_back({ li, h_kv });
        }
    }

    const llama_pos pos_mid_first = seq_cells[n_sink].pos;
    const llama_pos pos_mid_last  = seq_cells[n_sink + T - 1].pos;

    std::atomic<size_t> next_job{0};
    const int32_t n_workers = std::max<int32_t>(1, std::min<int32_t>((int32_t) jobs.size(), std::max<int32_t>(1, ctx->n_threads())));

    std::vector<double> job_beta_abs_sum(jobs.size(), 0.0);
    std::vector<double> job_beta_abs_max(jobs.size(), 0.0);

    auto worker_fn = [&]() {
        while (true) {
            const size_t ji = next_job.fetch_add(1);
            if (ji >= jobs.size()) {
                break;
            }
            auto & lw = lworks[jobs[ji].li];
            const int32_t h_kv = jobs[ji].h_kv;
            const auto & qrec  = *lw.qrec;
            const int32_t d_k  = lw.d_k;
            const int32_t d_v  = lw.d_v;

            // Gather deduplicated Q_ref slots, prioritizing recent queries first
            std::vector<int32_t> qslots;
            qslots.reserve(qrec.hist_count + qrec.recent_count);
            std::unordered_set<int32_t> seen_pos;
            seen_pos.reserve(qrec.hist_count + qrec.recent_count);

            for (int32_t i = 0; i < qrec.recent_count; ++i) {
                const int32_t ridx = (qrec.recent_pos - qrec.recent_count + i + qrec.cap_recent * 2) % qrec.cap_recent;
                const int32_t sl   = qrec.cap_hist + ridx;
                if (seen_pos.insert(qrec.slot_pos[sl]).second) {
                    qslots.push_back(sl);
                }
            }
            for (int32_t i = 0; i < qrec.hist_count; ++i) {
                if (params.n_qref > 0 && (int32_t) qslots.size() >= params.n_qref) {
                    break;
                }
                if (seen_pos.insert(qrec.slot_pos[i]).second) {
                    qslots.push_back(i);
                }
            }
            if (params.n_qref > 0 && (int32_t) qslots.size() > params.n_qref) {
                qslots.resize(params.n_qref);
            }
            std::sort(qslots.begin(), qslots.end(), [&](int32_t a, int32_t b) {
                return qrec.slot_pos[a] < qrec.slot_pos[b];
            });

            const int32_t n_qtok = (int32_t) qslots.size();
            const int32_t N_q    = n_qtok * lw.gqa;
            const float   scale  = qrec.kq_scale > 0.0f ? qrec.kq_scale : (1.0f / std::sqrt((float) d_k));
            const float   softcap = qrec.logit_softcap;

            std::vector<float>   Q((size_t) N_q * d_k);
            std::vector<int32_t> Q_pos(N_q, 0);
            for (int32_t qi = 0; qi < n_qtok; ++qi) {
                const int32_t sl = qslots[qi];
                const float * q_tok = qrec.data.data() + (size_t) sl * lw.n_head * d_k;
                const int32_t qp = qrec.slot_pos[sl];
                for (int32_t g = 0; g < lw.gqa; ++g) {
                    const int32_t h_q = h_kv * lw.gqa + g;
                    std::memcpy(Q.data() + (size_t) (qi * lw.gqa + g) * d_k, q_tok + (size_t) h_q * d_k, (size_t) d_k * sizeof(float));
                    Q_pos[qi * lw.gqa + g] = qp;
                }
            }

            // Dequantize all N keys (for exact full-context Z_tot) and middle T values
            std::vector<float> K_all((size_t) N * d_k);
            std::vector<float> beta_all(N, 0.0f);
            for (int32_t k = 0; k < N; ++k) {
                const uint32_t c   = seq_cells[k].cell_idx;
                const uint32_t rel = c - c_min;
                dequant_vec(lw.k_tensor->type, lw.k_buf.data() + (size_t) rel * lw.k_row_bytes + (size_t) h_kv * lw.k_head_bytes,
                            K_all.data() + (size_t) k * d_k, d_k);
                if (params.recompact_beta) {
                    beta_all[k] = kv->get_cell_kq_bias(lw.il, strm, c, h_kv);
                }
            }

            std::vector<float> V_mid((size_t) T * d_v);
            for (int32_t j = 0; j < T; ++j) {
                const uint32_t c = seq_cells[n_sink + j].cell_idx;
                if (!v_trans) {
                    const uint32_t rel = c - c_mid_min;
                    dequant_vec(lw.v_tensor->type, lw.v_buf.data() + (size_t) rel * lw.v_row_bytes + (size_t) h_kv * lw.v_head_bytes,
                                V_mid.data() + (size_t) j * d_v, d_v);
                } else {
                    const size_t elem_sz = ggml_type_size(lw.v_tensor->type);
                    for (int32_t d = 0; d < d_v; ++d) {
                        const size_t pos_el = (size_t) (h_kv * d_v + d) * kv_size + c;
                        float val = 0.0f;
                        dequant_vec(lw.v_tensor->type, lw.v_buf.data() + pos_el * elem_sz, &val, 1);
                        V_mid[(size_t) j * d_v + d] = val;
                    }
                }
            }

            // Step 1: Exact full-context causal attention probabilities P_mid [N_q, T]
            // In-middle queries only score/match keys >= min_dist behind them to exclude local syntax noise.
            std::vector<float>   P_mid((size_t) N_q * T, 0.0f);
            std::vector<int32_t> q_vis_mid(N_q, 0);
            std::vector<double>  score_max(T, 0.0);
            std::vector<double>  score_sum(T, 0.0);
            std::vector<int32_t> key_vis_cnt(T, 0);
            std::vector<float>   logits_tmp(N);

            for (int32_t q = 0; q < N_q; ++q) {
                const int32_t qp = Q_pos[q];
                const llama_pos vis_cut = (qp >= pos_mid_last) ? pos_mid_last : (qp - min_dist);
                if (vis_cut < pos_mid_first) {
                    continue;
                }

                // Count causally visible keys in [0, N)
                int32_t vis_all = 0;
                while (vis_all < N && seq_cells[vis_all].pos <= qp) {
                    vis_all++;
                }
                if (vis_all == 0) {
                    continue;
                }

                // Count long-range visible middle keys in [0, T)
                int32_t vis_m = 0;
                while (vis_m < T && seq_cells[n_sink + vis_m].pos <= vis_cut) {
                    vis_m++;
                }
                if (vis_m == 0) {
                    continue;
                }

                const float * qq = Q.data() + (size_t) q * d_k;
                double ml = -1e30;
                for (int32_t k = 0; k < vis_all; ++k) {
                    float logit = dot_f32(qq, K_all.data() + (size_t) k * d_k, d_k) * scale;
                    if (softcap > 0.0f) {
                        logit = softcap * std::tanh(logit / softcap);
                    }
                    logit += beta_all[k];
                    logits_tmp[k] = logit;
                    if ((double) logit > ml) {
                        ml = (double) logit;
                    }
                }

                double z_tot = 0.0;
                for (int32_t k = 0; k < vis_all; ++k) {
                    z_tot += std::exp((double) logits_tmp[k] - ml);
                }
                const double inv_z = 1.0 / std::max(z_tot, 1e-30);

                float * prow = P_mid.data() + (size_t) q * T;
                double alpha_q = 0.0;
                for (int32_t j = 0; j < vis_m; ++j) {
                    const double p = std::exp((double) logits_tmp[n_sink + j] - ml) * inv_z;
                    prow[j] = (float) p;
                    alpha_q += p;
                    if (p > score_max[j]) {
                        score_max[j] = p;
                    }
                    score_sum[j] += p;
                    key_vis_cnt[j]++;
                }
                if (alpha_q > 1e-12) {
                    q_vis_mid[q] = vis_m;
                }
            }

            // Step 2: Global top-M_total key selection across all T middle keys
            std::vector<int32_t> order(T);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + M_total, order.end(), [&](int32_t a, int32_t b) {
                const double ma = key_vis_cnt[a] > 0 ? score_sum[a] / (double) key_vis_cnt[a] : 0.0;
                const double mb = key_vis_cnt[b] > 0 ? score_sum[b] / (double) key_vis_cnt[b] : 0.0;
                return (score_max[a] + 1e-2 * ma) > (score_max[b] + 1e-2 * mb);
            });
            std::vector<int32_t> sel(order.begin(), order.begin() + M_total);
            std::sort(sel.begin(), sel.end());

            std::vector<float> K_sel((size_t) M_total * d_k);
            std::vector<float> V_new((size_t) M_total * d_v);
            std::vector<float> beta_new(M_total, 0.0f);
            for (int32_t i = 0; i < M_total; ++i) {
                const int32_t sj = sel[i];
                std::memcpy(K_sel.data() + (size_t) i * d_k, K_all.data() + (size_t) (n_sink + sj) * d_k, (size_t) d_k * sizeof(float));
                std::memcpy(V_new.data() + (size_t) i * d_v, V_mid.data() + (size_t) sj * d_v, (size_t) d_v * sizeof(float));
                beta_new[i] = (params.mode != 1) ? beta_all[n_sink + sj] : 0.0f;
            }

            // Steps 3 & 4: Solve in blocks of <= max_blk selected keys with exact partition of [0, T)
            if (params.mode == 0 || params.mode == 2) {
                const int32_t n_blk = (M_total + max_blk - 1) / max_blk;

                for (int32_t bi = 0; bi < n_blk; ++bi) {
                    const int32_t m0  = (int32_t) ((int64_t) bi * M_total / n_blk);
                    const int32_t m1  = (int32_t) ((int64_t) (bi + 1) * M_total / n_blk);
                    const int32_t M_b = m1 - m0;
                    const int32_t t0  = (bi == 0) ? 0 : (sel[m0 - 1] + sel[m0] + 1) / 2;
                    const int32_t t1  = (bi + 1 == n_blk) ? T : (sel[m1 - 1] + sel[m1] + 1) / 2;

                    std::vector<double> A((size_t) N_q * M_b, 0.0);
                    std::vector<double> alpha_b(N_q, 0.0);
                    std::vector<double> G((size_t) M_b * M_b, 0.0);
                    std::vector<double> b(M_b, 0.0);
                    int32_t n_q_blk = 0;

                    for (int32_t q = 0; q < N_q; ++q) {
                        const int32_t vis_m = q_vis_mid[q];
                        if (vis_m <= t0) {
                            continue;
                        }
                        const int32_t j_end = std::min(t1, vis_m);
                        const float * prow  = P_mid.data() + (size_t) q * T;
                        double ab = 0.0;
                        for (int32_t j = t0; j < j_end; ++j) {
                            ab += (double) prow[j];
                        }
                        if (ab <= 1e-12) {
                            continue;
                        }
                        alpha_b[q] = ab;
                        n_q_blk++;

                        double * arow = A.data() + (size_t) q * M_b;
                        for (int32_t i = 0; i < M_b; ++i) {
                            const int32_t sj = sel[m0 + i];
                            arow[i] = (sj < j_end) ? (double) prow[sj] : 0.0;
                        }
                        for (int32_t i = 0; i < M_b; ++i) {
                            const double aqi = arow[i];
                            if (aqi <= 1e-12) {
                                continue;
                            }
                            b[i] += aqi * ab;
                            double * Gi = G.data() + (size_t) i * M_b;
                            for (int32_t j = i; j < M_b; ++j) {
                                Gi[j] += aqi * arow[j];
                            }
                        }
                    }

                    if (n_q_blk == 0) {
                        continue;
                    }

                    // Step 3: NNLS for mass weights w = exp(delta_beta), regularized toward w = 1.0
                    double trace_G = 0.0;
                    for (int32_t i = 0; i < M_b; ++i) {
                        trace_G += G[(size_t) i * M_b + i];
                    }
                    const double mean_diag_G = trace_G / std::max(1, M_b);
                    const double reg_b       = std::max(1e-10, (double) params.ridge_beta * std::max(1e-4, mean_diag_G));
                    const double w_max       = std::max(4.0, 2.0 * (double) (t1 - t0) / (double) std::max(1, M_b));

                    for (int32_t i = 0; i < M_b; ++i) {
                        G[(size_t) i * M_b + i] += reg_b;
                        b[i]                    += reg_b;
                        for (int32_t j = 0; j < i; ++j) {
                            G[(size_t) i * M_b + j] = G[(size_t) j * M_b + i];
                        }
                    }

                    std::vector<double> w(M_b, 1.0);
                    solve_nnls_cd(G, b, M_b, 1e-2, w_max, w);

                    std::vector<double> w_eff(M_b, 1.0);
                    for (int32_t i = 0; i < M_b; ++i) {
                        const float b_old  = beta_all[n_sink + sel[m0 + i]];
                        const double b_tot = std::clamp((double) b_old + std::log(w[i]), -6.0, 6.0);
                        beta_new[m0 + i]   = (float) b_tot;
                        w_eff[i]           = std::exp(b_tot - (double) b_old);
                    }

                    // Step 4: Weighted Ridge LS for V' (constant-V invariant, weighted by true alpha_b^2)
                    if (params.mode == 0) {
                        std::vector<double> S((size_t) M_b * M_b, 0.0);
                        std::vector<double> RHS((size_t) M_b * d_v, 0.0);
                        std::vector<double> crow(M_b, 0.0);
                        std::vector<double> rrow(d_v, 0.0);

                        for (int32_t q = 0; q < N_q; ++q) {
                            const double ab = alpha_b[q];
                            if (ab <= 1e-12) {
                                continue;
                            }
                            const double * arow = A.data() + (size_t) q * M_b;
                            double ahat = 0.0;
                            for (int32_t i = 0; i < M_b; ++i) {
                                const double v = arow[i] * w_eff[i];
                                crow[i] = v;
                                ahat += v;
                            }
                            if (ahat <= 1e-15) {
                                continue;
                            }
                            const double sc = ab / ahat;
                            for (int32_t i = 0; i < M_b; ++i) {
                                crow[i] *= sc;
                            }

                            std::fill(rrow.begin(), rrow.end(), 0.0);
                            const int32_t j_end = std::min(t1, q_vis_mid[q]);
                            const float * prow  = P_mid.data() + (size_t) q * T;
                            for (int32_t j = t0; j < j_end; ++j) {
                                const double p = (double) prow[j];
                                if (p <= 1e-8) {
                                    continue;
                                }
                                const float * vv = V_mid.data() + (size_t) j * d_v;
                                for (int32_t d = 0; d < d_v; ++d) {
                                    rrow[d] += p * (double) vv[d];
                                }
                            }

                            for (int32_t i = 0; i < M_b; ++i) {
                                const double cqi = crow[i];
                                if (cqi <= 1e-12) {
                                    continue;
                                }
                                const float * vs = V_new.data() + (size_t) (m0 + i) * d_v;
                                for (int32_t d = 0; d < d_v; ++d) {
                                    rrow[d] -= cqi * (double) vs[d];
                                }
                                double * Si = S.data() + (size_t) i * M_b;
                                for (int32_t j = i; j < M_b; ++j) {
                                    Si[j] += cqi * crow[j];
                                }
                            }
                            for (int32_t i = 0; i < M_b; ++i) {
                                const double cqi = crow[i];
                                if (cqi <= 1e-12) {
                                    continue;
                                }
                                double * rhsi = RHS.data() + (size_t) i * d_v;
                                for (int32_t d = 0; d < d_v; ++d) {
                                    rhsi[d] += cqi * rrow[d];
                                }
                            }
                        }

                        double trace_S = 0.0;
                        for (int32_t i = 0; i < M_b; ++i) {
                            trace_S += S[(size_t) i * M_b + i];
                        }
                        const double mean_diag_S = trace_S / std::max(1, M_b);
                        const double lam_v       = std::max(1e-10, (double) params.ridge_v * std::max(1e-4, mean_diag_S));

                        for (int32_t i = 0; i < M_b; ++i) {
                            S[(size_t) i * M_b + i] += lam_v;
                            for (int32_t j = 0; j < i; ++j) {
                                S[(size_t) i * M_b + j] = S[(size_t) j * M_b + i];
                            }
                        }

                        if (solve_cholesky_multi(S, RHS, M_b, d_v)) {
                            for (int32_t i = 0; i < M_b; ++i) {
                                float * vd = V_new.data() + (size_t) (m0 + i) * d_v;
                                const double * dv = RHS.data() + (size_t) i * d_v;
                                for (int32_t d = 0; d < d_v; ++d) {
                                    vd[d] += (float) dv[d];
                                }
                            }
                        }
                    }
                }
            }

            // Write this KV head's disjoint slice into lw.k_buf / lw.v_buf
            double b_sum = 0.0;
            double b_max = 0.0;
            for (int32_t i = 0; i < M_total; ++i) {
                const uint32_t dst_cell = cells_keep[i];
                const uint32_t rel_k    = dst_cell - c_min;
                quant_vec(lw.k_tensor->type, K_sel.data() + (size_t) i * d_k,
                          lw.k_buf.data() + (size_t) rel_k * lw.k_row_bytes + (size_t) h_kv * lw.k_head_bytes, d_k);
                if (!v_trans) {
                    const uint32_t rel_v = dst_cell - c_mid_min;
                    quant_vec(lw.v_tensor->type, V_new.data() + (size_t) i * d_v,
                              lw.v_buf.data() + (size_t) rel_v * lw.v_row_bytes + (size_t) h_kv * lw.v_head_bytes, d_v);
                } else {
                    const size_t elem_sz = ggml_type_size(lw.v_tensor->type);
                    for (int32_t d = 0; d < d_v; ++d) {
                        const size_t pos_el = (size_t) (h_kv * d_v + d) * kv_size + dst_cell;
                        quant_vec(lw.v_tensor->type, &V_new[(size_t) i * d_v + d], lw.v_buf.data() + pos_el * elem_sz, 1);
                    }
                }
                lw.beta_out[h_kv][i] = beta_new[i];
                const double ab = std::fabs((double) beta_new[i]);
                b_sum += ab;
                if (ab > b_max) {
                    b_max = ab;
                }
            }
            job_beta_abs_sum[ji] = b_sum;
            job_beta_abs_max[ji] = b_max;
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_workers - 1);
    for (int32_t w = 0; w < n_workers - 1; ++w) {
        workers.emplace_back(worker_fn);
    }
    worker_fn();
    for (auto & th : workers) {
        th.join();
    }

    // Upload updated K (middle span only), V, and cell biases back to device on main thread
    for (const auto & lw : lworks) {
        const size_t k_mid_off   = (size_t) (c_mid_min - c_min) * lw.k_row_bytes;
        const size_t k_mid_bytes = (size_t) c_mid_span * lw.k_row_bytes;
        ggml_backend_tensor_set(lw.k_tensor, lw.k_buf.data() + k_mid_off, lw.k_base_off + k_mid_off, k_mid_bytes);
        ggml_backend_tensor_set(lw.v_tensor, lw.v_buf.data(), lw.v_base_off, lw.v_buf.size());
        if (params.mode != 1) {
            for (int32_t i = 0; i < M_total; ++i) {
                const uint32_t dst_cell = cells_keep[i];
                for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
                    kv->set_cell_kq_bias(lw.il, strm, dst_cell, h_kv, lw.beta_out[h_kv][i]);
                }
            }
        }
    }

    // Compacted middle cells hold per-head mixtures of surviving text and image entries,
    // so clear stale cell-level mm flags on compacted slots while keeping sink/recent mm flags intact.
    if (cells.seq_has_mm(seq_id)) {
        for (int32_t i = 0; i < M_total; ++i) {
            cells.mm_set(cells_keep[i], 0);
        }
    }

    int32_t n_freed = 0;
    uint32_t new_head = cells.size();
    for (int32_t j = M_total; j < T; ++j) {
        const uint32_t c = seq_cells[n_sink + j].cell_idx;
        cells.rm(c);
        if (kv->has_any_kq_bias()) {
            kv->zero_cell_kq_bias(strm, c);
        }
        if (c < new_head) {
            new_head = c;
        }
        n_freed++;
    }

    auto & head = kv->get_head_mut(seq_id);
    if (new_head < head) {
        head = new_head;
    }

    if (kv->has_any_kq_bias()) {
        kv->sync_kq_bias_to_device();
    }

    ctx->invalidate_graph_reuse();

    double total_b_sum = 0.0;
    double total_b_max = 0.0;
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        total_b_sum += job_beta_abs_sum[ji];
        total_b_max  = std::max(total_b_max, job_beta_abs_max[ji]);
    }
    const double mean_abs_b = jobs.empty() ? 0.0 : total_b_sum / (double) (jobs.size() * (size_t) M_total);

    const double elapsed_ms = (ggml_time_us() - t0_us) / 1000.0;
    LLAMA_LOG_INFO("%s: seq %d mode=%d compacted middle %d -> %d (total %d -> %d, freed %d cells) across %zu layers (%d threads) in %.1f ms (mean|beta|=%.3f max|beta|=%.3f)\n",
            __func__, seq_id, params.mode, T, M_total, N, N - n_freed, n_freed, layer_ids.size(),
            n_workers, elapsed_ms, mean_abs_b, total_b_max);

    return n_freed;
}
