#include "llama-kv-compaction.h"

#include "llama-context.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64))
#include <immintrin.h>
#include <intrin.h>
#define KVC_X86_SIMD 1
#define KVC_NOINLINE __declspec(noinline)
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KVC_X86_SIMD 1
#define KVC_NOINLINE
#else
#define KVC_X86_SIMD 0
#define KVC_NOINLINE
#endif

static bool kvc_has_avx2_fma() {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64))
    static const bool supported = []() {
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) {
            return false;
        }
        int info1[4] = {0, 0, 0, 0};
        __cpuid(info1, 1);
        const bool has_fma     = (info1[2] & (1 << 12)) != 0;
        const bool has_osxsave = (info1[2] & (1 << 27)) != 0;
        if (!has_fma || !has_osxsave || (_xgetbv(0) & 0x6) != 0x6) {
            return false;
        }
        int info7[4] = {0, 0, 0, 0};
        __cpuidex(info7, 7, 0);
        return (info7[1] & (1 << 5)) != 0;
    }();
    return supported;
#elif defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    return false;
#endif
}

#if KVC_X86_SIMD
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s  = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

KVC_NOINLINE static float dot_f32_avx2(const float * a, const float * b, int32_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t d = 0;
    for (; d + 15 < n; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),     _mm256_loadu_ps(b + d),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    for (; d + 7 < n; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; d < n; ++d) {
        s += a[d] * b[d];
    }
    return s;
}

// 4 queries x 3 keys register-blocked AVX2 micro-kernel (12 accumulators + 3 K + 1 Q = 16 YMM regs)
KVC_NOINLINE static void dot_4x3_f32_avx2(
        const float * q0, const float * q1, const float * q2, const float * q3,
        const float * k0, const float * k1, const float * k2,
        int32_t n,
        float * o0, float * o1, float * o2, float * o3) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();

    int32_t d = 0;
    for (; d + 7 < n; d += 8) {
        __m256 kv0 = _mm256_loadu_ps(k0 + d);
        __m256 kv1 = _mm256_loadu_ps(k1 + d);
        __m256 kv2 = _mm256_loadu_ps(k2 + d);

        __m256 qv = _mm256_loadu_ps(q0 + d);
        a00 = _mm256_fmadd_ps(qv, kv0, a00);
        a01 = _mm256_fmadd_ps(qv, kv1, a01);
        a02 = _mm256_fmadd_ps(qv, kv2, a02);

        qv = _mm256_loadu_ps(q1 + d);
        a10 = _mm256_fmadd_ps(qv, kv0, a10);
        a11 = _mm256_fmadd_ps(qv, kv1, a11);
        a12 = _mm256_fmadd_ps(qv, kv2, a12);

        qv = _mm256_loadu_ps(q2 + d);
        a20 = _mm256_fmadd_ps(qv, kv0, a20);
        a21 = _mm256_fmadd_ps(qv, kv1, a21);
        a22 = _mm256_fmadd_ps(qv, kv2, a22);

        qv = _mm256_loadu_ps(q3 + d);
        a30 = _mm256_fmadd_ps(qv, kv0, a30);
        a31 = _mm256_fmadd_ps(qv, kv1, a31);
        a32 = _mm256_fmadd_ps(qv, kv2, a32);
    }

    float r00 = hsum256_ps(a00), r01 = hsum256_ps(a01), r02 = hsum256_ps(a02);
    float r10 = hsum256_ps(a10), r11 = hsum256_ps(a11), r12 = hsum256_ps(a12);
    float r20 = hsum256_ps(a20), r21 = hsum256_ps(a21), r22 = hsum256_ps(a22);
    float r30 = hsum256_ps(a30), r31 = hsum256_ps(a31), r32 = hsum256_ps(a32);

    for (; d < n; ++d) {
        const float kv0 = k0[d], kv1 = k1[d], kv2 = k2[d];
        r00 += q0[d] * kv0; r01 += q0[d] * kv1; r02 += q0[d] * kv2;
        r10 += q1[d] * kv0; r11 += q1[d] * kv1; r12 += q1[d] * kv2;
        r20 += q2[d] * kv0; r21 += q2[d] * kv1; r22 += q2[d] * kv2;
        r30 += q3[d] * kv0; r31 += q3[d] * kv1; r32 += q3[d] * kv2;
    }

    o0[0] = r00; o0[1] = r01; o0[2] = r02;
    o1[0] = r10; o1[1] = r11; o1[2] = r12;
    o2[0] = r20; o2[1] = r21; o2[2] = r22;
    o3[0] = r30; o3[1] = r31; o3[2] = r32;
}

KVC_NOINLINE static void dot_4x1_f32_avx2(
        const float * q0, const float * q1, const float * q2, const float * q3,
        const float * k0,
        int32_t n,
        float & o0, float & o1, float & o2, float & o3) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int32_t d = 0;
    for (; d + 7 < n; d += 8) {
        __m256 kv = _mm256_loadu_ps(k0 + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, a3);
    }
    float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
    for (; d < n; ++d) {
        const float kv = k0[d];
        s0 += q0[d] * kv;
        s1 += q1[d] * kv;
        s2 += q2[d] * kv;
        s3 += q3[d] * kv;
    }
    o0 = s0; o1 = s1; o2 = s2; o3 = s3;
}

KVC_NOINLINE static double dot_f64_avx2(const double * a, const double * b, int32_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),     _mm256_loadu_pd(b + i),     acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    for (; i + 3 < n; i += 4) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    }
    double s = hsum256_pd(_mm256_add_pd(acc0, acc1));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

KVC_NOINLINE static void fmadd_f32_avx2(float * dst, const float * src, float alpha, int32_t n) {
    __m256 av = _mm256_set1_ps(alpha);
    int32_t i = 0;
    for (; i + 15 < n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(av, _mm256_loadu_ps(src + i),     _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(av, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}

KVC_NOINLINE static void fmadd_f64_avx2(double * dst, const double * src, double alpha, int32_t n) {
    __m256d av = _mm256_set1_pd(alpha);
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_pd(dst + i,     _mm256_fmadd_pd(av, _mm256_loadu_pd(src + i),     _mm256_loadu_pd(dst + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_fmadd_pd(av, _mm256_loadu_pd(src + i + 4), _mm256_loadu_pd(dst + i + 4)));
    }
    for (; i + 3 < n; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(av, _mm256_loadu_pd(src + i), _mm256_loadu_pd(dst + i)));
    }
    for (; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}

// Single-pass in-place expf(logits[k] - max_val) with sparsity skip for diff < -16.12 (< 1e-7)
KVC_NOINLINE static double exp_sub_max_sum_avx2(float * logits, int32_t n, float max_val) {
    const __m256 v_max     = _mm256_set1_ps(max_val);
    const __m256 v_cut     = _mm256_set1_ps(-16.11809565f);
    const __m256 v_min     = _mm256_set1_ps(-88.0f);
    const __m256 v_inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2_hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo  = _mm256_set1_ps(1.42860676533018705e-6f);
    const __m256 v_c5      = _mm256_set1_ps(0.008333334f);
    const __m256 v_c4      = _mm256_set1_ps(0.041666668f);
    const __m256 v_c3      = _mm256_set1_ps(0.16666667f);
    const __m256 v_c2      = _mm256_set1_ps(0.5f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_zero    = _mm256_setzero_ps();
    const __m256i v_127    = _mm256_set1_epi32(127);

    double z_tot = 0.0;
    int32_t k = 0;
    for (; k + 7 < n; k += 8) {
        __m256 x   = _mm256_sub_ps(_mm256_loadu_ps(logits + k), v_max);
        __m256 msk = _mm256_cmp_ps(x, v_cut, _CMP_GT_OQ);
        if (_mm256_movemask_ps(msk) == 0) {
            _mm256_storeu_ps(logits + k, v_zero);
            continue;
        }
        x = _mm256_max_ps(x, v_min);
        __m256 z = _mm256_round_ps(_mm256_mul_ps(x, v_inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(z, v_ln2_lo, _mm256_fnmadd_ps(z, v_ln2_hi, x));
        __m256 p = _mm256_fmadd_ps(v_c5, r, v_c4);
        p = _mm256_fmadd_ps(p, r, v_c3);
        p = _mm256_fmadd_ps(p, r, v_c2);
        p = _mm256_fmadd_ps(p, r, v_one);
        p = _mm256_fmadd_ps(p, r, v_one);
        __m256i exp_i = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), v_127), 23);
        __m256 e = _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(exp_i)), msk);
        _mm256_storeu_ps(logits + k, e);
        z_tot += (double) hsum256_ps(e);
    }
    for (; k < n; ++k) {
        const float diff = logits[k] - max_val;
        if (diff <= -16.11809565f) {
            logits[k] = 0.0f;
            continue;
        }
        const float e = std::exp(diff);
        logits[k] = e;
        z_tot += (double) e;
    }
    return z_tot;
}
#endif

static inline float dot_f32_scalar(const float * a, const float * b, int32_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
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

static inline float dot_f32_dispatch(const float * a, const float * b, int32_t n, bool avx2) {
#if KVC_X86_SIMD
    if (avx2) {
        return dot_f32_avx2(a, b, n);
    }
#else
    (void) avx2;
#endif
    return dot_f32_scalar(a, b, n);
}

static inline double dot_f64_dispatch(const double * a, const double * b, int32_t n, bool avx2) {
#if KVC_X86_SIMD
    if (avx2) {
        return dot_f64_avx2(a, b, n);
    }
#else
    (void) avx2;
#endif
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static inline void fmadd_f32(float * dst, const float * src, float alpha, int32_t n, bool avx2) {
#if KVC_X86_SIMD
    if (avx2) {
        fmadd_f32_avx2(dst, src, alpha, n);
        return;
    }
#else
    (void) avx2;
#endif
    for (int32_t i = 0; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}

static inline void fmadd_f64(double * dst, const double * src, double alpha, int32_t n, bool avx2) {
#if KVC_X86_SIMD
    if (avx2) {
        fmadd_f64_avx2(dst, src, alpha, n);
        return;
    }
#else
    (void) avx2;
#endif
    for (int32_t i = 0; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}

static inline double exp_sub_max_sum(float * logits, int32_t n, float max_val, bool avx2) {
#if KVC_X86_SIMD
    if (avx2) {
        return exp_sub_max_sum_avx2(logits, n, max_val);
    }
#else
    (void) avx2;
#endif
    double z_tot = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        const float diff = logits[k] - max_val;
        if (diff <= -16.11809565f) {
            logits[k] = 0.0f;
            continue;
        }
        const float e = std::exp(diff);
        logits[k] = e;
        z_tot += (double) e;
    }
    return z_tot;
}

void llama_kv_qref_recorder::clear() {
    for (auto & sq : seq_layers) {
        for (auto & kv : sq.second) {
            kv.second.hist_count   = 0;
            kv.second.recent_count = 0;
            kv.second.recent_pos   = 0;
            kv.second.total_seen   = 0;
        }
    }
    seq_decode_steps.clear();
}

void llama_kv_qref_recorder::clear_seq(llama_seq_id seq_id) {
    auto it = seq_layers.find(seq_id);
    if (it != seq_layers.end()) {
        for (auto & kv : it->second) {
            kv.second.hist_count   = 0;
            kv.second.recent_count = 0;
            kv.second.recent_pos   = 0;
            kv.second.total_seen   = 0;
        }
    }
    seq_decode_steps.erase(seq_id);
}

static void filter_layer_slots(llama_kv_qref_layer & layer, const std::function<bool(int32_t)> & keep_pos) {
    if (layer.capacity <= 0 || layer.n_head <= 0 || layer.d_k <= 0) {
        return;
    }
    const size_t q_stride = (size_t) layer.n_head * layer.d_k;
    const size_t b_stride = layer.bias_extent > 0 ? (size_t) layer.n_head * (layer.bias_extent + 1) : 0;

    auto move_slot = [&](int32_t dst_sl, int32_t src_sl) {
        if (dst_sl == src_sl) {
            return;
        }
        layer.slot_pos[dst_sl] = layer.slot_pos[src_sl];
        std::memcpy(
            layer.data.data() + (size_t) dst_sl * q_stride,
            layer.data.data() + (size_t) src_sl * q_stride,
            q_stride * sizeof(float));
        if (b_stride > 0) {
            std::memcpy(
                layer.rel_bias_f16.data() + (size_t) dst_sl * b_stride,
                layer.rel_bias_f16.data() + (size_t) src_sl * b_stride,
                b_stride * sizeof(uint16_t));
        }
    };

    int32_t keep_hist = 0;
    for (int32_t i = 0; i < layer.hist_count; ++i) {
        if (keep_pos(layer.slot_pos[i])) {
            move_slot(keep_hist++, i);
        }
    }
    layer.hist_count = keep_hist;

    if (layer.cap_recent > 0 && layer.recent_count > 0) {
        std::vector<int32_t> kept_pos;
        std::vector<float>   kept_q;
        std::vector<uint16_t> kept_b;
        kept_pos.reserve(layer.recent_count);
        kept_q.reserve((size_t) layer.recent_count * q_stride);
        if (b_stride > 0) {
            kept_b.reserve((size_t) layer.recent_count * b_stride);
        }
        for (int32_t i = 0; i < layer.recent_count; ++i) {
            const int32_t ridx = (layer.recent_pos - layer.recent_count + i + layer.cap_recent * 2) % layer.cap_recent;
            const int32_t sl   = layer.cap_hist + ridx;
            if (keep_pos(layer.slot_pos[sl])) {
                kept_pos.push_back(layer.slot_pos[sl]);
                const float * src_q = layer.data.data() + (size_t) sl * q_stride;
                kept_q.insert(kept_q.end(), src_q, src_q + q_stride);
                if (b_stride > 0) {
                    const uint16_t * src_b = layer.rel_bias_f16.data() + (size_t) sl * b_stride;
                    kept_b.insert(kept_b.end(), src_b, src_b + b_stride);
                }
            }
        }
        const int32_t n_keep = (int32_t) kept_pos.size();
        for (int32_t i = 0; i < n_keep; ++i) {
            const int32_t dst_sl = layer.cap_hist + i;
            layer.slot_pos[dst_sl] = kept_pos[i];
            std::memcpy(layer.data.data() + (size_t) dst_sl * q_stride, kept_q.data() + (size_t) i * q_stride, q_stride * sizeof(float));
            if (b_stride > 0) {
                std::memcpy(layer.rel_bias_f16.data() + (size_t) dst_sl * b_stride, kept_b.data() + (size_t) i * b_stride, b_stride * sizeof(uint16_t));
            }
        }
        layer.recent_count = n_keep;
        layer.recent_pos   = n_keep % layer.cap_recent;
    }
}

void llama_kv_qref_recorder::truncate_seq(llama_seq_id seq_id, llama_pos p0) {
    if (p0 <= 0) {
        clear_seq(seq_id);
        return;
    }
    auto it = seq_layers.find(seq_id);
    if (it == seq_layers.end()) {
        return;
    }
    for (auto & kv : it->second) {
        auto & layer = kv.second;
        const int32_t hist_before = layer.hist_count;
        filter_layer_slots(layer, [p0](int32_t pos) { return pos < p0; });
        if (layer.hist_count == 0) {
            layer.total_seen = 0;
        } else if (hist_before > 0 && layer.hist_count < hist_before) {
            const uint64_t scaled = (uint64_t) std::llround((double) layer.total_seen * (double) layer.hist_count / (double) hist_before);
            layer.total_seen = std::max<uint64_t>((uint64_t) layer.hist_count, std::min<uint64_t>(layer.total_seen, scaled));
        }
    }
}

void llama_kv_qref_recorder::prune_seq_le(llama_seq_id seq_id, llama_pos p_max) {
    auto it = seq_layers.find(seq_id);
    if (it == seq_layers.end()) {
        return;
    }
    for (auto & kv : it->second) {
        auto & layer = kv.second;
        filter_layer_slots(layer, [p_max](int32_t pos) { return pos > p_max; });
        // reset reservoir counter to surviving history size so post-compaction queries fill uniformly
        layer.total_seen = (uint64_t) layer.hist_count;
    }
}

void llama_kv_qref_recorder::copy_seq(llama_seq_id src_id, llama_seq_id dst_id) {
    if (src_id == dst_id) {
        return;
    }
    auto it = seq_layers.find(src_id);
    if (it == seq_layers.end()) {
        clear_seq(dst_id);
        return;
    }
    seq_layers[dst_id] = it->second;
    auto dit = seq_decode_steps.find(src_id);
    if (dit != seq_decode_steps.end()) {
        seq_decode_steps[dst_id] = dit->second;
    } else {
        seq_decode_steps.erase(dst_id);
    }
}

static bool parse_prefixed_layer(const char * name, const char * prefix, size_t plen, int32_t & il_out) {
    if (!name || std::strncmp(name, prefix, plen) != 0) {
        return false;
    }
    char * end = nullptr;
    long val = std::strtol(name + plen, &end, 10);
    if (end == name + plen || *end != '\0' || val < 0) {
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

bool llama_kv_qref_recorder::eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * rec = static_cast<llama_kv_qref_recorder *>(user_data);

    bool user_want = false;
    if (rec->user_cb) {
        user_want = rec->user_cb(t, ask, rec->user_ud);
    }

    if (rec->max_qref <= 0 || !rec->cur_capture || rec->paused) {
        return user_want;
    }

    int32_t il = -1;
    const bool has_targets = !rec->target_layers.empty();
    const bool is_fattn = has_targets && (t->op == GGML_OP_FLASH_ATTN_EXT) &&
                          parse_prefixed_layer(t->name, "fattn-", 6, il) &&
                          rec->target_layers.count(il) > 0;
    const bool is_kqmat = has_targets && !is_fattn && (t->op == GGML_OP_MUL_MAT) &&
                          parse_prefixed_layer(t->name, "kq_attn-", 8, il) &&
                          rec->target_layers.count(il) > 0;
    const bool is_smax  = has_targets && !is_fattn && !is_kqmat && (t->op == GGML_OP_SOFT_MAX) &&
                          parse_prefixed_layer(t->name, "kq_smax-", 8, il) &&
                          rec->target_layers.count(il) > 0;

    if (ask) {
        return user_want || is_fattn || is_kqmat || is_smax;
    }

    if (is_smax) {
        float sm_scale = 0.0f;
        float sm_alibi = 0.0f;
        std::memcpy(&sm_scale, (const float *) t->op_params + 0, sizeof(float));
        std::memcpy(&sm_alibi, (const float *) t->op_params + 1, sizeof(float));
        std::vector<float> sm_sinks;
        const ggml_tensor * sinks_t = t->src[2];
        if (sinks_t && sinks_t->type == GGML_TYPE_F32 && sinks_t->buffer && sinks_t->ne[0] > 0) {
            sm_sinks.resize((size_t) sinks_t->ne[0]);
            ggml_backend_tensor_get(sinks_t, sm_sinks.data(), 0, sm_sinks.size() * sizeof(float));
        }
        // Propagate exact non-FA softmax scale, ALiBi max_bias, and sinks to all sequences in this ubatch
        for (const auto & svec : rec->cur_seqs) {
            for (llama_seq_id sid : svec) {
                auto sit = rec->seq_layers.find(sid);
                if (sit == rec->seq_layers.end()) {
                    continue;
                }
                auto lit = sit->second.find(il);
                if (lit == sit->second.end()) {
                    continue;
                }
                lit->second.kq_scale = sm_scale;
                lit->second.max_bias = sm_alibi;
                if (!sm_sinks.empty() && lit->second.sinks.empty() && (int32_t) sm_sinks.size() == lit->second.n_head) {
                    lit->second.sinks = sm_sinks;
                }
            }
        }
        return true;
    }

    if (!is_fattn && !is_kqmat) {
        return user_want;
    }

    const ggml_tensor * q = is_fattn ? t->src[0] : t->src[1];
    if (!q || !q->buffer || (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_BF16 && q->type != GGML_TYPE_F16)) {
        return true;
    }

    const int32_t d_k       = (int32_t) q->ne[0];
    const int32_t n_tok_sl  = (int32_t) q->ne[1];
    const int32_t n_head    = (int32_t) q->ne[2];
    const int32_t n_slices  = std::max<int32_t>(1, (int32_t) q->ne[3]);
    const int32_t n_tok_all = n_tok_sl * n_slices;
    // kv_rows can pad q to whole groups of n_tok_sl; clamp to actual ubatch token count
    const int32_t n_tok     = (!rec->cur_pos.empty() && (int32_t) rec->cur_pos.size() < n_tok_all)
        ? (int32_t) rec->cur_pos.size()
        : n_tok_all;
    if (d_k <= 0 || n_tok <= 0 || n_head <= 0) {
        return true;
    }

    float kq_scale      = rec->default_scale;
    float max_bias      = rec->default_alibi;
    float logit_softcap = rec->default_softcap;
    if (is_fattn) {
        std::memcpy(&kq_scale,      (const float *) t->op_params + 0, sizeof(float));
        std::memcpy(&max_bias,      (const float *) t->op_params + 1, sizeof(float));
        std::memcpy(&logit_softcap, (const float *) t->op_params + 2, sizeof(float));
    }

    // Check optional relative-position bias metadata before copying anything from device
    const ggml_tensor * bias_t = is_fattn ? t->src[6] : nullptr;
    int32_t rel_extent = 0;
    if (bias_t && bias_t->type == GGML_TYPE_F32 && bias_t->buffer &&
            bias_t->ne[0] > 1 && bias_t->ne[1] == n_head && bias_t->ne[2] >= n_tok && ggml_is_contiguous(bias_t)) {
        rel_extent = (int32_t) bias_t->ne[0] - 1;
    } else {
        bias_t = nullptr;
    }

    const int32_t fallback_pos0 = rec->cur_pos.empty() ? 0 : rec->cur_pos[0];
    const size_t  q_elem_sz     = ggml_type_size(q->type);

    struct touched_layer {
        llama_kv_qref_layer * dst;
        std::vector<int32_t>  slot_tok; // -1 if unchanged in this ubatch
    };
    std::vector<touched_layer> touched;
    std::unordered_map<llama_seq_id, size_t> sid_to_touched;

    auto get_touched = [&](llama_seq_id sid) -> touched_layer & {
        auto it = sid_to_touched.find(sid);
        if (it != sid_to_touched.end()) {
            return touched[it->second];
        }
        auto & dst = rec->seq_layers[sid][il];
        if (dst.capacity != rec->max_qref || dst.n_head != n_head || dst.d_k != d_k || dst.bias_extent != rel_extent) {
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
            dst.bias_extent  = rel_extent;
            if (rel_extent > 0) {
                dst.rel_bias_f16.assign((size_t) rec->max_qref * n_head * (rel_extent + 1), 0);
            } else {
                dst.rel_bias_f16.clear();
            }
        }
        dst.kq_scale       = kq_scale;
        dst.max_bias       = max_bias;
        dst.logit_softcap  = logit_softcap;
        dst.attn_out_scale = rec->default_out_scale;
        dst.is_fa          = is_fattn;

        const size_t idx = touched.size();
        touched.push_back({ &dst, std::vector<int32_t>((size_t) dst.capacity, -1) });
        sid_to_touched.emplace(sid, idx);
        return touched[idx];
    };

    // Determine final surviving token-to-slot assignments first to skip unused prefill copies
    const llama_seq_id default_sid = 0;
    for (int32_t tok = 0; tok < n_tok; ++tok) {
        const llama_seq_id * sids = &default_sid;
        size_t n_sids = 1;
        if (tok < (int32_t) rec->cur_seqs.size() && !rec->cur_seqs[tok].empty()) {
            sids   = rec->cur_seqs[tok].data();
            n_sids = rec->cur_seqs[tok].size();
        }
        for (size_t si = 0; si < n_sids; ++si) {
            auto & tl  = get_touched(sids[si]);
            auto & dst = *tl.dst;
            const uint64_t idx = dst.total_seen++;

            if (dst.cap_hist > 0) {
                if (dst.hist_count < dst.cap_hist) {
                    tl.slot_tok[dst.hist_count++] = tok;
                } else {
                    const uint64_t r = splitmix64(idx ^ ((uint64_t) il * 0x517cc1b727220a95ull)) % (idx + 1);
                    if (r < (uint64_t) dst.cap_hist) {
                        tl.slot_tok[(size_t) r] = tok;
                    }
                }
            }

            if (dst.cap_recent > 0) {
                tl.slot_tok[(size_t) (dst.cap_hist + dst.recent_pos)] = tok;
                dst.recent_pos = (dst.recent_pos + 1) % dst.cap_recent;
                if (dst.recent_count < dst.cap_recent) {
                    dst.recent_count++;
                }
            }
        }
    }

    struct slot_write {
        llama_kv_qref_layer * dst;
        int32_t               slot;
        int32_t               tok;
    };
    std::vector<slot_write> writes;
    bool need_sinks = false;
    for (const auto & tl : touched) {
        if (tl.dst->sinks.empty()) {
            need_sinks = true;
        }
        for (int32_t sl = 0; sl < tl.dst->capacity; ++sl) {
            if (tl.slot_tok[(size_t) sl] >= 0) {
                writes.push_back({ tl.dst, sl, tl.slot_tok[(size_t) sl] });
            }
        }
    }
    if (writes.empty()) {
        return true;
    }

    // Optional virtual attention sink logits [n_head] (t->src[4] on FA)
    if (is_fattn && need_sinks) {
        const ggml_tensor * sinks_t = t->src[4];
        if (sinks_t && sinks_t->type == GGML_TYPE_F32 && sinks_t->buffer && sinks_t->ne[0] == n_head) {
            std::vector<float> cur_sinks((size_t) n_head);
            ggml_backend_tensor_get(sinks_t, cur_sinks.data(), 0, (size_t) n_head * sizeof(float));
            for (const auto & tl : touched) {
                if (tl.dst->sinks.empty()) {
                    tl.dst->sinks = cur_sinks;
                }
            }
        }
    }

    std::sort(writes.begin(), writes.end(), [](const slot_write & a, const slot_write & b) {
        return a.tok < b.tok;
    });
    for (const auto & w : writes) {
        w.dst->slot_pos[(size_t) w.slot] = (w.tok < (int32_t) rec->cur_pos.size()) ? rec->cur_pos[w.tok] : (fallback_pos0 + w.tok);
    }

    auto convert_q_row = [&](const uint8_t * src, float * dst_f32) {
        if (q->nb[0] == q_elem_sz) {
            if (q->type == GGML_TYPE_F32) {
                std::memcpy(dst_f32, src, (size_t) d_k * sizeof(float));
            } else if (q->type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst_f32, d_k);
            } else {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst_f32, d_k);
            }
        } else {
            for (int32_t d = 0; d < d_k; ++d) {
                const uint8_t * p = src + (size_t) d * q->nb[0];
                if (q->type == GGML_TYPE_F32) {
                    std::memcpy(&dst_f32[d], p, sizeof(float));
                } else if (q->type == GGML_TYPE_BF16) {
                    ggml_bf16_t v;
                    std::memcpy(&v, p, sizeof(v));
                    ggml_bf16_to_fp32_row(&v, &dst_f32[d], 1);
                } else {
                    ggml_fp16_t v;
                    std::memcpy(&v, p, sizeof(v));
                    ggml_fp16_to_fp32_row(&v, &dst_f32[d], 1);
                }
            }
        }
    };

    // Group selected tokens into contiguous runs within each slice to avoid copying unused prefill rows
    struct tok_run {
        int32_t sl;
        int32_t ti0;
        int32_t ti1;
        size_t  w_beg;
        size_t  w_end;
    };
    std::vector<tok_run> runs;
    int32_t n_unique_toks = 0;
    {
        size_t wi = 0;
        while (wi < writes.size()) {
            const int32_t tok0 = writes[wi].tok;
            const int32_t sl   = tok0 / n_tok_sl;
            const int32_t ti0  = tok0 % n_tok_sl;
            int32_t ti_end     = ti0 + 1;
            const size_t w_beg = wi;
            n_unique_toks++;
            wi++;
            while (wi < writes.size()) {
                const int32_t tcur = writes[wi].tok;
                if (tcur == writes[wi - 1].tok) {
                    wi++;
                    continue;
                }
                const int32_t sl_c = tcur / n_tok_sl;
                const int32_t ti_c = tcur % n_tok_sl;
                if (sl_c == sl && ti_c == ti_end) {
                    ti_end++;
                    n_unique_toks++;
                    wi++;
                } else {
                    break;
                }
            }
            runs.push_back({ sl, ti0, ti_end, w_beg, wi });
        }
    }

    const bool can_selective = (q->nb[0] == q_elem_sz) && (q->nb[1] == (size_t) d_k * q_elem_sz);
    const bool use_selective = can_selective && (n_tok > 64) && (n_unique_toks * 2 < n_tok_all) &&
                               (runs.size() * (size_t) n_head <= 96);

    if (use_selective) {
        for (const auto & run : runs) {
            const size_t run_toks  = (size_t) (run.ti1 - run.ti0);
            const size_t run_bytes = run_toks * q->nb[1];
            if (rec->raw_scratch.size() < run_bytes) {
                rec->raw_scratch.resize(run_bytes);
            }
            for (int32_t h = 0; h < n_head; ++h) {
                const size_t off = (size_t) run.ti0 * q->nb[1] + (size_t) h * q->nb[2] + (size_t) run.sl * q->nb[3];
                ggml_backend_tensor_get(q, rec->raw_scratch.data(), off, run_bytes);
                for (size_t wi = run.w_beg; wi < run.w_end; ++wi) {
                    const auto & w  = writes[wi];
                    const int32_t local_ti = (w.tok % n_tok_sl) - run.ti0;
                    float * out_h = w.dst->data.data() + ((size_t) w.slot * n_head + (size_t) h) * d_k;
                    convert_q_row(rec->raw_scratch.data() + (size_t) local_ti * q->nb[1], out_h);
                }
            }
        }
    } else {
        const size_t max_off = (size_t) (d_k - 1) * q->nb[0]
                             + (size_t) (n_tok_sl - 1) * q->nb[1]
                             + (size_t) (n_head - 1) * q->nb[2]
                             + (size_t) (n_slices - 1) * q->nb[3]
                             + q_elem_sz;
        if (rec->raw_scratch.size() < max_off) {
            rec->raw_scratch.resize(max_off);
        }
        ggml_backend_tensor_get(q, rec->raw_scratch.data(), 0, max_off);

        for (const auto & w : writes) {
            const int32_t sl = w.tok / n_tok_sl;
            const int32_t ti = w.tok % n_tok_sl;
            float * out_tok  = w.dst->data.data() + (size_t) w.slot * n_head * d_k;
            for (int32_t h = 0; h < n_head; ++h) {
                const size_t base = (size_t) ti * q->nb[1] + (size_t) h * q->nb[2] + (size_t) sl * q->nb[3];
                convert_q_row(rec->raw_scratch.data() + base, out_tok + (size_t) h * d_k);
            }
        }
    }

    if (bias_t && rel_extent > 0) {
        const size_t per_tok = (size_t) n_head * (size_t) (rel_extent + 1);
        std::vector<float> run_bias;
        for (const auto & run : runs) {
            const int32_t tok_start = run.sl * n_tok_sl + run.ti0;
            const size_t  run_toks  = (size_t) (run.ti1 - run.ti0);
            run_bias.resize(run_toks * per_tok);
            ggml_backend_tensor_get(bias_t, run_bias.data(),
                    (size_t) tok_start * per_tok * sizeof(float),
                    run_bias.size() * sizeof(float));
            for (size_t wi = run.w_beg; wi < run.w_end; ++wi) {
                const auto & w = writes[wi];
                const size_t local_t = (size_t) (w.tok - tok_start);
                ggml_fp32_to_fp16_row(run_bias.data() + local_t * per_tok,
                        (ggml_fp16_t *) (w.dst->rel_bias_f16.data() + (size_t) w.slot * per_tok),
                        (int64_t) per_tok);
            }
        }
    }

    // release oversized scratch buffers allocated during large prefills
    if (rec->raw_scratch.capacity() > (16u << 20) && n_tok > 64) {
        std::vector<uint8_t>().swap(rec->raw_scratch);
    }

    return true;
}

llama_kv_cache * llama_kv_compact_find_cache(llama_context * ctx) {
    llama_memory_i * mem = ctx->get_memory();
    if (!mem) {
        return nullptr;
    }
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return kv->get_n_swa() == 0 ? kv : nullptr;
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
    if (auto * dsa = dynamic_cast<llama_kv_cache_dsa *>(mem)) {
        return dsa->get_mla();
    }
    if (auto * dsa_iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem)) {
        auto * dsa = dsa_iswa->get_dsa();
        return dsa ? dsa->get_mla() : nullptr;
    }
    if (auto * msa = dynamic_cast<llama_kv_cache_msa *>(mem)) {
        return msa->get_base();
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
        std::vector<double> & w,
        bool avx2) {
    std::vector<double> g(M, 0.0);
    for (int32_t i = 0; i < M; ++i) {
        g[i] = dot_f64_dispatch(G.data() + (size_t) i * M, w.data(), M, avx2) - b[i];
    }

    const int max_sweeps = 80;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        double max_delta = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            const double diag = G[(size_t) i * M + i];
            if (diag <= 1e-18) {
                continue;
            }
            const double w_new = std::clamp(w[i] - g[i] / diag, w_min, w_max);
            const double dw = w_new - w[i];
            if (std::fabs(dw) > 1e-12) {
                w[i] = w_new;
                max_delta = std::max(max_delta, std::fabs(dw));
                fmadd_f64(g.data(), G.data() + (size_t) i * M, dw, M, avx2);
            }
        }
        if (max_delta < 1e-3) {
            break;
        }
    }
}

static bool solve_cholesky_multi_f32(std::vector<double> & S, std::vector<float> & B, int32_t M, int32_t D, bool avx2) {
    for (int32_t i = 0; i < M; ++i) {
        double * Li = S.data() + (size_t) i * M;
        for (int32_t j = 0; j <= i; ++j) {
            const double * Lj = S.data() + (size_t) j * M;
            const double sum = Li[j] - dot_f64_dispatch(Li, Lj, j, avx2);
            if (i == j) {
                if (sum <= 1e-18) {
                    return false;
                }
                Li[j] = std::sqrt(sum);
            } else {
                Li[j] = sum / Lj[j];
            }
        }
    }

    for (int32_t i = 0; i < M; ++i) {
        const float inv_diag = (float) (1.0 / S[(size_t) i * M + i]);
        float * Bi = B.data() + (size_t) i * D;
        const double * Li = S.data() + (size_t) i * M;
        for (int32_t k = 0; k < i; ++k) {
            const float lik = (float) Li[k];
            if (std::fabs(lik) > 1e-8f) {
                fmadd_f32(Bi, B.data() + (size_t) k * D, -lik, D, avx2);
            }
        }
        for (int32_t d = 0; d < D; ++d) {
            Bi[d] *= inv_diag;
        }
    }

    for (int32_t i = M - 1; i >= 0; --i) {
        const float inv_diag = (float) (1.0 / S[(size_t) i * M + i]);
        float * Bi = B.data() + (size_t) i * D;
        for (int32_t k = i + 1; k < M; ++k) {
            const float lki = (float) S[(size_t) k * M + i];
            if (std::fabs(lki) > 1e-8f) {
                fmadd_f32(Bi, B.data() + (size_t) k * D, -lki, D, avx2);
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
        llama_kv_qref_recorder * recorder) {
    if (!ctx) {
        return -1;
    }

    ctx->synchronize();

    llama_kv_cache * kv = llama_kv_compact_find_cache(ctx);
    if (!kv) {
        LLAMA_LOG_ERROR("%s: model has no full-attention KV cache\n", __func__);
        return -1;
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
    const bool    has_prot = params.protect_p0 >= 0 && params.protect_p1 > params.protect_p0;

    std::vector<int32_t> mid_indices;
    mid_indices.reserve(N);
    int32_t n_prot_cells = 0;
    for (int32_t k = 0; k < N; ++k) {
        if (k < n_sink || k >= N - n_recent) {
            continue;
        }
        if (has_prot && seq_cells[k].pos >= params.protect_p0 && seq_cells[k].pos < params.protect_p1) {
            n_prot_cells++;
            continue;
        }
        mid_indices.push_back(k);
    }

    const int32_t T = (int32_t) mid_indices.size();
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

    const int32_t max_blk  = std::max<int32_t>(64, params.max_chunk > 0 ? params.max_chunk : 512);
    const int32_t min_dist = std::max<int32_t>(32, n_recent);

    std::vector<uint32_t> cells_keep(M_total);
    for (int32_t i = 0; i < M_total; ++i) {
        cells_keep[i] = seq_cells[mid_indices[i]].cell_idx;
    }

    const auto & hparams   = ctx->get_model().hparams;
    const auto   layer_ids = kv->get_layer_ids();
    const uint64_t kv_size = kv->get_size();
    const bool     v_trans = kv->get_v_trans();

    bool any_k_only = kv->is_compact_k_eq_v();
    for (uint32_t il_u : layer_ids) {
        if (!kv->get_v_storage((int32_t) il_u)) {
            any_k_only = true;
            break;
        }
    }

    int32_t eff_mode = params.mode;
    if (eff_mode == 0 && any_k_only) {
        LLAMA_LOG_WARN("%s: K and V share storage (compact K=V or MLA); falling back from mode=0 to mode=2 (AM-beta)\n", __func__);
        eff_mode = 2;
    }

    if (eff_mode != 1) {
        kv->ensure_kq_bias();
    }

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
        const uint32_t c = seq_cells[mid_indices[j]].cell_idx;
        c_mid_min = std::min(c_mid_min, c);
        c_mid_max = std::max(c_mid_max, c);
    }
    const uint32_t c_mid_span = c_mid_max - c_mid_min + 1;

    struct layer_work {
        int32_t il = 0;
        std::vector<const llama_kv_qref_layer *> qrecs; // owner layer + any layers reusing this KV cache
        ggml_tensor * k_tensor = nullptr;
        ggml_tensor * v_tensor = nullptr;
        bool    k_only = false;
        int32_t n_head = 0, n_head_kv = 0, gqa = 0, d_k = 0, d_v = 0, k_head_elems = 0;
        int64_t n_embd_k_gqa = 0, n_embd_v_gqa = 0;
        size_t k_row_bytes = 0, k_head_bytes = 0, v_row_bytes = 0, v_head_bytes = 0;
        size_t k_base_off = 0, v_base_off = 0;
        std::vector<uint8_t> k_buf; // covers [c_min .. c_max]
        std::vector<uint8_t> v_buf; // covers [c_mid_min .. c_mid_max] (or full stream if v_trans)
        std::vector<std::vector<float>>   beta_out; // [n_head_kv][M_total]
        std::vector<std::vector<int32_t>> sel_out;  // [n_head_kv][M_total]
    };

    const llama_pos pos_mid_first = seq_cells[mid_indices[0]].pos;
    const llama_pos pos_mid_last  = seq_cells[mid_indices[T - 1]].pos;
    const llama_pos seq_pos_max   = seq_cells[N - 1].pos;

    std::vector<layer_work> lworks(layer_ids.size());
    struct head_job {
        size_t  li;
        int32_t h_kv;
    };
    std::vector<head_job> jobs;

    for (size_t li = 0; li < layer_ids.size(); ++li) {
        auto & lw = lworks[li];
        lw.il = (int32_t) layer_ids[li];
        const auto mapped_layers = kv->get_mapped_layers_for_owner(lw.il);
        for (uint32_t mil : mapped_layers) {
            const auto qit = rec_layers.find((int32_t) mil);
            if (qit != rec_layers.end() && (qit->second.hist_count + qit->second.recent_count) > 0) {
                lw.qrecs.push_back(&qit->second);
            }
        }
        if (lw.qrecs.empty()) {
            LLAMA_LOG_ERROR("%s: missing recorded Q_ref for layer %d\n", __func__, lw.il);
            return -5;
        }

        // Fail closed before mutating any KV state if all recorded queries are stale or cannot see the middle
        bool has_usable_q = false;
        for (const auto * qr : lw.qrecs) {
            for (int32_t i = 0; i < qr->recent_count && !has_usable_q; ++i) {
                const int32_t ridx = (qr->recent_pos - qr->recent_count + i + qr->cap_recent * 2) % qr->cap_recent;
                const int32_t qp   = qr->slot_pos[qr->cap_hist + ridx];
                const llama_pos vc = (qp > pos_mid_last) ? pos_mid_last : (qp - min_dist);
                if (qp <= seq_pos_max && vc >= pos_mid_first) {
                    has_usable_q = true;
                }
            }
            for (int32_t i = 0; i < qr->hist_count && !has_usable_q; ++i) {
                const int32_t qp   = qr->slot_pos[i];
                const llama_pos vc = (qp > pos_mid_last) ? pos_mid_last : (qp - min_dist);
                if (qp <= seq_pos_max && vc >= pos_mid_first) {
                    has_usable_q = true;
                }
            }
            if (has_usable_q) {
                break;
            }
        }
        if (!has_usable_q) {
            LLAMA_LOG_ERROR("%s: no valid non-stale Q_ref queries for layer %d (seq_pos_max=%d, mid=[%d,%d])\n",
                    __func__, lw.il, (int) seq_pos_max, (int) pos_mid_first, (int) pos_mid_last);
            return -3;
        }

        lw.k_tensor = kv->get_k_storage(lw.il);
        lw.v_tensor = kv->get_v_storage(lw.il);
        lw.k_only   = (lw.v_tensor == nullptr);
        if (!lw.k_tensor) {
            LLAMA_LOG_ERROR("%s: missing K storage for layer %d\n", __func__, lw.il);
            return -6;
        }

        lw.n_head       = lw.qrecs[0]->n_head;
        lw.n_head_kv    = (int32_t) hparams.n_head_kv(lw.il);
        lw.gqa          = lw.n_head / std::max(1, lw.n_head_kv);
        lw.d_k          = lw.qrecs[0]->d_k;
        lw.d_v          = lw.k_only ? 0 : (int32_t) hparams.n_embd_head_v(lw.il);
        lw.n_embd_k_gqa = lw.k_tensor->ne[0];
        lw.n_embd_v_gqa = lw.k_only ? 0 : lw.v_tensor->ne[0];
        lw.k_head_elems = (int32_t) (lw.n_embd_k_gqa / std::max(1, lw.n_head_kv));
        const int64_t k_blck = ggml_blck_size(lw.k_tensor->type);
        if (lw.d_k <= 0 || lw.d_k > lw.k_head_elems || (lw.k_head_elems % k_blck) != 0 || (lw.d_k % k_blck) != 0) {
            LLAMA_LOG_ERROR("%s: unsupported K head dims/quant alignment for layer %d (q_dk=%d, k_head_elems=%d, blck=%lld)\n",
                    __func__, lw.il, lw.d_k, lw.k_head_elems, (long long) k_blck);
            return -6;
        }
        if (!lw.k_only) {
            const int64_t v_blck = ggml_blck_size(lw.v_tensor->type);
            if ((v_trans && ggml_is_quantized(lw.v_tensor->type)) || (!v_trans && (lw.d_v % v_blck) != 0)) {
                LLAMA_LOG_ERROR("%s: unsupported V layout/quant alignment for layer %d (d_v=%d, v_trans=%d, blck=%lld)\n",
                        __func__, lw.il, lw.d_v, (int) v_trans, (long long) v_blck);
                return -6;
            }
        }

        lw.k_row_bytes  = ggml_row_size(lw.k_tensor->type, lw.n_embd_k_gqa);
        lw.k_head_bytes = ggml_row_size(lw.k_tensor->type, lw.k_head_elems);
        lw.v_row_bytes  = (lw.k_only || v_trans) ? 0 : ggml_row_size(lw.v_tensor->type, lw.n_embd_v_gqa);
        lw.v_head_bytes = (lw.k_only || v_trans) ? 0 : ggml_row_size(lw.v_tensor->type, lw.d_v);

        lw.k_base_off = (size_t) (strm * kv_size + c_min) * lw.k_row_bytes;
        if (!lw.k_only) {
            if (!v_trans) {
                lw.v_base_off = (size_t) (strm * kv_size + c_mid_min) * lw.v_row_bytes;
            } else {
                const size_t v_strm_bytes = ggml_row_size(lw.v_tensor->type, kv_size * lw.n_embd_v_gqa);
                lw.v_base_off = (size_t) strm * v_strm_bytes;
            }
        }
    }

    const bool use_avx2 = kvc_has_avx2_fma();
    const int32_t n_threads_max = std::max<int32_t>(1, ctx->n_threads());
    const bool need_sel_out = (hparams.n_relative > 0 || hparams.f_max_alibi_bias > 0.0f)
        || dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory()) != nullptr
        || dynamic_cast<llama_kv_cache_dsa *>(ctx->get_memory()) != nullptr
        || dynamic_cast<llama_kv_cache_dsa_iswa *>(ctx->get_memory()) != nullptr;

    size_t  total_jobs       = 0;
    double  total_b_sum      = 0.0;
    double  total_b_max      = 0.0;
    int32_t max_workers_used = 1;

    // Process layers in bounded-RAM batches (enough layers to saturate CPU threads, capped at 256 MiB host KV)
    constexpr size_t HOST_KV_BATCH_BUDGET = 256ull << 20;
    size_t batch_l0 = 0;
    while (batch_l0 < lworks.size()) {
        size_t batch_l1    = batch_l0;
        size_t batch_bytes = 0;
        jobs.clear();

        while (batch_l1 < lworks.size()) {
            const auto & lw = lworks[batch_l1];
            const size_t k_bytes = (size_t) c_span * lw.k_row_bytes;
            const size_t v_bytes = lw.k_only ? 0 : (
                !v_trans
                    ? (size_t) c_mid_span * lw.v_row_bytes
                    : ggml_row_size(lw.v_tensor->type, kv_size * lw.n_embd_v_gqa));
            const size_t layer_bytes = k_bytes + v_bytes;
            if (batch_l1 > batch_l0 && ((int32_t) jobs.size() >= n_threads_max || batch_bytes + layer_bytes > HOST_KV_BATCH_BUDGET)) {
                break;
            }
            for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
                jobs.push_back({ batch_l1, h_kv });
            }
            batch_bytes += layer_bytes;
            batch_l1++;
        }

        for (size_t li = batch_l0; li < batch_l1; ++li) {
            auto & lw = lworks[li];
            lw.k_buf.resize((size_t) c_span * lw.k_row_bytes);
            ggml_backend_tensor_get(lw.k_tensor, lw.k_buf.data(), lw.k_base_off, lw.k_buf.size());
            if (!lw.k_only) {
                if (!v_trans) {
                    lw.v_buf.resize((size_t) c_mid_span * lw.v_row_bytes);
                } else {
                    lw.v_buf.resize(ggml_row_size(lw.v_tensor->type, kv_size * lw.n_embd_v_gqa));
                }
                ggml_backend_tensor_get(lw.v_tensor, lw.v_buf.data(), lw.v_base_off, lw.v_buf.size());
            }
            lw.beta_out.assign(lw.n_head_kv, std::vector<float>(M_total, 0.0f));
            if (need_sel_out) {
                lw.sel_out.assign(lw.n_head_kv, std::vector<int32_t>(M_total, 0));
            }
        }

        std::atomic<size_t> next_job{0};
        const int32_t n_workers = std::max<int32_t>(1, std::min<int32_t>((int32_t) jobs.size(), n_threads_max));
        max_workers_used = std::max(max_workers_used, n_workers);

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
            const int32_t d_k  = lw.d_k;
            const int32_t d_v  = lw.d_v;

            // Gather deduplicated Q_ref slots across owner and any reusing layers, prioritizing recent queries
            struct qref_pick {
                const llama_kv_qref_layer * qrec;
                int32_t slot;
                int32_t pos;
            };
            std::vector<qref_pick> qslots;
            const int32_t n_src_layers = (int32_t) lw.qrecs.size();
            const int32_t per_layer_cap = (params.n_qref > 0 && n_src_layers > 0)
                ? std::max<int32_t>(1, (params.n_qref + n_src_layers - 1) / n_src_layers)
                : 0;

            for (const auto * qr : lw.qrecs) {
                if (qr->n_head != lw.n_head || qr->d_k != d_k) {
                    continue;
                }
                std::vector<qref_pick> lpick;
                lpick.reserve(qr->hist_count + qr->recent_count);
                std::unordered_set<int32_t> seen_pos;
                seen_pos.reserve(qr->hist_count + qr->recent_count);

                for (int32_t i = 0; i < qr->recent_count; ++i) {
                    const int32_t ridx = (qr->recent_pos - qr->recent_count + i + qr->cap_recent * 2) % qr->cap_recent;
                    const int32_t sl   = qr->cap_hist + ridx;
                    if (qr->slot_pos[sl] <= seq_pos_max && seen_pos.insert(qr->slot_pos[sl]).second) {
                        lpick.push_back({ qr, sl, qr->slot_pos[sl] });
                    }
                }
                for (int32_t i = 0; i < qr->hist_count; ++i) {
                    if (per_layer_cap > 0 && (int32_t) lpick.size() >= per_layer_cap) {
                        break;
                    }
                    if (qr->slot_pos[i] <= seq_pos_max && seen_pos.insert(qr->slot_pos[i]).second) {
                        lpick.push_back({ qr, i, qr->slot_pos[i] });
                    }
                }
                if (per_layer_cap > 0 && (int32_t) lpick.size() > per_layer_cap) {
                    lpick.resize(per_layer_cap);
                }
                qslots.insert(qslots.end(), lpick.begin(), lpick.end());
            }
            if (params.n_qref > 0 && (int32_t) qslots.size() > params.n_qref) {
                qslots.resize(params.n_qref);
            }
            std::sort(qslots.begin(), qslots.end(), [](const qref_pick & a, const qref_pick & b) {
                return a.pos < b.pos;
            });

            const int32_t n_qtok  = (int32_t) qslots.size();
            const int32_t N_q     = n_qtok * lw.gqa;

            std::vector<float>   Q((size_t) N_q * d_k);
            std::vector<int32_t> Q_pos(N_q, 0);
            std::vector<int32_t> Q_head(N_q, 0);
            std::vector<int32_t> Q_slot(N_q, 0);
            std::vector<const llama_kv_qref_layer *> Q_src(N_q, nullptr);
            for (int32_t qi = 0; qi < n_qtok; ++qi) {
                const auto & pk = qslots[qi];
                const float * q_tok = pk.qrec->data.data() + (size_t) pk.slot * lw.n_head * d_k;
                for (int32_t g = 0; g < lw.gqa; ++g) {
                    const int32_t qidx = qi * lw.gqa + g;
                    const int32_t h_q  = h_kv * lw.gqa + g;
                    std::memcpy(Q.data() + (size_t) qidx * d_k, q_tok + (size_t) h_q * d_k, (size_t) d_k * sizeof(float));
                    Q_pos[qidx]  = pk.pos;
                    Q_head[qidx] = h_q;
                    Q_slot[qidx] = pk.slot;
                    Q_src[qidx]  = pk.qrec;
                }
            }

            // Dequantize all N keys (up to max visible query pos) and optional middle T values
            const int32_t max_qpos = N_q > 0 ? Q_pos[N_q - 1] : 0;
            int32_t N_vis_max = 0;
            while (N_vis_max < N && seq_cells[N_vis_max].pos <= max_qpos) {
                N_vis_max++;
            }

            std::vector<float> K_all((size_t) N_vis_max * d_k);
            std::vector<float> beta_all(N_vis_max, 0.0f);
            for (int32_t k = 0; k < N_vis_max; ++k) {
                const uint32_t c   = seq_cells[k].cell_idx;
                const uint32_t rel = c - c_min;
                dequant_vec(lw.k_tensor->type, lw.k_buf.data() + (size_t) rel * lw.k_row_bytes + (size_t) h_kv * lw.k_head_bytes,
                            K_all.data() + (size_t) k * d_k, d_k);
                if (params.recompact_beta) {
                    beta_all[k] = kv->get_cell_kq_bias(lw.il, strm, c, h_kv);
                }
            }

            std::vector<float> V_mid;
            if (!lw.k_only && eff_mode == 0) {
                V_mid.resize((size_t) T * d_v);
                for (int32_t j = 0; j < T; ++j) {
                    const uint32_t c = seq_cells[mid_indices[j]].cell_idx;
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
            }

            // Step 1: L2-tiled full-context causal attention probabilities stored sparsely (skipped in evict-only)
            constexpr float P_SPARSE_EPS = 1e-7f;
            std::vector<size_t>  p_row_off;
            std::vector<int32_t> p_col;
            std::vector<float>   p_val;
            if (eff_mode != 1) {
                p_row_off.assign((size_t) N_q + 1, 0);
                p_col.reserve((size_t) N_q * 64);
                p_val.reserve((size_t) N_q * 64);
            }
            int32_t next_row_q = 0;
            std::vector<double>  score_max(T, 0.0);
            std::vector<double>  score_sum(T, 0.0);
            std::vector<int32_t> key_vis_cnt(T, 0);

            std::vector<int32_t> active_q;
            std::vector<int32_t> vis_all_arr(N_q, 0);
            std::vector<int32_t> vis_m_arr(N_q, 0);
            active_q.reserve(N_q);

            int32_t cur_vis_all = 0;
            int32_t cur_vis_m   = 0;
            for (int32_t q = 0; q < N_q; ++q) {
                const int32_t qp = Q_pos[q];
                const llama_pos vis_cut = (qp > pos_mid_last) ? pos_mid_last : (qp - min_dist);
                if (vis_cut < pos_mid_first) {
                    continue;
                }
                while (cur_vis_all < N_vis_max && seq_cells[cur_vis_all].pos <= qp) {
                    cur_vis_all++;
                }
                while (cur_vis_m < T && seq_cells[mid_indices[cur_vis_m]].pos <= vis_cut) {
                    cur_vis_m++;
                }
                if (cur_vis_all > 0 && cur_vis_m > 0) {
                    vis_all_arr[q] = cur_vis_all;
                    vis_m_arr[q]   = cur_vis_m;
                    active_q.push_back(q);
                }
            }

            constexpr int32_t Q_STRIP = 32;
            constexpr int32_t K_STRIP = 64;
            const int32_t n_active = (int32_t) active_q.size();
            std::vector<float> logits_tile((size_t) Q_STRIP * std::max(1, N_vis_max));
            std::vector<float> rel_bias_row;
            const uint32_t n_head_log2 = 1u << (uint32_t) std::floor(std::log2((float) std::max(1, lw.n_head)));

            for (int32_t qb0 = 0; qb0 < n_active; qb0 += Q_STRIP) {
                const int32_t n_qb    = std::min(Q_STRIP, n_active - qb0);
                const int32_t vis_max = vis_all_arr[active_q[qb0 + n_qb - 1]];

                // Compute Q_strip x K_strip raw dot products keeping K_strip hot in L2 cache
                for (int32_t k0 = 0; k0 < vis_max; k0 += K_STRIP) {
                    const int32_t k_end = std::min(k0 + K_STRIP, vis_max);
                    int32_t r = 0;
#if KVC_X86_SIMD
                    if (use_avx2) {
                        for (; r + 3 < n_qb; r += 4) {
                            const int32_t q0i = active_q[qb0 + r + 0];
                            const int32_t q1i = active_q[qb0 + r + 1];
                            const int32_t q2i = active_q[qb0 + r + 2];
                            const int32_t q3i = active_q[qb0 + r + 3];
                            const int32_t k_lim = std::min(k_end, vis_all_arr[q3i]);
                            if (k_lim <= k0) {
                                continue;
                            }
                            const float * pq0 = Q.data() + (size_t) q0i * d_k;
                            const float * pq1 = Q.data() + (size_t) q1i * d_k;
                            const float * pq2 = Q.data() + (size_t) q2i * d_k;
                            const float * pq3 = Q.data() + (size_t) q3i * d_k;
                            float * o0 = logits_tile.data() + (size_t) (r + 0) * vis_max;
                            float * o1 = logits_tile.data() + (size_t) (r + 1) * vis_max;
                            float * o2 = logits_tile.data() + (size_t) (r + 2) * vis_max;
                            float * o3 = logits_tile.data() + (size_t) (r + 3) * vis_max;
                            int32_t k = k0;
                            for (; k + 2 < k_lim; k += 3) {
                                dot_4x3_f32_avx2(pq0, pq1, pq2, pq3,
                                        K_all.data() + (size_t) (k + 0) * d_k,
                                        K_all.data() + (size_t) (k + 1) * d_k,
                                        K_all.data() + (size_t) (k + 2) * d_k,
                                        d_k, o0 + k, o1 + k, o2 + k, o3 + k);
                            }
                            for (; k < k_lim; ++k) {
                                dot_4x1_f32_avx2(pq0, pq1, pq2, pq3,
                                        K_all.data() + (size_t) k * d_k,
                                        d_k, o0[k], o1[k], o2[k], o3[k]);
                            }
                        }
                    }
#endif
                    for (; r < n_qb; ++r) {
                        const int32_t qi    = active_q[qb0 + r];
                        const int32_t k_lim = std::min(k_end, vis_all_arr[qi]);
                        const float * qq    = Q.data() + (size_t) qi * d_k;
                        float * out_row     = logits_tile.data() + (size_t) r * vis_max;
                        for (int32_t k = k0; k < k_lim; ++k) {
                            out_row[k] = dot_f32_dispatch(qq, K_all.data() + (size_t) k * d_k, d_k, use_avx2);
                        }
                    }
                }

                // Finalize logits, single-pass fast exp softmax, and P_mid extraction
                for (int32_t r = 0; r < n_qb; ++r) {
                    const int32_t q       = active_q[qb0 + r];
                    const int32_t vis_all = vis_all_arr[q];
                    const int32_t vis_m   = vis_m_arr[q];
                    const int32_t qp      = Q_pos[q];
                    const auto &  qsrc    = *Q_src[q];
                    const float   scale   = qsrc.kq_scale > 0.0f ? qsrc.kq_scale : (1.0f / std::sqrt((float) d_k));
                    const float   softcap = qsrc.logit_softcap;
                    const float   alibi   = qsrc.max_bias;
                    const bool    has_sinks = !qsrc.sinks.empty();
                    const int32_t rel_ext   = (qsrc.bias_extent > 0 && !qsrc.rel_bias_f16.empty()) ? qsrc.bias_extent : 0;
                    float * row           = logits_tile.data() + (size_t) r * vis_max;

                    float alibi_slope = 0.0f;
                    if (alibi > 0.0f) {
                        const uint32_t h = (uint32_t) Q_head[q];
                        const float m0 = std::pow(2.0f, -alibi / (float) n_head_log2);
                        const float m1 = std::pow(2.0f, -(alibi * 0.5f) / (float) n_head_log2);
                        alibi_slope = h < n_head_log2
                            ? std::pow(m0, (float) (h + 1))
                            : std::pow(m1, (float) (2 * (h - n_head_log2) + 1));
                    }

                    if (rel_ext > 0) {
                        const size_t stride = (size_t) rel_ext + 1;
                        if (rel_bias_row.size() < stride) {
                            rel_bias_row.resize(stride);
                        }
                        const size_t off = ((size_t) Q_slot[q] * lw.n_head + (size_t) Q_head[q]) * stride;
                        ggml_fp16_to_fp32_row((const ggml_fp16_t *) (qsrc.rel_bias_f16.data() + off),
                                rel_bias_row.data(), (int64_t) stride);
                    }

                    float ml = -1e30f;
                    for (int32_t k = 0; k < vis_all; ++k) {
                        float logit;
                        if (qsrc.attn_out_scale > 0.0f && softcap > 0.0f) {
                            logit = softcap * std::tanh((row[k] * qsrc.attn_out_scale) / softcap) * scale;
                        } else if (softcap > 0.0f && !qsrc.is_fa) {
                            logit = softcap * std::tanh(row[k] / softcap) * scale;
                        } else {
                            logit = row[k] * scale;
                            if (softcap > 0.0f) {
                                logit = softcap * std::tanh(logit / softcap);
                            }
                        }
                        if (alibi_slope > 0.0f) {
                            logit += alibi_slope * (float) (seq_cells[k].pos - qp);
                        }
                        logit += beta_all[k];
                        if (rel_ext > 0) {
                            const int64_t dist = (int64_t) qp - (int64_t) seq_cells[k].pos;
                            const int32_t bidx = (dist >= 0 && dist < rel_ext) ? (int32_t) dist : rel_ext;
                            logit += rel_bias_row[(size_t) bidx];
                        }
                        row[k] = logit;
                        if (logit > ml) {
                            ml = logit;
                        }
                    }

                    float sink_logit = 0.0f;
                    if (has_sinks) {
                        sink_logit = qsrc.sinks[(size_t) Q_head[q]];
                        if (sink_logit > ml) {
                            ml = sink_logit;
                        }
                    }

                    double z_tot = exp_sub_max_sum(row, vis_all, ml, use_avx2);
                    if (has_sinks) {
                        z_tot += std::exp((double) sink_logit - (double) ml);
                    }
                    const double inv_z = 1.0 / std::max(z_tot, 1e-30);

                    if (eff_mode != 1) {
                        while (next_row_q <= q) {
                            p_row_off[(size_t) next_row_q++] = p_col.size();
                        }
                    }
                    for (int32_t j = 0; j < vis_m; ++j) {
                        const double p = (double) row[mid_indices[j]] * inv_z;
                        if (eff_mode != 1 && p > (double) P_SPARSE_EPS) {
                            p_col.push_back(j);
                            p_val.push_back((float) p);
                        }
                        if (p > score_max[j]) {
                            score_max[j] = p;
                        }
                        score_sum[j] += p;
                        key_vis_cnt[j]++;
                    }
                }
            }
            if (eff_mode != 1) {
                while (next_row_q <= N_q) {
                    p_row_off[(size_t) next_row_q++] = p_col.size();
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
            if (need_sel_out) {
                lw.sel_out[h_kv] = sel;
            }

            std::vector<float> V_new;
            if (!lw.k_only && eff_mode == 0) {
                V_new.resize((size_t) M_total * d_v);
            }
            std::vector<float> beta_new(M_total, 0.0f);
            auto get_old_beta = [&](int32_t kj) -> float {
                if (!params.recompact_beta) {
                    return 0.0f;
                }
                if (kj < N_vis_max) {
                    return beta_all[kj];
                }
                return kv->get_cell_kq_bias(lw.il, strm, seq_cells[kj].cell_idx, h_kv);
            };
            for (int32_t i = 0; i < M_total; ++i) {
                const int32_t sj = sel[i];
                const int32_t kj = mid_indices[sj];
                if (!lw.k_only && eff_mode == 0) {
                    std::memcpy(V_new.data() + (size_t) i * d_v, V_mid.data() + (size_t) sj * d_v, (size_t) d_v * sizeof(float));
                }
                beta_new[i] = (eff_mode != 1) ? get_old_beta(kj) : 0.0f;
            }

            // Steps 3 & 4: Solve in blocks of <= max_blk selected keys with exact partition of [0, T)
            if (eff_mode == 0 || eff_mode == 2) {
                const int32_t n_blk = (M_total + max_blk - 1) / max_blk;

                std::vector<size_t> q_cur((size_t) N_q);
                for (int32_t q = 0; q < N_q; ++q) {
                    q_cur[(size_t) q] = p_row_off[(size_t) q];
                }
                std::vector<size_t> blk_beg((size_t) N_q, 0);
                std::vector<size_t> blk_end((size_t) N_q, 0);

                std::vector<int32_t> nz_idx;
                std::vector<double>  nz_val;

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
                    nz_idx.reserve(M_b);
                    nz_val.reserve(M_b);
                    int32_t n_q_blk = 0;

                    for (int32_t q = 0; q < N_q; ++q) {
                        const size_t row_end = p_row_off[(size_t) q + 1];
                        size_t c0 = q_cur[(size_t) q];
                        while (c0 < row_end && p_col[c0] < t0) {
                            c0++;
                        }
                        size_t c1 = c0;
                        double ab = 0.0;
                        while (c1 < row_end && p_col[c1] < t1) {
                            ab += (double) p_val[c1];
                            c1++;
                        }
                        blk_beg[(size_t) q] = c0;
                        blk_end[(size_t) q] = c1;
                        q_cur[(size_t) q]   = c1;

                        if (ab <= 1e-12) {
                            continue;
                        }
                        alpha_b[q] = ab;
                        n_q_blk++;

                        double * arow = A.data() + (size_t) q * M_b;
                        nz_idx.clear();
                        nz_val.clear();
                        // Two-pointer merge of sorted sparse row [c0, c1) against sorted sel[m0..m1)
                        size_t  cp_idx = c0;
                        int32_t si_idx = 0;
                        while (cp_idx < c1 && si_idx < M_b) {
                            const int32_t col = p_col[cp_idx];
                            const int32_t sj  = sel[m0 + si_idx];
                            if (col < sj) {
                                cp_idx++;
                            } else if (col > sj) {
                                si_idx++;
                            } else {
                                const double aqi = (double) p_val[cp_idx];
                                arow[si_idx] = aqi;
                                if (aqi > 1e-6) {
                                    nz_idx.push_back(si_idx);
                                    nz_val.push_back(aqi);
                                }
                                cp_idx++;
                                si_idx++;
                            }
                        }
                        // Sparse active-index outer product exploits softmax sparsity
                        const int32_t nnz = (int32_t) nz_idx.size();
                        for (int32_t a = 0; a < nnz; ++a) {
                            const int32_t i  = nz_idx[a];
                            const double vi  = nz_val[a];
                            b[i] += vi * ab;
                            double * Gi = G.data() + (size_t) i * M_b;
                            for (int32_t bb = a; bb < nnz; ++bb) {
                                Gi[nz_idx[bb]] += vi * nz_val[bb];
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
                    solve_nnls_cd(G, b, M_b, 1e-2, w_max, w, use_avx2);

                    std::vector<double> w_eff(M_b, 1.0);
                    for (int32_t i = 0; i < M_b; ++i) {
                        const int32_t kj   = mid_indices[sel[m0 + i]];
                        const float b_old  = get_old_beta(kj);
                        const double b_tot = std::clamp((double) b_old + std::log(w[i]), -6.0, 6.0);
                        beta_new[m0 + i]   = (float) b_tot;
                        w_eff[i]           = std::exp(b_tot - (double) b_old);
                    }

                    // Step 4: Weighted Ridge LS for V' (sparse S accumulation + F32 AVX2 RHS + F64 Cholesky)
                    if (eff_mode == 0 && !lw.k_only) {
                        std::vector<double> S((size_t) M_b * M_b, 0.0);
                        std::vector<float>  RHS_f32((size_t) M_b * d_v, 0.0f);
                        std::vector<float>  rrow(d_v, 0.0f);

                        for (int32_t q = 0; q < N_q; ++q) {
                            const double ab = alpha_b[q];
                            if (ab <= 1e-12) {
                                continue;
                            }
                            const double * arow = A.data() + (size_t) q * M_b;
                            double ahat = 0.0;
                            nz_idx.clear();
                            nz_val.clear();
                            for (int32_t i = 0; i < M_b; ++i) {
                                const double v = arow[i] * w_eff[i];
                                if (v > 1e-12) {
                                    ahat += v;
                                    nz_idx.push_back(i);
                                    nz_val.push_back(v);
                                }
                            }
                            if (ahat <= 1e-15 || ahat < 1e-3 * ab) {
                                continue;
                            }

                            std::fill(rrow.begin(), rrow.end(), 0.0f);
                            double p_kept = 0.0;
                            for (size_t c = blk_beg[(size_t) q]; c < blk_end[(size_t) q]; ++c) {
                                const float p = p_val[c];
                                if (p <= 1e-6f) {
                                    continue;
                                }
                                p_kept += (double) p;
                                fmadd_f32(rrow.data(), V_mid.data() + (size_t) p_col[c] * d_v, p, d_v, use_avx2);
                            }
                            if (p_kept <= 1e-12) {
                                continue;
                            }

                            const double sc = p_kept / ahat;
                            int32_t nnz = 0;
                            for (size_t a = 0; a < nz_idx.size(); ++a) {
                                const double cv = nz_val[a] * sc;
                                if (cv > 1e-6) {
                                    nz_idx[nnz] = nz_idx[a];
                                    nz_val[nnz] = cv;
                                    nnz++;
                                }
                            }
                            if (nnz == 0) {
                                continue;
                            }

                            for (int32_t a = 0; a < nnz; ++a) {
                                const int32_t i  = nz_idx[a];
                                const double cqi = nz_val[a];
                                fmadd_f32(rrow.data(), V_new.data() + (size_t) (m0 + i) * d_v, (float) (-cqi), d_v, use_avx2);
                                double * Si = S.data() + (size_t) i * M_b;
                                for (int32_t bb = a; bb < nnz; ++bb) {
                                    Si[nz_idx[bb]] += cqi * nz_val[bb];
                                }
                            }
                            for (int32_t a = 0; a < nnz; ++a) {
                                fmadd_f32(RHS_f32.data() + (size_t) nz_idx[a] * d_v, rrow.data(), (float) nz_val[a], d_v, use_avx2);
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

                        if (solve_cholesky_multi_f32(S, RHS_f32, M_b, d_v, use_avx2)) {
                            for (int32_t i = 0; i < M_b; ++i) {
                                float * vd = V_new.data() + (size_t) (m0 + i) * d_v;
                                const float * dv = RHS_f32.data() + (size_t) i * d_v;
                                fmadd_f32(vd, dv, 1.0f, d_v, use_avx2);
                            }
                        }
                    }
                }
            }

            // Gather surviving raw K bytes first so aliasing cells_keep never overwrites an unread source.
            // Raw copy avoids re-quantization loss and moves K+V together for compact K=V and MLA caches.
            std::vector<uint8_t> k_sel_raw((size_t) M_total * lw.k_head_bytes);
            for (int32_t i = 0; i < M_total; ++i) {
                const uint32_t src_cell = seq_cells[mid_indices[sel[i]]].cell_idx;
                const uint32_t rel_src  = src_cell - c_min;
                std::memcpy(k_sel_raw.data() + (size_t) i * lw.k_head_bytes,
                            lw.k_buf.data() + (size_t) rel_src * lw.k_row_bytes + (size_t) h_kv * lw.k_head_bytes,
                            lw.k_head_bytes);
            }

            std::vector<uint8_t> v_sel_raw;
            if (!lw.k_only && eff_mode != 0) {
                if (!v_trans) {
                    v_sel_raw.resize((size_t) M_total * lw.v_head_bytes);
                    for (int32_t i = 0; i < M_total; ++i) {
                        const uint32_t src_cell = seq_cells[mid_indices[sel[i]]].cell_idx;
                        const uint32_t rel_src  = src_cell - c_mid_min;
                        std::memcpy(v_sel_raw.data() + (size_t) i * lw.v_head_bytes,
                                    lw.v_buf.data() + (size_t) rel_src * lw.v_row_bytes + (size_t) h_kv * lw.v_head_bytes,
                                    lw.v_head_bytes);
                    }
                } else {
                    const size_t elem_sz = ggml_type_size(lw.v_tensor->type);
                    v_sel_raw.resize((size_t) M_total * d_v * elem_sz);
                    for (int32_t i = 0; i < M_total; ++i) {
                        const uint32_t src_cell = seq_cells[mid_indices[sel[i]]].cell_idx;
                        for (int32_t d = 0; d < d_v; ++d) {
                            const size_t pos_el = (size_t) (h_kv * d_v + d) * kv_size + src_cell;
                            std::memcpy(v_sel_raw.data() + ((size_t) i * d_v + d) * elem_sz,
                                        lw.v_buf.data() + pos_el * elem_sz,
                                        elem_sz);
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
                std::memcpy(lw.k_buf.data() + (size_t) rel_k * lw.k_row_bytes + (size_t) h_kv * lw.k_head_bytes,
                            k_sel_raw.data() + (size_t) i * lw.k_head_bytes,
                            lw.k_head_bytes);
                if (!lw.k_only) {
                    if (!v_trans) {
                        const uint32_t rel_v = dst_cell - c_mid_min;
                        if (eff_mode == 0) {
                            quant_vec(lw.v_tensor->type, V_new.data() + (size_t) i * d_v,
                                      lw.v_buf.data() + (size_t) rel_v * lw.v_row_bytes + (size_t) h_kv * lw.v_head_bytes, d_v);
                        } else {
                            std::memcpy(lw.v_buf.data() + (size_t) rel_v * lw.v_row_bytes + (size_t) h_kv * lw.v_head_bytes,
                                        v_sel_raw.data() + (size_t) i * lw.v_head_bytes,
                                        lw.v_head_bytes);
                        }
                    } else {
                        const size_t elem_sz = ggml_type_size(lw.v_tensor->type);
                        for (int32_t d = 0; d < d_v; ++d) {
                            const size_t pos_el = (size_t) (h_kv * d_v + d) * kv_size + dst_cell;
                            if (eff_mode == 0) {
                                quant_vec(lw.v_tensor->type, &V_new[(size_t) i * d_v + d], lw.v_buf.data() + pos_el * elem_sz, 1);
                            } else {
                                std::memcpy(lw.v_buf.data() + pos_el * elem_sz,
                                            v_sel_raw.data() + ((size_t) i * d_v + d) * elem_sz,
                                            elem_sz);
                            }
                        }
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

        for (size_t ji = 0; ji < jobs.size(); ++ji) {
            total_b_sum += job_beta_abs_sum[ji];
            total_b_max  = std::max(total_b_max, job_beta_abs_max[ji]);
        }
        total_jobs += jobs.size();

        // Upload updated K (middle span only), V, and cell biases back to device, then release host buffers
        for (size_t li = batch_l0; li < batch_l1; ++li) {
            auto & lw = lworks[li];
            const size_t k_mid_off   = (size_t) (c_mid_min - c_min) * lw.k_row_bytes;
            const size_t k_mid_bytes = (size_t) c_mid_span * lw.k_row_bytes;
            ggml_backend_tensor_set(lw.k_tensor, lw.k_buf.data() + k_mid_off, lw.k_base_off + k_mid_off, k_mid_bytes);
            if (!lw.k_only) {
                ggml_backend_tensor_set(lw.v_tensor, lw.v_buf.data(), lw.v_base_off, lw.v_buf.size());
            }
            if (eff_mode != 1) {
                for (int32_t i = 0; i < M_total; ++i) {
                    const uint32_t dst_cell = cells_keep[i];
                    for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
                        kv->set_cell_kq_bias(lw.il, strm, dst_cell, h_kv, lw.beta_out[h_kv][i]);
                    }
                }
            }
            std::vector<uint8_t>().swap(lw.k_buf);
            std::vector<uint8_t>().swap(lw.v_buf);
            std::vector<std::vector<float>>().swap(lw.beta_out);
        }

        batch_l0 = batch_l1;
    }
    if (eff_mode == 1 && kv->has_any_kq_bias()) {
        for (int32_t i = 0; i < M_total; ++i) {
            kv->zero_cell_kq_bias(strm, cells_keep[i]);
        }
    }

    // Compacted middle cells hold per-head mixtures of surviving entries, so clear stale
    // cell-level mm flags and ext (2D M-RoPE coords / token IDs) while keeping sink/recent intact.
    const bool has_mm = cells.seq_has_mm(seq_id);
    for (int32_t i = 0; i < M_total; ++i) {
        if (has_mm) {
            cells.mm_set(cells_keep[i], 0);
        }
        cells.ext_set(cells_keep[i], llama_kv_cell_ext{});
    }

    // On relative-position (NoPE) and ALiBi models, update each compacted cell's pos to the
    // median surviving source position so distance-based masks remain representative.
    if ((hparams.n_relative > 0 || hparams.f_max_alibi_bias > 0.0f) && total_jobs > 0) {
        std::vector<llama_pos> pos_samples;
        pos_samples.reserve(total_jobs);
        for (int32_t i = 0; i < M_total; ++i) {
            pos_samples.clear();
            for (const auto & lw : lworks) {
                for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
                    pos_samples.push_back(seq_cells[mid_indices[lw.sel_out[h_kv][i]]].pos);
                }
            }
            const size_t mid_k = pos_samples.size() / 2;
            std::nth_element(pos_samples.begin(), pos_samples.begin() + mid_k, pos_samples.end());
            cells.pos_replace(cells_keep[i], pos_samples[mid_k]);
        }
    }

    int32_t n_freed = 0;
    uint32_t new_head = cells.size();
    for (int32_t j = M_total; j < T; ++j) {
        const uint32_t c = seq_cells[mid_indices[j]].cell_idx;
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

    // Sync side indexer caches (hybrid-idx QSA, DSA lightning indexer, MSA indexer) cell-for-cell with main KV cache
    auto sync_side_idx_cache = [&](llama_kv_cache * kv_idx, bool has_kpool, bool update_keys) {
        if (!kv_idx) {
            return;
        }
        if (update_keys) {
            const uint64_t idx_kv_size = kv_idx->get_size();
            const uint32_t idx_strm    = kv_idx->get_stream(seq_id);
            const uint32_t idx_dim     = hparams.indexer_head_size;

            std::unordered_map<int32_t, size_t> il_to_lw;
            for (size_t li = 0; li < lworks.size(); ++li) {
                il_to_lw[lworks[li].il] = li;
            }

            for (uint32_t il_u : kv_idx->get_layer_ids()) {
                const int32_t il = (int32_t) il_u;
                const auto it = il_to_lw.find(il);
                ggml_tensor * idx_k = kv_idx->get_k_storage(il);
                if (it == il_to_lw.end() || !idx_k) {
                    continue;
                }
                const auto & lw = lworks[it->second];
                const int64_t idx_ne0   = idx_k->ne[0];
                const int64_t n_raw     = (has_kpool && idx_ne0 > (int64_t) idx_dim) ? (idx_ne0 - (int64_t) idx_dim) : idx_ne0;
                const size_t  idx_row_b = ggml_row_size(idx_k->type, idx_ne0);
                const size_t  idx_base  = (size_t) (idx_strm * idx_kv_size + c_mid_min) * idx_row_b;

                std::vector<uint8_t> idx_buf((size_t) c_mid_span * idx_row_b);
                ggml_backend_tensor_get(idx_k, idx_buf.data(), idx_base, idx_buf.size());

                if (n_raw == idx_ne0) {
                    // Copy the single median-position surviving indexer row directly to preserve post-RoPE phase
                    std::vector<uint8_t> sel_rows((size_t) M_total * idx_row_b);
                    std::vector<int32_t> cand;
                    cand.reserve((size_t) lw.n_head_kv);
                    for (int32_t i = 0; i < M_total; ++i) {
                        int32_t sj = lw.sel_out[0][i];
                        if (lw.n_head_kv > 1) {
                            cand.clear();
                            for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
                                cand.push_back(lw.sel_out[h_kv][i]);
                            }
                            const size_t mid_k = cand.size() / 2;
                            std::nth_element(cand.begin(), cand.begin() + mid_k, cand.end());
                            sj = cand[mid_k];
                        }
                        const uint32_t rel = seq_cells[mid_indices[sj]].cell_idx - c_mid_min;
                        std::memcpy(sel_rows.data() + (size_t) i * idx_row_b,
                                    idx_buf.data() + (size_t) rel * idx_row_b,
                                    idx_row_b);
                    }
                    for (int32_t i = 0; i < M_total; ++i) {
                        const uint32_t rel = cells_keep[i] - c_mid_min;
                        std::memcpy(idx_buf.data() + (size_t) rel * idx_row_b,
                                    sel_rows.data() + (size_t) i * idx_row_b,
                                    idx_row_b);
                    }
                } else {
                    std::vector<float> idx_all((size_t) T * idx_ne0);
                    for (int32_t j = 0; j < T; ++j) {
                        const uint32_t rel = seq_cells[mid_indices[j]].cell_idx - c_mid_min;
                        dequant_vec(idx_k->type, idx_buf.data() + (size_t) rel * idx_row_b, idx_all.data() + (size_t) j * idx_ne0, idx_ne0);
                    }

                    std::vector<float> row_out((size_t) idx_ne0, 0.0f);
                    std::vector<int32_t> cand;
                    cand.reserve((size_t) lw.n_head_kv);
                    for (int32_t i = 0; i < M_total; ++i) {
                        std::fill(row_out.begin(), row_out.end(), 0.0f);
                        cand.clear();
                        for (int32_t h_kv = 0; h_kv < lw.n_head_kv; ++h_kv) {
                            cand.push_back(lw.sel_out[h_kv][i]);
                        }
                        const size_t mid_k = cand.size() / 2;
                        std::nth_element(cand.begin(), cand.begin() + mid_k, cand.end());
                        const float * src_r = idx_all.data() + (size_t) cand[mid_k] * idx_ne0;
                        std::memcpy(row_out.data(), src_r, (size_t) n_raw * sizeof(float));
                        const uint32_t rel = cells_keep[i] - c_mid_min;
                        quant_vec(idx_k->type, row_out.data(), idx_buf.data() + (size_t) rel * idx_row_b, idx_ne0);
                    }
                }
                ggml_backend_tensor_set(idx_k, idx_buf.data(), idx_base, idx_buf.size());
            }
        }

        auto & idx_cells = kv_idx->get_cells_mut(seq_id);
        if (idx_cells.seq_has_mm(seq_id)) {
            for (int32_t i = 0; i < M_total; ++i) {
                idx_cells.mm_set(cells_keep[i], 0);
            }
        }
        for (int32_t j = M_total; j < T; ++j) {
            idx_cells.rm(seq_cells[mid_indices[j]].cell_idx);
        }
        auto & idx_head = kv_idx->get_head_mut(seq_id);
        if (new_head < idx_head) {
            idx_head = new_head;
        }
    };

    if (auto * hyb_idx = dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory())) {
        sync_side_idx_cache(hyb_idx->get_mem_idx(), hyb_idx->get_kpool() > 0, true);
        hyb_idx->mem_idx_mark_stale(seq_id);
    } else if (auto * dsa = dynamic_cast<llama_kv_cache_dsa *>(ctx->get_memory())) {
        sync_side_idx_cache(dsa->get_lid(), false, true);
    } else if (auto * dsa_iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(ctx->get_memory())) {
        if (auto * dsa_inner = dsa_iswa->get_dsa()) {
            sync_side_idx_cache(dsa_inner->get_lid(), false, true);
        }
    } else if (auto * msa = dynamic_cast<llama_kv_cache_msa *>(ctx->get_memory())) {
        sync_side_idx_cache(msa->get_idx(), false, false);
    }

    if (kv->has_any_kq_bias()) {
        kv->sync_kq_bias_to_device();
    }

    // Prune pre-compaction queries so subsequent re-compactions never compute non-causal dot products
    // against surviving keys that were repacked into earlier cell positions.
    recorder->prune_seq_le(seq_id, pos_mid_last);

    ctx->invalidate_graph_reuse();

    const double mean_abs_b = total_jobs == 0 ? 0.0 : total_b_sum / (double) (total_jobs * (size_t) M_total);

    const double elapsed_ms = (ggml_time_us() - t0_us) / 1000.0;
    LLAMA_LOG_INFO("%s: seq %d mode=%d compacted middle %d -> %d (total %d -> %d, freed %d, prot %d%s) across %zu layers (%d threads) in %.1f ms (mean|beta|=%.3f max|beta|=%.3f)\n",
            __func__, seq_id, eff_mode, T, M_total, N, N - n_freed, n_freed, n_prot_cells,
            any_k_only ? ", k_only" : "", layer_ids.size(), max_workers_used, elapsed_ms, mean_abs_b, total_b_max);

    return n_freed;
}
