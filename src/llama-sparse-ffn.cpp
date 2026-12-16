#include "llama-sparse-ffn.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <math.h>
#include <string>
#include <thread>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64))
#include <immintrin.h>
#include <intrin.h>
#define SPARSE_FFN_X86_SIMD 1
#define SPARSE_FFN_NOINLINE __declspec(noinline)
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define SPARSE_FFN_X86_SIMD 1
#define SPARSE_FFN_NOINLINE
#else
#define SPARSE_FFN_X86_SIMD 0
#define SPARSE_FFN_NOINLINE
#endif

namespace {

#pragma pack(push, 1)
struct sffn_block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct sffn_block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};

struct sffn_block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};

struct sffn_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
#pragma pack(pop)

static_assert(sizeof(sffn_block_q4_K) == 144, "unexpected block_q4_K size");
static_assert(sizeof(sffn_block_q8_K) == 292, "unexpected block_q8_K size");
static_assert(sizeof(sffn_block_q4_0) == 18,  "unexpected block_q4_0 size");
static_assert(sizeof(sffn_block_q8_0) == 34,  "unexpected block_q8_0 size");

static constexpr int MAG_BINS = 512;

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static bool cpu_has_avx2_fma_f16c() {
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
        const bool has_f16c    = (info1[2] & (1 << 29)) != 0;
        if (!has_fma || !has_osxsave || !has_f16c) {
            return false;
        }
        if ((_xgetbv(0) & 0x6) != 0x6) {
            return false;
        }
        int info7[4] = {0, 0, 0, 0};
        __cpuidex(info7, 7, 0);
        return (info7[1] & (1 << 5)) != 0;
    }();
    return supported;
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    return true;
#else
    return false;
#endif
}

#if SPARSE_FFN_X86_SIMD
static inline float fp16_to_fp32_f16c(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
#endif

static inline float act_scalar(float x, int32_t act_op) {
    if (act_op == 0) {
        const float c = 0.7978845608028654f;
        return 0.5f * x * (1.0f + tanhf(c * x * (1.0f + 0.044715f * x * x)));
    }
    if (act_op == 1) {
        return x / (1.0f + expf(-x));
    }
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// Monotonic log-magnitude bucket in [0, 511] (16 bins per power of 2, ~9% energy width)
static inline int mag_bucket(float a) {
    uint32_t u = 0;
    const float fa = fabsf(a);
    std::memcpy(&u, &fa, sizeof(u));
    const int b = (int) (u >> 19) - 1792;
    return b < 0 ? 0 : (b >= MAG_BINS ? MAG_BINS - 1 : b);
}

static int select_energy_min_bucket(
        const float * gate,
        const float * neuron_scale,
        int32_t n_ff,
        int32_t act_op,
        float keep_energy,
        float * act_out,
        float * score_out) {
    if (keep_energy >= 1.0f) {
        for (int32_t j = 0; j < n_ff; ++j) {
            act_out[j] = act_scalar(gate[j], act_op);
        }
        return -1;
    }

    double bin_mass[MAG_BINS] = {};
    double tot_mass = 0.0;

    for (int32_t j = 0; j < n_ff; ++j) {
        const float a = act_scalar(gate[j], act_op);
        act_out[j] = a;
        const float sc = fabsf(a) * neuron_scale[j];
        score_out[j] = sc;
        tot_mass += (double) sc;
        bin_mass[mag_bucket(sc)] += (double) sc;
    }

    if (tot_mass <= 0.0) {
        return MAG_BINS;
    }

    const double target = (double) keep_energy * tot_mass;
    double acc = 0.0;
    for (int b = MAG_BINS - 1; b >= 0; --b) {
        acc += bin_mass[b];
        if (acc >= target) {
            return b;
        }
    }
    return 0;
}

static void quantize_row_q4_0_fast(const float * x, sffn_block_q4_0 * dst, int32_t k, bool f16c) {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float * xp = x + i * 32;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float av = fabsf(xp[l]);
            if (av > amax) {
                amax = av;
                maxv = xp[l];
            }
        }
        const float d  = maxv / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        (void) f16c;
        dst[i].d = ggml_fp32_to_fp16(d);
        for (int l = 0; l < 16; ++l) {
            int q0 = (int) (xp[l]      * id + 8.5f);
            int q1 = (int) (xp[l + 16] * id + 8.5f);
            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            dst[i].qs[l] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

static void quantize_row_q8_0_fast(const float * x, sffn_block_q8_0 * dst, int32_t k, bool f16c) {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float * xp = x + i * 32;
        float amax = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float av = fabsf(xp[l]);
            if (av > amax) amax = av;
        }
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        (void) f16c;
        dst[i].d = ggml_fp32_to_fp16(d);
        for (int l = 0; l < 32; ++l) {
            const int q = (int) lroundf(xp[l] * id);
            dst[i].qs[l] = (int8_t) (q < -127 ? -127 : (q > 127 ? 127 : q));
        }
    }
}

static void quantize_row_q8_K_fast(const float * x, sffn_block_q8_K * y, int32_t k) {
    const int nb = k / 256;
    for (int i = 0; i < nb; ++i) {
        const float * xp = x + i * 256;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = fabsf(xp[j]);
            if (ax > amax) {
                amax = ax;
                maxv = xp[j];
            }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, sizeof(y[i].qs));
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / maxv;
        y[i].d = 1.0f / iscale;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) {
                const int idx = g * 16 + l;
                int v = (int) lrintf(iscale * xp[idx]);
                v = v < -127 ? -127 : (v > 127 ? 127 : v);
                y[i].qs[idx] = (int8_t) v;
                sum += v;
            }
            y[i].bsums[g] = (int16_t) sum;
        }
    }
}

static float dot_q4_K_f32_scalar(const sffn_block_q4_K * blocks, const float * x, int32_t n_embd) {
    const int nb = n_embd / 256;
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const sffn_block_q4_K & blk = blocks[i];
        const float d    = ggml_fp16_to_fp32(blk.d);
        const float dmin = ggml_fp16_to_fp32(blk.dmin);
        const uint8_t * q = blk.qs;
        const float * xp  = x + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk.scales, sc1, m1);
            get_scale_min_k4(is + 1, blk.scales, sc2, m2);
            const float d1  = d * sc1;
            const float mn1 = dmin * m1;
            const float d2  = d * sc2;
            const float mn2 = dmin * m2;
            float s1 = 0.0f, x1 = 0.0f;
            float s2 = 0.0f, x2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                s1 += (float) (q[l] & 0xF) * xp[l];
                x1 += xp[l];
                s2 += (float) (q[l] >> 4)  * xp[32 + l];
                x2 += xp[32 + l];
            }
            sum += d1 * s1 - mn1 * x1 + d2 * s2 - mn2 * x2;
            q  += 32;
            xp += 64;
            is += 2;
        }
    }
    return sum;
}

static void dequant_q4_0_scalar(const sffn_block_q4_0 * blocks, float * dst, int32_t n_embd) {
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = ggml_fp16_to_fp32(blocks[i].d);
        const uint8_t * q = blocks[i].qs;
        float * yp = dst + i * 32;
        for (int l = 0; l < 16; ++l) {
            yp[l]      = d * (float) ((int) (q[l] & 0xF) - 8);
            yp[l + 16] = d * (float) ((int) (q[l] >> 4)  - 8);
        }
    }
}

static void dequant_q8_0_scalar(const sffn_block_q8_0 * blocks, float * dst, int32_t n_embd) {
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = ggml_fp16_to_fp32(blocks[i].d);
        const int8_t * q = blocks[i].qs;
        float * yp = dst + i * 32;
        for (int l = 0; l < 32; ++l) {
            yp[l] = d * (float) q[l];
        }
    }
}

static void axpy_q4_0_scalar(float * y, const sffn_block_q4_0 * blocks, int32_t n_embd, float alpha) {
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = alpha * ggml_fp16_to_fp32(blocks[i].d);
        const uint8_t * q = blocks[i].qs;
        float * yp = y + i * 32;
        for (int l = 0; l < 16; ++l) {
            yp[l]      += d * (float) ((int) (q[l] & 0xF) - 8);
            yp[l + 16] += d * (float) ((int) (q[l] >> 4)  - 8);
        }
    }
}

static void axpy_q8_0_scalar(float * y, const sffn_block_q8_0 * blocks, int32_t n_embd, float alpha) {
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = alpha * ggml_fp16_to_fp32(blocks[i].d);
        const int8_t * q = blocks[i].qs;
        float * yp = y + i * 32;
        for (int l = 0; l < 32; ++l) {
            yp[l] += d * (float) q[l];
        }
    }
}

#if SPARSE_FFN_X86_SIMD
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

static inline __m256i get_scale_shuffle_k4(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i *) k_shuffle + i);
}

SPARSE_FFN_NOINLINE static float dot_q4_K_q8_K_avx2(const sffn_block_q4_K * x, const sffn_block_q8_K * y, int32_t n_embd) {
    const int nb = n_embd / 256;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc   = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d    =  y[i].d * fp16_to_fp32_f16c(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32_f16c(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * q4 = x[i].qs;
        const int8_t  * q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m128i q8s    = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod   = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i *) q4);
            q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i *) q8);
            q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i *) q8);
            q8 += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return hsum256_ps(acc) + _mm_cvtss_f32(acc_m);
}

SPARSE_FFN_NOINLINE static void dequant_q4_0_avx2(const sffn_block_q4_0 * blocks, float * dst, int32_t n_embd) {
    const int nb = n_embd / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i v8      = _mm_set1_epi8(8);

    for (int i = 0; i < nb; ++i) {
        const __m256 vd = _mm256_set1_ps(fp16_to_fp32_f16c(blocks[i].d));
        const __m128i bytes = _mm_loadu_si128((const __m128i *) blocks[i].qs);
        const __m128i lo16  = _mm_sub_epi8(_mm_and_si128(bytes, mask_lo), v8);
        const __m128i hi16  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo), v8);

        float * yp = dst + i * 32;
        _mm256_storeu_ps(yp +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vd));
        _mm256_storeu_ps(yp +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vd));
        _mm256_storeu_ps(yp + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vd));
        _mm256_storeu_ps(yp + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vd));
    }
}

SPARSE_FFN_NOINLINE static void dequant_q8_0_avx2(const sffn_block_q8_0 * blocks, float * dst, int32_t n_embd) {
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const __m256 vd = _mm256_set1_ps(fp16_to_fp32_f16c(blocks[i].d));
        const int8_t * q = blocks[i].qs;
        float * yp = dst + i * 32;
        for (int l = 0; l < 32; l += 8) {
            const __m128i q8 = _mm_loadl_epi64((const __m128i *) (q + l));
            _mm256_storeu_ps(yp + l, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), vd));
        }
    }
}

SPARSE_FFN_NOINLINE static void axpy_f32_avx2(float * y, const float * x, int32_t n_embd, float alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    int32_t i = 0;
    for (; i + 31 < n_embd; i += 32) {
        _mm256_storeu_ps(y + i +  0, _mm256_fmadd_ps(_mm256_loadu_ps(x + i +  0), va, _mm256_loadu_ps(y + i +  0)));
        _mm256_storeu_ps(y + i +  8, _mm256_fmadd_ps(_mm256_loadu_ps(x + i +  8), va, _mm256_loadu_ps(y + i +  8)));
        _mm256_storeu_ps(y + i + 16, _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), va, _mm256_loadu_ps(y + i + 16)));
        _mm256_storeu_ps(y + i + 24, _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), va, _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 7 < n_embd; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), va, _mm256_loadu_ps(y + i)));
    }
    for (; i < n_embd; ++i) {
        y[i] += alpha * x[i];
    }
}

SPARSE_FFN_NOINLINE static void axpy_q4_0_avx2(float * y, const sffn_block_q4_0 * blocks, int32_t n_embd, float alpha) {
    const int nb = n_embd / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i v8      = _mm_set1_epi8(8);

    for (int i = 0; i < nb; ++i) {
        const __m256 vd = _mm256_set1_ps(alpha * fp16_to_fp32_f16c(blocks[i].d));
        const __m128i bytes = _mm_loadu_si128((const __m128i *) blocks[i].qs);
        const __m128i lo16  = _mm_sub_epi8(_mm_and_si128(bytes, mask_lo), v8);
        const __m128i hi16  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo), v8);

        float * yp = y + i * 32;
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8)));

        _mm256_storeu_ps(yp +  0, _mm256_fmadd_ps(f0, vd, _mm256_loadu_ps(yp +  0)));
        _mm256_storeu_ps(yp +  8, _mm256_fmadd_ps(f1, vd, _mm256_loadu_ps(yp +  8)));
        _mm256_storeu_ps(yp + 16, _mm256_fmadd_ps(f2, vd, _mm256_loadu_ps(yp + 16)));
        _mm256_storeu_ps(yp + 24, _mm256_fmadd_ps(f3, vd, _mm256_loadu_ps(yp + 24)));
    }
}

SPARSE_FFN_NOINLINE static void axpy_q8_0_avx2(float * y, const sffn_block_q8_0 * blocks, int32_t n_embd, float alpha) {
    const int nb = n_embd / 32;
    for (int i = 0; i < nb; ++i) {
        const __m256 vd = _mm256_set1_ps(alpha * fp16_to_fp32_f16c(blocks[i].d));
        const int8_t * q = blocks[i].qs;
        float * yp = y + i * 32;
        for (int l = 0; l < 32; l += 8) {
            const __m128i q8 = _mm_loadl_epi64((const __m128i *) (q + l));
            const __m256  qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(yp + l, _mm256_fmadd_ps(qf, vd, _mm256_loadu_ps(yp + l)));
        }
    }
}

SPARSE_FFN_NOINLINE static float dot_f32_avx2(const float * a, const float * b, int32_t n) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

SPARSE_FFN_NOINLINE static void add_f32_avx2(float * dst, const float * src, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 d = _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i));
        _mm256_storeu_ps(dst + i, d);
    }
    for (; i < n; ++i) {
        dst[i] += src[i];
    }
}
#endif

static float dot_up_row(
        const struct ggml_tensor * up,
        int32_t j,
        const float * x,
        const sffn_block_q8_K * x_q8,
        int32_t n_embd,
        float * tmp_row,
        bool avx2) {
    const uint8_t * row_ptr = (const uint8_t *) up->data + (size_t) j * up->nb[1];
    if (up->type == GGML_TYPE_Q4_K) {
#if SPARSE_FFN_X86_SIMD
        if (avx2 && x_q8 != nullptr) {
            return dot_q4_K_q8_K_avx2((const sffn_block_q4_K *) row_ptr, x_q8, n_embd);
        }
#else
        (void) avx2;
        (void) x_q8;
#endif
        return dot_q4_K_f32_scalar((const sffn_block_q4_K *) row_ptr, x, n_embd);
    }

    const auto * traits = ggml_get_type_traits(up->type);
    traits->to_float(row_ptr, tmp_row, n_embd);
#if SPARSE_FFN_X86_SIMD
    if (avx2) {
        return dot_f32_avx2(tmp_row, x, n_embd);
    }
#endif
    float sum = 0.0f;
    for (int32_t i = 0; i < n_embd; ++i) {
        sum += tmp_row[i] * x[i];
    }
    return sum;
}

static void dequant_down_col(const llama_sparse_ffn_layer * lc, int32_t j, float * dst, bool avx2) {
    const uint8_t * col_ptr = lc->down_t.data() + (size_t) j * lc->down_t_row_bytes;
    if (lc->down_t_type == GGML_TYPE_Q4_0) {
#if SPARSE_FFN_X86_SIMD
        if (avx2) {
            dequant_q4_0_avx2((const sffn_block_q4_0 *) col_ptr, dst, lc->n_embd);
            return;
        }
#else
        (void) avx2;
#endif
        dequant_q4_0_scalar((const sffn_block_q4_0 *) col_ptr, dst, lc->n_embd);
    } else {
#if SPARSE_FFN_X86_SIMD
        if (avx2) {
            dequant_q8_0_avx2((const sffn_block_q8_0 *) col_ptr, dst, lc->n_embd);
            return;
        }
#endif
        dequant_q8_0_scalar((const sffn_block_q8_0 *) col_ptr, dst, lc->n_embd);
    }
}

static void axpy_f32(float * y, const float * x, int32_t n_embd, float alpha, bool avx2) {
#if SPARSE_FFN_X86_SIMD
    if (avx2) {
        axpy_f32_avx2(y, x, n_embd, alpha);
        return;
    }
#else
    (void) avx2;
#endif
    for (int32_t i = 0; i < n_embd; ++i) {
        y[i] += alpha * x[i];
    }
}

static void axpy_down_col(float * y, const llama_sparse_ffn_layer * lc, int32_t j, float alpha, bool avx2) {
    const uint8_t * col_ptr = lc->down_t.data() + (size_t) j * lc->down_t_row_bytes;
    if (lc->down_t_type == GGML_TYPE_Q4_0) {
#if SPARSE_FFN_X86_SIMD
        if (avx2) {
            axpy_q4_0_avx2(y, (const sffn_block_q4_0 *) col_ptr, lc->n_embd, alpha);
            return;
        }
#else
        (void) avx2;
#endif
        axpy_q4_0_scalar(y, (const sffn_block_q4_0 *) col_ptr, lc->n_embd, alpha);
    } else {
#if SPARSE_FFN_X86_SIMD
        if (avx2) {
            axpy_q8_0_avx2(y, (const sffn_block_q8_0 *) col_ptr, lc->n_embd, alpha);
            return;
        }
#endif
        axpy_q8_0_scalar(y, (const sffn_block_q8_0 *) col_ptr, lc->n_embd, alpha);
    }
}

static bool is_host_unrepacked(const ggml_tensor * t) {
    if (!t || !t->buffer) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    if (!ggml_backend_buft_is_host(buft)) {
        return false;
    }
    const char * bname = ggml_backend_buft_name(buft);
    if (bname && std::strstr(bname, "REPACK") != nullptr) {
        return false;
    }
    return true;
}

static bool is_high_precision_quant(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            return true;
        default:
            return false;
    }
}

} // namespace

llama_sparse_ffn_cache::llama_sparse_ffn_cache(const llama_model & model, float keep_energy, int32_t n_threads) {
    if (keep_energy <= 0.0f) {
        return;
    }

    const int32_t n_layer = (int32_t) model.layers.size();
    layers.resize(n_layer);

    if (const char * env_mb = std::getenv("LLAMA_FFN_SPARSE_MAX_BATCH")) {
        n_max_batch = std::max(1, std::atoi(env_mb));
    }

    // 1 = Q8_0 all (default, near-lossless), 0 = Q4_0 all (low-RAM), 2 = hybrid
    int q8_mode = 1;
    if (const char * env_q8 = std::getenv("LLAMA_FFN_SPARSE_Q8")) {
        q8_mode = std::atoi(env_q8);
    }
    if (const char * env_q4 = std::getenv("LLAMA_FFN_SPARSE_Q4")) {
        if (std::atoi(env_q4) != 0) {
            q8_mode = 0;
        }
    }
    const bool has_f16c = cpu_has_avx2_fma_f16c();
    const int n_workers = std::clamp(n_threads > 0 ? n_threads : 4, 1, 16);

    const int64_t t0_us = ggml_time_us();

    std::vector<float> tmp_rows;
    std::vector<float> tmp_cols;
    std::vector<uint8_t> tmp_raw;
    int n_q8_layers = 0;
    int n_q4_layers = 0;

    for (int32_t il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        if (!layer.ffn_up || !layer.ffn_gate || !layer.ffn_down) {
            continue;
        }
        if (layer.ffn_gate_inp != nullptr || layer.ffn_up_b || layer.ffn_gate_b || layer.ffn_down_b) {
            continue;
        }
        // ffn_gate may reside on GPU; only ffn_up and ffn_down must be CPU-resident
        if (!is_host_unrepacked(layer.ffn_up) || !layer.ffn_down->buffer) {
            continue;
        }
        if (!ggml_backend_buft_is_host(ggml_backend_buffer_get_type(layer.ffn_down->buffer))) {
            continue;
        }

        const int32_t n_embd = (int32_t) layer.ffn_up->ne[0];
        const int32_t n_ff   = (int32_t) layer.ffn_up->ne[1];
        if (layer.ffn_gate->ne[0] != n_embd || layer.ffn_gate->ne[1] != n_ff ||
            layer.ffn_down->ne[0] != n_ff   || layer.ffn_down->ne[1] != n_embd) {
            continue;
        }

        if (n_embd % 32 != 0) {
            continue;
        }

        const bool use_q8 = (q8_mode == 1) || (q8_mode == 2 && is_high_precision_quant(layer.ffn_down->type));
        const ggml_type dst_type = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
        if (use_q8) {
            n_q8_layers++;
        } else {
            n_q4_layers++;
        }

        const auto * down_traits = ggml_get_type_traits(layer.ffn_down->type);
        const auto * up_traits   = ggml_get_type_traits(layer.ffn_up->type);
        if (!down_traits || !down_traits->to_float || !up_traits || !up_traits->to_float) {
            continue;
        }

        const size_t down_bytes = ggml_nbytes(layer.ffn_down);
        tmp_raw.resize(down_bytes);
        ggml_backend_tensor_get(layer.ffn_down, tmp_raw.data(), 0, down_bytes);

        tmp_rows.resize((size_t) n_embd * n_ff);
        tmp_cols.resize((size_t) n_ff * n_embd);

        const size_t row_bytes_src = layer.ffn_down->nb[1];
        const size_t row_bytes_dst = ggml_row_size(dst_type, n_embd);

        auto lc = std::make_unique<llama_sparse_ffn_layer>();
        lc->il               = il;
        lc->n_embd           = n_embd;
        lc->n_ff             = n_ff;
        lc->down_t_type      = dst_type;
        lc->down_t_row_bytes = row_bytes_dst;
        lc->keep_energy      = keep_energy;
        lc->parent           = this;
        lc->down_t.resize((size_t) n_ff * row_bytes_dst);
        lc->neuron_scale.resize(n_ff, 1.0f);

        {
            std::vector<std::thread> pool;
            pool.reserve(n_workers);
            for (int w = 0; w < n_workers; ++w) {
                pool.emplace_back([&, w]() {
                    const int32_t r0 = (n_embd * w) / n_workers;
                    const int32_t r1 = (n_embd * (w + 1)) / n_workers;
                    for (int32_t r = r0; r < r1; ++r) {
                        down_traits->to_float(tmp_raw.data() + (size_t) r * row_bytes_src, tmp_rows.data() + (size_t) r * n_ff, n_ff);
                    }
                });
            }
            for (auto & th : pool) {
                th.join();
            }
        }

        {
            std::vector<std::thread> pool;
            pool.reserve(n_workers);
            for (int w = 0; w < n_workers; ++w) {
                pool.emplace_back([&, w]() {
                    const int32_t c0 = (n_ff * w) / n_workers;
                    const int32_t c1 = (n_ff * (w + 1)) / n_workers;
                    constexpr int32_t B = 64;
                    std::vector<float> up_tmp(n_embd);
                    for (int32_t cb = c0; cb < c1; cb += B) {
                        const int32_t ce = std::min(cb + B, c1);
                        for (int32_t rb = 0; rb < n_embd; rb += B) {
                            const int32_t re = std::min(rb + B, n_embd);
                            for (int32_t r = rb; r < re; ++r) {
                                const float * src = tmp_rows.data() + (size_t) r * n_ff;
                                for (int32_t c = cb; c < ce; ++c) {
                                    tmp_cols[(size_t) c * n_embd + r] = src[c];
                                }
                            }
                        }
                        for (int32_t c = cb; c < ce; ++c) {
                            const float * col_f = tmp_cols.data() + (size_t) c * n_embd;
                            double dn2 = 0.0;
                            for (int32_t r = 0; r < n_embd; ++r) {
                                dn2 += (double) col_f[r] * (double) col_f[r];
                            }
                            const uint8_t * up_ptr = (const uint8_t *) layer.ffn_up->data + (size_t) c * layer.ffn_up->nb[1];
                            up_traits->to_float(up_ptr, up_tmp.data(), n_embd);
                            double un2 = 0.0;
                            for (int32_t r = 0; r < n_embd; ++r) {
                                un2 += (double) up_tmp[r] * (double) up_tmp[r];
                            }
                            lc->neuron_scale[c] = (float) std::sqrt(dn2 * un2);

                            uint8_t * dst_p = lc->down_t.data() + (size_t) c * row_bytes_dst;
                            if (dst_type == GGML_TYPE_Q4_0) {
                                quantize_row_q4_0_fast(col_f, (sffn_block_q4_0 *) dst_p, n_embd, has_f16c);
                            } else {
                                quantize_row_q8_0_fast(col_f, (sffn_block_q8_0 *) dst_p, n_embd, has_f16c);
                            }
                        }
                    }
                });
            }
            for (auto & th : pool) {
                th.join();
            }
        }

        n_total_bytes += lc->down_t.size();
        max_n_embd = std::max(max_n_embd, n_embd);
        layers[il] = std::move(lc);
        n_cached_layers++;
    }

    if (n_cached_layers > 0) {
        const int32_t max_small_batch = std::min(std::max(1, n_max_batch), MAX_THREADS);
        thread_y.resize((size_t) MAX_THREADS * max_small_batch * max_n_embd, 0.0f);
        const double dt_s = (ggml_time_us() - t0_us) / 1e6;
        LLAMA_LOG_INFO("%s: prepared %d/%d CPU dense FFN layers (keep_energy=%.3f, W_down_T=%.1f MiB [%d Q4_0, %d Q8_0], max_batch=%d, avx2=%s) in %.2f s\n",
                __func__, n_cached_layers, n_layer, keep_energy,
                n_total_bytes / (1024.0 * 1024.0),
                n_q4_layers, n_q8_layers,
                n_max_batch,
                has_f16c ? "yes" : "no",
                dt_s);
    }
}

llama_sparse_ffn_cache::~llama_sparse_ffn_cache() {
    const uint64_t tot = stat_neurons_total.load(std::memory_order_relaxed);
    if (tot > 0) {
        const uint64_t act = stat_neurons_active.load(std::memory_order_relaxed);
        LLAMA_LOG_INFO("%s: sparse FFN stats: %.1f%% active neurons (%llu / %llu)\n",
                __func__, 100.0 * (double) act / (double) tot,
                (unsigned long long) act, (unsigned long long) tot);
    }
}

bool llama_sparse_ffn_cache::has_layer(int32_t il) const {
    return il >= 0 && (size_t) il < layers.size() && layers[il] != nullptr;
}

llama_sparse_ffn_layer * llama_sparse_ffn_cache::get_layer(int32_t il, int32_t act_op) {
    if (!has_layer(il)) {
        return nullptr;
    }
    layers[il]->act_op = act_op;
    return layers[il].get();
}

void llama_sparse_ffn_cache::compute_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        const struct ggml_tensor * c,
        int ith,
        int nth,
        void * userdata) {
    auto * lc = (llama_sparse_ffn_layer *) userdata;
    auto * parent = lc->parent;
    const int32_t n_embd   = lc->n_embd;
    const int32_t n_ff     = lc->n_ff;
    const int32_t n_tokens = (int32_t) a->ne[1];
    const bool    avx2     = cpu_has_avx2_fma_f16c();
    const bool    use_q8k  = avx2 && c->type == GGML_TYPE_Q4_K && (n_embd % 256 == 0);
    const int32_t nb_q8k   = n_embd / 256;

    const float * x_all    = (const float *) a->data;
    const float * gate_all = (const float *) b->data;
    float *       dst_all  = (float *) dst->data;

    thread_local std::vector<float> tmp_up_row;
    thread_local std::vector<float> tmp_down_col;
    thread_local std::vector<sffn_block_q8_K> x_q8_buf;
    if ((int32_t) tmp_up_row.size() < n_embd) {
        tmp_up_row.resize(n_embd);
    }
    if ((int32_t) tmp_down_col.size() < n_embd) {
        tmp_down_col.resize(n_embd);
    }

    // Large batch: disjoint token slices per thread, tiled in 16-token L3-resident sub-batches with neuron-outer reuse
    if (n_tokens >= nth) {
        const int32_t t_begin = (n_tokens * ith) / nth;
        const int32_t t_end   = (n_tokens * (ith + 1)) / nth;
        constexpr int32_t T_TILE = 16;

        thread_local std::vector<float> act_tile;
        thread_local std::vector<float> score_tile;
        if ((int32_t) act_tile.size() < T_TILE * n_ff) {
            act_tile.resize((size_t) T_TILE * n_ff);
        }
        if ((int32_t) score_tile.size() < T_TILE * n_ff) {
            score_tile.resize((size_t) T_TILE * n_ff);
        }
        if (use_q8k && (int32_t) x_q8_buf.size() < T_TILE * nb_q8k) {
            x_q8_buf.resize((size_t) T_TILE * nb_q8k);
        }

        uint64_t loc_act = 0;
        uint64_t loc_tot = 0;

        for (int32_t t0 = t_begin; t0 < t_end; t0 += T_TILE) {
            const int32_t nt = std::min(T_TILE, t_end - t0);
            int min_b[T_TILE];

            for (int32_t k = 0; k < nt; ++k) {
                const int32_t t = t0 + k;
                std::memset(dst_all + (size_t) t * n_embd, 0, (size_t) n_embd * sizeof(float));
                min_b[k] = select_energy_min_bucket(
                        gate_all + (size_t) t * n_ff,
                        lc->neuron_scale.data(),
                        n_ff, lc->act_op, lc->keep_energy,
                        act_tile.data() + (size_t) k * n_ff,
                        score_tile.data() + (size_t) k * n_ff);
                if (use_q8k) {
                    quantize_row_q8_K_fast(x_all + (size_t) t * n_embd, x_q8_buf.data() + (size_t) k * nb_q8k, n_embd);
                }
            }

            loc_tot += (uint64_t) n_ff * (uint64_t) nt;

            int32_t act_k[T_TILE];
            float   act_a[T_TILE];

            for (int32_t j = 0; j < n_ff; ++j) {
                int32_t n_act = 0;
                for (int32_t k = 0; k < nt; ++k) {
                    const float sc = score_tile[(size_t) k * n_ff + j];
                    if (min_b[k] >= 0 && mag_bucket(sc) < min_b[k]) {
                        continue;
                    }
                    act_k[n_act] = k;
                    act_a[n_act] = act_tile[(size_t) k * n_ff + j];
                    n_act++;
                }
                if (n_act == 0) {
                    continue;
                }
                loc_act += (uint64_t) n_act;

                if (n_act == 1) {
                    const int32_t k = act_k[0];
                    const int32_t t = t0 + k;
                    const float up_v = dot_up_row(c, j,
                            x_all + (size_t) t * n_embd,
                            use_q8k ? x_q8_buf.data() + (size_t) k * nb_q8k : nullptr,
                            n_embd, tmp_up_row.data(), avx2);
                    axpy_down_col(dst_all + (size_t) t * n_embd, lc, j, act_a[0] * up_v, avx2);
                } else {
                    dequant_down_col(lc, j, tmp_down_col.data(), avx2);
                    for (int32_t m = 0; m < n_act; ++m) {
                        const int32_t k = act_k[m];
                        const int32_t t = t0 + k;
                        const float up_v = dot_up_row(c, j,
                                x_all + (size_t) t * n_embd,
                                use_q8k ? x_q8_buf.data() + (size_t) k * nb_q8k : nullptr,
                                n_embd, tmp_up_row.data(), avx2);
                        axpy_f32(dst_all + (size_t) t * n_embd, tmp_down_col.data(), n_embd, act_a[m] * up_v, avx2);
                    }
                }
            }
        }

        parent->stat_neurons_active.fetch_add(loc_act, std::memory_order_relaxed);
        parent->stat_neurons_total .fetch_add(loc_tot, std::memory_order_relaxed);
        return;
    }

    // Small batch (decode / MTP verify): neuron-parallel across threads + reduction
    const int n_th = std::min(nth, MAX_THREADS);
    if (ith >= n_th) {
        return;
    }

    float * y_local_all = parent->thread_y.data() + (size_t) ith * n_tokens * n_embd;
    std::memset(y_local_all, 0, (size_t) n_tokens * n_embd * sizeof(float));

    thread_local std::vector<float> act_tok;
    thread_local std::vector<float> score_tok;
    thread_local std::vector<int>   min_b;
    if ((int32_t) act_tok.size() < n_tokens * n_ff) {
        act_tok.resize((size_t) n_tokens * n_ff);
    }
    if ((int32_t) score_tok.size() < n_tokens * n_ff) {
        score_tok.resize((size_t) n_tokens * n_ff);
    }
    min_b.resize(n_tokens);
    if (use_q8k && (int32_t) x_q8_buf.size() < n_tokens * nb_q8k) {
        x_q8_buf.resize((size_t) n_tokens * nb_q8k);
    }

    for (int32_t t = 0; t < n_tokens; ++t) {
        min_b[t] = select_energy_min_bucket(
                gate_all + (size_t) t * n_ff,
                lc->neuron_scale.data(),
                n_ff, lc->act_op, lc->keep_energy,
                act_tok.data() + (size_t) t * n_ff,
                score_tok.data() + (size_t) t * n_ff);
        if (use_q8k) {
            quantize_row_q8_K_fast(x_all + (size_t) t * n_embd, x_q8_buf.data() + (size_t) t * nb_q8k, n_embd);
        }
    }

    uint64_t loc_act = 0;
    uint64_t loc_tot = 0;
    constexpr int32_t STRIP = 64;

    if (n_tokens == 1) {
        const float * x = x_all;
        const sffn_block_q8_K * x_q8 = use_q8k ? x_q8_buf.data() : nullptr;
        const float * act   = act_tok.data();
        const float * score = score_tok.data();
        const int mb = min_b[0];

        int32_t act_j[STRIP];
        float   act_a[STRIP];

        for (int32_t j0 = ith * STRIP; j0 < n_ff; j0 += n_th * STRIP) {
            const int32_t j1 = std::min(j0 + STRIP, n_ff);
            loc_tot += (uint64_t) (j1 - j0);

            int32_t n_act = 0;
            for (int32_t j = j0; j < j1; ++j) {
                if (mb >= 0 && mag_bucket(score[j]) < mb) {
                    continue;
                }
                act_j[n_act] = j;
                act_a[n_act] = act[j];
                n_act++;
            }
            loc_act += (uint64_t) n_act;

            for (int32_t m = 0; m < n_act; ++m) {
                const int32_t j = act_j[m];
#if SPARSE_FFN_X86_SIMD
                if (m + 1 < n_act) {
                    const int32_t jn = act_j[m + 1];
                    _mm_prefetch((const char *) c->data + (size_t) jn * c->nb[1], _MM_HINT_T0);
                    _mm_prefetch((const char *) lc->down_t.data() + (size_t) jn * lc->down_t_row_bytes, _MM_HINT_T0);
                }
#endif
                const float up_v = dot_up_row(c, j, x, x_q8, n_embd, tmp_up_row.data(), avx2);
                axpy_down_col(y_local_all, lc, j, act_a[m] * up_v, avx2);
            }
        }
    } else {
        int32_t act_t[MAX_THREADS];
        float   act_a[MAX_THREADS];

        for (int32_t j0 = ith * STRIP; j0 < n_ff; j0 += n_th * STRIP) {
            const int32_t j1 = std::min(j0 + STRIP, n_ff);
            loc_tot += (uint64_t) (j1 - j0) * (uint64_t) n_tokens;
            for (int32_t j = j0; j < j1; ++j) {
                int32_t n_act = 0;
                for (int32_t t = 0; t < n_tokens; ++t) {
                    const float sc = score_tok[(size_t) t * n_ff + j];
                    if (min_b[t] >= 0 && mag_bucket(sc) < min_b[t]) {
                        continue;
                    }
                    act_t[n_act] = t;
                    act_a[n_act] = act_tok[(size_t) t * n_ff + j];
                    n_act++;
                }
                if (n_act == 0) {
                    continue;
                }
                loc_act += (uint64_t) n_act;

                if (n_act <= 2) {
                    for (int32_t m = 0; m < n_act; ++m) {
                        const int32_t t = act_t[m];
                        const float up_v = dot_up_row(c, j,
                                x_all + (size_t) t * n_embd,
                                use_q8k ? x_q8_buf.data() + (size_t) t * nb_q8k : nullptr,
                                n_embd, tmp_up_row.data(), avx2);
                        axpy_down_col(y_local_all + (size_t) t * n_embd, lc, j, act_a[m] * up_v, avx2);
                    }
                } else {
                    dequant_down_col(lc, j, tmp_down_col.data(), avx2);
                    for (int32_t m = 0; m < n_act; ++m) {
                        const int32_t t = act_t[m];
                        const float up_v = dot_up_row(c, j,
                                x_all + (size_t) t * n_embd,
                                use_q8k ? x_q8_buf.data() + (size_t) t * nb_q8k : nullptr,
                                n_embd, tmp_up_row.data(), avx2);
                        axpy_f32(y_local_all + (size_t) t * n_embd, tmp_down_col.data(), n_embd, act_a[m] * up_v, avx2);
                    }
                }
            }
        }
    }

    parent->stat_neurons_active.fetch_add(loc_act, std::memory_order_relaxed);
    parent->stat_neurons_total .fetch_add(loc_tot, std::memory_order_relaxed);

    if (parent->done_count.fetch_add(1, std::memory_order_acq_rel) == n_th - 1) {
        const size_t total_floats = (size_t) n_tokens * n_embd;
        std::memcpy(dst_all, parent->thread_y.data(), total_floats * sizeof(float));
        for (int w = 1; w < n_th; ++w) {
            const float * src = parent->thread_y.data() + (size_t) w * total_floats;
#if SPARSE_FFN_X86_SIMD
            if (avx2) {
                add_f32_avx2(dst_all, src, total_floats);
                continue;
            }
#endif
            for (size_t i = 0; i < total_floats; ++i) {
                dst_all[i] += src[i];
            }
        }
        parent->done_count.store(0, std::memory_order_relaxed);
    }
}
