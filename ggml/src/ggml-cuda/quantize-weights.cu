#include "quantize-weights.cuh"

#include "ggml-quants.h"

#include <cstdint>
#include <cstring>
#include <atomic>
#include <algorithm>
#include <mutex>
#include <vector>

// Each kernel is a transliteration of the matching *_ref / *_impl function in
// ggml-quants.c: one thread per quantization block, same scalar arithmetic in
// the same order. Keeping the scalar form (rather than re-deriving a batched
// one) is what makes the output bit-identical to the CPU path.

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S   1e-8f
#define GROUP_MAX_EPS_IQ1_S   1e-12f
#define GROUP_MAX_EPS_IQ1_M   1e-7f

static __device__ __forceinline__ int nearest_int_cuda(float fval) {
    // ggml-quants.c nearest_int()
    const float val = fval + 12582912.f;
    const int   i   = __float_as_int(val);
    return (i & 0x007fffff) - 0x00400000;
}

// The *_impl paths derive sigma2 from a sum over the whole row. A parallel
// reduction would sum in a different order and change the low bits, which is
// enough to flip a nearest_int() and break equality with the CPU. Sum it
// serially, in the same order, and eat the cost: it is O(n) against the
// O(n * search steps) of the block work that follows.
static __device__ float row_sum_sq_serial(const float * __restrict__ x, const int64_t n) {
    float sum = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
        sum += x[j]*x[j];
    }
    return sum;
}

// ggml-quants.c make_qx_quants()
template <int N>
static __device__ float make_qx_quants_cuda(
        const int nmax, const float * __restrict__ x, int8_t * __restrict__ L,
        const int rmse_type_in, const float * __restrict__ qw) {

    float vmax = 0.0f;
    float amax = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; vmax = x[i]; }
    }
    if (amax < GROUP_MAX_EPS) {
        for (int i = 0; i < N; ++i) { L[i] = 0; }
        return 0.0f;
    }

    float iscale = -(float) nmax / vmax;

    int  rmse_type   = rmse_type_in;
    bool return_early = false;
    if (rmse_type == 0) {
        for (int i = 0; i < N; ++i) {
            const int l = nearest_int_cuda(iscale*x[i]);
            L[i] = nmax + max(-nmax, min(nmax - 1, l));
        }
        return 1.0f/iscale;
    }
    if (rmse_type < 0) {
        rmse_type    = -rmse_type;
        return_early = true;
    }

    float sumlx = 0.0f;
    float suml2 = 0.0f;
    for (int i = 0; i < N; ++i) {
        int l = nearest_int_cuda(iscale*x[i]);
        l = max(-nmax, min(nmax - 1, l));
        L[i] = l + nmax;
        const float w = qw ? qw[i]
                      : rmse_type == 1 ? x[i]*x[i]
                      : rmse_type == 2 ? 1.0f
                      : rmse_type == 3 ? fabsf(x[i])
                                       : sqrtf(fabsf(x[i]));
        sumlx += w*x[i]*l;
        suml2 += w*l*l;
    }

    float scale = suml2 ? sumlx/suml2 : 0.0f;
    if (return_early) {
        return suml2 > 0.0f ? 0.5f*(scale + 1.0f/iscale) : 1.0f/iscale;
    }

    float best = scale*sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) { continue; }
        iscale = -((float) nmax + 0.1f*is)/vmax;
        sumlx = suml2 = 0.0f;
        for (int i = 0; i < N; ++i) {
            int l = nearest_int_cuda(iscale*x[i]);
            l = max(-nmax, min(nmax - 1, l));
            const float w = qw ? qw[i]
                          : rmse_type == 1 ? x[i]*x[i]
                          : rmse_type == 2 ? 1.0f
                          : rmse_type == 3 ? fabsf(x[i])
                                           : sqrtf(fabsf(x[i]));
            sumlx += w*x[i]*l;
            suml2 += w*l*l;
        }
        if (suml2 > 0.0f && sumlx*sumlx > best*suml2) {
            for (int i = 0; i < N; ++i) {
                const int l = nearest_int_cuda(iscale*x[i]);
                L[i] = nmax + max(-nmax, min(nmax - 1, l));
            }
            scale = sumlx/suml2;
            best  = scale*sumlx;
        }
    }
    return scale;
}

// ---------------------------------------------------------------- q4_0

static __global__ void quantize_q4_0_cuda_kernel(
        const float * __restrict__ x, block_q4_0 * __restrict__ y, const int64_t nblocks) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) {
        return;
    }

    const float * xb = x + i*QK4_0;

    float amax = 0.0f;
    float vmax = 0.0f;
    for (int j = 0; j < QK4_0; ++j) {
        const float v = xb[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8.0f;
    const float id = d ? 1.0f/d : 0.0f;

    y[i].d = __float2half(d);

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = xb[j]          *id;
        const float x1 = xb[QK4_0/2 + j]*id;

        const int8_t t0 = (int8_t)(x0 + 8.5f);
        const int8_t t1 = (int8_t)(x1 + 8.5f);

        const uint8_t xi0 = t0 < 15 ? (uint8_t)t0 : 15;
        const uint8_t xi1 = t1 < 15 ? (uint8_t)t1 : 15;

        y[i].qs[j] = xi0 | (xi1 << 4);
    }
}

// ggml-quants.c quantize_row_q4_0_impl(), one CUDA block per row
static __global__ void quantize_q4_0_impl_cuda_kernel(
        const float * __restrict__ x, block_q4_0 * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t n_per_row, const int64_t nb_per_row) {

    const int64_t    row = blockIdx.x;
    const float *    xr  = x + row*n_per_row;
    block_q4_0 *     yr  = y + row*nb_per_row;

    __shared__ float s_sigma2;
    if (threadIdx.x == 0) {
        s_sigma2 = row_sum_sq_serial(xr, n_per_row)/(float) n_per_row;
    }
    __syncthreads();
    const float sigma2 = s_sigma2;

    float  weight[QK4_0];
    int8_t L[QK4_0];

    for (int64_t ib = threadIdx.x; ib < nb_per_row; ib += blockDim.x) {
        const float * xb = xr + QK4_0*ib;
        const float * qw = quant_weights + QK4_0*ib;
        for (int j = 0; j < QK4_0; ++j) {
            weight[j] = qw[j]*sqrtf(sigma2 + xb[j]*xb[j]);
        }
        const float d = make_qx_quants_cuda<QK4_0>(8, xb, L, 1, weight);
        yr[ib].d = __float2half(d);
        for (int j = 0; j < 16; ++j) {
            yr[ib].qs[j] = L[j] | (L[j + 16] << 4);
        }
    }
}

// ---------------------------------------------------------------- q8_0

static __global__ void quantize_q8_0_cuda_kernel(
        const float * __restrict__ x, block_q8_0 * __restrict__ y, const int64_t nblocks) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) {
        return;
    }

    const float * xb = x + i*QK8_0;

    float amax = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        amax = fmaxf(amax, fabsf(xb[j]));
    }

    const float d  = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y[i].d = __float2half(d);

    for (int j = 0; j < QK8_0; ++j) {
        y[i].qs[j] = (int8_t)roundf(xb[j]*id);
    }
}

// ggml-quants.c make_q3_quants(), do_rmse == true (the only way q3_K_ref calls it)
template <int N>
static __device__ float make_q3_quants_cuda(const int nmax, const float * __restrict__ x, int8_t * __restrict__ L) {
    float vmax = 0.0f;
    float amax = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; vmax = x[i]; }
    }
    if (amax < GROUP_MAX_EPS) {
        for (int i = 0; i < N; ++i) { L[i] = 0; }
        return 0.0f;
    }

    const float iscale = -(float) nmax/vmax;
    float sumlx = 0.0f;
    float suml2 = 0.0f;
    for (int i = 0; i < N; ++i) {
        int l = nearest_int_cuda(iscale*x[i]);
        l = max(-nmax, min(nmax - 1, l));
        L[i] = l;
        const float w = x[i]*x[i];
        sumlx += w*x[i]*l;
        suml2 += w*l*l;
    }

    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < N; ++i) {
            const float w = x[i]*x[i];
            float slx = sumlx - w*x[i]*L[i];
            if (slx > 0.0f) {
                float sl2 = suml2 - w*L[i]*L[i];
                int new_l = nearest_int_cuda(x[i]*sl2/slx);
                new_l = max(-nmax, min(nmax - 1, new_l));
                if (new_l != L[i]) {
                    slx += w*x[i]*new_l;
                    sl2 += w*new_l*new_l;
                    if (sl2 > 0.0f && slx*slx*suml2 > sumlx*sumlx*sl2) {
                        L[i] = new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) { break; }
    }

    for (int i = 0; i < N; ++i) { L[i] += nmax; }
    return suml2 > 0.0f ? sumlx/suml2 : 0.0f;
}

// ---------------------------------------------------------------- q3_K

// both q3_K paths re-derive L from the packed 6-bit scales, then pack it
static __device__ void q3_k_requant_cuda(const float * __restrict__ x, block_q3_K * __restrict__ y, int8_t * __restrict__ L) {
    for (int j = 0; j < QK_K/16; ++j) {
        int8_t sc = j < 8 ? (y->scales[j] & 0xF) : (y->scales[j - 8] >> 4);
        sc = (sc | (((y->scales[8 + j%4] >> (2*(j/4))) & 3) << 4)) - 32;
        const float d = __half2float(y->d)*sc;
        if (!d) { continue; }
        for (int ii = 0; ii < 16; ++ii) {
            int l = nearest_int_cuda(x[16*j + ii]/d);
            l = max(-4, min(3, l));
            L[16*j + ii] = l + 4;
        }
    }
}

static __device__ void q3_k_pack_cuda(block_q3_K * __restrict__ y, int8_t * __restrict__ L) {
    for (int j = 0; j < QK_K/8; ++j) { y->hmask[j] = 0; }

    // high bit of the 1st 8 quants goes into bit 0, the next 8 into bit 1, etc.
    int     m  = 0;
    uint8_t hm = 1;
    for (int j = 0; j < QK_K; ++j) {
        if (L[j] > 3) {
            y->hmask[m] |= hm;
            L[j] -= 4;
        }
        if (++m == QK_K/8) { m = 0; hm <<= 1; }
    }

    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; ++l) {
            y->qs[j/4 + l] = L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6);
        }
    }
}

// ggml-quants.c quantize_row_q3_K_ref()
static __global__ void quantize_q3_k_ref_cuda_kernel(
        const float * __restrict__ x, block_q3_K * __restrict__ y, const int64_t nsb) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q3_K *  yb = y + i;

    int8_t L[QK_K];
    float  scales[QK_K/16];

    float max_scale = 0.0f;
    float amax      = 0.0f;
    for (int j = 0; j < QK_K/16; ++j) {
        scales[j] = make_q3_quants_cuda<16>(4, xb + 16*j, L + 16*j);
        const float scale = fabsf(scales[j]);
        if (scale > amax) { amax = scale; max_scale = scales[j]; }
    }

    for (int j = 0; j < 12; ++j) { yb->scales[j] = 0; }

    if (max_scale) {
        const float iscale = -32.0f/max_scale;
        for (int j = 0; j < QK_K/16; ++j) {
            int8_t l = nearest_int_cuda(iscale*scales[j]);   // narrowed before the clamp, as in the C
            l = max(-32, min(31, (int) l)) + 32;
            if (j < 8) { yb->scales[j]     = l & 0xF; }
            else       { yb->scales[j - 8] |= ((l & 0xF) << 4); }
            l >>= 4;
            yb->scales[j%4 + 8] |= (l << (2*(j/4)));
        }
        yb->d = __float2half(1.0f/iscale);
    } else {
        yb->d = __float2half(0.0f);
    }

    q3_k_requant_cuda(xb, yb, L);
    q3_k_pack_cuda(yb, L);
}

// ggml-quants.c quantize_row_q3_K_impl(); sigma2 is per superblock, so one thread per block works
static __global__ void quantize_q3_k_impl_cuda_kernel(
        const float * __restrict__ x, block_q3_K * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q3_K *  yb = y + i;
    const int64_t sb = i % nsb_per_row;   // the imatrix repeats for every row

    int8_t L[QK_K];
    float  scales[QK_K/16];
    float  weight[16];
    float  sw[QK_K/16];
    int8_t Ls[QK_K/16];

    float sumx2 = 0.0f;
    for (int j = 0; j < QK_K; ++j) { sumx2 += xb[j]*xb[j]; }
    const float sigma2 = 2.0f*sumx2/QK_K;

    for (int j = 0; j < QK_K/16; ++j) {
        const float * qw = quant_weights + QK_K*sb + 16*j;
        for (int l = 0; l < 16; ++l) {
            weight[l] = qw[l]*sqrtf(sigma2 + xb[16*j + l]*xb[16*j + l]);
        }
        float sumw = 0.0f;
        for (int l = 0; l < 16; ++l) { sumw += weight[l]; }
        sw[j] = sumw;

        scales[j] = make_qx_quants_cuda<16>(4, xb + 16*j, L + 16*j, 1, weight);
    }

    for (int j = 0; j < 12; ++j) { yb->scales[j] = 0; }

    const float d_block = make_qx_quants_cuda<QK_K/16>(32, scales, Ls, 1, sw);
    for (int j = 0; j < QK_K/16; ++j) {
        int l = Ls[j];
        if (j < 8) { yb->scales[j]     = l & 0xF; }
        else       { yb->scales[j - 8] |= ((l & 0xF) << 4); }
        l >>= 4;
        yb->scales[j%4 + 8] |= (l << (2*(j/4)));
    }
    yb->d = __float2half(d_block);

    q3_k_requant_cuda(xb, yb, L);
    q3_k_pack_cuda(yb, L);
}

// ---------------------------------------------------------------- q6_K

// ggml-quants.c quantize_row_q6_K_ref() and _impl() are the same code with a
// null vs non-null qw, so one kernel serves both.
static __global__ void quantize_q6_k_cuda_kernel(
        const float * __restrict__ x, block_q6_K * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q6_K *  yb = y + i;
    const int64_t sb = i % nsb_per_row;

    int8_t L[QK_K];
    float  scales[QK_K/16];

    float max_scale     = 0.0f;
    float max_abs_scale = 0.0f;

    for (int ib = 0; ib < QK_K/16; ++ib) {
        const float * qw = quant_weights ? quant_weights + QK_K*sb + 16*ib : nullptr;
        const float scale = make_qx_quants_cuda<16>(32, xb + 16*ib, L + 16*ib, 1, qw);
        scales[ib] = scale;

        const float abs_scale = fabsf(scale);
        if (abs_scale > max_abs_scale) {
            max_abs_scale = abs_scale;
            max_scale     = scale;
        }
    }

    if (max_abs_scale < GROUP_MAX_EPS) {
        uint8_t * raw = (uint8_t *) yb;
        for (int j = 0; j < (int) sizeof(block_q6_K); ++j) { raw[j] = 0; }
        yb->d = __float2half(0.0f);
        return;
    }

    const float iscale = -128.0f/max_scale;
    yb->d = __float2half(1.0f/iscale);
    for (int ib = 0; ib < QK_K/16; ++ib) {
        yb->scales[ib] = min(127, nearest_int_cuda(iscale*scales[ib]));
    }

    for (int j = 0; j < QK_K/16; ++j) {
        const float d = __half2float(yb->d)*yb->scales[j];
        if (!d) { continue; }
        for (int ii = 0; ii < 16; ++ii) {
            int l = nearest_int_cuda(xb[16*j + ii]/d);
            l = max(-32, min(31, l));
            L[16*j + ii] = l + 32;
        }
    }

    uint8_t * ql = yb->ql;
    uint8_t * qh = yb->qh;
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = L[j + l +  0] & 0xF;
            const uint8_t q2 = L[j + l + 32] & 0xF;
            const uint8_t q3 = L[j + l + 64] & 0xF;
            const uint8_t q4 = L[j + l + 96] & 0xF;
            ql[l +  0] = q1 | (q3 << 4);
            ql[l + 32] = q2 | (q4 << 4);
            qh[l] = (L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6);
        }
        ql += 64;
        qh += 32;
    }
}

// ggml-quants.c make_qkx2_quants()
template <int N>
static __device__ float make_qkx2_quants_cuda(
        const int nmax, const float * __restrict__ x, const float * __restrict__ weights,
        uint8_t * __restrict__ L, float * __restrict__ the_min, uint8_t * __restrict__ Laux,
        const float rmin, const float rdelta, const int nstep, const bool use_mad) {

    float vmin  = x[0];
    float vmax  = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w*x[0];
    for (int i = 1; i < N; ++i) {
        if (x[i] < vmin) { vmin = x[i]; }
        if (x[i] > vmax) { vmax = x[i]; }
        const float w = weights[i];
        sum_w += w;
        sum_x += w*x[i];
    }
    if (vmin > 0.0f) { vmin = 0.0f; }
    if (vmax == vmin) {
        for (int i = 0; i < N; ++i) { L[i] = 0; }
        *the_min = -vmin;
        return 0.0f;
    }

    float iscale = nmax/(vmax - vmin);
    float scale  = 1.0f/iscale;
    float best_error = 0.0f;
    for (int i = 0; i < N; ++i) {
        const int l = nearest_int_cuda(iscale*(x[i] - vmin));
        L[i] = max(0, min(nmax, l));
        float diff = scale*L[i] + vmin - x[i];
        diff = use_mad ? fabsf(diff) : diff*diff;
        best_error += weights[i]*diff;
    }
    if (nstep < 1) {
        *the_min = -vmin;
        return scale;
    }

    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(vmax - vmin);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < N; ++i) {
            int l = nearest_int_cuda(iscale*(x[i] - vmin));
            l = max(0, min(nmax, l));
            Laux[i] = l;
            const float w = weights[i];
            sum_l  += w*l;
            sum_l2 += w*l*l;
            sum_xl += w*l*x[i];
        }
        const float D = sum_w*sum_l2 - sum_l*sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w*sum_xl - sum_x*sum_l)/D;
            float this_min   = (sum_l2*sum_x - sum_l*sum_xl)/D;
            if (this_min > 0.0f) {
                this_min   = 0.0f;
                this_scale = sum_xl/sum_l2;
            }
            float cur_error = 0.0f;
            for (int i = 0; i < N; ++i) {
                float diff = this_scale*Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff*diff;
                cur_error += weights[i]*diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < N; ++i) { L[i] = Laux[i]; }
                best_error = cur_error;
                scale      = this_scale;
                vmin       = this_min;
            }
        }
    }
    *the_min = -vmin;
    return scale;
}

// ggml-quants.c make_qkx3_quants(); weights may be null, then w = x*x
template <int N>
static __device__ float make_qkx3_quants_cuda(
        const int nmax, const float * __restrict__ x, const float * __restrict__ weights,
        uint8_t * __restrict__ L, float * __restrict__ the_min, uint8_t * __restrict__ Laux,
        const float rmin, const float rdelta, const int nstep, const bool use_mad) {

    float vmin  = x[0];
    float vmax  = x[0];
    float sum_w = weights ? weights[0] : x[0]*x[0];
    float sum_x = sum_w*x[0];
    for (int i = 1; i < N; ++i) {
        if (x[i] < vmin) { vmin = x[i]; }
        if (x[i] > vmax) { vmax = x[i]; }
        const float w = weights ? weights[i] : x[i]*x[i];
        sum_w += w;
        sum_x += w*x[i];
    }
    if (vmin > 0.0f) { vmin = 0.0f; }
    if (vmax <= vmin) {
        for (int i = 0; i < N; ++i) { L[i] = 0; }
        *the_min = -vmin;
        return 0.0f;
    }

    float iscale = nmax/(vmax - vmin);
    float scale  = 1.0f/iscale;
    float best_mad = 0.0f;
    for (int i = 0; i < N; ++i) {
        const int l = nearest_int_cuda(iscale*(x[i] - vmin));
        L[i] = max(0, min(nmax, l));
        float diff = scale*L[i] + vmin - x[i];
        diff = use_mad ? fabsf(diff) : diff*diff;
        best_mad += (weights ? weights[i] : x[i]*x[i])*diff;
    }
    if (nstep < 1) {
        *the_min = -vmin;
        return scale;
    }

    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(vmax - vmin);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < N; ++i) {
            int l = nearest_int_cuda(iscale*(x[i] - vmin));
            l = max(0, min(nmax, l));
            Laux[i] = l;
            const float w = weights ? weights[i] : x[i]*x[i];
            sum_l  += w*l;
            sum_l2 += w*l*l;
            sum_xl += w*l*x[i];
        }
        const float D = sum_w*sum_l2 - sum_l*sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w*sum_xl - sum_x*sum_l)/D;
            float this_min   = (sum_l2*sum_x - sum_l*sum_xl)/D;
            if (this_min > 0.0f) {
                this_min   = 0.0f;
                this_scale = sum_xl/sum_l2;
            }
            float mad = 0.0f;
            for (int i = 0; i < N; ++i) {
                float diff = this_scale*Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff*diff;
                mad += (weights ? weights[i] : x[i]*x[i])*diff;
            }
            if (mad < best_mad) {
                for (int i = 0; i < N; ++i) { L[i] = Laux[i]; }
                best_mad = mad;
                scale    = this_scale;
                vmin     = this_min;
            }
        }
    }
    *the_min = -vmin;
    return scale;
}

// ggml-quants.c make_qp_quants()
template <int N>
static __device__ float make_qp_quants_cuda(
        const int nmax, const float * __restrict__ x, uint8_t * __restrict__ L,
        const float * __restrict__ quant_weights) {

    float vmax = 0.0f;
    for (int i = 0; i < N; ++i) { vmax = fmaxf(vmax, x[i]); }
    if (vmax < GROUP_MAX_EPS) {
        for (int i = 0; i < N; ++i) { L[i] = 0; }
        return 0.0f;
    }

    float iscale = nmax/vmax;
    for (int i = 0; i < N; ++i) { L[i] = nearest_int_cuda(iscale*x[i]); }

    float scale    = 1.0f/iscale;
    float best_mse = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float diff = x[i] - scale*L[i];
        best_mse += quant_weights[i]*diff*diff;
    }

    for (int is = -4; is <= 4; ++is) {
        if (is == 0) { continue; }
        const float iscale_is = (0.1f*is + nmax)/vmax;
        const float scale_is  = 1.0f/iscale_is;
        float mse = 0.0f;
        for (int i = 0; i < N; ++i) {
            int l = nearest_int_cuda(iscale_is*x[i]);
            l = min(nmax, l);
            const float diff = x[i] - scale_is*l;
            mse += quant_weights[i]*diff*diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale   = iscale_is;
        }
    }

    float sumlx = 0.0f;
    float suml2 = 0.0f;
    for (int i = 0; i < N; ++i) {
        int l = nearest_int_cuda(iscale*x[i]);
        l = min(nmax, l);
        L[i] = l;
        const float w = quant_weights[i];
        sumlx += w*x[i]*l;
        suml2 += w*l*l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < N; ++i) {
            const float w = quant_weights[i];
            float slx = sumlx - w*x[i]*L[i];
            float sl2 = suml2 - w*L[i]*L[i];
            if (slx > 0.0f && sl2 > 0.0f) {
                int new_l = nearest_int_cuda(x[i]*sl2/slx);
                new_l = min(nmax, new_l);
                if (new_l != L[i]) {
                    slx += w*x[i]*new_l;
                    sl2 += w*new_l*new_l;
                    if (slx*slx*suml2 > sumlx*sumlx*sl2) {
                        L[i] = new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) { break; }
    }
    return suml2 > 0.0f ? sumlx/suml2 : 0.0f;
}

// ggml-quants.c get_scale_min_k4()
static __device__ __forceinline__ void get_scale_min_k4_cuda(
        int j, const uint8_t * __restrict__ q, uint8_t * __restrict__ d, uint8_t * __restrict__ m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// ---------------------------------------------------------------- q4_K

// shared tail: re-derive L from the packed scales, then pack into qs
static __device__ void q4_k_finish_cuda(const float * __restrict__ x, block_q4_K * __restrict__ y, uint8_t * __restrict__ L) {
    uint8_t sc, m;
    for (int j = 0; j < QK_K/32; ++j) {
        get_scale_min_k4_cuda(j, y->scales, &sc, &m);
        const float d = __half2float(__low2half(y->dm))*sc;
        if (!d) { continue; }
        const float dm = __half2float(__high2half(y->dm))*m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = nearest_int_cuda((x[32*j + ii] + dm)/d);
            l = max(0, min(15, l));
            L[32*j + ii] = l;
        }
    }
    uint8_t * q = y->qs;
    for (int j = 0; j < QK_K; j += 64) {
        for (int l = 0; l < 32; ++l) { q[l] = L[j + l] | (L[j + l + 32] << 4); }
        q += 32;
    }
}

// pack the 6-bit sub-block scales/mins into the 12-byte split layout
static __device__ __forceinline__ void q4_k_pack_scales_cuda(
        block_q4_K * __restrict__ y, const uint8_t * __restrict__ Ls, const uint8_t * __restrict__ Lm) {
    for (int j = 0; j < QK_K/32; ++j) {
        const uint8_t ls = Ls[j];
        const uint8_t lm = Lm[j];
        if (j < 4) {
            y->scales[j]     = ls;
            y->scales[j + 4] = lm;
        } else {
            y->scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            y->scales[j - 4] |= ((ls >> 4) << 6);
            y->scales[j - 0] |= ((lm >> 4) << 6);
        }
    }
}

// ggml-quants.c quantize_row_q4_K_ref()
static __global__ void quantize_q4_k_ref_cuda_kernel(
        const float * __restrict__ x, block_q4_K * __restrict__ y, const int64_t nsb) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q4_K *  yb = y + i;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K/32];
    float   scales[QK_K/32];

    float max_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < QK_K/32; ++j) {
        float sum_x2 = 0.0f;
        for (int l = 0; l < 32; ++l) { sum_x2 += xb[32*j + l]*xb[32*j + l]; }
        const float av_x = sqrtf(sum_x2/32);
        for (int l = 0; l < 32; ++l) { weights[l] = av_x + fabsf(xb[32*j + l]); }
        scales[j] = make_qkx2_quants_cuda<32>(15, xb + 32*j, weights, L + 32*j, &mins[j], Laux, -1.0f, 0.1f, 20, false);
        if (scales[j] > max_scale) { max_scale = scales[j]; }
        if (mins[j]   > max_min)   { max_min   = mins[j];   }
    }

    const float inv_scale = max_scale > 0.0f ? 63.0f/max_scale : 0.0f;
    const float inv_min   = max_min   > 0.0f ? 63.0f/max_min   : 0.0f;

    uint8_t Ls[QK_K/32];
    uint8_t Lm[QK_K/32];
    for (int j = 0; j < QK_K/32; ++j) {
        const uint8_t ls = nearest_int_cuda(inv_scale*scales[j]);   // narrowed before MIN, as in the C
        const uint8_t lm = nearest_int_cuda(inv_min*mins[j]);
        Ls[j] = ls < 63 ? ls : 63;
        Lm[j] = lm < 63 ? lm : 63;
    }
    q4_k_pack_scales_cuda(yb, Ls, Lm);

    yb->dm = __halves2half2(__float2half(max_scale/63.0f), __float2half(max_min/63.0f));

    q4_k_finish_cuda(xb, yb, L);
}

// ggml-quants.c quantize_row_q4_K_impl()
static __global__ void quantize_q4_k_impl_cuda_kernel(
        const float * __restrict__ x, block_q4_K * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q4_K *  yb = y + i;
    const int64_t sb = i % nsb_per_row;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    uint8_t Ls[QK_K/32];
    uint8_t Lm[QK_K/32];
    float   weights[32];
    float   sw[QK_K/32];
    float   mins[QK_K/32];
    float   scales[QK_K/32];

    float sum_x2 = 0.0f;
    for (int l = 0; l < QK_K; ++l) { sum_x2 += xb[l]*xb[l]; }
    const float sigma2 = 2.0f*sum_x2/QK_K;
    const float av_x   = sqrtf(sigma2);

    for (int j = 0; j < QK_K/32; ++j) {
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + 32*j;
            for (int l = 0; l < 32; ++l) { weights[l] = qw[l]*sqrtf(sigma2 + xb[32*j + l]*xb[32*j + l]); }
        } else {
            for (int l = 0; l < 32; ++l) { weights[l] = av_x + fabsf(xb[32*j + l]); }
        }
        float sumw = 0.0f;
        for (int l = 0; l < 32; ++l) { sumw += weights[l]; }
        sw[j] = sumw;
        scales[j] = make_qkx3_quants_cuda<32>(15, xb + 32*j, weights, L + 32*j, &mins[j], Laux, -0.9f, 0.05f, 36, false);
    }

    const float d_block = make_qp_quants_cuda<QK_K/32>(63, scales, Ls, sw);
    const float m_block = make_qp_quants_cuda<QK_K/32>(63, mins,   Lm, sw);

    q4_k_pack_scales_cuda(yb, Ls, Lm);

    yb->dm = __halves2half2(__float2half(d_block), __float2half(m_block));

    q4_k_finish_cuda(xb, yb, L);
}

// ---------------------------------------------------------------- q5_K

// same shape as q4_K: 6-bit sub-block scales/mins, then a 5-bit tail
static __device__ __forceinline__ void q5_k_pack_scales_cuda(
        block_q5_K * __restrict__ y, const uint8_t * __restrict__ Ls, const uint8_t * __restrict__ Lm) {
    for (int j = 0; j < QK_K/32; ++j) {
        const uint8_t ls = Ls[j];
        const uint8_t lm = Lm[j];
        if (j < 4) {
            y->scales[j]     = ls;
            y->scales[j + 4] = lm;
        } else {
            y->scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            y->scales[j - 4] |= ((ls >> 4) << 6);
            y->scales[j - 0] |= ((lm >> 4) << 6);
        }
    }
}

static __device__ void q5_k_finish_cuda(const float * __restrict__ x, block_q5_K * __restrict__ y, uint8_t * __restrict__ L) {
    uint8_t sc, m;
    for (int j = 0; j < QK_K/32; ++j) {
        get_scale_min_k4_cuda(j, y->scales, &sc, &m);
        const float d = __half2float(__low2half(y->dm))*sc;
        if (!d) { continue; }
        const float dm = __half2float(__high2half(y->dm))*m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = nearest_int_cuda((x[32*j + ii] + dm)/d);
            l = max(0, min(31, l));
            L[32*j + ii] = l;
        }
    }

    uint8_t * qh = y->qh;
    uint8_t * ql = y->qs;
    for (int j = 0; j < QK_K/8; ++j) { qh[j] = 0; }

    uint8_t m1 = 1, m2 = 2;
    for (int n = 0; n < QK_K; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];
            if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            int l2 = L[n + j + 32];
            if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            ql[j] = l1 | (l2 << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
        ql += 32;
    }
}

// ggml-quants.c quantize_row_q5_K_ref()
static __global__ void quantize_q5_k_ref_cuda_kernel(
        const float * __restrict__ x, block_q5_K * __restrict__ y, const int64_t nsb) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q5_K *  yb = y + i;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K/32];
    float   scales[QK_K/32];

    float max_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < QK_K/32; ++j) {
        float sum_x2 = 0.0f;
        for (int l = 0; l < 32; ++l) { sum_x2 += xb[32*j + l]*xb[32*j + l]; }
        const float av_x = sqrtf(sum_x2/32);
        for (int l = 0; l < 32; ++l) { weights[l] = av_x + fabsf(xb[32*j + l]); }
        scales[j] = make_qkx2_quants_cuda<32>(31, xb + 32*j, weights, L + 32*j, &mins[j], Laux, -0.5f, 0.1f, 15, false);
        if (scales[j] > max_scale) { max_scale = scales[j]; }
        if (mins[j]   > max_min)   { max_min   = mins[j];   }
    }

    const float inv_scale = max_scale > 0.0f ? 63.0f/max_scale : 0.0f;
    const float inv_min   = max_min   > 0.0f ? 63.0f/max_min   : 0.0f;

    uint8_t Ls[QK_K/32];
    uint8_t Lm[QK_K/32];
    for (int j = 0; j < QK_K/32; ++j) {
        const uint8_t ls = nearest_int_cuda(inv_scale*scales[j]);
        const uint8_t lm = nearest_int_cuda(inv_min*mins[j]);
        Ls[j] = ls < 63 ? ls : 63;
        Lm[j] = lm < 63 ? lm : 63;
    }
    q5_k_pack_scales_cuda(yb, Ls, Lm);

    yb->dm = __halves2half2(__float2half(max_scale/63.0f), __float2half(max_min/63.0f));

    q5_k_finish_cuda(xb, yb, L);
}

// ggml-quants.c quantize_row_q5_K_impl()
static __global__ void quantize_q5_k_impl_cuda_kernel(
        const float * __restrict__ x, block_q5_K * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q5_K *  yb = y + i;
    const int64_t sb = i % nsb_per_row;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    uint8_t Ls[QK_K/32];
    uint8_t Lm[QK_K/32];
    float   mins[QK_K/32];
    float   scales[QK_K/32];
    float   sw[QK_K/32];
    float   weights[32];

    float sum_x2 = 0.0f;
    for (int l = 0; l < QK_K; ++l) { sum_x2 += xb[l]*xb[l]; }
    const float sigma2 = 2.0f*sum_x2/QK_K;
    const float av_x   = sqrtf(sigma2);

    for (int j = 0; j < QK_K/32; ++j) {
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + 32*j;
            for (int l = 0; l < 32; ++l) { weights[l] = qw[l]*sqrtf(sigma2 + xb[32*j + l]*xb[32*j + l]); }
        } else {
            for (int l = 0; l < 32; ++l) { weights[l] = av_x + fabsf(xb[32*j + l]); }
        }
        float sumw = 0.0f;
        for (int l = 0; l < 32; ++l) { sumw += weights[l]; }
        sw[j] = sumw;
        scales[j] = make_qkx3_quants_cuda<32>(31, xb + 32*j, weights, L + 32*j, &mins[j], Laux, -0.9f, 0.05f, 36, false);
    }

    const float d_block = make_qp_quants_cuda<QK_K/32>(63, scales, Ls, sw);
    const float m_block = make_qp_quants_cuda<QK_K/32>(63, mins,   Lm, sw);

    for (int j = 0; j < QK_K/32; ++j) {
        Ls[j] = Ls[j] < 63 ? Ls[j] : 63;
        Lm[j] = Lm[j] < 63 ? Lm[j] : 63;
    }
    q5_k_pack_scales_cuda(yb, Ls, Lm);

    yb->dm = __halves2half2(__float2half(d_block), __float2half(m_block));

    q5_k_finish_cuda(xb, yb, L);
}

// ---------------------------------------------------------------- q2_K

// shared tail of both q2_K paths: requantize against the 4-bit scales, then pack
static __device__ void q2_k_finish_cuda(const float * __restrict__ x, block_q2_K * __restrict__ y, uint8_t * __restrict__ L) {
    const float dm = __half2float(__low2half(y->dm));
    const float mm = __half2float(__high2half(y->dm));
    for (int j = 0; j < QK_K/16; ++j) {
        const float d = dm*(y->scales[j] & 0xF);
        if (!d) { continue; }
        const float m = mm*(y->scales[j] >> 4);
        for (int ii = 0; ii < 16; ++ii) {
            int l = nearest_int_cuda((x[16*j + ii] + m)/d);
            l = max(0, min(3, l));
            L[16*j + ii] = l;
        }
    }
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; ++l) {
            y->qs[j/4 + l] = L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6);
        }
    }
}

// ggml-quants.c quantize_row_q2_K_ref()
static __global__ void quantize_q2_k_ref_cuda_kernel(
        const float * __restrict__ x, block_q2_K * __restrict__ y, const int64_t nsb) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q2_K *  yb = y + i;

    uint8_t L[QK_K];
    uint8_t Laux[16];
    float   weights[16];
    float   mins[QK_K/16];
    float   scales[QK_K/16];

    const float q4scale = 15.0f;

    float max_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < QK_K/16; ++j) {
        for (int l = 0; l < 16; ++l) { weights[l] = fabsf(xb[16*j + l]); }
        scales[j] = make_qkx2_quants_cuda<16>(3, xb + 16*j, weights, L + 16*j, &mins[j], Laux, -0.5f, 0.1f, 15, true);
        if (scales[j] > max_scale) { max_scale = scales[j]; }
        if (mins[j]   > max_min)   { max_min   = mins[j];   }
    }

    half hd, hm;
    if (max_scale > 0.0f) {
        const float iscale = q4scale/max_scale;
        for (int j = 0; j < QK_K/16; ++j) {
            const int l = nearest_int_cuda(iscale*scales[j]);
            yb->scales[j] = l;
        }
        hd = __float2half(max_scale/q4scale);
    } else {
        for (int j = 0; j < QK_K/16; ++j) { yb->scales[j] = 0; }
        hd = __float2half(0.0f);
    }
    if (max_min > 0.0f) {
        const float iscale = q4scale/max_min;
        for (int j = 0; j < QK_K/16; ++j) {
            const int l = nearest_int_cuda(iscale*mins[j]);
            yb->scales[j] |= (l << 4);
        }
        hm = __float2half(max_min/q4scale);
    } else {
        hm = __float2half(0.0f);
    }
    yb->dm = __halves2half2(hd, hm);

    q2_k_finish_cuda(xb, yb, L);
}

// ggml-quants.c quantize_row_q2_K_impl(); an imatrix is required
static __global__ void quantize_q2_k_impl_cuda_kernel(
        const float * __restrict__ x, block_q2_K * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const float * xb = x + i*QK_K;
    block_q2_K *  yb = y + i;
    const int64_t sb = i % nsb_per_row;

    uint8_t L[QK_K];
    uint8_t Laux[16];
    float   mins[QK_K/16];
    float   scales[QK_K/16];
    float   sw[QK_K/16];
    float   weight[16];
    uint8_t Ls[QK_K/16], Lm[QK_K/16];

    for (int j = 0; j < QK_K/16; ++j) { sw[j] = 0.0f; }

    float sumx2 = 0.0f;
    for (int j = 0; j < QK_K; ++j) { sumx2 += xb[j]*xb[j]; }
    const float sigma2 = sumx2/QK_K;

    for (int j = 0; j < QK_K/16; ++j) {
        const float * qw = quant_weights + QK_K*sb + 16*j;
        for (int l = 0; l < 16; ++l) { weight[l] = qw[l]*sqrtf(sigma2 + xb[16*j + l]*xb[16*j + l]); }
        for (int l = 0; l < QK_K/16; ++l) { sw[j] += weight[l]; }
        scales[j] = make_qkx3_quants_cuda<16>(3, xb + 16*j, weight, L + 16*j, &mins[j], Laux, -0.9f, 0.05f, 36, false);
    }

    const float d_block = make_qp_quants_cuda<QK_K/16>(15, scales, Ls, sw);
    const float m_block = make_qp_quants_cuda<QK_K/16>(15, mins,   Lm, sw);

    yb->dm = __halves2half2(__float2half(d_block), __float2half(m_block));

    for (int j = 0; j < QK_K/16; ++j) {
        yb->scales[j] = Ls[j] | (Lm[j] << 4);
    }

    q2_k_finish_cuda(xb, yb, L);
}

// ---------------------------------------------------------------- mxfp4

// ggml-impl.h ggml_e8m0_to_fp32_half()
static __device__ __forceinline__ float e8m0_to_fp32_half_cuda(uint8_t x) {
    const uint32_t bits = x < 2 ? (uint32_t) (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    return __uint_as_float(bits);
}

// ggml-quants.c best_index_mxfp4()
static __device__ __forceinline__ int best_index_mxfp4_cuda(float x, float e) {
    int   best_index = 0;
    float best_err   = fabsf(kvalues_mxfp4[0]*e - x);
    for (int i = 1; i < 16; ++i) {
        const float err = fabsf(kvalues_mxfp4[i]*e - x);
        if (err < best_err) {
            best_index = i;
            best_err   = err;
        }
    }
    return best_index;
}

// ggml-quants.c quantize_row_mxfp4_ref(); quantize_mxfp4() ignores the imatrix
static __global__ void quantize_mxfp4_cuda_kernel(
        const float * __restrict__ x, block_mxfp4 * __restrict__ y, const int64_t nblocks) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) { return; }

    const float * xb = x + i*QK_MXFP4;

    float amax = 0.0f;
    for (int j = 0; j < QK_MXFP4; ++j) {
        amax = fmaxf(amax, fabsf(xb[j]));
    }

    const uint8_t e = amax > 0.0f ? (uint8_t) (floorf(log2f(amax)) - 2 + 127) : 0;
    const float   d = e8m0_to_fp32_half_cuda(e);

    y[i].e = e;

    for (int j = 0; j < QK_MXFP4/2; ++j) {
        const uint8_t x0 = best_index_mxfp4_cuda(xb[j],               d);
        const uint8_t x1 = best_index_mxfp4_cuda(xb[QK_MXFP4/2 + j],  d);
        y[i].qs[j] = x0 | (x1 << 4);
    }
}

// ---------------------------------------------------------------- iq4_nl / iq4_xs

// ggml-quants.c best_index_int8()
static __device__ __forceinline__ int best_index_int8_cuda(int n, const int8_t * __restrict__ val, float x) {
    if (x <= val[0])     { return 0;     }
    if (x >= val[n - 1]) { return n - 1; }
    int ml = 0, mu = n - 1;
    while (mu - ml > 1) {
        const int mav = (ml + mu)/2;
        if (x < val[mav]) { mu = mav; } else { ml = mav; }
    }
    return x - val[mu - 1] < val[mu] - x ? mu - 1 : mu;
}

// ggml-quants.c quantize_row_iq4_nl_impl(); SUPER/BLOCK pick iq4_nl (32/32) or iq4_xs (256/32)
template <int SUPER, int BLOCK>
static __device__ void quantize_iq4_nl_impl_cuda(
        const float * __restrict__ x, half * dh, uint8_t * q4,
        uint16_t * scales_h, uint8_t * scales_l, float * scales,
        const int8_t * __restrict__ values, const float * __restrict__ quant_weights, const int ntry) {

    float weight[BLOCK];
    uint8_t L[SUPER];

    float sigma2 = 0.0f;
    for (int j = 0; j < SUPER; ++j) { sigma2 += x[j]*x[j]; }
    sigma2 *= 2.0f/SUPER;

    for (int j = 0; j < SUPER/2; ++j) { q4[j] = 0; }
    dh[0] = __float2half(0.0f);

    float max_scale  = 0.0f;
    float amax_scale = 0.0f;

    for (int ib = 0; ib < SUPER/BLOCK; ++ib) {
        const float * xb = x + ib*BLOCK;
        uint8_t *     Lb = L + ib*BLOCK;
        if (quant_weights) {
            const float * qw = quant_weights + ib*BLOCK;
            for (int j = 0; j < BLOCK; ++j) { weight[j] = qw[j]*sqrtf(sigma2 + xb[j]*xb[j]); }
        } else {
            for (int j = 0; j < BLOCK; ++j) { weight[j] = xb[j]*xb[j]; }
        }

        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < BLOCK; ++j) {
            const float ax = fabsf(xb[j]);
            if (ax > amax) { amax = ax; vmax = xb[j]; }
        }
        if (amax < GROUP_MAX_EPS) {
            scales[ib] = 0.0f;
            continue;
        }

        float d  = ntry > 0 ? -vmax/values[0] : vmax/values[0];
        float id = 1.0f/d;
        float sumqx = 0.0f, sumq2 = 0.0f;
        for (int j = 0; j < BLOCK; ++j) {
            const float al = id*xb[j];
            const int   l  = best_index_int8_cuda(16, values, al);
            Lb[j] = l;
            const float q = values[l];
            const float w = weight[j];
            sumqx += w*q*xb[j];
            sumq2 += w*q*q;
        }
        d = sumq2 > 0.0f ? sumqx/sumq2 : 0.0f;
        float best = d*sumqx;

        for (int itry = -ntry; itry <= ntry; ++itry) {
            id = (itry + values[0])/vmax;
            sumqx = sumq2 = 0.0f;
            for (int j = 0; j < BLOCK; ++j) {
                const float al = id*xb[j];
                const int   l  = best_index_int8_cuda(16, values, al);
                const float q  = values[l];
                const float w  = weight[j];
                sumqx += w*q*xb[j];
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f && sumqx*sumqx > best*sumq2) {
                d    = sumqx/sumq2;
                best = d*sumqx;
            }
        }

        scales[ib] = d;
        const float abs_d = fabsf(d);
        if (abs_d > amax_scale) { amax_scale = abs_d; max_scale = d; }
    }

    if (SUPER/BLOCK > 1) {
        const int nb = SUPER/BLOCK;
        for (int j = 0; j < (nb + 7)/8; ++j) { scales_h[j] = 0; }
        const float d = -max_scale/32;
        dh[0] = __float2half(d);
        const float id = d ? 1.0f/d : 0.0f;
        for (int ib = 0; ib < SUPER/BLOCK; ++ib) {
            int l = nearest_int_cuda(id*scales[ib]);
            l = max(-32, min(31, l));
            const float dl  = d*l;
            const float idl = dl ? 1.0f/dl : 0.0f;
            uint8_t *     Lb = L + ib*BLOCK;
            const float * xb = x + ib*BLOCK;
            for (int j = 0; j < BLOCK; ++j) {
                Lb[j] = best_index_int8_cuda(16, values, idl*xb[j]);
            }
            l += 32;
            const uint8_t l_l = l & 0xf;
            const uint8_t l_h = l >> 4;
            if (ib%2 == 0) { scales_l[ib/2]  = l_l;        }
            else           { scales_l[ib/2] |= (l_l << 4); }
            scales_h[ib/8] |= (l_h << 2*(ib%8));
        }
    } else {
        dh[0] = __float2half(scales[0]);
        if (ntry > 0) {
            const float id = scales[0] ? 1.0f/scales[0] : 0.0f;
            for (int j = 0; j < SUPER; ++j) {
                L[j] = best_index_int8_cuda(16, values, id*x[j]);
            }
        }
    }

    for (int i = 0; i < SUPER/32; ++i) {
        for (int j = 0; j < 16; ++j) {
            q4[16*i + j] = L[32*i + j] | (L[32*i + 16 + j] << 4);
        }
    }
}

static __global__ void quantize_iq4_nl_cuda_kernel(
        const float * __restrict__ x, block_iq4_nl * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nblocks, const int64_t nb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) { return; }

    const int64_t ib = i % nb_per_row;
    const float * qw = quant_weights ? quant_weights + QK4_NL*ib : nullptr;

    uint16_t unused_h;
    float    scale;
    quantize_iq4_nl_impl_cuda<QK4_NL, 32>(
        x + i*QK4_NL, &y[i].d, y[i].qs, &unused_h, nullptr, &scale, kvalues_iq4nl, qw, 7);
}

static __global__ void quantize_iq4_xs_cuda_kernel(
        const float * __restrict__ x, block_iq4_xs * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nsb) { return; }

    const int64_t sb = i % nsb_per_row;
    const float * qw = quant_weights ? quant_weights + QK_K*sb : nullptr;

    float scales[QK_K/32];
    quantize_iq4_nl_impl_cuda<QK_K, 32>(
        x + i*QK_K, &y[i].d, y[i].qs, &y[i].scales_h, y[i].scales_l, scales, kvalues_iq4nl, qw, 7);
}

// ---------------------------------------------------------------- IQ lookup tables

// iq2xs_init_impl / iq3xs_init_impl build the grid, the index map and the
// neighbour lists on the host at runtime. Mirror them onto the device once per
// type; they are a few hundred KiB each and live for the process.
struct iq_tables_dev {
    void *     grid  = nullptr;
    int *      map   = nullptr;
    uint16_t * neigh = nullptr;
};

#define QW_MAX_DEVICES 16

// one copy per device: a kernel can only read the tables on the device it runs on
static iq_tables_dev g_iq_tables[GGML_TYPE_COUNT][QW_MAX_DEVICES];
static std::mutex    g_iq_tables_mutex;

// the caller must already have this device current
static bool iq_tables_get(enum ggml_type type, int device, iq_tables_dev & out) {
    std::lock_guard<std::mutex> lock(g_iq_tables_mutex);

    if (device < 0 || device >= QW_MAX_DEVICES) {
        return false;
    }

    iq_tables_dev & e = g_iq_tables[type][device];
    if (e.grid) {
        out = e;
        return true;
    }

    ggml_quantize_init(type);   // no-op if the host tables already exist

    int grid_size = 0, map_size = 0, nneigh = 0;
    const int *      hmap   = nullptr;
    const uint16_t * hneigh = nullptr;
    const void *     hgrid  = nullptr;
    size_t           gsz    = 0;

    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            hgrid = ggml_iq2_tables(type, &grid_size, &map_size, &nneigh, &hmap, &hneigh);
            gsz   = sizeof(uint64_t);
            break;
        case GGML_TYPE_IQ3_XXS:
            hgrid = ggml_iq3_tables(256, &grid_size, &map_size, &nneigh, &hmap, &hneigh);
            gsz   = sizeof(uint32_t);
            break;
        case GGML_TYPE_IQ3_S:
            hgrid = ggml_iq3_tables(512, &grid_size, &map_size, &nneigh, &hmap, &hneigh);
            gsz   = sizeof(uint32_t);
            break;
        default:
            return false;
    }

    if (!hgrid || !hmap || !hneigh || nneigh <= 0) {
        return false;
    }

    iq_tables_dev t;
    bool ok = cudaMalloc(&t.grid, grid_size*gsz) == cudaSuccess
           && cudaMalloc((void **) &t.map,   map_size*sizeof(int))      == cudaSuccess
           && cudaMalloc((void **) &t.neigh, nneigh*sizeof(uint16_t))   == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(t.grid,  hgrid,  grid_size*gsz,            cudaMemcpyHostToDevice) == cudaSuccess
          && cudaMemcpy(t.map,   hmap,   map_size*sizeof(int),     cudaMemcpyHostToDevice) == cudaSuccess
          && cudaMemcpy(t.neigh, hneigh, nneigh*sizeof(uint16_t),  cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (!ok) {
        cudaFree(t.grid);
        cudaFree(t.map);
        cudaFree(t.neigh);
        return false;
    }

    e   = t;
    out = t;
    return true;
}

// ggml-quants.c iq2_find_best_neighbour()
static __device__ int iq2_find_best_neighbour_cuda(
        const uint16_t * __restrict__ neighbours, const uint64_t * __restrict__ grid,
        const float * __restrict__ xval, const float * __restrict__ weight, float scale, int8_t * __restrict__ L) {

    const int num_neighbors = neighbours[0];
    float best_d2    = INFINITY;
    int   grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *) (grid + neighbours[j]);
        float d2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float q    = pg[i];
            const float diff = scale*q - xval[i];
            d2 += weight[i]*diff*diff;
        }
        if (d2 < best_d2) { best_d2 = d2; grid_index = neighbours[j]; }
    }
    const int8_t * pg = (const int8_t *) (grid + grid_index);
    for (int i = 0; i < 8; ++i) { L[i] = (pg[i] - 1)/2; }
    return grid_index;
}

// ---------------------------------------------------------------- iq2_xxs

// ggml-quants.c quantize_row_iq2_xxs_impl(); an imatrix is required
static __global__ void quantize_iq2_xxs_cuda_kernel(
        const float * __restrict__ x, block_iq2_xxs * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint64_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int kMaxQ = 3;

    const float *   xbl = x + ibl*QK_K;
    block_iq2_xxs * yb  = y + ibl;
    const int64_t   sb  = ibl % nsb_per_row;

    float    scales[QK_K/32];
    float    weight[32];
    float    xval[32];
    int8_t   L[32];
    int8_t   Laux[32];
    float    waux[32];
    uint8_t  block_signs[4];
    uint32_t q2[2*(QK_K/32)];

    yb->d = __float2half(0.0f);
    for (int i = 0; i < 2*(QK_K/32); ++i) { q2[i] = 0; }

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = sumx2/QK_K;

    for (int ib = 0; ib < QK_K/32; ++ib) {
        const float * xb = xbl + 32*ib;
        const float * qw = quant_weights + QK_K*sb + 32*ib;
        for (int i = 0; i < 32; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        for (int i = 0; i < 32; ++i) { waux[i]   = sqrtf(weight[i]); }

        for (int k = 0; k < 4; ++k) {
            int     nflip = 0;
            uint8_t sgn   = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8*k + i] >= 0.0f) {
                    xval[8*k + i] = xb[8*k + i];
                } else {
                    xval[8*k + i] = -xb[8*k + i];
                    ++nflip;
                    sgn |= (1 << i);
                }
            }
            if (nflip%2) {
                int   imin = 0;
                float vmin = weight[8*k + imin]*xb[8*k + imin]*xb[8*k + imin];
                for (int i = 1; i < 8; ++i) {
                    const float ax = weight[8*k + i]*xb[8*k + i]*xb[8*k + i];
                    if (ax < vmin) { vmin = ax; imin = i; }
                }
                xval[8*k + imin] = -xval[8*k + imin];
                sgn ^= (1 << imin);
            }
            block_signs[k] = sgn & 127;
        }

        float vmax = xval[0];
        for (int i = 1; i < 32; ++i) { vmax = fmaxf(vmax, xval[i]); }
        if (vmax < GROUP_MAX_EPS) {
            scales[ib] = 0.0f;
            for (int i = 0; i < 32; ++i) { L[i] = 0; }
            continue;
        }

        float scale = make_qp_quants_cuda<32>(kMaxQ + 1, xval, (uint8_t *) L, weight);
        const float eff_max = scale*kMaxQ;
        if (eff_max <= 0.0f) {
            scales[ib] = 0.0f;
            for (int i = 0; i < 32; ++i) { L[i] = 0; }
            continue;
        }

        float best = 0.0f;
        for (int is = -6; is <= 6; ++is) {
            const float id         = (2*kMaxQ - 1 + is*0.1f)/eff_max;
            const float this_scale = 1.0f/id;
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 8; ++i) {
                    const int l = nearest_int_cuda(0.5f*(id*xval[8*k + i] - 1));
                    Laux[8*k + i] = max(0, min(kMaxQ - 1, l));
                }
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) { u |= (Laux[8*k + i] << 2*i); }
                int grid_index = kmap[u];
                if (grid_index < 0) {
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq2_find_best_neighbour_cuda(neighbours, kgrid, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = 2*Laux[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f && sumqx*sumqx > best*sumq2) {
                scale = sumqx/sumq2;
                best  = scale*sumqx;
                for (int i = 0; i < 32; ++i) { L[i] = Laux[i]; }
            }
        }

        if (scale > 0.0f) {
            const float id = 1.0f/scale;
            for (int k = 0; k < 4; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = nearest_int_cuda(0.5f*(id*xval[8*k + i] - 1));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (l << 2*i);
                }
                int grid_index = kmap[u];
                if (grid_index < 0) {
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq2_find_best_neighbour_cuda(neighbours, kgrid, xval + 8*k, waux + 8*k, scale, L + 8*k);
                }
                const int8_t * pg = (const int8_t *) (kgrid + grid_index);
                for (int i = 0; i < 8; ++i) { L[8*k + i] = (pg[i] - 1)/2; }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = 2*L[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f) { scale = sumqx/sumq2; }
        }

        if (scale < 0.0f) {
            // uints encode the scale, so flip it positive and flip the signs to match
            scale = -scale;
            for (int k = 0; k < 4; ++k) { block_signs[k] = (~block_signs[k]) & 127; }
        }

        for (int k = 0; k < 4; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) { u |= (L[8*k + i] << 2*i); }
            const int grid_index = kmap[u];
            if (grid_index < 0) { return; }   // off-grid; the CPU path aborts here
            q2[2*ib + 0] |= ((uint32_t) grid_index << 8*k);
            q2[2*ib + 1] |= ((uint32_t) block_signs[k] << 7*k);
        }
        scales[ib] = scale;
        max_scale  = fmaxf(max_scale, scale);
    }

    if (!max_scale) {
        for (int i = 0; i < QK_K/4; ++i) { ((uint8_t *) yb->qs)[i] = 0; }
        return;
    }

    const float d = max_scale/31;
    yb->d = __float2half(d);
    const float id = 1.0f/d;
    for (int ib = 0; ib < QK_K/32; ++ib) {
        int l = nearest_int_cuda(0.5f*(id*scales[ib] - 1));
        l = max(0, min(15, l));
        q2[2*ib + 1] |= ((uint32_t) l << 28);
    }
    for (int i = 0; i < QK_K/4; ++i) {
        ((uint8_t *) yb->qs)[i] = ((const uint8_t *) q2)[i];
    }
}

// ---------------------------------------------------------------- iq2_xs

// ggml-quants.c quantize_row_iq2_xs_impl(); an imatrix is required
static __global__ void quantize_iq2_xs_cuda_kernel(
        const float * __restrict__ x, block_iq2_xs * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint64_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int kMaxQ = 3;

    const float *  xbl = x + ibl*QK_K;
    block_iq2_xs * yb  = y + ibl;
    const int64_t  sb  = ibl % nsb_per_row;

    float    scales[QK_K/16];
    float    weight[16];
    float    xval[16];
    int8_t   L[16];
    int8_t   Laux[16];
    float    waux[16];
    bool     is_on_grid[2];
    bool     is_on_grid_aux[2];
    uint8_t  block_signs[2];
    uint16_t q2[2*(QK_K/16)];

    yb->d = __float2half(0.0f);
    for (int i = 0; i < 2*(QK_K/16); ++i) { q2[i] = 0; }
    for (int i = 0; i < QK_K/32; ++i) { yb->scales[i] = 0; }

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = sumx2/QK_K;

    for (int ib = 0; ib < QK_K/16; ++ib) {
        const float * xb = xbl + 16*ib;
        const float * qw = quant_weights + QK_K*sb + 16*ib;
        for (int i = 0; i < 16; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        for (int i = 0; i < 16; ++i) { waux[i]   = sqrtf(weight[i]); }

        for (int k = 0; k < 2; ++k) {
            int     nflip = 0;
            uint8_t sgn   = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8*k + i] >= 0.0f) {
                    xval[8*k + i] = xb[8*k + i];
                } else {
                    xval[8*k + i] = -xb[8*k + i];
                    ++nflip;
                    sgn |= (1 << i);
                }
            }
            if (nflip%2) {
                int   imin = 0;
                float vmin = weight[8*k + imin]*xb[8*k + imin]*xb[8*k + imin];
                for (int i = 1; i < 8; ++i) {
                    const float ax = weight[8*k + i]*xb[8*k + i]*xb[8*k + i];
                    if (ax < vmin) { vmin = ax; imin = i; }
                }
                xval[8*k + imin] = -xval[8*k + imin];
                sgn ^= (1 << imin);
            }
            block_signs[k] = sgn & 127;
        }

        float vmax = xval[0];
        for (int i = 1; i < 16; ++i) { vmax = fmaxf(vmax, xval[i]); }
        for (int i = 0; i < 16; ++i) { L[i] = 0; }
        if (vmax < GROUP_MAX_EPS) {
            scales[ib] = 0.0f;
            continue;
        }

        float best  = 0.0f;
        float scale = vmax/(2*kMaxQ - 1);
        is_on_grid[0] = is_on_grid[1] = true;

        for (int is = -9; is <= 9; ++is) {
            const float id         = (2*kMaxQ - 1 + is*0.1f)/vmax;
            const float this_scale = 1.0f/id;
            for (int k = 0; k < 2; ++k) {
                for (int i = 0; i < 8; ++i) {
                    const int l = nearest_int_cuda(0.5f*(id*xval[8*k + i] - 1));
                    Laux[8*k + i] = max(0, min(kMaxQ - 1, l));
                }
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) { u |= (Laux[8*k + i] << 2*i); }
                int grid_index = kmap[u];
                is_on_grid_aux[k] = true;
                if (grid_index < 0) {
                    is_on_grid_aux[k] = false;
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq2_find_best_neighbour_cuda(neighbours, kgrid, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = 2*Laux[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f && sumqx*sumqx > best*sumq2) {
                scale = sumqx/sumq2;
                best  = scale*sumqx;
                for (int i = 0; i < 16; ++i) { L[i] = Laux[i]; }
                for (int k = 0; k <  2; ++k) { is_on_grid[k] = is_on_grid_aux[k]; }
            }
        }

        int n_not_ongrid = 0;
        for (int k = 0; k < 2; ++k) { if (!is_on_grid[k]) { ++n_not_ongrid; } }
        if (n_not_ongrid > 0 && scale > 0.0f) {
            const float id = 1.0f/scale;
            for (int k = 0; k < 2; ++k) {
                if (is_on_grid[k]) { continue; }
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = nearest_int_cuda(0.5f*(id*xval[8*k + i] - 1));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (l << 2*i);
                    L[8*k + i] = l;
                }
                int grid_index = kmap[u];
                if (grid_index < 0) {
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq2_find_best_neighbour_cuda(neighbours, kgrid, xval + 8*k, waux + 8*k, scale, L + 8*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = 2*L[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f) { scale = sumqx/sumq2; }
        }

        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < 2; ++k) { block_signs[k] = (~block_signs[k]) & 127; }
        }

        for (int k = 0; k < 2; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) { u |= (L[8*k + i] << 2*i); }
            const int grid_index = kmap[u];
            if (grid_index < 0) { return; }   // off-grid; the CPU path aborts here
            q2[2*ib + k] = grid_index | (block_signs[k] << 9);
        }
        scales[ib] = scale;
        max_scale  = fmaxf(max_scale, scale);
    }

    if (!max_scale) {
        for (int i = 0; i < QK_K/4; ++i) { ((uint8_t *) yb->qs)[i] = 0; }
        return;
    }

    const float d = max_scale/31;
    yb->d = __float2half(d);
    const float id = 1.0f/d;
    for (int ib = 0; ib < QK_K/16; ++ib) {
        int l = nearest_int_cuda(0.5f*(id*scales[ib] - 1));
        l = max(0, min(15, l));
        if (ib%2 == 0) { yb->scales[ib/2]  = l;        }
        else           { yb->scales[ib/2] |= (l << 4); }
    }
    for (int i = 0; i < QK_K/4; ++i) {
        ((uint8_t *) yb->qs)[i] = ((const uint8_t *) q2)[i];
    }
}

// ---------------------------------------------------------------- iq3_xxs

// ggml-quants.c iq3_find_best_neighbour(); the iq3 grid packs 4 values per uint32
static __device__ int iq3_find_best_neighbour_cuda(
        const uint16_t * __restrict__ neighbours, const uint32_t * __restrict__ grid,
        const float * __restrict__ xval, const float * __restrict__ weight, float scale, int8_t * __restrict__ L) {

    const int num_neighbors = neighbours[0];
    float best_d2    = INFINITY;
    int   grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *) (grid + neighbours[j]);
        float d2 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float q    = pg[i];
            const float diff = scale*q - xval[i];
            d2 += weight[i]*diff*diff;
        }
        if (d2 < best_d2) { best_d2 = d2; grid_index = neighbours[j]; }
    }
    const int8_t * pg = (const int8_t *) (grid + grid_index);
    for (int i = 0; i < 4; ++i) { L[i] = (pg[i] - 1)/2; }
    return grid_index;
}

// ggml-quants.c quantize_row_iq3_xxs_impl(), grid_size == 256
static __global__ void quantize_iq3_xxs_cuda_kernel(
        const float * __restrict__ x, block_iq3_xxs * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint32_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int kMaxQ = 8;

    const float *   xbl = x + ibl*QK_K;
    block_iq3_xxs * yb  = y + ibl;
    const int64_t   sb  = ibl % nsb_per_row;

    float   scales[QK_K/32];
    float   weight[32];
    float   xval[32];
    int8_t  L[32];
    int8_t  Laux[32];
    float   waux[32];
    bool    is_on_grid[8];
    bool    is_on_grid_aux[8];
    uint8_t block_signs[8];
    uint8_t q3[3*(QK_K/8) + QK_K/32];

    uint32_t * scales_and_signs = (uint32_t *) (q3 + QK_K/4);

    yb->d = __float2half(0.0f);
    for (int i = 0; i < 3*QK_K/8 + QK_K/32; ++i) { q3[i] = 0; }

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = 2.0f*sumx2/QK_K;

    for (int ib = 0; ib < QK_K/32; ++ib) {
        const float * xb = xbl + 32*ib;
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + 32*ib;
            for (int i = 0; i < 32; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        } else {
            for (int i = 0; i < 32; ++i) { weight[i] = xb[i]*xb[i]; }
        }
        for (int i = 0; i < 32; ++i) { waux[i] = sqrtf(weight[i]); }

        for (int k = 0; k < 4; ++k) {
            int     nflip = 0;
            uint8_t sgn   = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8*k + i] >= 0.0f) {
                    xval[8*k + i] = xb[8*k + i];
                } else {
                    xval[8*k + i] = -xb[8*k + i];
                    ++nflip;
                    sgn |= (1 << i);
                }
            }
            if (nflip%2) {
                int   imin = 0;
                float vmin = weight[8*k + imin]*xb[8*k + imin]*xb[8*k + imin];
                for (int i = 1; i < 8; ++i) {
                    const float ax = weight[8*k + i]*xb[8*k + i]*xb[8*k + i];
                    if (ax < vmin) { vmin = ax; imin = i; }
                }
                xval[8*k + imin] = -xval[8*k + imin];
                sgn ^= (1 << imin);
            }
            block_signs[k] = sgn & 127;
        }

        float vmax = xval[0];
        for (int i = 1; i < 32; ++i) { vmax = fmaxf(vmax, xval[i]); }
        for (int i = 0; i < 32; ++i) { L[i] = 0; }
        if (vmax < GROUP_MAX_EPS_IQ3_XXS) {
            scales[ib] = 0.0f;
            continue;
        }

        float best  = 0.0f;
        float scale = vmax/(2*kMaxQ - 1);
        for (int k = 0; k < 8; ++k) { is_on_grid[k] = true; }

        for (int is = -15; is <= 15; ++is) {
            const float id         = (2*kMaxQ - 1 + is*0.2f)/vmax;
            const float this_scale = 1.0f/id;
            for (int k = 0; k < 8; ++k) {
                for (int i = 0; i < 4; ++i) {
                    const int l = nearest_int_cuda(0.5f*(id*xval[4*k + i] - 1));
                    Laux[4*k + i] = max(0, min(kMaxQ - 1, l));
                }
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) { u |= (Laux[4*k + i] << 3*i); }
                int grid_index = kmap[u];
                is_on_grid_aux[k] = true;
                if (grid_index < 0) {
                    is_on_grid_aux[k] = false;
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq3_find_best_neighbour_cuda(neighbours, kgrid, xval + 4*k, waux + 4*k, this_scale, Laux + 4*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = 2*Laux[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f && sumqx*sumqx > best*sumq2) {
                scale = sumqx/sumq2;
                best  = scale*sumqx;
                for (int i = 0; i < 32; ++i) { L[i] = Laux[i]; }
                for (int k = 0; k <  8; ++k) { is_on_grid[k] = is_on_grid_aux[k]; }
            }
        }

        int n_not_ongrid = 0;
        for (int k = 0; k < 8; ++k) { if (!is_on_grid[k]) { ++n_not_ongrid; } }
        if (n_not_ongrid > 0 && scale > 0.0f) {
            const float id = 1.0f/scale;
            for (int k = 0; k < 8; ++k) {
                if (is_on_grid[k]) { continue; }
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) {
                    int l = nearest_int_cuda(0.5f*(id*xval[4*k + i] - 1));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (l << 3*i);
                }
                int grid_index = kmap[u];
                if (grid_index < 0) {
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq3_find_best_neighbour_cuda(neighbours, kgrid, xval + 4*k, waux + 4*k, scale, L + 4*k);
                }
                const int8_t * pg = (const int8_t *) (kgrid + grid_index);
                for (int i = 0; i < 4; ++i) { L[4*k + i] = (pg[i] - 1)/2; }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = 2*L[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f) { scale = sumqx/sumq2; }
        }

        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < 4; ++k) { block_signs[k] = (~block_signs[k]) & 127; }
        }

        for (int k = 0; k < 8; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 4; ++i) { u |= (L[4*k + i] << 3*i); }
            const int grid_index = kmap[u];
            if (grid_index < 0) { return; }   // off-grid; the CPU path aborts here
            q3[8*ib + k] = grid_index;
        }
        scales_and_signs[ib] = block_signs[0] | (block_signs[1] << 7) | (block_signs[2] << 14) | (block_signs[3] << 21);
        scales[ib] = scale;
        max_scale  = fmaxf(max_scale, scale);
    }

    const int quant_size = (int) (sizeof(block_iq3_xxs) - sizeof(half));

    if (!max_scale) {
        for (int i = 0; i < quant_size; ++i) { yb->qs[i] = 0; }
        return;
    }

    const float d = max_scale/31;
    yb->d = __float2half(d*1.0125f);   // small improvement via this fudge factor
    const float id = 1.0f/d;
    for (int ib = 0; ib < QK_K/32; ++ib) {
        int l = nearest_int_cuda(0.5f*(id*scales[ib] - 1));
        l = max(0, min(15, l));
        scales_and_signs[ib] |= ((uint32_t) l << 28);
    }
    for (int i = 0; i < quant_size; ++i) { yb->qs[i] = q3[i]; }
}

// ---------------------------------------------------------------- iq2_s

// ggml-quants.c quantize_row_iq2_s_impl()
static __global__ void quantize_iq2_s_cuda_kernel(
        const float * __restrict__ x, block_iq2_s * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint64_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int kMaxQ = 3;

    const float * xbl = x + ibl*QK_K;
    block_iq2_s * yb  = y + ibl;
    const int64_t sb  = ibl % nsb_per_row;

    float   scales[QK_K/16];
    float   weight[16];
    float   xval[16];
    int8_t  L[16];
    int8_t  Laux[16];
    float   waux[16];
    bool    is_on_grid[2];
    bool    is_on_grid_aux[2];
    uint8_t block_signs[2];

    {   // memset(&y[ibl], 0, sizeof(block_iq2_s))
        uint8_t * raw = (uint8_t *) yb;
        for (int i = 0; i < (int) sizeof(block_iq2_s); ++i) { raw[i] = 0; }
    }
    yb->d = __float2half(0.0f);

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = 2.0f*sumx2/QK_K;

    for (int ib = 0; ib < QK_K/16; ++ib) {
        const float * xb = xbl + 16*ib;
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + 16*ib;
            for (int i = 0; i < 16; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        } else {
            for (int i = 0; i < 16; ++i) { weight[i] = 0.25f*sigma2 + xb[i]*xb[i]; }
        }
        for (int i = 0; i < 16; ++i) { waux[i] = sqrtf(weight[i]); }

        for (int k = 0; k < 2; ++k) {
            uint8_t sgn = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8*k + i] >= 0.0f) {
                    xval[8*k + i] = xb[8*k + i];
                } else {
                    xval[8*k + i] = -xb[8*k + i];
                    sgn |= (1 << i);
                }
            }
            block_signs[k] = sgn;
        }

        float vmax = xval[0];
        for (int i = 1; i < 16; ++i) { vmax = fmaxf(vmax, xval[i]); }
        for (int i = 0; i < 16; ++i) { L[i] = 0; }
        if (vmax < GROUP_MAX_EPS_IQ2_S) {
            scales[ib] = 0.0f;
            continue;
        }

        float best  = 0.0f;
        float scale = vmax/(2*kMaxQ - 1);
        is_on_grid[0] = is_on_grid[1] = true;

        for (int is = -9; is <= 9; ++is) {
            const float id         = (2*kMaxQ - 1 + is*0.1f)/vmax;
            const float this_scale = 1.0f/id;
            for (int k = 0; k < 2; ++k) {
                for (int i = 0; i < 8; ++i) {
                    const int l = nearest_int_cuda(0.5f*(id*xval[8*k + i] - 1));
                    Laux[8*k + i] = max(0, min(kMaxQ - 1, l));
                }
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) { u |= (Laux[8*k + i] << 2*i); }
                int grid_index = kmap[u];
                is_on_grid_aux[k] = true;
                if (grid_index < 0) {
                    is_on_grid_aux[k] = false;
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq2_find_best_neighbour_cuda(neighbours, kgrid, xval + 8*k, waux + 8*k, this_scale, Laux + 8*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = 2*Laux[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f && sumqx*sumqx > best*sumq2) {
                scale = sumqx/sumq2;
                best  = scale*sumqx;
                for (int i = 0; i < 16; ++i) { L[i] = Laux[i]; }
                for (int k = 0; k <  2; ++k) { is_on_grid[k] = is_on_grid_aux[k]; }
            }
        }

        int n_not_ongrid = 0;
        for (int k = 0; k < 2; ++k) { if (!is_on_grid[k]) { ++n_not_ongrid; } }
        if (n_not_ongrid > 0 && scale > 0.0f) {
            const float id = 1.0f/scale;
            for (int k = 0; k < 2; ++k) {
                if (is_on_grid[k]) { continue; }
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = nearest_int_cuda(0.5f*(id*xval[8*k + i] - 1));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (l << 2*i);
                    L[8*k + i] = l;
                }
                int grid_index = kmap[u];
                if (grid_index < 0) {
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq2_find_best_neighbour_cuda(neighbours, kgrid, xval + 8*k, waux + 8*k, scale, L + 8*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = 2*L[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f) { scale = sumqx/sumq2; }
        }

        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < 2; ++k) { block_signs[k] = ~block_signs[k]; }
        }

        for (int k = 0; k < 2; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) { u |= (L[8*k + i] << 2*i); }
            const int grid_index = kmap[u];
            if (grid_index < 0) { return; }   // off-grid; the CPU path aborts here
            const int i8 = 2*ib + k;
            yb->qs[i8]            = grid_index & 255;
            yb->qh[i8/4]         |= ((grid_index >> 8) << 2*(i8%4));
            yb->qs[QK_K/8 + i8]   = block_signs[k];
        }
        scales[ib] = scale;
        max_scale  = fmaxf(max_scale, scale);
    }

    if (!max_scale) { return; }

    const float d = max_scale/31;
    yb->d = __float2half(d*0.9875f);
    const float id = 1.0f/d;
    for (int ib = 0; ib < QK_K/16; ++ib) {
        int l = nearest_int_cuda(0.5f*(id*scales[ib] - 1));
        l = max(0, min(15, l));
        if (ib%2 == 0) { yb->scales[ib/2]  = l;        }
        else           { yb->scales[ib/2] |= (l << 4); }
    }
}

// ---------------------------------------------------------------- iq3_s

// ggml-quants.c quantize_row_iq3_s_impl(), block_size == IQ3S_BLOCK_SIZE (32).
// Note the differences from iq3_xxs: is_on_grid starts false, the second pass
// has no early-out, and the signs are not masked to 7 bits.
static __global__ void quantize_iq3_s_cuda_kernel(
        const float * __restrict__ x, block_iq3_s * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint32_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int kMaxQ      = 8;
    const int block_size = 32;
    const int bs4        = block_size/4;
    const int bs8        = block_size/8;

    const float * xbl = x + ibl*QK_K;
    block_iq3_s * yb  = y + ibl;
    const int64_t sb  = ibl % nsb_per_row;

    float   scales[QK_K/32];
    float   weight[32];
    float   xval[32];
    int8_t  L[32];
    int8_t  Laux[32];
    float   waux[32];
    bool    is_on_grid[8];
    bool    is_on_grid_aux[8];
    uint8_t block_signs[4];

    {   // memset(&y[ibl], 0, sizeof(block_iq3_s))
        uint8_t * raw = (uint8_t *) yb;
        for (int i = 0; i < (int) sizeof(block_iq3_s); ++i) { raw[i] = 0; }
    }
    yb->d = __float2half(0.0f);

    uint8_t * qs    = yb->qs;
    uint8_t * qh    = yb->qh;
    uint8_t * signs = yb->signs;

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = 2.0f*sumx2/QK_K;

    for (int ib = 0; ib < QK_K/block_size; ++ib) {
        const float * xb = xbl + block_size*ib;
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + block_size*ib;
            for (int i = 0; i < block_size; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        } else {
            for (int i = 0; i < block_size; ++i) { weight[i] = xb[i]*xb[i]; }
        }
        for (int i = 0; i < block_size; ++i) { waux[i] = sqrtf(weight[i]); }

        for (int k = 0; k < bs8; ++k) {
            uint8_t sgn = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8*k + i] >= 0.0f) {
                    xval[8*k + i] = xb[8*k + i];
                } else {
                    xval[8*k + i] = -xb[8*k + i];
                    sgn |= (1 << i);
                }
            }
            block_signs[k] = sgn;
        }

        float vmax = xval[0];
        for (int i = 1; i < block_size; ++i) { vmax = fmaxf(vmax, xval[i]); }
        for (int i = 0; i < block_size; ++i) { L[i] = 0; }
        if (!vmax) {
            scales[ib] = 0.0f;
            qs    += bs4;
            signs += bs8;
            continue;
        }

        float best  = 0.0f;
        float scale = vmax/(2*kMaxQ - 1);
        for (int k = 0; k < bs4; ++k) { is_on_grid[k] = false; }

        for (int is = -9; is <= 9; ++is) {
            const float id         = (2*kMaxQ - 1 + is*0.2f)/vmax;
            const float this_scale = 1.0f/id;
            for (int k = 0; k < bs4; ++k) {
                for (int i = 0; i < 4; ++i) {
                    const int l = nearest_int_cuda(0.5f*(id*xval[4*k + i] - 1));
                    Laux[4*k + i] = max(0, min(kMaxQ - 1, l));
                }
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) { u |= (Laux[4*k + i] << 3*i); }
                int grid_index = kmap[u];
                is_on_grid_aux[k] = true;
                if (grid_index < 0) {
                    is_on_grid_aux[k] = false;
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq3_find_best_neighbour_cuda(neighbours, kgrid, xval + 4*k, waux + 4*k, this_scale, Laux + 4*k);
                }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < block_size; ++i) {
                const float w = weight[i];
                const float q = 2*Laux[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f && sumqx*sumqx > best*sumq2) {
                scale = sumqx/sumq2;
                best  = scale*sumqx;
                for (int i = 0; i < block_size; ++i) { L[i] = Laux[i]; }
                for (int k = 0; k < bs4; ++k) { is_on_grid[k] = is_on_grid_aux[k]; }
            }
        }

        int n_not_ongrid = 0;
        for (int k = 0; k < bs4; ++k) { if (!is_on_grid[k]) { ++n_not_ongrid; } }
        if (n_not_ongrid > 0 && scale > 0.0f) {
            const float id = 1.0f/scale;
            for (int k = 0; k < bs4; ++k) {
                // the CPU has the is_on_grid early-out commented out here
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) {
                    int l = nearest_int_cuda(0.5f*(id*xval[4*k + i] - 1));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (l << 3*i);
                }
                int grid_index = kmap[u];
                if (grid_index < 0) {
                    const uint16_t * neighbours = kneigh - kmap[u] - 1;
                    grid_index = iq3_find_best_neighbour_cuda(neighbours, kgrid, xval + 4*k, waux + 4*k, scale, L + 4*k);
                }
                const int8_t * pg = (const int8_t *) (kgrid + grid_index);
                for (int i = 0; i < 4; ++i) { L[4*k + i] = (pg[i] - 1)/2; }
            }
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int i = 0; i < block_size; ++i) {
                const float w = weight[i];
                const float q = 2*L[i] + 1;
                sumqx += w*xval[i]*q;
                sumq2 += w*q*q;
            }
            if (sumq2 > 0.0f) { scale = sumqx/sumq2; }
        }

        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < bs8; ++k) { block_signs[k] = ~block_signs[k]; }
        }

        for (int k = 0; k < bs4; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 4; ++i) { u |= (L[4*k + i] << 3*i); }
            const int grid_index = kmap[u];
            if (grid_index < 0) { return; }   // off-grid; the CPU path aborts here
            qs[k] = grid_index & 255;
            qh[(ib*bs4 + k)/8] |= ((grid_index >> 8) << ((ib*bs4 + k)%8));
        }
        qs += bs4;
        for (int k = 0; k < bs8; ++k) { signs[k] = block_signs[k]; }
        signs += bs8;

        scales[ib] = scale;
        max_scale  = fmaxf(max_scale, scale);
    }

    if (!max_scale) { return; }

    const float d = max_scale/31;
    yb->d = __float2half(d*1.033f);
    const float id = 1.0f/d;
    for (int ib = 0; ib < QK_K/block_size; ib += 2) {
        int l1 = nearest_int_cuda(0.5f*(id*scales[ib + 0] - 1));
        l1 = max(0, min(15, l1));
        int l2 = nearest_int_cuda(0.5f*(id*scales[ib + 1] - 1));
        l2 = max(0, min(15, l2));
        yb->scales[ib/2] = l1 | (l2 << 4);
    }
}

// ---------------------------------------------------------------- iq1_s / iq1_m

// The CPU sorts the block with qsort() and a comparator that only looks at the
// value, so ties keep their original order (glibc uses a stable mergesort at
// this size). Insertion sort is stable, so equal values land the same way.
template <int N>
static __device__ void iq1_sort_stable_cuda(float * __restrict__ val, int * __restrict__ idx) {
    for (int i = 1; i < N; ++i) {
        const float v = val[i];
        const int   k = idx[i];
        int j = i - 1;
        while (j >= 0 && val[j] > v) {
            val[j + 1] = val[j];
            idx[j + 1] = idx[j];
            --j;
        }
        val[j + 1] = v;
        idx[j + 1] = k;
    }
}

// ggml-quants.c iq1_find_best_neighbour2()
static __device__ int iq1_find_best_neighbour2_cuda(
        const uint16_t * __restrict__ neighbours, const uint64_t * __restrict__ grid,
        const float * __restrict__ xval, const float * __restrict__ weight, float scale,
        const float * __restrict__ xg, int8_t * __restrict__ L, int ngrid) {

    const int num_neighbors = neighbours[0];
    float best_score = INFINITY;
    int   grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const int8_t * pg = (const int8_t *) (grid + neighbours[j]);
        float d2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float q    = xg[(pg[i] - 1)/2];
            const float w    = weight[i];
            const float diff = scale*q - xval[i];
            d2 += w*diff*diff;
        }
        if (d2 < best_score) { best_score = d2; grid_index = neighbours[j]; }
    }
    if (grid_index < 0) {
        // the C falls back to a full scan; note it indexes xval[i] with the outer i
        for (int i = 0; i < ngrid; ++i) {
            const int8_t * grid_i = (const int8_t *) (grid + i);
            float d2 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float w    = weight[j];
                const float q    = xg[(grid_i[j] - 1)/2];
                const float diff = scale*q - xval[i];
                d2 += w*diff*diff;
            }
            if (d2 < best_score) { best_score = d2; grid_index = i; }
        }
    }
    if (grid_index < 0) { return -1; }
    const int8_t * pg = (const int8_t *) (grid + grid_index);
    for (int i = 0; i < 8; ++i) { L[i] = (pg[i] - 1)/2; }
    return grid_index;
}

// ggml-quants.c quantize_row_iq1_s_impl(); an imatrix is required
static __global__ void quantize_iq1_s_cuda_kernel(
        const float * __restrict__ x, block_iq1_s * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint64_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int block_size = 32;   // IQ1S_BLOCK_SIZE

    const float x_p[3] = {-1 + IQ1S_DELTA,  IQ1S_DELTA, 1 + IQ1S_DELTA};
    const float x_m[3] = {-1 - IQ1S_DELTA, -IQ1S_DELTA, 1 - IQ1S_DELTA};

    const float * xbl = x + ibl*QK_K;
    block_iq1_s * yb  = y + ibl;
    const int64_t sb  = ibl % nsb_per_row;

    float    scales[QK_K/32];
    float    weight[32];
    int8_t   L[32];
    float    sumx[33];
    float    sumw[33];
    float    sval[32];
    int      sidx[32];
    uint16_t index[4];
    int8_t   shifts[QK_K/32];

    yb->d = __float2half(0.0f);
    for (int i = 0; i < QK_K/8;  ++i) { yb->qs[i] = 0; }
    for (int i = 0; i < QK_K/32; ++i) { yb->qh[i] = 0; }

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = 2.0f*sumx2/QK_K;

    for (int ib = 0; ib < QK_K/block_size; ++ib) {
        const float * xb = xbl + block_size*ib;
        const float * qw = quant_weights + QK_K*sb + block_size*ib;
        for (int i = 0; i < block_size; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }

        float vmax = fabsf(xb[0]);
        for (int i = 1; i < block_size; ++i) { vmax = fmaxf(vmax, fabsf(xb[i])); }
        if (vmax < GROUP_MAX_EPS_IQ1_S) {
            scales[ib] = 0.0f;
            shifts[ib] = 1;
            for (int i = 0; i < block_size; ++i) { L[i] = 1; }
            continue;
        }

        // exhaustive search over the two split points of the sorted block
        for (int j = 0; j < block_size; ++j) { sval[j] = xb[j]; sidx[j] = j; }
        iq1_sort_stable_cuda<32>(sval, sidx);

        sumx[0] = sumw[0] = 0.0f;
        for (int j = 0; j < block_size; ++j) {
            const int i = sidx[j];
            sumx[j + 1] = sumx[j] + weight[i]*xb[i];
            sumw[j + 1] = sumw[j] + weight[i];
        }

        float best_score = -INFINITY;
        float scale      = vmax;
        int   besti1 = -1, besti2 = -1, best_shift = 0;
        for (int i1 = 0; i1 <= block_size; ++i1) {
            for (int i2 = i1; i2 <= block_size; ++i2) {
                float sumqx = (sumx[i1] - sumx[0])*x_p[0] + (sumx[i2] - sumx[i1])*x_p[1] + (sumx[block_size] - sumx[i2])*x_p[2];
                float sumq2 = (sumw[i1] - sumw[0])*x_p[0]*x_p[0] + (sumw[i2] - sumw[i1])*x_p[1]*x_p[1] + (sumw[block_size] - sumw[i2])*x_p[2]*x_p[2];
                if (sumq2 > 0.0f && sumqx*sumqx > best_score*sumq2) {
                    scale = sumqx/sumq2;
                    best_score = scale*sumqx;
                    besti1 = i1; besti2 = i2; best_shift = 1;
                }
                sumqx = (sumx[i1] - sumx[0])*x_m[0] + (sumx[i2] - sumx[i1])*x_m[1] + (sumx[block_size] - sumx[i2])*x_m[2];
                sumq2 = (sumw[i1] - sumw[0])*x_m[0]*x_m[0] + (sumw[i2] - sumw[i1])*x_m[1]*x_m[1] + (sumw[block_size] - sumw[i2])*x_m[2]*x_m[2];
                if (sumq2 > 0.0f && sumqx*sumqx > best_score*sumq2) {
                    scale = sumqx/sumq2;
                    best_score = scale*sumqx;
                    besti1 = i1; besti2 = i2; best_shift = -1;
                }
            }
        }

        if (besti1 < 0 || besti2 < 0 || best_shift == 0) {
            scales[ib] = 0.0f;
            shifts[ib] = 1;
            for (int i = 0; i < block_size; ++i) { L[i] = 1; }
            continue;
        }

        for (int j =      0; j < besti1;     ++j) { L[sidx[j]] = 0; }
        for (int j = besti1; j < besti2;     ++j) { L[sidx[j]] = 1; }
        for (int j = besti2; j < block_size; ++j) { L[sidx[j]] = 2; }

        if (scale < 0.0f) {
            for (int j = 0; j < block_size; ++j) { L[j] = 2 - L[j]; }
            scale = -scale;
            best_shift = -best_shift;
        }

        bool all_on_grid = true;
        const float * xx = best_shift == 1 ? x_p : x_m;
        for (int k = 0; k < block_size/8; ++k) {
            uint16_t u = 0;
            for (int j = 0; j < 8; ++j) { u |= (L[8*k + j] << 2*j); }
            int grid_index = kmap[u];
            if (grid_index < 0) {
                all_on_grid = false;
                const uint16_t * neighbours = kneigh - kmap[u] - 1;
                grid_index = iq1_find_best_neighbour2_cuda(neighbours, kgrid, xb + 8*k, weight + 8*k, scale, xx, L + 8*k, NGRID_IQ1S);
                if (grid_index < 0) { return; }
            }
            index[k] = grid_index;
        }

        if (!all_on_grid) {
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int k = 0; k < block_size/8; ++k) {
                const int8_t * pg = (const int8_t *) (kgrid + index[k]);
                for (int j = 0; j < 8; ++j) {
                    const float w = weight[8*k + j];
                    const float q = xx[(pg[j] - 1)/2];
                    sumqx += w*q*xb[8*k + j];
                    sumq2 += w*q*q;
                }
            }
            if (sumqx > 0.0f && sumq2 > 0.0f) { scale = sumqx/sumq2; }
        }

        uint16_t h = 0;
        for (int k = 0; k < block_size/8; ++k) {
            yb->qs[(block_size/8)*ib + k] = index[k] & 255;
            h |= (index[k] >> 8) << 3*k;
        }
        yb->qh[ib] = h;

        scales[ib] = scale;
        shifts[ib] = best_shift;
        max_scale  = fmaxf(max_scale, scale);
    }

    if (!max_scale) { return; }

    const float d = max_scale/15;
    yb->d = __float2half(d*1.125f);   // fudge factor, as in the C
    const float id = 1.0f/d;
    for (int ib = 0; ib < QK_K/block_size; ++ib) {
        int l = nearest_int_cuda(0.5f*(id*scales[ib] - 1));
        l = max(0, min(7, l));
        if (shifts[ib] == -1) { l |= 8; }
        yb->qh[ib] |= (l << 12);
    }
}

// ---------------------------------------------------------------- iq1_m

// ggml-quants.c quantize_row_iq1_m_impl(); block_size 16, and the two halves of
// a block may take different shifts, so the split search scores 4 sign combinations.
static __global__ void quantize_iq1_m_cuda_kernel(
        const float * __restrict__ x, block_iq1_m * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t nsb, const int64_t nsb_per_row,
        const uint64_t * __restrict__ kgrid, const int * __restrict__ kmap, const uint16_t * __restrict__ kneigh) {

    const int64_t ibl = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (ibl >= nsb) { return; }

    const int block_size = 16;   // IQ1M_BLOCK_SIZE

    const float   x_p[3]   = {-1 + IQ1M_DELTA,  IQ1M_DELTA, 1 + IQ1M_DELTA};
    const float   x_m[3]   = {-1 - IQ1M_DELTA, -IQ1M_DELTA, 1 - IQ1M_DELTA};
    const uint8_t masks[4] = {0x00, 0x80, 0x08, 0x88};

    const float * xbl = x + ibl*QK_K;
    block_iq1_m * yb  = y + ibl;
    const int64_t sb  = ibl % nsb_per_row;

    float    scales[QK_K/16];
    float    weight[16];
    int8_t   L[16];
    float    sval[16];
    int      sidx[16];
    uint16_t index[2];
    int8_t   shifts[QK_K/16];
    float    sumqx[4], sumq2[4];

    for (int i = 0; i < QK_K/8;  ++i) { yb->qs[i]     = 0; }
    for (int i = 0; i < QK_K/16; ++i) { yb->qh[i]     = 0; }
    for (int i = 0; i < QK_K/32; ++i) { yb->scales[i] = 0; }

    float max_scale = 0.0f;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) { sumx2 += xbl[i]*xbl[i]; }
    const float sigma2 = 2.0f*sumx2/QK_K;

    const float * xx;

    for (int ib = 0; ib < QK_K/block_size; ++ib) {
        const float * xb = xbl + block_size*ib;
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + block_size*ib;
            for (int i = 0; i < block_size; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        } else {
            for (int i = 0; i < block_size; ++i) { weight[i] = xb[i]*xb[i]; }
        }

        float vmax = fabsf(xb[0]);
        for (int i = 1; i < block_size; ++i) { vmax = fmaxf(vmax, fabsf(xb[i])); }
        if (vmax < GROUP_MAX_EPS_IQ1_M) {
            scales[ib] = 0.0f;
            shifts[ib] = 0;
            for (int i = 0; i < block_size; ++i) { L[i] = 1; }
            continue;
        }

        for (int j = 0; j < block_size; ++j) { sval[j] = xb[j]; sidx[j] = j; }
        iq1_sort_stable_cuda<16>(sval, sidx);

        float best_score = -INFINITY;
        float scale      = vmax;
        int   besti1 = -1, besti2 = -1, best_k = -1;
        // k: 0 = (+,+), 1 = (+,-), 2 = (-,+), 3 = (-,-)
        // prefix sums per half of the block, since each half can take a different
        // shift; mirrors the CPU form so the float rounding (and thus the choice) matches
        float px[2][16+1];
        float pw[2][16+1];
        px[0][0] = px[1][0] = 0.0f;
        pw[0][0] = pw[1][0] = 0.0f;
        for (int j = 0; j < block_size; ++j) {
            const int i = sidx[j];
            const int h = i < block_size/2 ? 0 : 1;
            px[h][j+1]   = px[h][j] + weight[i]*xb[i];
            px[1-h][j+1] = px[1-h][j];
            pw[h][j+1]   = pw[h][j] + weight[i];
            pw[1-h][j+1] = pw[1-h][j];
        }
        const float txs[2] = {px[0][block_size], px[1][block_size]};
        const float tws[2] = {pw[0][block_size], pw[1][block_size]};
        const float p2  = x_p[2], m2 = x_m[2];
        const float cp1 = x_p[0]*x_p[0] - x_p[1]*x_p[1];
        const float cp2 = x_p[1]*x_p[1] - x_p[2]*x_p[2];
        const float cm1 = x_m[0]*x_m[0] - x_m[1]*x_m[1];
        const float cm2 = x_m[1]*x_m[1] - x_m[2]*x_m[2];
        for (int i1 = 0; i1 <= block_size; ++i1) {
            for (int i2 = i1; i2 <= block_size; ++i2) {
                float qx_p[2], qx_m[2], q2_p[2], q2_m[2];
                for (int h = 0; h < 2; ++h) {
                    const float sx = px[h][i1] + px[h][i2];
                    qx_p[h] = txs[h]*p2 - sx;
                    qx_m[h] = txs[h]*m2 - sx;
                    q2_p[h] = tws[h]*p2*p2 + pw[h][i1]*cp1 + pw[h][i2]*cp2;
                    q2_m[h] = tws[h]*m2*m2 + pw[h][i1]*cm1 + pw[h][i2]*cm2;
                }
                sumqx[0] = qx_p[0] + qx_p[1];
                sumqx[1] = qx_p[0] + qx_m[1];
                sumqx[2] = qx_m[0] + qx_p[1];
                sumqx[3] = qx_m[0] + qx_m[1];
                sumq2[0] = q2_p[0] + q2_p[1];
                sumq2[1] = q2_p[0] + q2_m[1];
                sumq2[2] = q2_m[0] + q2_p[1];
                sumq2[3] = q2_m[0] + q2_m[1];

                for (int k = 0; k < 4; ++k) {
                    if (sumq2[k] > 0.0f && sumqx[k]*sumqx[k] > best_score*sumq2[k]) {
                        scale = sumqx[k]/sumq2[k];
                        best_score = scale*sumqx[k];
                        besti1 = i1; besti2 = i2; best_k = k;
                    }
                }
            }
        }

        if (besti1 < 0 || besti2 < 0 || best_k < 0) {
            scales[ib] = 0.0f;
            shifts[ib] = 0;
            for (int i = 0; i < block_size; ++i) { L[i] = 1; }
            continue;
        }

        for (int j =      0; j < besti1;     ++j) { L[sidx[j]] = 0; }
        for (int j = besti1; j < besti2;     ++j) { L[sidx[j]] = 1; }
        for (int j = besti2; j < block_size; ++j) { L[sidx[j]] = 2; }

        if (scale < 0.0f) {
            for (int j = 0; j < block_size; ++j) { L[j] = 2 - L[j]; }
            scale = -scale;
            best_k = best_k == 0 ? 3 : best_k == 1 ? 2 : best_k == 2 ? 1 : 0;
        }

        bool all_on_grid = true;
        for (int k = 0; k < block_size/8; ++k) {
            xx = (k == 0) ? (best_k < 2 ? x_p : x_m) : (best_k%2 == 0 ? x_p : x_m);
            uint16_t u = 0;
            for (int j = 0; j < 8; ++j) { u |= (L[8*k + j] << 2*j); }
            int grid_index = kmap[u];
            if (grid_index < 0) {
                all_on_grid = false;
                const uint16_t * neighbours = kneigh - kmap[u] - 1;
                grid_index = iq1_find_best_neighbour2_cuda(neighbours, kgrid, xb + 8*k, weight + 8*k, scale, xx, L + 8*k, NGRID_IQ1S);
                if (grid_index < 0) { return; }
            }
            index[k] = grid_index;
        }

        if (!all_on_grid) {
            float sumqx_f = 0.0f, sumq2_f = 0.0f;
            for (int k = 0; k < block_size/8; ++k) {
                xx = (k == 0) ? (best_k < 2 ? x_p : x_m) : (best_k%2 == 0 ? x_p : x_m);
                const int8_t * pg = (const int8_t *) (kgrid + index[k]);
                for (int j = 0; j < 8; ++j) {
                    const float w = weight[8*k + j];
                    const float q = xx[(pg[j] - 1)/2];
                    sumqx_f += w*q*xb[8*k + j];
                    sumq2_f += w*q*q;
                }
            }
            if (sumqx_f > 0.0f && sumq2_f > 0.0f) { scale = sumqx_f/sumq2_f; }
        }

        yb->qs[2*ib + 0] = index[0] & 255;
        yb->qs[2*ib + 1] = index[1] & 255;
        yb->qh[ib]       = (index[0] >> 8) | ((index[1] >> 8) << 4);

        scales[ib] = scale;
        shifts[ib] = best_k;
        max_scale  = fmaxf(max_scale, scale);
    }

    if (!max_scale) { return; }

    uint16_t * sc = (uint16_t *) yb->scales;
    float d  = max_scale/15;
    const float id = 1.0f/d;
    float sumqx_f = 0.0f, sumq2_f = 0.0f;
    for (int ib = 0; ib < QK_K/block_size; ++ib) {
        int l = nearest_int_cuda(0.5f*(id*scales[ib + 0] - 1));
        l = max(0, min(7, l));
        sc[ib/4]   |= (l << 3*(ib%4));
        yb->qh[ib] |= masks[shifts[ib]];

        const float * xb = xbl + block_size*ib;
        if (quant_weights) {
            const float * qw = quant_weights + QK_K*sb + block_size*ib;
            for (int i = 0; i < block_size; ++i) { weight[i] = qw[i]*sqrtf(sigma2 + xb[i]*xb[i]); }
        } else {
            for (int i = 0; i < block_size; ++i) { weight[i] = xb[i]*xb[i]; }
        }
        for (int k = 0; k < block_size/8; ++k) {
            xx = (k == 0) ? (shifts[ib] < 2 ? x_p : x_m) : (shifts[ib]%2 == 0 ? x_p : x_m);
            const int8_t * pg = (const int8_t *) (kgrid + yb->qs[2*ib + k] + ((yb->qh[ib] << (8 - 4*k)) & 0x700));
            for (int j = 0; j < 8; ++j) {
                const float w = weight[8*k + j];
                const float q = xx[(pg[j] - 1)/2]*(2*l + 1);
                sumqx_f += w*q*xb[8*k + j];
                sumq2_f += w*q*q;
            }
        }
    }
    if (sumq2_f > 0.0f) { d = sumqx_f/sumq2_f; }

    const half     dh  = __float2half(d*1.1125f);   // fudge factor, as in the C
    const uint16_t u16 = __half_as_ushort(dh);
    sc[0] |= ((u16 & 0x000f) << 12);
    sc[1] |= ((u16 & 0x00f0) <<  8);
    sc[2] |= ((u16 & 0x0f00) <<  4);
    sc[3] |= ((u16 & 0xf000) <<  0);
}

// ---------------------------------------------------------------- q4_1 / q5_0 / q5_1 / f16 / bf16

// ggml-quants.c quantize_row_q4_1_ref()
static __global__ void quantize_q4_1_ref_cuda_kernel(
        const float * __restrict__ x, block_q4_1 * __restrict__ y, const int64_t nblocks) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) { return; }

    const float * xb = x + i*QK4_1;

    float vmin =  INFINITY;
    float vmax = -INFINITY;
    for (int j = 0; j < QK4_1; ++j) {
        const float v = xb[j];
        if (v < vmin) { vmin = v; }
        if (v > vmax) { vmax = v; }
    }

    const float d  = (vmax - vmin)/((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y[i].dm = __halves2half2(__float2half(d), __float2half(vmin));

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (xb[j]           - vmin)*id;
        const float x1 = (xb[QK4_1/2 + j] - vmin)*id;
        const int8_t t0 = (int8_t)(x0 + 0.5f);
        const int8_t t1 = (int8_t)(x1 + 0.5f);
        const uint8_t xi0 = t0 < 15 ? (uint8_t)t0 : 15;
        const uint8_t xi1 = t1 < 15 ? (uint8_t)t1 : 15;
        y[i].qs[j] = xi0 | (xi1 << 4);
    }
}

// ggml-quants.c quantize_row_q4_1_impl(), one CUDA block per row
static __global__ void quantize_q4_1_impl_cuda_kernel(
        const float * __restrict__ x, block_q4_1 * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t n_per_row, const int64_t nb_per_row) {

    const int64_t row = blockIdx.x;
    const float * xr  = x + row*n_per_row;
    block_q4_1 *  yr  = y + row*nb_per_row;

    __shared__ float s_sigma2;
    if (threadIdx.x == 0) { s_sigma2 = row_sum_sq_serial(xr, n_per_row)/(float) n_per_row; }
    __syncthreads();
    const float sigma2 = s_sigma2;

    float   weight[QK4_1];
    uint8_t L[QK4_1], Laux[QK4_1];

    for (int64_t ib = threadIdx.x; ib < nb_per_row; ib += blockDim.x) {
        const float * xb = xr + QK4_1*ib;
        const float * qw = quant_weights + QK4_1*ib;
        for (int j = 0; j < QK4_1; ++j) { weight[j] = qw[j]*sqrtf(sigma2 + xb[j]*xb[j]); }
        float vmin;
        const float d = make_qkx3_quants_cuda<QK4_1>(15, xb, weight, L, &vmin, Laux, -0.9f, 0.05f, 36, false);
        yr[ib].dm = __halves2half2(__float2half(d), __float2half(-vmin));
        for (int j = 0; j < 16; ++j) { yr[ib].qs[j] = L[j] | (L[j + 16] << 4); }
    }
}

// ggml-quants.c quantize_row_q5_0_ref()
static __global__ void quantize_q5_0_ref_cuda_kernel(
        const float * __restrict__ x, block_q5_0 * __restrict__ y, const int64_t nblocks) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) { return; }

    const float * xb = x + i*QK5_0;

    float amax = 0.0f, vmax = 0.0f;
    for (int j = 0; j < QK5_0; ++j) {
        const float v = xb[j];
        if (amax < fabsf(v)) { amax = fabsf(v); vmax = v; }
    }

    const float d  = vmax/-16;
    const float id = d ? 1.0f/d : 0.0f;
    y[i].d = __float2half(d);

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = xb[j]           *id;
        const float x1 = xb[QK5_0/2 + j] *id;
        const int8_t t0 = (int8_t)(x0 + 16.5f);
        const int8_t t1 = (int8_t)(x1 + 16.5f);
        const uint8_t xi0 = t0 < 31 ? (uint8_t)t0 : 31;
        const uint8_t xi1 = t1 < 31 ? (uint8_t)t1 : 31;
        y[i].qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(&y[i].qh, &qh, sizeof(qh));
}

// ggml-quants.c quantize_row_q5_0_impl()
static __global__ void quantize_q5_0_impl_cuda_kernel(
        const float * __restrict__ x, block_q5_0 * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t n_per_row, const int64_t nb_per_row) {

    const int64_t row = blockIdx.x;
    const float * xr  = x + row*n_per_row;
    block_q5_0 *  yr  = y + row*nb_per_row;

    __shared__ float s_sigma2;
    if (threadIdx.x == 0) { s_sigma2 = row_sum_sq_serial(xr, n_per_row)/(float) n_per_row; }
    __syncthreads();
    const float sigma2 = s_sigma2;

    float  weight[QK5_0];
    int8_t L[QK5_0];

    for (int64_t ib = threadIdx.x; ib < nb_per_row; ib += blockDim.x) {
        const float * xb = xr + QK5_0*ib;
        const float * qw = quant_weights + QK5_0*ib;
        for (int j = 0; j < QK5_0; ++j) { weight[j] = qw[j]*sqrtf(sigma2 + xb[j]*xb[j]); }
        const float d = make_qx_quants_cuda<QK5_0>(16, xb, L, 1, weight);
        yr[ib].d = __float2half(d);
        uint32_t qh = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xi0 = L[j];
            const uint8_t xi1 = L[j + 16];
            yr[ib].qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
            qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
            qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
        }
        memcpy(&yr[ib].qh, &qh, sizeof(qh));
    }
}

// ggml-quants.c quantize_row_q5_1_ref()
static __global__ void quantize_q5_1_ref_cuda_kernel(
        const float * __restrict__ x, block_q5_1 * __restrict__ y, const int64_t nblocks) {

    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= nblocks) { return; }

    const float * xb = x + i*QK5_1;

    float vmin =  INFINITY;
    float vmax = -INFINITY;
    for (int j = 0; j < QK5_1; ++j) {
        const float v = xb[j];
        if (v < vmin) { vmin = v; }
        if (v > vmax) { vmax = v; }
    }

    const float d  = (vmax - vmin)/((1 << 5) - 1);
    const float id = d ? 1.0f/d : 0.0f;
    y[i].dm = __halves2half2(__float2half(d), __float2half(vmin));

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (xb[j]           - vmin)*id;
        const float x1 = (xb[QK5_1/2 + j] - vmin)*id;
        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);
        y[i].qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(&y[i].qh, &qh, sizeof(qh));
}

// ggml-quants.c quantize_row_q5_1_impl()
static __global__ void quantize_q5_1_impl_cuda_kernel(
        const float * __restrict__ x, block_q5_1 * __restrict__ y,
        const float * __restrict__ quant_weights, const int64_t n_per_row, const int64_t nb_per_row) {

    const int64_t row = blockIdx.x;
    const float * xr  = x + row*n_per_row;
    block_q5_1 *  yr  = y + row*nb_per_row;

    __shared__ float s_sigma2;
    if (threadIdx.x == 0) { s_sigma2 = row_sum_sq_serial(xr, n_per_row)/(float) n_per_row; }
    __syncthreads();
    const float sigma2 = s_sigma2;

    float   weight[QK5_1];
    uint8_t L[QK5_1], Laux[QK5_1];

    for (int64_t ib = threadIdx.x; ib < nb_per_row; ib += blockDim.x) {
        const float * xb = xr + QK5_1*ib;
        const float * qw = quant_weights + QK5_1*ib;
        for (int j = 0; j < QK5_1; ++j) { weight[j] = qw[j]*sqrtf(sigma2 + xb[j]*xb[j]); }
        float vmin;
        const float d = make_qkx3_quants_cuda<QK5_1>(31, xb, weight, L, &vmin, Laux, -0.9f, 0.05f, 36, false);
        yr[ib].dm = __halves2half2(__float2half(d), __float2half(-vmin));
        uint32_t qh = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xi0 = L[j];
            const uint8_t xi1 = L[j + 16];
            yr[ib].qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
            qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
            qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
        }
        memcpy(&yr[ib].qh, &qh, sizeof(qh));
    }
}

// plain conversions
static __global__ void quantize_f16_cuda_kernel(const float * __restrict__ x, half * __restrict__ y, const int64_t n) {
    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i < n) { y[i] = __float2half(x[i]); }
}

static __global__ void quantize_bf16_cuda_kernel(const float * __restrict__ x, uint16_t * __restrict__ y, const int64_t n) {
    const int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    // ggml_compute_fp32_to_bf16: round to nearest even, NaN forced quiet
    const float    f = x[i];
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffff) > 0x7f800000) { y[i] = (uint16_t) ((u >> 16) | 64); return; }
    y[i] = (uint16_t) ((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}

// ---------------------------------------------------------------- dispatch

extern "C" bool ggml_cuda_quantize_weights_supports(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// launch one chunk that is already resident on the device;
// `device` must be current, it only selects which table copy to use
static bool quantize_chunk_device(
        int             device,
        enum ggml_type  type,
        const float *   src_d,
        void *          dst_d,
        int64_t         nrows,
        int64_t         n_per_row,
        const float *   imatrix_d,
        cudaStream_t    stream) {

    const int64_t nelem   = nrows*n_per_row;
    const int64_t blck    = ggml_blck_size(type);
    const int64_t nblocks = nelem/blck;

    const int threads = 256;
    const int64_t grid = (nblocks + threads - 1)/threads;

    // types that need the runtime-built lookup tables
    if (type == GGML_TYPE_IQ2_XXS) {
        iq_tables_dev t;
        if (!imatrix_d || !iq_tables_get(type, device, t)) { return false; }
        quantize_iq2_xxs_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq2_xxs *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint64_t *) t.grid, t.map, t.neigh);
        return true;
    }
    if (type == GGML_TYPE_IQ1_M) {
        iq_tables_dev t;
        if (!iq_tables_get(type, device, t)) { return false; }
        quantize_iq1_m_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq1_m *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint64_t *) t.grid, t.map, t.neigh);
        return true;
    }
    if (type == GGML_TYPE_IQ1_S) {
        iq_tables_dev t;
        if (!imatrix_d || !iq_tables_get(type, device, t)) { return false; }
        quantize_iq1_s_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq1_s *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint64_t *) t.grid, t.map, t.neigh);
        return true;
    }
    if (type == GGML_TYPE_IQ3_S) {
        iq_tables_dev t;
        if (!iq_tables_get(type, device, t)) { return false; }
        quantize_iq3_s_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq3_s *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint32_t *) t.grid, t.map, t.neigh);
        return true;
    }
    if (type == GGML_TYPE_IQ2_S) {
        iq_tables_dev t;
        if (!iq_tables_get(type, device, t)) { return false; }
        quantize_iq2_s_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq2_s *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint64_t *) t.grid, t.map, t.neigh);
        return true;
    }
    if (type == GGML_TYPE_IQ3_XXS) {
        iq_tables_dev t;
        if (!iq_tables_get(type, device, t)) { return false; }
        quantize_iq3_xxs_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq3_xxs *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint32_t *) t.grid, t.map, t.neigh);
        return true;
    }
    if (type == GGML_TYPE_IQ2_XS) {
        iq_tables_dev t;
        if (!imatrix_d || !iq_tables_get(type, device, t)) { return false; }
        quantize_iq2_xs_cuda_kernel<<<grid, threads, 0, stream>>>(
            src_d, (block_iq2_xs *) dst_d, imatrix_d, nblocks, n_per_row/QK_K,
            (const uint64_t *) t.grid, t.map, t.neigh);
        return true;
    }

    switch (type) {
        case GGML_TYPE_Q4_0:
            // mirrors quantize_q4_0(): the imatrix selects a different algorithm
            if (imatrix_d) {
                quantize_q4_0_impl_cuda_kernel<<<nrows, threads, 0, stream>>>(
                    src_d, (block_q4_0 *) dst_d, imatrix_d, n_per_row, n_per_row/QK4_0);
            } else {
                quantize_q4_0_cuda_kernel<<<grid, threads, 0, stream>>>(src_d, (block_q4_0 *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_Q8_0:
            quantize_q8_0_cuda_kernel<<<grid, threads, 0, stream>>>(src_d, (block_q8_0 *) dst_d, nblocks);
            return true;
        case GGML_TYPE_MXFP4:
            quantize_mxfp4_cuda_kernel<<<grid, threads, 0, stream>>>(src_d, (block_mxfp4 *) dst_d, nblocks);
            return true;
        case GGML_TYPE_Q4_1:
            if (imatrix_d) {
                quantize_q4_1_impl_cuda_kernel<<<nrows, threads, 0, stream>>>(
                    src_d, (block_q4_1 *) dst_d, imatrix_d, n_per_row, n_per_row/QK4_1);
            } else {
                quantize_q4_1_ref_cuda_kernel<<<grid, threads, 0, stream>>>(src_d, (block_q4_1 *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_Q5_0:
            if (imatrix_d) {
                quantize_q5_0_impl_cuda_kernel<<<nrows, threads, 0, stream>>>(
                    src_d, (block_q5_0 *) dst_d, imatrix_d, n_per_row, n_per_row/QK5_0);
            } else {
                quantize_q5_0_ref_cuda_kernel<<<grid, threads, 0, stream>>>(src_d, (block_q5_0 *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_Q5_1:
            if (imatrix_d) {
                quantize_q5_1_impl_cuda_kernel<<<nrows, threads, 0, stream>>>(
                    src_d, (block_q5_1 *) dst_d, imatrix_d, n_per_row, n_per_row/QK5_1);
            } else {
                quantize_q5_1_ref_cuda_kernel<<<grid, threads, 0, stream>>>(src_d, (block_q5_1 *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_F16: {
            const int64_t n = nrows*n_per_row;
            quantize_f16_cuda_kernel<<<(n + threads - 1)/threads, threads, 0, stream>>>(src_d, (half *) dst_d, n);
            return true;
        }
        case GGML_TYPE_BF16: {
            const int64_t n = nrows*n_per_row;
            quantize_bf16_cuda_kernel<<<(n + threads - 1)/threads, threads, 0, stream>>>(src_d, (uint16_t *) dst_d, n);
            return true;
        }
        case GGML_TYPE_IQ4_NL:
            quantize_iq4_nl_cuda_kernel<<<grid, threads, 0, stream>>>(
                src_d, (block_iq4_nl *) dst_d, imatrix_d, nblocks, n_per_row/QK4_NL);
            return true;
        case GGML_TYPE_IQ4_XS:
            quantize_iq4_xs_cuda_kernel<<<grid, threads, 0, stream>>>(
                src_d, (block_iq4_xs *) dst_d, imatrix_d, nblocks, n_per_row/QK_K);
            return true;
        case GGML_TYPE_Q3_K:
            // mirrors quantize_q3_K()
            if (imatrix_d) {
                quantize_q3_k_impl_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q3_K *) dst_d, imatrix_d, nblocks, n_per_row/QK_K);
            } else {
                quantize_q3_k_ref_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q3_K *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_Q6_K:
            quantize_q6_k_cuda_kernel<<<grid, threads, 0, stream>>>(
                src_d, (block_q6_K *) dst_d, imatrix_d, nblocks, n_per_row/QK_K);
            return true;
        case GGML_TYPE_Q4_K:
            // mirrors quantize_q4_K()
            if (imatrix_d) {
                quantize_q4_k_impl_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q4_K *) dst_d, imatrix_d, nblocks, n_per_row/QK_K);
            } else {
                quantize_q4_k_ref_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q4_K *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_Q5_K:
            // mirrors quantize_q5_K()
            if (imatrix_d) {
                quantize_q5_k_impl_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q5_K *) dst_d, imatrix_d, nblocks, n_per_row/QK_K);
            } else {
                quantize_q5_k_ref_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q5_K *) dst_d, nblocks);
            }
            return true;
        case GGML_TYPE_Q2_K:
            // mirrors quantize_q2_K()
            if (imatrix_d) {
                quantize_q2_k_impl_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q2_K *) dst_d, imatrix_d, nblocks, n_per_row/QK_K);
            } else {
                quantize_q2_k_ref_cuda_kernel<<<grid, threads, 0, stream>>>(
                    src_d, (block_q2_K *) dst_d, nblocks);
            }
            return true;
        default:
            return false;
    }
}

// Per-device staging buffers, pooled.
//
// cudaMalloc/cudaFree and stream creation cost more than the kernel itself on
// the sample-sized calls the bpw sweep makes, and the sweep issues those from
// every worker thread at once. Keep the buffers and reuse them.
struct qw_dev_buf {
    int          device  = -1;
    cudaStream_t stream  = nullptr;
    float *      src_d   = nullptr;
    void *       dst_d   = nullptr;
    float *      imat_d  = nullptr;
    void *       pin_src = nullptr;
    void *       pin_dst = nullptr;
    size_t       src_cap = 0;
    size_t       dst_cap = 0;
    size_t       imat_cap = 0;
    size_t       pin_src_cap = 0;
    size_t       pin_dst_cap = 0;
};

// cudaMemcpyAsync from pageable memory is not actually async: the driver stages
// it and blocks, which serializes the devices. Page-locked staging lets the
// per-device copies overlap. Only worth it for calls that fit one chunk; large
// tensors are PCIe-bound anyway and would tie up too much pinned memory.
#define QW_PINNED_MAX (64ull << 20)

static std::vector<qw_dev_buf> g_qw_pool[QW_MAX_DEVICES];
static std::mutex              g_qw_pool_mutex;

// `device` must already be current
static bool qw_buf_acquire(int device, size_t src_bytes, size_t dst_bytes, size_t imat_bytes,
                           size_t pin_src_bytes, size_t pin_dst_bytes, qw_dev_buf & out) {
    {
        std::lock_guard<std::mutex> lock(g_qw_pool_mutex);
        auto & v = g_qw_pool[device];
        if (!v.empty()) {
            out = v.back();
            v.pop_back();
        }
    }

    if (out.device < 0) {
        out.device = device;
        if (cudaStreamCreate(&out.stream) != cudaSuccess) { return false; }
    }

    // grow only; a shrink would just churn the allocator
    if (out.src_cap < src_bytes) {
        cudaFree(out.src_d);
        out.src_d = nullptr;
        if (cudaMalloc((void **) &out.src_d, src_bytes) != cudaSuccess) { out.src_cap = 0; return false; }
        out.src_cap = src_bytes;
    }
    if (out.dst_cap < dst_bytes) {
        cudaFree(out.dst_d);
        out.dst_d = nullptr;
        if (cudaMalloc(&out.dst_d, dst_bytes) != cudaSuccess) { out.dst_cap = 0; return false; }
        out.dst_cap = dst_bytes;
    }
    if (pin_src_bytes > 0 && out.pin_src_cap < pin_src_bytes) {
        cudaFreeHost(out.pin_src);
        out.pin_src = nullptr;
        if (cudaMallocHost(&out.pin_src, pin_src_bytes) != cudaSuccess) { out.pin_src_cap = 0; }
        else                                                            { out.pin_src_cap = pin_src_bytes; }
    }
    if (pin_dst_bytes > 0 && out.pin_dst_cap < pin_dst_bytes) {
        cudaFreeHost(out.pin_dst);
        out.pin_dst = nullptr;
        if (cudaMallocHost(&out.pin_dst, pin_dst_bytes) != cudaSuccess) { out.pin_dst_cap = 0; }
        else                                                            { out.pin_dst_cap = pin_dst_bytes; }
    }
    if (imat_bytes > 0 && out.imat_cap < imat_bytes) {
        cudaFree(out.imat_d);
        out.imat_d = nullptr;
        if (cudaMalloc((void **) &out.imat_d, imat_bytes) != cudaSuccess) { out.imat_cap = 0; return false; }
        out.imat_cap = imat_bytes;
    }
    return true;
}

static void qw_buf_release(const qw_dev_buf & b) {
    if (b.device < 0) { return; }
    std::lock_guard<std::mutex> lock(g_qw_pool_mutex);
    g_qw_pool[b.device].push_back(b);
}

extern "C" bool ggml_cuda_quantize_weights(
        enum ggml_type type,
        const float *  src,
        void *         dst,
        int64_t        nrows,
        int64_t        n_per_row,
        const float *  imatrix) {

    if (!ggml_cuda_quantize_weights_supports(type)) {
        return false;
    }
    if (nrows <= 0 || n_per_row <= 0 || n_per_row % ggml_blck_size(type) != 0) {
        return false;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        return false;
    }
    if (ndev > QW_MAX_DEVICES) {
        ndev = QW_MAX_DEVICES;
    }
    if (const char * e = getenv("GGML_CUDA_QUANTIZE_DEVICES")) {
        const int want = atoi(e);
        if (want > 0 && want < ndev) { ndev = want; }
    }

    int dev_prev = 0;
    if (cudaGetDevice(&dev_prev) != cudaSuccess) {
        return false;
    }

    const size_t  row_size      = ggml_row_size(type, n_per_row);
    const int64_t bytes_per_row = (int64_t) n_per_row*sizeof(float);

    // Split rows across devices. Below this many rows a device is not worth a
    // launch, so narrow calls stay on one GPU; the bpw sweep issues many of
    // those concurrently, so rotate the starting device to spread them out.
    int64_t min_rows_per_dev = 8192;
    if (const char * e = getenv("GGML_CUDA_QUANTIZE_MIN_ROWS")) {
        const long long v = atoll(e);
        if (v > 0) { min_rows_per_dev = v; }
    }
    int n_use = (int) std::min<int64_t>(ndev, std::max<int64_t>(1, nrows/min_rows_per_dev));

    static std::atomic<unsigned> rr{0};
    const int base = n_use == ndev ? 0 : (int) (rr.fetch_add(1) % (unsigned) ndev);

    // bound the working set per launch; one MoE expert tensor does not fit
    const int64_t max_src_bytes = 256ll << 20;

    // measured: pinned staging helps compute-heavy types a little and costs the
    // light ones more, so it is opt-in
    bool use_pinned = false;
    if (const char * e = getenv("GGML_CUDA_QUANTIZE_PINNED")) { use_pinned = atoi(e) != 0; }

    struct dev_ctx {
        qw_dev_buf buf;
        int64_t    row0    = 0;
        int64_t    nrow    = 0;
        bool       pinned  = false;   // result still sits in buf.pin_dst
    };

    std::vector<dev_ctx> ctx((size_t) n_use);
    bool ok = true;

    for (int i = 0; i < n_use && ok; ++i) {
        dev_ctx & c  = ctx[(size_t) i];
        const int id = (base + i) % ndev;
        c.row0 = nrows*i/n_use;
        c.nrow = nrows*(i + 1)/n_use - c.row0;
        if (c.nrow <= 0) {
            continue;
        }

        int64_t rows_per_chunk = max_src_bytes/bytes_per_row;
        if (rows_per_chunk < 1)      { rows_per_chunk = 1;      }
        if (rows_per_chunk > c.nrow) { rows_per_chunk = c.nrow; }

        // one chunk and small enough: stage through page-locked memory so this
        // device's copies overlap the others instead of serializing in the driver
        const size_t chunk_src_bytes = (size_t) (rows_per_chunk*bytes_per_row);
        const size_t chunk_dst_bytes = (size_t) rows_per_chunk*row_size;
        const bool   want_pin = use_pinned && rows_per_chunk >= c.nrow && chunk_src_bytes <= QW_PINNED_MAX;

        if (cudaSetDevice(id) != cudaSuccess) { ok = false; break; }
        if (!qw_buf_acquire(id, chunk_src_bytes, chunk_dst_bytes,
                            imatrix ? n_per_row*sizeof(float) : 0,
                            want_pin ? chunk_src_bytes : 0,
                            want_pin ? chunk_dst_bytes : 0, c.buf)) {
            ok = false;
            break;
        }
        c.pinned = want_pin && c.buf.pin_src && c.buf.pin_dst;
        // a pooled buffer may still hold an imat_d from an earlier call; this
        // call's imatrix state decides what the kernel sees, not the cache
        float * imat_d = nullptr;
        if (imatrix) {
            imat_d = c.buf.imat_d;
            if (cudaMemcpyAsync(imat_d, imatrix, n_per_row*sizeof(float),
                                cudaMemcpyHostToDevice, c.buf.stream) != cudaSuccess) { ok = false; break; }
        }

        // queue this device's whole slice; stream order keeps the staging
        // buffers safe across chunks, and the devices run concurrently
        for (int64_t off = 0; off < c.nrow; off += rows_per_chunk) {
            const int64_t nr  = std::min(rows_per_chunk, c.nrow - off);
            const int64_t row = c.row0 + off;

            const void * h_src = src + row*n_per_row;
            if (c.pinned) {
                memcpy(c.buf.pin_src, h_src, (size_t) (nr*bytes_per_row));
                h_src = c.buf.pin_src;
            }
            if (cudaMemcpyAsync(c.buf.src_d, h_src, nr*bytes_per_row,
                                cudaMemcpyHostToDevice, c.buf.stream) != cudaSuccess) { ok = false; break; }
            if (!quantize_chunk_device(id, type, c.buf.src_d, c.buf.dst_d, nr, n_per_row, imat_d, c.buf.stream)) { ok = false; break; }

            void * h_dst = (char *) dst + row*row_size;
            if (c.pinned) { h_dst = c.buf.pin_dst; }
            if (cudaMemcpyAsync(h_dst, c.buf.dst_d, nr*row_size,
                                cudaMemcpyDeviceToHost, c.buf.stream) != cudaSuccess) { ok = false; break; }
        }
    }

    for (auto & c : ctx) {
        if (c.buf.stream) {
            cudaSetDevice(c.buf.device);
            if (cudaStreamSynchronize(c.buf.stream) != cudaSuccess) { ok = false; }
            if (cudaGetLastError()                  != cudaSuccess) { ok = false; }
            if (ok && c.pinned && c.nrow > 0) {
                memcpy((char *) dst + c.row0*row_size, c.buf.pin_dst, (size_t) c.nrow*row_size);
            }
        }
    }

    for (auto & c : ctx) {
        qw_buf_release(c.buf);
    }

    cudaSetDevice(dev_prev);
    return ok;
}
