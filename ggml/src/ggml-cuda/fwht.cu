#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N, typename T, bool has_pre, bool has_post>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(
        const T * src, const float * pre_signs, const float * post_signs, float * dst,
        const int64_t n_rows, const int pre_n_blocks, const int post_n_blocks, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        float v = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
        if constexpr (has_pre) {
            v *= pre_signs[(r % pre_n_blocks) * N + i * warp_size + lane];
        }
        reg[i] = v;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        float v = reg[i];
        if constexpr (has_post) {
            v *= post_signs[(r % post_n_blocks) * N + i * warp_size + lane];
        }
        dst[i * warp_size + lane] = v;
    }
}

// Fused [pre_signs *] FWHT -> warp-level quantize + scatter directly into KV cache row.
// Requires warp_size == 32 for Q8_0 / Q4_0 so each reg[i] across lanes 0..31 is one QK=32 block.
template <int N, typename src_t, ggml_type dst_type, bool has_pre>
__launch_bounds__(4*32, 1)
__global__ void fwht_set_rows_cuda(
        const src_t * src, const float * pre_signs, const int64_t * idxs, char * dst,
        const int64_t n_rows, const int blocks_per_token, const int pre_n_blocks,
        const size_t dst_nb1, const float scale) {
    constexpr int warp_size = 32;
    constexpr int el_w      = N / warp_size;

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }

    src += r * N;

    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    const int64_t tok        = r / blocks_per_token;
    const int     blk_in_tok = (int) (r % blocks_per_token);
    const int64_t dst_row    = idxs[tok];

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        float v = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
        if constexpr (has_pre) {
            v *= pre_signs[(r % pre_n_blocks) * N + i * warp_size + lane];
        }
        reg[i] = v;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    char * dst_row_ptr = dst + dst_row * dst_nb1;
    const int col = blk_in_tok * N;

    if constexpr (dst_type == GGML_TYPE_Q8_0) {
        block_q8_0 * blks = (block_q8_0 *) dst_row_ptr + col / QK8_0;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const float v    = reg[i];
            const float amax = warp_reduce_max<32>(fabsf(v));
            const float d    = amax / 127.0f;
            const float id   = d != 0.0f ? 1.0f / d : 0.0f;
            if (lane == 0) {
                blks[i].d = d;
            }
            blks[i].qs[lane] = (int8_t) roundf(v * id);
        }
    } else if constexpr (dst_type == GGML_TYPE_Q4_0) {
        block_q4_0 * blks = (block_q4_0 *) dst_row_ptr + col / QK4_0;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const float v = reg[i];
            float amax = fabsf(v);
            float vmax = v;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float o_av = ggml_cuda_shfl_xor(amax, offset, 32);
                const float o_v  = ggml_cuda_shfl_xor(vmax, offset, 32);
                if (o_av > amax) {
                    amax = o_av;
                    vmax = o_v;
                }
            }
            const float   d    = vmax / -8.0f;
            const float   id   = d != 0.0f ? 1.0f / d : 0.0f;
            const uint8_t q    = (uint8_t) min(15, max(0, (int) (v * id + 8.5f)));
            const uint8_t q_hi = (uint8_t) ggml_cuda_shfl_xor((int) q, 16, 32);
            if (lane == 0) {
                blks[i].d = d;
            }
            if (lane < 16) {
                blks[i].qs[lane] = q | (q_hi << 4);
            }
        }
    } else if constexpr (dst_type == GGML_TYPE_F16) {
        half * dst_h = (half *) dst_row_ptr + col;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            dst_h[i * warp_size + lane] = __float2half(reg[i]);
        }
    } else if constexpr (dst_type == GGML_TYPE_F32) {
        float * dst_f = (float *) dst_row_ptr + col;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            dst_f[i * warp_size + lane] = reg[i];
        }
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T, false, false>, launch_params, src_d, nullptr, nullptr, dst_d, rows, 1, 1, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T, false, false>, launch_params, src_d, nullptr, nullptr, dst_d, rows, 1, 1, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T, false, false>, launch_params, src_d, nullptr, nullptr, dst_d, rows, 1, 1, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T, false, false>, launch_params, src_d, nullptr, nullptr, dst_d, rows, 1, 1, scale);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}

template <typename T, bool has_pre, bool has_post>
static bool ggml_cuda_op_fwht_fused_launch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * pre_signs,
        const ggml_tensor * post_signs, int64_t fwht_n, ggml_tensor * dst) {
    const int64_t rows = ggml_nelements(src) / fwht_n;
    const int pre_nb  = has_pre  ? (int) (pre_signs->ne[0]  / fwht_n) : 1;
    const int post_nb = has_post ? (int) (post_signs->ne[0] / fwht_n) : 1;

    const T *     src_d  = (const T *)     src->data;
    const float * pre_d  = has_pre  ? (const float *) pre_signs->data  : nullptr;
    const float * post_d = has_post ? (const float *) post_signs->data : nullptr;
    float *       dst_d  = (float *)       dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;
    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    const ggml_cuda_kernel_launch_params launch_params(dim3(num_blocks, 1, 1), dim3(warp_size, rows_per_block, 1), 0, ctx.stream());
    const float scale = 1.0f / sqrtf((float) fwht_n);

    switch (fwht_n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T, has_pre, has_post>, launch_params, src_d, pre_d, post_d, dst_d, rows, pre_nb, post_nb, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T, has_pre, has_post>, launch_params, src_d, pre_d, post_d, dst_d, rows, pre_nb, post_nb, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T, has_pre, has_post>, launch_params, src_d, pre_d, post_d, dst_d, rows, pre_nb, post_nb, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T, has_pre, has_post>, launch_params, src_d, pre_d, post_d, dst_d, rows, pre_nb, post_nb, scale);
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_op_fwht_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        const ggml_tensor * pre_signs,
        const ggml_tensor * post_signs,
        int64_t fwht_n,
        ggml_tensor * dst) {
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32 ||
        ggml_nelements(src) != ggml_nelements(dst) || ggml_nelements(src) % fwht_n != 0) {
        return false;
    }
    if (pre_signs && (pre_signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre_signs) || pre_signs->ne[0] % fwht_n != 0)) {
        return false;
    }
    if (post_signs && (post_signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(post_signs) || post_signs->ne[0] % fwht_n != 0)) {
        return false;
    }
    if (src->type == GGML_TYPE_F32) {
        if (pre_signs && !post_signs) return ggml_cuda_op_fwht_fused_launch<float, true, false>(ctx, src, pre_signs, nullptr, fwht_n, dst);
        if (!pre_signs && post_signs) return ggml_cuda_op_fwht_fused_launch<float, false, true>(ctx, src, nullptr, post_signs, fwht_n, dst);
        if (pre_signs && post_signs)  return ggml_cuda_op_fwht_fused_launch<float, true, true>(ctx, src, pre_signs, post_signs, fwht_n, dst);
        return ggml_cuda_op_fwht_fused_launch<float, false, false>(ctx, src, nullptr, nullptr, fwht_n, dst);
    }
    if (src->type == GGML_TYPE_F16) {
        if (pre_signs && !post_signs) return ggml_cuda_op_fwht_fused_launch<half, true, false>(ctx, src, pre_signs, nullptr, fwht_n, dst);
        if (!pre_signs && post_signs) return ggml_cuda_op_fwht_fused_launch<half, false, true>(ctx, src, nullptr, post_signs, fwht_n, dst);
        if (pre_signs && post_signs)  return ggml_cuda_op_fwht_fused_launch<half, true, true>(ctx, src, pre_signs, post_signs, fwht_n, dst);
        return ggml_cuda_op_fwht_fused_launch<half, false, false>(ctx, src, nullptr, nullptr, fwht_n, dst);
    }
    return false;
}

template <typename src_t, ggml_type dst_type, bool has_pre>
static bool ggml_cuda_op_fwht_set_rows_launch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * pre_signs,
        int64_t fwht_n, const ggml_tensor * idxs, ggml_tensor * dst_set_rows) {
    const int64_t rows             = ggml_nelements(src) / fwht_n;
    const int     blocks_per_token = (int) (dst_set_rows->ne[0] / fwht_n);
    const int     pre_nb           = has_pre ? (int) (pre_signs->ne[0] / fwht_n) : 1;

    const src_t *   src_d  = (const src_t *)   src->data;
    const float *   pre_d  = has_pre ? (const float *) pre_signs->data : nullptr;
    const int64_t * idxs_d = (const int64_t *) idxs->data;
    char *          dst_d  = (char *)          dst_set_rows->data;

    const int rows_per_block = 4;
    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;
    const ggml_cuda_kernel_launch_params launch_params(dim3(num_blocks, 1, 1), dim3(32, rows_per_block, 1), 0, ctx.stream());
    const float scale = 1.0f / sqrtf((float) fwht_n);

    switch (fwht_n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_set_rows_cuda<64, src_t, dst_type, has_pre>, launch_params, src_d, pre_d, idxs_d, dst_d, rows, blocks_per_token, pre_nb, dst_set_rows->nb[1], scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_set_rows_cuda<128, src_t, dst_type, has_pre>, launch_params, src_d, pre_d, idxs_d, dst_d, rows, blocks_per_token, pre_nb, dst_set_rows->nb[1], scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_set_rows_cuda<256, src_t, dst_type, has_pre>, launch_params, src_d, pre_d, idxs_d, dst_d, rows, blocks_per_token, pre_nb, dst_set_rows->nb[1], scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_set_rows_cuda<512, src_t, dst_type, has_pre>, launch_params, src_d, pre_d, idxs_d, dst_d, rows, blocks_per_token, pre_nb, dst_set_rows->nb[1], scale);
            return true;
        default:
            return false;
    }
}

template <typename src_t, bool has_pre>
static bool ggml_cuda_op_fwht_set_rows_dispatch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * pre_signs,
        int64_t fwht_n, const ggml_tensor * idxs, ggml_tensor * dst_set_rows) {
    switch (dst_set_rows->type) {
        case GGML_TYPE_Q8_0:
            return ggml_cuda_op_fwht_set_rows_launch<src_t, GGML_TYPE_Q8_0, has_pre>(ctx, src, pre_signs, fwht_n, idxs, dst_set_rows);
        case GGML_TYPE_Q4_0:
            return ggml_cuda_op_fwht_set_rows_launch<src_t, GGML_TYPE_Q4_0, has_pre>(ctx, src, pre_signs, fwht_n, idxs, dst_set_rows);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_set_rows_launch<src_t, GGML_TYPE_F16, has_pre>(ctx, src, pre_signs, fwht_n, idxs, dst_set_rows);
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_set_rows_launch<src_t, GGML_TYPE_F32, has_pre>(ctx, src, pre_signs, fwht_n, idxs, dst_set_rows);
        default:
            return false;
    }
}

bool ggml_cuda_op_fwht_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        const ggml_tensor * pre_signs,
        int64_t fwht_n,
        const ggml_tensor * idxs,
        ggml_tensor * dst_set_rows) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (warp_size != 32) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(idxs) || idxs->type != GGML_TYPE_I64 ||
        dst_set_rows->ne[2] != 1 || dst_set_rows->ne[3] != 1 ||
        dst_set_rows->ne[0] % fwht_n != 0 || ggml_nelements(src) != dst_set_rows->ne[0] * idxs->ne[0]) {
        return false;
    }
    if (pre_signs && (pre_signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre_signs) || pre_signs->ne[0] % fwht_n != 0)) {
        return false;
    }
    if (src->type == GGML_TYPE_F32) {
        return pre_signs
            ? ggml_cuda_op_fwht_set_rows_dispatch<float, true>(ctx, src, pre_signs, fwht_n, idxs, dst_set_rows)
            : ggml_cuda_op_fwht_set_rows_dispatch<float, false>(ctx, src, nullptr, fwht_n, idxs, dst_set_rows);
    }
    if (src->type == GGML_TYPE_F16) {
        return pre_signs
            ? ggml_cuda_op_fwht_set_rows_dispatch<half, true>(ctx, src, pre_signs, fwht_n, idxs, dst_set_rows)
            : ggml_cuda_op_fwht_set_rows_dispatch<half, false>(ctx, src, nullptr, fwht_n, idxs, dst_set_rows);
    }
    return false;
}
