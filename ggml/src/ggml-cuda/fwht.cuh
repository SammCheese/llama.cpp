#pragma once

#include "common-context.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// Fused [pre_signs *] FWHT [* post_signs] -> F32 dst.
bool ggml_cuda_op_fwht_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        const ggml_tensor * pre_signs,
        const ggml_tensor * post_signs,
        int64_t fwht_n,
        ggml_tensor * dst);

// Fused [pre_signs *] FWHT -> SET_ROWS (quantizes directly to Q8_0 / Q4_0 / F16 / F32 KV cache).
bool ggml_cuda_op_fwht_set_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        const ggml_tensor * pre_signs,
        int64_t fwht_n,
        const ggml_tensor * idxs,
        ggml_tensor * dst_set_rows);
