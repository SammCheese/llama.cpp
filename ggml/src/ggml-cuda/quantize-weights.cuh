#pragma once

#include "common.cuh"

// GPU weight quantization.
//
// ggml quantizes weights on the CPU only (ggml-quants.c). llama-quantize's
// --target-bpw sweep quantizes a sample of every tensor into ~15 types to
// measure error, which makes that the dominant cost. These kernels run the
// same per-block algorithm as the *_ref/*_impl functions in ggml-quants.c,
// one thread per block, so the output is bit-identical to the CPU path.
//
// src/dst are host pointers; the copies are done here. Returns false when the
// type has no GPU kernel, and the caller falls back to ggml_quantize_chunk.
extern "C" GGML_BACKEND_API bool ggml_cuda_quantize_weights_supports(enum ggml_type type);

extern "C" GGML_BACKEND_API bool ggml_cuda_quantize_weights(
    enum ggml_type type,
    const float *  src,
    void *         dst,
    int64_t        nrows,
    int64_t        n_per_row,
    const float *  imatrix);
