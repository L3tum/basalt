// SPDX-License-Identifier: MIT
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp),
// ggml/src/ggml-cuda/quantize.cuh.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#pragma once

#include "mmq.cuh"
#include "mmq_common.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// Quantizes `ne1` rows of `ne0` floats (row i taken from x + ids[i] * s01 when `ids` is given) to block_q8_1_mmq,
// in the scale layout the weights of `type_x` multiply against.
// `row_bounds` (a device table of `row_n` + 1 entries: the row range is [row_bounds[0], row_bounds[row_n])): the
// grid covers all `ne1`
// rows but only rows in that range are written - the GPU-grouped prompt path launches the per-group kernels over
// the whole layer from device-side row offsets, with no host sync (the grid is worst-case, like the fused kernels').
void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, ggml_type type_x,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream,
        const int32_t * row_bounds = nullptr, int row_n = 0);

// Fused clamped SwiGLU + block_q8_1_mmq quantization (requires ne00 % 4 == 0): if up == nullptr, gate is split
// [r][2*ne00] (gate then up); otherwise gate and up are separate [r][ne00] matrices. Optional per-expert NVFP4 scale
// tails apply s_gate/s_up/s_down.  `row_bounds`/`row_n` as in quantize_mmq_q8_1_cuda.
void swiglu_clamped_quantize_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, ggml_type type_x,
        int64_t ne00, int64_t ne0, int64_t rows, float limit,
        const uint8_t * const * tail_ptrs, const uint8_t * tail_blobs, size_t tail_stride, size_t tail_off,
        const int32_t * tail_bounds, int tail_n, cudaStream_t stream,
        const int32_t * row_bounds = nullptr, int row_n = 0);

// Same as above, compiled without -use_fast_math (IEEE expf / division; unclamped when limit <= 0).
void swiglu_clamped_quantize_exact_mmq_q8_1_cuda(
        const float * gate, const float * up, void * vy, ggml_type type_x,
        int64_t ne00, int64_t ne0, int64_t rows, float limit,
        const uint8_t * const * tail_ptrs, const uint8_t * tail_blobs, size_t tail_stride, size_t tail_off,
        const int32_t * tail_bounds, int tail_n, cudaStream_t stream,
        const int32_t * row_bounds = nullptr, int row_n = 0);
