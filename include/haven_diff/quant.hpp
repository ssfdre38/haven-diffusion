// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/tensor.hpp"

#include <cstddef>
#include <cstdint>

namespace haven_diff::quant {

// Standard GGUF block layouts (packed byte-exact)
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL must be 18 bytes");

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");
#pragma pack(pop)

// Row dequantization (row_elems must be a multiple of the dtype's block size)
bool dequantize_row(DType dtype, const uint8_t* src, float* dst, size_t row_elems) noexcept;

/// Dequantizes any 1D/ND TensorView (F32/F16/BF16/FP8/quantized) row-by-row into contiguous F32 dst.
bool dequantize_tensor(const TensorView& tv, float* dst, size_t dst_elems) noexcept;

// Row quantization helpers (for parity tests and offline baking)
bool quantize_row(DType dtype, const float* src, uint8_t* dst, size_t row_elems) noexcept;

// Fused AVX2+FMA quantized dot product: dot(a[K], q_row[K]) without materializing F32 weights
float dot_f32_quant(DType dtype, const float* a, const uint8_t* q_row, size_t K) noexcept;

/// Fused Quantized GEMM: C[M, N] = A[M, K] * B_quant[N, K]^T.
/// Returns false if dtype is unsupported or K is not a multiple of block size.
bool matmul_f32_quant(const float* A,
                      DType weight_dtype,
                      const uint8_t* B_quant,
                      float* C,
                      size_t M,
                      size_t N,
                      size_t K) noexcept;

/// Unified Linear projection: output[M, N] = input[M, K] * weight[N, K]^T + optional bias[N].
/// Dispatches directly across F32, F16, BF16, F8_E4M3, Q4_0, Q8_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS.
bool linear_f32(const float* input,
                const TensorView& weight,
                const TensorView* bias,
                float* output,
                size_t M) noexcept;

} // namespace haven_diff::quant
