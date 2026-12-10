// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/arena.hpp"

#include <cstddef>
#include <cstdint>

namespace haven_diff::compute {

// Scalar & batch precision conversions
float f16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_f16(float f) noexcept;
float bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16(float f) noexcept;
float f8_e4m3_to_f32(uint8_t v) noexcept;
uint8_t f32_to_f8_e4m3(float f) noexcept;

void convert_f16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept;
void convert_bf16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept;
void convert_f8_e4m3_to_f32(const uint8_t* src, float* dst, size_t count) noexcept;

// High-throughput register-blocked AVX2/FMA GEMM
/// Computes C[M, N] = A[M, K] * (B_transposed ? B[N, K]^T : B[K, N]).
void matmul_f32(const float* A,
                const float* B,
                float* C,
                size_t M,
                size_t N,
                size_t K,
                bool B_transposed = true) noexcept;

/// Mixed-precision GEMM: C[M, N] = A[M, K] * B_f16[N, K]^T (zero-copy F16 weights via F16C/AVX2).
void matmul_f32_f16(const float* A,
                    const uint16_t* B_f16,
                    float* C,
                    size_t M,
                    size_t N,
                    size_t K) noexcept;

/// Mixed-precision GEMM: C[M, N] = A[M, K] * B_bf16[N, K]^T (zero-copy BF16 weights via AVX2).
void matmul_f32_bf16(const float* A,
                     const uint16_t* B_bf16,
                     float* C,
                     size_t M,
                     size_t N,
                     size_t K) noexcept;

/// Mixed-precision GEMM: C[M, N] = A[M, K] * B_f8[N, K]^T (FP8 E4M3FN weights for Flux).
void matmul_f32_f8_e4m3(const float* A,
                        const uint8_t* B_f8,
                        float* C,
                        size_t M,
                        size_t N,
                        size_t K) noexcept;

// Convolutions (spatial-tiled im2col + Winograd F(2x2, 3x3), workspace-backed)
/// Direct spatial-tiled NCHW Conv2D (1x1 fast path + tiled im2col + blocked GEMM); bias & arena optional.
void conv2d_im2col_tiled_f32(const float* input,
                             const float* weight,
                             const float* bias,
                             float* output,
                             int c_in,
                             int h_in,
                             int w_in,
                             int c_out,
                             int k_h,
                             int k_w,
                             int stride = 1,
                             int padding = 0,
                             ScratchArena* arena = nullptr) noexcept;

/// Fast Winograd F(2x2, 3x3) NCHW Conv2D for k_h=3, k_w=3, stride=1, padding=1.
void conv2d_3x3_winograd_f32(const float* input,
                             const float* weight,
                             const float* bias,
                             float* output,
                             int c_in,
                             int h_in,
                             int w_in,
                             int c_out,
                             ScratchArena* arena = nullptr) noexcept;

/// Fused F16-weight Winograd F(2x2, 3x3) NCHW Conv2D (eliminates F16->F32 weight materialization).
void conv2d_3x3_winograd_f16w_f32(const float* input,
                                  const uint16_t* weight_f16,
                                  const float* bias,
                                  float* output,
                                  int c_in,
                                  int h_in,
                                  int w_in,
                                  int c_out,
                                  ScratchArena* arena = nullptr) noexcept;

/// Auto-dispatching NCHW Conv2D (selects 1x1 direct GEMM, Winograd 3x3, or tiled im2col).
void conv2d_nchw_f32(const float* input,
                     const float* weight,
                     const float* bias,
                     float* output,
                     int c_in,
                     int h_in,
                     int w_in,
                     int c_out,
                     int k_h,
                     int k_w,
                     int stride = 1,
                     int padding = 0,
                     ScratchArena* arena = nullptr) noexcept;

// Tiled online FlashAttention-2 (supports self-attention, cross-attention, GQA, causal & additive masks)
/// Q: [num_heads, seq_q, head_dim], K/V: [num_kv_heads, seq_kv, head_dim], O: [num_heads, seq_q, head_dim].
/// If scale <= 0, uses 1 / sqrt(head_dim). Optional attn_mask is [seq_q, seq_kv] additive float mask.
void flash_attention_f32(const float* Q,
                         const float* K,
                         const float* V,
                         float* O,
                         int num_heads,
                         int num_kv_heads,
                         int seq_q,
                         int seq_kv,
                         int head_dim,
                         float scale = 0.0f,
                         bool causal = false,
                         const float* attn_mask = nullptr) noexcept;

// Normalization, activations, spatial ops & 2D RoPE
/// Applies GroupNorm (+ optional affine gamma/beta) and optional SiLU activation in-place over NCHW [C, H, W].
void group_norm_f32(float* x,
                    const float* gamma,
                    const float* beta,
                    int channels,
                    int height,
                    int width,
                    int num_groups,
                    float eps = 1e-5f,
                    bool apply_silu = false) noexcept;

/// Applies LayerNorm in-place across the last dimension `dim` for `rows` tokens.
void layer_norm_f32(float* x,
                    const float* gamma,
                    const float* beta,
                    size_t rows,
                    size_t dim,
                    float eps = 1e-5f) noexcept;

/// Applies RMSNorm in-place across the last dimension `dim` for `rows` tokens.
void rms_norm_f32(float* x,
                  const float* gamma,
                  size_t rows,
                  size_t dim,
                  float eps = 1e-6f) noexcept;

void silu_inplace_f32(float* x, size_t count) noexcept;
void gelu_inplace_f32(float* x, size_t count, bool approx_tanh = true) noexcept;
void quick_gelu_inplace_f32(float* x, size_t count) noexcept;
void relu_inplace_f32(float* x, size_t count) noexcept;

/// Gated GELU: input [rows, 2 * hidden] -> out[r, j] = in[r, j] * gelu(in[r, j + hidden]).
void geglu_f32(const float* input, float* output, size_t rows, size_t hidden, bool approx_tanh = true) noexcept;

void softmax_inplace_f32(float* x, size_t count) noexcept;

/// Nearest-neighbor 2x spatial upsample for NCHW [C, H, W] -> [C, 2H, 2W].
void upsample_nearest2x_nchw_f32(const float* input, float* output, int channels, int height, int width) noexcept;

/// Applies 2D axial RoPE in-place to [num_heads, height * width, head_dim] (splits head_dim evenly between Y and X).
void apply_rope_2d_f32(float* x,
                       int num_heads,
                       int height,
                       int width,
                       int head_dim,
                       float theta = 10000.0f) noexcept;

bool has_avx2_runtime() noexcept;

} // namespace haven_diff::compute
