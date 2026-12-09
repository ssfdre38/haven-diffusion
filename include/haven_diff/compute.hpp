#pragma once

#include <cstddef>
#include <cstdint>

namespace haven_diff::compute {

float f16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_f16(float f) noexcept;
float bf16_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16(float f) noexcept;

void convert_f16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept;
void convert_bf16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept;

/// Computes C[M, N] = A[M, K] * (B_transposed ? B[N, K]^T : B[K, N]).
void matmul_f32(const float* A,
                const float* B,
                float* C,
                size_t M,
                size_t N,
                size_t K,
                bool B_transposed = true) noexcept;

/// NCHW Conv2D via im2col + SIMD FMA matmul; bias may be nullptr.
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
                     int padding = 0) noexcept;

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

void silu_inplace_f32(float* x, size_t count) noexcept;
void softmax_inplace_f32(float* x, size_t count) noexcept;

bool has_avx2_runtime() noexcept;

} // namespace haven_diff::compute
