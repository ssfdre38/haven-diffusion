// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/arena.hpp"
#include "haven_diff/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace haven_diff {

enum class BackendKind : uint8_t {
    CpuAvx2 = 0,
    Cuda = 1,
    TpuPjrt = 2,
};

/// Pluggable compute backend interface so model graphs (DiffusionForge DiT, Flux, SDXL, VAE, CLIP/T5)
/// stay decoupled from hardware execution (CPU AVX2, CUDA, Cloud TPU PJRT).
class IDiffBackend {
public:
    virtual ~IDiffBackend() = default;

    virtual BackendKind kind() const noexcept = 0;
    virtual const char* name() const noexcept = 0;

    virtual bool linear(const float* input,
                        const TensorView& weight,
                        const TensorView* bias,
                        float* output,
                        size_t M) noexcept = 0;

    virtual void matmul(const float* A,
                        const float* B,
                        float* C,
                        size_t M,
                        size_t N,
                        size_t K,
                        bool B_transposed = true) noexcept = 0;

    virtual bool conv2d_nchw(const float* input,
                             const TensorView& weight,
                             const TensorView* bias,
                             float* output,
                             int c_in,
                             int h_in,
                             int w_in,
                             int c_out,
                             int k_h,
                             int k_w,
                             int stride = 1,
                             int padding = 0,
                             ScratchArena* arena = nullptr) noexcept = 0;

    virtual void flash_attention(const float* Q,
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
                                 const float* attn_mask = nullptr) noexcept = 0;

    virtual void group_norm(float* x,
                            const float* gamma,
                            const float* beta,
                            int channels,
                            int height,
                            int width,
                            int num_groups,
                            float eps = 1e-5f,
                            bool apply_silu = false) noexcept = 0;

    virtual void layer_norm(float* x,
                            const float* gamma,
                            const float* beta,
                            size_t rows,
                            size_t dim,
                            float eps = 1e-5f) noexcept = 0;

    virtual void rms_norm(float* x,
                          const float* gamma,
                          size_t rows,
                          size_t dim,
                          float eps = 1e-6f) noexcept = 0;

    virtual void silu_inplace(float* x, size_t count) noexcept = 0;
    virtual void gelu_inplace(float* x, size_t count, bool approx_tanh = true) noexcept = 0;
    virtual void quick_gelu_inplace(float* x, size_t count) noexcept = 0;
    virtual void relu_inplace(float* x, size_t count) noexcept = 0;
    virtual void geglu(const float* input, float* output, size_t rows, size_t hidden, bool approx_tanh = true) noexcept = 0;
    virtual void upsample_nearest2x(const float* input, float* output, int channels, int height, int width) noexcept = 0;
    virtual void rope_2d(float* x, int num_heads, int height, int width, int head_dim, float theta = 10000.0f) noexcept = 0;
};

std::unique_ptr<IDiffBackend> create_cpu_backend();

} // namespace haven_diff
