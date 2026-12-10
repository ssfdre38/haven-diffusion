// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/backend.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

namespace haven_diff {

namespace {

class CpuAvx2Backend final : public IDiffBackend {
public:
    BackendKind kind() const noexcept override { return BackendKind::CpuAvx2; }

    const char* name() const noexcept override {
        return compute::has_avx2_runtime() ? "CPU-AVX2-FMA" : "CPU-Scalar";
    }

    bool linear(const float* input,
                const TensorView& weight,
                const TensorView* bias,
                float* output,
                size_t M) noexcept override {
        return quant::linear_f32(input, weight, bias, output, M);
    }

    void matmul(const float* A,
                const float* B,
                float* C,
                size_t M,
                size_t N,
                size_t K,
                bool B_transposed) noexcept override {
        compute::matmul_f32(A, B, C, M, N, K, B_transposed);
    }

    bool conv2d_nchw(const float* input,
                     const TensorView& weight,
                     const TensorView* bias,
                     float* output,
                     int c_in,
                     int h_in,
                     int w_in,
                     int c_out,
                     int k_h,
                     int k_w,
                     int stride,
                     int padding,
                     ScratchArena* arena) noexcept override {
        if (!input || !output || !weight.valid()) return false;
        const size_t expected_elems = static_cast<size_t>(c_out) * static_cast<size_t>(c_in) *
                                      static_cast<size_t>(k_h) * static_cast<size_t>(k_w);
        if (static_cast<size_t>(weight.numel()) != expected_elems) return false;

        ScratchArena local_arena;
        ScratchArena& ws = arena ? *arena : local_arena;
        ScopedScratch scope(ws);

        const float* b_ptr = nullptr;
        if (bias && bias->valid()) {
            if (static_cast<size_t>(bias->numel()) < static_cast<size_t>(c_out)) return false;
            if (bias->dtype == DType::F32) {
                b_ptr = bias->as<float>();
            } else {
                float* b_tmp = ws.allocate<float>(static_cast<size_t>(c_out));
                if (!b_tmp) return false;
                if (!quant::dequantize_row(bias->dtype, bias->data, b_tmp, static_cast<size_t>(c_out))) {
                    return false;
                }
                b_ptr = b_tmp;
            }
        }

        // Fused F16-weight Winograd fast path: avoids allocating & dequantizing full F32 conv weights!
        if (weight.dtype == DType::F16 && k_h == 3 && k_w == 3 && stride == 1 && padding == 1 &&
            c_in >= 16 && c_out >= 16 && h_in >= 4 && w_in >= 4) {
            compute::conv2d_3x3_winograd_f16w_f32(input, weight.as<uint16_t>(), b_ptr, output,
                                                  c_in, h_in, w_in, c_out, &ws);
            return true;
        }

        const float* w_ptr = nullptr;
        if (weight.dtype == DType::F32) {
            w_ptr = weight.as<float>();
        } else {
            float* w_tmp = ws.allocate<float>(expected_elems);
            if (!w_tmp) return false;
            if (!quant::dequantize_tensor(weight, w_tmp, expected_elems)) {
                return false;
            }
            w_ptr = w_tmp;
        }

        compute::conv2d_nchw_f32(input, w_ptr, b_ptr, output,
                                 c_in, h_in, w_in, c_out, k_h, k_w, stride, padding, &ws);
        return true;
    }

    void flash_attention(const float* Q,
                         const float* K,
                         const float* V,
                         float* O,
                         int num_heads,
                         int num_kv_heads,
                         int seq_q,
                         int seq_kv,
                         int head_dim,
                         float scale,
                         bool causal,
                         const float* attn_mask) noexcept override {
        compute::flash_attention_f32(Q, K, V, O, num_heads, num_kv_heads, seq_q, seq_kv, head_dim,
                                     scale, causal, attn_mask);
    }

    void group_norm(float* x,
                    const float* gamma,
                    const float* beta,
                    int channels,
                    int height,
                    int width,
                    int num_groups,
                    float eps,
                    bool apply_silu) noexcept override {
        compute::group_norm_f32(x, gamma, beta, channels, height, width, num_groups, eps, apply_silu);
    }

    void layer_norm(float* x,
                    const float* gamma,
                    const float* beta,
                    size_t rows,
                    size_t dim,
                    float eps) noexcept override {
        compute::layer_norm_f32(x, gamma, beta, rows, dim, eps);
    }

    void rms_norm(float* x,
                  const float* gamma,
                  size_t rows,
                  size_t dim,
                  float eps) noexcept override {
        compute::rms_norm_f32(x, gamma, rows, dim, eps);
    }

    void silu_inplace(float* x, size_t count) noexcept override {
        compute::silu_inplace_f32(x, count);
    }

    void gelu_inplace(float* x, size_t count, bool approx_tanh) noexcept override {
        compute::gelu_inplace_f32(x, count, approx_tanh);
    }

    void quick_gelu_inplace(float* x, size_t count) noexcept override {
        compute::quick_gelu_inplace_f32(x, count);
    }

    void relu_inplace(float* x, size_t count) noexcept override {
        compute::relu_inplace_f32(x, count);
    }

    void geglu(const float* input, float* output, size_t rows, size_t hidden, bool approx_tanh) noexcept override {
        compute::geglu_f32(input, output, rows, hidden, approx_tanh);
    }

    void upsample_nearest2x(const float* input, float* output, int channels, int height, int width) noexcept override {
        compute::upsample_nearest2x_nchw_f32(input, output, channels, height, width);
    }

    void rope_2d(float* x, int num_heads, int height, int width, int head_dim, float theta) noexcept override {
        compute::apply_rope_2d_f32(x, num_heads, height, width, head_dim, theta);
    }
};

} // namespace

std::unique_ptr<IDiffBackend> create_cpu_backend() {
    return std::make_unique<CpuAvx2Backend>();
}

} // namespace haven_diff
