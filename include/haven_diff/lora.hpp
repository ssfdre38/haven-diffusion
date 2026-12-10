// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/backend.hpp"
#include "haven_diff/weights.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_diff {

struct LoraDelta {
    TensorView down; // [rank, in_features] or [rank, c_in, k_h, k_w]
    TensorView up;   // [out_features, rank] or [c_out, rank, 1, 1]
    float scale = 1.0f; // strength * (alpha / rank)
    int out_slice_offset = 0; // non-zero for fused OpenCLIP QKV slices (0, D, 2D)
    int out_slice_len = 0;    // 0 = full output dimension
};

/// Non-destructive stack of zero-copy mmap'd LoRA adapters (SD1.5 & SDXL Kohya / Diffusers naming).
/// Maps LoRA tensors directly onto base checkpoint tensor names without copying or mutating base weights.
class LoraStack {
public:
    bool add_lora(const std::string& path,
                  float strength,
                  const WeightArchive& base_archive,
                  std::string& error);

    size_t adapter_count() const noexcept { return archives_.size(); }
    size_t matched_layer_count() const noexcept { return deltas_by_target_.size(); }
    size_t total_delta_count() const noexcept { return total_deltas_; }

    const std::vector<LoraDelta>* find_deltas(const std::string& base_tensor_name) const noexcept;

private:
    std::vector<std::unique_ptr<WeightArchive>> archives_;
    std::unordered_map<std::string, std::vector<LoraDelta>> deltas_by_target_;
    size_t total_deltas_ = 0;
};

/// Backend decorator that applies live non-destructive LoRA deltas on top of any IDiffBackend
/// (works uniformly over F32, F16, BF16, FP8, Q4_0, Q4_K, Q6_K, Q8_0, IQ4_XS base weights).
class LoraOverlayBackend final : public IDiffBackend {
public:
    LoraOverlayBackend(IDiffBackend& inner, const LoraStack& stack);

    BackendKind kind() const noexcept override { return inner_->kind(); }
    const char* name() const noexcept override { return inner_->name(); }

    bool linear(const float* input,
                const TensorView& weight,
                const TensorView* bias,
                float* output,
                size_t M) noexcept override;

    void matmul(const float* A,
                const float* B,
                float* C,
                size_t M,
                size_t N,
                size_t K,
                bool B_transposed = true) noexcept override;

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
                     int stride = 1,
                     int padding = 0,
                     ScratchArena* arena = nullptr) noexcept override;

    void flash_attention(const float* Q, const float* K, const float* V, float* O,
                         int num_heads, int num_kv_heads, int seq_q, int seq_kv, int head_dim,
                         float scale = 0.0f, bool causal = false, const float* attn_mask = nullptr) noexcept override;
    void group_norm(float* x, const float* gamma, const float* beta,
                    int channels, int height, int width, int num_groups,
                    float eps = 1e-5f, bool apply_silu = false) noexcept override;
    void layer_norm(float* x, const float* gamma, const float* beta,
                    size_t rows, size_t dim, float eps = 1e-5f) noexcept override;
    void rms_norm(float* x, const float* gamma, size_t rows, size_t dim, float eps = 1e-6f) noexcept override;
    void silu_inplace(float* x, size_t count) noexcept override;
    void gelu_inplace(float* x, size_t count, bool approx_tanh = true) noexcept override;
    void quick_gelu_inplace(float* x, size_t count) noexcept override;
    void relu_inplace(float* x, size_t count) noexcept override;
    void geglu(const float* input, float* output, size_t rows, size_t hidden, bool approx_tanh = true) noexcept override;
    void upsample_nearest2x(const float* input, float* output, int channels, int height, int width) noexcept override;
    void rope_2d(float* x, int num_heads, int height, int width, int head_dim, float theta = 10000.0f) noexcept override;

private:
    IDiffBackend* inner_;
    const LoraStack* stack_;
    ScratchArena arena_;
};

} // namespace haven_diff
