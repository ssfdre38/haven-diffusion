// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/backend.hpp"
#include "haven_diff/clip.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/t5.hpp"
#include "haven_diff/weights.hpp"

#include <memory>
#include <string>

namespace haven_diff {

struct FluxDitConfig {
    int latent_channels = 16;
    int patch_size = 2;
    int in_channels = 64;     // latent_channels * patch_size^2
    int hidden_size = 3072;
    int num_heads = 24;
    int head_dim = 128;
    int context_in_dim = 4096;
    int vec_in_dim = 768;
    int double_depth = 19;
    int single_depth = 38;
    int mlp_dim = 12288;
    bool guidance_embed = true; // true for Flux.1-dev, false for Flux.1-schnell
    float rope_theta = 10000.0f;
};

/// Clean-room Flux.1 (dev / schnell) Dual-Stream + Single-Stream MMDiT Denoiser
/// with 3-axis RoPE, QK-RMSNorm, adaLN-Zero, and Rectified Flow velocity prediction.
class FluxDitDenoiser final : public IDenoiser {
public:
    FluxDitDenoiser(const WeightArchive& archive,
                    IDiffBackend& backend,
                    std::string prefix,
                    FluxDitConfig cfg);

    static std::unique_ptr<FluxDitDenoiser> create_auto(const WeightArchive& archive,
                                                        IDiffBackend& backend,
                                                        std::string& error);

    ModelFamily family() const noexcept override { return ModelFamily::FluxDiT; }
    int latent_channels() const noexcept override { return cfg_.latent_channels; }
    int spatial_compression() const noexcept override { return 8; }
    PredictionType prediction_type() const noexcept override { return PredictionType::FlowVelocity; }
    const FluxDitConfig& config() const noexcept { return cfg_; }

    bool predict(const TensorBuffer& latent,
                 double timestep,
                 const Conditioning& cond,
                 TensorBuffer& out,
                 std::string& error) override;

private:
    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    FluxDitConfig cfg_;
};

/// Dual CLIP-L (pooled 768) + T5-XXL (context 4096) conditioning encoder for Flux pipelines.
class FluxConditioningEncoder final : public ITextEncoder {
public:
    FluxConditioningEncoder(std::unique_ptr<ITextEncoder> clip_l,
                            std::unique_ptr<ITextEncoder> t5_xxl);

    bool encode(const std::string& prompt, Conditioning& out, std::string& error) override;

private:
    std::unique_ptr<ITextEncoder> clip_l_;
    std::unique_ptr<ITextEncoder> t5_xxl_;
};

} // namespace haven_diff
