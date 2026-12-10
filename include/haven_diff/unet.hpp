// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/arena.hpp"
#include "haven_diff/backend.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/weights.hpp"

#include <memory>
#include <string>
#include <vector>

namespace haven_diff {

struct UnetConfig {
    ModelFamily family = ModelFamily::Sd15;
    std::string prefix = "model.diffusion_model.";
    int in_channels = 4;
    int out_channels = 4;
    int model_channels = 320;
    int time_embed_dim = 1280;
    int context_dim = 768;       // 768 for SD1.5, 2048 for SDXL
    int num_input_blocks = 12;   // 12 for SD1.5, 9 for SDXL
    int num_output_blocks = 12;  // 12 for SD1.5, 9 for SDXL
    bool has_label_emb = false;  // true for SDXL
    int label_emb_in_dim = 0;    // 2816 for SDXL
    int fixed_num_heads = 8;     // SD1.5: 8 heads; SDXL: 0 (uses fixed_head_dim)
    int fixed_head_dim = 64;     // SDXL: 64 per head
    float aesthetic_score = 6.0f;
};

/// Clean-room UNet denoiser supporting both SD1.5 and SDXL checkpoints (Safetensors & quantized GGUF)
/// via IDiffBackend and ScratchArena.
class UnetDenoiser final : public IDenoiser {
public:
    UnetDenoiser(const WeightArchive& archive,
                 IDiffBackend& backend,
                 UnetConfig config);

    /// Auto-detects SD1.5 or SDXL UNet layout, channel counts, and block depth from `archive`.
    static std::unique_ptr<UnetDenoiser> create_auto(const WeightArchive& archive,
                                                     IDiffBackend& backend,
                                                     std::string& error);

    const UnetConfig& config() const noexcept { return cfg_; }

    ModelFamily family() const noexcept override { return cfg_.family; }
    int latent_channels() const noexcept override { return cfg_.in_channels; }
    int spatial_compression() const noexcept override { return 8; }
    PredictionType prediction_type() const noexcept override { return PredictionType::Epsilon; }

    bool predict(const TensorBuffer& latent,
                 double timestep,
                 const Conditioning& cond,
                 TensorBuffer& out,
                 std::string& error) override;

private:
    bool compute_time_and_label_emb(double timestep,
                                    int target_h,
                                    int target_w,
                                    const Conditioning& cond,
                                    std::vector<float>& emb_out,
                                    std::string& error);

    bool run_resblock(const std::string& p,
                      const float* input,
                      int in_ch,
                      const float* emb,
                      int h,
                      int w,
                      std::vector<float>& output,
                      int& out_ch,
                      std::string& error);

    bool run_spatial_transformer(const std::string& p,
                                 std::vector<float>& x,
                                 int channels,
                                 int h,
                                 int w,
                                 const float* context,
                                 int seq_ctx,
                                 std::string& error);

    bool run_downsample(const std::string& p,
                        const float* input,
                        int channels,
                        int h,
                        int w,
                        std::vector<float>& output,
                        int& out_h,
                        int& out_w,
                        std::string& error);

    bool run_upsample(const std::string& p,
                      const float* input,
                      int channels,
                      int h,
                      int w,
                      std::vector<float>& output,
                      int& out_h,
                      int& out_w,
                      std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    UnetConfig cfg_;
    ScratchArena arena_;
};

} // namespace haven_diff
