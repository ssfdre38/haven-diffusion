// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/arena.hpp"
#include "haven_diff/backend.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/weights.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_diff {

/// Clean-room tokenizer matching Barrer Software DiffusionForge CleanRoomTokenizer 1:1.
class CleanRoomTokenizer {
public:
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kUnkId = 1;
    static constexpr int32_t kBosId = 2;
    static constexpr int32_t kEosId = 3;

    CleanRoomTokenizer();

    bool load_from_json_string(const std::string& json, std::string& error);
    bool load_from_file(const std::string& path, std::string& error);

    size_t vocab_size() const noexcept { return vocab_.size(); }

    void encode(const std::string& text,
                int max_length,
                std::vector<int32_t>& out_ids,
                std::vector<uint8_t>& out_mask) const;

private:
    std::unordered_map<std::string, int32_t> vocab_;
};

/// Clean-room Text Transformer encoder matching DiffusionForge CleanRoomTextEncoder 1:1.
class CleanRoomTextEncoder final : public ITextEncoder {
public:
    CleanRoomTextEncoder(const WeightArchive& archive,
                         IDiffBackend& backend,
                         std::shared_ptr<CleanRoomTokenizer> tokenizer,
                         std::string prefix,
                         int num_heads,
                         int max_tokens);

    static std::unique_ptr<CleanRoomTextEncoder> create_auto(const WeightArchive& archive,
                                                             IDiffBackend& backend,
                                                             std::shared_ptr<CleanRoomTokenizer> tokenizer,
                                                             std::string& error);

    bool encode(const std::string& prompt, Conditioning& out, std::string& error) override;

private:
    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::shared_ptr<CleanRoomTokenizer> tokenizer_;
    std::string prefix_;
    int vocab_size_ = 4096;
    int hidden_dim_ = 384;
    int depth_ = 4;
    int num_heads_ = 6;
    int max_tokens_ = 64;
};

struct HavenDitConfig {
    int latent_channels = 4;
    int patch_size = 2;
    int hidden_dim = 384;
    int depth = 8;
    int num_heads = 6;
    int swiglu_dim = 1024;
    int text_dim = 384;
    int vae_downsample = 4;
    float rope_theta = 10000.0f;
};

/// Clean-room DiffusionForge HavenDiT (Rectified Flow + 2D Axial RoPE + QK-RMSNorm + SwiGLU + adaLN-Zero).
class HavenDitDenoiser final : public IDenoiser {
public:
    HavenDitDenoiser(const WeightArchive& archive,
                     IDiffBackend& backend,
                     std::string prefix,
                     HavenDitConfig cfg);

    static std::unique_ptr<HavenDitDenoiser> create_auto(const WeightArchive& archive,
                                                         IDiffBackend& backend,
                                                         std::string& error);

    ModelFamily family() const noexcept override { return ModelFamily::DiffusionForgeDiT; }
    int latent_channels() const noexcept override { return cfg_.latent_channels; }
    int spatial_compression() const noexcept override { return cfg_.vae_downsample; }
    PredictionType prediction_type() const noexcept override { return PredictionType::FlowVelocity; }
    const HavenDitConfig& config() const noexcept { return cfg_; }

    bool predict(const TensorBuffer& latent,
                 double timestep,
                 const Conditioning& cond,
                 TensorBuffer& out,
                 std::string& error) override;

private:
    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    HavenDitConfig cfg_;
};

/// Clean-room DiffusionForge CleanRoomVAE Decoder (4x or 8x upsampling, 4ch or 16ch latents).
class CleanRoomVaeDecoder final : public IVaeDecoder {
public:
    CleanRoomVaeDecoder(const WeightArchive& archive,
                        IDiffBackend& backend,
                        std::string prefix,
                        int latent_channels,
                        int base_channels,
                        int downsample_factor,
                        float scaling_factor);

    static std::unique_ptr<CleanRoomVaeDecoder> create_auto(const WeightArchive& archive,
                                                            IDiffBackend& backend,
                                                            std::string& error);

    int downsample_factor() const noexcept { return downsample_factor_; }
    int latent_channels() const noexcept { return latent_channels_; }

    bool decode(const TensorBuffer& latent, ImageRgb8& out_image, std::string& error) override;

private:
    bool run_resblock(const std::string& pfx, const float* in, float* out, int in_ch, int out_ch, int h, int w, std::string& error);
    bool run_mid_attention(const std::string& pfx, const float* in, float* out, int ch, int h, int w, std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    int latent_channels_ = 4;
    int base_channels_ = 64;
    int downsample_factor_ = 4;
    float scaling_factor_ = 1.0f;
    ScratchArena arena_;
};

/// Clean-room DiffusionForge CleanRoomVAE Encoder (enables img2img/inpainting on HavenBundle models).
class CleanRoomVaeEncoder final : public IVaeEncoder {
public:
    CleanRoomVaeEncoder(const WeightArchive& archive,
                        IDiffBackend& backend,
                        std::string prefix,
                        int latent_channels,
                        int base_channels,
                        int downsample_factor,
                        float scaling_factor);

    static std::unique_ptr<CleanRoomVaeEncoder> create_auto(const WeightArchive& archive,
                                                            IDiffBackend& backend,
                                                            std::string& error);

    bool encode(const ImageRgb8& image, TensorBuffer& out_latent, std::string& error) override;

private:
    bool run_resblock(const std::string& pfx, const float* in, float* out, int in_ch, int out_ch, int h, int w, std::string& error);
    bool run_mid_attention(const std::string& pfx, const float* in, float* out, int ch, int h, int w, std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    int latent_channels_ = 4;
    int base_channels_ = 64;
    int downsample_factor_ = 4;
    float scaling_factor_ = 1.0f;
    ScratchArena arena_;
};

} // namespace haven_diff
