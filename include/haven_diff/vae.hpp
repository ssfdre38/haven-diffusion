// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/arena.hpp"
#include "haven_diff/backend.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/weights.hpp"

#include <memory>
#include <string>

namespace haven_diff {

struct VaeDecodeOptions {
    float scale_factor = 0.13025f; // SDXL default (0.18215 for SD1.5, 0.3611 for Flux 16ch)
    int tile_size = 64;            // Latent tile size (64 -> 512px RGB); 0 = untiled full-frame
    int tile_overlap = 8;          // Latent overlap (8 -> 64px smooth feathered blend)
    float shift_factor = 0.0f;     // Latent shift (0.0 for SD1.5/SDXL, 0.1159 for Flux 16ch)
};

/// Clean-room Tiny AutoEncoder for Stable Diffusion (TAESD) fast 8x latent decoder.
class TaesdDecoder final : public IVaeDecoder {
public:
    TaesdDecoder(const WeightArchive& archive,
                 IDiffBackend& backend,
                 std::string prefix = "");

    static std::unique_ptr<TaesdDecoder> create_auto(const WeightArchive& archive,
                                                     IDiffBackend& backend,
                                                     std::string& error);

    bool decode_to_f32(const TensorBuffer& latent,
                       TensorBuffer& out_rgb_nchw,
                       std::string& error);

    bool decode(const TensorBuffer& latent,
                ImageRgb8& out_image,
                std::string& error) override;

private:
    bool run_taesd_block(const std::string& block_prefix,
                         const float* input,
                         float* output,
                         int channels,
                         int h,
                         int w,
                         std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    ScratchArena arena_;
};

/// Clean-room AutoencoderKL VAE decoder (SDXL / SD1.5) with low-RAM feathered spatial tiling.
class AutoencoderKlDecoder final : public IVaeDecoder {
public:
    AutoencoderKlDecoder(const WeightArchive& archive,
                         IDiffBackend& backend,
                         std::string prefix = "",
                         VaeDecodeOptions options = {});

    static std::unique_ptr<AutoencoderKlDecoder> create_auto(const WeightArchive& archive,
                                                             IDiffBackend& backend,
                                                             std::string& error,
                                                             VaeDecodeOptions options = {});

    const VaeDecodeOptions& options() const noexcept { return opts_; }
    void set_options(VaeDecodeOptions opts) noexcept { opts_ = opts; }

    /// Decodes latent [1, 4, H, W] -> RGB float [1, 3, 8H, 8W] in range [0, 1].
    bool decode_to_f32(const TensorBuffer& latent,
                       TensorBuffer& out_rgb_nchw,
                       std::string& error);

    bool decode(const TensorBuffer& latent,
                ImageRgb8& out_image,
                std::string& error) override;

private:
    bool decode_tile_f32(const float* lat_tile,
                         int lat_c,
                         int th,
                         int tw,
                         float* rgb_tile_out,
                         std::string& error);

    bool run_resnet_block(const std::string& block_prefix,
                          const float* input,
                          float* output,
                          int& in_out_channels,
                          int h,
                          int w,
                          std::string& error);

    bool run_mid_attention(const std::string& attn_prefix,
                           const float* input,
                           float* output,
                           int channels,
                           int h,
                           int w,
                           std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    VaeDecodeOptions opts_;
    ScratchArena arena_;
};

/// Clean-room AutoencoderKL VAE encoder (SDXL / SD1.5) for img2img & inpainting pipelines.
class AutoencoderKlEncoder final : public IVaeEncoder {
public:
    AutoencoderKlEncoder(const WeightArchive& archive,
                         IDiffBackend& backend,
                         std::string prefix = "",
                         float scale_factor = 0.13025f,
                         float shift_factor = 0.0f);

    static std::unique_ptr<AutoencoderKlEncoder> create_auto(const WeightArchive& archive,
                                                             IDiffBackend& backend,
                                                             std::string& error,
                                                             float scale_factor = 0.13025f,
                                                             float shift_factor = 0.0f);

    bool encode(const ImageRgb8& image,
                TensorBuffer& out_latent,
                std::string& error) override;

private:
    bool run_resnet_block(const std::string& block_prefix,
                          const float* input,
                          float* output,
                          int& in_out_channels,
                          int h,
                          int w,
                          std::string& error);

    bool run_mid_attention(const std::string& attn_prefix,
                           const float* input,
                           float* output,
                           int channels,
                           int h,
                           int w,
                           std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::string prefix_;
    float scale_factor_ = 0.13025f;
    float shift_factor_ = 0.0f;
    ScratchArena arena_;
};

} // namespace haven_diff
