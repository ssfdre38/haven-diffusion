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
#include <vector>

namespace haven_diff {

// Base64 codec (zero dependencies)
std::string base64_encode(const uint8_t* data, size_t len);
bool base64_decode(const std::string& b64, std::vector<uint8_t>& out);

// Clean-room PNG & PPM codecs (full RFC 1951 inflate + PNG filter decode + stored PNG encode)
bool encode_png_memory(const ImageRgb8& image, std::vector<uint8_t>& out_bytes, std::string& error);
bool decode_png_memory(const uint8_t* data, size_t len, ImageRgb8& out_image, std::string& error);
bool load_png(const std::string& path, ImageRgb8& out_image, std::string& error);
bool load_ppm(const std::string& path, ImageRgb8& out_image, std::string& error);
bool load_image_auto(const std::string& path, ImageRgb8& out_image, std::string& error);

// High-quality Mitchell-Netravali (B=1/3, C=1/3) cubic resampler
ImageRgb8 resize_mitchell_rgb8(const ImageRgb8& src, int dst_width, int dst_height);

// Anti-overshoot de-halo post-filter (local 3x3 min/max clamped edge refinement)
void apply_dehalo_rgb8(ImageRgb8& img, float strength = 0.25f, float overshoot_limit = 6.0f) noexcept;

/// Golden Parity metrics between two equal-dimension RGB8 images (PSNR, SSIM, cosine, MSE).
struct ImageParityMetrics {
    bool valid = false;
    double mse = 0.0;
    double psnr_db = 0.0;
    double ssim = 0.0;
    double cosine = 0.0;
    int max_abs_diff = 0;
};

ImageParityMetrics compute_image_parity(const ImageRgb8& a, const ImageRgb8& b) noexcept;

/// Clean-room tiled RRDBNet ESRGAN (x2 / x4) upscaler for Safetensors/GGUF weights
/// with feathered overlap blending, optional Mitchell target resize, and anti-overshoot de-halo.
class EsrganUpscaler {
public:
    EsrganUpscaler(const WeightArchive& archive,
                   IDiffBackend& backend,
                   int scale = 4,
                   int num_blocks = 23,
                   int num_feat = 64,
                   int num_grow = 32);

    static std::unique_ptr<EsrganUpscaler> create_auto(const WeightArchive& archive,
                                                       IDiffBackend& backend,
                                                       std::string& error);

    int scale() const noexcept { return scale_; }

    bool upscale(const ImageRgb8& input,
                 ImageRgb8& output,
                 std::string& error,
                 int tile_size = 128,
                 int tile_overlap = 12,
                 bool apply_dehalo = true);

private:
    bool upscale_tile(const float* in_chw, int h, int w, float* out_chw, std::string& error);
    bool run_rdb(const std::string& p, const float* in, float* out, int h, int w, std::string& error);

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    int scale_ = 4;
    int num_blocks_ = 23;
    int num_feat_ = 64;
    int num_grow_ = 32;
    ScratchArena arena_;
};

} // namespace haven_diff
