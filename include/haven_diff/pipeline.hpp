// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/scheduler.hpp"
#include "haven_diff/tensor.hpp"
#include "haven_diff/weights.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace haven_diff {

enum class ModelFamily : uint8_t {
    Unknown = 0,
    Sdxl = 1,
    FluxDiT = 2,
    Sd15 = 3,
    DiffusionForgeDiT = 4,
    VaeStandalone = 5,
    TextEncoderStandalone = 6,
};

struct GenerationProgress {
    int step = 0;
    int total_steps = 0;
    double sigma = 0.0;
    double timestep = 0.0;
};

struct ImageRgb8 {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // width * height * 3 RGB

    bool valid() const noexcept {
        return width > 0 && height > 0 &&
               pixels.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    }
};

struct GenerationRequest {
    std::string prompt;
    std::string negative_prompt;
    int width = 1024;
    int height = 1024;
    int steps = 20;
    float cfg_scale = 5.5f;
    float flow_shift = 3.0f;
    float guidance = 3.5f; // Flux-dev distilled guidance embedder scale
    uint64_t seed = 42;
    SamplerKind sampler = SamplerKind::Euler;
    ImageRgb8 init_image;  // Optional: enables img2img when valid()
    ImageRgb8 mask_image;  // Optional: enables inpainting (white=repaint, black=preserve)
    float strength = 0.75f;
    std::function<bool(const GenerationProgress&)> on_progress; // return false to cancel
};

struct Conditioning {
    TensorBuffer context;
    TensorBuffer pooled;
    std::vector<uint8_t> attention_mask; // Optional per-token mask (1=valid, 0=pad) for T5 / CleanRoomTextEncoder
    float guidance = 3.5f;               // Optional Flux-dev guidance scale
};

class ITextEncoder {
public:
    virtual ~ITextEncoder() = default;
    virtual bool encode(const std::string& prompt,
                        Conditioning& out,
                        std::string& error) = 0;
};

class IDenoiser {
public:
    virtual ~IDenoiser() = default;
    virtual ModelFamily family() const noexcept = 0;
    virtual int latent_channels() const noexcept = 0;
    virtual int spatial_compression() const noexcept = 0;
    virtual PredictionType prediction_type() const noexcept {
        const auto fam = family();
        return (fam == ModelFamily::FluxDiT || fam == ModelFamily::DiffusionForgeDiT)
            ? PredictionType::FlowVelocity
            : PredictionType::Epsilon;
    }
    virtual bool predict(const TensorBuffer& latent,
                         double timestep,
                         const Conditioning& cond,
                         TensorBuffer& out,
                         std::string& error) = 0;
};

class IVaeDecoder {
public:
    virtual ~IVaeDecoder() = default;
    virtual bool decode(const TensorBuffer& latent,
                        ImageRgb8& out_image,
                        std::string& error) = 0;
};

class IVaeEncoder {
public:
    virtual ~IVaeEncoder() = default;
    virtual bool encode(const ImageRgb8& image,
                        TensorBuffer& out_latent,
                        std::string& error) = 0;
};

class DiffusionSession {
public:
    DiffusionSession(std::unique_ptr<ITextEncoder> text_encoder,
                     std::unique_ptr<IDenoiser> denoiser,
                     std::unique_ptr<IVaeDecoder> vae_decoder,
                     std::unique_ptr<IVaeEncoder> vae_encoder = nullptr);

    bool generate(const GenerationRequest& req, ImageRgb8& out_image, std::string& error);

private:
    std::unique_ptr<ITextEncoder> text_encoder_;
    std::unique_ptr<IDenoiser> denoiser_;
    std::unique_ptr<IVaeDecoder> vae_decoder_;
    std::unique_ptr<IVaeEncoder> vae_encoder_;
};

bool save_ppm(const std::string& path, const ImageRgb8& image, std::string& error);
bool save_png(const std::string& path, const ImageRgb8& image, std::string& error);
ModelFamily detect_model_family(const WeightArchive& archive) noexcept;
const char* model_family_name(ModelFamily family) noexcept;

} // namespace haven_diff
