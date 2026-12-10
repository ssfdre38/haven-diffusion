// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/pipeline.hpp"

#include <string>
#include <vector>

namespace haven_diff {

struct ResolutionPlan {
    int width = 512;
    int height = 512;
    bool was_capped = false;
    float scale_applied = 1.0f;
};

/// Native Resolution AutoCap: constrains requested dimensions to each model family's native pixel budget
/// while preserving aspect ratio and aligning to multiples of 64 (prevents stretching & multi-limb artifacts).
ResolutionPlan plan_native_resolution(ModelFamily family, int req_width, int req_height) noexcept;

struct RegionSpec {
    std::string prompt;
    float x0 = 0.0f; // normalized [0, 1]
    float y0 = 0.0f;
    float x1 = 1.0f;
    float y1 = 1.0f;
    float blend_weight = 1.0f;
};

struct RegionalGenerationRequest {
    GenerationRequest base;
    std::vector<RegionSpec> regions;
    int polish_steps = -1; // -1 => proportional polish: max(1, steps / 4)
    int feather_latent = 2; // smooth boundary blend in latent pixels
};

/// Native Haven RegionalPredictor: isolates multi-subject regions onto disjoint spatial sub-tiles
/// during early/mid denoising steps (preventing 3x3 ResNet/GroupNorm bleed & subject cloning),
/// followed by proportional global polish over the unified latent.
class RegionalPredictor {
public:
    RegionalPredictor(ITextEncoder& text_encoder,
                      IDenoiser& denoiser,
                      IVaeDecoder& vae_decoder);

    bool generate(const RegionalGenerationRequest& req,
                  ImageRgb8& out_image,
                  std::string& error);

private:
    ITextEncoder* text_encoder_;
    IDenoiser* denoiser_;
    IVaeDecoder* vae_decoder_;
};

} // namespace haven_diff
