// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace haven_diff {

enum class SamplerKind : uint8_t {
    Euler = 0,
    Lcm = 1,
    RectifiedFlow = 2,
    EulerAncestral = 3,
    Dpmpp2mKarras = 4,
    EulerTrailing = 5,     // SGM Uniform / Trailing timesteps (ideal for 4-8 step SDXL Lightning & Turbo)
    RectifiedFlowHeun = 6, // 2nd-order predictor-corrector Heun ODE solver for Rectified Flow (Flux / DiffusionForge)
};

enum class PredictionType : uint8_t {
    Epsilon = 0,
    VPrediction = 1,
    FlowVelocity = 2,
};

struct SchedulerStep {
    double timestep = 0.0;
    double sigma = 0.0;
    double sigma_next = 0.0;
    double alpha_bar = 1.0;
    double c_in = 1.0; // Model input scaling: 1 / sqrt(sigma^2 + 1) for k-diffusion, 1.0 for flow
};

class DeterministicRng {
public:
    explicit DeterministicRng(uint64_t seed) noexcept;
    uint64_t next_u64() noexcept;
    double next_uniform01() noexcept;
    void fill_normal_f32(float* dst, size_t count) noexcept;

private:
    uint64_t state_;
};

/// Generates a fresh positive random seed in [1, 2147483647] (used when seed < 0 / -1).
uint64_t generate_random_seed() noexcept;

class NoiseScheduler {
public:
    NoiseScheduler(SamplerKind kind, int steps, float flow_shift = 3.0f);

    SamplerKind kind() const noexcept { return kind_; }
    int steps() const noexcept { return static_cast<int>(schedule_.size()); }
    const std::vector<SchedulerStep>& schedule() const noexcept { return schedule_; }

    /// Resolution-dependent Rectified Flow shift (SD3 / Flux / DiffusionForge).
    static float compute_resolution_flow_shift(int num_tokens) noexcept;

    /// Converts raw denoiser output into an x0 (denoised) estimate for the given prediction parameterization.
    static float to_denoised(PredictionType pred_type, float latent_x, float sigma, float model_out) noexcept;

    /// Applies one denoising update step in-place: latent[i] -> latent_next[i].
    /// Zero heap allocations (noexcept safe). For Dpmpp2mKarras, pass a count-sized prev_denoised scratch buffer.
    void step(int step_index,
              const float* model_output,
              float* latent,
              size_t count,
              DeterministicRng* rng = nullptr,
              PredictionType pred_type = PredictionType::Epsilon,
              float* prev_denoised = nullptr) const noexcept;

private:
    SamplerKind kind_;
    std::vector<SchedulerStep> schedule_;
};

} // namespace haven_diff
