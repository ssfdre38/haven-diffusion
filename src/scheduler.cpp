// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>

namespace haven_diff {

DeterministicRng::DeterministicRng(uint64_t seed) noexcept : state_(seed) {}

uint64_t DeterministicRng::next_u64() noexcept {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double DeterministicRng::next_uniform01() noexcept {
    // Upper 53 bits mapped into (0, 1]
    const uint64_t mant = next_u64() >> 11;
    return (static_cast<double>(mant) + 0.5) * (1.0 / 9007199254740992.0);
}

void DeterministicRng::fill_normal_f32(float* dst, size_t count) noexcept {
    constexpr double two_pi = 6.28318530717958647692;
    size_t i = 0;
    while (i < count) {
        const double u1 = std::max(next_uniform01(), 1e-12);
        const double u2 = next_uniform01();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        const double z0 = mag * std::cos(two_pi * u2);
        const double z1 = mag * std::sin(two_pi * u2);
        dst[i++] = static_cast<float>(z0);
        if (i < count) {
            dst[i++] = static_cast<float>(z1);
        }
    }
}

uint64_t generate_random_seed() noexcept {
    static std::atomic<uint64_t> counter{0};
    uint64_t ent = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    try {
        std::random_device rd;
        ent ^= (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
    }
    ent ^= (++counter) * 0x9E3779B97F4A7C15ULL;
    // SplitMix64 avalanche into clean positive 31-bit seed [1, 2147483647]
    ent = (ent ^ (ent >> 30)) * 0xBF58476D1CE4E5B9ULL;
    ent = (ent ^ (ent >> 27)) * 0x94D049BB133111EBULL;
    ent ^= (ent >> 31);
    return (ent % 2147483647ULL) + 1ULL;
}

namespace {

constexpr double kTwoPi = 6.28318530717958647692;

std::vector<double> compute_scaled_linear_alpha_bars(int train_steps = 1000,
                                                     double beta_start = 0.00085,
                                                     double beta_end = 0.012) {
    std::vector<double> alpha_bars(static_cast<size_t>(train_steps));
    const double s0 = std::sqrt(beta_start);
    const double s1 = std::sqrt(beta_end);
    double prod = 1.0;
    for (int t = 0; t < train_steps; ++t) {
        const double frac = train_steps > 1 ? static_cast<double>(t) / static_cast<double>(train_steps - 1) : 0.0;
        const double sq_beta = s0 + frac * (s1 - s0);
        const double beta = sq_beta * sq_beta;
        prod *= (1.0 - beta);
        alpha_bars[static_cast<size_t>(t)] = prod;
    }
    return alpha_bars;
}

double interp_sigma(const std::vector<double>& sigmas_table, double timestep) {
    const int n = static_cast<int>(sigmas_table.size());
    const double clamped = std::clamp(timestep, 0.0, static_cast<double>(n - 1));
    const int lo = static_cast<int>(std::floor(clamped));
    const int hi = std::min(lo + 1, n - 1);
    const double w = clamped - static_cast<double>(lo);
    return (1.0 - w) * sigmas_table[static_cast<size_t>(lo)] + w * sigmas_table[static_cast<size_t>(hi)];
}

// Monotonic increasing sigmas_table -> continuous timestep via log-sigma linear interpolation
double sigma_to_timestep(const std::vector<double>& sigmas_table, double sigma) {
    if (sigmas_table.empty()) return 0.0;
    if (sigma <= sigmas_table.front()) return 0.0;
    if (sigma >= sigmas_table.back()) return static_cast<double>(sigmas_table.size() - 1);

    const double log_s = std::log(sigma);
    auto it = std::lower_bound(sigmas_table.begin(), sigmas_table.end(), sigma);
    const size_t hi = static_cast<size_t>(it - sigmas_table.begin());
    if (hi == 0) return 0.0;
    const size_t lo = hi - 1;
    const double log_lo = std::log(sigmas_table[lo]);
    const double log_hi = std::log(sigmas_table[hi]);
    const double denom = log_hi - log_lo;
    const double frac = denom > 1e-12 ? std::clamp((log_s - log_lo) / denom, 0.0, 1.0) : 0.0;
    return static_cast<double>(lo) + frac;
}

inline double compute_c_in(double sigma) noexcept {
    return 1.0 / std::sqrt(sigma * sigma + 1.0);
}

struct NormalStream {
    DeterministicRng* rng;
    bool has_spare = false;
    float spare = 0.0f;

    float next() noexcept {
        if (!rng) return 0.0f;
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        const double u1 = std::max(rng->next_uniform01(), 1e-12);
        const double u2 = rng->next_uniform01();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        spare = static_cast<float>(mag * std::sin(kTwoPi * u2));
        has_spare = true;
        return static_cast<float>(mag * std::cos(kTwoPi * u2));
    }
};

} // namespace

float NoiseScheduler::compute_resolution_flow_shift(int num_tokens) noexcept {
    const double n = std::max(256.0, static_cast<double>(num_tokens));
    return static_cast<float>(std::clamp(std::sqrt(n / 256.0), 1.0, 4.0));
}

NoiseScheduler::NoiseScheduler(SamplerKind kind, int steps, float flow_shift) : kind_(kind) {
    const int n_steps = std::max(1, steps);
    schedule_.resize(static_cast<size_t>(n_steps));

    if (kind == SamplerKind::RectifiedFlow || kind == SamplerKind::RectifiedFlowHeun) {
        const double shift = std::max(1.0f, flow_shift);
        for (int i = 0; i < n_steps; ++i) {
            const double t_raw = 1.0 - static_cast<double>(i) / static_cast<double>(n_steps);
            const double t_next_raw = 1.0 - static_cast<double>(i + 1) / static_cast<double>(n_steps);
            const double t_s = (shift * t_raw) / (1.0 + (shift - 1.0) * t_raw);
            const double t_next_s = (shift * t_next_raw) / (1.0 + (shift - 1.0) * t_next_raw);
            schedule_[static_cast<size_t>(i)] = SchedulerStep{t_s * 1000.0, t_s, t_next_s, 1.0, 1.0};
        }
        return;
    }

    const auto alpha_bars = compute_scaled_linear_alpha_bars(1000);
    std::vector<double> table_sigmas(alpha_bars.size());
    for (size_t i = 0; i < alpha_bars.size(); ++i) {
        table_sigmas[i] = std::sqrt((1.0 - alpha_bars[i]) / alpha_bars[i]);
    }

    if (kind == SamplerKind::Dpmpp2mKarras) {
        constexpr double rho = 7.0;
        const double sigma_min = table_sigmas.front();
        const double sigma_max = table_sigmas.back();
        const double inv_rho = 1.0 / rho;
        const double min_inv = std::pow(sigma_min, inv_rho);
        const double max_inv = std::pow(sigma_max, inv_rho);

        for (int i = 0; i < n_steps; ++i) {
            const double frac = n_steps > 1 ? static_cast<double>(i) / static_cast<double>(n_steps - 1) : 0.0;
            const double sigma = std::pow(max_inv + frac * (min_inv - max_inv), rho);
            const double ts = sigma_to_timestep(table_sigmas, sigma);
            const int idx = std::clamp(static_cast<int>(std::llround(ts)), 0, 999);
            schedule_[static_cast<size_t>(i)].timestep = ts;
            schedule_[static_cast<size_t>(i)].sigma = sigma;
            schedule_[static_cast<size_t>(i)].alpha_bar = alpha_bars[static_cast<size_t>(idx)];
            schedule_[static_cast<size_t>(i)].c_in = compute_c_in(sigma);
        }
        for (int i = 0; i < n_steps; ++i) {
            schedule_[static_cast<size_t>(i)].sigma_next =
                (i + 1 < n_steps) ? schedule_[static_cast<size_t>(i + 1)].sigma : 0.0;
        }
        return;
    }

    if (kind == SamplerKind::EulerTrailing) {
        // SGM Uniform / Trailing spacing (e.g., 4 steps -> [999, 749, 499, 249] -> 0) for SDXL Lightning/Turbo
        for (int i = 0; i < n_steps; ++i) {
            const double ts = std::clamp(999.0 - (1000.0 * static_cast<double>(i)) / static_cast<double>(n_steps), 0.0, 999.0);
            const double sigma = interp_sigma(table_sigmas, ts);
            const int idx = std::clamp(static_cast<int>(std::llround(ts)), 0, 999);
            schedule_[static_cast<size_t>(i)].timestep = ts;
            schedule_[static_cast<size_t>(i)].sigma = sigma;
            schedule_[static_cast<size_t>(i)].alpha_bar = alpha_bars[static_cast<size_t>(idx)];
            schedule_[static_cast<size_t>(i)].c_in = compute_c_in(sigma);
        }
        for (int i = 0; i < n_steps; ++i) {
            schedule_[static_cast<size_t>(i)].sigma_next =
                (i + 1 < n_steps) ? schedule_[static_cast<size_t>(i + 1)].sigma : 0.0;
        }
        return;
    }

    if (kind == SamplerKind::Euler || kind == SamplerKind::EulerAncestral) {
        for (int i = 0; i < n_steps; ++i) {
            const double ts = n_steps > 1
                ? 999.0 * (1.0 - static_cast<double>(i) / static_cast<double>(n_steps - 1))
                : 999.0;
            const double sigma = interp_sigma(table_sigmas, ts);
            const int idx = std::clamp(static_cast<int>(std::llround(ts)), 0, 999);
            schedule_[static_cast<size_t>(i)].timestep = ts;
            schedule_[static_cast<size_t>(i)].sigma = sigma;
            schedule_[static_cast<size_t>(i)].alpha_bar = alpha_bars[static_cast<size_t>(idx)];
            schedule_[static_cast<size_t>(i)].c_in = compute_c_in(sigma);
        }
        for (int i = 0; i < n_steps; ++i) {
            schedule_[static_cast<size_t>(i)].sigma_next =
                (i + 1 < n_steps) ? schedule_[static_cast<size_t>(i + 1)].sigma : 0.0;
        }
        return;
    }

    // SamplerKind::Lcm (uniform strided schedule with explicit terminal sigma_next = 0)
    const int stride = std::max(1, 1000 / n_steps);
    for (int i = 0; i < n_steps; ++i) {
        const int ts_int = std::clamp(999 - i * stride, 0, 999);
        const int next_ts_int = (i + 1 < n_steps) ? std::clamp(999 - (i + 1) * stride, 0, 999) : -1;
        const double ab = alpha_bars[static_cast<size_t>(ts_int)];
        const double sigma = table_sigmas[static_cast<size_t>(ts_int)];
        const double sigma_next = next_ts_int >= 0 ? table_sigmas[static_cast<size_t>(next_ts_int)] : 0.0;
        schedule_[static_cast<size_t>(i)] =
            SchedulerStep{static_cast<double>(ts_int), sigma, sigma_next, ab, compute_c_in(sigma)};
    }
}

float NoiseScheduler::to_denoised(PredictionType pred_type, float latent_x, float sigma, float model_out) noexcept {
    switch (pred_type) {
        case PredictionType::Epsilon:
        case PredictionType::FlowVelocity:
            return latent_x - sigma * model_out;
        case PredictionType::VPrediction: {
            const float s2_plus_1 = sigma * sigma + 1.0f;
            const float c_skip = 1.0f / s2_plus_1;
            const float c_out = -sigma / std::sqrt(s2_plus_1);
            return c_skip * latent_x + c_out * model_out;
        }
    }
    return latent_x - sigma * model_out;
}

void NoiseScheduler::step(int step_index,
                          const float* model_output,
                          float* latent,
                          size_t count,
                          DeterministicRng* rng,
                          PredictionType pred_type,
                          float* prev_denoised) const noexcept {
    if (step_index < 0 || step_index >= static_cast<int>(schedule_.size()) || !model_output || !latent) {
        return;
    }

    const auto& st = schedule_[static_cast<size_t>(step_index)];
    const float sigma = static_cast<float>(st.sigma);
    const float sigma_next = static_cast<float>(st.sigma_next);

    if (kind_ == SamplerKind::RectifiedFlow || kind_ == SamplerKind::RectifiedFlowHeun) {
        const float dt = sigma_next - sigma;
        for (size_t i = 0; i < count; ++i) {
            latent[i] += dt * model_output[i];
        }
        return;
    }

    if (kind_ == SamplerKind::Euler || kind_ == SamplerKind::EulerTrailing) {
        const float dt = sigma_next - sigma;
        if (pred_type == PredictionType::Epsilon) {
            for (size_t i = 0; i < count; ++i) {
                latent[i] += dt * model_output[i];
            }
            return;
        }
        const float inv_sigma = sigma > 1e-8f ? (1.0f / sigma) : 0.0f;
        for (size_t i = 0; i < count; ++i) {
            const float denoised = to_denoised(pred_type, latent[i], sigma, model_output[i]);
            const float d = (latent[i] - denoised) * inv_sigma;
            latent[i] += dt * d;
        }
        return;
    }

    if (kind_ == SamplerKind::EulerAncestral) {
        const double s2 = st.sigma * st.sigma;
        const double sn2 = st.sigma_next * st.sigma_next;
        const double sigma_up = (s2 > 1e-12 && sn2 < s2)
            ? std::min(st.sigma_next, std::sqrt(sn2 * (s2 - sn2) / s2))
            : 0.0;
        const double sigma_down = std::sqrt(std::max(0.0, sn2 - sigma_up * sigma_up));
        const float dt = static_cast<float>(sigma_down - st.sigma);
        const float sup = static_cast<float>(sigma_up);
        const float inv_sigma = sigma > 1e-8f ? (1.0f / sigma) : 0.0f;

        NormalStream nstream{rng};
        for (size_t i = 0; i < count; ++i) {
            const float denoised = to_denoised(pred_type, latent[i], sigma, model_output[i]);
            const float d = (latent[i] - denoised) * inv_sigma;
            float next_val = latent[i] + dt * d;
            if (sup > 0.0f && rng) {
                next_val += sup * nstream.next();
            }
            latent[i] = next_val;
        }
        return;
    }

    if (kind_ == SamplerKind::Dpmpp2mKarras) {
        if (sigma_next <= 0.0f) {
            for (size_t i = 0; i < count; ++i) {
                const float denoised = to_denoised(pred_type, latent[i], sigma, model_output[i]);
                latent[i] = denoised;
                if (prev_denoised) prev_denoised[i] = denoised;
            }
            return;
        }

        const double t_curr = -std::log(std::max(st.sigma, 1e-12));
        const double t_next = -std::log(std::max(st.sigma_next, 1e-12));
        const double h = t_next - t_curr;
        const float ratio = static_cast<float>(st.sigma_next / std::max(st.sigma, 1e-12));
        const float expm1_neg_h = static_cast<float>(std::expm1(-h));

        const bool use_second_order = (step_index > 0 && prev_denoised != nullptr);
        float c_curr = 1.0f;
        float c_prev = 0.0f;
        if (use_second_order) {
            const double t_prev = -std::log(std::max(schedule_[static_cast<size_t>(step_index - 1)].sigma, 1e-12));
            const double h_last = t_curr - t_prev;
            const double r = h_last / std::max(h, 1e-12);
            const double inv_2r = 1.0 / std::max(2.0 * r, 1e-12);
            c_curr = static_cast<float>(1.0 + inv_2r);
            c_prev = static_cast<float>(-inv_2r);
        }

        for (size_t i = 0; i < count; ++i) {
            const float denoised = to_denoised(pred_type, latent[i], sigma, model_output[i]);
            const float d_est = use_second_order
                ? (c_curr * denoised + c_prev * prev_denoised[i])
                : denoised;
            latent[i] = ratio * latent[i] - expm1_neg_h * d_est;
            if (prev_denoised) prev_denoised[i] = denoised;
        }
        return;
    }

    // LCM: reconstruct clean x0, then re-noise cleanly toward sigma_next if non-final (zero heap alloc).
    if (sigma_next <= 0.0f) {
        for (size_t i = 0; i < count; ++i) {
            latent[i] = to_denoised(pred_type, latent[i], sigma, model_output[i]);
        }
        return;
    }

    NormalStream nstream{rng};
    for (size_t i = 0; i < count; ++i) {
        const float pred_x0 = to_denoised(pred_type, latent[i], sigma, model_output[i]);
        const float noise = rng ? nstream.next() : model_output[i];
        latent[i] = pred_x0 + sigma_next * noise;
    }
}

} // namespace haven_diff
