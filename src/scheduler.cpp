#include "haven_diff/scheduler.hpp"

#include <algorithm>
#include <cmath>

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

namespace {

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

} // namespace

NoiseScheduler::NoiseScheduler(SamplerKind kind, int steps, float flow_shift) : kind_(kind) {
    const int n_steps = std::max(1, steps);
    schedule_.resize(static_cast<size_t>(n_steps));

    if (kind == SamplerKind::RectifiedFlow) {
        const double shift = std::max(1.0f, flow_shift);
        for (int i = 0; i < n_steps; ++i) {
            const double t_raw = 1.0 - static_cast<double>(i) / static_cast<double>(n_steps);
            const double t_next_raw = 1.0 - static_cast<double>(i + 1) / static_cast<double>(n_steps);
            const double t_s = (shift * t_raw) / (1.0 + (shift - 1.0) * t_raw);
            const double t_next_s = (shift * t_next_raw) / (1.0 + (shift - 1.0) * t_next_raw);
            schedule_[static_cast<size_t>(i)] = SchedulerStep{t_s * 1000.0, t_s, t_next_s, 1.0};
        }
        return;
    }

    const auto alpha_bars = compute_scaled_linear_alpha_bars(1000);
    std::vector<double> table_sigmas(alpha_bars.size());
    for (size_t i = 0; i < alpha_bars.size(); ++i) {
        table_sigmas[i] = std::sqrt((1.0 - alpha_bars[i]) / alpha_bars[i]);
    }

    if (kind == SamplerKind::Euler) {
        for (int i = 0; i < n_steps; ++i) {
            const double ts = n_steps > 1
                ? 999.0 * (1.0 - static_cast<double>(i) / static_cast<double>(n_steps - 1))
                : 999.0;
            const double sigma = interp_sigma(table_sigmas, ts);
            const int idx = std::clamp(static_cast<int>(std::llround(ts)), 0, 999);
            schedule_[static_cast<size_t>(i)].timestep = ts;
            schedule_[static_cast<size_t>(i)].sigma = sigma;
            schedule_[static_cast<size_t>(i)].alpha_bar = alpha_bars[static_cast<size_t>(idx)];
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
        schedule_[static_cast<size_t>(i)] = SchedulerStep{static_cast<double>(ts_int), sigma, sigma_next, ab};
    }
}

void NoiseScheduler::step(int step_index,
                          const float* model_output,
                          float* latent,
                          size_t count,
                          DeterministicRng* rng) const noexcept {
    if (step_index < 0 || step_index >= static_cast<int>(schedule_.size()) || !model_output || !latent) {
        return;
    }

    const auto& st = schedule_[static_cast<size_t>(step_index)];

    if (kind_ == SamplerKind::RectifiedFlow) {
        const float dt = static_cast<float>(st.sigma_next - st.sigma);
        for (size_t i = 0; i < count; ++i) {
            latent[i] += dt * model_output[i];
        }
        return;
    }

    if (kind_ == SamplerKind::Euler) {
        const float dt = static_cast<float>(st.sigma_next - st.sigma);
        for (size_t i = 0; i < count; ++i) {
            latent[i] += dt * model_output[i];
        }
        return;
    }

    // LCM: reconstruct clean x0 from epsilon prediction, then re-noise cleanly toward sigma_next if non-final.
    const float sigma = static_cast<float>(st.sigma);
    const float sigma_next = static_cast<float>(st.sigma_next);
    if (sigma_next <= 0.0f) {
        for (size_t i = 0; i < count; ++i) {
            latent[i] -= sigma * model_output[i];
        }
        return;
    }

    std::vector<float> eps_buf;
    if (rng) {
        eps_buf.resize(count);
        rng->fill_normal_f32(eps_buf.data(), count);
    }
    for (size_t i = 0; i < count; ++i) {
        const float pred_x0 = latent[i] - sigma * model_output[i];
        const float noise = rng ? eps_buf[i] : model_output[i];
        latent[i] = pred_x0 + sigma_next * noise;
    }
}

} // namespace haven_diff
