// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/haven_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace haven_diff {

ResolutionPlan plan_native_resolution(ModelFamily family, int req_width, int req_height) noexcept {
    const int w_in = std::max(64, req_width);
    const int h_in = std::max(64, req_height);

    double max_pixels = 1024.0 * 1024.0;
    int max_side = 1536;
    if (family == ModelFamily::Sd15) {
        max_pixels = 512.0 * 768.0; // SD1.5 native sweet spot (e.g. 512x512, 512x768)
        max_side = 768;
    } else if (family == ModelFamily::DiffusionForgeDiT) {
        max_pixels = 512.0 * 512.0;
        max_side = 768;
    }

    double scale = 1.0;
    const double area = static_cast<double>(w_in) * static_cast<double>(h_in);
    if (area > max_pixels) {
        scale = std::min(scale, std::sqrt(max_pixels / area));
    }
    const int longest = std::max(w_in, h_in);
    if (longest > max_side) {
        scale = std::min(scale, static_cast<double>(max_side) / static_cast<double>(longest));
    }

    auto round64 = [](double v) -> int {
        const int r = static_cast<int>(std::llround(v / 64.0)) * 64;
        return std::max(64, r);
    };

    const int out_w = round64(static_cast<double>(w_in) * scale);
    const int out_h = round64(static_cast<double>(h_in) * scale);
    const bool capped = (out_w != w_in || out_h != h_in);
    return ResolutionPlan{out_w, out_h, capped, static_cast<float>(scale)};
}

RegionalPredictor::RegionalPredictor(ITextEncoder& text_encoder,
                                     IDenoiser& denoiser,
                                     IVaeDecoder& vae_decoder)
    : text_encoder_(&text_encoder), denoiser_(&denoiser), vae_decoder_(&vae_decoder) {}

bool RegionalPredictor::generate(const RegionalGenerationRequest& req,
                                 ImageRgb8& out_image,
                                 std::string& error) {
    if (!text_encoder_ || !denoiser_ || !vae_decoder_) {
        error = "RegionalPredictor missing pipeline stages";
        return false;
    }

    const int scale = denoiser_->spatial_compression();
    if (scale <= 0 || req.base.width <= 0 || req.base.height <= 0 ||
        (req.base.width % scale) != 0 || (req.base.height % scale) != 0) {
        error = "Width and height must be positive multiples of spatial compression";
        return false;
    }

    const int lat_c = denoiser_->latent_channels();
    const int lat_h = req.base.height / scale;
    const int lat_w = req.base.width / scale;
    const size_t lat_hw = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    const size_t lat_count = static_cast<size_t>(lat_c) * lat_hw;

    Conditioning global_cond, uncond;
    if (!text_encoder_->encode(req.base.prompt, global_cond, error)) return false;

    const bool use_cfg = (req.base.cfg_scale > 1.0f + 1e-4f);
    if (use_cfg) {
        if (!text_encoder_->encode(req.base.negative_prompt, uncond, error)) return false;
    }

    struct EncodedRegion {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0; // latent coordinates (aligned to even bounds for UNet downsampling)
        float weight = 1.0f;
        Conditioning cond;
    };
    std::vector<EncodedRegion> regions;
    regions.reserve(req.regions.size());

    for (const auto& rs : req.regions) {
        int rx0 = std::clamp(static_cast<int>(std::floor(rs.x0 * static_cast<float>(lat_w))), 0, lat_w - 8);
        int ry0 = std::clamp(static_cast<int>(std::floor(rs.y0 * static_cast<float>(lat_h))), 0, lat_h - 8);
        int rx1 = std::clamp(static_cast<int>(std::ceil(rs.x1 * static_cast<float>(lat_w))), rx0 + 8, lat_w);
        int ry1 = std::clamp(static_cast<int>(std::ceil(rs.y1 * static_cast<float>(lat_h))), ry0 + 8, lat_h);
        // Align tile dims to multiples of 8 (required by 3x UNet downsampling)
        int rw = std::max(8, ((rx1 - rx0) / 8) * 8);
        int rh = std::max(8, ((ry1 - ry0) / 8) * 8);
        rx1 = std::min(lat_w, rx0 + rw);
        ry1 = std::min(lat_h, ry0 + rh);
        rx0 = std::max(0, rx1 - rw);
        ry0 = std::max(0, ry1 - rh);

        EncodedRegion er;
        er.x0 = rx0;
        er.y0 = ry0;
        er.x1 = rx1;
        er.y1 = ry1;
        er.weight = std::max(0.05f, rs.blend_weight);
        if (!text_encoder_->encode(rs.prompt, er.cond, error)) return false;
        regions.push_back(std::move(er));
    }

    TensorBuffer latent(DType::F32, {1, lat_c, lat_h, lat_w});
    DeterministicRng rng(req.base.seed);
    rng.fill_normal_f32(latent.f32_data(), lat_count);

    NoiseScheduler scheduler(req.base.sampler, req.base.steps, req.base.flow_shift);
    const auto& sched = scheduler.schedule();
    const float sigma_init = static_cast<float>(sched.front().sigma);
    float* lat_ptr = latent.f32_data();
    if (req.base.sampler != SamplerKind::RectifiedFlow) {
        for (size_t i = 0; i < lat_count; ++i) lat_ptr[i] *= sigma_init;
    }

    const int total_steps = scheduler.steps();
    const int polish = regions.empty()
        ? total_steps
        : (req.polish_steps >= 0 ? std::clamp(req.polish_steps, 0, total_steps) : std::max(1, total_steps / 4));
    const int spatial_steps = std::max(0, total_steps - polish);
    const PredictionType pred_type = denoiser_->prediction_type();

    TensorBuffer full_in(DType::F32, {1, lat_c, lat_h, lat_w});
    TensorBuffer full_out(DType::F32, {1, lat_c, lat_h, lat_w});
    TensorBuffer full_uncond;
    if (use_cfg) full_uncond = TensorBuffer(DType::F32, {1, lat_c, lat_h, lat_w});
    TensorBuffer prev_denoised;
    if (req.base.sampler == SamplerKind::Dpmpp2mKarras) {
        prev_denoised = TensorBuffer(DType::F32, {1, lat_c, lat_h, lat_w});
    }

    auto predict_with_cfg = [&](const TensorBuffer& in_buf,
                                double ts,
                                const Conditioning& c,
                                TensorBuffer& dst) -> bool {
        if (!denoiser_->predict(in_buf, ts, c, dst, error)) return false;
        if (use_cfg) {
            TensorBuffer u_buf(DType::F32, in_buf.shape().dims);
            if (!denoiser_->predict(in_buf, ts, uncond, u_buf, error)) return false;
            float* cp = dst.f32_data();
            const float* up = u_buf.f32_data();
            const size_t n = static_cast<size_t>(dst.shape().numel());
            const float w = req.base.cfg_scale;
            for (size_t i = 0; i < n; ++i) cp[i] = up[i] + w * (cp[i] - up[i]);
        }
        return true;
    };

    for (int step = 0; step < total_steps; ++step) {
        const auto& st = sched[static_cast<size_t>(step)];
        if (req.base.on_progress) {
            if (!req.base.on_progress(GenerationProgress{step, total_steps, st.sigma, st.timestep})) {
                error = "Regional generation cancelled";
                return false;
            }
        }

        const float c_in = static_cast<float>(st.c_in);
        float* in_ptr = full_in.f32_data();
        for (size_t i = 0; i < lat_count; ++i) in_ptr[i] = lat_ptr[i] * c_in;

        if (step < spatial_steps && !regions.empty()) {
            // Isolated sub-tile prediction for each region, feathered onto full canvas
            std::vector<float> accum(lat_count, 0.0f);
            std::vector<float> wmap(lat_hw, 0.0f);

            for (const auto& reg : regions) {
                const int rh = reg.y1 - reg.y0;
                const int rw = reg.x1 - reg.x0;
                const size_t r_hw = static_cast<size_t>(rh) * static_cast<size_t>(rw);

                TensorBuffer tile_in(DType::F32, {1, lat_c, rh, rw});
                float* ti = tile_in.f32_data();
                for (int c = 0; c < lat_c; ++c) {
                    for (int y = 0; y < rh; ++y) {
                        std::memcpy(ti + (static_cast<size_t>(c) * rh + y) * rw,
                                    in_ptr + static_cast<size_t>(c) * lat_hw + static_cast<size_t>(reg.y0 + y) * lat_w + reg.x0,
                                    static_cast<size_t>(rw) * sizeof(float));
                    }
                }

                TensorBuffer tile_out(DType::F32, {1, lat_c, rh, rw});
                if (!predict_with_cfg(tile_in, st.timestep, reg.cond, tile_out)) return false;

                const float* to = tile_out.f32_data();
                const int fth = std::max(0, req.feather_latent);
                for (int y = 0; y < rh; ++y) {
                    float wy = 1.0f;
                    if (fth > 0 && reg.y0 > 0 && y < fth) wy = std::min(wy, static_cast<float>(y + 1) / static_cast<float>(fth + 1));
                    if (fth > 0 && reg.y1 < lat_h && y >= rh - fth) wy = std::min(wy, static_cast<float>(rh - y) / static_cast<float>(fth + 1));
                    for (int x = 0; x < rw; ++x) {
                        float wx = 1.0f;
                        if (fth > 0 && reg.x0 > 0 && x < fth) wx = std::min(wx, static_cast<float>(x + 1) / static_cast<float>(fth + 1));
                        if (fth > 0 && reg.x1 < lat_w && x >= rw - fth) wx = std::min(wx, static_cast<float>(rw - x) / static_cast<float>(fth + 1));

                        const float wgt = reg.weight * wy * wx;
                        const size_t g_idx = static_cast<size_t>(reg.y0 + y) * lat_w + (reg.x0 + x);
                        const size_t l_idx = static_cast<size_t>(y) * rw + x;
                        wmap[g_idx] += wgt;
                        for (int c = 0; c < lat_c; ++c) {
                            accum[static_cast<size_t>(c) * lat_hw + g_idx] += wgt * to[static_cast<size_t>(c) * r_hw + l_idx];
                        }
                    }
                }
            }

            // Fill any uncovered background pixels with global prediction only if needed
            bool any_uncovered = false;
            for (float w : wmap) {
                if (w <= 1e-6f) { any_uncovered = true; break; }
            }
            if (any_uncovered) {
                if (!predict_with_cfg(full_in, st.timestep, global_cond, full_out)) return false;
            }

            float* dst = full_out.f32_data();
            for (size_t idx = 0; idx < lat_hw; ++idx) {
                if (wmap[idx] > 1e-6f) {
                    const float inv = 1.0f / wmap[idx];
                    for (int c = 0; c < lat_c; ++c) {
                        dst[static_cast<size_t>(c) * lat_hw + idx] = accum[static_cast<size_t>(c) * lat_hw + idx] * inv;
                    }
                }
            }
        } else {
            // Proportional Global Polish step over unified full canvas
            if (!predict_with_cfg(full_in, st.timestep, global_cond, full_out)) return false;
        }

        scheduler.step(step,
                       full_out.f32_data(),
                       lat_ptr,
                       lat_count,
                       &rng,
                       pred_type,
                       prev_denoised.raw_data() ? prev_denoised.f32_data() : nullptr);
    }

    if (req.base.on_progress) {
        req.base.on_progress(GenerationProgress{total_steps, total_steps, 0.0, 0.0});
    }

    return vae_decoder_->decode(latent, out_image, error);
}

} // namespace haven_diff
