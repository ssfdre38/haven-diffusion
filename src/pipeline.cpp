// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/pipeline.hpp"
#include "haven_diff/image_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace haven_diff {

DiffusionSession::DiffusionSession(std::unique_ptr<ITextEncoder> text_encoder,
                                   std::unique_ptr<IDenoiser> denoiser,
                                   std::unique_ptr<IVaeDecoder> vae_decoder,
                                   std::unique_ptr<IVaeEncoder> vae_encoder)
    : text_encoder_(std::move(text_encoder)),
      denoiser_(std::move(denoiser)),
      vae_decoder_(std::move(vae_decoder)),
      vae_encoder_(std::move(vae_encoder)) {}

bool DiffusionSession::generate(const GenerationRequest& req, ImageRgb8& out_image, std::string& error) {
    if (!text_encoder_ || !denoiser_ || !vae_decoder_) {
        error = "DiffusionSession is missing required pipeline stages";
        return false;
    }

    const int scale = denoiser_->spatial_compression();
    if (scale <= 0 || req.width <= 0 || req.height <= 0 ||
        (req.width % scale) != 0 || (req.height % scale) != 0) {
        error = "Width and height must be positive and divisible by denoiser spatial compression";
        return false;
    }

    Conditioning cond;
    if (!text_encoder_->encode(req.prompt, cond, error)) {
        return false;
    }
    cond.guidance = req.guidance;

    const bool use_cfg = (req.cfg_scale > 1.0f + 1e-4f);
    Conditioning uncond;
    if (use_cfg) {
        if (!text_encoder_->encode(req.negative_prompt, uncond, error)) {
            return false;
        }
        uncond.guidance = req.guidance;
    }

    const int lat_c = denoiser_->latent_channels();
    const int lat_h = req.height / scale;
    const int lat_w = req.width / scale;
    const size_t lat_hw = static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);

    TensorBuffer latent(DType::F32, {1, lat_c, lat_h, lat_w});
    const size_t lat_count = static_cast<size_t>(latent.shape().numel());
    DeterministicRng rng(req.seed);
    std::vector<float> init_noise(lat_count);
    rng.fill_normal_f32(init_noise.data(), lat_count);

    NoiseScheduler scheduler(req.sampler, req.steps, req.flow_shift);
    const auto& sched = scheduler.schedule();
    const int total_steps = scheduler.steps();
    float* lat_ptr = latent.f32_data();

    int start_step = 0;
    TensorBuffer orig_latent;
    std::vector<float> lat_mask;
    const bool is_img2img = req.init_image.valid();
    const bool is_inpaint = is_img2img && req.mask_image.valid();

    const bool is_flow = (req.sampler == SamplerKind::RectifiedFlow ||
                          req.sampler == SamplerKind::RectifiedFlowHeun);

    if (is_img2img) {
        if (!vae_encoder_) {
            error = "img2img/inpainting requires an IVaeEncoder attached to DiffusionSession";
            return false;
        }
        ImageRgb8 resized = (req.init_image.width == req.width && req.init_image.height == req.height)
            ? req.init_image
            : resize_mitchell_rgb8(req.init_image, req.width, req.height);
        if (!vae_encoder_->encode(resized, orig_latent, error)) {
            return false;
        }
        if (static_cast<size_t>(orig_latent.shape().numel()) != lat_count) {
            error = "Encoded init_image latent shape mismatch";
            return false;
        }
        const float str = std::clamp(req.strength, 0.05f, 1.0f);
        start_step = std::clamp(static_cast<int>(std::floor((1.0f - str) * static_cast<float>(total_steps))),
                                0, total_steps - 1);

        const float s0 = static_cast<float>(sched[static_cast<size_t>(start_step)].sigma);
        const float* orig_p = orig_latent.f32_data();
        if (is_flow) {
            for (size_t i = 0; i < lat_count; ++i) {
                lat_ptr[i] = (1.0f - s0) * orig_p[i] + s0 * init_noise[i];
            }
        } else {
            for (size_t i = 0; i < lat_count; ++i) {
                lat_ptr[i] = orig_p[i] + s0 * init_noise[i];
            }
        }

        if (is_inpaint) {
            ImageRgb8 m_res = (req.mask_image.width == lat_w && req.mask_image.height == lat_h)
                ? req.mask_image
                : resize_mitchell_rgb8(req.mask_image, lat_w, lat_h);
            lat_mask.resize(lat_hw);
            for (size_t i = 0; i < lat_hw; ++i) {
                const float lum = (static_cast<float>(m_res.pixels[i * 3 + 0]) +
                                   static_cast<float>(m_res.pixels[i * 3 + 1]) +
                                   static_cast<float>(m_res.pixels[i * 3 + 2])) * (1.0f / 765.0f);
                lat_mask[i] = std::clamp(lum, 0.0f, 1.0f);
            }
        }
    } else {
        const float sigma_init = static_cast<float>(sched.front().sigma);
        if (is_flow) {
            std::memcpy(lat_ptr, init_noise.data(), lat_count * sizeof(float));
        } else {
            for (size_t i = 0; i < lat_count; ++i) {
                lat_ptr[i] = init_noise[i] * sigma_init;
            }
        }
    }

    const PredictionType pred_type = denoiser_->prediction_type();
    TensorBuffer latent_in(DType::F32, {1, lat_c, lat_h, lat_w});
    TensorBuffer eps_cond(DType::F32, {1, lat_c, lat_h, lat_w});
    TensorBuffer eps_uncond;
    if (use_cfg) {
        eps_uncond = TensorBuffer(DType::F32, {1, lat_c, lat_h, lat_w});
    }
    TensorBuffer prev_denoised;
    if (req.sampler == SamplerKind::Dpmpp2mKarras) {
        prev_denoised = TensorBuffer(DType::F32, {1, lat_c, lat_h, lat_w});
    }

    const int eff_steps = total_steps - start_step;
    for (int step = start_step; step < total_steps; ++step) {
        const auto& st = sched[static_cast<size_t>(step)];
        if (req.on_progress) {
            const GenerationProgress prog{step - start_step, eff_steps, st.sigma, st.timestep};
            if (!req.on_progress(prog)) {
                error = "Generation cancelled by progress callback";
                return false;
            }
        }

        const float c_in = static_cast<float>(st.c_in);
        const TensorBuffer* model_input = &latent;
        if (std::fabs(c_in - 1.0f) > 1e-6f) {
            float* in_ptr = latent_in.f32_data();
            for (size_t i = 0; i < lat_count; ++i) {
                in_ptr[i] = lat_ptr[i] * c_in;
            }
            model_input = &latent_in;
        }

        if (!denoiser_->predict(*model_input, st.timestep, cond, eps_cond, error)) {
            return false;
        }

        if (use_cfg) {
            if (!denoiser_->predict(*model_input, st.timestep, uncond, eps_uncond, error)) {
                return false;
            }
            float* c_ptr = eps_cond.f32_data();
            const float* u_ptr = eps_uncond.f32_data();
            const float w = req.cfg_scale;
            for (size_t i = 0; i < lat_count; ++i) {
                c_ptr[i] = u_ptr[i] + w * (c_ptr[i] - u_ptr[i]);
            }
        }

        if (req.sampler == SamplerKind::RectifiedFlowHeun && st.sigma_next > 1e-6) {
            // 2nd-order Heun predictor-corrector ODE step
            const float dt = static_cast<float>(st.sigma_next - st.sigma);
            TensorBuffer x_pred(DType::F32, {1, lat_c, lat_h, lat_w});
            float* xp = x_pred.f32_data();
            const float* v1 = eps_cond.f32_data();
            for (size_t i = 0; i < lat_count; ++i) {
                xp[i] = lat_ptr[i] + dt * v1[i];
            }
            TensorBuffer v2_cond(DType::F32, {1, lat_c, lat_h, lat_w});
            if (!denoiser_->predict(x_pred, st.sigma_next * 1000.0, cond, v2_cond, error)) {
                return false;
            }
            if (use_cfg) {
                if (!denoiser_->predict(x_pred, st.sigma_next * 1000.0, uncond, eps_uncond, error)) {
                    return false;
                }
                float* c2 = v2_cond.f32_data();
                const float* u2 = eps_uncond.f32_data();
                const float w = req.cfg_scale;
                for (size_t i = 0; i < lat_count; ++i) {
                    c2[i] = u2[i] + w * (c2[i] - u2[i]);
                }
            }
            const float* v2 = v2_cond.f32_data();
            for (size_t i = 0; i < lat_count; ++i) {
                lat_ptr[i] += 0.5f * dt * (v1[i] + v2[i]);
            }
        } else {
            scheduler.step(step,
                           eps_cond.f32_data(),
                           lat_ptr,
                           lat_count,
                           &rng,
                           pred_type,
                           prev_denoised.raw_data() ? prev_denoised.f32_data() : nullptr);
        }

        // Inpainting mask blend: keep unmasked regions anchored to original latent trajectory
        if (is_inpaint) {
            const float sn = static_cast<float>(st.sigma_next);
            const float* orig_p = orig_latent.f32_data();
            for (int c = 0; c < lat_c; ++c) {
                for (size_t px = 0; px < lat_hw; ++px) {
                    const size_t idx = static_cast<size_t>(c) * lat_hw + px;
                    const float m = lat_mask[px];
                    const float orig_noised = (sn <= 1e-6f)
                        ? orig_p[idx]
                        : (is_flow
                            ? ((1.0f - sn) * orig_p[idx] + sn * init_noise[idx])
                            : (orig_p[idx] + sn * init_noise[idx]));
                    lat_ptr[idx] = m * lat_ptr[idx] + (1.0f - m) * orig_noised;
                }
            }
        }
    }

    if (req.on_progress) {
        req.on_progress(GenerationProgress{eff_steps, eff_steps, 0.0, 0.0});
    }

    return vae_decoder_->decode(latent, out_image, error);
}

bool save_ppm(const std::string& path, const ImageRgb8& image, std::string& error) {
    if (!image.valid()) {
        error = "Cannot write invalid RGB8 image";
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        error = "Failed to open output image path: " + path;
        return false;
    }
    const std::string header = "P6\n" + std::to_string(image.width) + " " + std::to_string(image.height) + "\n255\n";
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(image.pixels.data()),
              static_cast<std::streamsize>(image.pixels.size()));
    if (!out) {
        error = "Failed writing pixel payload to " + path;
        return false;
    }
    return true;
}

bool save_png(const std::string& path, const ImageRgb8& image, std::string& error) {
    std::vector<uint8_t> png;
    if (!encode_png_memory(image, png, error)) {
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        error = "Failed to open PNG output path: " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!out) {
        error = "Failed writing PNG payload to " + path;
        return false;
    }
    return true;
}

ModelFamily detect_model_family(const WeightArchive& archive) noexcept {
    const auto& meta = archive.metadata();
    for (const char* key : {"general.architecture", "modelspec.architecture", "diffusion.source_architecture"}) {
        auto it = meta.find(key);
        if (it == meta.end()) continue;
        const std::string& arch = it->second;
        if (arch.find("diffusion_forge") != std::string::npos ||
            arch.find("haven_dit") != std::string::npos ||
            arch.find("haven_bundle") != std::string::npos ||
            arch.find("HavenBundle") != std::string::npos ||
            arch.find("HavenDit") != std::string::npos) {
            return ModelFamily::DiffusionForgeDiT;
        }
        if (arch.find("flux") != std::string::npos || arch.find("Flux") != std::string::npos) {
            return ModelFamily::FluxDiT;
        }
        if (arch.find("sdxl") != std::string::npos || arch.find("Sdxl") != std::string::npos) {
            return ModelFamily::Sdxl;
        }
        if (arch.find("sd1") != std::string::npos || arch.find("Sd15") != std::string::npos) {
            return ModelFamily::Sd15;
        }
    }

    bool has_sd_unet = false;
    bool has_vae = false;
    bool has_text = false;
    bool has_taesd = false;
    bool has_patch_embed = false;
    bool has_t_embedder = false;

    for (const auto& e : archive.entries()) {
        const auto& n = e.name;
        if (n.find("forge_dit.") != std::string::npos ||
            n.find("dit.patch_embed.weight") != std::string::npos ||
            n.find("dit.blocks.0.adaLN") != std::string::npos ||
            n.find("blocks.0.adaLN_modulation.") != std::string::npos) {
            return ModelFamily::DiffusionForgeDiT;
        }
        if (n == "patch_embed.weight") has_patch_embed = true;
        if (n == "t_embedder.mlp.0.weight") has_t_embedder = true;
        if (n.find("double_blocks.") != std::string::npos ||
            n.find("img_in.weight") != std::string::npos) {
            return ModelFamily::FluxDiT;
        }
        if (n.find("conditioner.embedders.") != std::string::npos ||
            n.find("model.diffusion_model.label_emb.") != std::string::npos ||
            n.find("add_embedding.linear_1.weight") != std::string::npos) {
            return ModelFamily::Sdxl;
        }
        if (n.find("model.diffusion_model.input_blocks.") != std::string::npos ||
            n.find("down_blocks.0.attentions.") != std::string::npos) {
            has_sd_unet = true;
        }
        if (n.find("decoder.conv_in.weight") != std::string::npos ||
            n.find("encoder.conv_in.weight") != std::string::npos ||
            n.find("post_quant_conv.weight") != std::string::npos) {
            has_vae = true;
        }
        if (n.find("decoder.layers.") != std::string::npos ||
            n.find(".conv.0.weight") != std::string::npos ||
            n.find("0.weight") == 0 || n.find("decoder.0.weight") == 0) {
            has_taesd = true;
        }
        if (n.find("text_model.encoder.layers.") != std::string::npos ||
            n.find("cond_stage_model.transformer.") != std::string::npos ||
            n.find("encoder.block.0.layer.0.") != std::string::npos ||
            n.find("token_emb.weight") != std::string::npos) {
            has_text = true;
        }
    }

    if (has_patch_embed && has_t_embedder) return ModelFamily::DiffusionForgeDiT;
    if (has_sd_unet) return ModelFamily::Sd15;
    if (has_vae || has_taesd) return ModelFamily::VaeStandalone;
    if (has_text) return ModelFamily::TextEncoderStandalone;
    return ModelFamily::Unknown;
}

const char* model_family_name(ModelFamily family) noexcept {
    switch (family) {
        case ModelFamily::Sdxl: return "SDXL";
        case ModelFamily::FluxDiT: return "Flux/DiT";
        case ModelFamily::Sd15: return "SD1.5";
        case ModelFamily::DiffusionForgeDiT: return "DiffusionForge/DiT";
        case ModelFamily::VaeStandalone: return "VAE/TAESD";
        case ModelFamily::TextEncoderStandalone: return "TextEncoder";
        default: return "Unknown";
    }
}

} // namespace haven_diff
