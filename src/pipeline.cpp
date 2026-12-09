#include "haven_diff/pipeline.hpp"

#include <cmath>
#include <fstream>
#include <string>

namespace haven_diff {

DiffusionSession::DiffusionSession(std::unique_ptr<ITextEncoder> text_encoder,
                                   std::unique_ptr<IDenoiser> denoiser,
                                   std::unique_ptr<IVaeDecoder> vae_decoder)
    : text_encoder_(std::move(text_encoder)),
      denoiser_(std::move(denoiser)),
      vae_decoder_(std::move(vae_decoder)) {}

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

    const bool use_cfg = (req.cfg_scale > 1.0f + 1e-4f);
    Conditioning uncond;
    if (use_cfg) {
        if (!text_encoder_->encode(req.negative_prompt, uncond, error)) {
            return false;
        }
    }

    const int lat_c = denoiser_->latent_channels();
    const int lat_h = req.height / scale;
    const int lat_w = req.width / scale;

    TensorBuffer latent(DType::F32, {1, lat_c, lat_h, lat_w});
    DeterministicRng rng(req.seed);
    const size_t lat_count = static_cast<size_t>(latent.shape().numel());
    rng.fill_normal_f32(latent.f32_data(), lat_count);

    NoiseScheduler scheduler(req.sampler, req.steps, req.flow_shift);
    const auto& sched = scheduler.schedule();
    const float sigma_init = static_cast<float>(sched.front().sigma);
    float* lat_ptr = latent.f32_data();
    if (req.sampler != SamplerKind::RectifiedFlow) {
        for (size_t i = 0; i < lat_count; ++i) {
            lat_ptr[i] *= sigma_init;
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

    for (int step = 0; step < scheduler.steps(); ++step) {
        const auto& st = sched[static_cast<size_t>(step)];
        if (req.on_progress) {
            const GenerationProgress prog{step, scheduler.steps(), st.sigma, st.timestep};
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

        scheduler.step(step,
                       eps_cond.f32_data(),
                       lat_ptr,
                       lat_count,
                       &rng,
                       pred_type,
                       prev_denoised.raw_data() ? prev_denoised.f32_data() : nullptr);
    }

    if (req.on_progress) {
        req.on_progress(GenerationProgress{scheduler.steps(), scheduler.steps(), 0.0, 0.0});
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
    if (!image.valid()) {
        error = "Cannot write invalid RGB8 image to PNG";
        return false;
    }

    auto push_be32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >>  8) & 0xFFu));
        buf.push_back(static_cast<uint8_t>( v        & 0xFFu));
    };

    auto crc32_ieee = [](const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) -> uint32_t {
        for (size_t i = 0; i < len; ++i) {
            crc ^= data[i];
            for (int b = 0; b < 8; ++b) {
                crc = (crc >> 1) ^ (0xEDB88320u & static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u)));
            }
        }
        return crc;
    };

    auto write_chunk = [&](std::vector<uint8_t>& dst, const char type[4], const uint8_t* payload, size_t len) {
        push_be32(dst, static_cast<uint32_t>(len));
        dst.insert(dst.end(), reinterpret_cast<const uint8_t*>(type), reinterpret_cast<const uint8_t*>(type) + 4);
        if (len > 0) dst.insert(dst.end(), payload, payload + len);
        uint32_t crc = crc32_ieee(reinterpret_cast<const uint8_t*>(type), 4);
        if (len > 0) crc = crc32_ieee(payload, len, crc);
        push_be32(dst, crc ^ 0xFFFFFFFFu);
    };

    // Build raw filtered scanlines (filter type 0 per row)
    const size_t row_rgb = static_cast<size_t>(image.width) * 3u;
    const size_t raw_size = static_cast<size_t>(image.height) * (1u + row_rgb);
    std::vector<uint8_t> raw;
    raw.reserve(raw_size);
    for (int y = 0; y < image.height; ++y) {
        raw.push_back(0x00u);
        const uint8_t* row = image.pixels.data() + static_cast<size_t>(y) * row_rgb;
        raw.insert(raw.end(), row, row + row_rgb);
    }

    // Wrap raw scanlines in RFC 1950/1951 stored-block zlib stream
    std::vector<uint8_t> zlib;
    zlib.reserve(raw.size() + (raw.size() / 65535u + 2u) * 5u + 6u);
    zlib.push_back(0x78u); // CMF: DEFLATE, 32K window
    zlib.push_back(0x01u); // FLG: no preset dict, FCHECK valid ((0x78*256+0x01)%31 == 0)

    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - pos);
        const bool is_final = (pos + chunk == raw.size());
        zlib.push_back(is_final ? 0x01u : 0x00u);
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        zlib.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        zlib.insert(zlib.end(), raw.data() + pos, raw.data() + pos + chunk);
        pos += chunk;
    }

    // Adler-32 checksum
    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    push_be32(zlib, (s2 << 16) | s1);

    // Assemble PNG file
    static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<uint8_t> png;
    png.reserve(zlib.size() + 128u);
    png.insert(png.end(), kPngSig, kPngSig + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    push_be32(ihdr, static_cast<uint32_t>(image.width));
    push_be32(ihdr, static_cast<uint32_t>(image.height));
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(2u); // RGB color type
    ihdr.push_back(0u); // compression
    ihdr.push_back(0u); // filter
    ihdr.push_back(0u); // interlace
    write_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    write_chunk(png, "IDAT", zlib.data(), zlib.size());
    write_chunk(png, "IEND", nullptr, 0);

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
    auto arch_it = meta.find("general.architecture");
    if (arch_it != meta.end()) {
        const std::string& arch = arch_it->second;
        if (arch.find("diffusion_forge") != std::string::npos || arch.find("haven_dit") != std::string::npos) {
            return ModelFamily::DiffusionForgeDiT;
        }
        if (arch.find("flux") != std::string::npos) return ModelFamily::FluxDiT;
        if (arch.find("sdxl") != std::string::npos) return ModelFamily::Sdxl;
        if (arch.find("sd1") != std::string::npos) return ModelFamily::Sd15;
    }

    bool has_sd_unet = false;
    bool has_vae = false;
    bool has_text = false;
    bool has_taesd = false;

    for (const auto& e : archive.entries()) {
        const auto& n = e.name;
        if (n.find("forge_dit.") != std::string::npos ||
            n.find("dit.blocks.0.adaLN") != std::string::npos) {
            return ModelFamily::DiffusionForgeDiT;
        }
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
            n.find("encoder.conv_in.weight") != std::string::npos) {
            has_vae = true;
        }
        if (n.find("decoder.layers.") != std::string::npos ||
            n.find(".conv.0.weight") != std::string::npos ||
            n.find("0.weight") == 0 || n.find("decoder.0.weight") == 0) {
            has_taesd = true;
        }
        if (n.find("text_model.encoder.layers.") != std::string::npos ||
            n.find("cond_stage_model.transformer.") != std::string::npos) {
            has_text = true;
        }
    }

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
