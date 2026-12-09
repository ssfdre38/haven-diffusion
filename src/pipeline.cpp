#include "haven_diff/pipeline.hpp"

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
    if (scale <= 0 || (req.width % scale) != 0 || (req.height % scale) != 0) {
        error = "Width and height must be divisible by denoiser spatial compression";
        return false;
    }

    Conditioning cond;
    if (!text_encoder_->encode(req.prompt, cond, error)) {
        return false;
    }

    const int lat_c = denoiser_->latent_channels();
    const int lat_h = req.height / scale;
    const int lat_w = req.width / scale;

    TensorBuffer latent(DType::F32, {1, lat_c, lat_h, lat_w});
    DeterministicRng rng(req.seed);
    rng.fill_normal_f32(latent.f32_data(), static_cast<size_t>(latent.shape().numel()));

    NoiseScheduler scheduler(req.sampler, req.steps);
    const auto& sched = scheduler.schedule();
    const float sigma_init = static_cast<float>(sched.front().sigma);
    float* lat_ptr = latent.f32_data();
    const size_t lat_count = static_cast<size_t>(latent.shape().numel());
    if (req.sampler != SamplerKind::RectifiedFlow) {
        for (size_t i = 0; i < lat_count; ++i) {
            lat_ptr[i] *= sigma_init;
        }
    }

    TensorBuffer eps_out(DType::F32, {1, lat_c, lat_h, lat_w});
    for (int step = 0; step < scheduler.steps(); ++step) {
        if (!denoiser_->predict(latent, sched[static_cast<size_t>(step)].timestep, cond, eps_out, error)) {
            return false;
        }
        scheduler.step(step, eps_out.f32_data(), lat_ptr, lat_count, &rng);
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

ModelFamily detect_model_family(const WeightArchive& archive) noexcept {
    for (const auto& e : archive.entries()) {
        if (e.name.find("double_blocks.") != std::string::npos ||
            e.name.find("img_in.weight") != std::string::npos) {
            return ModelFamily::FluxDiT;
        }
        if (e.name.find("conditioner.embedders.") != std::string::npos ||
            e.name.find("model.diffusion_model.label_emb.") != std::string::npos) {
            return ModelFamily::Sdxl;
        }
    }
    return ModelFamily::Unknown;
}

} // namespace haven_diff
