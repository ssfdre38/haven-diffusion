#pragma once

#include "haven_diff/scheduler.hpp"
#include "haven_diff/tensor.hpp"
#include "haven_diff/weights.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace haven_diff {

enum class ModelFamily : uint8_t {
    Unknown = 0,
    Sdxl = 1,
    FluxDiT = 2,
};

struct GenerationRequest {
    std::string prompt;
    std::string negative_prompt;
    int width = 1024;
    int height = 1024;
    int steps = 20;
    float cfg_scale = 5.5f;
    uint64_t seed = 42;
    SamplerKind sampler = SamplerKind::Euler;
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

struct Conditioning {
    TensorBuffer context;
    TensorBuffer pooled;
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

class DiffusionSession {
public:
    DiffusionSession(std::unique_ptr<ITextEncoder> text_encoder,
                     std::unique_ptr<IDenoiser> denoiser,
                     std::unique_ptr<IVaeDecoder> vae_decoder);

    bool generate(const GenerationRequest& req, ImageRgb8& out_image, std::string& error);

private:
    std::unique_ptr<ITextEncoder> text_encoder_;
    std::unique_ptr<IDenoiser> denoiser_;
    std::unique_ptr<IVaeDecoder> vae_decoder_;
};

bool save_ppm(const std::string& path, const ImageRgb8& image, std::string& error);
ModelFamily detect_model_family(const WeightArchive& archive) noexcept;

} // namespace haven_diff
