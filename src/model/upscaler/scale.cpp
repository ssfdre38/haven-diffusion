#include "model/upscaler/scale.hpp"

#include "model/upscaler/compact_esrgan.hpp"
#include "model/upscaler/esrgan.hpp"
#include "model/upscaler/mosr.hpp"
#include "model_loader.h"

namespace sd::upscaling {
    Description describe(const String2TensorStorage& tensors) {
        if (tensors.count("gblocks.0.weight")) {
            const auto config = MoSRConfig::detect_from_weights(tensors);
            return config.is_valid() ? Description{Architecture::MoSR, config.scale} : Description{};
        }
        if (tensors.count("conv_first.weight") && tensors.count("conv_last.weight") && tensors.count("body.0.rdb1.conv1.weight")) {
            const auto config = ESRGANConfig::detect_from_weights(tensors);
            if (config.scale > 0 && config.unshuffle_scale > 0 && config.num_out_ch == 3) {
                return {Architecture::ESRGAN, config.scale};
            }
            return {};
        }
        const auto compact = CompactESRGANConfig::detect_from_weights(tensors);
        return compact.is_valid() ? Description{Architecture::CompactESRGAN, compact.scale} : Description{};
    }

    int probe_scale(const std::string& path) {
        ModelLoader loader;
        if (path.empty() || !loader.init_from_file_and_convert_name(path, "", VERSION_ESRGAN))
            return 0;
        return describe(loader.get_tensor_storage_map()).scale;
    }
}
