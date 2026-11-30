#ifndef __SD_MODEL_UPSCALER_COMPACT_ESRGAN_HPP__
#define __SD_MODEL_UPSCALER_COMPACT_ESRGAN_HPP__

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model/upscaler/pixel_shuffle.hpp"

/*
    =========================  SRVGGNetCompact (RealESRGAN v3 / AnimeVideo v3)  =========================
    References:
    https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/archs/srvgg_arch.py
*/

/**
 * Architecture parameters auto-detected from SRVGGNetCompact weights (`body.0..N`).
 */
struct CompactESRGANConfig {
    int scale      = 4;
    int num_conv   = 16;
    int num_in_ch  = 3;
    int num_out_ch = 3;
    int num_feat   = 64;

    bool is_valid() const {
        return num_in_ch == 3 && num_out_ch == 3 && scale >= 2 && num_conv >= 0 && num_feat > 0;
    }

    static CompactESRGANConfig detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                                   const std::string& prefix = "") {
        CompactESRGANConfig config;
        config.scale    = 0;
        config.num_conv = -1;

        auto find_tensor = [&](const std::string& suffix, int expected_dims) -> const TensorStorage* {
            std::string name = prefix.empty() ? suffix : prefix + "." + suffix;
            auto iter        = tensor_storage_map.find(name);
            if (iter == tensor_storage_map.end() || iter->second.n_dims != expected_dims) {
                return nullptr;
            }
            return &iter->second;
        };

        // Never collide with RRDBNet (`body.0.rdb1.conv1.weight`).
        if (find_tensor("body.0.rdb1.conv1.weight", 4) != nullptr) {
            return config;
        }

        const TensorStorage* conv_first = find_tensor("body.0.weight", 4);
        const TensorStorage* prelu0     = find_tensor("body.1.weight", 1);
        if (conv_first == nullptr || prelu0 == nullptr) {
            return config;
        }

        int max_idx                     = -1;
        const std::string body_prefix   = prefix.empty() ? "body." : prefix + ".body.";
        for (const auto& [name, _] : tensor_storage_map) {
            if (!starts_with(name, body_prefix)) {
                continue;
            }
            size_t pos = name.find('.', body_prefix.size());
            if (pos == std::string::npos) {
                continue;
            }
            try {
                int idx = std::stoi(name.substr(body_prefix.size(), pos - body_prefix.size()));
                max_idx = std::max(max_idx, idx);
            } catch (...) {
            }
        }
        if (max_idx < 2 || (max_idx % 2) != 0) {
            return config;
        }

        const TensorStorage* conv_last = find_tensor("body." + std::to_string(max_idx) + ".weight", 4);
        if (conv_last == nullptr) {
            return config;
        }

        const int in_ch     = (int)conv_first->ne[2];
        const int feat      = (int)conv_first->ne[3];
        const int out_pack  = (int)conv_last->ne[3];
        const int in_last   = (int)conv_last->ne[2];
        if (in_ch != 3 || feat <= 0 || in_last != feat || (out_pack % in_ch) != 0) {
            return config;
        }

        const int scale_sq = out_pack / in_ch;
        const int scale    = (int)std::lround(std::sqrt((double)scale_sq));
        if (scale < 2 || scale * scale != scale_sq) {
            return config;
        }

        // Validate every intermediate Conv2d (even) + PReLU (odd) pair.
        for (int idx = 0; idx < max_idx; idx += 2) {
            const TensorStorage* c = find_tensor("body." + std::to_string(idx) + ".weight", 4);
            const TensorStorage* p = find_tensor("body." + std::to_string(idx + 1) + ".weight", 1);
            if (c == nullptr || p == nullptr || c->ne[3] != feat || (p->ne[0] != 1 && p->ne[0] != feat)) {
                return config;
            }
        }

        config.num_in_ch  = in_ch;
        config.num_out_ch = in_ch;
        config.num_feat   = feat;
        config.scale      = scale;
        config.num_conv   = (max_idx - 2) / 2;

        LOG_VERBOSE("srvgg-compact: scale = %d, num_conv = %d, num_feat = %d",
                    config.scale, config.num_conv, config.num_feat);
        return config;
    }
};

/**
 * Channel-wise or scalar Parametric ReLU: max(0, x) - weight * max(0, -x).
 */
class PReLUBlock : public UnaryBlock {
protected:
    int64_t channels;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        auto iter      = tensor_storage_map.find(prefix + "weight");
        int64_t ne0    = (iter != tensor_storage_map.end() && iter->second.n_dims == 1) ? iter->second.ne[0] : channels;
        params["weight"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    }

public:
    explicit PReLUBlock(int64_t channels)
        : channels(channels) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        ggml_tensor* w = params["weight"];
        if (w->ne[0] > 1) {
            w = ggml_reshape_4d(ctx->ggml_ctx, w, 1, 1, w->ne[0], 1);
        }
        auto pos = ggml_relu(ctx->ggml_ctx, x);
        auto neg = ggml_relu(ctx->ggml_ctx, ggml_ext_scale(ctx, x, -1.f));
        return ggml_sub(ctx->ggml_ctx, pos, ggml_mul(ctx->ggml_ctx, neg, w));
    }
};

class SRVGGNetCompact : public GGMLBlock {
protected:
    CompactESRGANConfig config;

public:
    explicit SRVGGNetCompact(CompactESRGANConfig config)
        : config(std::move(config)) {
        blocks["body.0"] = std::shared_ptr<GGMLBlock>(new Conv2d(this->config.num_in_ch, this->config.num_feat, {3, 3}, {1, 1}, {1, 1}));
        blocks["body.1"] = std::shared_ptr<GGMLBlock>(new PReLUBlock(this->config.num_feat));
        for (int i = 0; i < this->config.num_conv; i++) {
            const int base                                   = 2 + i * 2;
            blocks["body." + std::to_string(base)]           = std::shared_ptr<GGMLBlock>(new Conv2d(this->config.num_feat, this->config.num_feat, {3, 3}, {1, 1}, {1, 1}));
            blocks["body." + std::to_string(base + 1)]       = std::shared_ptr<GGMLBlock>(new PReLUBlock(this->config.num_feat));
        }
        const int last_idx                         = 2 + this->config.num_conv * 2;
        const int up_ch                            = this->config.num_out_ch * this->config.scale * this->config.scale;
        blocks["body." + std::to_string(last_idx)] = std::shared_ptr<GGMLBlock>(new Conv2d(this->config.num_feat, up_ch, {3, 3}, {1, 1}, {1, 1}));
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        const int last_idx = 2 + config.num_conv * 2;
        ggml_tensor* out   = x;
        for (int i = 0; i <= last_idx; i++) {
            auto block = std::dynamic_pointer_cast<UnaryBlock>(blocks["body." + std::to_string(i)]);
            out        = block->forward(ctx, out);
            if (i % 4 == 1) {
                sd::ggml_graph_cut::mark_graph_cut(out, "srvgg.body." + std::to_string(i), "feat");
            }
        }
        out = sd::upscaling::pixel_shuffle(ctx->ggml_ctx, out, config.scale);
        auto base = ggml_upscale(ctx->ggml_ctx, x, config.scale, GGML_SCALE_MODE_NEAREST);
        out       = ggml_add(ctx->ggml_ctx, out, base);
        sd::ggml_graph_cut::mark_graph_cut(out, "srvgg.final", "out");
        return out;
    }
};

struct CompactESRGAN : public GGMLRunner {
    CompactESRGANConfig config;
    std::unique_ptr<SRVGGNetCompact> net;

    CompactESRGAN(ggml_backend_t backend,
                  const String2TensorStorage& tensor_storage_map      = {},
                  std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(CompactESRGANConfig::detect_from_weights(tensor_storage_map)) {
        if (!config.is_valid()) {
            return;
        }
        net = std::make_unique<SRVGGNetCompact>(config);
        net->init(params_ctx, tensor_storage_map, "");
    }

    std::string get_desc() override {
        return "srvgg-compact";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (!net) {
            return;
        }
        net->get_param_tensors(tensors);
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor) {
        if (!net) {
            return nullptr;
        }
        constexpr int kGraphNodes = 1 << 16;
        ggml_cgraph* gf           = new_graph_custom(kGraphNodes);
        ggml_tensor* x            = make_input(x_tensor);
        auto runner_ctx           = get_context();
        ggml_tensor* out          = net->forward(&runner_ctx, x);
        ggml_build_forward_expand(gf, out);
        return gf;
    }

    sd::Tensor<float> compute(const int n_threads, const sd::Tensor<float>& x) {
        auto get_graph = [&]() -> ggml_cgraph* { return build_graph(x); };
        return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
    }
};

#endif  // __SD_MODEL_UPSCALER_COMPACT_ESRGAN_HPP__
