// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/unet.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace haven_diff {

namespace {

std::optional<TensorView> require_unet_tensor(const WeightArchive& ar, const std::string& name, std::string& error) {
    auto tv = ar.find_tensor(name);
    if (!tv || !tv->valid()) {
        error = "Missing UNet tensor: " + name;
        return std::nullopt;
    }
    return tv;
}

bool load_unet_1d_f32(const WeightArchive& ar, const std::string& name, float* dst, size_t len, std::string& error) {
    auto tv = require_unet_tensor(ar, name, error);
    if (!tv) return false;
    if (static_cast<size_t>(tv->numel()) != len) {
        error = "Unexpected 1D shape for UNet tensor: " + name;
        return false;
    }
    if (!quant::dequantize_tensor(*tv, dst, len)) {
        error = "Failed to dequantize 1D UNet tensor: " + name;
        return false;
    }
    return true;
}

// View a 4D [out, in, 1, 1] or 2D [out, in] weight as a 2D [out, in] TensorView for linear()
TensorView as_2d_linear_weight(const TensorView& tv) noexcept {
    if (tv.shape.dims.size() == 2) return tv;
    if (tv.shape.dims.size() == 4 && tv.shape.dims[2] == 1 && tv.shape.dims[3] == 1) {
        TensorView v = tv;
        v.shape = TensorShape::make_contiguous({tv.shape.dims[0], tv.shape.dims[1]});
        return v;
    }
    return tv;
}

// CompVis / Stability AI sinusoidal timestep embedding: [cos(t * freqs), sin(t * freqs)]
void sinusoidal_embedding(double value, int dim, float* dst) noexcept {
    const int half = dim / 2;
    const double log_max = std::log(10000.0);
    for (int i = 0; i < half; ++i) {
        const double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(half));
        const double arg = value * freq;
        dst[i] = static_cast<float>(std::cos(arg));
        dst[i + half] = static_cast<float>(std::sin(arg));
    }
    if ((dim & 1) != 0) {
        dst[dim - 1] = 0.0f;
    }
}

// [C, S] -> [S, C]
void nchw_to_sc(const float* src, float* dst, int C, size_t S) noexcept {
    for (int c = 0; c < C; ++c) {
        const float* srow = src + static_cast<size_t>(c) * S;
        for (size_t s = 0; s < S; ++s) {
            dst[s * static_cast<size_t>(C) + static_cast<size_t>(c)] = srow[s];
        }
    }
}

// [S, C] -> [C, S]
void sc_to_nchw(const float* src, float* dst, int C, size_t S) noexcept {
    for (size_t s = 0; s < S; ++s) {
        const float* srow = src + s * static_cast<size_t>(C);
        for (int c = 0; c < C; ++c) {
            dst[static_cast<size_t>(c) * S + s] = srow[c];
        }
    }
}

// [S, H*D] -> [H, S, D]
void shd_to_hsd(const float* src, float* dst, int S, int H, int D) noexcept {
    const int HD = H * D;
    for (int h = 0; h < H; ++h) {
        float* h_dst = dst + static_cast<size_t>(h) * S * D;
        for (int s = 0; s < S; ++s) {
            std::memcpy(h_dst + static_cast<size_t>(s) * D,
                        src + static_cast<size_t>(s) * HD + static_cast<size_t>(h) * D,
                        static_cast<size_t>(D) * sizeof(float));
        }
    }
}

// [H, S, D] -> [S, H*D]
void hsd_to_shd(const float* src, float* dst, int S, int H, int D) noexcept {
    const int HD = H * D;
    for (int s = 0; s < S; ++s) {
        float* s_dst = dst + static_cast<size_t>(s) * HD;
        for (int h = 0; h < H; ++h) {
            std::memcpy(s_dst + static_cast<size_t>(h) * D,
                        src + (static_cast<size_t>(h) * S + s) * D,
                        static_cast<size_t>(D) * sizeof(float));
        }
    }
}

int choose_group_count(int channels) noexcept {
    if (channels % 32 == 0) return 32;
    if (channels % 16 == 0) return 16;
    if (channels % 8 == 0) return 8;
    if (channels % 4 == 0) return 4;
    return 1;
}

} // namespace

UnetDenoiser::UnetDenoiser(const WeightArchive& archive,
                           IDiffBackend& backend,
                           UnetConfig config)
    : archive_(&archive),
      backend_(&backend),
      cfg_(std::move(config)),
      arena_(32u * 1024u * 1024u) {}

std::unique_ptr<UnetDenoiser> UnetDenoiser::create_auto(const WeightArchive& archive,
                                                        IDiffBackend& backend,
                                                        std::string& error) {
    const char* prefixes[] = {"model.diffusion_model.", ""};
    std::string found_prefix;
    bool found = false;
    for (const char* p : prefixes) {
        if (archive.find_tensor(std::string(p) + "input_blocks.0.0.weight").has_value() &&
            archive.find_tensor(std::string(p) + "time_embed.0.weight").has_value() &&
            archive.find_tensor(std::string(p) + "out.2.weight").has_value()) {
            found_prefix = p;
            found = true;
            break;
        }
    }
    if (!found) {
        error = "No SD1.5/SDXL UNet weights found in archive";
        return nullptr;
    }

    UnetConfig cfg;
    cfg.prefix = found_prefix;

    auto in0 = archive.find_tensor(cfg.prefix + "input_blocks.0.0.weight");
    auto out2 = archive.find_tensor(cfg.prefix + "out.2.weight");
    auto te0 = archive.find_tensor(cfg.prefix + "time_embed.0.weight");
    if (!in0 || in0->shape.dims.size() != 4 || !out2 || out2->shape.dims.size() != 4 ||
        !te0 || te0->shape.dims.size() != 2) {
        error = "Invalid UNet core tensor shapes";
        return nullptr;
    }

    cfg.model_channels = static_cast<int>(in0->shape.dims[0]);
    cfg.in_channels = static_cast<int>(in0->shape.dims[1]);
    cfg.out_channels = static_cast<int>(out2->shape.dims[0]);
    cfg.time_embed_dim = static_cast<int>(te0->shape.dims[0]);

    auto lbl0 = archive.find_tensor(cfg.prefix + "label_emb.0.0.weight");
    if (lbl0 && lbl0->shape.dims.size() == 2) {
        cfg.has_label_emb = true;
        cfg.label_emb_in_dim = static_cast<int>(lbl0->shape.dims[1]);
        cfg.family = ModelFamily::Sdxl;
        cfg.fixed_num_heads = 0;
        cfg.fixed_head_dim = 64;
    } else {
        cfg.has_label_emb = false;
        cfg.family = ModelFamily::Sd15;
        cfg.fixed_num_heads = (cfg.model_channels % 8 == 0) ? 8 : 1;
        cfg.fixed_head_dim = 0;
    }

    // Auto-discover context_dim from any attn2.to_k.weight
    cfg.context_dim = cfg.has_label_emb ? 2048 : 768;
    const std::string ctx_probe_names[] = {
        cfg.prefix + "middle_block.1.transformer_blocks.0.attn2.to_k.weight",
        cfg.prefix + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight",
        cfg.prefix + "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight",
    };
    for (const auto& name : ctx_probe_names) {
        auto tk = archive.find_tensor(name);
        if (tk && tk->shape.dims.size() == 2) {
            cfg.context_dim = static_cast<int>(tk->shape.dims[1]);
            break;
        }
    }

    // Count input_blocks and output_blocks dynamically
    int nin = 0;
    while (archive.find_tensor(cfg.prefix + "input_blocks." + std::to_string(nin) + ".0.weight").has_value() ||
           archive.find_tensor(cfg.prefix + "input_blocks." + std::to_string(nin) + ".0.in_layers.0.weight").has_value() ||
           archive.find_tensor(cfg.prefix + "input_blocks." + std::to_string(nin) + ".0.op.weight").has_value()) {
        ++nin;
    }
    int nout = 0;
    while (archive.find_tensor(cfg.prefix + "output_blocks." + std::to_string(nout) + ".0.in_layers.0.weight").has_value()) {
        ++nout;
    }
    if (nin == 0 || nout == 0) {
        error = "UNet archive has zero input_blocks or output_blocks";
        return nullptr;
    }
    cfg.num_input_blocks = nin;
    cfg.num_output_blocks = nout;

    return std::make_unique<UnetDenoiser>(archive, backend, std::move(cfg));
}

bool UnetDenoiser::compute_time_and_label_emb(double timestep,
                                              int target_h,
                                              int target_w,
                                              const Conditioning& cond,
                                              std::vector<float>& emb_out,
                                              std::string& error) {
    std::vector<float> t_sin(static_cast<size_t>(cfg_.model_channels));
    sinusoidal_embedding(timestep, cfg_.model_channels, t_sin.data());

    auto te0_w = require_unet_tensor(*archive_, cfg_.prefix + "time_embed.0.weight", error);
    auto te0_b = archive_->find_tensor(cfg_.prefix + "time_embed.0.bias");
    auto te2_w = require_unet_tensor(*archive_, cfg_.prefix + "time_embed.2.weight", error);
    auto te2_b = archive_->find_tensor(cfg_.prefix + "time_embed.2.bias");
    if (!te0_w || !te2_w) return false;

    std::vector<float> te_mid(static_cast<size_t>(cfg_.time_embed_dim));
    emb_out.resize(static_cast<size_t>(cfg_.time_embed_dim));

    if (!backend_->linear(t_sin.data(), *te0_w, te0_b ? &(*te0_b) : nullptr, te_mid.data(), 1u)) {
        error = "UNet time_embed.0 failed";
        return false;
    }
    backend_->silu_inplace(te_mid.data(), te_mid.size());
    if (!backend_->linear(te_mid.data(), *te2_w, te2_b ? &(*te2_b) : nullptr, emb_out.data(), 1u)) {
        error = "UNet time_embed.2 failed";
        return false;
    }

    if (cfg_.has_label_emb) {
        auto le0_w = require_unet_tensor(*archive_, cfg_.prefix + "label_emb.0.0.weight", error);
        auto le0_b = archive_->find_tensor(cfg_.prefix + "label_emb.0.0.bias");
        auto le2_w = require_unet_tensor(*archive_, cfg_.prefix + "label_emb.0.2.weight", error);
        auto le2_b = archive_->find_tensor(cfg_.prefix + "label_emb.0.2.bias");
        if (!le0_w || !le2_w) return false;

        std::vector<float> y_in(static_cast<size_t>(cfg_.label_emb_in_dim), 0.0f);
        size_t offset = 0;
        if (cond.pooled.raw_data()) {
            const size_t pooled_n = std::min(static_cast<size_t>(cond.pooled.shape().numel()), y_in.size());
            std::memcpy(y_in.data(), cond.pooled.f32_data(), pooled_n * sizeof(float));
            offset = pooled_n;
        }
        // Standard SDXL micro-conditioning: [orig_h, orig_w, crop_top, crop_left, target_h, target_w]
        const double time_ids[6] = {
            static_cast<double>(target_h),
            static_cast<double>(target_w),
            0.0,
            0.0,
            static_cast<double>(target_h),
            static_cast<double>(target_w),
        };
        const int rem = cfg_.label_emb_in_dim - static_cast<int>(offset);
        if (rem >= 6 && (rem % 6) == 0) {
            const int per_id_dim = rem / 6;
            for (int k = 0; k < 6; ++k) {
                sinusoidal_embedding(time_ids[k], per_id_dim, y_in.data() + offset + static_cast<size_t>(k) * per_id_dim);
            }
        }

        std::vector<float> le_mid(static_cast<size_t>(cfg_.time_embed_dim));
        std::vector<float> le_out(static_cast<size_t>(cfg_.time_embed_dim));
        if (!backend_->linear(y_in.data(), *le0_w, le0_b ? &(*le0_b) : nullptr, le_mid.data(), 1u)) {
            error = "UNet label_emb.0.0 failed";
            return false;
        }
        backend_->silu_inplace(le_mid.data(), le_mid.size());
        if (!backend_->linear(le_mid.data(), *le2_w, le2_b ? &(*le2_b) : nullptr, le_out.data(), 1u)) {
            error = "UNet label_emb.0.2 failed";
            return false;
        }
        for (size_t i = 0; i < emb_out.size(); ++i) emb_out[i] += le_out[i];
    }

    return true;
}

bool UnetDenoiser::run_resblock(const std::string& p,
                                const float* input,
                                int in_ch,
                                const float* emb,
                                int h,
                                int w,
                                std::vector<float>& output,
                                int& out_ch,
                                std::string& error) {
    auto in_conv_w = require_unet_tensor(*archive_, p + ".in_layers.2.weight", error);
    auto in_conv_b = archive_->find_tensor(p + ".in_layers.2.bias");
    auto emb_w = require_unet_tensor(*archive_, p + ".emb_layers.1.weight", error);
    auto emb_b = archive_->find_tensor(p + ".emb_layers.1.bias");
    auto out_conv_w = require_unet_tensor(*archive_, p + ".out_layers.3.weight", error);
    auto out_conv_b = archive_->find_tensor(p + ".out_layers.3.bias");
    if (!in_conv_w || !emb_w || !out_conv_w || in_conv_w->shape.dims.size() != 4) {
        if (error.empty()) error = "Invalid UNet ResBlock weights in " + p;
        return false;
    }

    out_ch = static_cast<int>(in_conv_w->shape.dims[0]);
    const size_t spatial = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t in_n = static_cast<size_t>(in_ch) * spatial;
    const size_t out_n = static_cast<size_t>(out_ch) * spatial;
    output.resize(out_n);

    ScopedScratch scope(arena_);
    float* h1 = arena_.allocate<float>(in_n);
    float* h2 = arena_.allocate<float>(out_n);
    float* gn_w = arena_.allocate<float>(static_cast<size_t>(std::max(in_ch, out_ch)));
    float* gn_b = arena_.allocate<float>(static_cast<size_t>(std::max(in_ch, out_ch)));
    float* emb_silu = arena_.allocate<float>(static_cast<size_t>(cfg_.time_embed_dim));
    float* emb_proj = arena_.allocate<float>(static_cast<size_t>(out_ch));
    if (!h1 || !h2 || !gn_w || !gn_b || !emb_silu || !emb_proj) {
        error = "ScratchArena allocation failed in UNet ResBlock";
        return false;
    }

    // 1. in_layers: GroupNorm(32, eps=1e-5) + SiLU + Conv3x3
    if (!load_unet_1d_f32(*archive_, p + ".in_layers.0.weight", gn_w, static_cast<size_t>(in_ch), error) ||
        !load_unet_1d_f32(*archive_, p + ".in_layers.0.bias", gn_b, static_cast<size_t>(in_ch), error)) {
        return false;
    }
    std::memcpy(h1, input, in_n * sizeof(float));
    backend_->group_norm(h1, gn_w, gn_b, in_ch, h, w, choose_group_count(in_ch), 1e-5f, true);
    if (!backend_->conv2d_nchw(h1, *in_conv_w, in_conv_b ? &(*in_conv_b) : nullptr, h2, in_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) {
        error = "UNet ResBlock in_layers.2 conv failed in " + p;
        return false;
    }

    // 2. emb_layers: SiLU(emb) -> Linear -> broadcast add across [H, W]
    std::memcpy(emb_silu, emb, static_cast<size_t>(cfg_.time_embed_dim) * sizeof(float));
    backend_->silu_inplace(emb_silu, static_cast<size_t>(cfg_.time_embed_dim));
    if (!backend_->linear(emb_silu, *emb_w, emb_b ? &(*emb_b) : nullptr, emb_proj, 1u)) {
        error = "UNet ResBlock emb_layers.1 failed in " + p;
        return false;
    }
    for (int c = 0; c < out_ch; ++c) {
        const float ev = emb_proj[c];
        float* plane = h2 + static_cast<size_t>(c) * spatial;
        for (size_t s = 0; s < spatial; ++s) plane[s] += ev;
    }

    // 3. out_layers: GroupNorm(32, eps=1e-5) + SiLU + Conv3x3
    if (!load_unet_1d_f32(*archive_, p + ".out_layers.0.weight", gn_w, static_cast<size_t>(out_ch), error) ||
        !load_unet_1d_f32(*archive_, p + ".out_layers.0.bias", gn_b, static_cast<size_t>(out_ch), error)) {
        return false;
    }
    backend_->group_norm(h2, gn_w, gn_b, out_ch, h, w, choose_group_count(out_ch), 1e-5f, true);
    if (!backend_->conv2d_nchw(h2, *out_conv_w, out_conv_b ? &(*out_conv_b) : nullptr, output.data(), out_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) {
        error = "UNet ResBlock out_layers.3 conv failed in " + p;
        return false;
    }

    // 4. Residual skip (skip_connection if channels differ, else identity)
    if (in_ch != out_ch) {
        auto sc_w = require_unet_tensor(*archive_, p + ".skip_connection.weight", error);
        auto sc_b = archive_->find_tensor(p + ".skip_connection.bias");
        if (!sc_w) return false;
        if (!backend_->conv2d_nchw(input, *sc_w, sc_b ? &(*sc_b) : nullptr, h2, in_ch, h, w, out_ch, 1, 1, 1, 0, &arena_)) {
            error = "UNet ResBlock skip_connection failed in " + p;
            return false;
        }
        for (size_t i = 0; i < out_n; ++i) output[i] += h2[i];
    } else {
        for (size_t i = 0; i < out_n; ++i) output[i] += input[i];
    }

    return true;
}

bool UnetDenoiser::run_spatial_transformer(const std::string& p,
                                           std::vector<float>& x,
                                           int channels,
                                           int h,
                                           int w,
                                           const float* context,
                                           int seq_ctx,
                                           std::string& error) {
    const int S = h * w;
    const size_t spatial = static_cast<size_t>(S);
    const size_t total = static_cast<size_t>(channels) * spatial;

    // Count transformer_blocks dynamically (SD1.5 = 1, SDXL = 2 or 10)
    int num_blocks = 0;
    while (archive_->find_tensor(p + ".transformer_blocks." + std::to_string(num_blocks) + ".norm1.weight").has_value()) {
        ++num_blocks;
    }
    if (num_blocks == 0) {
        error = "SpatialTransformer has zero transformer_blocks: " + p;
        return false;
    }

    int num_heads = 1;
    if (cfg_.fixed_num_heads > 0 && (channels % cfg_.fixed_num_heads) == 0) {
        num_heads = cfg_.fixed_num_heads;
    } else if (cfg_.fixed_head_dim > 0 && (channels % cfg_.fixed_head_dim) == 0) {
        num_heads = channels / cfg_.fixed_head_dim;
    } else if (channels % 8 == 0) {
        num_heads = 8;
    }
    const int head_dim = channels / num_heads;

    ScopedScratch scope(arena_);
    float* norm_nchw = arena_.allocate<float>(total);
    float* tok = arena_.allocate<float>(total);       // [S, C]
    float* tok_tmp = arena_.allocate<float>(total);   // [S, C]
    float* q_buf = arena_.allocate<float>(total);
    float* k_self = arena_.allocate<float>(total);
    float* v_self = arena_.allocate<float>(total);
    float* k_cross = arena_.allocate<float>(static_cast<size_t>(seq_ctx) * channels);
    float* v_cross = arena_.allocate<float>(static_cast<size_t>(seq_ctx) * channels);
    float* q_h = arena_.allocate<float>(total);
    float* k_h = arena_.allocate<float>(std::max(total, static_cast<size_t>(seq_ctx) * channels));
    float* v_h = arena_.allocate<float>(std::max(total, static_cast<size_t>(seq_ctx) * channels));
    float* attn_h = arena_.allocate<float>(total);
    float* attn_out = arena_.allocate<float>(total);
    float* w1d = arena_.allocate<float>(static_cast<size_t>(channels));
    float* b1d = arena_.allocate<float>(static_cast<size_t>(channels));

    if (!norm_nchw || !tok || !tok_tmp || !q_buf || !k_self || !v_self ||
        !k_cross || !v_cross || !q_h || !k_h || !v_h || !attn_h || !attn_out || !w1d || !b1d) {
        error = "ScratchArena allocation failed in SpatialTransformer";
        return false;
    }

    // 1. GroupNorm(32, eps=1e-6) + proj_in ([S, C])
    if (!load_unet_1d_f32(*archive_, p + ".norm.weight", w1d, static_cast<size_t>(channels), error) ||
        !load_unet_1d_f32(*archive_, p + ".norm.bias", b1d, static_cast<size_t>(channels), error)) {
        return false;
    }
    std::memcpy(norm_nchw, x.data(), total * sizeof(float));
    backend_->group_norm(norm_nchw, w1d, b1d, channels, h, w, choose_group_count(channels), 1e-6f, false);

    nchw_to_sc(norm_nchw, tok_tmp, channels, spatial);
    auto pin_w = require_unet_tensor(*archive_, p + ".proj_in.weight", error);
    auto pin_b = archive_->find_tensor(p + ".proj_in.bias");
    if (!pin_w) return false;
    const TensorView pin_w2d = as_2d_linear_weight(*pin_w);
    if (!backend_->linear(tok_tmp, pin_w2d, pin_b ? &(*pin_b) : nullptr, tok, spatial)) {
        error = "SpatialTransformer proj_in failed in " + p;
        return false;
    }

    // 2. BasicTransformerBlocks
    for (int tb = 0; tb < num_blocks; ++tb) {
        const std::string tp = p + ".transformer_blocks." + std::to_string(tb);

        // 2a. Self-Attention (attn1)
        if (!load_unet_1d_f32(*archive_, tp + ".norm1.weight", w1d, static_cast<size_t>(channels), error) ||
            !load_unet_1d_f32(*archive_, tp + ".norm1.bias", b1d, static_cast<size_t>(channels), error)) {
            return false;
        }
        std::memcpy(tok_tmp, tok, total * sizeof(float));
        backend_->layer_norm(tok_tmp, w1d, b1d, spatial, static_cast<size_t>(channels), 1e-5f);

        auto q1 = require_unet_tensor(*archive_, tp + ".attn1.to_q.weight", error);
        auto k1 = require_unet_tensor(*archive_, tp + ".attn1.to_k.weight", error);
        auto v1 = require_unet_tensor(*archive_, tp + ".attn1.to_v.weight", error);
        auto o1w = require_unet_tensor(*archive_, tp + ".attn1.to_out.0.weight", error);
        auto o1b = archive_->find_tensor(tp + ".attn1.to_out.0.bias");
        if (!q1 || !k1 || !v1 || !o1w) return false;

        if (!backend_->linear(tok_tmp, *q1, nullptr, q_buf, spatial) ||
            !backend_->linear(tok_tmp, *k1, nullptr, k_self, spatial) ||
            !backend_->linear(tok_tmp, *v1, nullptr, v_self, spatial)) {
            error = "SpatialTransformer attn1 QKV failed in " + tp;
            return false;
        }
        shd_to_hsd(q_buf, q_h, S, num_heads, head_dim);
        shd_to_hsd(k_self, k_h, S, num_heads, head_dim);
        shd_to_hsd(v_self, v_h, S, num_heads, head_dim);
        backend_->flash_attention(q_h, k_h, v_h, attn_h, num_heads, num_heads, S, S, head_dim, 0.0f, false, nullptr);
        hsd_to_shd(attn_h, attn_out, S, num_heads, head_dim);

        if (!backend_->linear(attn_out, *o1w, o1b ? &(*o1b) : nullptr, tok_tmp, spatial)) {
            error = "SpatialTransformer attn1 to_out failed in " + tp;
            return false;
        }
        for (size_t i = 0; i < total; ++i) tok[i] += tok_tmp[i];

        // 2b. Cross-Attention (attn2)
        if (!load_unet_1d_f32(*archive_, tp + ".norm2.weight", w1d, static_cast<size_t>(channels), error) ||
            !load_unet_1d_f32(*archive_, tp + ".norm2.bias", b1d, static_cast<size_t>(channels), error)) {
            return false;
        }
        std::memcpy(tok_tmp, tok, total * sizeof(float));
        backend_->layer_norm(tok_tmp, w1d, b1d, spatial, static_cast<size_t>(channels), 1e-5f);

        auto q2 = require_unet_tensor(*archive_, tp + ".attn2.to_q.weight", error);
        auto k2 = require_unet_tensor(*archive_, tp + ".attn2.to_k.weight", error);
        auto v2 = require_unet_tensor(*archive_, tp + ".attn2.to_v.weight", error);
        auto o2w = require_unet_tensor(*archive_, tp + ".attn2.to_out.0.weight", error);
        auto o2b = archive_->find_tensor(tp + ".attn2.to_out.0.bias");
        if (!q2 || !k2 || !v2 || !o2w) return false;

        if (!backend_->linear(tok_tmp, *q2, nullptr, q_buf, spatial) ||
            !backend_->linear(context, *k2, nullptr, k_cross, static_cast<size_t>(seq_ctx)) ||
            !backend_->linear(context, *v2, nullptr, v_cross, static_cast<size_t>(seq_ctx))) {
            error = "SpatialTransformer attn2 QKV failed in " + tp;
            return false;
        }
        shd_to_hsd(q_buf, q_h, S, num_heads, head_dim);
        shd_to_hsd(k_cross, k_h, seq_ctx, num_heads, head_dim);
        shd_to_hsd(v_cross, v_h, seq_ctx, num_heads, head_dim);
        backend_->flash_attention(q_h, k_h, v_h, attn_h, num_heads, num_heads, S, seq_ctx, head_dim, 0.0f, false, nullptr);
        hsd_to_shd(attn_h, attn_out, S, num_heads, head_dim);

        if (!backend_->linear(attn_out, *o2w, o2b ? &(*o2b) : nullptr, tok_tmp, spatial)) {
            error = "SpatialTransformer attn2 to_out failed in " + tp;
            return false;
        }
        for (size_t i = 0; i < total; ++i) tok[i] += tok_tmp[i];

        // 2c. FeedForward (GEGLU: ff.net.0.proj -> geglu -> ff.net.2)
        if (!load_unet_1d_f32(*archive_, tp + ".norm3.weight", w1d, static_cast<size_t>(channels), error) ||
            !load_unet_1d_f32(*archive_, tp + ".norm3.bias", b1d, static_cast<size_t>(channels), error)) {
            return false;
        }
        std::memcpy(tok_tmp, tok, total * sizeof(float));
        backend_->layer_norm(tok_tmp, w1d, b1d, spatial, static_cast<size_t>(channels), 1e-5f);

        auto ff0_w = require_unet_tensor(*archive_, tp + ".ff.net.0.proj.weight", error);
        auto ff0_b = archive_->find_tensor(tp + ".ff.net.0.proj.bias");
        auto ff2_w = require_unet_tensor(*archive_, tp + ".ff.net.2.weight", error);
        auto ff2_b = archive_->find_tensor(tp + ".ff.net.2.bias");
        if (!ff0_w || !ff2_w || ff0_w->shape.dims.size() != 2) return false;

        const size_t proj_dim = static_cast<size_t>(ff0_w->shape.dims[0]);
        const size_t inner_dim = proj_dim / 2u;

        ScopedScratch ff_scope(arena_);
        float* ff_proj = arena_.allocate<float>(spatial * proj_dim);
        float* ff_act = arena_.allocate<float>(spatial * inner_dim);
        if (!ff_proj || !ff_act) {
            error = "ScratchArena allocation failed in UNet FeedForward";
            return false;
        }

        if (!backend_->linear(tok_tmp, *ff0_w, ff0_b ? &(*ff0_b) : nullptr, ff_proj, spatial)) {
            error = "SpatialTransformer ff.net.0.proj failed in " + tp;
            return false;
        }
        backend_->geglu(ff_proj, ff_act, spatial, inner_dim, false);
        if (!backend_->linear(ff_act, *ff2_w, ff2_b ? &(*ff2_b) : nullptr, tok_tmp, spatial)) {
            error = "SpatialTransformer ff.net.2 failed in " + tp;
            return false;
        }
        for (size_t i = 0; i < total; ++i) tok[i] += tok_tmp[i];
    }

    // 3. proj_out -> transpose back to NCHW + residual
    auto pout_w = require_unet_tensor(*archive_, p + ".proj_out.weight", error);
    auto pout_b = archive_->find_tensor(p + ".proj_out.bias");
    if (!pout_w) return false;
    const TensorView pout_w2d = as_2d_linear_weight(*pout_w);
    if (!backend_->linear(tok, pout_w2d, pout_b ? &(*pout_b) : nullptr, tok_tmp, spatial)) {
        error = "SpatialTransformer proj_out failed in " + p;
        return false;
    }

    sc_to_nchw(tok_tmp, norm_nchw, channels, spatial);
    for (size_t i = 0; i < total; ++i) x[i] += norm_nchw[i];
    return true;
}

bool UnetDenoiser::run_downsample(const std::string& p,
                                  const float* input,
                                  int channels,
                                  int h,
                                  int w,
                                  std::vector<float>& output,
                                  int& out_h,
                                  int& out_w,
                                  std::string& error) {
    auto dw = require_unet_tensor(*archive_, p + ".op.weight", error);
    auto db = archive_->find_tensor(p + ".op.bias");
    if (!dw) return false;

    out_h = (h + 2 * 1 - 3) / 2 + 1;
    out_w = (w + 2 * 1 - 3) / 2 + 1;
    output.resize(static_cast<size_t>(channels) * out_h * out_w);
    if (!backend_->conv2d_nchw(input, *dw, db ? &(*db) : nullptr, output.data(), channels, h, w, channels, 3, 3, 2, 1, &arena_)) {
        error = "UNet Downsample conv failed in " + p;
        return false;
    }
    return true;
}

bool UnetDenoiser::run_upsample(const std::string& p,
                                const float* input,
                                int channels,
                                int h,
                                int w,
                                std::vector<float>& output,
                                int& out_h,
                                int& out_w,
                                std::string& error) {
    auto uw = require_unet_tensor(*archive_, p + ".conv.weight", error);
    auto ub = archive_->find_tensor(p + ".conv.bias");
    if (!uw) return false;

    out_h = h * 2;
    out_w = w * 2;
    std::vector<float> nearest(static_cast<size_t>(channels) * out_h * out_w);
    backend_->upsample_nearest2x(input, nearest.data(), channels, h, w);
    output.resize(static_cast<size_t>(channels) * out_h * out_w);
    if (!backend_->conv2d_nchw(nearest.data(), *uw, ub ? &(*ub) : nullptr, output.data(), channels, out_h, out_w, channels, 3, 3, 1, 1, &arena_)) {
        error = "UNet Upsample conv failed in " + p;
        return false;
    }
    return true;
}

bool UnetDenoiser::predict(const TensorBuffer& latent,
                           double timestep,
                           const Conditioning& cond,
                           TensorBuffer& out,
                           std::string& error) {
    if (!archive_ || !backend_) {
        error = "UnetDenoiser not initialized";
        return false;
    }
    if (latent.shape().dims.size() != 4 || latent.shape().dims[0] != 1 ||
        latent.shape().dims[1] != cfg_.in_channels) {
        error = "UNet latent must have shape [1, C_in, H, W]";
        return false;
    }
    if (!cond.context.raw_data() || cond.context.shape().dims.size() != 2 ||
        cond.context.shape().dims[1] != cfg_.context_dim) {
        error = "UNet conditioning context must have shape [seq_len, context_dim]";
        return false;
    }

    int h = static_cast<int>(latent.shape().dims[2]);
    int w = static_cast<int>(latent.shape().dims[3]);
    const int seq_ctx = static_cast<int>(cond.context.shape().dims[0]);
    const float* ctx_ptr = cond.context.f32_data();

    arena_.reset(false);

    // 1. Time + SDXL label embeddings
    std::vector<float> emb;
    if (!compute_time_and_label_emb(timestep, h * 8, w * 8, cond, emb, error)) {
        return false;
    }

    // 2. Encoder (input_blocks) with skip stack
    struct SkipEntry {
        std::vector<float> data;
        int channels = 0;
        int h = 0;
        int w = 0;
    };
    std::vector<SkipEntry> skips;
    skips.reserve(static_cast<size_t>(cfg_.num_input_blocks));

    // input_blocks.0.0: initial Conv3x3 (in_channels -> model_channels)
    auto in0_w = require_unet_tensor(*archive_, cfg_.prefix + "input_blocks.0.0.weight", error);
    auto in0_b = archive_->find_tensor(cfg_.prefix + "input_blocks.0.0.bias");
    if (!in0_w) return false;

    int cur_ch = cfg_.model_channels;
    std::vector<float> cur(static_cast<size_t>(cur_ch) * h * w);
    if (!backend_->conv2d_nchw(latent.f32_data(), *in0_w, in0_b ? &(*in0_b) : nullptr, cur.data(),
                               cfg_.in_channels, h, w, cur_ch, 3, 3, 1, 1, &arena_)) {
        error = "UNet input_blocks.0.0 failed";
        return false;
    }
    skips.push_back(SkipEntry{cur, cur_ch, h, w});

    std::vector<float> nxt;
    for (int i = 1; i < cfg_.num_input_blocks; ++i) {
        const std::string bp = cfg_.prefix + "input_blocks." + std::to_string(i);
        if (archive_->find_tensor(bp + ".0.op.weight").has_value()) {
            int nh = 0, nw = 0;
            if (!run_downsample(bp + ".0", cur.data(), cur_ch, h, w, nxt, nh, nw, error)) return false;
            cur.swap(nxt);
            h = nh;
            w = nw;
        } else if (archive_->find_tensor(bp + ".0.in_layers.0.weight").has_value()) {
            int out_ch = cur_ch;
            if (!run_resblock(bp + ".0", cur.data(), cur_ch, emb.data(), h, w, nxt, out_ch, error)) return false;
            cur.swap(nxt);
            cur_ch = out_ch;

            if (archive_->find_tensor(bp + ".1.norm.weight").has_value()) {
                if (!run_spatial_transformer(bp + ".1", cur, cur_ch, h, w, ctx_ptr, seq_ctx, error)) return false;
            }
        } else {
            error = "Unrecognized UNet input block: " + bp;
            return false;
        }
        skips.push_back(SkipEntry{cur, cur_ch, h, w});
    }

    // 3. Middle block (ResBlock -> SpatialTransformer -> ResBlock)
    {
        const std::string mp = cfg_.prefix + "middle_block.";
        int out_ch = cur_ch;
        if (!run_resblock(mp + "0", cur.data(), cur_ch, emb.data(), h, w, nxt, out_ch, error)) return false;
        cur.swap(nxt);
        cur_ch = out_ch;

        if (archive_->find_tensor(mp + "1.norm.weight").has_value()) {
            if (!run_spatial_transformer(mp + "1", cur, cur_ch, h, w, ctx_ptr, seq_ctx, error)) return false;
        }

        if (!run_resblock(mp + "2", cur.data(), cur_ch, emb.data(), h, w, nxt, out_ch, error)) return false;
        cur.swap(nxt);
        cur_ch = out_ch;
    }

    // 4. Decoder (output_blocks) with skip concatenation
    for (int i = 0; i < cfg_.num_output_blocks; ++i) {
        if (skips.empty()) {
            error = "UNet skip stack underflow at output_block " + std::to_string(i);
            return false;
        }
        SkipEntry skip = std::move(skips.back());
        skips.pop_back();
        if (skip.h != h || skip.w != w) {
            error = "UNet skip spatial dimension mismatch at output_block " + std::to_string(i);
            return false;
        }

        // Channel concatenation: [cur_ch + skip.channels, H, W]
        const int cat_ch = cur_ch + skip.channels;
        std::vector<float> cat(static_cast<size_t>(cat_ch) * h * w);
        std::memcpy(cat.data(), cur.data(), cur.size() * sizeof(float));
        std::memcpy(cat.data() + cur.size(), skip.data.data(), skip.data.size() * sizeof(float));
        cur.swap(cat);
        cur_ch = cat_ch;

        const std::string bp = cfg_.prefix + "output_blocks." + std::to_string(i);
        for (int sub = 0; sub < 3; ++sub) {
            const std::string sp = bp + "." + std::to_string(sub);
            if (archive_->find_tensor(sp + ".in_layers.0.weight").has_value()) {
                int out_ch = cur_ch;
                if (!run_resblock(sp, cur.data(), cur_ch, emb.data(), h, w, nxt, out_ch, error)) return false;
                cur.swap(nxt);
                cur_ch = out_ch;
            } else if (archive_->find_tensor(sp + ".norm.weight").has_value()) {
                if (!run_spatial_transformer(sp, cur, cur_ch, h, w, ctx_ptr, seq_ctx, error)) return false;
            } else if (archive_->find_tensor(sp + ".conv.weight").has_value()) {
                int nh = 0, nw = 0;
                if (!run_upsample(sp, cur.data(), cur_ch, h, w, nxt, nh, nw, error)) return false;
                cur.swap(nxt);
                h = nh;
                w = nw;
            }
        }
    }

    // 5. Final GroupNorm + SiLU + out.2 Conv3x3 -> [1, out_channels, H, W]
    {
        ScopedScratch scope(arena_);
        float* gn_w = arena_.allocate<float>(static_cast<size_t>(cur_ch));
        float* gn_b = arena_.allocate<float>(static_cast<size_t>(cur_ch));
        if (!gn_w || !gn_b ||
            !load_unet_1d_f32(*archive_, cfg_.prefix + "out.0.weight", gn_w, static_cast<size_t>(cur_ch), error) ||
            !load_unet_1d_f32(*archive_, cfg_.prefix + "out.0.bias", gn_b, static_cast<size_t>(cur_ch), error)) {
            return false;
        }
        backend_->group_norm(cur.data(), gn_w, gn_b, cur_ch, h, w, choose_group_count(cur_ch), 1e-5f, true);
    }

    auto out2_w = require_unet_tensor(*archive_, cfg_.prefix + "out.2.weight", error);
    auto out2_b = archive_->find_tensor(cfg_.prefix + "out.2.bias");
    if (!out2_w) return false;

    if (out.shape().dims != std::vector<int64_t>({1, cfg_.out_channels, h, w})) {
        out = TensorBuffer(DType::F32, {1, cfg_.out_channels, h, w});
    }
    if (!backend_->conv2d_nchw(cur.data(), *out2_w, out2_b ? &(*out2_b) : nullptr, out.f32_data(),
                               cur_ch, h, w, cfg_.out_channels, 3, 3, 1, 1, &arena_)) {
        error = "UNet out.2 conv failed";
        return false;
    }

    return true;
}

} // namespace haven_diff
