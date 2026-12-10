// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/vae.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace haven_diff {

namespace {

std::optional<TensorView> require_vae_tensor(const WeightArchive& ar, const std::string& name, std::string& error) {
    auto tv = ar.find_tensor(name);
    if (!tv || !tv->valid()) {
        error = "Missing VAE tensor: " + name;
        return std::nullopt;
    }
    return tv;
}

bool load_vae_1d_f32(const WeightArchive& ar, const std::string& name, float* dst, size_t len, std::string& error) {
    auto tv = require_vae_tensor(ar, name, error);
    if (!tv) return false;
    if (static_cast<size_t>(tv->numel()) != len) {
        error = "Unexpected 1D shape for VAE tensor: " + name;
        return false;
    }
    if (!quant::dequantize_tensor(*tv, dst, len)) {
        error = "Failed to dequantize VAE 1D tensor: " + name;
        return false;
    }
    return true;
}

void rgb_f32_nchw_to_rgb8(const float* rgb_nchw, int h, int w, ImageRgb8& out) {
    out.width = w;
    out.height = h;
    const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
    out.pixels.resize(hw * 3u);
    const float* r_plane = rgb_nchw;
    const float* g_plane = rgb_nchw + hw;
    const float* b_plane = rgb_nchw + hw * 2u;

    for (size_t i = 0; i < hw; ++i) {
        out.pixels[i * 3 + 0] = static_cast<uint8_t>(std::clamp(r_plane[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        out.pixels[i * 3 + 1] = static_cast<uint8_t>(std::clamp(g_plane[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        out.pixels[i * 3 + 2] = static_cast<uint8_t>(std::clamp(b_plane[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    }
}

void transpose_c_s_to_s_c(const float* src, float* dst, int C, size_t S) noexcept {
    for (int c = 0; c < C; ++c) {
        const float* srow = src + static_cast<size_t>(c) * S;
        for (size_t s = 0; s < S; ++s) {
            dst[s * static_cast<size_t>(C) + static_cast<size_t>(c)] = srow[s];
        }
    }
}

void transpose_s_c_to_c_s(const float* src, float* dst, int C, size_t S) noexcept {
    for (size_t s = 0; s < S; ++s) {
        const float* srow = src + s * static_cast<size_t>(C);
        for (int c = 0; c < C; ++c) {
            dst[static_cast<size_t>(c) * S + s] = srow[c];
        }
    }
}

} // namespace

// ============================================================================
// TAESD Decoder
// ============================================================================

TaesdDecoder::TaesdDecoder(const WeightArchive& archive,
                           IDiffBackend& backend,
                           std::string prefix)
    : archive_(&archive),
      backend_(&backend),
      prefix_(std::move(prefix)),
      arena_(16u * 1024u * 1024u) {}

std::unique_ptr<TaesdDecoder> TaesdDecoder::create_auto(const WeightArchive& archive,
                                                        IDiffBackend& backend,
                                                        std::string& error) {
    const char* prefixes[] = {"", "decoder.", "taesd_decoder."};
    for (const char* p : prefixes) {
        if (archive.find_tensor(std::string(p) + "1.weight").has_value() &&
            archive.find_tensor(std::string(p) + "3.conv.0.weight").has_value() &&
            archive.find_tensor(std::string(p) + "19.weight").has_value()) {
            return std::make_unique<TaesdDecoder>(archive, backend, p);
        }
    }
    error = "No TAESD decoder tensors found in archive";
    return nullptr;
}

bool TaesdDecoder::run_taesd_block(const std::string& block_prefix,
                                   const float* input,
                                   float* output,
                                   int channels,
                                   int h,
                                   int w,
                                   std::string& error) {
    const size_t n = static_cast<size_t>(channels) * static_cast<size_t>(h) * static_cast<size_t>(w);
    auto w0 = require_vae_tensor(*archive_, block_prefix + ".conv.0.weight", error);
    auto b0 = archive_->find_tensor(block_prefix + ".conv.0.bias");
    auto w2 = require_vae_tensor(*archive_, block_prefix + ".conv.2.weight", error);
    auto b2 = archive_->find_tensor(block_prefix + ".conv.2.bias");
    auto w4 = require_vae_tensor(*archive_, block_prefix + ".conv.4.weight", error);
    auto b4 = archive_->find_tensor(block_prefix + ".conv.4.bias");
    if (!w0 || !w2 || !w4) return false;

    ScopedScratch scope(arena_);
    float* tmp = arena_.allocate<float>(n);
    if (!tmp) {
        error = "TAESD ScratchArena allocation failed";
        return false;
    }

    if (!backend_->conv2d_nchw(input, *w0, b0 ? &(*b0) : nullptr, tmp, channels, h, w, channels, 3, 3, 1, 1, &arena_)) {
        error = "TAESD conv.0 failed in " + block_prefix;
        return false;
    }
    backend_->relu_inplace(tmp, n);

    if (!backend_->conv2d_nchw(tmp, *w2, b2 ? &(*b2) : nullptr, output, channels, h, w, channels, 3, 3, 1, 1, &arena_)) {
        error = "TAESD conv.2 failed in " + block_prefix;
        return false;
    }
    backend_->relu_inplace(output, n);

    if (!backend_->conv2d_nchw(output, *w4, b4 ? &(*b4) : nullptr, tmp, channels, h, w, channels, 3, 3, 1, 1, &arena_)) {
        error = "TAESD conv.4 failed in " + block_prefix;
        return false;
    }

    for (size_t i = 0; i < n; ++i) {
        const float v = input[i] + tmp[i];
        output[i] = v > 0.0f ? v : 0.0f;
    }
    return true;
}

bool TaesdDecoder::decode_to_f32(const TensorBuffer& latent,
                                 TensorBuffer& out_rgb_nchw,
                                 std::string& error) {
    if (!archive_ || !backend_) {
        error = "TaesdDecoder not initialized";
        return false;
    }
    if (latent.shape().dims.size() != 4 || latent.shape().dims[0] != 1 || latent.shape().dims[1] != 4) {
        error = "TaesdDecoder expects latent shape [1, 4, H, W]";
        return false;
    }

    int h = static_cast<int>(latent.shape().dims[2]);
    int w = static_cast<int>(latent.shape().dims[3]);

    auto w1 = require_vae_tensor(*archive_, prefix_ + "1.weight", error);
    auto b1 = archive_->find_tensor(prefix_ + "1.bias");
    if (!w1 || w1->shape.dims.size() != 4) {
        error = "Invalid TAESD 1.weight tensor";
        return false;
    }
    const int ch = static_cast<int>(w1->shape.dims[0]); // standard TAESD = 64

    arena_.reset(false);
    const size_t lat_n = 4u * static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> clamped(lat_n);
    const float* lat = latent.f32_data();
    for (size_t i = 0; i < lat_n; ++i) {
        clamped[i] = 3.0f * std::tanh(lat[i] / 3.0f);
    }

    std::vector<float> buf_a(static_cast<size_t>(ch) * h * w);
    std::vector<float> buf_b(static_cast<size_t>(ch) * h * w);

    // Layer 1 + ReLU
    if (!backend_->conv2d_nchw(clamped.data(), *w1, b1 ? &(*b1) : nullptr, buf_a.data(), 4, h, w, ch, 3, 3, 1, 1, &arena_)) {
        error = "TAESD layer 1 conv failed";
        return false;
    }
    backend_->relu_inplace(buf_a.data(), buf_a.size());

    auto run_blocks = [&](std::initializer_list<int> ids) -> bool {
        for (int id : ids) {
            if (!run_taesd_block(prefix_ + std::to_string(id), buf_a.data(), buf_b.data(), ch, h, w, error)) {
                return false;
            }
            buf_a.swap(buf_b);
        }
        return true;
    };

    auto run_upsample = [&](int conv_id) -> bool {
        const int nh = h * 2;
        const int nw = w * 2;
        std::vector<float> up(static_cast<size_t>(ch) * nh * nw);
        backend_->upsample_nearest2x(buf_a.data(), up.data(), ch, h, w);

        auto uw = require_vae_tensor(*archive_, prefix_ + std::to_string(conv_id) + ".weight", error);
        auto ub = archive_->find_tensor(prefix_ + std::to_string(conv_id) + ".bias");
        if (!uw) return false;

        buf_a.resize(static_cast<size_t>(ch) * nh * nw);
        buf_b.resize(static_cast<size_t>(ch) * nh * nw);
        if (!backend_->conv2d_nchw(up.data(), *uw, ub ? &(*ub) : nullptr, buf_a.data(), ch, nh, nw, ch, 3, 3, 1, 1, &arena_)) {
            error = "TAESD upsample conv " + std::to_string(conv_id) + " failed";
            return false;
        }
        h = nh;
        w = nw;
        return true;
    };

    if (!run_blocks({3, 4, 5})) return false;
    if (!run_upsample(7)) return false;
    if (!run_blocks({8, 9, 10})) return false;
    if (!run_upsample(12)) return false;
    if (!run_blocks({13, 14, 15})) return false;
    if (!run_upsample(17)) return false;
    if (!run_blocks({18})) return false;

    auto w19 = require_vae_tensor(*archive_, prefix_ + "19.weight", error);
    auto b19 = archive_->find_tensor(prefix_ + "19.bias");
    if (!w19) return false;

    out_rgb_nchw = TensorBuffer(DType::F32, {1, 3, h, w});
    if (!backend_->conv2d_nchw(buf_a.data(), *w19, b19 ? &(*b19) : nullptr, out_rgb_nchw.f32_data(), ch, h, w, 3, 3, 3, 1, 1, &arena_)) {
        error = "TAESD final layer 19 conv failed";
        return false;
    }

    float* out_p = out_rgb_nchw.f32_data();
    const size_t total = static_cast<size_t>(out_rgb_nchw.shape().numel());
    for (size_t i = 0; i < total; ++i) {
        out_p[i] = std::clamp(out_p[i], 0.0f, 1.0f);
    }
    return true;
}

bool TaesdDecoder::decode(const TensorBuffer& latent, ImageRgb8& out_image, std::string& error) {
    TensorBuffer rgb;
    if (!decode_to_f32(latent, rgb, error)) return false;
    rgb_f32_nchw_to_rgb8(rgb.f32_data(),
                         static_cast<int>(rgb.shape().dims[2]),
                         static_cast<int>(rgb.shape().dims[3]),
                         out_image);
    return true;
}

// ============================================================================
// Tiled AutoencoderKL Decoder (SDXL / SD1.5)
// ============================================================================

AutoencoderKlDecoder::AutoencoderKlDecoder(const WeightArchive& archive,
                                           IDiffBackend& backend,
                                           std::string prefix,
                                           VaeDecodeOptions options)
    : archive_(&archive),
      backend_(&backend),
      prefix_(std::move(prefix)),
      opts_(options),
      arena_(32u * 1024u * 1024u) {}

std::unique_ptr<AutoencoderKlDecoder> AutoencoderKlDecoder::create_auto(const WeightArchive& archive,
                                                                        IDiffBackend& backend,
                                                                        std::string& error,
                                                                        VaeDecodeOptions options) {
    const char* prefixes[] = {"", "first_stage_model."};
    for (const char* p : prefixes) {
        if (archive.find_tensor(std::string(p) + "decoder.conv_in.weight").has_value() &&
            archive.find_tensor(std::string(p) + "decoder.conv_out.weight").has_value()) {
            // Auto-adjust default scale_factor if SD1.5 merged checkpoint detected
            if (detect_model_family(archive) == ModelFamily::Sd15 &&
                std::fabs(options.scale_factor - 0.13025f) < 1e-6f) {
                options.scale_factor = 0.18215f;
            }
            return std::make_unique<AutoencoderKlDecoder>(archive, backend, p, options);
        }
    }
    error = "No AutoencoderKL decoder.conv_in.weight found in archive";
    return nullptr;
}

bool AutoencoderKlDecoder::run_resnet_block(const std::string& block_prefix,
                                            const float* input,
                                            float* output,
                                            int& in_out_channels,
                                            int h,
                                            int w,
                                            std::string& error) {
    auto conv1_w = require_vae_tensor(*archive_, block_prefix + ".conv1.weight", error);
    auto conv1_b = archive_->find_tensor(block_prefix + ".conv1.bias");
    auto conv2_w = require_vae_tensor(*archive_, block_prefix + ".conv2.weight", error);
    auto conv2_b = archive_->find_tensor(block_prefix + ".conv2.bias");
    if (!conv1_w || !conv2_w || conv1_w->shape.dims.size() != 4) {
        if (error.empty()) error = "Invalid ResNetBlock conv weights in " + block_prefix;
        return false;
    }

    const int in_ch = static_cast<int>(conv1_w->shape.dims[1]);
    const int out_ch = static_cast<int>(conv1_w->shape.dims[0]);
    if (in_ch != in_out_channels) {
        error = "Channel mismatch entering ResNetBlock " + block_prefix;
        return false;
    }

    const size_t in_n = static_cast<size_t>(in_ch) * h * w;
    const size_t out_n = static_cast<size_t>(out_ch) * h * w;

    ScopedScratch scope(arena_);
    float* h1 = arena_.allocate<float>(in_n);
    float* h2 = arena_.allocate<float>(out_n);
    float* gn_w = arena_.allocate<float>(static_cast<size_t>(std::max(in_ch, out_ch)));
    float* gn_b = arena_.allocate<float>(static_cast<size_t>(std::max(in_ch, out_ch)));
    if (!h1 || !h2 || !gn_w || !gn_b) {
        error = "ScratchArena allocation failed in ResNetBlock";
        return false;
    }

    // GroupNorm1 + SiLU -> Conv1
    if (!load_vae_1d_f32(*archive_, block_prefix + ".norm1.weight", gn_w, static_cast<size_t>(in_ch), error) ||
        !load_vae_1d_f32(*archive_, block_prefix + ".norm1.bias", gn_b, static_cast<size_t>(in_ch), error)) {
        return false;
    }
    std::memcpy(h1, input, in_n * sizeof(float));
    const int g1 = (in_ch % 32 == 0) ? 32 : std::max(1, in_ch);
    backend_->group_norm(h1, gn_w, gn_b, in_ch, h, w, g1, 1e-6f, true);

    if (!backend_->conv2d_nchw(h1, *conv1_w, conv1_b ? &(*conv1_b) : nullptr, h2, in_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) {
        error = "ResNetBlock conv1 failed in " + block_prefix;
        return false;
    }

    // GroupNorm2 + SiLU -> Conv2
    if (!load_vae_1d_f32(*archive_, block_prefix + ".norm2.weight", gn_w, static_cast<size_t>(out_ch), error) ||
        !load_vae_1d_f32(*archive_, block_prefix + ".norm2.bias", gn_b, static_cast<size_t>(out_ch), error)) {
        return false;
    }
    const int g2 = (out_ch % 32 == 0) ? 32 : std::max(1, out_ch);
    backend_->group_norm(h2, gn_w, gn_b, out_ch, h, w, g2, 1e-6f, true);

    if (!backend_->conv2d_nchw(h2, *conv2_w, conv2_b ? &(*conv2_b) : nullptr, output, out_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) {
        error = "ResNetBlock conv2 failed in " + block_prefix;
        return false;
    }

    // Residual skip (identity or 1x1 nin_shortcut)
    if (in_ch != out_ch) {
        auto sc_w = require_vae_tensor(*archive_, block_prefix + ".nin_shortcut.weight", error);
        auto sc_b = archive_->find_tensor(block_prefix + ".nin_shortcut.bias");
        if (!sc_w) return false;
        if (!backend_->conv2d_nchw(input, *sc_w, sc_b ? &(*sc_b) : nullptr, h2, in_ch, h, w, out_ch, 1, 1, 1, 0, &arena_)) {
            error = "ResNetBlock nin_shortcut failed in " + block_prefix;
            return false;
        }
        for (size_t i = 0; i < out_n; ++i) output[i] += h2[i];
    } else {
        for (size_t i = 0; i < out_n; ++i) output[i] += input[i];
    }

    in_out_channels = out_ch;
    return true;
}

bool AutoencoderKlDecoder::run_mid_attention(const std::string& attn_prefix,
                                             const float* input,
                                             float* output,
                                             int channels,
                                             int h,
                                             int w,
                                             std::string& error) {
    const size_t spatial = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t total = static_cast<size_t>(channels) * spatial;

    ScopedScratch scope(arena_);
    float* norm = arena_.allocate<float>(total);
    float* q_cs = arena_.allocate<float>(total);
    float* k_cs = arena_.allocate<float>(total);
    float* v_cs = arena_.allocate<float>(total);
    float* q_sc = arena_.allocate<float>(total);
    float* k_sc = arena_.allocate<float>(total);
    float* v_sc = arena_.allocate<float>(total);
    float* o_sc = arena_.allocate<float>(total);
    float* o_cs = arena_.allocate<float>(total);
    float* gn_w = arena_.allocate<float>(static_cast<size_t>(channels));
    float* gn_b = arena_.allocate<float>(static_cast<size_t>(channels));
    if (!norm || !q_cs || !k_cs || !v_cs || !q_sc || !k_sc || !v_sc || !o_sc || !o_cs || !gn_w || !gn_b) {
        error = "ScratchArena allocation failed in VAE mid attention";
        return false;
    }

    if (!load_vae_1d_f32(*archive_, attn_prefix + ".norm.weight", gn_w, static_cast<size_t>(channels), error) ||
        !load_vae_1d_f32(*archive_, attn_prefix + ".norm.bias", gn_b, static_cast<size_t>(channels), error)) {
        return false;
    }
    std::memcpy(norm, input, total * sizeof(float));
    const int groups = (channels % 32 == 0) ? 32 : std::max(1, channels);
    backend_->group_norm(norm, gn_w, gn_b, channels, h, w, groups, 1e-6f, false);

    auto qw = require_vae_tensor(*archive_, attn_prefix + ".q.weight", error);
    auto qb = archive_->find_tensor(attn_prefix + ".q.bias");
    auto kw = require_vae_tensor(*archive_, attn_prefix + ".k.weight", error);
    auto kb = archive_->find_tensor(attn_prefix + ".k.bias");
    auto vw = require_vae_tensor(*archive_, attn_prefix + ".v.weight", error);
    auto vb = archive_->find_tensor(attn_prefix + ".v.bias");
    auto pw = require_vae_tensor(*archive_, attn_prefix + ".proj_out.weight", error);
    auto pb = archive_->find_tensor(attn_prefix + ".proj_out.bias");
    if (!qw || !kw || !vw || !pw) return false;

    if (!backend_->conv2d_nchw(norm, *qw, qb ? &(*qb) : nullptr, q_cs, channels, h, w, channels, 1, 1, 1, 0, &arena_) ||
        !backend_->conv2d_nchw(norm, *kw, kb ? &(*kb) : nullptr, k_cs, channels, h, w, channels, 1, 1, 1, 0, &arena_) ||
        !backend_->conv2d_nchw(norm, *vw, vb ? &(*vb) : nullptr, v_cs, channels, h, w, channels, 1, 1, 1, 0, &arena_)) {
        error = "VAE mid attention QKV projection failed";
        return false;
    }

    transpose_c_s_to_s_c(q_cs, q_sc, channels, spatial);
    transpose_c_s_to_s_c(k_cs, k_sc, channels, spatial);
    transpose_c_s_to_s_c(v_cs, v_sc, channels, spatial);

    backend_->flash_attention(q_sc, k_sc, v_sc, o_sc, 1, 1, static_cast<int>(spatial), static_cast<int>(spatial), channels, 0.0f, false, nullptr);

    transpose_s_c_to_c_s(o_sc, o_cs, channels, spatial);
    if (!backend_->conv2d_nchw(o_cs, *pw, pb ? &(*pb) : nullptr, output, channels, h, w, channels, 1, 1, 1, 0, &arena_)) {
        error = "VAE mid attention proj_out failed";
        return false;
    }

    for (size_t i = 0; i < total; ++i) output[i] += input[i];
    return true;
}

bool AutoencoderKlDecoder::decode_tile_f32(const float* lat_tile,
                                           int lat_c,
                                           int th,
                                           int tw,
                                           float* rgb_tile_out,
                                           std::string& error) {
    const size_t lat_n = static_cast<size_t>(lat_c) * static_cast<size_t>(th) * static_cast<size_t>(tw);
    std::vector<float> lat_scaled(lat_n);
    const float inv_sf = (opts_.scale_factor > 1e-8f) ? (1.0f / opts_.scale_factor) : 1.0f;
    for (size_t i = 0; i < lat_n; ++i) lat_scaled[i] = lat_tile[i] * inv_sf + opts_.shift_factor;

    // Optional post_quant_conv (1x1, lat_c -> lat_c)
    std::vector<float> cur = std::move(lat_scaled);
    auto pq_w = archive_->find_tensor(prefix_ + "post_quant_conv.weight");
    if (pq_w && pq_w->valid()) {
        auto pq_b = archive_->find_tensor(prefix_ + "post_quant_conv.bias");
        std::vector<float> post(lat_n);
        if (!backend_->conv2d_nchw(cur.data(), *pq_w, pq_b ? &(*pq_b) : nullptr, post.data(), lat_c, th, tw, lat_c, 1, 1, 1, 0, &arena_)) {
            error = "VAE post_quant_conv failed";
            return false;
        }
        cur.swap(post);
    }

    // decoder.conv_in (lat_c -> mid_ch, 3x3)
    auto cin_w = require_vae_tensor(*archive_, prefix_ + "decoder.conv_in.weight", error);
    auto cin_b = archive_->find_tensor(prefix_ + "decoder.conv_in.bias");
    if (!cin_w || cin_w->shape.dims.size() != 4) {
        if (error.empty()) error = "Invalid decoder.conv_in.weight";
        return false;
    }
    int cur_ch = static_cast<int>(cin_w->shape.dims[0]);
    int h = th;
    int w = tw;

    std::vector<float> nxt(static_cast<size_t>(cur_ch) * h * w);
    if (!backend_->conv2d_nchw(cur.data(), *cin_w, cin_b ? &(*cin_b) : nullptr, nxt.data(), lat_c, h, w, cur_ch, 3, 3, 1, 1, &arena_)) {
        error = "VAE decoder.conv_in failed";
        return false;
    }
    cur.swap(nxt);

    // Mid blocks: block_1 -> attn_1 -> block_2
    nxt.resize(static_cast<size_t>(cur_ch) * h * w);
    if (!run_resnet_block(prefix_ + "decoder.mid.block_1", cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
    cur.swap(nxt);

    if (archive_->find_tensor(prefix_ + "decoder.mid.attn_1.q.weight").has_value()) {
        nxt.resize(static_cast<size_t>(cur_ch) * h * w);
        if (!run_mid_attention(prefix_ + "decoder.mid.attn_1", cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
        cur.swap(nxt);
    }

    nxt.resize(static_cast<size_t>(cur_ch) * h * w);
    if (!run_resnet_block(prefix_ + "decoder.mid.block_2", cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
    cur.swap(nxt);

    // Discover number of up levels (standard AutoencoderKL has 4 levels: 3 -> 2 -> 1 -> 0)
    int num_levels = 0;
    while (archive_->find_tensor(prefix_ + "decoder.up." + std::to_string(num_levels) + ".block.0.conv1.weight").has_value()) {
        ++num_levels;
    }
    if (num_levels == 0) {
        error = "VAE archive has zero decoder.up levels";
        return false;
    }

    for (int lvl = num_levels - 1; lvl >= 0; --lvl) {
        const std::string lvl_prefix = prefix_ + "decoder.up." + std::to_string(lvl);
        int b = 0;
        while (true) {
            const std::string bp = lvl_prefix + ".block." + std::to_string(b);
            auto cw = archive_->find_tensor(bp + ".conv1.weight");
            if (!cw || !cw->valid()) break;
            const int out_ch = static_cast<int>(cw->shape.dims[0]);
            nxt.resize(static_cast<size_t>(out_ch) * h * w);
            if (!run_resnet_block(bp, cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
            cur.swap(nxt);
            ++b;
        }

        auto up_w = archive_->find_tensor(lvl_prefix + ".upsample.conv.weight");
        if (up_w && up_w->valid()) {
            auto up_b = archive_->find_tensor(lvl_prefix + ".upsample.conv.bias");
            const int nh = h * 2;
            const int nw = w * 2;
            std::vector<float> up_nearest(static_cast<size_t>(cur_ch) * nh * nw);
            backend_->upsample_nearest2x(cur.data(), up_nearest.data(), cur_ch, h, w);
            nxt.resize(static_cast<size_t>(cur_ch) * nh * nw);
            if (!backend_->conv2d_nchw(up_nearest.data(), *up_w, up_b ? &(*up_b) : nullptr, nxt.data(), cur_ch, nh, nw, cur_ch, 3, 3, 1, 1, &arena_)) {
                error = "VAE upsample conv failed at level " + std::to_string(lvl);
                return false;
            }
            cur.swap(nxt);
            h = nh;
            w = nw;
        }
    }

    // Final GroupNorm + SiLU + conv_out (cur_ch -> 3)
    {
        ScopedScratch scope(arena_);
        float* gn_w = arena_.allocate<float>(static_cast<size_t>(cur_ch));
        float* gn_b = arena_.allocate<float>(static_cast<size_t>(cur_ch));
        if (!gn_w || !gn_b ||
            !load_vae_1d_f32(*archive_, prefix_ + "decoder.norm_out.weight", gn_w, static_cast<size_t>(cur_ch), error) ||
            !load_vae_1d_f32(*archive_, prefix_ + "decoder.norm_out.bias", gn_b, static_cast<size_t>(cur_ch), error)) {
            return false;
        }
        const int groups = (cur_ch % 32 == 0) ? 32 : std::max(1, cur_ch);
        backend_->group_norm(cur.data(), gn_w, gn_b, cur_ch, h, w, groups, 1e-6f, true);
    }

    auto cout_w = require_vae_tensor(*archive_, prefix_ + "decoder.conv_out.weight", error);
    auto cout_b = archive_->find_tensor(prefix_ + "decoder.conv_out.bias");
    if (!cout_w) return false;
    if (!backend_->conv2d_nchw(cur.data(), *cout_w, cout_b ? &(*cout_b) : nullptr, rgb_tile_out, cur_ch, h, w, 3, 3, 3, 1, 1, &arena_)) {
        error = "VAE decoder.conv_out failed";
        return false;
    }

    const size_t rgb_n = 3u * static_cast<size_t>(h) * static_cast<size_t>(w);
    for (size_t i = 0; i < rgb_n; ++i) {
        rgb_tile_out[i] = std::clamp((rgb_tile_out[i] + 1.0f) * 0.5f, 0.0f, 1.0f);
    }
    return true;
}

bool AutoencoderKlDecoder::decode_to_f32(const TensorBuffer& latent,
                                         TensorBuffer& out_rgb_nchw,
                                         std::string& error) {
    if (!archive_ || !backend_) {
        error = "AutoencoderKlDecoder not initialized";
        return false;
    }
    if (latent.shape().dims.size() != 4 || latent.shape().dims[0] != 1 || latent.shape().dims[1] <= 0) {
        error = "AutoencoderKlDecoder expects latent shape [1, C, H, W]";
        return false;
    }

    const int lat_c = static_cast<int>(latent.shape().dims[1]);
    const int lh = static_cast<int>(latent.shape().dims[2]);
    const int lw = static_cast<int>(latent.shape().dims[3]);

    // Determine exact spatial upsampling factor from number of upsample convs (standard = 2^3 = 8x)
    int up_count = 0;
    for (int lvl = 0; lvl < 8; ++lvl) {
        if (archive_->find_tensor(prefix_ + "decoder.up." + std::to_string(lvl) + ".upsample.conv.weight").has_value()) {
            ++up_count;
        }
    }
    const int scale = 1 << up_count;
    const int out_h = lh * scale;
    const int out_w = lw * scale;

    out_rgb_nchw = TensorBuffer(DType::F32, {1, 3, out_h, out_w});
    arena_.reset(false);

    // Untiled fast path when tiling disabled or entire latent fits within one tile
    if (opts_.tile_size <= 0 || (lh <= opts_.tile_size && lw <= opts_.tile_size)) {
        return decode_tile_f32(latent.f32_data(), lat_c, lh, lw, out_rgb_nchw.f32_data(), error);
    }

    // Feathered tiled decoding: keeps peak CPU RAM bounded for 1024x1024+ outputs
    const int tile_sz = std::max(8, opts_.tile_size);
    const int overlap = std::clamp(opts_.tile_overlap, 0, tile_sz / 2 - 1);
    const int stride = std::max(1, tile_sz - overlap);

    const size_t out_hw = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
    std::vector<float> accum(3u * out_hw, 0.0f);
    std::vector<float> weight_map(out_hw, 0.0f);

    const float* lat_src = latent.f32_data();
    const size_t lat_hw = static_cast<size_t>(lh) * static_cast<size_t>(lw);

    auto make_starts = [](int total, int tsz, int st) {
        std::vector<int> starts;
        for (int s = 0; s < total; s += st) {
            if (s + tsz >= total) {
                starts.push_back(std::max(0, total - tsz));
                break;
            }
            starts.push_back(s);
        }
        return starts;
    };

    const auto ys = make_starts(lh, tile_sz, stride);
    const auto xs = make_starts(lw, tile_sz, stride);

    for (size_t yi = 0; yi < ys.size(); ++yi) {
        const int y0 = ys[yi];
        const int th = std::min(tile_sz, lh - y0);
        for (size_t xi = 0; xi < xs.size(); ++xi) {
            const int x0 = xs[xi];
            const int tw = std::min(tile_sz, lw - x0);

            std::vector<float> lat_tile(static_cast<size_t>(lat_c) * static_cast<size_t>(th) * static_cast<size_t>(tw));
            for (int c = 0; c < lat_c; ++c) {
                for (int r = 0; r < th; ++r) {
                    std::memcpy(
                        lat_tile.data() + (static_cast<size_t>(c) * th + r) * tw,
                        lat_src + static_cast<size_t>(c) * lat_hw + static_cast<size_t>(y0 + r) * lw + x0,
                        static_cast<size_t>(tw) * sizeof(float));
                }
            }

            const int oth = th * scale;
            const int otw = tw * scale;
            std::vector<float> rgb_tile(3u * static_cast<size_t>(oth) * static_cast<size_t>(otw));
            if (!decode_tile_f32(lat_tile.data(), lat_c, th, tw, rgb_tile.data(), error)) {
                return false;
            }

            const int feather_px = overlap * scale;
            const bool blend_top = (yi > 0) && feather_px > 0;
            const bool blend_bot = (yi + 1 < ys.size()) && feather_px > 0;
            const bool blend_left = (xi > 0) && feather_px > 0;
            const bool blend_right = (xi + 1 < xs.size()) && feather_px > 0;

            const int oy0 = y0 * scale;
            const int ox0 = x0 * scale;
            const size_t tile_hw = static_cast<size_t>(oth) * static_cast<size_t>(otw);

            for (int r = 0; r < oth; ++r) {
                float wy = 1.0f;
                if (blend_top && r < feather_px) wy = std::min(wy, static_cast<float>(r + 1) / static_cast<float>(feather_px + 1));
                if (blend_bot && r >= oth - feather_px) wy = std::min(wy, static_cast<float>(oth - r) / static_cast<float>(feather_px + 1));

                for (int c = 0; c < otw; ++c) {
                    float wx = 1.0f;
                    if (blend_left && c < feather_px) wx = std::min(wx, static_cast<float>(c + 1) / static_cast<float>(feather_px + 1));
                    if (blend_right && c >= otw - feather_px) wx = std::min(wx, static_cast<float>(otw - c) / static_cast<float>(feather_px + 1));

                    const float wgt = wy * wx;
                    const size_t dst_idx = static_cast<size_t>(oy0 + r) * out_w + (ox0 + c);
                    const size_t src_idx = static_cast<size_t>(r) * otw + c;
                    weight_map[dst_idx] += wgt;
                    accum[0 * out_hw + dst_idx] += wgt * rgb_tile[0 * tile_hw + src_idx];
                    accum[1 * out_hw + dst_idx] += wgt * rgb_tile[1 * tile_hw + src_idx];
                    accum[2 * out_hw + dst_idx] += wgt * rgb_tile[2 * tile_hw + src_idx];
                }
            }
        }
    }

    float* out_p = out_rgb_nchw.f32_data();
    for (size_t i = 0; i < out_hw; ++i) {
        const float inv = weight_map[i] > 1e-8f ? (1.0f / weight_map[i]) : 0.0f;
        out_p[0 * out_hw + i] = std::clamp(accum[0 * out_hw + i] * inv, 0.0f, 1.0f);
        out_p[1 * out_hw + i] = std::clamp(accum[1 * out_hw + i] * inv, 0.0f, 1.0f);
        out_p[2 * out_hw + i] = std::clamp(accum[2 * out_hw + i] * inv, 0.0f, 1.0f);
    }
    return true;
}

bool AutoencoderKlDecoder::decode(const TensorBuffer& latent, ImageRgb8& out_image, std::string& error) {
    TensorBuffer rgb;
    if (!decode_to_f32(latent, rgb, error)) return false;
    rgb_f32_nchw_to_rgb8(rgb.f32_data(),
                         static_cast<int>(rgb.shape().dims[2]),
                         static_cast<int>(rgb.shape().dims[3]),
                         out_image);
    return true;
}

// ============================================================================
// AutoencoderKL Encoder (SDXL / SD1.5 for img2img & inpainting)
// ============================================================================

AutoencoderKlEncoder::AutoencoderKlEncoder(const WeightArchive& archive,
                                           IDiffBackend& backend,
                                           std::string prefix,
                                           float scale_factor,
                                           float shift_factor)
    : archive_(&archive),
      backend_(&backend),
      prefix_(std::move(prefix)),
      scale_factor_(scale_factor),
      shift_factor_(shift_factor),
      arena_(32u * 1024u * 1024u) {}

std::unique_ptr<AutoencoderKlEncoder> AutoencoderKlEncoder::create_auto(const WeightArchive& archive,
                                                                        IDiffBackend& backend,
                                                                        std::string& error,
                                                                        float scale_factor,
                                                                        float shift_factor) {
    const char* prefixes[] = {"", "first_stage_model."};
    for (const char* p : prefixes) {
        if (archive.find_tensor(std::string(p) + "encoder.conv_in.weight").has_value() &&
            archive.find_tensor(std::string(p) + "encoder.conv_out.weight").has_value()) {
            if (detect_model_family(archive) == ModelFamily::Sd15 &&
                std::fabs(scale_factor - 0.13025f) < 1e-6f) {
                scale_factor = 0.18215f;
            }
            return std::make_unique<AutoencoderKlEncoder>(archive, backend, p, scale_factor, shift_factor);
        }
    }
    error = "No AutoencoderKL encoder.conv_in.weight found in archive";
    return nullptr;
}

bool AutoencoderKlEncoder::run_resnet_block(const std::string& block_prefix,
                                            const float* input,
                                            float* output,
                                            int& in_out_channels,
                                            int h,
                                            int w,
                                            std::string& error) {
    auto conv1_w = require_vae_tensor(*archive_, block_prefix + ".conv1.weight", error);
    auto conv1_b = archive_->find_tensor(block_prefix + ".conv1.bias");
    auto conv2_w = require_vae_tensor(*archive_, block_prefix + ".conv2.weight", error);
    auto conv2_b = archive_->find_tensor(block_prefix + ".conv2.bias");
    if (!conv1_w || !conv2_w || conv1_w->shape.dims.size() != 4) return false;

    const int in_ch = static_cast<int>(conv1_w->shape.dims[1]);
    const int out_ch = static_cast<int>(conv1_w->shape.dims[0]);
    if (in_ch != in_out_channels) {
        error = "Channel mismatch entering encoder ResNetBlock " + block_prefix;
        return false;
    }

    const size_t in_n = static_cast<size_t>(in_ch) * h * w;
    const size_t out_n = static_cast<size_t>(out_ch) * h * w;

    ScopedScratch scope(arena_);
    float* h1 = arena_.allocate<float>(in_n);
    float* h2 = arena_.allocate<float>(out_n);
    float* gn_w = arena_.allocate<float>(static_cast<size_t>(std::max(in_ch, out_ch)));
    float* gn_b = arena_.allocate<float>(static_cast<size_t>(std::max(in_ch, out_ch)));
    if (!h1 || !h2 || !gn_w || !gn_b) return false;

    if (!load_vae_1d_f32(*archive_, block_prefix + ".norm1.weight", gn_w, static_cast<size_t>(in_ch), error) ||
        !load_vae_1d_f32(*archive_, block_prefix + ".norm1.bias", gn_b, static_cast<size_t>(in_ch), error)) {
        return false;
    }
    std::memcpy(h1, input, in_n * sizeof(float));
    backend_->group_norm(h1, gn_w, gn_b, in_ch, h, w, (in_ch % 32 == 0) ? 32 : std::max(1, in_ch), 1e-6f, true);
    if (!backend_->conv2d_nchw(h1, *conv1_w, conv1_b ? &(*conv1_b) : nullptr, h2, in_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) {
        return false;
    }

    if (!load_vae_1d_f32(*archive_, block_prefix + ".norm2.weight", gn_w, static_cast<size_t>(out_ch), error) ||
        !load_vae_1d_f32(*archive_, block_prefix + ".norm2.bias", gn_b, static_cast<size_t>(out_ch), error)) {
        return false;
    }
    backend_->group_norm(h2, gn_w, gn_b, out_ch, h, w, (out_ch % 32 == 0) ? 32 : std::max(1, out_ch), 1e-6f, true);
    if (!backend_->conv2d_nchw(h2, *conv2_w, conv2_b ? &(*conv2_b) : nullptr, output, out_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) {
        return false;
    }

    if (in_ch != out_ch) {
        auto sc_w = require_vae_tensor(*archive_, block_prefix + ".nin_shortcut.weight", error);
        auto sc_b = archive_->find_tensor(block_prefix + ".nin_shortcut.bias");
        if (!sc_w) return false;
        if (!backend_->conv2d_nchw(input, *sc_w, sc_b ? &(*sc_b) : nullptr, h2, in_ch, h, w, out_ch, 1, 1, 1, 0, &arena_)) {
            return false;
        }
        for (size_t i = 0; i < out_n; ++i) output[i] += h2[i];
    } else {
        for (size_t i = 0; i < out_n; ++i) output[i] += input[i];
    }
    in_out_channels = out_ch;
    return true;
}

bool AutoencoderKlEncoder::run_mid_attention(const std::string& attn_prefix,
                                             const float* input,
                                             float* output,
                                             int channels,
                                             int h,
                                             int w,
                                             std::string& error) {
    const size_t spatial = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t total = static_cast<size_t>(channels) * spatial;

    ScopedScratch scope(arena_);
    float* norm = arena_.allocate<float>(total);
    float* q_cs = arena_.allocate<float>(total);
    float* k_cs = arena_.allocate<float>(total);
    float* v_cs = arena_.allocate<float>(total);
    float* q_sc = arena_.allocate<float>(total);
    float* k_sc = arena_.allocate<float>(total);
    float* v_sc = arena_.allocate<float>(total);
    float* o_sc = arena_.allocate<float>(total);
    float* o_cs = arena_.allocate<float>(total);
    float* gn_w = arena_.allocate<float>(static_cast<size_t>(channels));
    float* gn_b = arena_.allocate<float>(static_cast<size_t>(channels));
    if (!norm || !q_cs || !k_cs || !v_cs || !q_sc || !k_sc || !v_sc || !o_sc || !o_cs || !gn_w || !gn_b) {
        return false;
    }

    if (!load_vae_1d_f32(*archive_, attn_prefix + ".norm.weight", gn_w, static_cast<size_t>(channels), error) ||
        !load_vae_1d_f32(*archive_, attn_prefix + ".norm.bias", gn_b, static_cast<size_t>(channels), error)) {
        return false;
    }
    std::memcpy(norm, input, total * sizeof(float));
    backend_->group_norm(norm, gn_w, gn_b, channels, h, w, (channels % 32 == 0) ? 32 : std::max(1, channels), 1e-6f, false);

    auto qw = require_vae_tensor(*archive_, attn_prefix + ".q.weight", error);
    auto qb = archive_->find_tensor(attn_prefix + ".q.bias");
    auto kw = require_vae_tensor(*archive_, attn_prefix + ".k.weight", error);
    auto kb = archive_->find_tensor(attn_prefix + ".k.bias");
    auto vw = require_vae_tensor(*archive_, attn_prefix + ".v.weight", error);
    auto vb = archive_->find_tensor(attn_prefix + ".v.bias");
    auto pw = require_vae_tensor(*archive_, attn_prefix + ".proj_out.weight", error);
    auto pb = archive_->find_tensor(attn_prefix + ".proj_out.bias");
    if (!qw || !kw || !vw || !pw) return false;

    if (!backend_->conv2d_nchw(norm, *qw, qb ? &(*qb) : nullptr, q_cs, channels, h, w, channels, 1, 1, 1, 0, &arena_) ||
        !backend_->conv2d_nchw(norm, *kw, kb ? &(*kb) : nullptr, k_cs, channels, h, w, channels, 1, 1, 1, 0, &arena_) ||
        !backend_->conv2d_nchw(norm, *vw, vb ? &(*vb) : nullptr, v_cs, channels, h, w, channels, 1, 1, 1, 0, &arena_)) {
        return false;
    }
    transpose_c_s_to_s_c(q_cs, q_sc, channels, spatial);
    transpose_c_s_to_s_c(k_cs, k_sc, channels, spatial);
    transpose_c_s_to_s_c(v_cs, v_sc, channels, spatial);
    backend_->flash_attention(q_sc, k_sc, v_sc, o_sc, 1, 1, static_cast<int>(spatial), static_cast<int>(spatial), channels, 0.0f, false, nullptr);
    transpose_s_c_to_c_s(o_sc, o_cs, channels, spatial);
    if (!backend_->conv2d_nchw(o_cs, *pw, pb ? &(*pb) : nullptr, output, channels, h, w, channels, 1, 1, 1, 0, &arena_)) {
        return false;
    }
    for (size_t i = 0; i < total; ++i) output[i] += input[i];
    return true;
}

bool AutoencoderKlEncoder::encode(const ImageRgb8& image,
                                  TensorBuffer& out_latent,
                                  std::string& error) {
    if (!archive_ || !backend_ || !image.valid()) {
        error = "AutoencoderKlEncoder invalid input";
        return false;
    }

    int h = image.height;
    int w = image.width;
    const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);

    // Convert RGB8 [0, 255] -> NCHW F32 [-1, 1]
    std::vector<float> cur(3u * hw);
    for (size_t i = 0; i < hw; ++i) {
        cur[0 * hw + i] = static_cast<float>(image.pixels[i * 3 + 0]) * (2.0f / 255.0f) - 1.0f;
        cur[1 * hw + i] = static_cast<float>(image.pixels[i * 3 + 1]) * (2.0f / 255.0f) - 1.0f;
        cur[2 * hw + i] = static_cast<float>(image.pixels[i * 3 + 2]) * (2.0f / 255.0f) - 1.0f;
    }

    arena_.reset(false);
    auto cin_w = require_vae_tensor(*archive_, prefix_ + "encoder.conv_in.weight", error);
    auto cin_b = archive_->find_tensor(prefix_ + "encoder.conv_in.bias");
    if (!cin_w || cin_w->shape.dims.size() != 4) return false;
    int cur_ch = static_cast<int>(cin_w->shape.dims[0]);

    std::vector<float> nxt(static_cast<size_t>(cur_ch) * hw);
    if (!backend_->conv2d_nchw(cur.data(), *cin_w, cin_b ? &(*cin_b) : nullptr, nxt.data(), 3, h, w, cur_ch, 3, 3, 1, 1, &arena_)) {
        return false;
    }
    cur.swap(nxt);

    int num_levels = 0;
    while (archive_->find_tensor(prefix_ + "encoder.down." + std::to_string(num_levels) + ".block.0.conv1.weight").has_value()) {
        ++num_levels;
    }

    for (int lvl = 0; lvl < num_levels; ++lvl) {
        const std::string lp = prefix_ + "encoder.down." + std::to_string(lvl);
        int b = 0;
        while (true) {
            const std::string bp = lp + ".block." + std::to_string(b);
            auto cw = archive_->find_tensor(bp + ".conv1.weight");
            if (!cw || !cw->valid()) break;
            const int out_ch = static_cast<int>(cw->shape.dims[0]);
            nxt.resize(static_cast<size_t>(out_ch) * h * w);
            if (!run_resnet_block(bp, cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
            cur.swap(nxt);
            ++b;
        }

        auto dw = archive_->find_tensor(lp + ".downsample.conv.weight");
        if (dw && dw->valid()) {
            auto db = archive_->find_tensor(lp + ".downsample.conv.bias");
            // Standard LDM asymmetric padding (0, 1, 0, 1) -> right + bottom zero pad, then stride-2 pad-0 3x3 conv
            const int ph = h + 1;
            const int pw = w + 1;
            std::vector<float> padded(static_cast<size_t>(cur_ch) * ph * pw, 0.0f);
            for (int c = 0; c < cur_ch; ++c) {
                for (int r = 0; r < h; ++r) {
                    std::memcpy(padded.data() + (static_cast<size_t>(c) * ph + r) * pw,
                                cur.data() + (static_cast<size_t>(c) * h + r) * w,
                                static_cast<size_t>(w) * sizeof(float));
                }
            }
            const int nh = (ph - 3) / 2 + 1;
            const int nw = (pw - 3) / 2 + 1;
            nxt.resize(static_cast<size_t>(cur_ch) * nh * nw);
            if (!backend_->conv2d_nchw(padded.data(), *dw, db ? &(*db) : nullptr, nxt.data(),
                                       cur_ch, ph, pw, cur_ch, 3, 3, 2, 0, &arena_)) {
                return false;
            }
            cur.swap(nxt);
            h = nh;
            w = nw;
        }
    }

    // Mid blocks
    nxt.resize(static_cast<size_t>(cur_ch) * h * w);
    if (!run_resnet_block(prefix_ + "encoder.mid.block_1", cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
    cur.swap(nxt);

    if (archive_->find_tensor(prefix_ + "encoder.mid.attn_1.q.weight").has_value()) {
        nxt.resize(static_cast<size_t>(cur_ch) * h * w);
        if (!run_mid_attention(prefix_ + "encoder.mid.attn_1", cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
        cur.swap(nxt);
    }

    nxt.resize(static_cast<size_t>(cur_ch) * h * w);
    if (!run_resnet_block(prefix_ + "encoder.mid.block_2", cur.data(), nxt.data(), cur_ch, h, w, error)) return false;
    cur.swap(nxt);

    // norm_out + SiLU + conv_out (cur_ch -> 8)
    {
        ScopedScratch scope(arena_);
        float* gn_w = arena_.allocate<float>(static_cast<size_t>(cur_ch));
        float* gn_b = arena_.allocate<float>(static_cast<size_t>(cur_ch));
        if (!gn_w || !gn_b ||
            !load_vae_1d_f32(*archive_, prefix_ + "encoder.norm_out.weight", gn_w, static_cast<size_t>(cur_ch), error) ||
            !load_vae_1d_f32(*archive_, prefix_ + "encoder.norm_out.bias", gn_b, static_cast<size_t>(cur_ch), error)) {
            return false;
        }
        backend_->group_norm(cur.data(), gn_w, gn_b, cur_ch, h, w, (cur_ch % 32 == 0) ? 32 : std::max(1, cur_ch), 1e-6f, true);
    }

    auto cout_w = require_vae_tensor(*archive_, prefix_ + "encoder.conv_out.weight", error);
    auto cout_b = archive_->find_tensor(prefix_ + "encoder.conv_out.bias");
    if (!cout_w || cout_w->shape.dims.size() != 4) return false;
    const int moments_ch = static_cast<int>(cout_w->shape.dims[0]); // 8 (4 mean + 4 logvar)

    std::vector<float> moments(static_cast<size_t>(moments_ch) * h * w);
    if (!backend_->conv2d_nchw(cur.data(), *cout_w, cout_b ? &(*cout_b) : nullptr, moments.data(),
                               cur_ch, h, w, moments_ch, 3, 3, 1, 1, &arena_)) {
        return false;
    }

    auto qc_w = archive_->find_tensor(prefix_ + "quant_conv.weight");
    if (qc_w && qc_w->valid()) {
        auto qc_b = archive_->find_tensor(prefix_ + "quant_conv.bias");
        std::vector<float> qout(moments.size());
        if (!backend_->conv2d_nchw(moments.data(), *qc_w, qc_b ? &(*qc_b) : nullptr, qout.data(),
                                   moments_ch, h, w, moments_ch, 1, 1, 1, 0, &arena_)) {
            return false;
        }
        moments.swap(qout);
    }

    // Extract mean channels [0..lat_c-1] and apply (mu - shift_factor) * scale_factor
    const int lat_c = std::max(1, moments_ch / 2);
    out_latent = TensorBuffer(DType::F32, {1, lat_c, h, w});
    const size_t lat_n = static_cast<size_t>(lat_c) * h * w;
    float* dst = out_latent.f32_data();
    for (size_t i = 0; i < lat_n; ++i) {
        dst[i] = (moments[i] - shift_factor_) * scale_factor_;
    }
    return true;
}

} // namespace haven_diff
