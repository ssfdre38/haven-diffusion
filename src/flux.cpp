// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/flux.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace haven_diff {

namespace {

std::optional<TensorView> find_scale_or_weight(const WeightArchive& ar, const std::string& base) {
    if (auto tv = ar.find_tensor(base + ".scale"); tv && tv->valid()) return tv;
    if (auto tv = ar.find_tensor(base + ".weight"); tv && tv->valid()) return tv;
    return std::nullopt;
}

bool load_norm_1d(const WeightArchive& ar, const std::string& base, std::vector<float>& out, size_t expected, std::string& error) {
    auto tv = find_scale_or_weight(ar, base);
    if (!tv || static_cast<size_t>(tv->shape.numel()) != expected) {
        error = "Missing or mismatched Flux QK norm tensor: " + base;
        return false;
    }
    out.resize(expected);
    return quant::dequantize_tensor(*tv, out.data(), out.size());
}

void silu_vec(const float* src, float* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}

void build_sinusoidal_256(float val, std::vector<float>& out) {
    out.resize(256);
    const float log_max = std::log(10000.0f);
    for (int i = 0; i < 128; ++i) {
        const float freq = std::exp(-log_max * static_cast<float>(i) / 128.0f);
        const float arg = val * freq;
        out[static_cast<size_t>(i)] = std::cos(arg);
        out[static_cast<size_t>(128 + i)] = std::sin(arg);
    }
}

void ln_modulate(const float* x, float* y, int rows, int d, const float* shift, const float* scale) noexcept {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * d;
        float* yr = y + static_cast<size_t>(r) * d;
        float mean = 0.0f;
        for (int j = 0; j < d; ++j) mean += xr[j];
        mean /= static_cast<float>(d);
        float var = 0.0f;
        for (int j = 0; j < d; ++j) {
            const float diff = xr[j] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(d) + 1e-6f);
        for (int j = 0; j < d; ++j) yr[j] = ((xr[j] - mean) * inv) * (1.0f + scale[j]) + shift[j];
    }
}

void head_rmsnorm(float* x, int n_tok, int num_heads, int hd, const float* w) noexcept {
    const int d = num_heads * hd;
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            float* p = x + static_cast<size_t>(t) * d + static_cast<size_t>(h) * hd;
            float sq = 0.0f;
            for (int j = 0; j < hd; ++j) sq += p[j] * p[j];
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(hd) + 1e-6f);
            for (int j = 0; j < hd; ++j) p[j] = p[j] * inv * w[j];
        }
    }
}

void build_flux_rope_3axis(int n_txt, int gh, int gw, int hd, float theta,
                           std::vector<float>& cos_out, std::vector<float>& sin_out) {
    // Standard Flux.1 axes_dim = {16, 56, 56} for head_dim = 128; proportional even split for other head_dims
    int d0 = 16, dy = 56, dx = 56;
    if (hd != 128) {
        d0 = std::max(0, ((hd / 8) / 2) * 2);
        dy = std::max(2, (((hd - d0) / 2) / 2) * 2);
        dx = std::max(0, hd - d0 - dy);
    }
    const int half = hd / 2;
    const int h0 = d0 / 2;
    const int hy = dy / 2;
    const int hx = dx / 2;

    std::vector<float> fy(static_cast<size_t>(hy)), fx(static_cast<size_t>(hx));
    for (int i = 0; i < hy; ++i) fy[static_cast<size_t>(i)] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(std::max(2, dy)));
    for (int i = 0; i < hx; ++i) fx[static_cast<size_t>(i)] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(std::max(2, dx)));

    const int total = n_txt + gh * gw;
    cos_out.assign(static_cast<size_t>(total) * half, 1.0f);
    sin_out.assign(static_cast<size_t>(total) * half, 0.0f);

    // Text tokens sit at (0, 0, 0) -> cos=1, sin=0. Image tokens sit at (0, y, x).
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            const size_t tok = static_cast<size_t>(n_txt + y * gw + x);
            const size_t base = tok * static_cast<size_t>(half);
            for (int i = 0; i < hy; ++i) {
                const float a = static_cast<float>(y) * fy[static_cast<size_t>(i)];
                cos_out[base + h0 + i] = std::cos(a);
                sin_out[base + h0 + i] = std::sin(a);
            }
            for (int i = 0; i < hx; ++i) {
                const float a = static_cast<float>(x) * fx[static_cast<size_t>(i)];
                cos_out[base + h0 + hy + i] = std::cos(a);
                sin_out[base + h0 + hy + i] = std::sin(a);
            }
        }
    }
}

void apply_flux_rope_hnd(float* x_hnd, int n_tok, int num_heads, int hd,
                         const std::vector<float>& cos_tbl, const std::vector<float>& sin_tbl) noexcept {
    const int half = hd / 2;
    for (int h = 0; h < num_heads; ++h) {
        for (int t = 0; t < n_tok; ++t) {
            float* p = x_hnd + (static_cast<size_t>(h) * n_tok + t) * hd;
            const float* c = cos_tbl.data() + static_cast<size_t>(t) * half;
            const float* s = sin_tbl.data() + static_cast<size_t>(t) * half;
            for (int j = 0; j < half; ++j) {
                const float x0 = p[2 * j];
                const float x1 = p[2 * j + 1];
                p[2 * j]     = x0 * c[j] - x1 * s[j];
                p[2 * j + 1] = x0 * s[j] + x1 * c[j];
            }
        }
    }
}

void gelu_tanh_inplace(float* x, size_t n) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
    }
}

void unpack_qkv_and_norm(const float* qkv, int n_tok, int num_heads, int hd,
                         const float* q_norm_w, const float* k_norm_w,
                         float* q_dst_hnd, float* k_dst_hnd, float* v_dst_hnd,
                         int dst_total_tok, int dst_tok_offset) noexcept {
    const int D = num_heads * hd;
    std::vector<float> q_tmp(static_cast<size_t>(n_tok) * D);
    std::vector<float> k_tmp(static_cast<size_t>(n_tok) * D);
    for (int t = 0; t < n_tok; ++t) {
        const float* row = qkv + static_cast<size_t>(t) * 3 * D;
        std::memcpy(q_tmp.data() + static_cast<size_t>(t) * D, row + 0 * D, static_cast<size_t>(D) * sizeof(float));
        std::memcpy(k_tmp.data() + static_cast<size_t>(t) * D, row + 1 * D, static_cast<size_t>(D) * sizeof(float));
    }
    head_rmsnorm(q_tmp.data(), n_tok, num_heads, hd, q_norm_w);
    head_rmsnorm(k_tmp.data(), n_tok, num_heads, hd, k_norm_w);

    for (int h = 0; h < num_heads; ++h) {
        for (int t = 0; t < n_tok; ++t) {
            const size_t d_off = (static_cast<size_t>(h) * dst_total_tok + (dst_tok_offset + t)) * hd;
            const size_t s_off = static_cast<size_t>(t) * D + static_cast<size_t>(h) * hd;
            std::memcpy(q_dst_hnd + d_off, q_tmp.data() + s_off, static_cast<size_t>(hd) * sizeof(float));
            std::memcpy(k_dst_hnd + d_off, k_tmp.data() + s_off, static_cast<size_t>(hd) * sizeof(float));
            std::memcpy(v_dst_hnd + d_off, qkv + static_cast<size_t>(t) * 3 * D + 2 * D + h * hd, static_cast<size_t>(hd) * sizeof(float));
        }
    }
}

} // namespace

// ============================================================================
// FluxDitDenoiser
// ============================================================================

FluxDitDenoiser::FluxDitDenoiser(const WeightArchive& archive,
                                 IDiffBackend& backend,
                                 std::string prefix,
                                 FluxDitConfig cfg)
    : archive_(&archive), backend_(&backend), prefix_(std::move(prefix)), cfg_(cfg) {}

std::unique_ptr<FluxDitDenoiser> FluxDitDenoiser::create_auto(const WeightArchive& archive,
                                                              IDiffBackend& backend,
                                                              std::string& error) {
    const char* prefixes[] = {"", "model.diffusion_model."};
    for (const char* p : prefixes) {
        const std::string pfx(p);
        auto img_in = archive.find_tensor(pfx + "img_in.weight");
        auto txt_in = archive.find_tensor(pfx + "txt_in.weight");
        auto time_in = archive.find_tensor(pfx + "time_in.in_layer.weight");
        auto vec_in = archive.find_tensor(pfx + "vector_in.in_layer.weight");
        if (!img_in || !txt_in || !time_in || !vec_in) continue;
        if (img_in->shape.dims.size() != 2 || txt_in->shape.dims.size() != 2 || vec_in->shape.dims.size() != 2) continue;

        FluxDitConfig cfg;
        cfg.hidden_size = static_cast<int>(img_in->shape.dims[0]);
        cfg.in_channels = static_cast<int>(img_in->shape.dims[1]);
        cfg.context_in_dim = static_cast<int>(txt_in->shape.dims[1]);
        cfg.vec_in_dim = static_cast<int>(vec_in->shape.dims[1]);
        cfg.patch_size = (cfg.in_channels % 4 == 0) ? 2 : 1;
        cfg.latent_channels = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        cfg.guidance_embed = archive.find_tensor(pfx + "guidance_in.in_layer.weight").has_value();

        cfg.double_depth = 0;
        while (archive.find_tensor(pfx + "double_blocks." + std::to_string(cfg.double_depth) + ".img_attn.qkv.weight").has_value()) {
            ++cfg.double_depth;
        }
        cfg.single_depth = 0;
        while (archive.find_tensor(pfx + "single_blocks." + std::to_string(cfg.single_depth) + ".linear1.weight").has_value()) {
            ++cfg.single_depth;
        }
        if (cfg.double_depth == 0 && cfg.single_depth == 0) continue;

        if (auto qn = find_scale_or_weight(archive, pfx + "double_blocks.0.img_attn.norm.query_norm")) {
            cfg.head_dim = static_cast<int>(qn->shape.numel());
        } else if (auto qn2 = find_scale_or_weight(archive, pfx + "single_blocks.0.norm.query_norm")) {
            cfg.head_dim = static_cast<int>(qn2->shape.numel());
        } else {
            cfg.head_dim = (cfg.hidden_size % 128 == 0) ? 128 : 64;
        }
        cfg.num_heads = std::max(1, cfg.hidden_size / std::max(1, cfg.head_dim));

        if (auto m0 = archive.find_tensor(pfx + "double_blocks.0.img_mlp.0.weight"); m0 && m0->shape.dims.size() == 2) {
            cfg.mlp_dim = static_cast<int>(m0->shape.dims[0]);
        } else if (auto l1 = archive.find_tensor(pfx + "single_blocks.0.linear1.weight"); l1 && l1->shape.dims.size() == 2) {
            cfg.mlp_dim = std::max(cfg.hidden_size, static_cast<int>(l1->shape.dims[0]) - 3 * cfg.hidden_size);
        }

        return std::make_unique<FluxDitDenoiser>(archive, backend, pfx, cfg);
    }

    error = "No Flux MMDiT tensors (img_in / double_blocks / single_blocks) found in archive";
    return nullptr;
}

bool FluxDitDenoiser::predict(const TensorBuffer& latent,
                              double timestep,
                              const Conditioning& cond,
                              TensorBuffer& out,
                              std::string& error) {
    if (!archive_ || !backend_) { error = "FluxDitDenoiser not initialized"; return false; }
    if (latent.shape().dims.size() != 4 || latent.shape().dims[0] != 1 || latent.shape().dims[1] != cfg_.latent_channels) {
        error = "FluxDitDenoiser latent shape mismatch";
        return false;
    }
    const int C = cfg_.latent_channels;
    const int P = cfg_.patch_size;
    const int H_lat = static_cast<int>(latent.shape().dims[2]);
    const int W_lat = static_cast<int>(latent.shape().dims[3]);
    if ((H_lat % P) != 0 || (W_lat % P) != 0) {
        error = "FluxDitDenoiser latent dims must be divisible by patch_size (2)";
        return false;
    }

    const int gh = H_lat / P;
    const int gw = W_lat / P;
    const int n_img = gh * gw;
    const int D = cfg_.hidden_size;
    const int H = cfg_.num_heads;
    const int HD = cfg_.head_dim;
    const int MLP = cfg_.mlp_dim;

    if (!cond.context.raw_data() || cond.context.shape().dims.size() != 2) {
        error = "FluxDitDenoiser requires 2D text conditioning context [n_txt, context_in_dim]";
        return false;
    }
    const int n_txt = static_cast<int>(cond.context.shape().dims[0]);
    const int L = n_txt + n_img;

    // 1. Pack 2x2 patches [1, C, H, W] -> [n_img, C*P*P]
    const float* x_lat = latent.f32_data();
    std::vector<float> img_patches(static_cast<size_t>(n_img) * cfg_.in_channels);
    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            float* dst = img_patches.data() + static_cast<size_t>(py * gw + px) * cfg_.in_channels;
            int k = 0;
            for (int c = 0; c < C; ++c) {
                const size_t c_off = static_cast<size_t>(c) * H_lat * W_lat;
                for (int dy = 0; dy < P; ++dy) {
                    const size_t r_off = c_off + static_cast<size_t>(py * P + dy) * W_lat + px * P;
                    for (int dx = 0; dx < P; ++dx) dst[k++] = x_lat[r_off + dx];
                }
            }
        }
    }

    std::vector<float> img(static_cast<size_t>(n_img) * D);
    std::vector<float> txt(static_cast<size_t>(n_txt) * D);
    {
        auto iw = archive_->find_tensor(prefix_ + "img_in.weight");
        auto ib = archive_->find_tensor(prefix_ + "img_in.bias");
        auto tw = archive_->find_tensor(prefix_ + "txt_in.weight");
        auto tb = archive_->find_tensor(prefix_ + "txt_in.bias");
        if (!iw || !tw ||
            !backend_->linear(img_patches.data(), *iw, ib ? &(*ib) : nullptr, img.data(), n_img) ||
            !backend_->linear(cond.context.f32_data(), *tw, tb ? &(*tb) : nullptr, txt.data(), n_txt)) {
            error = "Flux img_in/txt_in failed";
            return false;
        }
    }

    // 2. Conditioning vector: time_in + vector_in (+ guidance_in for Flux-dev)
    auto run_mlp_embed = [&](const std::string& pfx, const float* in_ptr, std::vector<float>& accum) -> bool {
        auto w0 = archive_->find_tensor(pfx + ".in_layer.weight");
        auto b0 = archive_->find_tensor(pfx + ".in_layer.bias");
        auto w1 = archive_->find_tensor(pfx + ".out_layer.weight");
        auto b1 = archive_->find_tensor(pfx + ".out_layer.bias");
        if (!w0 || !w1) return false;
        std::vector<float> mid(static_cast<size_t>(D)), res(static_cast<size_t>(D));
        if (!backend_->linear(in_ptr, *w0, b0 ? &(*b0) : nullptr, mid.data(), 1)) return false;
        silu_vec(mid.data(), mid.data(), mid.size());
        if (!backend_->linear(mid.data(), *w1, b1 ? &(*b1) : nullptr, res.data(), 1)) return false;
        for (size_t i = 0; i < accum.size(); ++i) accum[i] += res[i];
        return true;
    };

    std::vector<float> vec(static_cast<size_t>(D), 0.0f);
    std::vector<float> sin256;
    const float t_scaled = (timestep <= 1.0001) ? static_cast<float>(timestep * 1000.0) : static_cast<float>(timestep);
    build_sinusoidal_256(t_scaled, sin256);
    if (!run_mlp_embed(prefix_ + "time_in", sin256.data(), vec)) {
        error = "Flux time_in embedder failed";
        return false;
    }

    std::vector<float> pooled_in(static_cast<size_t>(cfg_.vec_in_dim), 0.0f);
    if (cond.pooled.raw_data()) {
        const size_t copy_n = std::min<size_t>(pooled_in.size(), static_cast<size_t>(cond.pooled.shape().numel()));
        std::memcpy(pooled_in.data(), cond.pooled.f32_data(), copy_n * sizeof(float));
    }
    if (!run_mlp_embed(prefix_ + "vector_in", pooled_in.data(), vec)) {
        error = "Flux vector_in embedder failed";
        return false;
    }

    if (cfg_.guidance_embed) {
        build_sinusoidal_256(cond.guidance * 1000.0f, sin256);
        if (!run_mlp_embed(prefix_ + "guidance_in", sin256.data(), vec)) {
            error = "Flux guidance_in embedder failed";
            return false;
        }
    }

    std::vector<float> vec_silu(static_cast<size_t>(D));
    silu_vec(vec.data(), vec_silu.data(), vec.size());

    // 3. 3-Axis Flux RoPE for joint [txt, img] sequence
    std::vector<float> rope_cos, rope_sin;
    build_flux_rope_3axis(n_txt, gh, gw, HD, cfg_.rope_theta, rope_cos, rope_sin);

    // Reusable joint buffers
    std::vector<float> q_h(static_cast<size_t>(H) * L * HD);
    std::vector<float> k_h(static_cast<size_t>(H) * L * HD);
    std::vector<float> v_h(static_cast<size_t>(H) * L * HD);
    std::vector<float> o_h(static_cast<size_t>(H) * L * HD);

    // 4. Dual-Stream MMDiT Blocks
    std::vector<float> img_mod(static_cast<size_t>(6 * D)), txt_mod(static_cast<size_t>(6 * D));
    std::vector<float> img_n(static_cast<size_t>(n_img) * D), txt_n(static_cast<size_t>(n_txt) * D);
    std::vector<float> img_qkv(static_cast<size_t>(n_img) * 3 * D), txt_qkv(static_cast<size_t>(n_txt) * 3 * D);
    std::vector<float> img_ao(static_cast<size_t>(n_img) * D), txt_ao(static_cast<size_t>(n_txt) * D);
    std::vector<float> img_proj(static_cast<size_t>(n_img) * D), txt_proj(static_cast<size_t>(n_txt) * D);
    std::vector<float> img_ff(static_cast<size_t>(n_img) * MLP), txt_ff(static_cast<size_t>(n_txt) * MLP);
    std::vector<float> qnw, knw;

    for (int l = 0; l < cfg_.double_depth; ++l) {
        const std::string pfx = prefix_ + "double_blocks." + std::to_string(l);
        auto imw = archive_->find_tensor(pfx + ".img_mod.lin.weight");
        auto imb = archive_->find_tensor(pfx + ".img_mod.lin.bias");
        auto tmw = archive_->find_tensor(pfx + ".txt_mod.lin.weight");
        auto tmb = archive_->find_tensor(pfx + ".txt_mod.lin.bias");
        if (!imw || !tmw ||
            !backend_->linear(vec_silu.data(), *imw, imb ? &(*imb) : nullptr, img_mod.data(), 1) ||
            !backend_->linear(vec_silu.data(), *tmw, tmb ? &(*tmb) : nullptr, txt_mod.data(), 1)) {
            error = "Flux double_block modulation failed at " + std::to_string(l);
            return false;
        }

        ln_modulate(img.data(), img_n.data(), n_img, D, img_mod.data() + 0 * D, img_mod.data() + 1 * D);
        ln_modulate(txt.data(), txt_n.data(), n_txt, D, txt_mod.data() + 0 * D, txt_mod.data() + 1 * D);

        auto iqv_w = archive_->find_tensor(pfx + ".img_attn.qkv.weight");
        auto iqv_b = archive_->find_tensor(pfx + ".img_attn.qkv.bias");
        auto tqv_w = archive_->find_tensor(pfx + ".txt_attn.qkv.weight");
        auto tqv_b = archive_->find_tensor(pfx + ".txt_attn.qkv.bias");
        if (!iqv_w || !tqv_w ||
            !backend_->linear(img_n.data(), *iqv_w, iqv_b ? &(*iqv_b) : nullptr, img_qkv.data(), n_img) ||
            !backend_->linear(txt_n.data(), *tqv_w, tqv_b ? &(*tqv_b) : nullptr, txt_qkv.data(), n_txt)) return false;

        if (!load_norm_1d(*archive_, pfx + ".txt_attn.norm.query_norm", qnw, static_cast<size_t>(HD), error) ||
            !load_norm_1d(*archive_, pfx + ".txt_attn.norm.key_norm", knw, static_cast<size_t>(HD), error)) return false;
        unpack_qkv_and_norm(txt_qkv.data(), n_txt, H, HD, qnw.data(), knw.data(), q_h.data(), k_h.data(), v_h.data(), L, 0);

        if (!load_norm_1d(*archive_, pfx + ".img_attn.norm.query_norm", qnw, static_cast<size_t>(HD), error) ||
            !load_norm_1d(*archive_, pfx + ".img_attn.norm.key_norm", knw, static_cast<size_t>(HD), error)) return false;
        unpack_qkv_and_norm(img_qkv.data(), n_img, H, HD, qnw.data(), knw.data(), q_h.data(), k_h.data(), v_h.data(), L, n_txt);

        apply_flux_rope_hnd(q_h.data(), L, H, HD, rope_cos, rope_sin);
        apply_flux_rope_hnd(k_h.data(), L, H, HD, rope_cos, rope_sin);

        backend_->flash_attention(q_h.data(), k_h.data(), v_h.data(), o_h.data(), H, H, L, L, HD, 0.0f, false, nullptr);

        // Split attention output back into txt [0..n_txt) and img [n_txt..L)
        for (int t = 0; t < n_txt; ++t) {
            for (int hi = 0; hi < H; ++hi) {
                std::memcpy(txt_ao.data() + static_cast<size_t>(t) * D + hi * HD,
                            o_h.data() + (static_cast<size_t>(hi) * L + t) * HD,
                            static_cast<size_t>(HD) * sizeof(float));
            }
        }
        for (int t = 0; t < n_img; ++t) {
            for (int hi = 0; hi < H; ++hi) {
                std::memcpy(img_ao.data() + static_cast<size_t>(t) * D + hi * HD,
                            o_h.data() + (static_cast<size_t>(hi) * L + (n_txt + t)) * HD,
                            static_cast<size_t>(HD) * sizeof(float));
            }
        }

        auto ip_w = archive_->find_tensor(pfx + ".img_attn.proj.weight");
        auto ip_b = archive_->find_tensor(pfx + ".img_attn.proj.bias");
        auto tp_w = archive_->find_tensor(pfx + ".txt_attn.proj.weight");
        auto tp_b = archive_->find_tensor(pfx + ".txt_attn.proj.bias");
        if (!ip_w || !tp_w ||
            !backend_->linear(img_ao.data(), *ip_w, ip_b ? &(*ip_b) : nullptr, img_proj.data(), n_img) ||
            !backend_->linear(txt_ao.data(), *tp_w, tp_b ? &(*tp_b) : nullptr, txt_proj.data(), n_txt)) return false;

        const float* ig1 = img_mod.data() + 2 * D;
        const float* tg1 = txt_mod.data() + 2 * D;
        for (int t = 0; t < n_img; ++t)
            for (int j = 0; j < D; ++j) img[static_cast<size_t>(t) * D + j] += ig1[j] * img_proj[static_cast<size_t>(t) * D + j];
        for (int t = 0; t < n_txt; ++t)
            for (int j = 0; j < D; ++j) txt[static_cast<size_t>(t) * D + j] += tg1[j] * txt_proj[static_cast<size_t>(t) * D + j];

        // MLPs
        ln_modulate(img.data(), img_n.data(), n_img, D, img_mod.data() + 3 * D, img_mod.data() + 4 * D);
        ln_modulate(txt.data(), txt_n.data(), n_txt, D, txt_mod.data() + 3 * D, txt_mod.data() + 4 * D);

        auto im0w = archive_->find_tensor(pfx + ".img_mlp.0.weight");
        auto im0b = archive_->find_tensor(pfx + ".img_mlp.0.bias");
        auto im2w = archive_->find_tensor(pfx + ".img_mlp.2.weight");
        auto im2b = archive_->find_tensor(pfx + ".img_mlp.2.bias");
        auto tm0w = archive_->find_tensor(pfx + ".txt_mlp.0.weight");
        auto tm0b = archive_->find_tensor(pfx + ".txt_mlp.0.bias");
        auto tm2w = archive_->find_tensor(pfx + ".txt_mlp.2.weight");
        auto tm2b = archive_->find_tensor(pfx + ".txt_mlp.2.bias");
        if (!im0w || !im2w || !tm0w || !tm2w ||
            !backend_->linear(img_n.data(), *im0w, im0b ? &(*im0b) : nullptr, img_ff.data(), n_img) ||
            !backend_->linear(txt_n.data(), *tm0w, tm0b ? &(*tm0b) : nullptr, txt_ff.data(), n_txt)) return false;

        gelu_tanh_inplace(img_ff.data(), img_ff.size());
        gelu_tanh_inplace(txt_ff.data(), txt_ff.size());

        if (!backend_->linear(img_ff.data(), *im2w, im2b ? &(*im2b) : nullptr, img_proj.data(), n_img) ||
            !backend_->linear(txt_ff.data(), *tm2w, tm2b ? &(*tm2b) : nullptr, txt_proj.data(), n_txt)) return false;

        const float* ig2 = img_mod.data() + 5 * D;
        const float* tg2 = txt_mod.data() + 5 * D;
        for (int t = 0; t < n_img; ++t)
            for (int j = 0; j < D; ++j) img[static_cast<size_t>(t) * D + j] += ig2[j] * img_proj[static_cast<size_t>(t) * D + j];
        for (int t = 0; t < n_txt; ++t)
            for (int j = 0; j < D; ++j) txt[static_cast<size_t>(t) * D + j] += tg2[j] * txt_proj[static_cast<size_t>(t) * D + j];
    }

    // 5. Single-Stream Parallel DiT Blocks over unified [txt, img]
    std::vector<float> x(static_cast<size_t>(L) * D);
    std::memcpy(x.data(), txt.data(), txt.size() * sizeof(float));
    std::memcpy(x.data() + txt.size(), img.data(), img.size() * sizeof(float));

    std::vector<float> smod(static_cast<size_t>(3 * D));
    std::vector<float> x_n(static_cast<size_t>(L) * D);
    std::vector<float> lin1_out(static_cast<size_t>(L) * (3 * D + MLP));
    std::vector<float> q_tmp(static_cast<size_t>(L) * D), k_tmp(static_cast<size_t>(L) * D);
    std::vector<float> cat_out(static_cast<size_t>(L) * (D + MLP));
    std::vector<float> lin2_out(static_cast<size_t>(L) * D);

    for (int l = 0; l < cfg_.single_depth; ++l) {
        const std::string pfx = prefix_ + "single_blocks." + std::to_string(l);
        auto mw = archive_->find_tensor(pfx + ".modulation.lin.weight");
        auto mb = archive_->find_tensor(pfx + ".modulation.lin.bias");
        auto l1w = archive_->find_tensor(pfx + ".linear1.weight");
        auto l1b = archive_->find_tensor(pfx + ".linear1.bias");
        auto l2w = archive_->find_tensor(pfx + ".linear2.weight");
        auto l2b = archive_->find_tensor(pfx + ".linear2.bias");
        if (!mw || !l1w || !l2w ||
            !backend_->linear(vec_silu.data(), *mw, mb ? &(*mb) : nullptr, smod.data(), 1)) {
            error = "Flux single_block failed at " + std::to_string(l);
            return false;
        }
        ln_modulate(x.data(), x_n.data(), L, D, smod.data() + 0 * D, smod.data() + 1 * D);
        if (!backend_->linear(x_n.data(), *l1w, l1b ? &(*l1b) : nullptr, lin1_out.data(), L)) return false;

        if (!load_norm_1d(*archive_, pfx + ".norm.query_norm", qnw, static_cast<size_t>(HD), error) ||
            !load_norm_1d(*archive_, pfx + ".norm.key_norm", knw, static_cast<size_t>(HD), error)) return false;

        const size_t stride1 = static_cast<size_t>(3 * D + MLP);
        for (int t = 0; t < L; ++t) {
            const float* row = lin1_out.data() + static_cast<size_t>(t) * stride1;
            std::memcpy(q_tmp.data() + static_cast<size_t>(t) * D, row + 0 * D, static_cast<size_t>(D) * sizeof(float));
            std::memcpy(k_tmp.data() + static_cast<size_t>(t) * D, row + 1 * D, static_cast<size_t>(D) * sizeof(float));
        }
        head_rmsnorm(q_tmp.data(), L, H, HD, qnw.data());
        head_rmsnorm(k_tmp.data(), L, H, HD, knw.data());

        for (int hi = 0; hi < H; ++hi) {
            for (int t = 0; t < L; ++t) {
                const size_t d_off = (static_cast<size_t>(hi) * L + t) * HD;
                std::memcpy(q_h.data() + d_off, q_tmp.data() + static_cast<size_t>(t) * D + hi * HD, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(k_h.data() + d_off, k_tmp.data() + static_cast<size_t>(t) * D + hi * HD, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(v_h.data() + d_off, lin1_out.data() + static_cast<size_t>(t) * stride1 + 2 * D + hi * HD, static_cast<size_t>(HD) * sizeof(float));
            }
        }
        apply_flux_rope_hnd(q_h.data(), L, H, HD, rope_cos, rope_sin);
        apply_flux_rope_hnd(k_h.data(), L, H, HD, rope_cos, rope_sin);
        backend_->flash_attention(q_h.data(), k_h.data(), v_h.data(), o_h.data(), H, H, L, L, HD, 0.0f, false, nullptr);

        // Concatenate [attn_out (D), GELU(mlp) (MLP)] per token -> linear2 -> gated residual
        const size_t stride2 = static_cast<size_t>(D + MLP);
        for (int t = 0; t < L; ++t) {
            float* dst = cat_out.data() + static_cast<size_t>(t) * stride2;
            for (int hi = 0; hi < H; ++hi) {
                std::memcpy(dst + hi * HD, o_h.data() + (static_cast<size_t>(hi) * L + t) * HD, static_cast<size_t>(HD) * sizeof(float));
            }
            const float* mlp_in = lin1_out.data() + static_cast<size_t>(t) * stride1 + 3 * D;
            std::memcpy(dst + D, mlp_in, static_cast<size_t>(MLP) * sizeof(float));
            gelu_tanh_inplace(dst + D, static_cast<size_t>(MLP));
        }

        if (!backend_->linear(cat_out.data(), *l2w, l2b ? &(*l2b) : nullptr, lin2_out.data(), L)) return false;
        const float* gate = smod.data() + 2 * D;
        for (int t = 0; t < L; ++t) {
            for (int j = 0; j < D; ++j) x[static_cast<size_t>(t) * D + j] += gate[j] * lin2_out[static_cast<size_t>(t) * D + j];
        }
    }

    // 6. FinalLayer on image slice x[n_txt .. L) + Unpack 2x2 patches -> [1, C, H_lat, W_lat]
    std::vector<float> f_mod(static_cast<size_t>(2 * D));
    auto fmw = archive_->find_tensor(prefix_ + "final_layer.adaLN_modulation.1.weight");
    auto fmb = archive_->find_tensor(prefix_ + "final_layer.adaLN_modulation.1.bias");
    auto flw = archive_->find_tensor(prefix_ + "final_layer.linear.weight");
    auto flb = archive_->find_tensor(prefix_ + "final_layer.linear.bias");
    if (!fmw || !flw ||
        !backend_->linear(vec_silu.data(), *fmw, fmb ? &(*fmb) : nullptr, f_mod.data(), 1)) {
        error = "Flux final_layer failed";
        return false;
    }
    ln_modulate(x.data() + static_cast<size_t>(n_txt) * D, img_n.data(), n_img, D, f_mod.data(), f_mod.data() + D);
    if (!backend_->linear(img_n.data(), *flw, flb ? &(*flb) : nullptr, img_patches.data(), n_img)) return false;

    out = TensorBuffer(DType::F32, {1, C, H_lat, W_lat});
    float* vel = out.f32_data();
    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            const float* src = img_patches.data() + static_cast<size_t>(py * gw + px) * cfg_.in_channels;
            int k = 0;
            for (int c = 0; c < C; ++c) {
                const size_t c_off = static_cast<size_t>(c) * H_lat * W_lat;
                for (int dy = 0; dy < P; ++dy) {
                    const size_t r_off = c_off + static_cast<size_t>(py * P + dy) * W_lat + px * P;
                    for (int dx = 0; dx < P; ++dx) vel[r_off + dx] = src[k++];
                }
            }
        }
    }
    return true;
}

// ============================================================================
// FluxConditioningEncoder (CLIP-L pooled + T5-XXL sequence)
// ============================================================================

FluxConditioningEncoder::FluxConditioningEncoder(std::unique_ptr<ITextEncoder> clip_l,
                                                 std::unique_ptr<ITextEncoder> t5_xxl)
    : clip_l_(std::move(clip_l)), t5_xxl_(std::move(t5_xxl)) {}

bool FluxConditioningEncoder::encode(const std::string& prompt, Conditioning& out, std::string& error) {
    if (!t5_xxl_) {
        error = "FluxConditioningEncoder missing T5-XXL encoder";
        return false;
    }
    if (!t5_xxl_->encode(prompt, out, error)) return false;
    if (clip_l_) {
        Conditioning c_clip;
        if (!clip_l_->encode(prompt, c_clip, error)) return false;
        if (c_clip.pooled.raw_data()) {
            out.pooled = std::move(c_clip.pooled);
        } else if (c_clip.context.raw_data() && c_clip.context.shape().dims.size() == 2) {
            // Fallback: use last active/EOS row from CLIP-L context if pooled wasn't populated
            const int64_t d = c_clip.context.shape().dims[1];
            out.pooled = TensorBuffer(DType::F32, {1, d});
            std::memcpy(out.pooled.f32_data(), c_clip.context.f32_data(), static_cast<size_t>(d) * sizeof(float));
        }
    }
    return true;
}

} // namespace haven_diff
