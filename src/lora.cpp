// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/lora.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace haven_diff {

namespace {

float read_scalar_f32(const TensorView& tv, float fallback) noexcept {
    if (!tv.valid() || tv.numel() <= 0) return fallback;
    float out = fallback;
    if (quant::dequantize_row(tv.dtype, tv.data, &out, 1u)) {
        return std::isfinite(out) ? out : fallback;
    }
    return fallback;
}

// Normalizes any Kohya/CompVis/Diffusers base tensor name into an underscore-only lookup key
// so `lora_unet_input_blocks_4_1_proj_in` matches `model.diffusion_model.input_blocks.4.1.proj_in.weight`
// without brittle regex chains!
std::string to_underscore_key(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c == '.') c = '_';
    }
    return out;
}

std::string strip_suffix(const std::string& s, const std::string& suffix) {
    if (s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return s.substr(0, s.size() - suffix.size());
    }
    return s;
}

// Translates Diffusers UNet block naming (down_blocks_B_attentions_A / resnets_R, mid_block, up_blocks_B)
// into CompVis `model_diffusion_model_{input_blocks|middle_block|output_blocks}_...` for SD1.5 (3 blocks/level) & SDXL (2 blocks/level).
std::string translate_diffusers_unet_key(const std::string& rest, bool is_sdxl) {
    auto parse_int_at = [](const std::string& s, size_t pos, size_t& next_pos) -> int {
        int val = 0;
        size_t i = pos;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            val = val * 10 + (s[i] - '0');
            ++i;
        }
        next_pos = i;
        return val;
    };

    const int blocks_per_down = is_sdxl ? 2 : 3;
    const int blocks_per_up = is_sdxl ? 3 : 3;

    if (rest.rfind("down_blocks_", 0) == 0) {
        size_t p = 12;
        const int b = parse_int_at(rest, p, p);
        if (p < rest.size() && rest[p] == '_') ++p;
        if (rest.compare(p, 11, "attentions_") == 0) {
            p += 11;
            const int a = parse_int_at(rest, p, p);
            const int ib = is_sdxl ? (b * 3 + 1 + a) : (b * 3 + 1 + a);
            return "model_diffusion_model_input_blocks_" + std::to_string(ib) + "_1" + rest.substr(p);
        }
        if (rest.compare(p, 8, "resnets_") == 0) {
            p += 8;
            const int r = parse_int_at(rest, p, p);
            const int ib = b * (blocks_per_down == 2 ? 3 : 3) + 1 + r;
            std::string tail = rest.substr(p);
            if (tail == "_conv1") tail = "_in_layers_2";
            else if (tail == "_conv2") tail = "_out_layers_3";
            else if (tail == "_time_emb_proj") tail = "_emb_layers_1";
            else if (tail == "_conv_shortcut") tail = "_skip_connection";
            return "model_diffusion_model_input_blocks_" + std::to_string(ib) + "_0" + tail;
        }
        if (rest.compare(p, 14, "downsamplers_0") == 0) {
            const int ib = (b + 1) * 3;
            return "model_diffusion_model_input_blocks_" + std::to_string(ib) + "_0_op";
        }
    }

    if (rest.rfind("mid_block_", 0) == 0) {
        size_t p = 10;
        if (rest.compare(p, 12, "attentions_0") == 0) {
            return "model_diffusion_model_middle_block_1" + rest.substr(p + 12);
        }
        if (rest.compare(p, 8, "resnets_") == 0) {
            p += 8;
            const int r = parse_int_at(rest, p, p);
            const int mb = (r == 0) ? 0 : 2;
            std::string tail = rest.substr(p);
            if (tail == "_conv1") tail = "_in_layers_2";
            else if (tail == "_conv2") tail = "_out_layers_3";
            else if (tail == "_time_emb_proj") tail = "_emb_layers_1";
            return "model_diffusion_model_middle_block_" + std::to_string(mb) + tail;
        }
    }

    if (rest.rfind("up_blocks_", 0) == 0) {
        size_t p = 10;
        const int b = parse_int_at(rest, p, p);
        if (p < rest.size() && rest[p] == '_') ++p;
        if (rest.compare(p, 11, "attentions_") == 0) {
            p += 11;
            const int a = parse_int_at(rest, p, p);
            const int ob = b * blocks_per_up + a;
            return "model_diffusion_model_output_blocks_" + std::to_string(ob) + "_1" + rest.substr(p);
        }
        if (rest.compare(p, 8, "resnets_") == 0) {
            p += 8;
            const int r = parse_int_at(rest, p, p);
            const int ob = b * blocks_per_up + r;
            std::string tail = rest.substr(p);
            if (tail == "_conv1") tail = "_in_layers_2";
            else if (tail == "_conv2") tail = "_out_layers_3";
            else if (tail == "_time_emb_proj") tail = "_emb_layers_1";
            else if (tail == "_conv_shortcut") tail = "_skip_connection";
            return "model_diffusion_model_output_blocks_" + std::to_string(ob) + "_0" + tail;
        }
        if (rest.compare(p, 12, "upsamplers_0") == 0) {
            const int ob = b * blocks_per_up + 2;
            return "model_diffusion_model_output_blocks_" + std::to_string(ob) + "_2_conv";
        }
    }

    return "model_diffusion_model_" + rest;
}

} // namespace

bool LoraStack::add_lora(const std::string& path,
                         float strength,
                         const WeightArchive& base_archive,
                         std::string& error) {
    auto lora_ar = WeightArchive::open(path, error);
    if (!lora_ar) return false;

    const bool is_sdxl = base_archive.find_tensor("model.diffusion_model.label_emb.0.0.weight").has_value();

    // Build underscore lookup map for all base `.weight` tensors
    std::unordered_map<std::string, std::string> base_lookup;
    base_lookup.reserve(base_archive.entries().size() * 2);
    for (const auto& e : base_archive.entries()) {
        const std::string no_w = strip_suffix(e.name, ".weight");
        base_lookup[to_underscore_key(no_w)] = e.name;
    }

    // Group LoRA tensors by stem prefix (everything before `.lora_down.weight` / `.lora_up.weight` / `.alpha`)
    struct PendingPair {
        std::optional<TensorView> down;
        std::optional<TensorView> up;
        std::optional<TensorView> alpha;
    };
    std::unordered_map<std::string, PendingPair> pairs;

    for (const auto& e : lora_ar->entries()) {
        const auto& n = e.name;
        auto match_suf = [&](const char* suf, size_t slen, auto setter) -> bool {
            if (n.size() > slen && n.compare(n.size() - slen, slen, suf) == 0) {
                setter(pairs[n.substr(0, n.size() - slen)], lora_ar->find_tensor(n));
                return true;
            }
            return false;
        };
        if (match_suf(".lora_down.weight", 17, [](PendingPair& p, auto tv) { p.down = tv; })) continue;
        if (match_suf(".lora_up.weight", 15, [](PendingPair& p, auto tv) { p.up = tv; })) continue;
        if (match_suf(".lora_A.weight", 14, [](PendingPair& p, auto tv) { p.down = tv; })) continue;
        if (match_suf(".lora_B.weight", 14, [](PendingPair& p, auto tv) { p.up = tv; })) continue;
        if (match_suf(".lora_A.default.weight", 22, [](PendingPair& p, auto tv) { p.down = tv; })) continue;
        if (match_suf(".lora_B.default.weight", 22, [](PendingPair& p, auto tv) { p.up = tv; })) continue;
        if (match_suf(".lora.down.weight", 17, [](PendingPair& p, auto tv) { p.down = tv; })) continue;
        if (match_suf(".lora.up.weight", 15, [](PendingPair& p, auto tv) { p.up = tv; })) continue;
        if (match_suf(".alpha", 6, [](PendingPair& p, auto tv) { p.alpha = tv; })) continue;
    }

    size_t matched = 0;
    for (const auto& [stem, pp] : pairs) {
        if (!pp.down || !pp.up || !pp.down->valid() || !pp.up->valid()) continue;
        if (pp.down->shape.dims.empty() || pp.up->shape.dims.empty()) continue;

        const int64_t rank = pp.down->shape.dims[0];
        if (rank <= 0) continue;
        const float alpha = pp.alpha ? read_scalar_f32(*pp.alpha, static_cast<float>(rank)) : static_cast<float>(rank);
        const float scale = strength * (alpha / static_cast<float>(rank));
        if (std::fabs(scale) < 1e-8f) continue;

        std::string target_name;
        int slice_off = 0;
        int slice_len = 0;

        auto try_match = [&](const std::string& ukey) -> bool {
            auto it = base_lookup.find(ukey);
            if (it != base_lookup.end()) {
                target_name = it->second;
                return true;
            }
            return false;
        };

        auto match_unet_rest = [&](const std::string& raw_rest) {
            const std::string rest = to_underscore_key(raw_rest);
            auto try_unet = [&](const std::string& r) -> bool {
                if (try_match("model_diffusion_model_" + r)) return true;
                const std::string translated = translate_diffusers_unet_key(r, is_sdxl);
                if (try_match(translated)) return true;
                if (translated.find("_2_conv") != std::string::npos) {
                    std::string alt = translated;
                    alt.replace(alt.find("_2_conv"), 7, "_1_conv");
                    if (try_match(alt)) return true;
                }
                return false;
            };
            if (!try_unet(rest) && rest.size() > 7 && rest.compare(rest.size() - 7, 7, "_to_out") == 0) {
                try_unet(rest + "_0");
            }
        };

        auto match_te2_rest = [&](const std::string& raw_rest) {
            // Map HF-style OpenCLIP LoRA keys (`text_model_encoder_layers_L_...`) -> OpenCLIP `resblocks.L.*`
            const std::string rest = to_underscore_key(raw_rest);
            const std::string prefix = "text_model_encoder_layers_";
            if (rest.rfind(prefix, 0) == 0) {
                size_t p = prefix.size();
                size_t p2 = p;
                while (p2 < rest.size() && rest[p2] >= '0' && rest[p2] <= '9') ++p2;
                const std::string layer = rest.substr(p, p2 - p);
                const std::string tail = (p2 < rest.size() && rest[p2] == '_') ? rest.substr(p2 + 1) : "";
                const std::string base_res = "conditioner.embedders.1.model.transformer.resblocks." + layer + ".";
                const int out_dim = static_cast<int>(pp.up->shape.dims[0]);
                if (tail == "self_attn_q_proj") {
                    target_name = base_res + "attn.in_proj_weight";
                    slice_off = 0;
                    slice_len = out_dim;
                } else if (tail == "self_attn_k_proj") {
                    target_name = base_res + "attn.in_proj_weight";
                    slice_off = out_dim;
                    slice_len = out_dim;
                } else if (tail == "self_attn_v_proj") {
                    target_name = base_res + "attn.in_proj_weight";
                    slice_off = 2 * out_dim;
                    slice_len = out_dim;
                } else if (tail == "self_attn_out_proj") {
                    target_name = base_res + "attn.out_proj.weight";
                } else if (tail == "mlp_fc1") {
                    target_name = base_res + "mlp.c_fc.weight";
                } else if (tail == "mlp_fc2") {
                    target_name = base_res + "mlp.c_proj.weight";
                }
                if (!target_name.empty() && !base_archive.find_tensor(target_name).has_value()) {
                    target_name.clear();
                }
            }
        };

        if (stem.rfind("lora_unet_", 0) == 0) {
            match_unet_rest(stem.substr(10));
        } else if (stem.rfind("base_model.model.unet.", 0) == 0) {
            match_unet_rest(stem.substr(22));
        } else if (stem.rfind("unet.", 0) == 0) {
            match_unet_rest(stem.substr(5));
        } else if (stem.rfind("model.diffusion_model.", 0) == 0) {
            match_unet_rest(stem.substr(22));
        } else if (stem.rfind("diffusion_model.", 0) == 0) {
            match_unet_rest(stem.substr(16));
        } else if (stem.rfind("lora_te_", 0) == 0) {
            const std::string rest = to_underscore_key(stem.substr(8));
            if (!try_match("cond_stage_model_transformer_" + rest)) {
                try_match("conditioner_embedders_0_transformer_" + rest);
            }
        } else if (stem.rfind("lora_te1_", 0) == 0) {
            const std::string rest = to_underscore_key(stem.substr(9));
            if (!try_match("conditioner_embedders_0_transformer_" + rest)) {
                try_match("cond_stage_model_transformer_" + rest);
            }
        } else if (stem.rfind("text_encoder.", 0) == 0 || stem.rfind("text_encoder_1.", 0) == 0) {
            const std::string rest = to_underscore_key(stem.substr(stem.find('.') + 1));
            if (!try_match("cond_stage_model_transformer_" + rest)) {
                try_match("conditioner_embedders_0_transformer_" + rest);
            }
        } else if (stem.rfind("lora_te2_", 0) == 0) {
            match_te2_rest(stem.substr(9));
        } else if (stem.rfind("text_encoder_2.", 0) == 0) {
            match_te2_rest(stem.substr(15));
        } else {
            // Direct key fallback
            try_match(to_underscore_key(stem));
        }

        if (!target_name.empty()) {
            deltas_by_target_[target_name].push_back(LoraDelta{*pp.down, *pp.up, scale, slice_off, slice_len});
            ++matched;
            ++total_deltas_;
        }
    }

    if (matched == 0) {
        error = "LoRA matched zero target tensors in base checkpoint: " + path;
        return false;
    }

    archives_.push_back(std::move(lora_ar));
    return true;
}

const std::vector<LoraDelta>* LoraStack::find_deltas(const std::string& base_tensor_name) const noexcept {
    auto it = deltas_by_target_.find(base_tensor_name);
    if (it == deltas_by_target_.end()) return nullptr;
    return &it->second;
}

// ============================================================================
// LoraOverlayBackend
// ============================================================================

LoraOverlayBackend::LoraOverlayBackend(IDiffBackend& inner, const LoraStack& stack)
    : inner_(&inner), stack_(&stack), arena_(32u * 1024u * 1024u) {}

bool LoraOverlayBackend::linear(const float* input,
                                const TensorView& weight,
                                const TensorView* bias,
                                float* output,
                                size_t M) noexcept {
    if (!inner_->linear(input, weight, bias, output, M)) return false;
    const auto* deltas = stack_->find_deltas(weight.name);
    if (!deltas || deltas->empty() || weight.shape.dims.size() != 2) return true;

    const size_t N = static_cast<size_t>(weight.shape.dims[0]);
    const size_t K = static_cast<size_t>(weight.shape.dims[1]);

    // Tile across M so high-resolution spatial layers (e.g., 512x768 ff.net.0.proj where M=6144, d_out=2560 -> 60MB!)
    // NEVER overflow the scratch arena and stay L3-cache hot at any resolution (SD1.5, SDXL, Flux).
    for (const auto& d : *deltas) {
        // Normalize 4D [out, in, 1, 1] LoRA weights (common for proj_in/proj_out) to 2D
        TensorView down2d = d.down;
        TensorView up2d = d.up;
        if (down2d.shape.dims.size() == 4 && down2d.shape.dims[2] == 1 && down2d.shape.dims[3] == 1) {
            down2d.shape = TensorShape::make_contiguous({down2d.shape.dims[0], down2d.shape.dims[1]});
        }
        if (up2d.shape.dims.size() == 4 && up2d.shape.dims[2] == 1 && up2d.shape.dims[3] == 1) {
            up2d.shape = TensorShape::make_contiguous({up2d.shape.dims[0], up2d.shape.dims[1]});
        }
        if (down2d.shape.dims.size() != 2 || up2d.shape.dims.size() != 2) continue;

        const size_t rank = static_cast<size_t>(down2d.shape.dims[0]);
        const size_t d_in = static_cast<size_t>(down2d.shape.dims[1]);
        const size_t d_out = static_cast<size_t>(up2d.shape.dims[0]);
        if (d_in != K || static_cast<size_t>(up2d.shape.dims[1]) != rank) continue;

        const size_t off = static_cast<size_t>(d.out_slice_offset);
        if (off + d_out > N) continue;

        // Compute safe tile size fitting comfortably inside <= 8 MB scratch per tile
        const size_t floats_per_row = rank + d_out;
        const size_t max_tile = std::max<size_t>(1u, std::min<size_t>(M, (2u * 1024u * 1024u) / std::max<size_t>(1u, floats_per_row)));
        const float sc = d.scale;

        for (size_t m0 = 0; m0 < M; m0 += max_tile) {
            const size_t tile = std::min(max_tile, M - m0);
            ScopedScratch inner_scope(arena_);
            float* mid = arena_.allocate<float>(tile * rank);
            float* add = arena_.allocate<float>(tile * d_out);
            std::vector<float> mid_fb, add_fb;
            if (!mid || !add) {
                mid_fb.resize(tile * rank);
                add_fb.resize(tile * d_out);
                mid = mid_fb.data();
                add = add_fb.data();
            }

            if (!inner_->linear(input + m0 * K, down2d, nullptr, mid, tile)) return false;
            if (!inner_->linear(mid, up2d, nullptr, add, tile)) return false;

            for (size_t dm = 0; dm < tile; ++dm) {
                float* dst_row = output + (m0 + dm) * N + off;
                const float* add_row = add + dm * d_out;
                for (size_t n = 0; n < d_out; ++n) {
                    dst_row[n] += sc * add_row[n];
                }
            }
        }
    }
    return true;
}

void LoraOverlayBackend::matmul(const float* A, const float* B, float* C,
                                size_t M, size_t N, size_t K, bool B_transposed) noexcept {
    inner_->matmul(A, B, C, M, N, K, B_transposed);
}

bool LoraOverlayBackend::conv2d_nchw(const float* input,
                                     const TensorView& weight,
                                     const TensorView* bias,
                                     float* output,
                                     int c_in,
                                     int h_in,
                                     int w_in,
                                     int c_out,
                                     int k_h,
                                     int k_w,
                                     int stride,
                                     int padding,
                                     ScratchArena* arena) noexcept {
    if (!inner_->conv2d_nchw(input, weight, bias, output, c_in, h_in, w_in, c_out, k_h, k_w, stride, padding, arena)) {
        return false;
    }
    const auto* deltas = stack_->find_deltas(weight.name);
    if (!deltas || deltas->empty()) return true;

    const int h_out = (h_in + 2 * padding - k_h) / stride + 1;
    const int w_out = (w_in + 2 * padding - k_w) / stride + 1;
    const size_t spatial_out = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);

    ScratchArena& ws = arena ? *arena : arena_;
    for (const auto& d : *deltas) {
        if (d.down.shape.dims.size() != 4 || d.up.shape.dims.size() != 4) continue;
        const int rank = static_cast<int>(d.down.shape.dims[0]);
        const int d_ci = static_cast<int>(d.down.shape.dims[1]);
        const int d_kh = static_cast<int>(d.down.shape.dims[2]);
        const int d_kw = static_cast<int>(d.down.shape.dims[3]);
        const int d_co = static_cast<int>(d.up.shape.dims[0]);
        if (d_ci != c_in || d_co != c_out || d_kh != k_h || d_kw != k_w) continue;

        ScopedScratch scope(ws);
        float* mid = ws.allocate<float>(static_cast<size_t>(rank) * spatial_out);
        float* add = ws.allocate<float>(static_cast<size_t>(c_out) * spatial_out);
        std::vector<float> mid_fb, add_fb;
        if (!mid || !add) {
            mid_fb.resize(static_cast<size_t>(rank) * spatial_out);
            add_fb.resize(static_cast<size_t>(c_out) * spatial_out);
            mid = mid_fb.data();
            add = add_fb.data();
        }

        if (!inner_->conv2d_nchw(input, d.down, nullptr, mid, c_in, h_in, w_in, rank, k_h, k_w, stride, padding, &ws)) {
            return false;
        }
        if (!inner_->conv2d_nchw(mid, d.up, nullptr, add, rank, h_out, w_out, c_out, 1, 1, 1, 0, &ws)) {
            return false;
        }

        const size_t total = static_cast<size_t>(c_out) * spatial_out;
        const float sc = d.scale;
        for (size_t i = 0; i < total; ++i) output[i] += sc * add[i];
    }
    return true;
}

void LoraOverlayBackend::flash_attention(const float* Q, const float* K, const float* V, float* O,
                                         int num_heads, int num_kv_heads, int seq_q, int seq_kv, int head_dim,
                                         float scale, bool causal, const float* attn_mask) noexcept {
    inner_->flash_attention(Q, K, V, O, num_heads, num_kv_heads, seq_q, seq_kv, head_dim, scale, causal, attn_mask);
}

void LoraOverlayBackend::group_norm(float* x, const float* gamma, const float* beta,
                                    int channels, int height, int width, int num_groups,
                                    float eps, bool apply_silu) noexcept {
    inner_->group_norm(x, gamma, beta, channels, height, width, num_groups, eps, apply_silu);
}

void LoraOverlayBackend::layer_norm(float* x, const float* gamma, const float* beta,
                                    size_t rows, size_t dim, float eps) noexcept {
    inner_->layer_norm(x, gamma, beta, rows, dim, eps);
}

void LoraOverlayBackend::rms_norm(float* x, const float* gamma, size_t rows, size_t dim, float eps) noexcept {
    inner_->rms_norm(x, gamma, rows, dim, eps);
}

void LoraOverlayBackend::silu_inplace(float* x, size_t count) noexcept { inner_->silu_inplace(x, count); }
void LoraOverlayBackend::gelu_inplace(float* x, size_t count, bool approx_tanh) noexcept { inner_->gelu_inplace(x, count, approx_tanh); }
void LoraOverlayBackend::quick_gelu_inplace(float* x, size_t count) noexcept { inner_->quick_gelu_inplace(x, count); }
void LoraOverlayBackend::relu_inplace(float* x, size_t count) noexcept { inner_->relu_inplace(x, count); }
void LoraOverlayBackend::geglu(const float* input, float* output, size_t rows, size_t hidden, bool approx_tanh) noexcept {
    inner_->geglu(input, output, rows, hidden, approx_tanh);
}
void LoraOverlayBackend::upsample_nearest2x(const float* input, float* output, int channels, int height, int width) noexcept {
    inner_->upsample_nearest2x(input, output, channels, height, width);
}
void LoraOverlayBackend::rope_2d(float* x, int num_heads, int height, int width, int head_dim, float theta) noexcept {
    inner_->rope_2d(x, num_heads, height, width, head_dim, theta);
}

} // namespace haven_diff
