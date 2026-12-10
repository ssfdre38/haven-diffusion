// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/clip.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace haven_diff {

namespace {

std::optional<TensorView> require_tensor(const WeightArchive& ar, const std::string& name, std::string& error) {
    auto tv = ar.find_tensor(name);
    if (!tv || !tv->valid()) {
        error = "Missing CLIP tensor: " + name;
        return std::nullopt;
    }
    return tv;
}

bool load_1d_f32(const WeightArchive& ar, const std::string& name, float* dst, size_t len, std::string& error) {
    auto tv = require_tensor(ar, name, error);
    if (!tv) return false;
    if (static_cast<size_t>(tv->numel()) != len) {
        error = "Unexpected 1D length for CLIP tensor: " + name;
        return false;
    }
    if (!quant::dequantize_tensor(*tv, dst, len)) {
        error = "Failed to dequantize 1D CLIP tensor: " + name;
        return false;
    }
    return true;
}

// Reorder [seq, hidden] -> [num_heads, seq, head_dim]
void transpose_s_hd_to_h_s_d(const float* src, float* dst, int seq, int num_heads, int head_dim) noexcept {
    const int hidden = num_heads * head_dim;
    for (int h = 0; h < num_heads; ++h) {
        float* h_dst = dst + static_cast<size_t>(h) * seq * head_dim;
        for (int s = 0; s < seq; ++s) {
            std::memcpy(h_dst + static_cast<size_t>(s) * head_dim,
                        src + static_cast<size_t>(s) * hidden + static_cast<size_t>(h) * head_dim,
                        static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
}

// Reorder [num_heads, seq, head_dim] -> [seq, hidden]
void transpose_h_s_d_to_s_hd(const float* src, float* dst, int seq, int num_heads, int head_dim) noexcept {
    const int hidden = num_heads * head_dim;
    for (int s = 0; s < seq; ++s) {
        float* s_dst = dst + static_cast<size_t>(s) * hidden;
        for (int h = 0; h < num_heads; ++h) {
            std::memcpy(s_dst + static_cast<size_t>(h) * head_dim,
                        src + (static_cast<size_t>(h) * seq + s) * head_dim,
                        static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
}

void apply_prompt_weights_norm_preserving(float* hidden,
                                          const std::vector<float>& weights,
                                          int seq,
                                          int dim) noexcept {
    bool any_non_unit = false;
    for (int s = 0; s < seq; ++s) {
        if (s < static_cast<int>(weights.size()) && std::fabs(weights[static_cast<size_t>(s)] - 1.0f) > 1e-4f) {
            any_non_unit = true;
            break;
        }
    }
    if (!any_non_unit) return;

    const size_t total = static_cast<size_t>(seq) * static_cast<size_t>(dim);
    double orig_mean_abs = 0.0;
    for (size_t i = 0; i < total; ++i) orig_mean_abs += std::fabs(hidden[i]);

    for (int s = 0; s < seq; ++s) {
        const float w = s < static_cast<int>(weights.size()) ? weights[static_cast<size_t>(s)] : 1.0f;
        if (std::fabs(w - 1.0f) > 1e-4f) {
            float* row = hidden + static_cast<size_t>(s) * dim;
            for (int d = 0; d < dim; ++d) row[d] *= w;
        }
    }

    double new_mean_abs = 0.0;
    for (size_t i = 0; i < total; ++i) new_mean_abs += std::fabs(hidden[i]);
    if (new_mean_abs > 1e-9 && orig_mean_abs > 1e-9) {
        const float restore = static_cast<float>(orig_mean_abs / new_mean_abs);
        for (size_t i = 0; i < total; ++i) hidden[i] *= restore;
    }
}

} // namespace

ClipTextModel::ClipTextModel(const WeightArchive& archive,
                             IDiffBackend& backend,
                             ClipModelConfig config)
    : archive_(&archive), backend_(&backend), cfg_(std::move(config)) {}

std::unique_ptr<ClipTextModel> ClipTextModel::create_auto(const WeightArchive& archive,
                                                          IDiffBackend& backend,
                                                          ClipVariant preferred,
                                                          std::string& error,
                                                          int clip_skip) {
    ClipModelConfig cfg;
    cfg.variant = preferred;

    if (preferred == ClipVariant::ClipL) {
        const char* prefixes[] = {
            "conditioner.embedders.0.transformer.text_model.",
            "cond_stage_model.transformer.text_model.",
            "text_model.",
            ""
        };
        std::string found_prefix;
        bool found = false;
        for (const char* p : prefixes) {
            if (archive.find_tensor(std::string(p) + "embeddings.token_embedding.weight").has_value()) {
                found_prefix = p;
                found = true;
                break;
            }
        }
        if (!found) {
            error = "No CLIP-L token_embedding.weight found in archive";
            return nullptr;
        }
        cfg.prefix = found_prefix;
        auto tok_tv = archive.find_tensor(cfg.prefix + "embeddings.token_embedding.weight");
        auto pos_tv = archive.find_tensor(cfg.prefix + "embeddings.position_embedding.weight");
        if (!tok_tv || tok_tv->shape.dims.size() != 2 || !pos_tv || pos_tv->shape.dims.size() != 2) {
            error = "Invalid CLIP-L embedding tensor dimensions";
            return nullptr;
        }
        cfg.vocab_size = static_cast<int>(tok_tv->shape.dims[0]);
        cfg.hidden_size = static_cast<int>(tok_tv->shape.dims[1]);
        cfg.max_position = static_cast<int>(pos_tv->shape.dims[0]);
        cfg.num_heads = std::max(1, cfg.hidden_size / 64);

        auto fc1_tv = archive.find_tensor(cfg.prefix + "encoder.layers.0.mlp.fc1.weight");
        cfg.intermediate_size = (fc1_tv && fc1_tv->shape.dims.size() == 2)
            ? static_cast<int>(fc1_tv->shape.dims[0])
            : cfg.hidden_size * 4;

        int layers = 0;
        while (archive.find_tensor(cfg.prefix + "encoder.layers." + std::to_string(layers) + ".layer_norm1.weight").has_value()) {
            ++layers;
        }
        if (layers == 0) {
            error = "CLIP-L archive contains zero encoder layers";
            return nullptr;
        }
        cfg.num_layers = layers;
        const bool is_sdxl = (found_prefix.find("conditioner.embedders.0.") != std::string::npos);
        cfg.clip_skip = (clip_skip > 0) ? clip_skip : (is_sdxl ? 2 : 1);
        cfg.apply_final_ln = !is_sdxl && (cfg.clip_skip == 1);
        cfg.pad_token_id = -1; // EOS padding
        return std::make_unique<ClipTextModel>(archive, backend, std::move(cfg));
    }

    // OpenCLIP-ViT-bigG/14
    const char* prefixes[] = {
        "conditioner.embedders.1.model.",
        "model.",
        ""
    };
    std::string found_prefix;
    bool found = false;
    for (const char* p : prefixes) {
        if (archive.find_tensor(std::string(p) + "token_embedding.weight").has_value() &&
            archive.find_tensor(std::string(p) + "positional_embedding").has_value()) {
            found_prefix = p;
            found = true;
            break;
        }
    }
    if (!found) {
        error = "No OpenCLIP token_embedding.weight found in archive";
        return nullptr;
    }
    cfg.prefix = found_prefix;
    auto tok_tv = archive.find_tensor(cfg.prefix + "token_embedding.weight");
    auto pos_tv = archive.find_tensor(cfg.prefix + "positional_embedding");
    if (!tok_tv || tok_tv->shape.dims.size() != 2 || !pos_tv || pos_tv->shape.dims.size() != 2) {
        error = "Invalid OpenCLIP embedding tensor dimensions";
        return nullptr;
    }
    cfg.vocab_size = static_cast<int>(tok_tv->shape.dims[0]);
    cfg.hidden_size = static_cast<int>(tok_tv->shape.dims[1]);
    cfg.max_position = static_cast<int>(pos_tv->shape.dims[0]);
    cfg.num_heads = std::max(1, cfg.hidden_size / 64);

    auto fc_tv = archive.find_tensor(cfg.prefix + "transformer.resblocks.0.mlp.c_fc.weight");
    cfg.intermediate_size = (fc_tv && fc_tv->shape.dims.size() == 2)
        ? static_cast<int>(fc_tv->shape.dims[0])
        : cfg.hidden_size * 4;

    int layers = 0;
    while (archive.find_tensor(cfg.prefix + "transformer.resblocks." + std::to_string(layers) + ".ln_1.weight").has_value()) {
        ++layers;
    }
    if (layers == 0) {
        error = "OpenCLIP archive contains zero resblocks";
        return nullptr;
    }
    cfg.num_layers = layers;
    cfg.clip_skip = (clip_skip > 0) ? clip_skip : 2;
    cfg.apply_final_ln = false; // SDXL uses penultimate hidden state before ln_final, pooled uses ln_final
    cfg.pad_token_id = 0;       // OpenCLIP pads with 0
    return std::make_unique<ClipTextModel>(archive, backend, std::move(cfg));
}

bool ClipTextModel::lookup_embeddings(const std::vector<int32_t>& ids,
                                      float* dst_hidden,
                                      std::string& error) const {
    const std::string tok_name = (cfg_.variant == ClipVariant::ClipL)
        ? (cfg_.prefix + "embeddings.token_embedding.weight")
        : (cfg_.prefix + "token_embedding.weight");
    const std::string pos_name = (cfg_.variant == ClipVariant::ClipL)
        ? (cfg_.prefix + "embeddings.position_embedding.weight")
        : (cfg_.prefix + "positional_embedding");

    auto tok_tv = require_tensor(*archive_, tok_name, error);
    auto pos_tv = require_tensor(*archive_, pos_name, error);
    if (!tok_tv || !pos_tv) return false;

    const size_t dim = static_cast<size_t>(cfg_.hidden_size);
    const size_t tok_row_bytes = dtype_storage_bytes(tok_tv->dtype, dim);
    const size_t pos_row_bytes = dtype_storage_bytes(pos_tv->dtype, dim);
    if (tok_row_bytes == 0 || pos_row_bytes == 0) {
        error = "Unsupported CLIP embedding dtype";
        return false;
    }

    std::vector<float> pos_row(dim);
    const size_t seq = ids.size();
    for (size_t s = 0; s < seq; ++s) {
        const int32_t tid = std::clamp(ids[s], 0, cfg_.vocab_size - 1);
        const size_t tok_off = static_cast<size_t>(tid) * tok_row_bytes;
        const size_t pos_off = s * pos_row_bytes;
        if (tok_off + tok_row_bytes > tok_tv->byte_size || pos_off + pos_row_bytes > pos_tv->byte_size) {
            error = "CLIP embedding offset out of range";
            return false;
        }
        float* row_out = dst_hidden + s * dim;
        if (!quant::dequantize_row(tok_tv->dtype, tok_tv->data + tok_off, row_out, dim) ||
            !quant::dequantize_row(pos_tv->dtype, pos_tv->data + pos_off, pos_row.data(), dim)) {
            error = "Failed to dequantize CLIP token/position embedding row";
            return false;
        }
        for (size_t d = 0; d < dim; ++d) {
            row_out[d] += pos_row[d];
        }
    }
    return true;
}

bool ClipTextModel::forward(const TokenChunk& chunk,
                            ClipForwardOutput& out,
                            std::string& error,
                            bool compute_pooled,
                            ScratchArena* arena) const {
    if (!archive_ || !backend_) {
        error = "ClipTextModel not initialized";
        return false;
    }
    const int seq = static_cast<int>(chunk.ids.size());
    if (seq <= 0 || seq > cfg_.max_position) {
        error = "CLIP token chunk length exceeds model max_position";
        return false;
    }

    const int dim = cfg_.hidden_size;
    const int mlp_dim = cfg_.intermediate_size;
    const int heads = cfg_.num_heads;
    const int head_dim = dim / heads;
    if (head_dim <= 0 || heads * head_dim != dim) {
        error = "CLIP hidden_size not divisible by num_heads";
        return false;
    }

    const int skip = std::clamp(cfg_.clip_skip, 1, cfg_.num_layers);
    const int target_layer = cfg_.num_layers - skip; // 0-based index of layer whose output we capture
    const int run_layers = compute_pooled ? cfg_.num_layers : (target_layer + 1);

    ScratchArena local_arena(8u * 1024u * 1024u);
    ScratchArena& ws = arena ? *arena : local_arena;
    ScopedScratch scope(ws);

    const size_t sd = static_cast<size_t>(seq) * static_cast<size_t>(dim);
    float* x = ws.allocate<float>(sd);
    float* norm_buf = ws.allocate<float>(sd);
    float* q_buf = ws.allocate<float>(sd);
    float* k_buf = ws.allocate<float>(sd);
    float* v_buf = ws.allocate<float>(sd);
    float* q_h = ws.allocate<float>(sd);
    float* k_h = ws.allocate<float>(sd);
    float* v_h = ws.allocate<float>(sd);
    float* attn_h = ws.allocate<float>(sd);
    float* attn_out = ws.allocate<float>(sd);
    float* qkv_fused = (cfg_.variant == ClipVariant::OpenClipBigG) ? ws.allocate<float>(sd * 3u) : nullptr;
    float* mlp_buf = ws.allocate<float>(static_cast<size_t>(seq) * static_cast<size_t>(mlp_dim));
    float* ln_w = ws.allocate<float>(static_cast<size_t>(dim));
    float* ln_b = ws.allocate<float>(static_cast<size_t>(dim));

    if (!x || !norm_buf || !q_buf || !k_buf || !v_buf || !q_h || !k_h || !v_h ||
        !attn_h || !attn_out || !mlp_buf || !ln_w || !ln_b ||
        (cfg_.variant == ClipVariant::OpenClipBigG && !qkv_fused)) {
        error = "ScratchArena allocation failed inside ClipTextModel::forward";
        return false;
    }

    if (!lookup_embeddings(chunk.ids, x, error)) {
        return false;
    }

    out.hidden_states = TensorBuffer(DType::F32, {seq, dim});

    for (int layer = 0; layer < run_layers; ++layer) {
        const std::string lprefix = (cfg_.variant == ClipVariant::ClipL)
            ? (cfg_.prefix + "encoder.layers." + std::to_string(layer) + ".")
            : (cfg_.prefix + "transformer.resblocks." + std::to_string(layer) + ".");

        // 1. Pre-Attention LayerNorm
        const std::string ln1_w = lprefix + (cfg_.variant == ClipVariant::ClipL ? "layer_norm1.weight" : "ln_1.weight");
        const std::string ln1_b = lprefix + (cfg_.variant == ClipVariant::ClipL ? "layer_norm1.bias" : "ln_1.bias");
        if (!load_1d_f32(*archive_, ln1_w, ln_w, static_cast<size_t>(dim), error) ||
            !load_1d_f32(*archive_, ln1_b, ln_b, static_cast<size_t>(dim), error)) {
            return false;
        }
        std::memcpy(norm_buf, x, sd * sizeof(float));
        backend_->layer_norm(norm_buf, ln_w, ln_b, static_cast<size_t>(seq), static_cast<size_t>(dim), cfg_.layer_norm_eps);

        // 2. QKV Projection
        if (cfg_.variant == ClipVariant::ClipL) {
            auto qw = require_tensor(*archive_, lprefix + "self_attn.q_proj.weight", error);
            auto qb = archive_->find_tensor(lprefix + "self_attn.q_proj.bias");
            auto kw = require_tensor(*archive_, lprefix + "self_attn.k_proj.weight", error);
            auto kb = archive_->find_tensor(lprefix + "self_attn.k_proj.bias");
            auto vw = require_tensor(*archive_, lprefix + "self_attn.v_proj.weight", error);
            auto vb = archive_->find_tensor(lprefix + "self_attn.v_proj.bias");
            if (!qw || !kw || !vw) return false;

            if (!backend_->linear(norm_buf, *qw, qb ? &(*qb) : nullptr, q_buf, static_cast<size_t>(seq)) ||
                !backend_->linear(norm_buf, *kw, kb ? &(*kb) : nullptr, k_buf, static_cast<size_t>(seq)) ||
                !backend_->linear(norm_buf, *vw, vb ? &(*vb) : nullptr, v_buf, static_cast<size_t>(seq))) {
                error = "CLIP-L QKV linear projection failed at layer " + std::to_string(layer);
                return false;
            }
        } else {
            auto in_w = require_tensor(*archive_, lprefix + "attn.in_proj_weight", error);
            auto in_b = archive_->find_tensor(lprefix + "attn.in_proj_bias");
            if (!in_w) return false;
            if (!backend_->linear(norm_buf, *in_w, in_b ? &(*in_b) : nullptr, qkv_fused, static_cast<size_t>(seq))) {
                error = "OpenCLIP fused QKV projection failed at layer " + std::to_string(layer);
                return false;
            }
            for (int s = 0; s < seq; ++s) {
                const float* row = qkv_fused + static_cast<size_t>(s) * (3u * dim);
                std::memcpy(q_buf + static_cast<size_t>(s) * dim, row, static_cast<size_t>(dim) * sizeof(float));
                std::memcpy(k_buf + static_cast<size_t>(s) * dim, row + dim, static_cast<size_t>(dim) * sizeof(float));
                std::memcpy(v_buf + static_cast<size_t>(s) * dim, row + 2 * dim, static_cast<size_t>(dim) * sizeof(float));
            }
        }

        // 3. Multi-Head Causal FlashAttention
        transpose_s_hd_to_h_s_d(q_buf, q_h, seq, heads, head_dim);
        transpose_s_hd_to_h_s_d(k_buf, k_h, seq, heads, head_dim);
        transpose_s_hd_to_h_s_d(v_buf, v_h, seq, heads, head_dim);

        backend_->flash_attention(q_h, k_h, v_h, attn_h, heads, heads, seq, seq, head_dim, 0.0f, true, nullptr);
        transpose_h_s_d_to_s_hd(attn_h, attn_out, seq, heads, head_dim);

        // 4. Attention Output Projection + Residual
        const std::string out_w_name = lprefix + (cfg_.variant == ClipVariant::ClipL ? "self_attn.out_proj.weight" : "attn.out_proj.weight");
        const std::string out_b_name = lprefix + (cfg_.variant == ClipVariant::ClipL ? "self_attn.out_proj.bias" : "attn.out_proj.bias");
        auto out_w = require_tensor(*archive_, out_w_name, error);
        auto out_b = archive_->find_tensor(out_b_name);
        if (!out_w) return false;
        if (!backend_->linear(attn_out, *out_w, out_b ? &(*out_b) : nullptr, norm_buf, static_cast<size_t>(seq))) {
            error = "CLIP attention out_proj failed at layer " + std::to_string(layer);
            return false;
        }
        for (size_t i = 0; i < sd; ++i) x[i] += norm_buf[i];

        // 5. Pre-MLP LayerNorm
        const std::string ln2_w = lprefix + (cfg_.variant == ClipVariant::ClipL ? "layer_norm2.weight" : "ln_2.weight");
        const std::string ln2_b = lprefix + (cfg_.variant == ClipVariant::ClipL ? "layer_norm2.bias" : "ln_2.bias");
        if (!load_1d_f32(*archive_, ln2_w, ln_w, static_cast<size_t>(dim), error) ||
            !load_1d_f32(*archive_, ln2_b, ln_b, static_cast<size_t>(dim), error)) {
            return false;
        }
        std::memcpy(norm_buf, x, sd * sizeof(float));
        backend_->layer_norm(norm_buf, ln_w, ln_b, static_cast<size_t>(seq), static_cast<size_t>(dim), cfg_.layer_norm_eps);

        // 6. MLP (fc1 -> QuickGELU / GELU -> fc2) + Residual
        const std::string fc1_w_name = lprefix + (cfg_.variant == ClipVariant::ClipL ? "mlp.fc1.weight" : "mlp.c_fc.weight");
        const std::string fc1_b_name = lprefix + (cfg_.variant == ClipVariant::ClipL ? "mlp.fc1.bias" : "mlp.c_fc.bias");
        const std::string fc2_w_name = lprefix + (cfg_.variant == ClipVariant::ClipL ? "mlp.fc2.weight" : "mlp.c_proj.weight");
        const std::string fc2_b_name = lprefix + (cfg_.variant == ClipVariant::ClipL ? "mlp.fc2.bias" : "mlp.c_proj.bias");

        auto fc1_w = require_tensor(*archive_, fc1_w_name, error);
        auto fc1_b = archive_->find_tensor(fc1_b_name);
        auto fc2_w = require_tensor(*archive_, fc2_w_name, error);
        auto fc2_b = archive_->find_tensor(fc2_b_name);
        if (!fc1_w || !fc2_w) return false;

        if (!backend_->linear(norm_buf, *fc1_w, fc1_b ? &(*fc1_b) : nullptr, mlp_buf, static_cast<size_t>(seq))) {
            error = "CLIP MLP fc1 failed at layer " + std::to_string(layer);
            return false;
        }

        const size_t mlp_count = static_cast<size_t>(seq) * static_cast<size_t>(mlp_dim);
        if (cfg_.variant == ClipVariant::ClipL) {
            backend_->quick_gelu_inplace(mlp_buf, mlp_count);
        } else {
            backend_->gelu_inplace(mlp_buf, mlp_count, false);
        }

        if (!backend_->linear(mlp_buf, *fc2_w, fc2_b ? &(*fc2_b) : nullptr, norm_buf, static_cast<size_t>(seq))) {
            error = "CLIP MLP fc2 failed at layer " + std::to_string(layer);
            return false;
        }
        for (size_t i = 0; i < sd; ++i) x[i] += norm_buf[i];

        if (layer == target_layer) {
            std::memcpy(out.hidden_states.f32_data(), x, sd * sizeof(float));
        }
    }

    // Apply final_layer_norm when requested for hidden_states (SD1.5) or when computing OpenCLIP pooled embedding
    const std::string fln_w_name = cfg_.prefix + (cfg_.variant == ClipVariant::ClipL ? "final_layer_norm.weight" : "ln_final.weight");
    const std::string fln_b_name = cfg_.prefix + (cfg_.variant == ClipVariant::ClipL ? "final_layer_norm.bias" : "ln_final.bias");

    if (cfg_.apply_final_ln) {
        if (!load_1d_f32(*archive_, fln_w_name, ln_w, static_cast<size_t>(dim), error) ||
            !load_1d_f32(*archive_, fln_b_name, ln_b, static_cast<size_t>(dim), error)) {
            return false;
        }
        backend_->layer_norm(out.hidden_states.f32_data(), ln_w, ln_b, static_cast<size_t>(seq), static_cast<size_t>(dim), cfg_.layer_norm_eps);
    }

    apply_prompt_weights_norm_preserving(out.hidden_states.f32_data(), chunk.weights, seq, dim);

    if (compute_pooled) {
        if (!load_1d_f32(*archive_, fln_w_name, ln_w, static_cast<size_t>(dim), error) ||
            !load_1d_f32(*archive_, fln_b_name, ln_b, static_cast<size_t>(dim), error)) {
            return false;
        }
        const int eos_pos = std::clamp(chunk.eos_position, 0, seq - 1);
        float* eos_vec = ws.allocate<float>(static_cast<size_t>(dim));
        if (!eos_vec) {
            error = "Failed to allocate EOS pooled buffer";
            return false;
        }
        std::memcpy(eos_vec, x + static_cast<size_t>(eos_pos) * dim, static_cast<size_t>(dim) * sizeof(float));
        backend_->layer_norm(eos_vec, ln_w, ln_b, 1u, static_cast<size_t>(dim), cfg_.layer_norm_eps);

        out.pooled = TensorBuffer(DType::F32, {1, dim});
        auto proj_tv = archive_->find_tensor(cfg_.prefix + "text_projection");
        if (proj_tv && proj_tv->valid() && proj_tv->shape.dims.size() == 2 &&
            proj_tv->shape.dims[0] == dim && proj_tv->shape.dims[1] == dim) {
            float* proj_f32 = ws.allocate<float>(static_cast<size_t>(dim) * static_cast<size_t>(dim));
            if (!proj_f32 || !quant::dequantize_tensor(*proj_tv, proj_f32, static_cast<size_t>(dim) * dim)) {
                error = "Failed to dequantize OpenCLIP text_projection";
                return false;
            }
            // OpenCLIP pooled = x_eos [1, D] @ text_projection [D, D] (non-transposed)
            backend_->matmul(eos_vec, proj_f32, out.pooled.f32_data(), 1u, static_cast<size_t>(dim), static_cast<size_t>(dim), false);
        } else {
            std::memcpy(out.pooled.f32_data(), eos_vec, static_cast<size_t>(dim) * sizeof(float));
        }
    }

    return true;
}

ClipConditioningEncoder::ClipConditioningEncoder(std::shared_ptr<ClipBpeTokenizer> tokenizer,
                                                 std::unique_ptr<ClipTextModel> clip_l,
                                                 std::unique_ptr<ClipTextModel> clip_g)
    : tokenizer_(std::move(tokenizer)),
      clip_l_(std::move(clip_l)),
      clip_g_(std::move(clip_g)),
      arena_(16u * 1024u * 1024u) {}

std::unique_ptr<ClipConditioningEncoder> ClipConditioningEncoder::create_from_archive(
    const WeightArchive& archive,
    IDiffBackend& backend,
    std::shared_ptr<ClipBpeTokenizer> tokenizer,
    std::string& error) {
    if (!tokenizer) {
        tokenizer = std::make_shared<ClipBpeTokenizer>();
    }

    std::string err_l;
    auto clip_l = ClipTextModel::create_auto(archive, backend, ClipVariant::ClipL, err_l);

    std::string err_g;
    auto clip_g = ClipTextModel::create_auto(archive, backend, ClipVariant::OpenClipBigG, err_g);

    if (!clip_l && !clip_g) {
        error = "Archive does not contain CLIP-L or OpenCLIP-bigG weights (" + err_l + "; " + err_g + ")";
        return nullptr;
    }

    return std::make_unique<ClipConditioningEncoder>(std::move(tokenizer), std::move(clip_l), std::move(clip_g));
}

int ClipConditioningEncoder::output_dim() const noexcept {
    int d = 0;
    if (clip_l_) d += clip_l_->config().hidden_size;
    if (clip_g_) d += clip_g_->config().hidden_size;
    return d;
}

bool ClipConditioningEncoder::encode(const std::string& prompt,
                                     Conditioning& out,
                                     std::string& error) {
    if (!tokenizer_ || (!clip_l_ && !clip_g_)) {
        error = "ClipConditioningEncoder is not initialized";
        return false;
    }

    arena_.reset(false);

    if (clip_l_ && clip_g_) {
        // SDXL Dual-CLIP: concatenate [seq, 768] + [seq, 1280] -> [seq, 2048], pooled from OpenCLIP-bigG [1, 1280]
        const int max_len = std::min(clip_l_->config().max_position, clip_g_->config().max_position);
        const auto chunks_l = tokenizer_->encode_weighted(prompt, max_len, clip_l_->config().pad_token_id);
        const auto chunks_g = tokenizer_->encode_weighted(prompt, max_len, clip_g_->config().pad_token_id);

        ClipForwardOutput out_l, out_g;
        if (!clip_l_->forward(chunks_l.front(), out_l, error, false, &arena_)) return false;
        if (!clip_g_->forward(chunks_g.front(), out_g, error, true, &arena_)) return false;

        const int dim_l = clip_l_->config().hidden_size;
        const int dim_g = clip_g_->config().hidden_size;
        const int total_dim = dim_l + dim_g;
        out.context = TensorBuffer(DType::F32, {max_len, total_dim});

        const float* src_l = out_l.hidden_states.f32_data();
        const float* src_g = out_g.hidden_states.f32_data();
        float* dst = out.context.f32_data();
        for (int s = 0; s < max_len; ++s) {
            std::memcpy(dst + static_cast<size_t>(s) * total_dim,
                        src_l + static_cast<size_t>(s) * dim_l,
                        static_cast<size_t>(dim_l) * sizeof(float));
            std::memcpy(dst + static_cast<size_t>(s) * total_dim + dim_l,
                        src_g + static_cast<size_t>(s) * dim_g,
                        static_cast<size_t>(dim_g) * sizeof(float));
        }
        out.pooled = std::move(out_g.pooled);
        return true;
    }

    const ClipTextModel* model = clip_l_ ? clip_l_.get() : clip_g_.get();
    const auto chunks = tokenizer_->encode_weighted(prompt, model->config().max_position, model->config().pad_token_id);
    ClipForwardOutput res;
    if (!model->forward(chunks.front(), res, error, true, &arena_)) {
        return false;
    }
    out.context = std::move(res.hidden_states);
    out.pooled = std::move(res.pooled);
    return true;
}

} // namespace haven_diff
