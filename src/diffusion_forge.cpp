// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/diffusion_forge.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace haven_diff {

namespace {

bool load_1d_f32(const WeightArchive& ar, const std::string& name, std::vector<float>& out, size_t expected, std::string& error) {
    auto tv = ar.find_tensor(name);
    if (!tv || !tv->valid()) {
        error = "Missing DiffusionForge 1D tensor: " + name;
        return false;
    }
    const size_t n = static_cast<size_t>(tv->shape.numel());
    if (n != expected) {
        error = "DiffusionForge tensor " + name + " length mismatch";
        return false;
    }
    out.resize(n);
    if (!quant::dequantize_tensor(*tv, out.data(), out.size())) {
        error = "Failed dequantizing DiffusionForge tensor: " + name;
        return false;
    }
    return true;
}

bool load_2d_row_f32(const WeightArchive& ar, const std::string& name, size_t row, size_t cols, float* dst, std::string& error) {
    auto tv = ar.find_tensor(name);
    if (!tv || !tv->valid()) {
        error = "Missing DiffusionForge embedding tensor: " + name;
        return false;
    }
    const size_t row_bytes = dtype_storage_bytes(tv->dtype, cols);
    const uint8_t* ptr = static_cast<const uint8_t*>(tv->data) + row * row_bytes;
    return quant::dequantize_row(tv->dtype, ptr, dst, cols);
}

int parse_json_int(const std::string& json, const std::string& key, int fallback) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    size_t c = json.find(':', pos + needle.size());
    if (c == std::string::npos) return fallback;
    ++c;
    while (c < json.size() && (json[c] == ' ' || json[c] == '\t' || json[c] == '\n' || json[c] == '\r')) ++c;
    if (c >= json.size()) return fallback;
    char* end = nullptr;
    const long v = std::strtol(json.c_str() + c, &end, 10);
    return (end != json.c_str() + c) ? static_cast<int>(v) : fallback;
}

float parse_json_float(const std::string& json, const std::string& key, float fallback) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    size_t c = json.find(':', pos + needle.size());
    if (c == std::string::npos) return fallback;
    ++c;
    while (c < json.size() && (json[c] == ' ' || json[c] == '\t' || json[c] == '\n' || json[c] == '\r')) ++c;
    if (c >= json.size()) return fallback;
    char* end = nullptr;
    const float v = std::strtof(json.c_str() + c, &end);
    return (end != json.c_str() + c) ? v : fallback;
}

void layer_norm_no_affine(const float* x, float* y, int rows, int d, float eps = 1e-6f) noexcept {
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
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(d) + eps);
        for (int j = 0; j < d; ++j) yr[j] = (xr[j] - mean) * inv;
    }
}

void layer_norm_modulate(const float* x, float* y, int rows, int d, const float* shift, const float* scale, float eps = 1e-6f) noexcept {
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
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(d) + eps);
        for (int j = 0; j < d; ++j) {
            yr[j] = ((xr[j] - mean) * inv) * (1.0f + scale[j]) + shift[j];
        }
    }
}

void apply_head_rmsnorm(float* x, int n_tok, int num_heads, int hd, const float* w) noexcept {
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

void apply_head_rmsnorm_and_rope2d(float* x, int n_tok, int num_heads, int hd, const float* w,
                                   const std::vector<float>& cos_tbl, const std::vector<float>& sin_tbl) noexcept {
    const int d = num_heads * hd;
    const int half = hd / 2;
    for (int t = 0; t < n_tok; ++t) {
        const float* c_row = cos_tbl.data() + static_cast<size_t>(t) * half;
        const float* s_row = sin_tbl.data() + static_cast<size_t>(t) * half;
        for (int h = 0; h < num_heads; ++h) {
            float* p = x + static_cast<size_t>(t) * d + static_cast<size_t>(h) * hd;
            float sq = 0.0f;
            for (int j = 0; j < hd; ++j) sq += p[j] * p[j];
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(hd) + 1e-6f);
            for (int j = 0; j < half; ++j) {
                const float x0 = p[2 * j] * inv * w[2 * j];
                const float x1 = p[2 * j + 1] * inv * w[2 * j + 1];
                p[2 * j]     = x0 * c_row[j] - x1 * s_row[j];
                p[2 * j + 1] = x0 * s_row[j] + x1 * c_row[j];
            }
        }
    }
}

void build_2d_rope_tables(int gh, int gw, int hd, float theta,
                          std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int half = hd / 2;
    const int quarter = half / 2;
    std::vector<float> freqs(static_cast<size_t>(quarter));
    for (int i = 0; i < quarter; ++i) {
        freqs[static_cast<size_t>(i)] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(half));
    }
    const size_t n_tok = static_cast<size_t>(gh) * static_cast<size_t>(gw);
    cos_out.assign(n_tok * static_cast<size_t>(half), 1.0f);
    sin_out.assign(n_tok * static_cast<size_t>(half), 0.0f);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            const size_t off = (static_cast<size_t>(y) * gw + x) * static_cast<size_t>(half);
            for (int i = 0; i < quarter; ++i) {
                const float ay = static_cast<float>(y) * freqs[static_cast<size_t>(i)];
                cos_out[off + i] = std::cos(ay);
                sin_out[off + i] = std::sin(ay);
                const float ax = static_cast<float>(x) * freqs[static_cast<size_t>(i)];
                cos_out[off + quarter + i] = std::cos(ax);
                sin_out[off + quarter + i] = std::sin(ax);
            }
        }
    }
}

void transpose_n_h_d_to_h_n_d(const float* src, float* dst, int n, int h, int d) noexcept {
    for (int hi = 0; hi < h; ++hi) {
        for (int ni = 0; ni < n; ++ni) {
            std::memcpy(dst + (static_cast<size_t>(hi) * n + ni) * d,
                        src + (static_cast<size_t>(ni) * h + hi) * d,
                        static_cast<size_t>(d) * sizeof(float));
        }
    }
}

void transpose_h_n_d_to_n_h_d(const float* src, float* dst, int n, int h, int d) noexcept {
    for (int ni = 0; ni < n; ++ni) {
        for (int hi = 0; hi < h; ++hi) {
            std::memcpy(dst + (static_cast<size_t>(ni) * h + hi) * d,
                        src + (static_cast<size_t>(hi) * n + ni) * d,
                        static_cast<size_t>(d) * sizeof(float));
        }
    }
}

int pick_gn_groups(int ch) noexcept {
    int g = 32;
    while (g > 1 && (ch % g) != 0) g /= 2;
    return std::max(1, g);
}

} // namespace

// ============================================================================
// 1. CleanRoomTokenizer
// ============================================================================

CleanRoomTokenizer::CleanRoomTokenizer() {
    vocab_["<pad>"] = kPadId;
    vocab_["<unk>"] = kUnkId;
    vocab_["<bos>"] = kBosId;
    vocab_["<eos>"] = kEosId;
    const std::string chars = "abcdefghijklmnopqrstuvwxyz0123456789 ,.-_:;!?/()";
    int32_t next_id = 4;
    for (char c : chars) {
        vocab_["@@" + std::string(1, c)] = next_id++;
    }
}

bool CleanRoomTokenizer::load_from_json_string(const std::string& json, std::string& error) {
    // Locate inner "vocab": { ... } if present, otherwise parse top-level object
    size_t pos = 0;
    const size_t vpos = json.find("\"vocab\"");
    if (vpos != std::string::npos) {
        pos = json.find('{', vpos + 7);
    } else {
        pos = json.find('{');
    }
    if (pos == std::string::npos) {
        error = "CleanRoomTokenizer JSON missing vocab object";
        return false;
    }
    ++pos;

    std::unordered_map<std::string, int32_t> loaded;
    auto skip_ws = [&]() {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
    };
    auto read_str = [&](std::string& out) -> bool {
        skip_ws();
        if (pos >= json.size() || json[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < json.size()) {
            char c = json[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < json.size()) {
                char e = json[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    };

    while (pos < json.size()) {
        skip_ws();
        if (pos >= json.size() || json[pos] == '}') break;
        std::string tok;
        if (!read_str(tok)) break;
        skip_ws();
        if (pos >= json.size() || json[pos] != ':') break;
        ++pos;
        skip_ws();
        char* end = nullptr;
        const long id = std::strtol(json.c_str() + pos, &end, 10);
        if (end == json.c_str() + pos) break;
        pos = static_cast<size_t>(end - json.c_str());
        loaded[std::move(tok)] = static_cast<int32_t>(id);
        skip_ws();
        if (pos < json.size() && json[pos] == ',') ++pos;
    }

    if (loaded.empty()) {
        error = "CleanRoomTokenizer parsed zero vocabulary entries";
        return false;
    }
    vocab_ = std::move(loaded);
    return true;
}

bool CleanRoomTokenizer::load_from_file(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "Failed opening CleanRoomTokenizer file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return load_from_json_string(ss.str(), error);
}

void CleanRoomTokenizer::encode(const std::string& text,
                                int max_length,
                                std::vector<int32_t>& out_ids,
                                std::vector<uint8_t>& out_mask) const {
    const int cap = std::max(2, max_length);
    std::vector<int32_t> toks;
    toks.reserve(static_cast<size_t>(cap));
    toks.push_back(kBosId);

    auto is_word = [](unsigned char c) noexcept {
        return std::isalnum(c) || c == '_' || c == '\'';
    };
    auto is_punct = [](char c) noexcept {
        return c == '.' || c == ',' || c == '!' || c == '?' || c == ';' ||
               c == ':' || c == '-' || c == '/' || c == '(' || c == ')';
    };

    size_t i = 0;
    while (i < text.size() && static_cast<int>(toks.size()) < cap - 1) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        std::string piece;
        if (is_word(c)) {
            while (i < text.size() && is_word(static_cast<unsigned char>(text[i]))) {
                piece.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(text[i]))));
                ++i;
            }
        } else if (is_punct(text[i])) {
            piece.push_back(text[i++]);
        } else {
            ++i;
            continue;
        }

        auto it = vocab_.find(piece);
        if (it != vocab_.end()) {
            toks.push_back(it->second);
        } else {
            const size_t lim = std::min<size_t>(piece.size(), 8u);
            for (size_t k = 0; k < lim && static_cast<int>(toks.size()) < cap - 1; ++k) {
                auto cit = vocab_.find("@@" + std::string(1, piece[k]));
                toks.push_back(cit != vocab_.end() ? cit->second : kUnkId);
            }
        }
    }

    toks.push_back(kEosId);
    out_ids.assign(static_cast<size_t>(cap), kPadId);
    out_mask.assign(static_cast<size_t>(cap), 0u);
    for (size_t k = 0; k < toks.size(); ++k) {
        out_ids[k] = toks[k];
        out_mask[k] = 1u;
    }
}

// ============================================================================
// 2. CleanRoomTextEncoder
// ============================================================================

CleanRoomTextEncoder::CleanRoomTextEncoder(const WeightArchive& archive,
                                           IDiffBackend& backend,
                                           std::shared_ptr<CleanRoomTokenizer> tokenizer,
                                           std::string prefix,
                                           int num_heads,
                                           int max_tokens)
    : archive_(&archive),
      backend_(&backend),
      tokenizer_(std::move(tokenizer)),
      prefix_(std::move(prefix)),
      num_heads_(std::max(1, num_heads)),
      max_tokens_(std::max(2, max_tokens)) {
    if (auto te = archive.find_tensor(prefix_ + "token_emb.weight"); te && te->shape.dims.size() == 2) {
        vocab_size_ = static_cast<int>(te->shape.dims[0]);
        hidden_dim_ = static_cast<int>(te->shape.dims[1]);
    }
    if (auto pe = archive.find_tensor(prefix_ + "pos_emb"); pe) {
        if (pe->shape.dims.size() == 3) max_tokens_ = static_cast<int>(pe->shape.dims[1]);
        else if (pe->shape.dims.size() == 2) max_tokens_ = static_cast<int>(pe->shape.dims[0]);
    }
    depth_ = 0;
    while (archive.find_tensor(prefix_ + "encoder.layers." + std::to_string(depth_) + ".norm1.weight").has_value()) {
        ++depth_;
    }
    while (num_heads_ > 1 && (hidden_dim_ % num_heads_) != 0) --num_heads_;
}

std::unique_ptr<CleanRoomTextEncoder> CleanRoomTextEncoder::create_auto(const WeightArchive& archive,
                                                                        IDiffBackend& backend,
                                                                        std::shared_ptr<CleanRoomTokenizer> tokenizer,
                                                                        std::string& error) {
    const char* prefixes[] = {"text_encoder.", ""};
    for (const char* p : prefixes) {
        const std::string pfx(p);
        auto te = archive.find_tensor(pfx + "token_emb.weight");
        auto pe = archive.find_tensor(pfx + "pos_emb");
        if (!te || !pe) continue;

        if (!tokenizer) {
            tokenizer = std::make_shared<CleanRoomTokenizer>();
            auto it = archive.metadata().find("haven_bundle.tokenizer_json");
            if (it != archive.metadata().end()) {
                std::string terr;
                tokenizer->load_from_json_string(it->second, terr);
            }
        }

        int heads = 6;
        int max_tok = 64;
        if (auto it = archive.metadata().find("haven_text.config_json"); it != archive.metadata().end()) {
            heads = parse_json_int(it->second, "num_heads", heads);
            max_tok = parse_json_int(it->second, "max_tokens", max_tok);
        } else if (auto it2 = archive.metadata().find("haven_bundle.config_json"); it2 != archive.metadata().end()) {
            heads = parse_json_int(it2->second, "cleanroom_text_heads", heads);
            max_tok = parse_json_int(it2->second, "max_text_tokens", max_tok);
        } else if (te->shape.dims.size() == 2) {
            const int d = static_cast<int>(te->shape.dims[1]);
            heads = (d % 64 == 0) ? (d / 64) : std::max(1, d / 32);
        }

        return std::make_unique<CleanRoomTextEncoder>(archive, backend, std::move(tokenizer), pfx, heads, max_tok);
    }
    error = "No DiffusionForge CleanRoomTextEncoder tensors found in archive";
    return nullptr;
}

bool CleanRoomTextEncoder::encode(const std::string& prompt, Conditioning& out, std::string& error) {
    if (!archive_ || !backend_ || !tokenizer_) {
        error = "CleanRoomTextEncoder not initialized";
        return false;
    }

    const int T = max_tokens_;
    const int D = hidden_dim_;
    const int H = num_heads_;
    const int HD = D / H;

    // Empty prompt -> zero conditioning with empty mask (matches DiffusionForge CFG dropout)
    if (prompt.empty()) {
        out.context = TensorBuffer(DType::F32, {T, D});
        std::memset(out.context.f32_data(), 0, static_cast<size_t>(T) * D * sizeof(float));
        out.attention_mask.assign(static_cast<size_t>(T), 0u);
        return true;
    }

    std::vector<int32_t> ids;
    std::vector<uint8_t> mask;
    tokenizer_->encode(prompt, T, ids, mask);

    auto pe_tv = archive_->find_tensor(prefix_ + "pos_emb");
    if (!pe_tv) { error = "Missing pos_emb"; return false; }
    std::vector<float> pos_emb(static_cast<size_t>(pe_tv->shape.numel()));
    if (!quant::dequantize_tensor(*pe_tv, pos_emb.data(), pos_emb.size())) {
        error = "Failed dequantizing pos_emb";
        return false;
    }

    std::vector<float> h(static_cast<size_t>(T) * D, 0.0f);
    std::vector<float> row_tmp(static_cast<size_t>(D));
    for (int i = 0; i < T; ++i) {
        const int id = std::clamp(ids[static_cast<size_t>(i)], 0, vocab_size_ - 1);
        if (!load_2d_row_f32(*archive_, prefix_ + "token_emb.weight", static_cast<size_t>(id), static_cast<size_t>(D), row_tmp.data(), error)) {
            return false;
        }
        for (int j = 0; j < D; ++j) {
            h[static_cast<size_t>(i) * D + j] = row_tmp[static_cast<size_t>(j)] + pos_emb[static_cast<size_t>(i) * D + j];
        }
    }

    // Build additive attention mask [T, T]: 0 for valid key, -1e9 for pad key
    std::vector<uint8_t> safe_mask = mask;
    bool any_valid = false;
    for (uint8_t m : safe_mask) if (m) { any_valid = true; break; }
    if (!any_valid && !safe_mask.empty()) safe_mask[0] = 1u;

    std::vector<float> attn_bias(static_cast<size_t>(T) * T, 0.0f);
    for (int qi = 0; qi < T; ++qi) {
        for (int ki = 0; ki < T; ++ki) {
            if (!safe_mask[static_cast<size_t>(ki)]) {
                attn_bias[static_cast<size_t>(qi) * T + ki] = -1e9f;
            }
        }
    }

    std::vector<float> norm(static_cast<size_t>(T) * D);
    std::vector<float> qkv(static_cast<size_t>(T) * 3 * D);
    std::vector<float> q_h(static_cast<size_t>(H) * T * HD);
    std::vector<float> k_h(static_cast<size_t>(H) * T * HD);
    std::vector<float> v_h(static_cast<size_t>(H) * T * HD);
    std::vector<float> o_h(static_cast<size_t>(H) * T * HD);
    std::vector<float> o_flat(static_cast<size_t>(T) * D);
    std::vector<float> proj(static_cast<size_t>(T) * D);
    std::vector<float> ln_w, ln_b;

    for (int l = 0; l < depth_; ++l) {
        const std::string pfx = prefix_ + "encoder.layers." + std::to_string(l);
        if (!load_1d_f32(*archive_, pfx + ".norm1.weight", ln_w, static_cast<size_t>(D), error) ||
            !load_1d_f32(*archive_, pfx + ".norm1.bias", ln_b, static_cast<size_t>(D), error)) {
            return false;
        }
        std::memcpy(norm.data(), h.data(), h.size() * sizeof(float));
        backend_->layer_norm(norm.data(), ln_w.data(), ln_b.data(), T, D, 1e-5f);

        auto in_w = archive_->find_tensor(pfx + ".self_attn.in_proj_weight");
        auto in_b = archive_->find_tensor(pfx + ".self_attn.in_proj_bias");
        if (!in_w || !backend_->linear(norm.data(), *in_w, in_b ? &(*in_b) : nullptr, qkv.data(), T)) {
            error = "CleanRoomTextEncoder self_attn in_proj failed at layer " + std::to_string(l);
            return false;
        }

        for (int ti = 0; ti < T; ++ti) {
            const float* src = qkv.data() + static_cast<size_t>(ti) * 3 * D;
            for (int hi = 0; hi < H; ++hi) {
                std::memcpy(q_h.data() + (static_cast<size_t>(hi) * T + ti) * HD, src + 0 * D + hi * HD, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(k_h.data() + (static_cast<size_t>(hi) * T + ti) * HD, src + 1 * D + hi * HD, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(v_h.data() + (static_cast<size_t>(hi) * T + ti) * HD, src + 2 * D + hi * HD, static_cast<size_t>(HD) * sizeof(float));
            }
        }

        backend_->flash_attention(q_h.data(), k_h.data(), v_h.data(), o_h.data(), H, H, T, T, HD, 0.0f, false, attn_bias.data());
        transpose_h_n_d_to_n_h_d(o_h.data(), o_flat.data(), T, H, HD);

        auto out_w = archive_->find_tensor(pfx + ".self_attn.out_proj.weight");
        auto out_b = archive_->find_tensor(pfx + ".self_attn.out_proj.bias");
        if (!out_w || !backend_->linear(o_flat.data(), *out_w, out_b ? &(*out_b) : nullptr, proj.data(), T)) {
            error = "CleanRoomTextEncoder out_proj failed at layer " + std::to_string(l);
            return false;
        }
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

        if (!load_1d_f32(*archive_, pfx + ".norm2.weight", ln_w, static_cast<size_t>(D), error) ||
            !load_1d_f32(*archive_, pfx + ".norm2.bias", ln_b, static_cast<size_t>(D), error)) {
            return false;
        }
        std::memcpy(norm.data(), h.data(), h.size() * sizeof(float));
        backend_->layer_norm(norm.data(), ln_w.data(), ln_b.data(), T, D, 1e-5f);

        auto l1_w = archive_->find_tensor(pfx + ".linear1.weight");
        auto l1_b = archive_->find_tensor(pfx + ".linear1.bias");
        auto l2_w = archive_->find_tensor(pfx + ".linear2.weight");
        auto l2_b = archive_->find_tensor(pfx + ".linear2.bias");
        if (!l1_w || !l2_w || l1_w->shape.dims.size() != 2) {
            error = "CleanRoomTextEncoder FFN weights missing at layer " + std::to_string(l);
            return false;
        }
        const int ffn_dim = static_cast<int>(l1_w->shape.dims[0]);
        std::vector<float> ff(static_cast<size_t>(T) * ffn_dim);
        if (!backend_->linear(norm.data(), *l1_w, l1_b ? &(*l1_b) : nullptr, ff.data(), T)) return false;
        compute::gelu_inplace_f32(ff.data(), ff.size());
        if (!backend_->linear(ff.data(), *l2_w, l2_b ? &(*l2_b) : nullptr, proj.data(), T)) return false;
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];
    }

    if (!load_1d_f32(*archive_, prefix_ + "final_norm.weight", ln_w, static_cast<size_t>(D), error) ||
        !load_1d_f32(*archive_, prefix_ + "final_norm.bias", ln_b, static_cast<size_t>(D), error)) {
        return false;
    }
    backend_->layer_norm(h.data(), ln_w.data(), ln_b.data(), T, D, 1e-5f);

    out.context = TensorBuffer(DType::F32, {T, D});
    std::memcpy(out.context.f32_data(), h.data(), h.size() * sizeof(float));
    out.attention_mask = std::move(mask);
    return true;
}

// ============================================================================
// 3. HavenDitDenoiser
// ============================================================================

HavenDitDenoiser::HavenDitDenoiser(const WeightArchive& archive,
                                   IDiffBackend& backend,
                                   std::string prefix,
                                   HavenDitConfig cfg)
    : archive_(&archive), backend_(&backend), prefix_(std::move(prefix)), cfg_(cfg) {}

std::unique_ptr<HavenDitDenoiser> HavenDitDenoiser::create_auto(const WeightArchive& archive,
                                                                IDiffBackend& backend,
                                                                std::string& error) {
    const char* prefixes[] = {"dit.", "forge_dit.", ""};
    for (const char* p : prefixes) {
        const std::string pfx(p);
        auto pe = archive.find_tensor(pfx + "patch_embed.weight");
        auto te = archive.find_tensor(pfx + "t_embedder.mlp.0.weight");
        auto qn = archive.find_tensor(pfx + "blocks.0.self_attn.q_norm.weight");
        auto tp = archive.find_tensor(pfx + "text_proj.weight");
        auto wg = archive.find_tensor(pfx + "blocks.0.ffn.w_gate.weight");
        if (!pe || !te || !qn || !tp || !wg) continue;
        if (pe->shape.dims.size() != 2 || tp->shape.dims.size() != 2 || wg->shape.dims.size() != 2) continue;

        HavenDitConfig cfg;
        cfg.hidden_dim = static_cast<int>(pe->shape.dims[0]);
        const int patch_dim = static_cast<int>(pe->shape.dims[1]);
        const int head_dim = static_cast<int>(qn->shape.numel());
        cfg.num_heads = std::max(1, cfg.hidden_dim / std::max(1, head_dim));
        cfg.swiglu_dim = static_cast<int>(wg->shape.dims[0]);
        cfg.text_dim = static_cast<int>(tp->shape.dims[1]);

        cfg.depth = 0;
        while (archive.find_tensor(pfx + "blocks." + std::to_string(cfg.depth) + ".self_attn.q_proj.weight").has_value()) {
            ++cfg.depth;
        }

        // Read metadata overrides if present
        if (auto it = archive.metadata().find("haven_dit.config_json"); it != archive.metadata().end()) {
            cfg.latent_channels = parse_json_int(it->second, "latent_channels", cfg.latent_channels);
            cfg.patch_size = parse_json_int(it->second, "patch_size", cfg.patch_size);
            cfg.rope_theta = parse_json_float(it->second, "rope_theta", cfg.rope_theta);
        } else if (auto it2 = archive.metadata().find("haven_bundle.config_json"); it2 != archive.metadata().end()) {
            cfg.latent_channels = parse_json_int(it2->second, "latent_channels", cfg.latent_channels);
            cfg.patch_size = parse_json_int(it2->second, "patch_size", cfg.patch_size);
            cfg.vae_downsample = parse_json_int(it2->second, "vae_downsample_factor", cfg.vae_downsample);
        }
        if (auto vit = archive.metadata().find("haven_vae.config_json"); vit != archive.metadata().end()) {
            cfg.vae_downsample = parse_json_int(vit->second, "downsample_factor", cfg.vae_downsample);
            cfg.latent_channels = parse_json_int(vit->second, "latent_channels", cfg.latent_channels);
        }
        if (auto pq = archive.find_tensor("vae.post_quant_conv.weight"); pq && pq->shape.dims.size() == 4) {
            cfg.latent_channels = static_cast<int>(pq->shape.dims[1]);
        }
        if (cfg.latent_channels * cfg.patch_size * cfg.patch_size != patch_dim) {
            // Infer patch_size / latent_channels cleanly from patch_dim
            if (patch_dim % 4 == 0) {
                cfg.patch_size = 2;
                cfg.latent_channels = patch_dim / 4;
            } else {
                cfg.patch_size = 1;
                cfg.latent_channels = patch_dim;
            }
        }
        // Detect 8x vs 4x VAE from decoder.19.weight presence (4x ends at decoder.15, 8x ends at decoder.19)
        if (archive.find_tensor("vae.decoder.19.weight").has_value()) {
            cfg.vae_downsample = 8;
        }

        return std::make_unique<HavenDitDenoiser>(archive, backend, pfx, cfg);
    }
    error = "No DiffusionForge HavenDiT tensors found in archive";
    return nullptr;
}

bool HavenDitDenoiser::predict(const TensorBuffer& latent,
                               double timestep,
                               const Conditioning& cond,
                               TensorBuffer& out,
                               std::string& error) {
    if (!archive_ || !backend_) { error = "HavenDitDenoiser not initialized"; return false; }
    if (latent.shape().dims.size() != 4 || latent.shape().dims[0] != 1 || latent.shape().dims[1] != cfg_.latent_channels) {
        error = "HavenDitDenoiser latent shape mismatch";
        return false;
    }

    const int C = cfg_.latent_channels;
    const int P = cfg_.patch_size;
    const int H_lat = static_cast<int>(latent.shape().dims[2]);
    const int W_lat = static_cast<int>(latent.shape().dims[3]);
    if ((H_lat % P) != 0 || (W_lat % P) != 0) {
        error = "HavenDitDenoiser latent H/W must be divisible by patch_size";
        return false;
    }

    const int gh = H_lat / P;
    const int gw = W_lat / P;
    const int n_tok = gh * gw;
    const int patch_dim = C * P * P;
    const int D = cfg_.hidden_dim;
    const int H = cfg_.num_heads;
    const int HD = D / H;
    const int FFN = cfg_.swiglu_dim;

    // 1. Patchify [1, C, H, W] -> [n_tok, C*P*P]
    const float* x_lat = latent.f32_data();
    std::vector<float> patches(static_cast<size_t>(n_tok) * patch_dim);
    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            float* dst = patches.data() + static_cast<size_t>(py * gw + px) * patch_dim;
            int k = 0;
            for (int c = 0; c < C; ++c) {
                const size_t c_off = static_cast<size_t>(c) * H_lat * W_lat;
                for (int dy = 0; dy < P; ++dy) {
                    const size_t r_off = c_off + static_cast<size_t>(py * P + dy) * W_lat + px * P;
                    for (int dx = 0; dx < P; ++dx) {
                        dst[k++] = x_lat[r_off + dx];
                    }
                }
            }
        }
    }

    std::vector<float> h(static_cast<size_t>(n_tok) * D);
    {
        auto w = archive_->find_tensor(prefix_ + "patch_embed.weight");
        auto b = archive_->find_tensor(prefix_ + "patch_embed.bias");
        if (!w || !backend_->linear(patches.data(), *w, b ? &(*b) : nullptr, h.data(), n_tok)) {
            error = "HavenDiT patch_embed failed";
            return false;
        }
    }

    // 2. Sinusoidal Timestep Embedder (t_scaled = timestep if > 1.0 else timestep * 1000.0)
    const float t_scaled = (timestep <= 1.0001) ? static_cast<float>(timestep * 1000.0) : static_cast<float>(timestep);
    std::vector<float> sin_emb(256);
    const float log_max = std::log(10000.0f);
    for (int i = 0; i < 128; ++i) {
        const float freq = std::exp(-log_max * static_cast<float>(i) / 128.0f);
        const float arg = t_scaled * freq;
        sin_emb[static_cast<size_t>(i)] = std::cos(arg);
        sin_emb[static_cast<size_t>(128 + i)] = std::sin(arg);
    }

    std::vector<float> t0(static_cast<size_t>(D)), t_emb(static_cast<size_t>(D)), t_silu(static_cast<size_t>(D));
    {
        auto w0 = archive_->find_tensor(prefix_ + "t_embedder.mlp.0.weight");
        auto b0 = archive_->find_tensor(prefix_ + "t_embedder.mlp.0.bias");
        auto w2 = archive_->find_tensor(prefix_ + "t_embedder.mlp.2.weight");
        auto b2 = archive_->find_tensor(prefix_ + "t_embedder.mlp.2.bias");
        if (!w0 || !w2 ||
            !backend_->linear(sin_emb.data(), *w0, b0 ? &(*b0) : nullptr, t0.data(), 1)) return false;
        for (float& v : t0) v = v / (1.0f + std::exp(-v));
        if (!backend_->linear(t0.data(), *w2, b2 ? &(*b2) : nullptr, t_emb.data(), 1)) return false;
        for (int i = 0; i < D; ++i) t_silu[static_cast<size_t>(i)] = t_emb[static_cast<size_t>(i)] / (1.0f + std::exp(-t_emb[static_cast<size_t>(i)]));
    }

    // 3. Text Projection & Cross-Attention Mask
    if (!cond.context.raw_data() || cond.context.shape().dims.size() != 2) {
        error = "HavenDiT requires 2D conditioning context [n_txt, text_dim]";
        return false;
    }
    const int n_txt = static_cast<int>(cond.context.shape().dims[0]);
    std::vector<float> ctx(static_cast<size_t>(n_txt) * D);
    {
        auto tw = archive_->find_tensor(prefix_ + "text_proj.weight");
        auto tb = archive_->find_tensor(prefix_ + "text_proj.bias");
        if (!tw || !backend_->linear(cond.context.f32_data(), *tw, tb ? &(*tb) : nullptr, ctx.data(), n_txt)) {
            error = "HavenDiT text_proj failed";
            return false;
        }
    }

    std::vector<float> cross_bias;
    const float* cross_bias_ptr = nullptr;
    if (cond.attention_mask.size() == static_cast<size_t>(n_txt)) {
        std::vector<uint8_t> sm = cond.attention_mask;
        bool any_m = false;
        for (uint8_t m : sm) if (m) { any_m = true; break; }
        if (!any_m && !sm.empty()) sm[0] = 1u;
        cross_bias.assign(static_cast<size_t>(n_tok) * n_txt, 0.0f);
        for (int qi = 0; qi < n_tok; ++qi) {
            for (int ki = 0; ki < n_txt; ++ki) {
                if (!sm[static_cast<size_t>(ki)]) {
                    cross_bias[static_cast<size_t>(qi) * n_txt + ki] = -1e9f;
                }
            }
        }
        cross_bias_ptr = cross_bias.data();
    }

    // 4. 2D Axial RoPE tables
    std::vector<float> rope_cos, rope_sin;
    build_2d_rope_tables(gh, gw, HD, cfg_.rope_theta, rope_cos, rope_sin);

    // Scratch buffers reused across all blocks
    std::vector<float> mod(static_cast<size_t>(6 * D));
    std::vector<float> h_norm(static_cast<size_t>(n_tok) * D);
    std::vector<float> q(static_cast<size_t>(n_tok) * D), k(static_cast<size_t>(n_tok) * D), v(static_cast<size_t>(n_tok) * D);
    std::vector<float> q_h(static_cast<size_t>(H) * n_tok * HD), k_h(static_cast<size_t>(H) * n_tok * HD), v_h(static_cast<size_t>(H) * n_tok * HD);
    std::vector<float> o_h(static_cast<size_t>(H) * n_tok * HD), o_flat(static_cast<size_t>(n_tok) * D), proj(static_cast<size_t>(n_tok) * D);
    std::vector<float> ck(static_cast<size_t>(n_txt) * D), cv(static_cast<size_t>(n_txt) * D);
    std::vector<float> ck_h(static_cast<size_t>(H) * n_txt * HD), cv_h(static_cast<size_t>(H) * n_txt * HD);
    std::vector<float> f_gate(static_cast<size_t>(n_tok) * FFN), f_up(static_cast<size_t>(n_tok) * FFN);
    std::vector<float> qn_w, kn_w;

    // 5. Transformer Blocks
    for (int l = 0; l < cfg_.depth; ++l) {
        const std::string pfx = prefix_ + "blocks." + std::to_string(l);
        auto mw = archive_->find_tensor(pfx + ".adaLN_modulation.1.weight");
        auto mb = archive_->find_tensor(pfx + ".adaLN_modulation.1.bias");
        if (!mw || !backend_->linear(t_silu.data(), *mw, mb ? &(*mb) : nullptr, mod.data(), 1)) {
            error = "HavenDiT adaLN_modulation failed at block " + std::to_string(l);
            return false;
        }
        const float* shift_msa = mod.data() + 0 * D;
        const float* scale_msa = mod.data() + 1 * D;
        const float* gate_msa  = mod.data() + 2 * D;
        const float* shift_mlp = mod.data() + 3 * D;
        const float* scale_mlp = mod.data() + 4 * D;
        const float* gate_mlp  = mod.data() + 5 * D;

        // 5a. Self-Attention 2D
        layer_norm_modulate(h.data(), h_norm.data(), n_tok, D, shift_msa, scale_msa, 1e-6f);
        auto sq = archive_->find_tensor(pfx + ".self_attn.q_proj.weight");
        auto sk = archive_->find_tensor(pfx + ".self_attn.k_proj.weight");
        auto sv = archive_->find_tensor(pfx + ".self_attn.v_proj.weight");
        auto so = archive_->find_tensor(pfx + ".self_attn.o_proj.weight");
        if (!sq || !sk || !sv || !so ||
            !load_1d_f32(*archive_, pfx + ".self_attn.q_norm.weight", qn_w, static_cast<size_t>(HD), error) ||
            !load_1d_f32(*archive_, pfx + ".self_attn.k_norm.weight", kn_w, static_cast<size_t>(HD), error)) {
            return false;
        }
        if (!backend_->linear(h_norm.data(), *sq, nullptr, q.data(), n_tok) ||
            !backend_->linear(h_norm.data(), *sk, nullptr, k.data(), n_tok) ||
            !backend_->linear(h_norm.data(), *sv, nullptr, v.data(), n_tok)) return false;

        apply_head_rmsnorm_and_rope2d(q.data(), n_tok, H, HD, qn_w.data(), rope_cos, rope_sin);
        apply_head_rmsnorm_and_rope2d(k.data(), n_tok, H, HD, kn_w.data(), rope_cos, rope_sin);

        transpose_n_h_d_to_h_n_d(q.data(), q_h.data(), n_tok, H, HD);
        transpose_n_h_d_to_h_n_d(k.data(), k_h.data(), n_tok, H, HD);
        transpose_n_h_d_to_h_n_d(v.data(), v_h.data(), n_tok, H, HD);
        backend_->flash_attention(q_h.data(), k_h.data(), v_h.data(), o_h.data(), H, H, n_tok, n_tok, HD, 0.0f, false, nullptr);
        transpose_h_n_d_to_n_h_d(o_h.data(), o_flat.data(), n_tok, H, HD);
        if (!backend_->linear(o_flat.data(), *so, nullptr, proj.data(), n_tok)) return false;
        for (int ti = 0; ti < n_tok; ++ti) {
            for (int j = 0; j < D; ++j) h[static_cast<size_t>(ti) * D + j] += gate_msa[j] * proj[static_cast<size_t>(ti) * D + j];
        }

        // 5b. Cross-Attention with QK-RMSNorm
        layer_norm_no_affine(h.data(), h_norm.data(), n_tok, D, 1e-6f);
        auto cq = archive_->find_tensor(pfx + ".cross_attn.q_proj.weight");
        auto ck_w = archive_->find_tensor(pfx + ".cross_attn.k_proj.weight");
        auto cv_w = archive_->find_tensor(pfx + ".cross_attn.v_proj.weight");
        auto co = archive_->find_tensor(pfx + ".cross_attn.o_proj.weight");
        if (!cq || !ck_w || !cv_w || !co ||
            !load_1d_f32(*archive_, pfx + ".cross_attn.q_norm.weight", qn_w, static_cast<size_t>(HD), error) ||
            !load_1d_f32(*archive_, pfx + ".cross_attn.k_norm.weight", kn_w, static_cast<size_t>(HD), error)) {
            return false;
        }
        if (!backend_->linear(h_norm.data(), *cq, nullptr, q.data(), n_tok) ||
            !backend_->linear(ctx.data(), *ck_w, nullptr, ck.data(), n_txt) ||
            !backend_->linear(ctx.data(), *cv_w, nullptr, cv.data(), n_txt)) return false;

        apply_head_rmsnorm(q.data(), n_tok, H, HD, qn_w.data());
        apply_head_rmsnorm(ck.data(), n_txt, H, HD, kn_w.data());

        transpose_n_h_d_to_h_n_d(q.data(), q_h.data(), n_tok, H, HD);
        transpose_n_h_d_to_h_n_d(ck.data(), ck_h.data(), n_txt, H, HD);
        transpose_n_h_d_to_h_n_d(cv.data(), cv_h.data(), n_txt, H, HD);
        backend_->flash_attention(q_h.data(), ck_h.data(), cv_h.data(), o_h.data(), H, H, n_tok, n_txt, HD, 0.0f, false, cross_bias_ptr);
        transpose_h_n_d_to_n_h_d(o_h.data(), o_flat.data(), n_tok, H, HD);
        if (!backend_->linear(o_flat.data(), *co, nullptr, proj.data(), n_tok)) return false;
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

        // 5c. SwiGLU FFN
        layer_norm_modulate(h.data(), h_norm.data(), n_tok, D, shift_mlp, scale_mlp, 1e-6f);
        auto wg = archive_->find_tensor(pfx + ".ffn.w_gate.weight");
        auto wu = archive_->find_tensor(pfx + ".ffn.w_up.weight");
        auto wd = archive_->find_tensor(pfx + ".ffn.w_down.weight");
        if (!wg || !wu || !wd ||
            !backend_->linear(h_norm.data(), *wg, nullptr, f_gate.data(), n_tok) ||
            !backend_->linear(h_norm.data(), *wu, nullptr, f_up.data(), n_tok)) return false;
        for (size_t i = 0; i < f_gate.size(); ++i) {
            const float g = f_gate[i];
            f_gate[i] = (g / (1.0f + std::exp(-g))) * f_up[i];
        }
        if (!backend_->linear(f_gate.data(), *wd, nullptr, proj.data(), n_tok)) return false;
        for (int ti = 0; ti < n_tok; ++ti) {
            for (int j = 0; j < D; ++j) h[static_cast<size_t>(ti) * D + j] += gate_mlp[j] * proj[static_cast<size_t>(ti) * D + j];
        }
    }

    // 6. FinalLayer + Unpatchify
    std::vector<float> f_mod(static_cast<size_t>(2 * D));
    {
        auto fmw = archive_->find_tensor(prefix_ + "final_layer.adaLN_modulation.1.weight");
        auto fmb = archive_->find_tensor(prefix_ + "final_layer.adaLN_modulation.1.bias");
        auto flw = archive_->find_tensor(prefix_ + "final_layer.linear.weight");
        auto flb = archive_->find_tensor(prefix_ + "final_layer.linear.bias");
        if (!fmw || !flw ||
            !backend_->linear(t_silu.data(), *fmw, fmb ? &(*fmb) : nullptr, f_mod.data(), 1)) return false;
        layer_norm_modulate(h.data(), h_norm.data(), n_tok, D, f_mod.data(), f_mod.data() + D, 1e-6f);
        if (!backend_->linear(h_norm.data(), *flw, flb ? &(*flb) : nullptr, patches.data(), n_tok)) return false;
    }

    out = TensorBuffer(DType::F32, {1, C, H_lat, W_lat});
    float* vel = out.f32_data();
    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            const float* src = patches.data() + static_cast<size_t>(py * gw + px) * patch_dim;
            int k = 0;
            for (int c = 0; c < C; ++c) {
                const size_t c_off = static_cast<size_t>(c) * H_lat * W_lat;
                for (int dy = 0; dy < P; ++dy) {
                    const size_t r_off = c_off + static_cast<size_t>(py * P + dy) * W_lat + px * P;
                    for (int dx = 0; dx < P; ++dx) {
                        vel[r_off + dx] = src[k++];
                    }
                }
            }
        }
    }
    return true;
}

// ============================================================================
// 4. CleanRoomVaeDecoder & CleanRoomVaeEncoder
// ============================================================================

CleanRoomVaeDecoder::CleanRoomVaeDecoder(const WeightArchive& archive,
                                         IDiffBackend& backend,
                                         std::string prefix,
                                         int latent_channels,
                                         int base_channels,
                                         int downsample_factor,
                                         float scaling_factor)
    : archive_(&archive),
      backend_(&backend),
      prefix_(std::move(prefix)),
      latent_channels_(latent_channels),
      base_channels_(base_channels),
      downsample_factor_(downsample_factor),
      scaling_factor_(scaling_factor),
      arena_(16u * 1024u * 1024u) {}

std::unique_ptr<CleanRoomVaeDecoder> CleanRoomVaeDecoder::create_auto(const WeightArchive& archive,
                                                                      IDiffBackend& backend,
                                                                      std::string& error) {
    const char* prefixes[] = {"vae.", ""};
    for (const char* p : prefixes) {
        const std::string pfx(p);
        auto pq = archive.find_tensor(pfx + "post_quant_conv.weight");
        auto d0 = archive.find_tensor(pfx + "decoder.0.conv1.weight");
        auto d1 = archive.find_tensor(pfx + "decoder.1.qkv.weight");
        if (!pq || !d0 || !d1 || pq->shape.dims.size() != 4) continue;

        const int lat_ch = static_cast<int>(pq->shape.dims[1]);
        const int mid_ch = static_cast<int>(pq->shape.dims[0]);
        const int base_ch = std::max(1, mid_ch / 4);
        int down = archive.find_tensor(pfx + "decoder.19.weight").has_value() ? 8 : 4;
        float sf = 1.0f;

        if (auto it = archive.metadata().find("haven_vae.config_json"); it != archive.metadata().end()) {
            down = parse_json_int(it->second, "downsample_factor", down);
            sf = parse_json_float(it->second, "scaling_factor", sf);
        }
        if (auto it2 = archive.metadata().find("haven_vae.scaling_factor"); it2 != archive.metadata().end()) {
            sf = std::strtof(it2->second.c_str(), nullptr);
            if (!(sf > 1e-6f)) sf = 1.0f;
        }

        return std::make_unique<CleanRoomVaeDecoder>(archive, backend, pfx, lat_ch, base_ch, down, sf);
    }
    error = "No DiffusionForge CleanRoomVAE decoder tensors found in archive";
    return nullptr;
}

bool CleanRoomVaeDecoder::run_resblock(const std::string& pfx, const float* in, float* out, int in_ch, int out_ch, int h, int w, std::string& error) {
    const size_t in_n = static_cast<size_t>(in_ch) * h * w;
    const size_t out_n = static_cast<size_t>(out_ch) * h * w;
    std::vector<float> h1(in_n), h2(out_n), nw, nb;
    if (!load_1d_f32(*archive_, pfx + ".norm1.weight", nw, static_cast<size_t>(in_ch), error) ||
        !load_1d_f32(*archive_, pfx + ".norm1.bias", nb, static_cast<size_t>(in_ch), error)) return false;
    std::memcpy(h1.data(), in, in_n * sizeof(float));
    backend_->group_norm(h1.data(), nw.data(), nb.data(), in_ch, h, w, pick_gn_groups(in_ch), 1e-6f, true);

    auto c1w = archive_->find_tensor(pfx + ".conv1.weight");
    auto c1b = archive_->find_tensor(pfx + ".conv1.bias");
    if (!c1w || !backend_->conv2d_nchw(h1.data(), *c1w, c1b ? &(*c1b) : nullptr, h2.data(), in_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) return false;

    if (!load_1d_f32(*archive_, pfx + ".norm2.weight", nw, static_cast<size_t>(out_ch), error) ||
        !load_1d_f32(*archive_, pfx + ".norm2.bias", nb, static_cast<size_t>(out_ch), error)) return false;
    backend_->group_norm(h2.data(), nw.data(), nb.data(), out_ch, h, w, pick_gn_groups(out_ch), 1e-6f, true);

    auto c2w = archive_->find_tensor(pfx + ".conv2.weight");
    auto c2b = archive_->find_tensor(pfx + ".conv2.bias");
    if (!c2w || !backend_->conv2d_nchw(h2.data(), *c2w, c2b ? &(*c2b) : nullptr, out, out_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) return false;

    if (in_ch != out_ch) {
        auto sw = archive_->find_tensor(pfx + ".skip.weight");
        auto sb = archive_->find_tensor(pfx + ".skip.bias");
        if (!sw || !backend_->conv2d_nchw(in, *sw, sb ? &(*sb) : nullptr, h2.data(), in_ch, h, w, out_ch, 1, 1, 1, 0, &arena_)) return false;
        for (size_t i = 0; i < out_n; ++i) out[i] += h2[i];
    } else {
        for (size_t i = 0; i < out_n; ++i) out[i] += in[i];
    }
    return true;
}

bool CleanRoomVaeDecoder::run_mid_attention(const std::string& pfx, const float* in, float* out, int ch, int h, int w, std::string& error) {
    const size_t hw = static_cast<size_t>(h) * w;
    const size_t tot = static_cast<size_t>(ch) * hw;
    std::vector<float> xn(tot), qkv(3 * tot), q(tot), k(tot), v(tot), o_sc(tot), o_cs(tot), nw, nb;
    if (!load_1d_f32(*archive_, pfx + ".norm.weight", nw, static_cast<size_t>(ch), error) ||
        !load_1d_f32(*archive_, pfx + ".norm.bias", nb, static_cast<size_t>(ch), error)) return false;
    std::memcpy(xn.data(), in, tot * sizeof(float));
    backend_->group_norm(xn.data(), nw.data(), nb.data(), ch, h, w, pick_gn_groups(ch), 1e-6f, false);

    auto qkvw = archive_->find_tensor(pfx + ".qkv.weight");
    auto qkvb = archive_->find_tensor(pfx + ".qkv.bias");
    auto pw = archive_->find_tensor(pfx + ".proj.weight");
    auto pb = archive_->find_tensor(pfx + ".proj.bias");
    if (!qkvw || !pw || !backend_->conv2d_nchw(xn.data(), *qkvw, qkvb ? &(*qkvb) : nullptr, qkv.data(), ch, h, w, ch * 3, 1, 1, 1, 0, &arena_)) return false;

    for (int c = 0; c < ch; ++c) {
        for (size_t i = 0; i < hw; ++i) {
            q[i * ch + c] = qkv[(0 * ch + c) * hw + i];
            k[i * ch + c] = qkv[(1 * ch + c) * hw + i];
            v[i * ch + c] = qkv[(2 * ch + c) * hw + i];
        }
    }
    backend_->flash_attention(q.data(), k.data(), v.data(), o_sc.data(), 1, 1, static_cast<int>(hw), static_cast<int>(hw), ch, 0.0f, false, nullptr);
    for (size_t i = 0; i < hw; ++i) {
        for (int c = 0; c < ch; ++c) o_cs[c * hw + i] = o_sc[i * ch + c];
    }
    if (!backend_->conv2d_nchw(o_cs.data(), *pw, pb ? &(*pb) : nullptr, out, ch, h, w, ch, 1, 1, 1, 0, &arena_)) return false;
    for (size_t i = 0; i < tot; ++i) out[i] += in[i];
    return true;
}

bool CleanRoomVaeDecoder::decode(const TensorBuffer& latent, ImageRgb8& out_image, std::string& error) {
    if (latent.shape().dims.size() != 4 || latent.shape().dims[0] != 1 || latent.shape().dims[1] != latent_channels_) {
        error = "CleanRoomVaeDecoder latent shape mismatch";
        return false;
    }
    int h = static_cast<int>(latent.shape().dims[2]);
    int w = static_cast<int>(latent.shape().dims[3]);
    const size_t lat_n = static_cast<size_t>(latent_channels_) * h * w;

    std::vector<float> z(lat_n);
    const float inv_s = 1.0f / std::max(1e-6f, scaling_factor_);
    for (size_t i = 0; i < lat_n; ++i) z[i] = latent.f32_data()[i] * inv_s;

    const std::vector<int> rev_mults = (downsample_factor_ == 4) ? std::vector<int>{4, 2, 1} : std::vector<int>{4, 4, 2, 1};
    int ch = base_channels_ * rev_mults[0];
    arena_.reset(false);

    auto pqw = archive_->find_tensor(prefix_ + "post_quant_conv.weight");
    auto pqb = archive_->find_tensor(prefix_ + "post_quant_conv.bias");
    if (!pqw) { error = "Missing post_quant_conv.weight"; return false; }
    std::vector<float> cur(static_cast<size_t>(ch) * h * w), nxt;
    if (!backend_->conv2d_nchw(z.data(), *pqw, pqb ? &(*pqb) : nullptr, cur.data(), latent_channels_, h, w, ch, 1, 1, 1, 0, &arena_)) return false;

    int idx = 0;
    nxt.resize(cur.size());
    if (!run_resblock(prefix_ + "decoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, ch, h, w, error)) return false;
    cur.swap(nxt);
    if (!run_mid_attention(prefix_ + "decoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, h, w, error)) return false;
    cur.swap(nxt);
    if (!run_resblock(prefix_ + "decoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, ch, h, w, error)) return false;
    cur.swap(nxt);

    for (size_t s = 0; s < rev_mults.size(); ++s) {
        const int out_ch = base_channels_ * rev_mults[s];
        nxt.resize(static_cast<size_t>(out_ch) * h * w);
        if (!run_resblock(prefix_ + "decoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, out_ch, h, w, error)) return false;
        ch = out_ch;
        cur.swap(nxt);

        nxt.resize(static_cast<size_t>(ch) * h * w);
        if (!run_resblock(prefix_ + "decoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, ch, h, w, error)) return false;
        cur.swap(nxt);

        if (s + 1 < rev_mults.size()) {
            ++idx; // nn.Upsample (parameterless)
            const int nh = h * 2, nw = w * 2;
            std::vector<float> up(static_cast<size_t>(ch) * nh * nw);
            backend_->upsample_nearest2x(cur.data(), up.data(), ch, h, w);
            h = nh; w = nw;
            auto uw = archive_->find_tensor(prefix_ + "decoder." + std::to_string(idx) + ".weight");
            auto ub = archive_->find_tensor(prefix_ + "decoder." + std::to_string(idx) + ".bias");
            ++idx;
            nxt.resize(up.size());
            if (!uw || !backend_->conv2d_nchw(up.data(), *uw, ub ? &(*ub) : nullptr, nxt.data(), ch, h, w, ch, 3, 3, 1, 1, &arena_)) return false;
            cur.swap(nxt);
        }
    }

    std::vector<float> nw, nb;
    if (!load_1d_f32(*archive_, prefix_ + "decoder." + std::to_string(idx) + ".weight", nw, static_cast<size_t>(ch), error) ||
        !load_1d_f32(*archive_, prefix_ + "decoder." + std::to_string(idx) + ".bias", nb, static_cast<size_t>(ch), error)) return false;
    idx += 2; // GroupNorm + SiLU
    backend_->group_norm(cur.data(), nw.data(), nb.data(), ch, h, w, pick_gn_groups(ch), 1e-6f, true);

    auto cw = archive_->find_tensor(prefix_ + "decoder." + std::to_string(idx) + ".weight");
    auto cb = archive_->find_tensor(prefix_ + "decoder." + std::to_string(idx) + ".bias");
    const size_t hw = static_cast<size_t>(h) * w;
    std::vector<float> rgb(3u * hw);
    if (!cw || !backend_->conv2d_nchw(cur.data(), *cw, cb ? &(*cb) : nullptr, rgb.data(), ch, h, w, 3, 3, 3, 1, 1, &arena_)) return false;

    out_image.width = w;
    out_image.height = h;
    out_image.pixels.resize(3u * hw);
    for (size_t i = 0; i < hw; ++i) {
        out_image.pixels[i * 3 + 0] = static_cast<uint8_t>(std::clamp((std::clamp(rgb[0 * hw + i], -1.0f, 1.0f) + 1.0f) * 127.5f, 0.0f, 255.0f) + 0.5f);
        out_image.pixels[i * 3 + 1] = static_cast<uint8_t>(std::clamp((std::clamp(rgb[1 * hw + i], -1.0f, 1.0f) + 1.0f) * 127.5f, 0.0f, 255.0f) + 0.5f);
        out_image.pixels[i * 3 + 2] = static_cast<uint8_t>(std::clamp((std::clamp(rgb[2 * hw + i], -1.0f, 1.0f) + 1.0f) * 127.5f, 0.0f, 255.0f) + 0.5f);
    }
    return true;
}

CleanRoomVaeEncoder::CleanRoomVaeEncoder(const WeightArchive& archive,
                                         IDiffBackend& backend,
                                         std::string prefix,
                                         int latent_channels,
                                         int base_channels,
                                         int downsample_factor,
                                         float scaling_factor)
    : archive_(&archive),
      backend_(&backend),
      prefix_(std::move(prefix)),
      latent_channels_(latent_channels),
      base_channels_(base_channels),
      downsample_factor_(downsample_factor),
      scaling_factor_(scaling_factor),
      arena_(16u * 1024u * 1024u) {}

std::unique_ptr<CleanRoomVaeEncoder> CleanRoomVaeEncoder::create_auto(const WeightArchive& archive,
                                                                      IDiffBackend& backend,
                                                                      std::string& error) {
    const char* prefixes[] = {"vae.", ""};
    for (const char* p : prefixes) {
        const std::string pfx(p);
        auto e0 = archive.find_tensor(pfx + "encoder.0.weight");
        auto qc = archive.find_tensor(pfx + "quant_conv.weight");
        if (!e0 || !qc || e0->shape.dims.size() != 4 || qc->shape.dims.size() != 4) continue;

        const int base_ch = static_cast<int>(e0->shape.dims[0]);
        const int lat_ch = std::max(1, static_cast<int>(qc->shape.dims[0]) / 2);
        int down = archive.find_tensor(pfx + "encoder.15.weight").has_value() ? 8 : 4;
        float sf = 1.0f;
        if (auto it = archive.metadata().find("haven_vae.config_json"); it != archive.metadata().end()) {
            down = parse_json_int(it->second, "downsample_factor", down);
            sf = parse_json_float(it->second, "scaling_factor", sf);
        }
        if (auto it2 = archive.metadata().find("haven_vae.scaling_factor"); it2 != archive.metadata().end()) {
            sf = std::strtof(it2->second.c_str(), nullptr);
            if (!(sf > 1e-6f)) sf = 1.0f;
        }
        return std::make_unique<CleanRoomVaeEncoder>(archive, backend, pfx, lat_ch, base_ch, down, sf);
    }
    error = "No DiffusionForge CleanRoomVAE encoder tensors found in archive";
    return nullptr;
}

bool CleanRoomVaeEncoder::run_resblock(const std::string& pfx, const float* in, float* out, int in_ch, int out_ch, int h, int w, std::string& error) {
    const size_t in_n = static_cast<size_t>(in_ch) * h * w;
    const size_t out_n = static_cast<size_t>(out_ch) * h * w;
    std::vector<float> h1(in_n), h2(out_n), nw, nb;
    if (!load_1d_f32(*archive_, pfx + ".norm1.weight", nw, static_cast<size_t>(in_ch), error) ||
        !load_1d_f32(*archive_, pfx + ".norm1.bias", nb, static_cast<size_t>(in_ch), error)) return false;
    std::memcpy(h1.data(), in, in_n * sizeof(float));
    backend_->group_norm(h1.data(), nw.data(), nb.data(), in_ch, h, w, pick_gn_groups(in_ch), 1e-6f, true);

    auto c1w = archive_->find_tensor(pfx + ".conv1.weight");
    auto c1b = archive_->find_tensor(pfx + ".conv1.bias");
    if (!c1w || !backend_->conv2d_nchw(h1.data(), *c1w, c1b ? &(*c1b) : nullptr, h2.data(), in_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) return false;

    if (!load_1d_f32(*archive_, pfx + ".norm2.weight", nw, static_cast<size_t>(out_ch), error) ||
        !load_1d_f32(*archive_, pfx + ".norm2.bias", nb, static_cast<size_t>(out_ch), error)) return false;
    backend_->group_norm(h2.data(), nw.data(), nb.data(), out_ch, h, w, pick_gn_groups(out_ch), 1e-6f, true);

    auto c2w = archive_->find_tensor(pfx + ".conv2.weight");
    auto c2b = archive_->find_tensor(pfx + ".conv2.bias");
    if (!c2w || !backend_->conv2d_nchw(h2.data(), *c2w, c2b ? &(*c2b) : nullptr, out, out_ch, h, w, out_ch, 3, 3, 1, 1, &arena_)) return false;

    if (in_ch != out_ch) {
        auto sw = archive_->find_tensor(pfx + ".skip.weight");
        auto sb = archive_->find_tensor(pfx + ".skip.bias");
        if (!sw || !backend_->conv2d_nchw(in, *sw, sb ? &(*sb) : nullptr, h2.data(), in_ch, h, w, out_ch, 1, 1, 1, 0, &arena_)) return false;
        for (size_t i = 0; i < out_n; ++i) out[i] += h2[i];
    } else {
        for (size_t i = 0; i < out_n; ++i) out[i] += in[i];
    }
    return true;
}

bool CleanRoomVaeEncoder::run_mid_attention(const std::string& pfx, const float* in, float* out, int ch, int h, int w, std::string& error) {
    const size_t hw = static_cast<size_t>(h) * w;
    const size_t tot = static_cast<size_t>(ch) * hw;
    std::vector<float> xn(tot), qkv(3 * tot), q(tot), k(tot), v(tot), o_sc(tot), o_cs(tot), nw, nb;
    if (!load_1d_f32(*archive_, pfx + ".norm.weight", nw, static_cast<size_t>(ch), error) ||
        !load_1d_f32(*archive_, pfx + ".norm.bias", nb, static_cast<size_t>(ch), error)) return false;
    std::memcpy(xn.data(), in, tot * sizeof(float));
    backend_->group_norm(xn.data(), nw.data(), nb.data(), ch, h, w, pick_gn_groups(ch), 1e-6f, false);

    auto qkvw = archive_->find_tensor(pfx + ".qkv.weight");
    auto qkvb = archive_->find_tensor(pfx + ".qkv.bias");
    auto pw = archive_->find_tensor(pfx + ".proj.weight");
    auto pb = archive_->find_tensor(pfx + ".proj.bias");
    if (!qkvw || !pw || !backend_->conv2d_nchw(xn.data(), *qkvw, qkvb ? &(*qkvb) : nullptr, qkv.data(), ch, h, w, ch * 3, 1, 1, 1, 0, &arena_)) return false;

    for (int c = 0; c < ch; ++c) {
        for (size_t i = 0; i < hw; ++i) {
            q[i * ch + c] = qkv[(0 * ch + c) * hw + i];
            k[i * ch + c] = qkv[(1 * ch + c) * hw + i];
            v[i * ch + c] = qkv[(2 * ch + c) * hw + i];
        }
    }
    backend_->flash_attention(q.data(), k.data(), v.data(), o_sc.data(), 1, 1, static_cast<int>(hw), static_cast<int>(hw), ch, 0.0f, false, nullptr);
    for (size_t i = 0; i < hw; ++i) {
        for (int c = 0; c < ch; ++c) o_cs[c * hw + i] = o_sc[i * ch + c];
    }
    if (!backend_->conv2d_nchw(o_cs.data(), *pw, pb ? &(*pb) : nullptr, out, ch, h, w, ch, 1, 1, 1, 0, &arena_)) return false;
    for (size_t i = 0; i < tot; ++i) out[i] += in[i];
    return true;
}

bool CleanRoomVaeEncoder::encode(const ImageRgb8& image, TensorBuffer& out_latent, std::string& error) {
    if (!image.valid()) { error = "Invalid image for CleanRoomVaeEncoder"; return false; }
    int h = image.height;
    int w = image.width;
    const size_t hw = static_cast<size_t>(h) * w;
    std::vector<float> cur(3u * hw);
    for (size_t i = 0; i < hw; ++i) {
        cur[0 * hw + i] = static_cast<float>(image.pixels[i * 3 + 0]) * (2.0f / 255.0f) - 1.0f;
        cur[1 * hw + i] = static_cast<float>(image.pixels[i * 3 + 1]) * (2.0f / 255.0f) - 1.0f;
        cur[2 * hw + i] = static_cast<float>(image.pixels[i * 3 + 2]) * (2.0f / 255.0f) - 1.0f;
    }

    arena_.reset(false);
    int idx = 0;
    auto c0w = archive_->find_tensor(prefix_ + "encoder.0.weight");
    auto c0b = archive_->find_tensor(prefix_ + "encoder.0.bias");
    ++idx;
    int ch = base_channels_;
    std::vector<float> nxt(static_cast<size_t>(ch) * hw);
    if (!c0w || !backend_->conv2d_nchw(cur.data(), *c0w, c0b ? &(*c0b) : nullptr, nxt.data(), 3, h, w, ch, 3, 3, 1, 1, &arena_)) return false;
    cur.swap(nxt);

    const std::vector<int> mults = (downsample_factor_ == 4) ? std::vector<int>{1, 2, 4} : std::vector<int>{1, 2, 4, 4};
    for (size_t s = 0; s < mults.size(); ++s) {
        const int out_ch = base_channels_ * mults[s];
        nxt.resize(static_cast<size_t>(out_ch) * h * w);
        if (!run_resblock(prefix_ + "encoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, out_ch, h, w, error)) return false;
        ch = out_ch;
        cur.swap(nxt);

        nxt.resize(static_cast<size_t>(ch) * h * w);
        if (!run_resblock(prefix_ + "encoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, ch, h, w, error)) return false;
        cur.swap(nxt);

        if (s + 1 < mults.size()) {
            auto dw = archive_->find_tensor(prefix_ + "encoder." + std::to_string(idx) + ".weight");
            auto db = archive_->find_tensor(prefix_ + "encoder." + std::to_string(idx) + ".bias");
            ++idx;
            const int nh = (h + 1) / 2, nw = (w + 1) / 2;
            nxt.resize(static_cast<size_t>(ch) * nh * nw);
            if (!dw || !backend_->conv2d_nchw(cur.data(), *dw, db ? &(*db) : nullptr, nxt.data(), ch, h, w, ch, 3, 3, 2, 1, &arena_)) return false;
            h = nh; w = nw;
            cur.swap(nxt);
        }
    }

    nxt.resize(cur.size());
    if (!run_resblock(prefix_ + "encoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, ch, h, w, error)) return false;
    cur.swap(nxt);
    if (!run_mid_attention(prefix_ + "encoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, h, w, error)) return false;
    cur.swap(nxt);
    if (!run_resblock(prefix_ + "encoder." + std::to_string(idx++), cur.data(), nxt.data(), ch, ch, h, w, error)) return false;
    cur.swap(nxt);

    std::vector<float> nw, nb;
    if (!load_1d_f32(*archive_, prefix_ + "encoder." + std::to_string(idx) + ".weight", nw, static_cast<size_t>(ch), error) ||
        !load_1d_f32(*archive_, prefix_ + "encoder." + std::to_string(idx) + ".bias", nb, static_cast<size_t>(ch), error)) return false;
    backend_->group_norm(cur.data(), nw.data(), nb.data(), ch, h, w, pick_gn_groups(ch), 1e-6f, true);

    auto qcw = archive_->find_tensor(prefix_ + "quant_conv.weight");
    auto qcb = archive_->find_tensor(prefix_ + "quant_conv.bias");
    const int mom_ch = latent_channels_ * 2;
    std::vector<float> moments(static_cast<size_t>(mom_ch) * h * w);
    if (!qcw || !backend_->conv2d_nchw(cur.data(), *qcw, qcb ? &(*qcb) : nullptr, moments.data(), ch, h, w, mom_ch, 1, 1, 1, 0, &arena_)) return false;

    out_latent = TensorBuffer(DType::F32, {1, latent_channels_, h, w});
    const size_t lat_n = static_cast<size_t>(latent_channels_) * h * w;
    for (size_t i = 0; i < lat_n; ++i) {
        out_latent.f32_data()[i] = moments[i] * scaling_factor_;
    }
    return true;
}

} // namespace haven_diff
