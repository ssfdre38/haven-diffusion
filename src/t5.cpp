// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/t5.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/quant.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace haven_diff {

namespace {

bool read_varint(const uint8_t* data, size_t len, size_t& pos, uint64_t& out) noexcept {
    out = 0;
    int shift = 0;
    while (pos < len && shift < 64) {
        const uint8_t b = data[pos++];
        out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
    }
    return false;
}

bool skip_proto_field(const uint8_t* data, size_t len, size_t& pos, uint32_t wire_type) noexcept {
    uint64_t v = 0;
    switch (wire_type) {
        case 0: return read_varint(data, len, pos, v);
        case 1: if (pos + 8 > len) return false; pos += 8; return true;
        case 2:
            if (!read_varint(data, len, pos, v) || pos + v > len) return false;
            pos += static_cast<size_t>(v);
            return true;
        case 5: if (pos + 4 > len) return false; pos += 4; return true;
        default: return false;
    }
}

int compute_t5_rel_bucket(int rel_pos, int num_buckets, int max_distance) noexcept {
    int bucket = 0;
    const int half = num_buckets / 2;
    int n = rel_pos;
    if (n > 0) {
        bucket += half;
    } else {
        n = -n;
    }
    const int max_exact = half / 2;
    if (n < max_exact) {
        bucket += n;
    } else {
        const float ratio = std::log(static_cast<float>(n) / static_cast<float>(max_exact)) /
                            std::log(static_cast<float>(max_distance) / static_cast<float>(max_exact));
        const int val = max_exact + static_cast<int>(ratio * static_cast<float>(half - max_exact));
        bucket += std::min(val, half - 1);
    }
    return std::clamp(bucket, 0, num_buckets - 1);
}

void gelu_new_inplace(float* x, size_t n) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

bool load_t5_1d(const WeightArchive& ar, const std::string& name, std::vector<float>& out, size_t expected, std::string& error) {
    auto tv = ar.find_tensor(name);
    if (!tv || !tv->valid()) {
        error = "Missing T5 1D tensor: " + name;
        return false;
    }
    if (static_cast<size_t>(tv->shape.numel()) != expected) {
        error = "T5 1D tensor size mismatch: " + name;
        return false;
    }
    out.resize(expected);
    return quant::dequantize_tensor(*tv, out.data(), out.size());
}

void transpose_s_h_d_to_h_s_d(const float* src, float* dst, int s, int h, int d) noexcept {
    for (int hi = 0; hi < h; ++hi) {
        for (int si = 0; si < s; ++si) {
            std::memcpy(dst + (static_cast<size_t>(hi) * s + si) * d,
                        src + (static_cast<size_t>(si) * h + hi) * d,
                        static_cast<size_t>(d) * sizeof(float));
        }
    }
}

void transpose_h_s_d_to_s_h_d(const float* src, float* dst, int s, int h, int d) noexcept {
    for (int si = 0; si < s; ++si) {
        for (int hi = 0; hi < h; ++hi) {
            std::memcpy(dst + (static_cast<size_t>(si) * h + hi) * d,
                        src + (static_cast<size_t>(hi) * s + si) * d,
                        static_cast<size_t>(d) * sizeof(float));
        }
    }
}

} // namespace

// ============================================================================
// T5SentencePieceTokenizer (Clean-Room Protobuf + JSON + Viterbi Unigram DP)
// ============================================================================

T5SentencePieceTokenizer::T5SentencePieceTokenizer() {
    add_piece("<pad>", 0.0f, kPadId);
    add_piece("</s>", 0.0f, kEosId);
    add_piece("<unk>", -10.0f, kUnkId);
}

void T5SentencePieceTokenizer::add_piece(const std::string& piece, float score, int32_t explicit_id) {
    const int32_t id = (explicit_id >= 0) ? explicit_id : static_cast<int32_t>(id_to_piece_.size());
    if (static_cast<size_t>(id) >= id_to_piece_.size()) {
        id_to_piece_.resize(static_cast<size_t>(id) + 1);
        id_to_score_.resize(static_cast<size_t>(id) + 1, -100.0f);
    }
    id_to_piece_[static_cast<size_t>(id)] = piece;
    id_to_score_[static_cast<size_t>(id)] = score;
    if (!piece.empty()) {
        piece_to_id_[piece] = id;
        if (piece.size() > max_piece_len_) max_piece_len_ = piece.size();
    }
}

bool T5SentencePieceTokenizer::load_from_spiece_bytes(const uint8_t* data, size_t len, std::string& error) {
    if (!data || len == 0) {
        error = "Empty spiece.model payload";
        return false;
    }

    id_to_piece_.clear();
    id_to_score_.clear();
    piece_to_id_.clear();
    max_piece_len_ = 1;

    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!read_varint(data, len, pos, tag)) {
            error = "Corrupt protobuf tag in spiece.model";
            return false;
        }
        const uint32_t field_no = static_cast<uint32_t>(tag >> 3);
        const uint32_t wire_type = static_cast<uint32_t>(tag & 0x7u);

        if (field_no == 1 && wire_type == 2) {
            uint64_t msg_len = 0;
            if (!read_varint(data, len, pos, msg_len) || pos + msg_len > len) {
                error = "Truncated SentencePiece message in spiece.model";
                return false;
            }
            const size_t msg_end = pos + static_cast<size_t>(msg_len);
            std::string piece;
            float score = 0.0f;
            while (pos < msg_end) {
                uint64_t ftag = 0;
                if (!read_varint(data, msg_end, pos, ftag)) break;
                const uint32_t fno = static_cast<uint32_t>(ftag >> 3);
                const uint32_t fwt = static_cast<uint32_t>(ftag & 0x7u);
                if (fno == 1 && fwt == 2) {
                    uint64_t slen = 0;
                    if (!read_varint(data, msg_end, pos, slen) || pos + slen > msg_end) break;
                    piece.assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(slen));
                    pos += static_cast<size_t>(slen);
                } else if (fno == 2 && fwt == 5 && pos + 4 <= msg_end) {
                    std::memcpy(&score, data + pos, 4);
                    pos += 4;
                } else {
                    if (!skip_proto_field(data, msg_end, pos, fwt)) break;
                }
            }
            pos = msg_end;
            add_piece(piece, score);
        } else {
            if (!skip_proto_field(data, len, pos, wire_type)) {
                error = "Unsupported protobuf field in spiece.model";
                return false;
            }
        }
    }

    if (id_to_piece_.size() < 3) {
        error = "spiece.model contained fewer than 3 pieces";
        return false;
    }
    return true;
}

bool T5SentencePieceTokenizer::load_from_spiece_model(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "Failed opening spiece.model: " + path;
        return false;
    }
    const std::streamsize sz = in.tellg();
    if (sz <= 0) { error = "Empty spiece.model: " + path; return false; }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        error = "Failed reading spiece.model";
        return false;
    }
    return load_from_spiece_bytes(buf.data(), buf.size(), error);
}

bool T5SentencePieceTokenizer::load_from_tokenizer_json(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { error = "Failed opening T5 tokenizer.json: " + path; return false; }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json = ss.str();

    const size_t vpos = json.find("\"vocab\"");
    if (vpos == std::string::npos) { error = "T5 tokenizer.json missing vocab array"; return false; }
    size_t pos = json.find('[', vpos + 7);
    if (pos == std::string::npos) { error = "T5 tokenizer.json malformed vocab"; return false; }
    ++pos;

    id_to_piece_.clear();
    id_to_score_.clear();
    piece_to_id_.clear();
    max_piece_len_ = 1;

    auto skip_ws = [&]() {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
    };
    while (pos < json.size()) {
        skip_ws();
        if (pos >= json.size() || json[pos] == ']') break;
        if (json[pos] != '[') { ++pos; continue; }
        ++pos;
        skip_ws();
        if (pos >= json.size() || json[pos] != '"') break;
        ++pos;
        std::string piece;
        while (pos < json.size()) {
            char c = json[pos++];
            if (c == '"') break;
            if (c == '\\' && pos < json.size()) {
                char e = json[pos++];
                if (e == 'u' && pos + 4 <= json.size()) {
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = json[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                    }
                    if (cp < 0x80u) piece.push_back(static_cast<char>(cp));
                    else if (cp < 0x800u) {
                        piece.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        piece.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        piece.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        piece.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        piece.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                } else if (e == 'n') piece.push_back('\n');
                else if (e == 't') piece.push_back('\t');
                else piece.push_back(e);
            } else {
                piece.push_back(c);
            }
        }
        skip_ws();
        if (pos < json.size() && json[pos] == ',') ++pos;
        skip_ws();
        char* end = nullptr;
        const float score = std::strtof(json.c_str() + pos, &end);
        if (end > json.c_str() + pos) pos = static_cast<size_t>(end - json.c_str());
        while (pos < json.size() && json[pos] != ']') ++pos;
        if (pos < json.size() && json[pos] == ']') ++pos;
        skip_ws();
        if (pos < json.size() && json[pos] == ',') ++pos;
        add_piece(piece, score);
    }

    if (id_to_piece_.size() < 3) {
        error = "T5 tokenizer.json contained too few pieces";
        return false;
    }
    return true;
}

void T5SentencePieceTokenizer::encode(const std::string& text,
                                      int max_length,
                                      std::vector<int32_t>& out_ids,
                                      std::vector<uint8_t>& out_mask) const {
    const int cap = std::max(2, max_length);
    out_ids.assign(static_cast<size_t>(cap), kPadId);
    out_mask.assign(static_cast<size_t>(cap), 0u);

    // Normalize whitespace to SentencePiece metaspace ▁ (\xE2\x96\x81)
    static constexpr const char kSpace[] = "\xE2\x96\x81";
    std::string norm;
    norm.reserve(text.size() + 16);
    bool in_ws = true;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!in_ws) {
                norm += kSpace;
                in_ws = true;
            }
        } else {
            if (norm.empty()) norm += kSpace;
            norm.push_back(static_cast<char>(c));
            in_ws = false;
        }
    }
    // Strip trailing metaspace
    if (norm.size() >= 3 && norm.compare(norm.size() - 3, 3, kSpace) == 0) {
        norm.resize(norm.size() - 3);
    }

    std::vector<int32_t> toks;
    if (!norm.empty()) {
        const size_t N = norm.size();
        const float kNegInf = -std::numeric_limits<float>::infinity();
        std::vector<float> best_score(N + 1, kNegInf);
        std::vector<size_t> prev_pos(N + 1, 0);
        std::vector<int32_t> prev_id(N + 1, kUnkId);
        best_score[0] = 0.0f;

        for (size_t i = 0; i < N; ++i) {
            if (!std::isfinite(best_score[i])) continue;
            // Skip mid-UTF-8 continuation bytes
            const unsigned char c0 = static_cast<unsigned char>(norm[i]);
            if ((c0 & 0xC0u) == 0x80u) continue;

            // Determine UTF-8 char length at i for fallback advance
            size_t ch_len = 1;
            if ((c0 & 0xE0u) == 0xC0u) ch_len = 2;
            else if ((c0 & 0xF0u) == 0xE0u) ch_len = 3;
            else if ((c0 & 0xF8u) == 0xF0u) ch_len = 4;
            ch_len = std::min(ch_len, N - i);

            bool matched = false;
            const size_t max_end = std::min(N, i + max_piece_len_);
            for (size_t end = i + 1; end <= max_end; ++end) {
                if (end < N && (static_cast<unsigned char>(norm[end]) & 0xC0u) == 0x80u) continue;
                auto it = piece_to_id_.find(norm.substr(i, end - i));
                if (it != piece_to_id_.end()) {
                    matched = true;
                    const float cand = best_score[i] + id_to_score_[static_cast<size_t>(it->second)];
                    if (cand > best_score[end]) {
                        best_score[end] = cand;
                        prev_pos[end] = i;
                        prev_id[end] = it->second;
                    }
                }
            }

            if (!matched) {
                const size_t end = i + ch_len;
                // Check SentencePiece byte fallback <0xHH>
                int32_t fid = kUnkId;
                if (ch_len == 1) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "<0x%02X>", static_cast<unsigned>(c0));
                    auto bit = piece_to_id_.find(hex);
                    if (bit != piece_to_id_.end()) fid = bit->second;
                }
                const float cand = best_score[i] - 20.0f;
                if (cand > best_score[end]) {
                    best_score[end] = cand;
                    prev_pos[end] = i;
                    prev_id[end] = fid;
                }
            }
        }

        // Backtrack optimal path
        size_t cur = N;
        while (cur > 0) {
            toks.push_back(prev_id[cur]);
            cur = prev_pos[cur];
        }
        std::reverse(toks.begin(), toks.end());
    }

    const size_t keep = std::min<size_t>(toks.size(), static_cast<size_t>(cap - 1));
    for (size_t i = 0; i < keep; ++i) {
        out_ids[i] = toks[i];
        out_mask[i] = 1u;
    }
    out_ids[keep] = kEosId;
    out_mask[keep] = 1u;
}

// ============================================================================
// T5EncoderModel (Clean-Room T5-Base / T5-Large / T5-XXL)
// ============================================================================

T5EncoderModel::T5EncoderModel(const WeightArchive& archive,
                               IDiffBackend& backend,
                               std::shared_ptr<T5SentencePieceTokenizer> tokenizer,
                               std::string prefix,
                               T5EncoderConfig cfg)
    : archive_(&archive),
      backend_(&backend),
      tokenizer_(std::move(tokenizer)),
      prefix_(std::move(prefix)),
      cfg_(cfg) {}

std::unique_ptr<T5EncoderModel> T5EncoderModel::create_auto(const WeightArchive& archive,
                                                            IDiffBackend& backend,
                                                            std::shared_ptr<T5SentencePieceTokenizer> tokenizer,
                                                            std::string& error,
                                                            int max_tokens) {
    const char* prefixes[] = {"", "encoder.", "text_encoder_2."};
    for (const char* p : prefixes) {
        const std::string pfx(p);
        const std::string blk0 = pfx + "encoder.block.0.layer.0.SelfAttention.q.weight";
        const std::string blk0_alt = pfx + "block.0.layer.0.SelfAttention.q.weight";

        std::string enc_pfx;
        if (archive.find_tensor(blk0).has_value()) {
            enc_pfx = pfx + "encoder.";
        } else if (archive.find_tensor(blk0_alt).has_value()) {
            enc_pfx = pfx;
        } else {
            continue;
        }

        auto emb = archive.find_tensor(pfx + "shared.weight");
        if (!emb) emb = archive.find_tensor(enc_pfx + "embed_tokens.weight");
        auto qw = archive.find_tensor(enc_pfx + "block.0.layer.0.SelfAttention.q.weight");
        if (!emb || !qw || emb->shape.dims.size() != 2 || qw->shape.dims.size() != 2) continue;

        T5EncoderConfig cfg;
        cfg.vocab_size = static_cast<int>(emb->shape.dims[0]);
        cfg.d_model = static_cast<int>(emb->shape.dims[1]);
        cfg.max_tokens = std::max(2, max_tokens);

        const int inner_dim = static_cast<int>(qw->shape.dims[0]);
        if (auto rb = archive.find_tensor(enc_pfx + "block.0.layer.0.SelfAttention.relative_attention_bias.weight");
            rb && rb->shape.dims.size() == 2) {
            cfg.num_rel_buckets = static_cast<int>(rb->shape.dims[0]);
            cfg.num_heads = static_cast<int>(rb->shape.dims[1]);
        } else {
            cfg.num_heads = std::max(1, inner_dim / 64);
        }
        cfg.d_kv = std::max(1, inner_dim / std::max(1, cfg.num_heads));

        if (auto wi0 = archive.find_tensor(enc_pfx + "block.0.layer.1.DenseReluDense.wi_0.weight");
            wi0 && wi0->shape.dims.size() == 2) {
            cfg.gated_gelu = true;
            cfg.d_ff = static_cast<int>(wi0->shape.dims[0]);
        } else if (auto wi = archive.find_tensor(enc_pfx + "block.0.layer.1.DenseReluDense.wi.weight");
                   wi && wi->shape.dims.size() == 2) {
            cfg.gated_gelu = false;
            cfg.d_ff = static_cast<int>(wi->shape.dims[0]);
        } else {
            continue;
        }

        cfg.num_layers = 0;
        while (archive.find_tensor(enc_pfx + "block." + std::to_string(cfg.num_layers) + ".layer.0.SelfAttention.q.weight").has_value()) {
            ++cfg.num_layers;
        }
        if (cfg.num_layers == 0) continue;

        if (!tokenizer) tokenizer = std::make_shared<T5SentencePieceTokenizer>();
        return std::make_unique<T5EncoderModel>(archive, backend, std::move(tokenizer), enc_pfx, cfg);
    }

    error = "No T5 encoder tensors found in archive";
    return nullptr;
}

bool T5EncoderModel::encode(const std::string& prompt, Conditioning& out, std::string& error) {
    if (!archive_ || !backend_ || !tokenizer_) {
        error = "T5EncoderModel not initialized";
        return false;
    }

    const int S = cfg_.max_tokens;
    const int D = cfg_.d_model;
    const int H = cfg_.num_heads;
    const int DKV = cfg_.d_kv;
    const int INNER = H * DKV;
    const int DFF = cfg_.d_ff;

    std::vector<int32_t> ids;
    std::vector<uint8_t> mask;
    tokenizer_->encode(prompt, S, ids, mask);

    // 1. Token embeddings
    auto emb_tv = archive_->find_tensor(prefix_ + "embed_tokens.weight");
    if (!emb_tv) emb_tv = archive_->find_tensor("shared.weight");
    if (!emb_tv || !emb_tv->valid()) {
        error = "T5 missing shared.weight / embed_tokens.weight";
        return false;
    }

    std::vector<float> x(static_cast<size_t>(S) * D, 0.0f);
    const size_t row_bytes = dtype_storage_bytes(emb_tv->dtype, static_cast<size_t>(D));
    const uint8_t* emb_base = static_cast<const uint8_t*>(emb_tv->data);
    for (int i = 0; i < S; ++i) {
        const int id = std::clamp(ids[static_cast<size_t>(i)], 0, cfg_.vocab_size - 1);
        if (!quant::dequantize_row(emb_tv->dtype, emb_base + static_cast<size_t>(id) * row_bytes,
                                   x.data() + static_cast<size_t>(i) * D, static_cast<size_t>(D))) {
            error = "T5 failed dequantizing token embedding row";
            return false;
        }
    }

    // 2. Precompute per-head T5 relative position bias + padding mask [H, S, S]
    std::vector<float> rel_bias_table;
    if (auto rb = archive_->find_tensor(prefix_ + "block.0.layer.0.SelfAttention.relative_attention_bias.weight");
        rb && rb->valid()) {
        rel_bias_table.resize(static_cast<size_t>(rb->shape.numel()));
        if (!quant::dequantize_tensor(*rb, rel_bias_table.data(), rel_bias_table.size())) {
            error = "Failed dequantizing T5 relative_attention_bias";
            return false;
        }
    }

    std::vector<float> head_biases(static_cast<size_t>(H) * S * S, 0.0f);
    for (int qi = 0; qi < S; ++qi) {
        for (int ki = 0; ki < S; ++ki) {
            const int bkt = compute_t5_rel_bucket(ki - qi, cfg_.num_rel_buckets, cfg_.max_rel_distance);
            const bool pad_k = (mask[static_cast<size_t>(ki)] == 0u);
            for (int hi = 0; hi < H; ++hi) {
                float val = 0.0f;
                if (!rel_bias_table.empty()) {
                    val = rel_bias_table[static_cast<size_t>(bkt) * H + hi];
                }
                if (pad_k) val += -1e9f;
                head_biases[(static_cast<size_t>(hi) * S + qi) * S + ki] = val;
            }
        }
    }

    // Reusable layer buffers
    std::vector<float> norm(static_cast<size_t>(S) * D);
    std::vector<float> q(static_cast<size_t>(S) * INNER), k(static_cast<size_t>(S) * INNER), v(static_cast<size_t>(S) * INNER);
    std::vector<float> q_h(static_cast<size_t>(H) * S * DKV), k_h(static_cast<size_t>(H) * S * DKV), v_h(static_cast<size_t>(H) * S * DKV);
    std::vector<float> o_h(static_cast<size_t>(H) * S * DKV), o_flat(static_cast<size_t>(S) * INNER), proj(static_cast<size_t>(S) * D);
    std::vector<float> ff0(static_cast<size_t>(S) * DFF), ff1(static_cast<size_t>(S) * DFF);
    std::vector<float> rms_w;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string pfx = prefix_ + "block." + std::to_string(l);

        // Self-Attention sublayer (pre-RMSNorm)
        if (!load_t5_1d(*archive_, pfx + ".layer.0.layer_norm.weight", rms_w, static_cast<size_t>(D), error)) return false;
        std::memcpy(norm.data(), x.data(), x.size() * sizeof(float));
        backend_->rms_norm(norm.data(), rms_w.data(), S, D, cfg_.rms_eps);

        auto qw = archive_->find_tensor(pfx + ".layer.0.SelfAttention.q.weight");
        auto kw = archive_->find_tensor(pfx + ".layer.0.SelfAttention.k.weight");
        auto vw = archive_->find_tensor(pfx + ".layer.0.SelfAttention.v.weight");
        auto ow = archive_->find_tensor(pfx + ".layer.0.SelfAttention.o.weight");
        if (!qw || !kw || !vw || !ow ||
            !backend_->linear(norm.data(), *qw, nullptr, q.data(), S) ||
            !backend_->linear(norm.data(), *kw, nullptr, k.data(), S) ||
            !backend_->linear(norm.data(), *vw, nullptr, v.data(), S)) {
            error = "T5 self-attention projection failed at layer " + std::to_string(l);
            return false;
        }

        transpose_s_h_d_to_h_s_d(q.data(), q_h.data(), S, H, DKV);
        transpose_s_h_d_to_h_s_d(k.data(), k_h.data(), S, H, DKV);
        transpose_s_h_d_to_h_s_d(v.data(), v_h.data(), S, H, DKV);

        // T5 attention uses scale = 1.0f (no 1/sqrt(d_kv)) and per-head relative position bias
        for (int hi = 0; hi < H; ++hi) {
            const size_t h_off = static_cast<size_t>(hi) * S * DKV;
            const float* b_ptr = head_biases.data() + static_cast<size_t>(hi) * S * S;
            backend_->flash_attention(q_h.data() + h_off, k_h.data() + h_off, v_h.data() + h_off,
                                      o_h.data() + h_off, 1, 1, S, S, DKV, 1.0f, false, b_ptr);
        }
        transpose_h_s_d_to_s_h_d(o_h.data(), o_flat.data(), S, H, DKV);
        if (!backend_->linear(o_flat.data(), *ow, nullptr, proj.data(), S)) return false;
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

        // Feed-Forward sublayer (pre-RMSNorm)
        if (!load_t5_1d(*archive_, pfx + ".layer.1.layer_norm.weight", rms_w, static_cast<size_t>(D), error)) return false;
        std::memcpy(norm.data(), x.data(), x.size() * sizeof(float));
        backend_->rms_norm(norm.data(), rms_w.data(), S, D, cfg_.rms_eps);

        auto wo = archive_->find_tensor(pfx + ".layer.1.DenseReluDense.wo.weight");
        if (!wo) { error = "Missing T5 wo.weight at layer " + std::to_string(l); return false; }

        if (cfg_.gated_gelu) {
            auto wi0 = archive_->find_tensor(pfx + ".layer.1.DenseReluDense.wi_0.weight");
            auto wi1 = archive_->find_tensor(pfx + ".layer.1.DenseReluDense.wi_1.weight");
            if (!wi0 || !wi1 ||
                !backend_->linear(norm.data(), *wi0, nullptr, ff0.data(), S) ||
                !backend_->linear(norm.data(), *wi1, nullptr, ff1.data(), S)) return false;
            gelu_new_inplace(ff0.data(), ff0.size());
            for (size_t i = 0; i < ff0.size(); ++i) ff0[i] *= ff1[i];
        } else {
            auto wi = archive_->find_tensor(pfx + ".layer.1.DenseReluDense.wi.weight");
            if (!wi || !backend_->linear(norm.data(), *wi, nullptr, ff0.data(), S)) return false;
            compute::relu_inplace_f32(ff0.data(), ff0.size());
        }

        if (!backend_->linear(ff0.data(), *wo, nullptr, proj.data(), S)) return false;
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    }

    if (!load_t5_1d(*archive_, prefix_ + "final_layer_norm.weight", rms_w, static_cast<size_t>(D), error)) return false;
    backend_->rms_norm(x.data(), rms_w.data(), S, D, cfg_.rms_eps);

    out.context = TensorBuffer(DType::F32, {S, D});
    std::memcpy(out.context.f32_data(), x.data(), x.size() * sizeof(float));
    out.attention_mask = std::move(mask);
    return true;
}

} // namespace haven_diff
