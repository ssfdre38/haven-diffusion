// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/backend.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/weights.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_diff {

/// Clean-room SentencePiece Unigram tokenizer for T5 / T5-XXL (supports binary spiece.model protobuf & HF tokenizer.json).
class T5SentencePieceTokenizer {
public:
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kEosId = 1;
    static constexpr int32_t kUnkId = 2;

    T5SentencePieceTokenizer();

    /// Loads directly from binary SentencePiece protobuf (spiece.model) with zero external protobuf dependency.
    bool load_from_spiece_model(const std::string& path, std::string& error);
    bool load_from_spiece_bytes(const uint8_t* data, size_t len, std::string& error);

    /// Loads from HuggingFace tokenizer.json ("model": {"vocab": [[piece, score], ...]}).
    bool load_from_tokenizer_json(const std::string& path, std::string& error);

    /// Programmatically adds a piece (useful for tests or embedded mini-vocabs).
    void add_piece(const std::string& piece, float score, int32_t explicit_id = -1);

    size_t vocab_size() const noexcept { return id_to_piece_.size(); }

    /// Viterbi Unigram segmentation with ▁ whitespace normalization, </s> EOS, and <pad> padding.
    void encode(const std::string& text,
                int max_length,
                std::vector<int32_t>& out_ids,
                std::vector<uint8_t>& out_mask) const;

private:
    std::vector<std::string> id_to_piece_;
    std::vector<float> id_to_score_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    size_t max_piece_len_ = 1;
};

struct T5EncoderConfig {
    int vocab_size = 32128;
    int d_model = 4096;
    int d_kv = 64;
    int num_heads = 64;
    int d_ff = 10240;
    int num_layers = 24;
    int max_tokens = 256;
    int num_rel_buckets = 32;
    int max_rel_distance = 128;
    bool gated_gelu = true; // true for T5-v1.1 (wi_0/wi_1), false for T5-v1.0 (wi)
    float rms_eps = 1e-6f;
};

/// Clean-room T5 / T5-XXL Encoder (F32/F16/BF16/Q4_K/Q8_0 Safetensors & GGUF, exact bidirectional relative position bias).
class T5EncoderModel final : public ITextEncoder {
public:
    T5EncoderModel(const WeightArchive& archive,
                   IDiffBackend& backend,
                   std::shared_ptr<T5SentencePieceTokenizer> tokenizer,
                   std::string prefix,
                   T5EncoderConfig cfg);

    static std::unique_ptr<T5EncoderModel> create_auto(const WeightArchive& archive,
                                                       IDiffBackend& backend,
                                                       std::shared_ptr<T5SentencePieceTokenizer> tokenizer,
                                                       std::string& error,
                                                       int max_tokens = 256);

    const T5EncoderConfig& config() const noexcept { return cfg_; }

    bool encode(const std::string& prompt, Conditioning& out, std::string& error) override;

private:
    const WeightArchive* archive_;
    IDiffBackend* backend_;
    std::shared_ptr<T5SentencePieceTokenizer> tokenizer_;
    std::string prefix_;
    T5EncoderConfig cfg_;
};

} // namespace haven_diff
