// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace haven_diff {

struct WeightedSegment {
    std::string text;
    float weight = 1.0f;
};

/// Parses diffusion prompt emphasis syntax:
///   (word) -> 1.1x, ((word)) -> 1.21x, (word:1.35) -> 1.35x, [word] -> 1/1.1x, \(literal\)
std::vector<WeightedSegment> parse_weighted_prompt(const std::string& prompt);

struct TokenChunk {
    std::vector<int32_t> ids;      // length == max_length (default 77)
    std::vector<float> weights;    // aligned per-token prompt weight
    int eos_position = 1;          // index of <|endoftext|> token in this chunk
};

class ClipBpeTokenizer {
public:
    ClipBpeTokenizer();

    /// Loads standard CLIP BPE merges text (line 0 optional #version header, followed by `tokA tokB` pairs).
    bool load_from_merges_file(const std::string& path, std::string& error);

    /// Initializes tokenizer from an in-memory list of BPE merge pairs (useful for tests or embedded assets).
    void load_from_merges(const std::vector<std::pair<std::string, std::string>>& merges);

    /// Initializes a minimal byte-level fallback vocabulary (256 + 256 + BOS/EOS) when no merges file is loaded.
    void init_byte_fallback();

    bool loaded() const noexcept { return !encoder_.empty(); }
    int32_t vocab_size() const noexcept { return static_cast<int32_t>(encoder_.size()); }
    int32_t bos_token_id() const noexcept { return bos_id_; }
    int32_t eos_token_id() const noexcept { return eos_id_; }

    /// Tokenizes raw text into BPE token IDs (without BOS/EOS framing).
    std::vector<int32_t> encode_raw(const std::string& text) const;

    /// Parses emphasis weights and encodes into one or more framed chunks of `max_length` (77).
    /// Pass pad_token_id = -1 to pad with eos_token_id (CLIP-L), or 0 for OpenCLIP-bigG.
    std::vector<TokenChunk> encode_weighted(const std::string& prompt,
                                            int max_length = 77,
                                            int pad_token_id = -1) const;

private:
    void build_byte_unicode_tables();
    std::vector<std::string> bpe_word(const std::string& byte_encoded_word) const;

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, int32_t> encoder_;
    std::unordered_map<std::string, int32_t> bpe_ranks_; // key: "a\t" + b
    int32_t bos_id_ = 49406;
    int32_t eos_id_ = 49407;
};

} // namespace haven_diff
