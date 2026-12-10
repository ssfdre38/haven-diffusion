// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace haven_diff {

constexpr size_t kHmbDefaultDim = 128;
constexpr size_t kHmbHeaderBytes = 136;
constexpr size_t kHmbRecordBytes = 84;
constexpr uint32_t kHmbVersionV2 = 0x00020000u;

struct HmbAnchor {
    uint64_t id = 0;
    std::string concept_name;
    std::string text_content;
    std::string category = "SEMANTIC"; // CORE_IDENTITY, EPISODIC, SEMANTIC, EMOTIONAL
    float weight = 0.95f;
    float emotional_salience = 0.85f;
    int64_t timestamp_us = 0;
    uint64_t access_count = 0;
    std::vector<float> embedding; // length == embedding_dim (128)
};

struct HmbSearchHit {
    size_t index = 0;
    float score = 0.0f;
    float similarity = 0.0f;
    const HmbAnchor* anchor = nullptr;
};

/// 64-bit FNV-1a hash matching HAVENMEM v2 / hmb-core.js byte-for-byte.
uint64_t hmb_fnv1a_64(const std::string& s) noexcept;

/// Deterministic 128-dim semantic hash vectorizer matching HAVENMEM v2 / hmb-core.js.
std::vector<float> hmb_create_semantic_vector(const std::string& text, size_t dim = kHmbDefaultDim);

/// Pure C++20 HAVENMEM v2 binary vault engine (136B header, 84B records, 128-dim float vectors).
/// 100% binary-compatible with haven-cpp, Ash, and hmb-core.js `.hmb` vaults.
class HavenMemoryVault {
public:
    explicit HavenMemoryVault(size_t embedding_dim = kHmbDefaultDim) noexcept;

    bool load_from_file(const std::string& path, std::string& error);
    bool save_to_file(const std::string& path, std::string& error) const;

    const HmbAnchor& add_memory(HmbAnchor anchor);
    std::vector<HmbSearchHit> search_top_k(const std::string& query, size_t k = 3, float min_score = 0.15f);

    size_t count() const noexcept { return memories_.size(); }
    size_t embedding_dim() const noexcept { return dim_; }
    const std::vector<HmbAnchor>& entries() const noexcept { return memories_; }

private:
    size_t dim_ = kHmbDefaultDim;
    uint64_t next_id_ = 1001ULL;
    std::vector<HmbAnchor> memories_;
};

} // namespace haven_diff
