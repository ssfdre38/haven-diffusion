// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/haven_memory.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>

namespace haven_diff {

namespace {

constexpr uint64_t kFnvOffset64 = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime64 = 1099511628211ULL;

int64_t now_micros() noexcept {
    const auto tp = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(tp).count();
}

bool is_word_char(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

float cosine_sim_f32(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 1e-9 || nb <= 1e-9) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

template <typename T>
void put_le(uint8_t* dst, T val) noexcept {
    std::memcpy(dst, &val, sizeof(T));
}

template <typename T>
T get_le(const uint8_t* src) noexcept {
    T val{};
    std::memcpy(&val, src, sizeof(T));
    return val;
}

} // namespace

uint64_t hmb_fnv1a_64(const std::string& s) noexcept {
    uint64_t h = kFnvOffset64;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= kFnvPrime64;
    }
    return h;
}

std::vector<float> hmb_create_semantic_vector(const std::string& text, size_t dim) {
    std::vector<float> vec(dim, 0.0f);
    if (dim == 0) return vec;

    // Trim & lowercase ASCII
    size_t start = 0;
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
    size_t end = text.size();
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    if (start >= end) return vec;

    std::string norm;
    norm.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        norm.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
    }

    // Split on \W+ matching hmb-core.js
    std::vector<std::string> words;
    size_t i = 0;
    while (i < norm.size()) {
        while (i < norm.size() && !is_word_char(static_cast<unsigned char>(norm[i]))) ++i;
        const size_t w0 = i;
        while (i < norm.size() && is_word_char(static_cast<unsigned char>(norm[i]))) ++i;
        if (i > w0) words.push_back(norm.substr(w0, i - w0));
    }

    for (const auto& word : words) {
        const size_t w_idx = static_cast<size_t>(hmb_fnv1a_64(word) % dim);
        const float sign = ((hmb_fnv1a_64(word + ":sign") & 1ULL) == 0ULL) ? 1.0f : -1.0f;
        vec[w_idx] += 1.5f * sign;

        if (word.size() >= 3) {
            for (size_t c = 0; c + 3 <= word.size(); ++c) {
                const size_t t_idx = static_cast<size_t>(hmb_fnv1a_64(word.substr(c, 3)) % dim);
                vec[t_idx] += 0.8f;
            }
        }
    }

    const double phase = static_cast<double>(hmb_fnv1a_64(norm) % 1000ULL) * 0.001;
    for (size_t d = 0; d < dim; ++d) {
        vec[d] += static_cast<float>(std::sin(static_cast<double>(d) * 0.05 + phase) * 0.25);
    }

    double sq = 0.0;
    for (float v : vec) sq += static_cast<double>(v) * v;
    const double l2 = std::sqrt(sq);
    if (l2 > 1e-9) {
        const float inv = static_cast<float>(1.0 / l2);
        for (float& v : vec) v *= inv;
    }
    return vec;
}

HavenMemoryVault::HavenMemoryVault(size_t embedding_dim) noexcept
    : dim_(embedding_dim > 0 ? embedding_dim : kHmbDefaultDim) {}

const HmbAnchor& HavenMemoryVault::add_memory(HmbAnchor anchor) {
    if (anchor.id == 0) {
        anchor.id = next_id_++;
    } else if (anchor.id >= next_id_) {
        next_id_ = anchor.id + 1ULL;
    }
    if (anchor.timestamp_us == 0) {
        anchor.timestamp_us = now_micros();
    }
    if (anchor.embedding.size() != dim_) {
        anchor.embedding = hmb_create_semantic_vector(anchor.concept_name + " " + anchor.text_content, dim_);
    }
    memories_.push_back(std::move(anchor));
    return memories_.back();
}

std::vector<HmbSearchHit> HavenMemoryVault::search_top_k(const std::string& query, size_t k, float min_score) {
    std::vector<HmbSearchHit> scored;
    if (memories_.empty() || k == 0) return scored;

    const auto qvec = hmb_create_semantic_vector(query, dim_);
    scored.reserve(memories_.size());

    for (size_t i = 0; i < memories_.size(); ++i) {
        const auto& m = memories_[i];
        if (m.embedding.empty()) continue;
        const float sim = cosine_sim_f32(qvec, m.embedding);
        const float score = sim * m.weight * (0.8f + 0.2f * m.emotional_salience);
        if (score >= min_score) {
            scored.push_back(HmbSearchHit{i, score, sim, &memories_[i]});
        }
    }

    std::sort(scored.begin(), scored.end(), [](const HmbSearchHit& a, const HmbSearchHit& b) {
        return a.score > b.score;
    });
    if (scored.size() > k) scored.resize(k);
    for (auto& hit : scored) {
        memories_[hit.index].access_count++;
    }
    return scored;
}

bool HavenMemoryVault::load_from_file(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "Failed to open HMB vault: " + path;
        return false;
    }
    const std::streamsize fsize = in.tellg();
    if (fsize < static_cast<std::streamsize>(kHmbHeaderBytes)) {
        error = "HMB vault file too small";
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        error = "Failed reading HMB vault";
        return false;
    }

    if (std::memcmp(buf.data(), "HAVENMEM", 8) != 0) {
        error = "Invalid HMB magic header";
        return false;
    }

    const uint32_t version = get_le<uint32_t>(buf.data() + 8);
    if (version != kHmbVersionV2) {
        error = "Unsupported HMB version";
        return false;
    }

    const uint32_t dim = get_le<uint32_t>(buf.data() + 12);
    const uint64_t total = get_le<uint64_t>(buf.data() + 16);
    const uint64_t vec_off = get_le<uint64_t>(buf.data() + 24);
    const uint64_t rec_off = get_le<uint64_t>(buf.data() + 32);
    const uint64_t str_off = get_le<uint64_t>(buf.data() + 40);
    const uint64_t str_sz = get_le<uint64_t>(buf.data() + 48);

    if (dim == 0 || dim > 4096 || str_off + str_sz > buf.size() ||
        rec_off + total * kHmbRecordBytes > buf.size()) {
        error = "Corrupt HMB section offsets";
        return false;
    }

    dim_ = dim;
    std::vector<HmbAnchor> loaded;
    loaded.reserve(static_cast<size_t>(total));

    for (uint64_t i = 0; i < total; ++i) {
        const uint8_t* r = buf.data() + rec_off + i * kHmbRecordBytes;
        HmbAnchor a;
        a.id = get_le<uint64_t>(r + 0);
        // r + 8: domain_hash
        a.weight = get_le<float>(r + 16);
        a.emotional_salience = get_le<float>(r + 20);
        a.timestamp_us = get_le<int64_t>(r + 24);
        a.access_count = get_le<uint64_t>(r + 32);

        const uint64_t c_off = get_le<uint64_t>(r + 40);
        const uint32_t c_len = get_le<uint32_t>(r + 48);
        const uint64_t t_off = get_le<uint64_t>(r + 52);
        const uint32_t t_len = get_le<uint32_t>(r + 60);
        const uint64_t cat_off = get_le<uint64_t>(r + 64);
        const uint32_t cat_len = get_le<uint32_t>(r + 72);
        const uint64_t vec_idx = get_le<uint64_t>(r + 76);

        if (c_off + c_len > str_sz || t_off + t_len > str_sz || cat_off + cat_len > str_sz) {
            error = "HMB string slice out of bounds";
            return false;
        }
        const uint64_t v_byte_off = vec_off + vec_idx * static_cast<uint64_t>(dim) * 4ULL;
        if (v_byte_off + static_cast<uint64_t>(dim) * 4ULL > buf.size()) {
            error = "HMB vector slice out of bounds";
            return false;
        }

        const char* sbase = reinterpret_cast<const char*>(buf.data() + str_off);
        a.concept_name.assign(sbase + c_off, c_len);
        a.text_content.assign(sbase + t_off, t_len);
        a.category.assign(sbase + cat_off, cat_len);

        a.embedding.resize(dim);
        std::memcpy(a.embedding.data(), buf.data() + v_byte_off, static_cast<size_t>(dim) * sizeof(float));

        if (a.id >= next_id_) next_id_ = a.id + 1ULL;
        loaded.push_back(std::move(a));
    }

    memories_ = std::move(loaded);
    return true;
}

bool HavenMemoryVault::save_to_file(const std::string& path, std::string& error) const {
    const uint64_t total = static_cast<uint64_t>(memories_.size());
    const uint64_t vec_bytes = total * static_cast<uint64_t>(dim_) * 4ULL;
    const uint64_t rec_bytes = total * kHmbRecordBytes;

    std::string str_blob;
    std::vector<uint8_t> rec_buf(static_cast<size_t>(rec_bytes), 0);
    std::vector<uint8_t> vec_buf(static_cast<size_t>(vec_bytes), 0);

    for (size_t i = 0; i < memories_.size(); ++i) {
        const auto& m = memories_[i];
        const uint64_t c_off = static_cast<uint64_t>(str_blob.size());
        str_blob.append(m.concept_name);
        const uint64_t t_off = static_cast<uint64_t>(str_blob.size());
        str_blob.append(m.text_content);
        const uint64_t cat_off = static_cast<uint64_t>(str_blob.size());
        str_blob.append(m.category);

        uint8_t* r = rec_buf.data() + i * kHmbRecordBytes;
        put_le<uint64_t>(r + 0, m.id);
        put_le<uint64_t>(r + 8, hmb_fnv1a_64(m.category));
        put_le<float>(r + 16, m.weight);
        put_le<float>(r + 20, m.emotional_salience);
        put_le<int64_t>(r + 24, m.timestamp_us);
        put_le<uint64_t>(r + 32, m.access_count);
        put_le<uint64_t>(r + 40, c_off);
        put_le<uint32_t>(r + 48, static_cast<uint32_t>(m.concept_name.size()));
        put_le<uint64_t>(r + 52, t_off);
        put_le<uint32_t>(r + 60, static_cast<uint32_t>(m.text_content.size()));
        put_le<uint64_t>(r + 64, cat_off);
        put_le<uint32_t>(r + 72, static_cast<uint32_t>(m.category.size()));
        put_le<uint64_t>(r + 76, static_cast<uint64_t>(i));

        if (!m.embedding.empty()) {
            const size_t copy_n = std::min(dim_, m.embedding.size());
            std::memcpy(vec_buf.data() + i * dim_ * 4u, m.embedding.data(), copy_n * sizeof(float));
        }
    }

    const uint64_t vec_off = kHmbHeaderBytes;
    const uint64_t rec_off = vec_off + vec_bytes;
    const uint64_t str_off = rec_off + rec_bytes;
    const uint64_t now_us = static_cast<uint64_t>(now_micros());

    uint8_t hdr[kHmbHeaderBytes]{};
    std::memcpy(hdr, "HAVENMEM", 8);
    put_le<uint32_t>(hdr + 8, kHmbVersionV2);
    put_le<uint32_t>(hdr + 12, static_cast<uint32_t>(dim_));
    put_le<uint64_t>(hdr + 16, total);
    put_le<uint64_t>(hdr + 24, vec_off);
    put_le<uint64_t>(hdr + 32, rec_off);
    put_le<uint64_t>(hdr + 40, str_off);
    put_le<uint64_t>(hdr + 48, static_cast<uint64_t>(str_blob.size()));
    put_le<uint64_t>(hdr + 56, now_us);
    put_le<uint64_t>(hdr + 64, now_us);

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        error = "Failed to open HMB vault for writing: " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(hdr), kHmbHeaderBytes);
    if (!vec_buf.empty()) out.write(reinterpret_cast<const char*>(vec_buf.data()), static_cast<std::streamsize>(vec_buf.size()));
    if (!rec_buf.empty()) out.write(reinterpret_cast<const char*>(rec_buf.data()), static_cast<std::streamsize>(rec_buf.size()));
    if (!str_blob.empty()) out.write(str_blob.data(), static_cast<std::streamsize>(str_blob.size()));
    if (!out) {
        error = "Failed writing HMB vault payload: " + path;
        return false;
    }
    return true;
}

} // namespace haven_diff
