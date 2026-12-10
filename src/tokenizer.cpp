// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

namespace haven_diff {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

bool is_ascii_alpha(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
}

// Clean-room CLIP pre-tokenizer: lowercase ASCII + whitespace collapse + contraction/word/digit/punct splitting
std::vector<std::string> clip_pretokenize(const std::string& input) {
    // Collapse runs of whitespace and lowercase ASCII
    std::string clean;
    clean.reserve(input.size());
    bool prev_ws = true;
    for (unsigned char c : input) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
            if (!prev_ws) {
                clean.push_back(' ');
                prev_ws = true;
            }
        } else {
            clean.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
            prev_ws = false;
        }
    }
    if (!clean.empty() && clean.back() == ' ') clean.pop_back();

    std::vector<std::string> words;
    size_t i = 0;
    const size_t n = clean.size();
    while (i < n) {
        if (clean[i] == ' ') {
            ++i;
            continue;
        }
        // Contractions: 's, 't, 're, 've, 'm, 'll, 'd
        if (clean[i] == '\'' && i + 1 < n) {
            if (i + 2 < n) {
                const std::string two = clean.substr(i, 3);
                if (two == "'re" || two == "'ve" || two == "'ll") {
                    words.push_back(two);
                    i += 3;
                    continue;
                }
            }
            const char nx = clean[i + 1];
            if (nx == 's' || nx == 't' || nx == 'm' || nx == 'd') {
                words.push_back(clean.substr(i, 2));
                i += 2;
                continue;
            }
        }
        const unsigned char c = static_cast<unsigned char>(clean[i]);
        // Letters (including multi-byte UTF-8 letters >= 0x80)
        if (is_ascii_alpha(c) || c >= 0x80u) {
            const size_t start = i;
            while (i < n && (is_ascii_alpha(static_cast<unsigned char>(clean[i])) ||
                             static_cast<unsigned char>(clean[i]) >= 0x80u)) {
                ++i;
            }
            words.push_back(clean.substr(start, i - start));
            continue;
        }
        // Single digit (CLIP regex splits digits individually: \p{N})
        if (is_ascii_digit(c)) {
            words.push_back(clean.substr(i, 1));
            ++i;
            continue;
        }
        // Punctuation/symbol run
        const size_t start = i;
        while (i < n) {
            const unsigned char u = static_cast<unsigned char>(clean[i]);
            if (u == ' ' || is_ascii_alpha(u) || is_ascii_digit(u) || u >= 0x80u) break;
            ++i;
        }
        words.push_back(clean.substr(start, i - start));
    }
    return words;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        if (i + len > s.size()) len = s.size() - i;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

bool try_parse_trailing_weight(std::string& text, float& out_weight) {
    const size_t colon = text.rfind(':');
    if (colon == std::string::npos || colon + 1 >= text.size()) return false;
    const std::string num_str = text.substr(colon + 1);
    char* end_ptr = nullptr;
    const float val = std::strtof(num_str.c_str(), &end_ptr);
    if (end_ptr == num_str.c_str()) return false;
    while (*end_ptr == ' ' || *end_ptr == '\t') ++end_ptr;
    if (*end_ptr != '\0' || !std::isfinite(val)) return false;
    text.resize(colon);
    out_weight = val;
    return true;
}

} // namespace

std::vector<WeightedSegment> parse_weighted_prompt(const std::string& prompt) {
    struct Span {
        size_t seg_start;
        bool is_round;
    };

    std::vector<WeightedSegment> out;
    std::vector<Span> stack;
    std::string cur;

    auto flush_cur = [&]() {
        if (!cur.empty()) {
            out.push_back(WeightedSegment{std::move(cur), 1.0f});
            cur.clear();
        }
    };

    const size_t n = prompt.size();
    for (size_t i = 0; i < n; ++i) {
        const char ch = prompt[i];
        if (ch == '\\' && i + 1 < n) {
            cur.push_back(prompt[++i]);
            continue;
        }
        if (ch == '(' || ch == '[') {
            flush_cur();
            stack.push_back(Span{out.size(), ch == '('});
            continue;
        }
        if (ch == ')' || ch == ']') {
            const bool closing_round = (ch == ')');
            // Find matching opener
            int match_idx = -1;
            for (int s = static_cast<int>(stack.size()) - 1; s >= 0; --s) {
                if (stack[static_cast<size_t>(s)].is_round == closing_round) {
                    match_idx = s;
                    break;
                }
            }
            if (match_idx < 0) {
                cur.push_back(ch);
                continue;
            }
            float mult = closing_round ? 1.1f : (1.0f / 1.1f);
            if (closing_round) {
                float explicit_w = 1.0f;
                if (try_parse_trailing_weight(cur, explicit_w)) {
                    mult = explicit_w;
                }
            }
            flush_cur();
            const size_t start_seg = stack[static_cast<size_t>(match_idx)].seg_start;
            for (size_t k = start_seg; k < out.size(); ++k) {
                out[k].weight *= mult;
            }
            stack.erase(stack.begin() + match_idx);
            continue;
        }
        cur.push_back(ch);
    }
    flush_cur();

    // Coalesce adjacent segments with identical weight and strip empty segments
    std::vector<WeightedSegment> merged;
    for (auto& seg : out) {
        if (seg.text.empty()) continue;
        if (!merged.empty() && std::fabs(merged.back().weight - seg.weight) < 1e-5f) {
            merged.back().text += seg.text;
        } else {
            merged.push_back(std::move(seg));
        }
    }
    return merged;
}

ClipBpeTokenizer::ClipBpeTokenizer() {
    build_byte_unicode_tables();
    init_byte_fallback();
}

void ClipBpeTokenizer::build_byte_unicode_tables() {
    bool is_direct[256]{};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_cp = 256u;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
        byte_to_utf8_[b] = codepoint_to_utf8(cp);
    }
}

void ClipBpeTokenizer::init_byte_fallback() {
    load_from_merges({});
}

void ClipBpeTokenizer::load_from_merges(const std::vector<std::pair<std::string, std::string>>& merges) {
    encoder_.clear();
    bpe_ranks_.clear();

    std::vector<std::string> vocab;
    vocab.reserve(512 + merges.size() + 2);

    // Match standard CLIP vocab order: printable/direct byte order, then remaining bytes
    std::vector<int> byte_order;
    byte_order.reserve(256);
    for (int b = 33; b <= 126; ++b) byte_order.push_back(b);
    for (int b = 161; b <= 172; ++b) byte_order.push_back(b);
    for (int b = 174; b <= 255; ++b) byte_order.push_back(b);
    for (int b = 0; b < 256; ++b) {
        if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
            byte_order.push_back(b);
        }
    }

    for (int b : byte_order) vocab.push_back(byte_to_utf8_[b]);
    for (int b : byte_order) vocab.push_back(byte_to_utf8_[b] + "</w>");

    int32_t rank = 0;
    for (const auto& [a, b] : merges) {
        bpe_ranks_[a + "\t" + b] = rank++;
        vocab.push_back(a + b);
    }

    bos_id_ = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|startoftext|>");
    eos_id_ = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|endoftext|>");

    for (size_t i = 0; i < vocab.size(); ++i) {
        encoder_[vocab[i]] = static_cast<int32_t>(i);
    }
}

bool ClipBpeTokenizer::load_from_merges_file(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "Failed to open CLIP BPE merges file: " + path;
        return false;
    }

    std::vector<std::pair<std::string, std::string>> merges;
    merges.reserve(49000);
    std::string line;
    bool first_line = true;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (first_line) {
            first_line = false;
            if (line.rfind("#version", 0) == 0) continue;
        }
        const size_t sp = line.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) continue;
        merges.emplace_back(line.substr(0, sp), line.substr(sp + 1));
        if (merges.size() >= 48894u) break; // Standard OpenAI CLIP uses 48,894 merges -> vocab 49,408
    }

    if (merges.empty()) {
        error = "No valid BPE merge pairs found in: " + path;
        return false;
    }

    load_from_merges(merges);
    return true;
}

std::vector<std::string> ClipBpeTokenizer::bpe_word(const std::string& byte_encoded_word) const {
    auto symbols = split_utf8_chars(byte_encoded_word);
    if (symbols.empty()) return {};
    symbols.back() += "</w>";

    while (symbols.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        std::string best_a, best_b;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const std::string key = symbols[i] + "\t" + symbols[i + 1];
            auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_a = symbols[i];
                best_b = symbols[i + 1];
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) break;

        std::vector<std::string> next_syms;
        next_syms.reserve(symbols.size());
        size_t i = 0;
        while (i < symbols.size()) {
            if (i + 1 < symbols.size() && symbols[i] == best_a && symbols[i + 1] == best_b) {
                next_syms.push_back(best_a + best_b);
                i += 2;
            } else {
                next_syms.push_back(symbols[i]);
                ++i;
            }
        }
        symbols = std::move(next_syms);
    }

    return symbols;
}

std::vector<int32_t> ClipBpeTokenizer::encode_raw(const std::string& text) const {
    std::vector<int32_t> ids;
    const auto words = clip_pretokenize(text);
    for (const auto& w : words) {
        std::string encoded;
        encoded.reserve(w.size() * 2);
        for (unsigned char b : w) {
            encoded += byte_to_utf8_[b];
        }
        const auto pieces = bpe_word(encoded);
        for (const auto& p : pieces) {
            auto it = encoder_.find(p);
            if (it != encoder_.end()) {
                ids.push_back(it->second);
            }
        }
    }
    return ids;
}

std::vector<TokenChunk> ClipBpeTokenizer::encode_weighted(const std::string& prompt,
                                                          int max_length,
                                                          int pad_token_id) const {
    const int eff_len = std::max(3, max_length);
    const int content_cap = eff_len - 2;
    const int32_t eff_pad = (pad_token_id >= 0) ? static_cast<int32_t>(pad_token_id) : eos_id_;

    std::vector<int32_t> all_ids;
    std::vector<float> all_weights;
    const auto segs = parse_weighted_prompt(prompt);
    for (const auto& seg : segs) {
        const auto tids = encode_raw(seg.text);
        for (int32_t id : tids) {
            all_ids.push_back(id);
            all_weights.push_back(seg.weight);
        }
    }

    std::vector<TokenChunk> chunks;
    const size_t total = all_ids.size();
    size_t pos = 0;
    do {
        TokenChunk ch;
        ch.ids.assign(static_cast<size_t>(eff_len), eff_pad);
        ch.weights.assign(static_cast<size_t>(eff_len), 1.0f);

        ch.ids[0] = bos_id_;
        ch.weights[0] = 1.0f;

        int out_idx = 1;
        while (out_idx <= content_cap && pos < total) {
            ch.ids[static_cast<size_t>(out_idx)] = all_ids[pos];
            ch.weights[static_cast<size_t>(out_idx)] = all_weights[pos];
            ++out_idx;
            ++pos;
        }

        ch.eos_position = out_idx;
        ch.ids[static_cast<size_t>(out_idx)] = eos_id_;
        ch.weights[static_cast<size_t>(out_idx)] = 1.0f;
        chunks.push_back(std::move(ch));
    } while (pos < total);

    return chunks;
}

} // namespace haven_diff
