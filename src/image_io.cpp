// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/image_io.hpp"
#include "haven_diff/compute.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace haven_diff {

// ============================================================================
// Base64 Codec
// ============================================================================

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
        out.push_back(kAlphabet[v & 0x3Fu]);
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

bool base64_decode(const std::string& b64, std::vector<uint8_t>& out) {
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };

    out.clear();
    out.reserve((b64.size() * 3u) / 4u);
    uint32_t accum = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        const int v = val(c);
        if (v < 0) return false;
        accum = (accum << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFFu));
        }
    }
    return true;
}

// ============================================================================
// Clean-Room PNG Encoder & Full RFC 1951 DEFLATE Inflater + PNG Decoder
// ============================================================================

namespace {

uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

void push_be32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
}

uint32_t crc32_ieee(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) noexcept {
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u)));
        }
    }
    return crc;
}

struct BitStream {
    const uint8_t* data;
    size_t len;
    size_t byte_pos = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    bool ensure(int n) noexcept {
        while (bit_cnt < n) {
            if (byte_pos >= len) return false;
            bit_buf |= static_cast<uint32_t>(data[byte_pos++]) << bit_cnt;
            bit_cnt += 8;
        }
        return true;
    }

    bool read_bits(int n, uint32_t& out) noexcept {
        if (n == 0) { out = 0; return true; }
        if (!ensure(n)) return false;
        out = bit_buf & ((1u << n) - 1u);
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }

    void align_byte() noexcept {
        const int drop = bit_cnt & 7;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    bool read_aligned_u16(uint16_t& out) noexcept {
        align_byte();
        uint32_t lo = 0, hi = 0;
        if (!read_bits(8, lo) || !read_bits(8, hi)) return false;
        out = static_cast<uint16_t>(lo | (hi << 8));
        return true;
    }
};

struct HuffmanTree {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<int> symbols;

    bool build(const uint8_t* lengths, int num_syms) {
        count.fill(0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > kMaxBits) return false;
            if (lengths[i] > 0) count[lengths[i]]++;
        }
        std::array<int, kMaxBits + 1> offsets{};
        int total = 0;
        for (int b = 1; b <= kMaxBits; ++b) {
            offsets[b] = total;
            total += count[b];
        }
        symbols.assign(static_cast<size_t>(total), 0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > 0) {
                symbols[static_cast<size_t>(offsets[lengths[i]]++)] = i;
            }
        }
        return true;
    }

    bool decode(BitStream& bs, int& sym_out) const noexcept {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            uint32_t bit = 0;
            if (!bs.read_bits(1, bit)) return false;
            code |= static_cast<int>(bit);
            const int cnt = count[len];
            if (code - cnt < first) {
                const int idx = index + (code - first);
                if (idx < 0 || static_cast<size_t>(idx) >= symbols.size()) return false;
                sym_out = symbols[static_cast<size_t>(idx)];
                return true;
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        return false;
    }
};

bool inflate_zlib(const uint8_t* src, size_t len, std::vector<uint8_t>& dst, std::string& error) {
    if (len < 6) {
        error = "Zlib stream too short";
        return false;
    }
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u || (((static_cast<uint32_t>(cmf) << 8) | flg) % 31u) != 0u) {
        error = "Invalid zlib header";
        return false;
    }
    size_t start = 2;
    if (flg & 0x20u) start += 4;
    if (start > len - 4) {
        error = "Truncated zlib stream";
        return false;
    }

    BitStream bs{src + start, len - start - 4};
    dst.clear();

    static constexpr int kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr int kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr int kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr int kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr int kCodeOrder[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!bs.read_bits(1, bfinal) || !bs.read_bits(2, btype)) {
            error = "Unexpected EOF in DEFLATE header";
            return false;
        }
        if (btype == 0) {
            uint16_t blen = 0, nlen = 0;
            if (!bs.read_aligned_u16(blen) || !bs.read_aligned_u16(nlen) ||
                static_cast<uint16_t>(~blen) != nlen) {
                error = "Corrupt stored DEFLATE block";
                return false;
            }
            for (uint16_t i = 0; i < blen; ++i) {
                uint32_t byte = 0;
                if (!bs.read_bits(8, byte)) {
                    error = "Truncated stored DEFLATE payload";
                    return false;
                }
                dst.push_back(static_cast<uint8_t>(byte));
            }
        } else if (btype == 1 || btype == 2) {
            HuffmanTree lit_tree, dist_tree;
            if (btype == 1) {
                uint8_t lit_lens[288];
                for (int i = 0; i <= 143; ++i) lit_lens[i] = 8;
                for (int i = 144; i <= 255; ++i) lit_lens[i] = 9;
                for (int i = 256; i <= 279; ++i) lit_lens[i] = 7;
                for (int i = 280; i <= 287; ++i) lit_lens[i] = 8;
                uint8_t dist_lens[32];
                std::fill_n(dist_lens, 32, static_cast<uint8_t>(5));
                lit_tree.build(lit_lens, 288);
                dist_tree.build(dist_lens, 32);
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!bs.read_bits(5, hlit) || !bs.read_bits(5, hdist) || !bs.read_bits(4, hclen)) {
                    error = "Truncated dynamic Huffman counts";
                    return false;
                }
                const int n_lit = static_cast<int>(hlit) + 257;
                const int n_dist = static_cast<int>(hdist) + 1;
                const int n_code = static_cast<int>(hclen) + 4;
                if (n_lit > 288 || n_dist > 32) {
                    error = "Invalid dynamic Huffman table size";
                    return false;
                }
                uint8_t code_lens[19]{};
                for (int i = 0; i < n_code; ++i) {
                    uint32_t cl = 0;
                    if (!bs.read_bits(3, cl)) return false;
                    code_lens[kCodeOrder[i]] = static_cast<uint8_t>(cl);
                }
                HuffmanTree code_tree;
                if (!code_tree.build(code_lens, 19)) {
                    error = "Invalid Huffman code-length tree";
                    return false;
                }
                std::vector<uint8_t> all_lens(static_cast<size_t>(n_lit + n_dist), 0);
                int idx = 0;
                while (idx < n_lit + n_dist) {
                    int sym = 0;
                    if (!code_tree.decode(bs, sym)) {
                        error = "Failed decoding Huffman lengths";
                        return false;
                    }
                    if (sym < 16) {
                        all_lens[static_cast<size_t>(idx++)] = static_cast<uint8_t>(sym);
                    } else if (sym == 16) {
                        uint32_t rep = 0;
                        if (idx == 0 || !bs.read_bits(2, rep)) return false;
                        const uint8_t prev = all_lens[static_cast<size_t>(idx - 1)];
                        for (uint32_t r = 0; r < rep + 3 && idx < n_lit + n_dist; ++r) {
                            all_lens[static_cast<size_t>(idx++)] = prev;
                        }
                    } else if (sym == 17) {
                        uint32_t rep = 0;
                        if (!bs.read_bits(3, rep)) return false;
                        idx = std::min(n_lit + n_dist, idx + static_cast<int>(rep + 3));
                    } else if (sym == 18) {
                        uint32_t rep = 0;
                        if (!bs.read_bits(7, rep)) return false;
                        idx = std::min(n_lit + n_dist, idx + static_cast<int>(rep + 11));
                    } else {
                        error = "Invalid code-length symbol";
                        return false;
                    }
                }
                if (!lit_tree.build(all_lens.data(), n_lit) ||
                    !dist_tree.build(all_lens.data() + n_lit, n_dist)) {
                    error = "Failed building dynamic Huffman trees";
                    return false;
                }
            }

            while (true) {
                int sym = 0;
                if (!lit_tree.decode(bs, sym)) {
                    error = "Failed decoding DEFLATE symbol";
                    return false;
                }
                if (sym < 256) {
                    dst.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const int l_idx = sym - 257;
                    if (l_idx < 0 || l_idx >= 29) {
                        error = "Invalid DEFLATE length symbol";
                        return false;
                    }
                    uint32_t lextra = 0;
                    if (!bs.read_bits(kLenExtra[l_idx], lextra)) return false;
                    const size_t match_len = static_cast<size_t>(kLenBase[l_idx] + static_cast<int>(lextra));

                    int d_sym = 0;
                    if (!dist_tree.decode(bs, d_sym) || d_sym < 0 || d_sym >= 30) {
                        error = "Invalid DEFLATE distance symbol";
                        return false;
                    }
                    uint32_t dextra = 0;
                    if (!bs.read_bits(kDistExtra[d_sym], dextra)) return false;
                    const size_t dist = static_cast<size_t>(kDistBase[d_sym] + static_cast<int>(dextra));
                    if (dist == 0 || dist > dst.size()) {
                        error = "DEFLATE back-reference out of range";
                        return false;
                    }
                    for (size_t k = 0; k < match_len; ++k) {
                        dst.push_back(dst[dst.size() - dist]);
                    }
                }
            }
        } else {
            error = "Reserved DEFLATE block type 3";
            return false;
        }
    } while (!bfinal);

    return true;
}

uint8_t paeth_predictor(int a, int b, int c) noexcept {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

} // namespace

bool encode_png_memory(const ImageRgb8& image, std::vector<uint8_t>& out_bytes, std::string& error) {
    if (!image.valid()) {
        error = "Cannot encode invalid RGB8 image to PNG";
        return false;
    }

    auto write_chunk = [&](std::vector<uint8_t>& dst, const char type[4], const uint8_t* payload, size_t len) {
        push_be32(dst, static_cast<uint32_t>(len));
        dst.insert(dst.end(), reinterpret_cast<const uint8_t*>(type), reinterpret_cast<const uint8_t*>(type) + 4);
        if (len > 0) dst.insert(dst.end(), payload, payload + len);
        uint32_t crc = crc32_ieee(reinterpret_cast<const uint8_t*>(type), 4);
        if (len > 0) crc = crc32_ieee(payload, len, crc);
        push_be32(dst, crc ^ 0xFFFFFFFFu);
    };

    const size_t row_rgb = static_cast<size_t>(image.width) * 3u;
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(image.height) * (1u + row_rgb));
    for (int y = 0; y < image.height; ++y) {
        raw.push_back(0x00u);
        const uint8_t* row = image.pixels.data() + static_cast<size_t>(y) * row_rgb;
        raw.insert(raw.end(), row, row + row_rgb);
    }

    std::vector<uint8_t> zlib;
    zlib.reserve(raw.size() + (raw.size() / 65535u + 2u) * 5u + 6u);
    zlib.push_back(0x78u);
    zlib.push_back(0x01u);

    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - pos);
        const bool is_final = (pos + chunk == raw.size());
        zlib.push_back(is_final ? 0x01u : 0x00u);
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        zlib.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlib.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        zlib.insert(zlib.end(), raw.data() + pos, raw.data() + pos + chunk);
        pos += chunk;
    }

    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    push_be32(zlib, (s2 << 16) | s1);

    static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    out_bytes.clear();
    out_bytes.reserve(zlib.size() + 128u);
    out_bytes.insert(out_bytes.end(), kPngSig, kPngSig + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    push_be32(ihdr, static_cast<uint32_t>(image.width));
    push_be32(ihdr, static_cast<uint32_t>(image.height));
    ihdr.push_back(8u);
    ihdr.push_back(2u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    write_chunk(out_bytes, "IHDR", ihdr.data(), ihdr.size());
    write_chunk(out_bytes, "IDAT", zlib.data(), zlib.size());
    write_chunk(out_bytes, "IEND", nullptr, 0);
    return true;
}

bool decode_png_memory(const uint8_t* data, size_t len, ImageRgb8& out_image, std::string& error) {
    static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    if (!data || len < 33 || std::memcmp(data, kPngSig, 8) != 0) {
        error = "Not a valid PNG byte stream";
        return false;
    }

    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool got_ihdr = false;
    std::vector<uint8_t> idat;
    std::vector<uint8_t> plte;

    size_t pos = 8;
    while (pos + 12 <= len) {
        const uint32_t clen = read_be32(data + pos);
        const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
        if (pos + 12u + clen > len) {
            error = "Truncated PNG chunk";
            return false;
        }
        const uint8_t* payload = data + pos + 8;
        if (std::memcmp(ctype, "IHDR", 4) == 0 && clen == 13) {
            width = read_be32(payload);
            height = read_be32(payload + 4);
            bit_depth = payload[8];
            color_type = payload[9];
            interlace = payload[12];
            got_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            plte.assign(payload, payload + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), payload, payload + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += 12u + clen;
    }

    if (!got_ihdr || width == 0 || height == 0 || width > 16384 || height > 16384) {
        error = "Invalid PNG IHDR dimensions";
        return false;
    }
    if (bit_depth != 8 || interlace != 0) {
        error = "Only non-interlaced 8-bit PNGs are supported";
        return false;
    }

    int bpp = 0;
    if (color_type == 0) bpp = 1;      // Grayscale
    else if (color_type == 2) bpp = 3; // RGB
    else if (color_type == 3) bpp = 1; // Indexed palette
    else if (color_type == 4) bpp = 2; // Gray+Alpha
    else if (color_type == 6) bpp = 4; // RGBA
    else {
        error = "Unsupported PNG color_type (use Gray/RGB/RGBA/Palette 8-bit)";
        return false;
    }
    if (color_type == 3 && plte.size() < 3) {
        error = "Indexed PNG missing PLTE palette";
        return false;
    }

    std::vector<uint8_t> raw;
    if (!inflate_zlib(idat.data(), idat.size(), raw, error)) {
        return false;
    }

    const size_t stride = static_cast<size_t>(width) * static_cast<size_t>(bpp);
    if (raw.size() < static_cast<size_t>(height) * (1u + stride)) {
        error = "Decompressed PNG payload too small";
        return false;
    }

    std::vector<uint8_t> recon(static_cast<size_t>(height) * stride, 0);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src_row = raw.data() + static_cast<size_t>(y) * (1u + stride);
        const uint8_t filter = src_row[0];
        const uint8_t* in_px = src_row + 1;
        uint8_t* out_px = recon.data() + static_cast<size_t>(y) * stride;
        const uint8_t* prev_px = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1) * stride) : nullptr;

        for (size_t i = 0; i < stride; ++i) {
            const uint8_t a = (i >= static_cast<size_t>(bpp)) ? out_px[i - static_cast<size_t>(bpp)] : 0u;
            const uint8_t b = prev_px ? prev_px[i] : 0u;
            const uint8_t c = (prev_px && i >= static_cast<size_t>(bpp)) ? prev_px[i - static_cast<size_t>(bpp)] : 0u;
            uint8_t v = in_px[i];
            switch (filter) {
                case 0: break;
                case 1: v = static_cast<uint8_t>(v + a); break;
                case 2: v = static_cast<uint8_t>(v + b); break;
                case 3: v = static_cast<uint8_t>(v + ((static_cast<int>(a) + static_cast<int>(b)) >> 1)); break;
                case 4: v = static_cast<uint8_t>(v + paeth_predictor(a, b, c)); break;
                default:
                    error = "Invalid PNG scanline filter type";
                    return false;
            }
            out_px[i] = v;
        }
    }

    out_image.width = static_cast<int>(width);
    out_image.height = static_cast<int>(height);
    out_image.pixels.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);

    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (color_type == 3) {
        const size_t n_entries = plte.size() / 3u;
        for (size_t i = 0; i < n_px; ++i) {
            const size_t idx = std::min<size_t>(recon[i], n_entries - 1u);
            out_image.pixels[i * 3 + 0] = plte[idx * 3 + 0];
            out_image.pixels[i * 3 + 1] = plte[idx * 3 + 1];
            out_image.pixels[i * 3 + 2] = plte[idx * 3 + 2];
        }
    } else if (bpp == 3) {
        std::memcpy(out_image.pixels.data(), recon.data(), n_px * 3u);
    } else if (bpp == 4) {
        for (size_t i = 0; i < n_px; ++i) {
            out_image.pixels[i * 3 + 0] = recon[i * 4 + 0];
            out_image.pixels[i * 3 + 1] = recon[i * 4 + 1];
            out_image.pixels[i * 3 + 2] = recon[i * 4 + 2];
        }
    } else if (bpp == 1) {
        for (size_t i = 0; i < n_px; ++i) {
            out_image.pixels[i * 3 + 0] = recon[i];
            out_image.pixels[i * 3 + 1] = recon[i];
            out_image.pixels[i * 3 + 2] = recon[i];
        }
    } else {
        for (size_t i = 0; i < n_px; ++i) {
            out_image.pixels[i * 3 + 0] = recon[i * 2];
            out_image.pixels[i * 3 + 1] = recon[i * 2];
            out_image.pixels[i * 3 + 2] = recon[i * 2];
        }
    }
    return true;
}

bool load_png(const std::string& path, ImageRgb8& out_image, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "Failed to open PNG file: " + path;
        return false;
    }
    const std::streamsize sz = in.tellg();
    if (sz <= 0) {
        error = "Empty PNG file: " + path;
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        error = "Failed reading PNG file: " + path;
        return false;
    }
    return decode_png_memory(buf.data(), buf.size(), out_image, error);
}

bool load_ppm(const std::string& path, ImageRgb8& out_image, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "Failed to open PPM file: " + path;
        return false;
    }
    std::string magic;
    int w = 0, h = 0, maxv = 0;
    in >> magic >> w >> h >> maxv;
    if (magic != "P6" || w <= 0 || h <= 0 || maxv != 255) {
        error = "Invalid P6 PPM header in " + path;
        return false;
    }
    in.get(); // consume single whitespace
    out_image.width = w;
    out_image.height = h;
    out_image.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    if (!in.read(reinterpret_cast<char*>(out_image.pixels.data()), static_cast<std::streamsize>(out_image.pixels.size()))) {
        error = "Truncated PPM pixel payload in " + path;
        return false;
    }
    return true;
}

bool load_image_auto(const std::string& path, ImageRgb8& out_image, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "Failed to open image: " + path;
        return false;
    }
    uint8_t hdr[8]{};
    in.read(reinterpret_cast<char*>(hdr), 8);
    in.close();
    if (hdr[0] == 0x89u && hdr[1] == 0x50u && hdr[2] == 0x4Eu && hdr[3] == 0x47u) {
        return load_png(path, out_image, error);
    }
    if (hdr[0] == 'P' && hdr[1] == '6') {
        return load_ppm(path, out_image, error);
    }
    error = "Unsupported image format (expected PNG or P6 PPM): " + path;
    return false;
}

// ============================================================================
// Mitchell-Netravali (B=1/3, C=1/3) Cubic Resampler & Anti-Overshoot De-Halo
// ============================================================================

namespace {

float mitchell_weight(float x) noexcept {
    x = std::fabs(x);
    constexpr float B = 1.0f / 3.0f;
    constexpr float C = 1.0f / 3.0f;
    if (x < 1.0f) {
        return ((12.0f - 9.0f * B - 6.0f * C) * (x * x * x) +
                (-18.0f + 12.0f * B + 6.0f * C) * (x * x) +
                (6.0f - 2.0f * B)) / 6.0f;
    }
    if (x < 2.0f) {
        return ((-B - 6.0f * C) * (x * x * x) +
                (6.0f * B + 30.0f * C) * (x * x) +
                (-12.0f * B - 48.0f * C) * x +
                (8.0f * B + 24.0f * C)) / 6.0f;
    }
    return 0.0f;
}

} // namespace

ImageRgb8 resize_mitchell_rgb8(const ImageRgb8& src, int dst_width, int dst_height) {
    ImageRgb8 out;
    if (!src.valid() || dst_width <= 0 || dst_height <= 0) return out;
    if (src.width == dst_width && src.height == dst_height) return src;

    out.width = dst_width;
    out.height = dst_height;
    out.pixels.resize(static_cast<size_t>(dst_width) * static_cast<size_t>(dst_height) * 3u);

    // Separable horizontal pass (src_h x dst_w) -> vertical pass (dst_h x dst_w)
    const float sx = static_cast<float>(src.width) / static_cast<float>(dst_width);
    const float sy = static_cast<float>(src.height) / static_cast<float>(dst_height);
    const float filter_scale_x = std::max(1.0f, sx);
    const float filter_scale_y = std::max(1.0f, sy);
    const float rad_x = 2.0f * filter_scale_x;
    const float rad_y = 2.0f * filter_scale_y;

    std::vector<float> tmp(static_cast<size_t>(src.height) * static_cast<size_t>(dst_width) * 3u, 0.0f);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(src.height * dst_width >= 16384)
#endif
    for (int y = 0; y < src.height; ++y) {
        const uint8_t* srow = src.pixels.data() + static_cast<size_t>(y) * src.width * 3u;
        float* trow = tmp.data() + static_cast<size_t>(y) * dst_width * 3u;
        for (int dx = 0; dx < dst_width; ++dx) {
            const float center = (static_cast<float>(dx) + 0.5f) * sx - 0.5f;
            const int left = std::max(0, static_cast<int>(std::floor(center - rad_x)));
            const int right = std::min(src.width - 1, static_cast<int>(std::ceil(center + rad_x)));
            float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
            for (int ix = left; ix <= right; ++ix) {
                const float w = mitchell_weight((static_cast<float>(ix) - center) / filter_scale_x);
                if (w == 0.0f) continue;
                r += w * static_cast<float>(srow[ix * 3 + 0]);
                g += w * static_cast<float>(srow[ix * 3 + 1]);
                b += w * static_cast<float>(srow[ix * 3 + 2]);
                wsum += w;
            }
            const float inv = wsum > 1e-6f ? (1.0f / wsum) : 1.0f;
            trow[dx * 3 + 0] = r * inv;
            trow[dx * 3 + 1] = g * inv;
            trow[dx * 3 + 2] = b * inv;
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(dst_height * dst_width >= 16384)
#endif
    for (int dy = 0; dy < dst_height; ++dy) {
        const float center = (static_cast<float>(dy) + 0.5f) * sy - 0.5f;
        const int top = std::max(0, static_cast<int>(std::floor(center - rad_y)));
        const int bot = std::min(src.height - 1, static_cast<int>(std::ceil(center + rad_y)));
        uint8_t* drow = out.pixels.data() + static_cast<size_t>(dy) * dst_width * 3u;
        for (int dx = 0; dx < dst_width; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
            for (int iy = top; iy <= bot; ++iy) {
                const float w = mitchell_weight((static_cast<float>(iy) - center) / filter_scale_y);
                if (w == 0.0f) continue;
                const float* p = tmp.data() + (static_cast<size_t>(iy) * dst_width + dx) * 3u;
                r += w * p[0];
                g += w * p[1];
                b += w * p[2];
                wsum += w;
            }
            const float inv = wsum > 1e-6f ? (1.0f / wsum) : 1.0f;
            drow[dx * 3 + 0] = static_cast<uint8_t>(std::clamp(r * inv, 0.0f, 255.0f) + 0.5f);
            drow[dx * 3 + 1] = static_cast<uint8_t>(std::clamp(g * inv, 0.0f, 255.0f) + 0.5f);
            drow[dx * 3 + 2] = static_cast<uint8_t>(std::clamp(b * inv, 0.0f, 255.0f) + 0.5f);
        }
    }
    return out;
}

void apply_dehalo_rgb8(ImageRgb8& img, float strength, float overshoot_limit) noexcept {
    if (!img.valid() || strength <= 1e-4f || img.width < 3 || img.height < 3) return;
    const std::vector<uint8_t> orig = img.pixels;
    const int w = img.width;
    const int h = img.height;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(w * h >= 32768)
#endif
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
            for (int c = 0; c < 3; ++c) {
                float nb_min = 255.0f, nb_max = 0.0f, nb_sum = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float v = static_cast<float>(orig[(static_cast<size_t>(y + dy) * w + (x + dx)) * 3u + c]);
                        nb_sum += v;
                        if (v < nb_min) nb_min = v;
                        if (v > nb_max) nb_max = v;
                    }
                }
                const float cur = static_cast<float>(orig[idx + c]);
                const float blur = nb_sum * (1.0f / 9.0f);
                const float sharp = cur + strength * (cur - blur);
                // Anti-overshoot clamp: prevents ringing halos around high-contrast edges
                const float clamped = std::clamp(sharp, nb_min - overshoot_limit, nb_max + overshoot_limit);
                img.pixels[idx + c] = static_cast<uint8_t>(std::clamp(clamped, 0.0f, 255.0f) + 0.5f);
            }
        }
    }
}

// ============================================================================
// Tiled RRDBNet ESRGAN Upscaler (Safetensors / GGUF)
// ============================================================================

namespace {

void leaky_relu_inplace(float* x, size_t n, float alpha = 0.2f) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (x[i] < 0.0f) x[i] *= alpha;
    }
}

} // namespace

EsrganUpscaler::EsrganUpscaler(const WeightArchive& archive,
                               IDiffBackend& backend,
                               int scale,
                               int num_blocks,
                               int num_feat,
                               int num_grow)
    : archive_(&archive),
      backend_(&backend),
      scale_(scale),
      num_blocks_(num_blocks),
      num_feat_(num_feat),
      num_grow_(num_grow),
      arena_(16u * 1024u * 1024u) {}

std::unique_ptr<EsrganUpscaler> EsrganUpscaler::create_auto(const WeightArchive& archive,
                                                            IDiffBackend& backend,
                                                            std::string& error) {
    auto cf = archive.find_tensor("conv_first.weight");
    auto cl = archive.find_tensor("conv_last.weight");
    if (!cf || !cl || cf->shape.dims.size() != 4) {
        error = "Archive does not contain RRDBNet ESRGAN weights (conv_first.weight / conv_last.weight)";
        return nullptr;
    }
    const int num_feat = static_cast<int>(cf->shape.dims[0]);
    int num_blocks = 0;
    while (archive.find_tensor("body." + std::to_string(num_blocks) + ".rdb1.conv1.weight").has_value()) {
        ++num_blocks;
    }
    if (num_blocks == 0) {
        error = "RRDBNet archive contains zero body RRDB blocks";
        return nullptr;
    }
    auto c1 = archive.find_tensor("body.0.rdb1.conv1.weight");
    const int num_grow = (c1 && c1->shape.dims.size() == 4) ? static_cast<int>(c1->shape.dims[0]) : 32;
    const int scale = archive.find_tensor("conv_up2.weight").has_value() ? 4 : 2;
    return std::make_unique<EsrganUpscaler>(archive, backend, scale, num_blocks, num_feat, num_grow);
}

bool EsrganUpscaler::run_rdb(const std::string& p, const float* in, float* out, int h, int w, std::string& error) {
    const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t nf_sz = static_cast<size_t>(num_feat_) * hw;
    const size_t ng_sz = static_cast<size_t>(num_grow_) * hw;

    // Maintain concatenated feature channels: [x, x1, x2, x3, x4]
    std::vector<float> cat(static_cast<size_t>(num_feat_ + 4 * num_grow_) * hw);
    std::memcpy(cat.data(), in, nf_sz * sizeof(float));

    int cur_ch = num_feat_;
    for (int step = 1; step <= 4; ++step) {
        const std::string cp = p + ".conv" + std::to_string(step);
        auto cw = archive_->find_tensor(cp + ".weight");
        auto cb = archive_->find_tensor(cp + ".bias");
        if (!cw || !cw->valid()) { error = "Missing ESRGAN " + cp; return false; }
        float* dst = cat.data() + static_cast<size_t>(cur_ch) * hw;
        if (!backend_->conv2d_nchw(cat.data(), *cw, cb ? &(*cb) : nullptr, dst, cur_ch, h, w, num_grow_, 3, 3, 1, 1, &arena_)) {
            error = "ESRGAN RDB conv failed: " + cp;
            return false;
        }
        leaky_relu_inplace(dst, ng_sz, 0.2f);
        cur_ch += num_grow_;
    }

    auto cw5 = archive_->find_tensor(p + ".conv5.weight");
    auto cb5 = archive_->find_tensor(p + ".conv5.bias");
    if (!cw5 || !cw5->valid()) { error = "Missing ESRGAN " + p + ".conv5.weight"; return false; }
    if (!backend_->conv2d_nchw(cat.data(), *cw5, cb5 ? &(*cb5) : nullptr, out, cur_ch, h, w, num_feat_, 3, 3, 1, 1, &arena_)) {
        error = "ESRGAN RDB conv5 failed: " + p;
        return false;
    }
    for (size_t i = 0; i < nf_sz; ++i) out[i] = out[i] * 0.2f + in[i];
    return true;
}

bool EsrganUpscaler::upscale_tile(const float* in_chw, int h, int w, float* out_chw, std::string& error) {
    auto cf_w = archive_->find_tensor("conv_first.weight");
    auto cf_b = archive_->find_tensor("conv_first.bias");
    if (!cf_w) { error = "Missing conv_first.weight"; return false; }

    const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
    const size_t nf_sz = static_cast<size_t>(num_feat_) * hw;

    std::vector<float> feat(nf_sz);
    if (!backend_->conv2d_nchw(in_chw, *cf_w, cf_b ? &(*cf_b) : nullptr, feat.data(), 3, h, w, num_feat_, 3, 3, 1, 1, &arena_)) {
        return false;
    }

    std::vector<float> body = feat;
    std::vector<float> tmp1(nf_sz), tmp2(nf_sz);
    for (int b = 0; b < num_blocks_; ++b) {
        const std::string bp = "body." + std::to_string(b);
        if (!run_rdb(bp + ".rdb1", body.data(), tmp1.data(), h, w, error)) return false;
        if (!run_rdb(bp + ".rdb2", tmp1.data(), tmp2.data(), h, w, error)) return false;
        if (!run_rdb(bp + ".rdb3", tmp2.data(), tmp1.data(), h, w, error)) return false;
        for (size_t i = 0; i < nf_sz; ++i) body[i] += 0.2f * tmp1[i];
    }

    auto cb_w = archive_->find_tensor("conv_body.weight");
    auto cb_b = archive_->find_tensor("conv_body.bias");
    if (!cb_w) { error = "Missing conv_body.weight"; return false; }
    if (!backend_->conv2d_nchw(body.data(), *cb_w, cb_b ? &(*cb_b) : nullptr, tmp1.data(), num_feat_, h, w, num_feat_, 3, 3, 1, 1, &arena_)) {
        return false;
    }
    for (size_t i = 0; i < nf_sz; ++i) feat[i] += tmp1[i];

    int ch_h = h, ch_w = w;
    for (int up_idx = 1; up_idx <= (scale_ == 4 ? 2 : 1); ++up_idx) {
        const std::string up_name = "conv_up" + std::to_string(up_idx);
        auto uw = archive_->find_tensor(up_name + ".weight");
        auto ub = archive_->find_tensor(up_name + ".bias");
        if (!uw) { error = "Missing " + up_name + ".weight"; return false; }
        const int nh = ch_h * 2;
        const int nw = ch_w * 2;
        std::vector<float> up_near(static_cast<size_t>(num_feat_) * nh * nw);
        backend_->upsample_nearest2x(feat.data(), up_near.data(), num_feat_, ch_h, ch_w);
        feat.resize(static_cast<size_t>(num_feat_) * nh * nw);
        if (!backend_->conv2d_nchw(up_near.data(), *uw, ub ? &(*ub) : nullptr, feat.data(), num_feat_, nh, nw, num_feat_, 3, 3, 1, 1, &arena_)) {
            return false;
        }
        leaky_relu_inplace(feat.data(), feat.size(), 0.2f);
        ch_h = nh;
        ch_w = nw;
    }

    auto hr_w = archive_->find_tensor("conv_hr.weight");
    auto hr_b = archive_->find_tensor("conv_hr.bias");
    auto cl_w = archive_->find_tensor("conv_last.weight");
    auto cl_b = archive_->find_tensor("conv_last.bias");
    if (!hr_w || !cl_w) { error = "Missing conv_hr/conv_last"; return false; }

    std::vector<float> hr(feat.size());
    if (!backend_->conv2d_nchw(feat.data(), *hr_w, hr_b ? &(*hr_b) : nullptr, hr.data(), num_feat_, ch_h, ch_w, num_feat_, 3, 3, 1, 1, &arena_)) {
        return false;
    }
    leaky_relu_inplace(hr.data(), hr.size(), 0.2f);
    if (!backend_->conv2d_nchw(hr.data(), *cl_w, cl_b ? &(*cl_b) : nullptr, out_chw, num_feat_, ch_h, ch_w, 3, 3, 3, 1, 1, &arena_)) {
        return false;
    }
    return true;
}

bool EsrganUpscaler::upscale(const ImageRgb8& input,
                             ImageRgb8& output,
                             std::string& error,
                             int tile_size,
                             int tile_overlap,
                             bool apply_dehalo) {
    if (!input.valid()) {
        error = "Invalid input image for ESRGAN upscale";
        return false;
    }
    const int ih = input.height;
    const int iw = input.width;
    const int oh = ih * scale_;
    const int ow = iw * scale_;
    const size_t out_hw = static_cast<size_t>(oh) * static_cast<size_t>(ow);

    std::vector<float> accum(3u * out_hw, 0.0f);
    std::vector<float> wmap(out_hw, 0.0f);

    const int tsz = (tile_size <= 0) ? std::max(ih, iw) : std::max(16, tile_size);
    const int ovl = std::clamp(tile_overlap, 0, tsz / 2 - 1);
    const int stride = std::max(1, tsz - ovl);

    auto make_starts = [](int total, int sz, int st) {
        std::vector<int> starts;
        for (int s = 0; s < total; s += st) {
            if (s + sz >= total) { starts.push_back(std::max(0, total - sz)); break; }
            starts.push_back(s);
        }
        return starts;
    };

    const auto ys = make_starts(ih, tsz, stride);
    const auto xs = make_starts(iw, tsz, stride);
    arena_.reset(false);

    for (size_t yi = 0; yi < ys.size(); ++yi) {
        const int y0 = ys[yi];
        const int th = std::min(tsz, ih - y0);
        for (size_t xi = 0; xi < xs.size(); ++xi) {
            const int x0 = xs[xi];
            const int tw = std::min(tsz, iw - x0);

            std::vector<float> in_tile(3u * static_cast<size_t>(th) * static_cast<size_t>(tw));
            const size_t in_hw = static_cast<size_t>(th) * static_cast<size_t>(tw);
            for (int r = 0; r < th; ++r) {
                for (int c = 0; c < tw; ++c) {
                    const size_t sidx = (static_cast<size_t>(y0 + r) * iw + (x0 + c)) * 3u;
                    const size_t tidx = static_cast<size_t>(r) * tw + c;
                    in_tile[0 * in_hw + tidx] = static_cast<float>(input.pixels[sidx + 0]) * (1.0f / 255.0f);
                    in_tile[1 * in_hw + tidx] = static_cast<float>(input.pixels[sidx + 1]) * (1.0f / 255.0f);
                    in_tile[2 * in_hw + tidx] = static_cast<float>(input.pixels[sidx + 2]) * (1.0f / 255.0f);
                }
            }

            const int oth = th * scale_;
            const int otw = tw * scale_;
            const size_t tile_hw = static_cast<size_t>(oth) * static_cast<size_t>(otw);
            std::vector<float> out_tile(3u * tile_hw);
            if (!upscale_tile(in_tile.data(), th, tw, out_tile.data(), error)) return false;

            const int fth = ovl * scale_;
            const bool bt = (yi > 0) && fth > 0;
            const bool bb = (yi + 1 < ys.size()) && fth > 0;
            const bool bl = (xi > 0) && fth > 0;
            const bool br = (xi + 1 < xs.size()) && fth > 0;

            for (int r = 0; r < oth; ++r) {
                float wy = 1.0f;
                if (bt && r < fth) wy = std::min(wy, static_cast<float>(r + 1) / static_cast<float>(fth + 1));
                if (bb && r >= oth - fth) wy = std::min(wy, static_cast<float>(oth - r) / static_cast<float>(fth + 1));
                for (int c = 0; c < otw; ++c) {
                    float wx = 1.0f;
                    if (bl && c < fth) wx = std::min(wx, static_cast<float>(c + 1) / static_cast<float>(fth + 1));
                    if (br && c >= otw - fth) wx = std::min(wx, static_cast<float>(otw - c) / static_cast<float>(fth + 1));
                    const float wgt = wy * wx;
                    const size_t dst_idx = static_cast<size_t>(y0 * scale_ + r) * ow + (x0 * scale_ + c);
                    const size_t src_idx = static_cast<size_t>(r) * otw + c;
                    wmap[dst_idx] += wgt;
                    accum[0 * out_hw + dst_idx] += wgt * out_tile[0 * tile_hw + src_idx];
                    accum[1 * out_hw + dst_idx] += wgt * out_tile[1 * tile_hw + src_idx];
                    accum[2 * out_hw + dst_idx] += wgt * out_tile[2 * tile_hw + src_idx];
                }
            }
        }
    }

    output.width = ow;
    output.height = oh;
    output.pixels.resize(out_hw * 3u);
    for (size_t i = 0; i < out_hw; ++i) {
        const float inv = wmap[i] > 1e-8f ? (1.0f / wmap[i]) : 0.0f;
        output.pixels[i * 3 + 0] = static_cast<uint8_t>(std::clamp(accum[0 * out_hw + i] * inv, 0.0f, 1.0f) * 255.0f + 0.5f);
        output.pixels[i * 3 + 1] = static_cast<uint8_t>(std::clamp(accum[1 * out_hw + i] * inv, 0.0f, 1.0f) * 255.0f + 0.5f);
        output.pixels[i * 3 + 2] = static_cast<uint8_t>(std::clamp(accum[2 * out_hw + i] * inv, 0.0f, 1.0f) * 255.0f + 0.5f);
    }

    if (apply_dehalo) {
        apply_dehalo_rgb8(output, 0.22f, 6.0f);
    }
    return true;
}

// ============================================================================
// Golden Parity Harness Metrics (MSE, PSNR dB, Windowed 8x8 SSIM, Cosine)
// ============================================================================

ImageParityMetrics compute_image_parity(const ImageRgb8& a, const ImageRgb8& b) noexcept {
    ImageParityMetrics m{};
    if (!a.valid() || !b.valid() || a.width != b.width || a.height != b.height) {
        return m;
    }
    m.valid = true;

    const size_t n = a.pixels.size();
    double sum_sq_err = 0.0;
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    int max_d = 0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a.pixels[i]);
        const double vb = static_cast<double>(b.pixels[i]);
        const double diff = va - vb;
        sum_sq_err += diff * diff;
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
        const int ad = std::abs(static_cast<int>(a.pixels[i]) - static_cast<int>(b.pixels[i]));
        if (ad > max_d) max_d = ad;
    }
    m.mse = sum_sq_err / static_cast<double>(std::max<size_t>(1, n));
    m.psnr_db = (m.mse <= 1e-12) ? 99.99 : (10.0 * std::log10((255.0 * 255.0) / m.mse));
    m.cosine = (norm_a > 1e-12 && norm_b > 1e-12) ? (dot / (std::sqrt(norm_a) * std::sqrt(norm_b))) : 1.0;
    m.max_abs_diff = max_d;

    // Windowed 8x8 luminance SSIM (standard C1=(0.01*255)^2, C2=(0.03*255)^2)
    constexpr double C1 = 6.5025;
    constexpr double C2 = 58.5225;
    const int w = a.width;
    const int h = a.height;
    const int step = (w >= 16 && h >= 16) ? 8 : std::max(1, std::min(w, h));
    double ssim_sum = 0.0;
    int ssim_cnt = 0;
    for (int y0 = 0; y0 + step <= h; y0 += step) {
        for (int x0 = 0; x0 + step <= w; x0 += step) {
            double ma = 0.0, mb = 0.0;
            const int cnt = step * step;
            for (int y = y0; y < y0 + step; ++y) {
                for (int x = x0; x < x0 + step; ++x) {
                    const size_t i = (static_cast<size_t>(y) * w + x) * 3u;
                    ma += 0.299 * a.pixels[i] + 0.587 * a.pixels[i + 1] + 0.114 * a.pixels[i + 2];
                    mb += 0.299 * b.pixels[i] + 0.587 * b.pixels[i + 1] + 0.114 * b.pixels[i + 2];
                }
            }
            ma /= cnt;
            mb /= cnt;
            double va = 0.0, vb = 0.0, cov = 0.0;
            for (int y = y0; y < y0 + step; ++y) {
                for (int x = x0; x < x0 + step; ++x) {
                    const size_t i = (static_cast<size_t>(y) * w + x) * 3u;
                    const double la = (0.299 * a.pixels[i] + 0.587 * a.pixels[i + 1] + 0.114 * a.pixels[i + 2]) - ma;
                    const double lb = (0.299 * b.pixels[i] + 0.587 * b.pixels[i + 1] + 0.114 * b.pixels[i + 2]) - mb;
                    va += la * la;
                    vb += lb * lb;
                    cov += la * lb;
                }
            }
            va /= cnt;
            vb /= cnt;
            cov /= cnt;
            const double num = (2.0 * ma * mb + C1) * (2.0 * cov + C2);
            const double den = (ma * ma + mb * mb + C1) * (va + vb + C2);
            ssim_sum += (den > 1e-12) ? (num / den) : 1.0;
            ++ssim_cnt;
        }
    }
    m.ssim = (ssim_cnt > 0) ? (ssim_sum / static_cast<double>(ssim_cnt)) : 1.0;
    return m;
}

} // namespace haven_diff
