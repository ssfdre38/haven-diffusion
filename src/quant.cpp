// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/quant.hpp"
#include "haven_diff/compute.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define HAVEN_DIFF_QUANT_AVX2 1
#else
#define HAVEN_DIFF_QUANT_AVX2 0
#endif

namespace haven_diff::quant {

namespace {

// Standard 16-entry symmetric non-linear codebook for IQ4_NL / IQ4_XS
alignas(16) constexpr int8_t kIq4Grid[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline void unpack_q4k_scale_min(int idx, const uint8_t* scales, uint8_t& sc, uint8_t& mn) noexcept {
    if (idx < 4) {
        sc = scales[idx] & 63u;
        mn = scales[idx + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[idx + 4] & 0x0Fu) | ((scales[idx - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[idx + 4] >> 4)   | ((scales[idx]     >> 6) << 4));
    }
}

#if HAVEN_DIFF_QUANT_AVX2
inline float hsum256(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Dot 16 signed int8 weights against 16 floats using two 8-wide AVX2 FMAs
inline __m256 dot16_i8_f32(__m128i q16, const float* a) noexcept {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16, 8)));
    __m256 acc = _mm256_mul_ps(f0, _mm256_loadu_ps(a));
    return _mm256_fmadd_ps(f1, _mm256_loadu_ps(a + 8), acc);
}

// Dot 16 unsigned uint8 weights against 16 floats
inline __m256 dot16_u8_f32(__m128i q16, const float* a) noexcept {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q16));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q16, 8)));
    __m256 acc = _mm256_mul_ps(f0, _mm256_loadu_ps(a));
    return _mm256_fmadd_ps(f1, _mm256_loadu_ps(a + 8), acc);
}

inline float sum32_f32(const float* a) noexcept {
    __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(a + 8));
    __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(a + 24));
    return hsum256(_mm256_add_ps(s0, s1));
}
#endif

// ---- Dequantizers ----

void dequant_q4_0(const BlockQ4_0* blocks, float* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const uint8_t* q = blocks[b].qs;
        float* out = dst + b * 32u;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * static_cast<float>(static_cast<int>(q[j] & 0x0Fu) - 8);
            out[j + 16] = d * static_cast<float>(static_cast<int>(q[j] >> 4)    - 8);
        }
    }
}

void dequant_q8_0(const BlockQ8_0* blocks, float* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const int8_t* q = blocks[b].qs;
        float* out = dst + b * 32u;
        for (int j = 0; j < 32; ++j) {
            out[j] = d * static_cast<float>(q[j]);
        }
    }
}

void dequant_q4_k(const BlockQ4_K* blocks, float* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const float dmin = compute::f16_to_f32(blocks[b].dmin);
        float* out = dst + b * 256u;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            unpack_q4k_scale_min(2 * g + 0, blocks[b].scales, sc0, m0);
            unpack_q4k_scale_min(2 * g + 1, blocks[b].scales, sc1, m1);

            const float d0 = d * static_cast<float>(sc0);
            const float min0 = dmin * static_cast<float>(m0);
            const float d1 = d * static_cast<float>(sc1);
            const float min1 = dmin * static_cast<float>(m1);

            const uint8_t* q = blocks[b].qs + g * 32;
            float* o0 = out + g * 64;
            float* o1 = o0 + 32;
            for (int l = 0; l < 32; ++l) {
                o0[l] = d0 * static_cast<float>(q[l] & 0x0Fu) - min0;
                o1[l] = d1 * static_cast<float>(q[l] >> 4)    - min1;
            }
        }
    }
}

void dequant_q6_k(const BlockQ6_K* blocks, float* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        float* out = dst + b * 256u;

        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blocks[b].ql + half * 64;
            const uint8_t* qh = blocks[b].qh + half * 32;
            const int8_t* sc = blocks[b].scales + half * 8;
            float* oh = out + half * 128;

            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;

                oh[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                oh[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                oh[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                oh[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
        }
    }
}

void dequant_iq4_nl(const BlockIQ4_NL* blocks, float* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const uint8_t* q = blocks[b].qs;
        float* out = dst + b * 32u;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * static_cast<float>(kIq4Grid[q[j] & 0x0Fu]);
            out[j + 16] = d * static_cast<float>(kIq4Grid[q[j] >> 4]);
        }
    }
}

void dequant_iq4_xs(const BlockIQ4_XS* blocks, float* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        float* out = dst + b * 256u;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((blocks[b].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((blocks[b].scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = blocks[b].qs + ib * 16;
            float* sub = out + ib * 32;
            for (int j = 0; j < 16; ++j) {
                sub[j]      = dl * static_cast<float>(kIq4Grid[q[j] & 0x0Fu]);
                sub[j + 16] = dl * static_cast<float>(kIq4Grid[q[j] >> 4]);
            }
        }
    }
}

// ---- Fused AVX2+FMA Dot Products ----

float dot_q8_0(const float* a, const BlockQ8_0* blocks, size_t n_blocks) noexcept {
#if HAVEN_DIFF_QUANT_AVX2
    __m256 total = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const int8_t* q = blocks[b].qs;
        const float* ax = a + b * 32u;
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
        const __m256 blk = _mm256_add_ps(dot16_i8_f32(q0, ax), dot16_i8_f32(q1, ax + 16));
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), blk, total);
    }
    return hsum256(total);
#else
    float sum = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const float* ax = a + b * 32u;
        float blk = 0.0f;
        for (int j = 0; j < 32; ++j) blk += ax[j] * static_cast<float>(blocks[b].qs[j]);
        sum += d * blk;
    }
    return sum;
#endif
}

float dot_q4_0(const float* a, const BlockQ4_0* blocks, size_t n_blocks) noexcept {
#if HAVEN_DIFF_QUANT_AVX2
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i bias_8 = _mm_set1_epi8(8);
    __m256 total = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const float* ax = a + b * 32u;
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
        const __m128i q_lo = _mm_sub_epi8(_mm_and_si128(packed, mask_0f), bias_8);
        const __m128i q_hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f), bias_8);
        const __m256 blk = _mm256_add_ps(dot16_i8_f32(q_lo, ax), dot16_i8_f32(q_hi, ax + 16));
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), blk, total);
    }
    return hsum256(total);
#else
    float sum = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const uint8_t* q = blocks[b].qs;
        const float* ax = a + b * 32u;
        float blk = 0.0f;
        for (int j = 0; j < 16; ++j) {
            blk += ax[j]      * static_cast<float>(static_cast<int>(q[j] & 0x0Fu) - 8);
            blk += ax[j + 16] * static_cast<float>(static_cast<int>(q[j] >> 4)    - 8);
        }
        sum += d * blk;
    }
    return sum;
#endif
}

float dot_q4_k(const float* a, const BlockQ4_K* blocks, size_t n_blocks) noexcept {
#if HAVEN_DIFF_QUANT_AVX2
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const float dmin = compute::f16_to_f32(blocks[b].dmin);
        const float* ax = a + b * 256u;

        __m256 acc_pos = _mm256_setzero_ps();
        float acc_min = 0.0f;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            unpack_q4k_scale_min(2 * g + 0, blocks[b].scales, sc0, m0);
            unpack_q4k_scale_min(2 * g + 1, blocks[b].scales, sc1, m1);

            const uint8_t* q = blocks[b].qs + g * 32;
            const float* a0 = ax + g * 64;
            const float* a1 = a0 + 32;

            const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));

            const __m128i lo0 = _mm_and_si128(p0, mask_0f);
            const __m128i lo1 = _mm_and_si128(p1, mask_0f);
            const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_0f);
            const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_0f);

            const __m256 dot0 = _mm256_add_ps(dot16_u8_f32(lo0, a0), dot16_u8_f32(lo1, a0 + 16));
            const __m256 dot1 = _mm256_add_ps(dot16_u8_f32(hi0, a1), dot16_u8_f32(hi1, a1 + 16));

            acc_pos = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(sc0)), dot0, acc_pos);
            acc_pos = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(sc1)), dot1, acc_pos);

            acc_min += static_cast<float>(m0) * sum32_f32(a0) + static_cast<float>(m1) * sum32_f32(a1);
        }
        total += d * hsum256(acc_pos) - dmin * acc_min;
    }
    return total;
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const float dmin = compute::f16_to_f32(blocks[b].dmin);
        const float* ax = a + b * 256u;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            unpack_q4k_scale_min(2 * g + 0, blocks[b].scales, sc0, m0);
            unpack_q4k_scale_min(2 * g + 1, blocks[b].scales, sc1, m1);
            const uint8_t* q = blocks[b].qs + g * 32;
            const float* a0 = ax + g * 64;
            const float* a1 = a0 + 32;
            float s0 = 0.0f, sum_a0 = 0.0f, s1 = 0.0f, sum_a1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                s0 += a0[l] * static_cast<float>(q[l] & 0x0Fu);
                sum_a0 += a0[l];
                s1 += a1[l] * static_cast<float>(q[l] >> 4);
                sum_a1 += a1[l];
            }
            total += d * (static_cast<float>(sc0) * s0 + static_cast<float>(sc1) * s1) -
                     dmin * (static_cast<float>(m0) * sum_a0 + static_cast<float>(m1) * sum_a1);
        }
    }
    return total;
#endif
}

float dot_q6_k(const float* a, const BlockQ6_K* blocks, size_t n_blocks) noexcept {
#if HAVEN_DIFF_QUANT_AVX2
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i mask_03 = _mm_set1_epi8(0x03);
    const __m128i bias_32 = _mm_set1_epi8(32);

    __m256 total = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        __m256 blk_acc = _mm256_setzero_ps();

        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blocks[b].ql + half * 64;
            const uint8_t* qh = blocks[b].qh + half * 32;
            const int8_t* sc = blocks[b].scales + half * 8;
            const float* ah = a + b * 256u + half * 128;

            for (int is = 0; is < 2; ++is) {
                const int off = is * 16;
                const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off));
                const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off + 32));
                const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));

                const __m128i q1 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(ql0, mask_0f),
                                 _mm_slli_epi16(_mm_and_si128(qhv, mask_03), 4)),
                    bias_32);
                const __m128i q2 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(ql1, mask_0f),
                                 _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), mask_03), 4)),
                    bias_32);
                const __m128i q3 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_0f),
                                 _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), mask_03), 4)),
                    bias_32);
                const __m128i q4 = _mm_sub_epi8(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_0f),
                                 _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), mask_03), 4)),
                    bias_32);

                blk_acc = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(sc[is + 0])), dot16_i8_f32(q1, ah + off +  0), blk_acc);
                blk_acc = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(sc[is + 2])), dot16_i8_f32(q2, ah + off + 32), blk_acc);
                blk_acc = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(sc[is + 4])), dot16_i8_f32(q3, ah + off + 64), blk_acc);
                blk_acc = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(sc[is + 6])), dot16_i8_f32(q4, ah + off + 96), blk_acc);
            }
        }
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), blk_acc, total);
    }
    return hsum256(total);
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        float blk = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blocks[b].ql + half * 64;
            const uint8_t* qh = blocks[b].qh + half * 32;
            const int8_t* sc = blocks[b].scales + half * 8;
            const float* ah = a + b * 256u + half * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                blk += static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * ah[l +  0];
                blk += static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * ah[l + 32];
                blk += static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * ah[l + 64];
                blk += static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * ah[l + 96];
            }
        }
        total += d * blk;
    }
    return total;
#endif
}

float dot_iq4_nl(const float* a, const BlockIQ4_NL* blocks, size_t n_blocks) noexcept {
#if HAVEN_DIFF_QUANT_AVX2
    const __m128i vgrid = _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4Grid));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const float* ax = a + b * 32u;
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
        const __m128i w_lo = _mm_shuffle_epi8(vgrid, _mm_and_si128(packed, mask_0f));
        const __m128i w_hi = _mm_shuffle_epi8(vgrid, _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f));
        const __m256 blk = _mm256_add_ps(dot16_i8_f32(w_lo, ax), dot16_i8_f32(w_hi, ax + 16));
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), blk, total);
    }
    return hsum256(total);
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        const uint8_t* q = blocks[b].qs;
        const float* ax = a + b * 32u;
        float blk = 0.0f;
        for (int j = 0; j < 16; ++j) {
            blk += ax[j]      * static_cast<float>(kIq4Grid[q[j] & 0x0Fu]);
            blk += ax[j + 16] * static_cast<float>(kIq4Grid[q[j] >> 4]);
        }
        total += d * blk;
    }
    return total;
#endif
}

float dot_iq4_xs(const float* a, const BlockIQ4_XS* blocks, size_t n_blocks) noexcept {
#if HAVEN_DIFF_QUANT_AVX2
    const __m128i vgrid = _mm_load_si128(reinterpret_cast<const __m128i*>(kIq4Grid));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        __m256 sb_acc = _mm256_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((blocks[b].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((blocks[b].scales_h >> (2 * ib)) & 3u) << 4));
            const float sub_scale = static_cast<float>(ls - 32);
            const float* ax = a + b * 256u + ib * 32;
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs + ib * 16));
            const __m128i w_lo = _mm_shuffle_epi8(vgrid, _mm_and_si128(packed, mask_0f));
            const __m128i w_hi = _mm_shuffle_epi8(vgrid, _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f));
            const __m256 sub_dot = _mm256_add_ps(dot16_i8_f32(w_lo, ax), dot16_i8_f32(w_hi, ax + 16));
            sb_acc = _mm256_fmadd_ps(_mm256_set1_ps(sub_scale), sub_dot, sb_acc);
        }
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), sb_acc, total);
    }
    return hsum256(total);
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = compute::f16_to_f32(blocks[b].d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((blocks[b].scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((blocks[b].scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = blocks[b].qs + ib * 16;
            const float* ax = a + b * 256u + ib * 32;
            float blk = 0.0f;
            for (int j = 0; j < 16; ++j) {
                blk += ax[j]      * static_cast<float>(kIq4Grid[q[j] & 0x0Fu]);
                blk += ax[j + 16] * static_cast<float>(kIq4Grid[q[j] >> 4]);
            }
            total += dl * blk;
        }
    }
    return total;
#endif
}

// ---- Reference Clean-Room Quantizers (for round-trip tests & local baking) ----

uint8_t nearest_iq4_index(float scaled_val) noexcept {
    uint8_t best = 0;
    float best_err = std::fabs(scaled_val - static_cast<float>(kIq4Grid[0]));
    for (uint8_t i = 1; i < 16; ++i) {
        const float err = std::fabs(scaled_val - static_cast<float>(kIq4Grid[i]));
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return best;
}

void quant_q8_0(const float* src, BlockQ8_0* blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
        blocks[b].d = compute::f32_to_f16(d);
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp(static_cast<int>(std::lround(x[j] * inv_d)), -127, 127);
            blocks[b].qs[j] = static_cast<int8_t>(q);
        }
    }
}

void quant_q4_0(const float* src, BlockQ4_0* blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 7.5f;
        const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
        blocks[b].d = compute::f32_to_f16(d);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::lround(x[j] * inv_d)) + 8, 0, 15);
            const int q1 = std::clamp(static_cast<int>(std::lround(x[j + 16] * inv_d)) + 8, 0, 15);
            blocks[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

void quant_q4_k(const float* src, BlockQ4_K* blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 256u;
        float sub_scales[8]{};
        float sub_mins[8]{};
        float max_scale = 0.0f;
        float max_min = 0.0f;

        for (int sb = 0; sb < 8; ++sb) {
            const float* s = x + sb * 32;
            float mn = 0.0f, mx = 0.0f;
            for (int l = 0; l < 32; ++l) {
                mn = std::min(mn, s[l]);
                mx = std::max(mx, s[l]);
            }
            const float neg_min = -mn; // non-negative offset
            const float span = mx + neg_min;
            sub_scales[sb] = span / 15.0f;
            sub_mins[sb] = neg_min;
            max_scale = std::max(max_scale, sub_scales[sb]);
            max_min = std::max(max_min, sub_mins[sb]);
        }

        const float d = max_scale / 63.0f;
        const float dmin = max_min / 63.0f;
        blocks[b].d = compute::f32_to_f16(d);
        blocks[b].dmin = compute::f32_to_f16(dmin);
        const float eff_d = compute::f16_to_f32(blocks[b].d);
        const float eff_dmin = compute::f16_to_f32(blocks[b].dmin);

        uint8_t sc_q[8]{};
        uint8_t mn_q[8]{};
        for (int sb = 0; sb < 8; ++sb) {
            sc_q[sb] = eff_d > 0.0f ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(sub_scales[sb] / eff_d)), 0, 63)) : 0;
            mn_q[sb] = eff_dmin > 0.0f ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(sub_mins[sb] / eff_dmin)), 0, 63)) : 0;
        }

        std::memset(blocks[b].scales, 0, sizeof(blocks[b].scales));
        for (int j = 0; j < 4; ++j) {
            blocks[b].scales[j] = static_cast<uint8_t>(sc_q[j] | ((sc_q[j + 4] >> 4) << 6));
            blocks[b].scales[j + 4] = static_cast<uint8_t>(mn_q[j] | ((mn_q[j + 4] >> 4) << 6));
            blocks[b].scales[j + 8] = static_cast<uint8_t>((sc_q[j + 4] & 0x0Fu) | ((mn_q[j + 4] & 0x0Fu) << 4));
        }

        for (int g = 0; g < 4; ++g) {
            const float d0 = eff_d * static_cast<float>(sc_q[2 * g + 0]);
            const float m0 = eff_dmin * static_cast<float>(mn_q[2 * g + 0]);
            const float d1 = eff_d * static_cast<float>(sc_q[2 * g + 1]);
            const float m1 = eff_dmin * static_cast<float>(mn_q[2 * g + 1]);
            const float inv0 = d0 > 0.0f ? (1.0f / d0) : 0.0f;
            const float inv1 = d1 > 0.0f ? (1.0f / d1) : 0.0f;

            const float* s0 = x + g * 64;
            const float* s1 = s0 + 32;
            uint8_t* q = blocks[b].qs + g * 32;
            for (int l = 0; l < 32; ++l) {
                const int q0 = std::clamp(static_cast<int>(std::lround((s0[l] + m0) * inv0)), 0, 15);
                const int q1 = std::clamp(static_cast<int>(std::lround((s1[l] + m1) * inv1)), 0, 15);
                q[l] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
}

void quant_q6_k(const float* src, BlockQ6_K* blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 256u;
        float sb_max[16]{};
        float max_sb = 0.0f;
        for (int sb = 0; sb < 16; ++sb) {
            float am = 0.0f;
            for (int l = 0; l < 16; ++l) am = std::max(am, std::fabs(x[sb * 16 + l]));
            sb_max[sb] = am / 31.0f;
            max_sb = std::max(max_sb, sb_max[sb]);
        }

        const float d = max_sb / 127.0f;
        blocks[b].d = compute::f32_to_f16(d);
        const float eff_d = compute::f16_to_f32(blocks[b].d);

        int8_t sc[16]{};
        for (int sb = 0; sb < 16; ++sb) {
            const int s = eff_d > 0.0f ? std::clamp(static_cast<int>(std::lround(sb_max[sb] / eff_d)), 0, 127) : 0;
            sc[sb] = static_cast<int8_t>(s);
            blocks[b].scales[sb] = sc[sb];
        }

        int8_t q_all[256]{};
        for (int sb = 0; sb < 16; ++sb) {
            const float scale = eff_d * static_cast<float>(sc[sb]);
            const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            for (int l = 0; l < 16; ++l) {
                q_all[sb * 16 + l] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(x[sb * 16 + l] * inv)) + 32, 0, 63));
            }
        }

        std::memset(blocks[b].ql, 0, sizeof(blocks[b].ql));
        std::memset(blocks[b].qh, 0, sizeof(blocks[b].qh));
        for (int half = 0; half < 2; ++half) {
            uint8_t* ql = blocks[b].ql + half * 64;
            uint8_t* qh = blocks[b].qh + half * 32;
            const int8_t* qbase = q_all + half * 128;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = static_cast<uint8_t>(qbase[l +  0]);
                const uint8_t q2 = static_cast<uint8_t>(qbase[l + 32]);
                const uint8_t q3 = static_cast<uint8_t>(qbase[l + 64]);
                const uint8_t q4 = static_cast<uint8_t>(qbase[l + 96]);
                ql[l]      = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[l]      = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                                  (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
            }
        }
    }
}

void quant_iq4_nl(const float* src, BlockIQ4_NL* blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 120.0f;
        blocks[b].d = compute::f32_to_f16(d);
        const float eff_d = compute::f16_to_f32(blocks[b].d);
        const float inv_d = eff_d > 0.0f ? (1.0f / eff_d) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t i0 = nearest_iq4_index(x[j] * inv_d);
            const uint8_t i1 = nearest_iq4_index(x[j + 16] * inv_d);
            blocks[b].qs[j] = static_cast<uint8_t>(i0 | (i1 << 4));
        }
    }
}

void quant_iq4_xs(const float* src, BlockIQ4_XS* blocks, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 256u;
        float sb_scale[8]{};
        float max_sb = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(x[ib * 32 + j]));
            sb_scale[ib] = am / 120.0f;
            max_sb = std::max(max_sb, sb_scale[ib]);
        }

        const float d = max_sb / 31.0f;
        blocks[b].d = compute::f32_to_f16(d);
        const float eff_d = compute::f16_to_f32(blocks[b].d);

        blocks[b].scales_h = 0;
        std::memset(blocks[b].scales_l, 0, sizeof(blocks[b].scales_l));

        for (int ib = 0; ib < 8; ++ib) {
            const int ls_signed = eff_d > 0.0f
                ? std::clamp(static_cast<int>(std::lround(sb_scale[ib] / eff_d)), 0, 31)
                : 0;
            const uint32_t ls = static_cast<uint32_t>(ls_signed + 32); // range [32..63]
            blocks[b].scales_l[ib / 2] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (ib & 1)));
            blocks[b].scales_h |= static_cast<uint16_t>(((ls >> 4) & 3u) << (2 * ib));

            const float dl = eff_d * static_cast<float>(ls_signed);
            const float inv_dl = dl > 0.0f ? (1.0f / dl) : 0.0f;
            const float* sub = x + ib * 32;
            uint8_t* q = blocks[b].qs + ib * 16;
            for (int j = 0; j < 16; ++j) {
                const uint8_t i0 = nearest_iq4_index(sub[j] * inv_dl);
                const uint8_t i1 = nearest_iq4_index(sub[j + 16] * inv_dl);
                q[j] = static_cast<uint8_t>(i0 | (i1 << 4));
            }
        }
    }
}

void add_bias_row(float* output, const TensorView& bias, size_t M, size_t N) noexcept {
    if (!bias.valid() || static_cast<size_t>(bias.numel()) < N) return;
    if (bias.dtype == DType::F32) {
        const float* b = bias.as<float>();
        for (size_t m = 0; m < M; ++m) {
            float* row = output + m * N;
            for (size_t n = 0; n < N; ++n) row[n] += b[n];
        }
        return;
    }
    if (bias.dtype == DType::F16) {
        const uint16_t* b = bias.as<uint16_t>();
        for (size_t m = 0; m < M; ++m) {
            float* row = output + m * N;
            for (size_t n = 0; n < N; ++n) row[n] += compute::f16_to_f32(b[n]);
        }
        return;
    }
    if (bias.dtype == DType::BF16) {
        const uint16_t* b = bias.as<uint16_t>();
        for (size_t m = 0; m < M; ++m) {
            float* row = output + m * N;
            for (size_t n = 0; n < N; ++n) row[n] += compute::bf16_to_f32(b[n]);
        }
        return;
    }
    // Quantized 1D bias fallback (e.g., Q4_K / Q8_0 biases found in real GGUF checkpoints)
    alignas(64) float stack_bias[8192];
    if (N <= 8192 && dequantize_row(bias.dtype, bias.data, stack_bias, N)) {
        for (size_t m = 0; m < M; ++m) {
            float* row = output + m * N;
            for (size_t n = 0; n < N; ++n) row[n] += stack_bias[n];
        }
    }
}

} // namespace

bool dequantize_row(DType dtype, const uint8_t* src, float* dst, size_t row_elems) noexcept {
    if (!src || !dst || row_elems == 0) return false;
    const size_t blk = dtype_block_elements(dtype);
    if (blk == 0 || (row_elems % blk) != 0) return false;
    const size_t n_blocks = row_elems / blk;

    switch (dtype) {
        case DType::F32:
            std::memcpy(dst, src, row_elems * sizeof(float));
            return true;
        case DType::F16:
            compute::convert_f16_to_f32(reinterpret_cast<const uint16_t*>(src), dst, row_elems);
            return true;
        case DType::BF16:
            compute::convert_bf16_to_f32(reinterpret_cast<const uint16_t*>(src), dst, row_elems);
            return true;
        case DType::F8_E4M3:
            compute::convert_f8_e4m3_to_f32(src, dst, row_elems);
            return true;
        case DType::Q4_0:
            dequant_q4_0(reinterpret_cast<const BlockQ4_0*>(src), dst, n_blocks);
            return true;
        case DType::Q8_0:
            dequant_q8_0(reinterpret_cast<const BlockQ8_0*>(src), dst, n_blocks);
            return true;
        case DType::Q4_K:
            dequant_q4_k(reinterpret_cast<const BlockQ4_K*>(src), dst, n_blocks);
            return true;
        case DType::Q6_K:
            dequant_q6_k(reinterpret_cast<const BlockQ6_K*>(src), dst, n_blocks);
            return true;
        case DType::IQ4_NL:
            dequant_iq4_nl(reinterpret_cast<const BlockIQ4_NL*>(src), dst, n_blocks);
            return true;
        case DType::IQ4_XS:
            dequant_iq4_xs(reinterpret_cast<const BlockIQ4_XS*>(src), dst, n_blocks);
            return true;
        default:
            return false;
    }
}

bool dequantize_tensor(const TensorView& tv, float* dst, size_t dst_elems) noexcept {
    if (!tv.valid() || !dst) return false;
    const size_t total = static_cast<size_t>(tv.numel());
    if (total == 0 || total > dst_elems) return false;
    if (!dtype_is_quantized(tv.dtype)) {
        return dequantize_row(tv.dtype, tv.data, dst, total);
    }
    const size_t blk_el = dtype_block_elements(tv.dtype);
    const size_t blk_sz = dtype_block_bytes(tv.dtype);
    if (blk_el == 0 || blk_sz == 0) return false;

    const size_t inner = tv.shape.dims.empty() ? 1u : static_cast<size_t>(tv.shape.dims.back());
    if (inner == 0 || (inner % blk_el) != 0) {
        // Fallback flat dequant if inner isn't block-aligned but total is
        return (total % blk_el) == 0 && dequantize_row(tv.dtype, tv.data, dst, total);
    }
    const size_t rows = total / inner;
    const size_t row_bytes = (inner / blk_el) * blk_sz;
    if (rows * row_bytes > tv.byte_size) return false;
    bool ok = true;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(total >= 65536 && rows > 1)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        if (!dequantize_row(tv.dtype, tv.data + static_cast<size_t>(r) * row_bytes,
                            dst + static_cast<size_t>(r) * inner, inner)) {
            ok = false;
        }
    }
    return ok;
}

bool quantize_row(DType dtype, const float* src, uint8_t* dst, size_t row_elems) noexcept {
    if (!src || !dst || row_elems == 0) return false;
    const size_t blk = dtype_block_elements(dtype);
    if (blk == 0 || (row_elems % blk) != 0) return false;
    const size_t n_blocks = row_elems / blk;

    switch (dtype) {
        case DType::Q4_0:
            quant_q4_0(src, reinterpret_cast<BlockQ4_0*>(dst), n_blocks);
            return true;
        case DType::Q8_0:
            quant_q8_0(src, reinterpret_cast<BlockQ8_0*>(dst), n_blocks);
            return true;
        case DType::Q4_K:
            quant_q4_k(src, reinterpret_cast<BlockQ4_K*>(dst), n_blocks);
            return true;
        case DType::Q6_K:
            quant_q6_k(src, reinterpret_cast<BlockQ6_K*>(dst), n_blocks);
            return true;
        case DType::IQ4_NL:
            quant_iq4_nl(src, reinterpret_cast<BlockIQ4_NL*>(dst), n_blocks);
            return true;
        case DType::IQ4_XS:
            quant_iq4_xs(src, reinterpret_cast<BlockIQ4_XS*>(dst), n_blocks);
            return true;
        default:
            return false;
    }
}

float dot_f32_quant(DType dtype, const float* a, const uint8_t* q_row, size_t K) noexcept {
    const size_t blk = dtype_block_elements(dtype);
    if (!a || !q_row || blk == 0 || (K % blk) != 0) return 0.0f;
    const size_t n_blocks = K / blk;

    switch (dtype) {
        case DType::Q4_0:   return dot_q4_0(a, reinterpret_cast<const BlockQ4_0*>(q_row), n_blocks);
        case DType::Q8_0:   return dot_q8_0(a, reinterpret_cast<const BlockQ8_0*>(q_row), n_blocks);
        case DType::Q4_K:   return dot_q4_k(a, reinterpret_cast<const BlockQ4_K*>(q_row), n_blocks);
        case DType::Q6_K:   return dot_q6_k(a, reinterpret_cast<const BlockQ6_K*>(q_row), n_blocks);
        case DType::IQ4_NL: return dot_iq4_nl(a, reinterpret_cast<const BlockIQ4_NL*>(q_row), n_blocks);
        case DType::IQ4_XS: return dot_iq4_xs(a, reinterpret_cast<const BlockIQ4_XS*>(q_row), n_blocks);
        default:            return 0.0f;
    }
}

bool matmul_f32_quant(const float* A,
                      DType weight_dtype,
                      const uint8_t* B_quant,
                      float* C,
                      size_t M,
                      size_t N,
                      size_t K) noexcept {
    if (!A || !B_quant || !C || M == 0 || N == 0 || K == 0) return false;
    const size_t blk_el = dtype_block_elements(weight_dtype);
    const size_t blk_sz = dtype_block_bytes(weight_dtype);
    if (blk_el == 0 || blk_sz == 0 || (K % blk_el) != 0) return false;

    const bool supported = (weight_dtype == DType::Q4_0 || weight_dtype == DType::Q8_0 ||
                            weight_dtype == DType::Q4_K || weight_dtype == DType::Q6_K ||
                            weight_dtype == DType::IQ4_NL || weight_dtype == DType::IQ4_XS);
    if (!supported) return false;

    const size_t row_bytes = (K / blk_el) * blk_sz;

    // For small-M GEMV (M <= 3), stream directly with fused AVX2 quantized dot products (zero dequant buffer).
    if (M <= 3) {
        const int64_t n_rows = static_cast<int64_t>(N);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(M * N * K >= 32768)
#endif
        for (int64_t n = 0; n < n_rows; ++n) {
            const uint8_t* b_row = B_quant + static_cast<size_t>(n) * row_bytes;
            for (size_t m = 0; m < M; ++m) {
                C[m * N + static_cast<size_t>(n)] = dot_f32_quant(weight_dtype, A + m * K, b_row, K);
            }
        }
        return true;
    }

    // For diffusion token batches (M >= 4): dequantize an N-tile x K-chunk ONCE into L2-resident stack scratch
    // and reuse across all M tokens via register-blocked AVX2 FMA micro-kernels!
    constexpr size_t kNTile = 32;
    const size_t kKChunk = (blk_el == 256) ? 256u : 256u; // multiple of both 32 and 256
    const size_t n_tiles = (N + kNTile - 1) / kNTile;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_tiles > 1 && M * N * K >= 32768)
#endif
    for (int64_t nt = 0; nt < static_cast<int64_t>(n_tiles); ++nt) {
        alignas(64) float b_tile[kNTile * 256u]; // 32 KB: fits right in L1/L2 per thread!
        const size_t n0 = static_cast<size_t>(nt) * kNTile;
        const size_t n_cur = std::min(kNTile, N - n0);

        for (size_t m = 0; m < M; ++m) {
            std::fill_n(C + m * N + n0, n_cur, 0.0f);
        }

        for (size_t k0 = 0; k0 < K; k0 += kKChunk) {
            const size_t kc = std::min(kKChunk, K - k0);
            const size_t blk_byte_off = (k0 / blk_el) * blk_sz;

            for (size_t j = 0; j < n_cur; ++j) {
                const uint8_t* q_ptr = B_quant + (n0 + j) * row_bytes + blk_byte_off;
                dequantize_row(weight_dtype, q_ptr, b_tile + j * kc, kc);
            }

            size_t m = 0;
#if HAVEN_DIFF_QUANT_AVX2
            for (; m + 3 <= M; m += 3) {
                const float* a0 = A + (m + 0) * K + k0;
                const float* a1 = A + (m + 1) * K + k0;
                const float* a2 = A + (m + 2) * K + k0;
                float* c0 = C + (m + 0) * N + n0;
                float* c1 = C + (m + 1) * N + n0;
                float* c2 = C + (m + 2) * N + n0;

                size_t j = 0;
                for (; j + 4 <= n_cur; j += 4) {
                    const float* b0 = b_tile + (j + 0) * kc;
                    const float* b1 = b_tile + (j + 1) * kc;
                    const float* b2 = b_tile + (j + 2) * kc;
                    const float* b3 = b_tile + (j + 3) * kc;

                    __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps(), acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
                    __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps(), acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
                    __m256 acc20 = _mm256_setzero_ps(), acc21 = _mm256_setzero_ps(), acc22 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();

                    size_t k = 0;
                    for (; k + 8 <= kc; k += 8) {
                        const __m256 va0 = _mm256_loadu_ps(a0 + k);
                        const __m256 va1 = _mm256_loadu_ps(a1 + k);
                        const __m256 va2 = _mm256_loadu_ps(a2 + k);

                        __m256 vb = _mm256_loadu_ps(b0 + k);
                        acc00 = _mm256_fmadd_ps(va0, vb, acc00);
                        acc10 = _mm256_fmadd_ps(va1, vb, acc10);
                        acc20 = _mm256_fmadd_ps(va2, vb, acc20);

                        vb = _mm256_loadu_ps(b1 + k);
                        acc01 = _mm256_fmadd_ps(va0, vb, acc01);
                        acc11 = _mm256_fmadd_ps(va1, vb, acc11);
                        acc21 = _mm256_fmadd_ps(va2, vb, acc21);

                        vb = _mm256_loadu_ps(b2 + k);
                        acc02 = _mm256_fmadd_ps(va0, vb, acc02);
                        acc12 = _mm256_fmadd_ps(va1, vb, acc12);
                        acc22 = _mm256_fmadd_ps(va2, vb, acc22);

                        vb = _mm256_loadu_ps(b3 + k);
                        acc03 = _mm256_fmadd_ps(va0, vb, acc03);
                        acc13 = _mm256_fmadd_ps(va1, vb, acc13);
                        acc23 = _mm256_fmadd_ps(va2, vb, acc23);
                    }

                    float r00 = hsum256(acc00), r01 = hsum256(acc01), r02 = hsum256(acc02), r03 = hsum256(acc03);
                    float r10 = hsum256(acc10), r11 = hsum256(acc11), r12 = hsum256(acc12), r13 = hsum256(acc13);
                    float r20 = hsum256(acc20), r21 = hsum256(acc21), r22 = hsum256(acc22), r23 = hsum256(acc23);
                    for (; k < kc; ++k) {
                        r00 += a0[k] * b0[k]; r01 += a0[k] * b1[k]; r02 += a0[k] * b2[k]; r03 += a0[k] * b3[k];
                        r10 += a1[k] * b0[k]; r11 += a1[k] * b1[k]; r12 += a1[k] * b2[k]; r13 += a1[k] * b3[k];
                        r20 += a2[k] * b0[k]; r21 += a2[k] * b1[k]; r22 += a2[k] * b2[k]; r23 += a2[k] * b3[k];
                    }
                    c0[j + 0] += r00; c0[j + 1] += r01; c0[j + 2] += r02; c0[j + 3] += r03;
                    c1[j + 0] += r10; c1[j + 1] += r11; c1[j + 2] += r12; c1[j + 3] += r13;
                    c2[j + 0] += r20; c2[j + 1] += r21; c2[j + 2] += r22; c2[j + 3] += r23;
                }
                for (; j < n_cur; ++j) {
                    const float* bj = b_tile + j * kc;
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8 <= kc; k += 8) {
                        const __m256 vb = _mm256_loadu_ps(bj + k);
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, s1);
                        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, s2);
                    }
                    float r0 = hsum256(s0), r1 = hsum256(s1), r2 = hsum256(s2);
                    for (; k < kc; ++k) { r0 += a0[k] * bj[k]; r1 += a1[k] * bj[k]; r2 += a2[k] * bj[k]; }
                    c0[j] += r0; c1[j] += r1; c2[j] += r2;
                }
            }
#endif
            for (; m < M; ++m) {
                const float* am = A + m * K + k0;
                float* cm = C + m * N + n0;
                for (size_t j = 0; j < n_cur; ++j) {
                    const float* bj = b_tile + j * kc;
                    float s = 0.0f;
                    size_t k = 0;
#if HAVEN_DIFF_QUANT_AVX2
                    __m256 acc = _mm256_setzero_ps();
                    for (; k + 8 <= kc; k += 8) {
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), _mm256_loadu_ps(bj + k), acc);
                    }
                    s = hsum256(acc);
#endif
                    for (; k < kc; ++k) s += am[k] * bj[k];
                    cm[j] += s;
                }
            }
        }
    }
    return true;
}

bool linear_f32(const float* input,
                const TensorView& weight,
                const TensorView* bias,
                float* output,
                size_t M) noexcept {
    if (!input || !output || !weight.valid() || weight.shape.dims.size() != 2 || M == 0) {
        return false;
    }
    const size_t N = static_cast<size_t>(weight.shape.dims[0]);
    const size_t K = static_cast<size_t>(weight.shape.dims[1]);
    if (N == 0 || K == 0) return false;

    bool ok = true;
    switch (weight.dtype) {
        case DType::F32:
            compute::matmul_f32(input, weight.as<float>(), output, M, N, K, true);
            break;
        case DType::F16:
            compute::matmul_f32_f16(input, weight.as<uint16_t>(), output, M, N, K);
            break;
        case DType::BF16:
            compute::matmul_f32_bf16(input, weight.as<uint16_t>(), output, M, N, K);
            break;
        case DType::F8_E4M3:
            compute::matmul_f32_f8_e4m3(input, weight.data, output, M, N, K);
            break;
        default:
            ok = matmul_f32_quant(input, weight.dtype, weight.data, output, M, N, K);
            break;
    }
    if (!ok) return false;
    if (bias) add_bias_row(output, *bias, M, N);
    return true;
}

} // namespace haven_diff::quant
