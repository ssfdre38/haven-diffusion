// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/compute.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define HAVEN_DIFF_USE_AVX2_FMA 1
#else
#define HAVEN_DIFF_USE_AVX2_FMA 0
#endif

#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
#define HAVEN_DIFF_USE_F16C 1
#else
#define HAVEN_DIFF_USE_F16C 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace haven_diff::compute {

bool has_avx2_runtime() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 7) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#endif
#else
    return false;
#endif
}

// ============================================================================
// Precision Conversions (F16, BF16, FP8 E4M3FN)
// ============================================================================

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

uint16_t f32_to_f16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t raw_exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (raw_exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }

    int32_t exp = static_cast<int32_t>(raw_exp) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rounded = (mant + (half - 1u) + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // IEEE-754 round-to-nearest-even with clean carry propagation into exponent
    uint32_t rounded_mant = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded_mant & 0x00800000u) {
        rounded_mant = 0;
        ++exp;
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded_mant >> 13));
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

namespace {

std::array<float, 256> build_f8_e4m3_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t s = static_cast<uint32_t>(i & 0x80) ? 0x80000000u : 0u;
        const uint32_t exp = static_cast<uint32_t>((i >> 3) & 0x0F);
        const uint32_t mant = static_cast<uint32_t>(i & 0x07);
        uint32_t f32_bits = 0;
        if (exp == 15 && mant == 7) {
            f32_bits = s | 0x7FC00000u; // NaN (OCP E4M3FN has no Inf)
        } else if (exp == 0) {
            if (mant == 0) {
                f32_bits = s;
            } else {
                // Subnormal: (-1)^s * 2^-6 * (mant / 8)
                float val = static_cast<float>(mant) * (1.0f / 512.0f);
                if (s) val = -val;
                std::memcpy(&f32_bits, &val, sizeof(float));
            }
        } else {
            const uint32_t f32_exp = (exp - 7u + 127u) << 23;
            f32_bits = s | f32_exp | (mant << 20);
        }
        float out = 0.0f;
        std::memcpy(&out, &f32_bits, sizeof(float));
        lut[static_cast<size_t>(i)] = out;
    }
    return lut;
}

const std::array<float, 256>& f8_e4m3_lut() noexcept {
    static const std::array<float, 256> kLut = build_f8_e4m3_lut();
    return kLut;
}

} // namespace

float f8_e4m3_to_f32(uint8_t v) noexcept {
    return f8_e4m3_lut()[v];
}

uint8_t f32_to_f8_e4m3(float f) noexcept {
    if (std::isnan(f)) return 0x7Fu;
    const uint8_t sign = std::signbit(f) ? 0x80u : 0x00u;
    const float af = std::fabs(f);
    if (af >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (af < (1.0f / 1024.0f)) return sign;

    const auto& lut = f8_e4m3_lut();
    uint8_t best = 0;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint8_t code = 0; code < 0x7Fu; ++code) {
        const float err = std::fabs(lut[code] - af);
        if (err < best_err) {
            best_err = err;
            best = code;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

void convert_f16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept {
#ifdef _OPENMP
    if (count >= 65536) {
        const size_t chunks = (count + 4095u) / 4096u;
        #pragma omp parallel for schedule(static)
        for (int64_t ch = 0; ch < static_cast<int64_t>(chunks); ++ch) {
            const size_t start = static_cast<size_t>(ch) * 4096u;
            const size_t end = std::min(start + 4096u, count);
            size_t i = start;
#if HAVEN_DIFF_USE_F16C
            for (; i + 8 <= end; i += 8) {
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h8));
            }
#endif
            for (; i < end; ++i) dst[i] = f16_to_f32(src[i]);
        }
        return;
    }
#endif
    size_t i = 0;
#if HAVEN_DIFF_USE_F16C
    for (; i + 8 <= count; i += 8) {
        const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h8));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = f16_to_f32(src[i]);
    }
}

void convert_bf16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept {
#ifdef _OPENMP
    if (count >= 65536) {
        const size_t chunks = (count + 4095u) / 4096u;
        #pragma omp parallel for schedule(static)
        for (int64_t ch = 0; ch < static_cast<int64_t>(chunks); ++ch) {
            const size_t start = static_cast<size_t>(ch) * 4096u;
            const size_t end = std::min(start + 4096u, count);
            size_t i = start;
#if defined(__AVX2__)
            for (; i + 8 <= end; i += 8) {
                const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
                const __m256i shifted = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(shifted));
            }
#endif
            for (; i < end; ++i) dst[i] = bf16_to_f32(src[i]);
        }
        return;
    }
#endif
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= count; i += 8) {
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i shifted = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(shifted));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

void convert_f8_e4m3_to_f32(const uint8_t* src, float* dst, size_t count) noexcept {
    const auto& lut = f8_e4m3_lut();
    for (size_t i = 0; i < count; ++i) {
        dst[i] = lut[src[i]];
    }
}

// ============================================================================
// Register-Blocked AVX2+FMA GEMM Micro-Kernels
// ============================================================================

namespace {

#if HAVEN_DIFF_USE_AVX2_FMA
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

inline float dot_f32(const float* a, const float* b, size_t n) noexcept {
    size_t k = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; k + 16 <= n; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; k + 8 <= n; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    float sum = hsum256_ps(acc0);
#else
    float sum = 0.0f;
#endif
    for (; k < n; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

// 3x4 register-tiled transposed-B micro-kernel:
// Keeps 12 YMM accumulators + 3 A vectors + 1 B vector = 16 YMM registers (zero spill).
inline void gemm_bt_micro_3x4(const float* a0,
                              const float* a1,
                              const float* a2,
                              const float* b0,
                              const float* b1,
                              const float* b2,
                              const float* b3,
                              float* c0,
                              float* c1,
                              float* c2,
                              size_t K) noexcept {
#if HAVEN_DIFF_USE_AVX2_FMA
    __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps(), acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
    __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps(), acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
    __m256 acc20 = _mm256_setzero_ps(), acc21 = _mm256_setzero_ps(), acc22 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();

    size_t k = 0;
    for (; k + 8 <= K; k += 8) {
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

    float r00 = hsum256_ps(acc00), r01 = hsum256_ps(acc01), r02 = hsum256_ps(acc02), r03 = hsum256_ps(acc03);
    float r10 = hsum256_ps(acc10), r11 = hsum256_ps(acc11), r12 = hsum256_ps(acc12), r13 = hsum256_ps(acc13);
    float r20 = hsum256_ps(acc20), r21 = hsum256_ps(acc21), r22 = hsum256_ps(acc22), r23 = hsum256_ps(acc23);

    for (; k < K; ++k) {
        const float x0 = a0[k], x1 = a1[k], x2 = a2[k];
        const float y0 = b0[k], y1 = b1[k], y2 = b2[k], y3 = b3[k];
        r00 += x0 * y0; r01 += x0 * y1; r02 += x0 * y2; r03 += x0 * y3;
        r10 += x1 * y0; r11 += x1 * y1; r12 += x1 * y2; r13 += x1 * y3;
        r20 += x2 * y0; r21 += x2 * y1; r22 += x2 * y2; r23 += x2 * y3;
    }

    c0[0] = r00; c0[1] = r01; c0[2] = r02; c0[3] = r03;
    c1[0] = r10; c1[1] = r11; c1[2] = r12; c1[3] = r13;
    c2[0] = r20; c2[1] = r21; c2[2] = r22; c2[3] = r23;
#else
    c0[0] = dot_f32(a0, b0, K); c0[1] = dot_f32(a0, b1, K); c0[2] = dot_f32(a0, b2, K); c0[3] = dot_f32(a0, b3, K);
    c1[0] = dot_f32(a1, b0, K); c1[1] = dot_f32(a1, b1, K); c1[2] = dot_f32(a1, b2, K); c1[3] = dot_f32(a1, b3, K);
    c2[0] = dot_f32(a2, b0, K); c2[1] = dot_f32(a2, b1, K); c2[2] = dot_f32(a2, b2, K); c2[3] = dot_f32(a2, b3, K);
#endif
}

// 6x16 register-tiled non-transposed B micro-kernel (12 YMM accumulators, L1-friendly KC loop).
inline void gemm_nn_micro_6x16(const float* A,
                               const float* B,
                               float* C,
                               size_t lda,
                               size_t ldb,
                               size_t ldc,
                               size_t k_len,
                               bool first_k_block) noexcept {
#if HAVEN_DIFF_USE_AVX2_FMA
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (first_k_block) {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    } else {
        c00 = _mm256_loadu_ps(C + 0 * ldc);     c01 = _mm256_loadu_ps(C + 0 * ldc + 8);
        c10 = _mm256_loadu_ps(C + 1 * ldc);     c11 = _mm256_loadu_ps(C + 1 * ldc + 8);
        c20 = _mm256_loadu_ps(C + 2 * ldc);     c21 = _mm256_loadu_ps(C + 2 * ldc + 8);
        c30 = _mm256_loadu_ps(C + 3 * ldc);     c31 = _mm256_loadu_ps(C + 3 * ldc + 8);
        c40 = _mm256_loadu_ps(C + 4 * ldc);     c41 = _mm256_loadu_ps(C + 4 * ldc + 8);
        c50 = _mm256_loadu_ps(C + 5 * ldc);     c51 = _mm256_loadu_ps(C + 5 * ldc + 8);
    }

    const float* a0 = A + 0 * lda;
    const float* a1 = A + 1 * lda;
    const float* a2 = A + 2 * lda;
    const float* a3 = A + 3 * lda;
    const float* a4 = A + 4 * lda;
    const float* a5 = A + 5 * lda;

    for (size_t k = 0; k < k_len; ++k) {
        const float* bk = B + k * ldb;
        const __m256 vb0 = _mm256_loadu_ps(bk);
        const __m256 vb1 = _mm256_loadu_ps(bk + 8);

        __m256 va = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(va, vb0, c00); c01 = _mm256_fmadd_ps(va, vb1, c01);
        va = _mm256_broadcast_ss(a1 + k);
        c10 = _mm256_fmadd_ps(va, vb0, c10); c11 = _mm256_fmadd_ps(va, vb1, c11);
        va = _mm256_broadcast_ss(a2 + k);
        c20 = _mm256_fmadd_ps(va, vb0, c20); c21 = _mm256_fmadd_ps(va, vb1, c21);
        va = _mm256_broadcast_ss(a3 + k);
        c30 = _mm256_fmadd_ps(va, vb0, c30); c31 = _mm256_fmadd_ps(va, vb1, c31);
        va = _mm256_broadcast_ss(a4 + k);
        c40 = _mm256_fmadd_ps(va, vb0, c40); c41 = _mm256_fmadd_ps(va, vb1, c41);
        va = _mm256_broadcast_ss(a5 + k);
        c50 = _mm256_fmadd_ps(va, vb0, c50); c51 = _mm256_fmadd_ps(va, vb1, c51);
    }

    _mm256_storeu_ps(C + 0 * ldc, c00);     _mm256_storeu_ps(C + 0 * ldc + 8, c01);
    _mm256_storeu_ps(C + 1 * ldc, c10);     _mm256_storeu_ps(C + 1 * ldc + 8, c11);
    _mm256_storeu_ps(C + 2 * ldc, c20);     _mm256_storeu_ps(C + 2 * ldc + 8, c21);
    _mm256_storeu_ps(C + 3 * ldc, c30);     _mm256_storeu_ps(C + 3 * ldc + 8, c31);
    _mm256_storeu_ps(C + 4 * ldc, c40);     _mm256_storeu_ps(C + 4 * ldc + 8, c41);
    _mm256_storeu_ps(C + 5 * ldc, c50);     _mm256_storeu_ps(C + 5 * ldc + 8, c51);
#else
    for (size_t r = 0; r < 6; ++r) {
        if (first_k_block) std::fill_n(C + r * ldc, 16, 0.0f);
        for (size_t k = 0; k < k_len; ++k) {
            const float av = A[r * lda + k];
            const float* bk = B + k * ldb;
            float* cr = C + r * ldc;
            for (size_t j = 0; j < 16; ++j) cr[j] += av * bk[j];
        }
    }
#endif
}

ScratchArena& thread_local_scratch() noexcept {
    thread_local ScratchArena arena(4u * 1024u * 1024u);
    return arena;
}

} // namespace

void matmul_f32(const float* A,
                const float* B,
                float* C,
                size_t M,
                size_t N,
                size_t K,
                bool B_transposed) noexcept {
    if (M == 0 || N == 0 || K == 0) return;

    if (B_transposed) {
        constexpr size_t MC = 48;
        constexpr size_t NC = 64;
        const size_t m_tiles = (M + MC - 1) / MC;
        const size_t n_tiles = (N + NC - 1) / NC;
        const int64_t total_tiles = static_cast<int64_t>(m_tiles * n_tiles);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(M * N * K >= 32768 && total_tiles > 1)
#endif
        for (int64_t tid = 0; tid < total_tiles; ++tid) {
            const size_t mt = static_cast<size_t>(tid) / n_tiles;
            const size_t nt = static_cast<size_t>(tid) % n_tiles;
            const size_t m0 = mt * MC;
            const size_t m1 = std::min(m0 + MC, M);
            const size_t n0 = nt * NC;
            const size_t n1 = std::min(n0 + NC, N);

            size_t m = m0;
            for (; m + 3 <= m1; m += 3) {
                const float* a0 = A + (m + 0) * K;
                const float* a1 = A + (m + 1) * K;
                const float* a2 = A + (m + 2) * K;
                float* c0 = C + (m + 0) * N;
                float* c1 = C + (m + 1) * N;
                float* c2 = C + (m + 2) * N;

                size_t n = n0;
                for (; n + 4 <= n1; n += 4) {
                    gemm_bt_micro_3x4(
                        a0, a1, a2,
                        B + (n + 0) * K, B + (n + 1) * K, B + (n + 2) * K, B + (n + 3) * K,
                        c0 + n, c1 + n, c2 + n, K);
                }
                for (; n < n1; ++n) {
                    const float* bn = B + n * K;
                    c0[n] = dot_f32(a0, bn, K);
                    c1[n] = dot_f32(a1, bn, K);
                    c2[n] = dot_f32(a2, bn, K);
                }
            }
            for (; m < m1; ++m) {
                const float* am = A + m * K;
                float* cm = C + m * N;
                for (size_t n = n0; n < n1; ++n) {
                    cm[n] = dot_f32(am, B + n * K, K);
                }
            }
        }
        return;
    }

    // Non-transposed B: C[M, N] = A[M, K] * B[K, N]
    constexpr size_t MC = 48;
    constexpr size_t NC = 128;
    constexpr size_t KC = 256;
    const size_t m_tiles = (M + MC - 1) / MC;
    const size_t n_tiles = (N + NC - 1) / NC;
    const int64_t total_tiles = static_cast<int64_t>(m_tiles * n_tiles);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(M * N * K >= 32768 && total_tiles > 1)
#endif
    for (int64_t tid = 0; tid < total_tiles; ++tid) {
        const size_t mt = static_cast<size_t>(tid) / n_tiles;
        const size_t nt = static_cast<size_t>(tid) % n_tiles;
        const size_t m0 = mt * MC;
        const size_t m1 = std::min(m0 + MC, M);
        const size_t n0 = nt * NC;
        const size_t n1 = std::min(n0 + NC, N);

        for (size_t k0 = 0; k0 < K; k0 += KC) {
            const size_t k_len = std::min(KC, K - k0);
            const bool first_k = (k0 == 0);

            size_t m = m0;
            for (; m + 6 <= m1; m += 6) {
                size_t n = n0;
                for (; n + 16 <= n1; n += 16) {
                    gemm_nn_micro_6x16(
                        A + m * K + k0, B + k0 * N + n, C + m * N + n,
                        K, N, N, k_len, first_k);
                }
                if (n < n1) {
                    const size_t rem_n = n1 - n;
                    for (size_t r = 0; r < 6; ++r) {
                        float* cr = C + (m + r) * N + n;
                        if (first_k) std::fill_n(cr, rem_n, 0.0f);
                        const float* ar = A + (m + r) * K + k0;
                        for (size_t k = 0; k < k_len; ++k) {
                            const float av = ar[k];
                            const float* bk = B + (k0 + k) * N + n;
                            size_t j = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
                            const __m256 va = _mm256_set1_ps(av);
                            for (; j + 8 <= rem_n; j += 8) {
                                _mm256_storeu_ps(cr + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), _mm256_loadu_ps(cr + j)));
                            }
#endif
                            for (; j < rem_n; ++j) cr[j] += av * bk[j];
                        }
                    }
                }
            }
            for (; m < m1; ++m) {
                float* cm = C + m * N + n0;
                const size_t span_n = n1 - n0;
                if (first_k) std::fill_n(cm, span_n, 0.0f);
                const float* am = A + m * K + k0;
                for (size_t k = 0; k < k_len; ++k) {
                    const float av = am[k];
                    const float* bk = B + (k0 + k) * N + n0;
                    size_t j = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
                    const __m256 va = _mm256_set1_ps(av);
                    for (; j + 8 <= span_n; j += 8) {
                        _mm256_storeu_ps(cm + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), _mm256_loadu_ps(cm + j)));
                    }
#endif
                    for (; j < span_n; ++j) cm[j] += av * bk[j];
                }
            }
        }
    }
}

void matmul_f32_f16(const float* A,
                    const uint16_t* B_f16,
                    float* C,
                    size_t M,
                    size_t N,
                    size_t K) noexcept {
    if (M == 0 || N == 0 || K == 0) return;

    constexpr size_t MC = 36;
    constexpr size_t NC = 64;
    const size_t m_tiles = (M + MC - 1) / MC;
    const size_t n_tiles = (N + NC - 1) / NC;
    const int64_t total_tiles = static_cast<int64_t>(m_tiles * n_tiles);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(M * N * K >= 32768 && total_tiles > 1)
#endif
    for (int64_t tid = 0; tid < total_tiles; ++tid) {
        const size_t mt = static_cast<size_t>(tid) / n_tiles;
        const size_t nt = static_cast<size_t>(tid) % n_tiles;
        const size_t m0 = mt * MC;
        const size_t m1 = std::min(m0 + MC, M);
        const size_t n0 = nt * NC;
        const size_t n1 = std::min(n0 + NC, N);

        size_t m = m0;
#if HAVEN_DIFF_USE_AVX2_FMA && HAVEN_DIFF_USE_F16C
        for (; m + 3 <= m1; m += 3) {
            const float* a0 = A + (m + 0) * K;
            const float* a1 = A + (m + 1) * K;
            const float* a2 = A + (m + 2) * K;
            float* c0 = C + (m + 0) * N;
            float* c1 = C + (m + 1) * N;
            float* c2 = C + (m + 2) * N;

            size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                const uint16_t* b0 = B_f16 + (n + 0) * K;
                const uint16_t* b1 = B_f16 + (n + 1) * K;
                const uint16_t* b2 = B_f16 + (n + 2) * K;
                const uint16_t* b3 = B_f16 + (n + 3) * K;

                __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps(), acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
                __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps(), acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
                __m256 acc20 = _mm256_setzero_ps(), acc21 = _mm256_setzero_ps(), acc22 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();

                size_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    const __m256 va0 = _mm256_loadu_ps(a0 + k);
                    const __m256 va1 = _mm256_loadu_ps(a1 + k);
                    const __m256 va2 = _mm256_loadu_ps(a2 + k);

                    __m256 vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k)));
                    acc00 = _mm256_fmadd_ps(va0, vb, acc00);
                    acc10 = _mm256_fmadd_ps(va1, vb, acc10);
                    acc20 = _mm256_fmadd_ps(va2, vb, acc20);

                    vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + k)));
                    acc01 = _mm256_fmadd_ps(va0, vb, acc01);
                    acc11 = _mm256_fmadd_ps(va1, vb, acc11);
                    acc21 = _mm256_fmadd_ps(va2, vb, acc21);

                    vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + k)));
                    acc02 = _mm256_fmadd_ps(va0, vb, acc02);
                    acc12 = _mm256_fmadd_ps(va1, vb, acc12);
                    acc22 = _mm256_fmadd_ps(va2, vb, acc22);

                    vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + k)));
                    acc03 = _mm256_fmadd_ps(va0, vb, acc03);
                    acc13 = _mm256_fmadd_ps(va1, vb, acc13);
                    acc23 = _mm256_fmadd_ps(va2, vb, acc23);
                }

                float r00 = hsum256_ps(acc00), r01 = hsum256_ps(acc01), r02 = hsum256_ps(acc02), r03 = hsum256_ps(acc03);
                float r10 = hsum256_ps(acc10), r11 = hsum256_ps(acc11), r12 = hsum256_ps(acc12), r13 = hsum256_ps(acc13);
                float r20 = hsum256_ps(acc20), r21 = hsum256_ps(acc21), r22 = hsum256_ps(acc22), r23 = hsum256_ps(acc23);

                for (; k < K; ++k) {
                    const float x0 = a0[k], x1 = a1[k], x2 = a2[k];
                    const float y0 = f16_to_f32(b0[k]), y1 = f16_to_f32(b1[k]), y2 = f16_to_f32(b2[k]), y3 = f16_to_f32(b3[k]);
                    r00 += x0 * y0; r01 += x0 * y1; r02 += x0 * y2; r03 += x0 * y3;
                    r10 += x1 * y0; r11 += x1 * y1; r12 += x1 * y2; r13 += x1 * y3;
                    r20 += x2 * y0; r21 += x2 * y1; r22 += x2 * y2; r23 += x2 * y3;
                }
                c0[n] = r00; c0[n + 1] = r01; c0[n + 2] = r02; c0[n + 3] = r03;
                c1[n] = r10; c1[n + 1] = r11; c1[n + 2] = r12; c1[n + 3] = r13;
                c2[n] = r20; c2[n + 1] = r21; c2[n + 2] = r22; c2[n + 3] = r23;
            }
            for (; n < n1; ++n) {
                const uint16_t* bn = B_f16 + n * K;
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
                size_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    const __m256 vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bn + k)));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, acc2);
                }
                float r0 = hsum256_ps(acc0), r1 = hsum256_ps(acc1), r2 = hsum256_ps(acc2);
                for (; k < K; ++k) {
                    const float y = f16_to_f32(bn[k]);
                    r0 += a0[k] * y; r1 += a1[k] * y; r2 += a2[k] * y;
                }
                c0[n] = r0; c1[n] = r1; c2[n] = r2;
            }
        }
#endif
        for (; m < m1; ++m) {
            const float* am = A + m * K;
            float* cm = C + m * N;
            for (size_t n = n0; n < n1; ++n) {
                const uint16_t* bn = B_f16 + n * K;
                size_t k = 0;
#if HAVEN_DIFF_USE_AVX2_FMA && HAVEN_DIFF_USE_F16C
                __m256 acc = _mm256_setzero_ps();
                for (; k + 8 <= K; k += 8) {
                    const __m256 vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bn + k)));
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), vb, acc);
                }
                float sum = hsum256_ps(acc);
#else
                float sum = 0.0f;
#endif
                for (; k < K; ++k) sum += am[k] * f16_to_f32(bn[k]);
                cm[n] = sum;
            }
        }
    }
}

void matmul_f32_bf16(const float* A,
                     const uint16_t* B_bf16,
                     float* C,
                     size_t M,
                     size_t N,
                     size_t K) noexcept {
    if (M == 0 || N == 0 || K == 0) return;

    constexpr size_t MC = 36;
    constexpr size_t NC = 64;
    const size_t m_tiles = (M + MC - 1) / MC;
    const size_t n_tiles = (N + NC - 1) / NC;
    const int64_t total_tiles = static_cast<int64_t>(m_tiles * n_tiles);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(M * N * K >= 32768 && total_tiles > 1)
#endif
    for (int64_t tid = 0; tid < total_tiles; ++tid) {
        const size_t mt = static_cast<size_t>(tid) / n_tiles;
        const size_t nt = static_cast<size_t>(tid) % n_tiles;
        const size_t m0 = mt * MC;
        const size_t m1 = std::min(m0 + MC, M);
        const size_t n0 = nt * NC;
        const size_t n1 = std::min(n0 + NC, N);

        size_t m = m0;
#if HAVEN_DIFF_USE_AVX2_FMA
        auto load_bf16_8 = [](const uint16_t* p) noexcept -> __m256 {
            const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16));
        };

        for (; m + 3 <= m1; m += 3) {
            const float* a0 = A + (m + 0) * K;
            const float* a1 = A + (m + 1) * K;
            const float* a2 = A + (m + 2) * K;
            float* c0 = C + (m + 0) * N;
            float* c1 = C + (m + 1) * N;
            float* c2 = C + (m + 2) * N;

            size_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                const uint16_t* b0 = B_bf16 + (n + 0) * K;
                const uint16_t* b1 = B_bf16 + (n + 1) * K;
                const uint16_t* b2 = B_bf16 + (n + 2) * K;
                const uint16_t* b3 = B_bf16 + (n + 3) * K;

                __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps(), acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
                __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps(), acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
                __m256 acc20 = _mm256_setzero_ps(), acc21 = _mm256_setzero_ps(), acc22 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();

                size_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    const __m256 va0 = _mm256_loadu_ps(a0 + k);
                    const __m256 va1 = _mm256_loadu_ps(a1 + k);
                    const __m256 va2 = _mm256_loadu_ps(a2 + k);

                    __m256 vb = load_bf16_8(b0 + k);
                    acc00 = _mm256_fmadd_ps(va0, vb, acc00);
                    acc10 = _mm256_fmadd_ps(va1, vb, acc10);
                    acc20 = _mm256_fmadd_ps(va2, vb, acc20);

                    vb = load_bf16_8(b1 + k);
                    acc01 = _mm256_fmadd_ps(va0, vb, acc01);
                    acc11 = _mm256_fmadd_ps(va1, vb, acc11);
                    acc21 = _mm256_fmadd_ps(va2, vb, acc21);

                    vb = load_bf16_8(b2 + k);
                    acc02 = _mm256_fmadd_ps(va0, vb, acc02);
                    acc12 = _mm256_fmadd_ps(va1, vb, acc12);
                    acc22 = _mm256_fmadd_ps(va2, vb, acc22);

                    vb = load_bf16_8(b3 + k);
                    acc03 = _mm256_fmadd_ps(va0, vb, acc03);
                    acc13 = _mm256_fmadd_ps(va1, vb, acc13);
                    acc23 = _mm256_fmadd_ps(va2, vb, acc23);
                }

                float r00 = hsum256_ps(acc00), r01 = hsum256_ps(acc01), r02 = hsum256_ps(acc02), r03 = hsum256_ps(acc03);
                float r10 = hsum256_ps(acc10), r11 = hsum256_ps(acc11), r12 = hsum256_ps(acc12), r13 = hsum256_ps(acc13);
                float r20 = hsum256_ps(acc20), r21 = hsum256_ps(acc21), r22 = hsum256_ps(acc22), r23 = hsum256_ps(acc23);

                for (; k < K; ++k) {
                    const float x0 = a0[k], x1 = a1[k], x2 = a2[k];
                    const float y0 = bf16_to_f32(b0[k]), y1 = bf16_to_f32(b1[k]), y2 = bf16_to_f32(b2[k]), y3 = bf16_to_f32(b3[k]);
                    r00 += x0 * y0; r01 += x0 * y1; r02 += x0 * y2; r03 += x0 * y3;
                    r10 += x1 * y0; r11 += x1 * y1; r12 += x1 * y2; r13 += x1 * y3;
                    r20 += x2 * y0; r21 += x2 * y1; r22 += x2 * y2; r23 += x2 * y3;
                }
                c0[n] = r00; c0[n + 1] = r01; c0[n + 2] = r02; c0[n + 3] = r03;
                c1[n] = r10; c1[n + 1] = r11; c1[n + 2] = r12; c1[n + 3] = r13;
                c2[n] = r20; c2[n + 1] = r21; c2[n + 2] = r22; c2[n + 3] = r23;
            }
            for (; n < n1; ++n) {
                const uint16_t* bn = B_bf16 + n * K;
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
                size_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    const __m256 vb = load_bf16_8(bn + k);
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, acc2);
                }
                float r0 = hsum256_ps(acc0), r1 = hsum256_ps(acc1), r2 = hsum256_ps(acc2);
                for (; k < K; ++k) {
                    const float y = bf16_to_f32(bn[k]);
                    r0 += a0[k] * y; r1 += a1[k] * y; r2 += a2[k] * y;
                }
                c0[n] = r0; c1[n] = r1; c2[n] = r2;
            }
        }
#endif
        for (; m < m1; ++m) {
            const float* am = A + m * K;
            float* cm = C + m * N;
            for (size_t n = n0; n < n1; ++n) {
                const uint16_t* bn = B_bf16 + n * K;
                size_t k = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
                __m256 acc = _mm256_setzero_ps();
                for (; k + 8 <= K; k += 8) {
                    const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bn + k));
                    const __m256 vb = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16));
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(am + k), vb, acc);
                }
                float sum = hsum256_ps(acc);
#else
                float sum = 0.0f;
#endif
                for (; k < K; ++k) sum += am[k] * bf16_to_f32(bn[k]);
                cm[n] = sum;
            }
        }
    }
}

void matmul_f32_f8_e4m3(const float* A,
                        const uint8_t* B_f8,
                        float* C,
                        size_t M,
                        size_t N,
                        size_t K) noexcept {
    if (M == 0 || N == 0 || K == 0) return;
    const auto& lut = f8_e4m3_lut();
    const int64_t n_rows = static_cast<int64_t>(N);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(M * N * K >= 32768)
#endif
    for (int64_t n = 0; n < n_rows; ++n) {
        alignas(64) float b_chunk[256];
        const uint8_t* bn = B_f8 + static_cast<size_t>(n) * K;
        for (size_t m = 0; m < M; ++m) C[m * N + static_cast<size_t>(n)] = 0.0f;

        for (size_t k0 = 0; k0 < K; k0 += 256) {
            const size_t kc = std::min(static_cast<size_t>(256), K - k0);
            for (size_t k = 0; k < kc; ++k) b_chunk[k] = lut[bn[k0 + k]];
            for (size_t m = 0; m < M; ++m) {
                C[m * N + static_cast<size_t>(n)] += dot_f32(A + m * K + k0, b_chunk, kc);
            }
        }
    }
}

// ============================================================================
// Spatial-Tiled Conv2D & Winograd F(2x2, 3x3)
// ============================================================================

void conv2d_im2col_tiled_f32(const float* input,
                             const float* weight,
                             const float* bias,
                             float* output,
                             int c_in,
                             int h_in,
                             int w_in,
                             int c_out,
                             int k_h,
                             int k_w,
                             int stride,
                             int padding,
                             ScratchArena* arena) noexcept {
    if (!input || !weight || !output || c_in <= 0 || h_in <= 0 || w_in <= 0 ||
        c_out <= 0 || k_h <= 0 || k_w <= 0 || stride <= 0) {
        return;
    }

    const int h_out = (h_in + 2 * padding - k_h) / stride + 1;
    const int w_out = (w_in + 2 * padding - k_w) / stride + 1;
    if (h_out <= 0 || w_out <= 0) return;

    const size_t spatial_out = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);

    // Zero-im2col fast path for 1x1 stride-1 padding-0 convolutions
    if (k_h == 1 && k_w == 1 && stride == 1 && padding == 0) {
        matmul_f32(weight, input, output, static_cast<size_t>(c_out), spatial_out, static_cast<size_t>(c_in), false);
        if (bias) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(static_cast<size_t>(c_out) * spatial_out >= 32768)
#endif
            for (int oc = 0; oc < c_out; ++oc) {
                const float b = bias[oc];
                float* dst = output + static_cast<size_t>(oc) * spatial_out;
                for (size_t s = 0; s < spatial_out; ++s) dst[s] += b;
            }
        }
        return;
    }

    const size_t patch_len = static_cast<size_t>(c_in) * static_cast<size_t>(k_h) * static_cast<size_t>(k_w);
    constexpr size_t kPixelTile = 256;

    ScratchArena& ws = arena ? *arena : thread_local_scratch();
    ScopedScratch scope(ws);

    const size_t tile_cap = std::min(spatial_out, kPixelTile);
    float* col_tile = ws.allocate<float>(tile_cap * patch_len);
    float* out_tile = ws.allocate<float>(static_cast<size_t>(c_out) * tile_cap);
    if (!col_tile || !out_tile) return;

    for (size_t s0 = 0; s0 < spatial_out; s0 += tile_cap) {
        const size_t cur_pixels = std::min(tile_cap, spatial_out - s0);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(cur_pixels * patch_len >= 16384)
#endif
        for (int64_t p = 0; p < static_cast<int64_t>(cur_pixels); ++p) {
            const size_t s = s0 + static_cast<size_t>(p);
            const int oh = static_cast<int>(s / static_cast<size_t>(w_out));
            const int ow = static_cast<int>(s % static_cast<size_t>(w_out));
            float* col = col_tile + static_cast<size_t>(p) * patch_len;
            size_t idx = 0;
            for (int c = 0; c < c_in; ++c) {
                const float* in_plane = input + static_cast<size_t>(c) * static_cast<size_t>(h_in) * static_cast<size_t>(w_in);
                for (int kh = 0; kh < k_h; ++kh) {
                    const int ih = oh * stride - padding + kh;
                    if (ih < 0 || ih >= h_in) {
                        for (int kw = 0; kw < k_w; ++kw) col[idx++] = 0.0f;
                    } else {
                        const float* in_row = in_plane + static_cast<size_t>(ih) * static_cast<size_t>(w_in);
                        for (int kw = 0; kw < k_w; ++kw) {
                            const int iw = ow * stride - padding + kw;
                            col[idx++] = (iw >= 0 && iw < w_in) ? in_row[iw] : 0.0f;
                        }
                    }
                }
            }
        }

        // out_tile[c_out, cur_pixels] = weight[c_out, patch_len] * col_tile[cur_pixels, patch_len]^T
        matmul_f32(weight, col_tile, out_tile, static_cast<size_t>(c_out), cur_pixels, patch_len, true);

        for (int oc = 0; oc < c_out; ++oc) {
            const float b = bias ? bias[oc] : 0.0f;
            const float* src = out_tile + static_cast<size_t>(oc) * cur_pixels;
            float* dst = output + static_cast<size_t>(oc) * spatial_out + s0;
            for (size_t p = 0; p < cur_pixels; ++p) {
                dst[p] = src[p] + b;
            }
        }
    }
}

void conv2d_3x3_winograd_f32(const float* input,
                             const float* weight,
                             const float* bias,
                             float* output,
                             int c_in,
                             int h_in,
                             int w_in,
                             int c_out,
                             ScratchArena* arena) noexcept {
    if (!input || !weight || !output || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0) {
        return;
    }

    const int tiles_h = (h_in + 1) / 2;
    const int tiles_w = (w_in + 1) / 2;
    const size_t total_tiles = static_cast<size_t>(tiles_h) * static_cast<size_t>(tiles_w);
    const size_t hw = static_cast<size_t>(h_in) * static_cast<size_t>(w_in);

    ScratchArena& ws = arena ? *arena : thread_local_scratch();
    ScopedScratch scope(ws);

    // Filter transform U: [16, c_out, c_in]
    const size_t u_stride = static_cast<size_t>(c_out) * static_cast<size_t>(c_in);
    float* U = ws.allocate<float>(16u * u_stride);

    constexpr size_t kTileBatch = 256;
    const size_t batch_cap = std::min(total_tiles, kTileBatch);
    // Input transform V: [16, batch_cap, c_in]
    const size_t v_stride = batch_cap * static_cast<size_t>(c_in);
    float* V = ws.allocate<float>(16u * v_stride);
    // Output transform M: [16, c_out, batch_cap]
    const size_t m_stride = static_cast<size_t>(c_out) * batch_cap;
    float* M_buf = ws.allocate<float>(16u * m_stride);

    if (!U || !V || !M_buf) return;

    // 1. Transform 3x3 weights G * g * G^T into U[16, c_out, c_in]
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(c_out * c_in >= 256)
#endif
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            const float* g = weight + (static_cast<size_t>(oc) * c_in + ic) * 9u;
            float tmp[4][3];
            for (int col = 0; col < 3; ++col) {
                const float g0 = g[0 * 3 + col];
                const float g1 = g[1 * 3 + col];
                const float g2 = g[2 * 3 + col];
                tmp[0][col] = g0;
                tmp[1][col] = 0.5f * (g0 + g1 + g2);
                tmp[2][col] = 0.5f * (g0 - g1 + g2);
                tmp[3][col] = g2;
            }
            const size_t dst_off = static_cast<size_t>(oc) * c_in + ic;
            for (int row = 0; row < 4; ++row) {
                const float t0 = tmp[row][0];
                const float t1 = tmp[row][1];
                const float t2 = tmp[row][2];
                U[(row * 4 + 0) * u_stride + dst_off] = t0;
                U[(row * 4 + 1) * u_stride + dst_off] = 0.5f * (t0 + t1 + t2);
                U[(row * 4 + 2) * u_stride + dst_off] = 0.5f * (t0 - t1 + t2);
                U[(row * 4 + 3) * u_stride + dst_off] = t2;
            }
        }
    }

    // 2. Process spatial 2x2 output tiles in L2-friendly batches
    for (size_t t0 = 0; t0 < total_tiles; t0 += batch_cap) {
        const size_t cur_tiles = std::min(batch_cap, total_tiles - t0);

        // Input transform B^T * d * B into V[16, cur_tiles, c_in]
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(cur_tiles * static_cast<size_t>(c_in) >= 1024)
#endif
        for (int64_t ti = 0; ti < static_cast<int64_t>(cur_tiles); ++ti) {
            const size_t global_t = t0 + static_cast<size_t>(ti);
            const int th = static_cast<int>(global_t / static_cast<size_t>(tiles_w));
            const int tw = static_cast<int>(global_t % static_cast<size_t>(tiles_w));
            const int base_y = th * 2 - 1;
            const int base_x = tw * 2 - 1;

            for (int ic = 0; ic < c_in; ++ic) {
                const float* plane = input + static_cast<size_t>(ic) * hw;
                float d[4][4];
                for (int r = 0; r < 4; ++r) {
                    const int iy = base_y + r;
                    if (iy < 0 || iy >= h_in) {
                        d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.0f;
                    } else {
                        const float* row = plane + static_cast<size_t>(iy) * w_in;
                        for (int c = 0; c < 4; ++c) {
                            const int ix = base_x + c;
                            d[r][c] = (ix >= 0 && ix < w_in) ? row[ix] : 0.0f;
                        }
                    }
                }

                float tmp[4][4];
                for (int c = 0; c < 4; ++c) {
                    tmp[0][c] = d[0][c] - d[2][c];
                    tmp[1][c] = d[1][c] + d[2][c];
                    tmp[2][c] = d[2][c] - d[1][c];
                    tmp[3][c] = d[1][c] - d[3][c];
                }

                const size_t dst_off = static_cast<size_t>(ti) * c_in + ic;
                for (int r = 0; r < 4; ++r) {
                    V[(r * 4 + 0) * v_stride + dst_off] = tmp[r][0] - tmp[r][2];
                    V[(r * 4 + 1) * v_stride + dst_off] = tmp[r][1] + tmp[r][2];
                    V[(r * 4 + 2) * v_stride + dst_off] = tmp[r][2] - tmp[r][1];
                    V[(r * 4 + 3) * v_stride + dst_off] = tmp[r][1] - tmp[r][3];
                }
            }
        }

        // 16 Batched GEMMs: M_p[c_out, cur_tiles] = U_p[c_out, c_in] * V_p[cur_tiles, c_in]^T
        for (int p = 0; p < 16; ++p) {
            matmul_f32(U + static_cast<size_t>(p) * u_stride,
                       V + static_cast<size_t>(p) * v_stride,
                       M_buf + static_cast<size_t>(p) * m_stride,
                       static_cast<size_t>(c_out),
                       cur_tiles,
                       static_cast<size_t>(c_in),
                       true);
        }

        // Output inverse transform A^T * M * A + bias -> output[c_out, h_in, w_in]
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(static_cast<size_t>(c_out) * cur_tiles >= 1024)
#endif
        for (int oc = 0; oc < c_out; ++oc) {
            const float b = bias ? bias[oc] : 0.0f;
            float* out_plane = output + static_cast<size_t>(oc) * hw;

            for (size_t ti = 0; ti < cur_tiles; ++ti) {
                const size_t m_off = static_cast<size_t>(oc) * cur_tiles + ti;
                float m[4][4];
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        m[r][c] = M_buf[(r * 4 + c) * m_stride + m_off];
                    }
                }

                float tmp[2][4];
                for (int c = 0; c < 4; ++c) {
                    tmp[0][c] = m[0][c] + m[1][c] + m[2][c];
                    tmp[1][c] = m[1][c] - m[2][c] - m[3][c];
                }

                const float y00 = tmp[0][0] + tmp[0][1] + tmp[0][2] + b;
                const float y01 = tmp[0][1] - tmp[0][2] - tmp[0][3] + b;
                const float y10 = tmp[1][0] + tmp[1][1] + tmp[1][2] + b;
                const float y11 = tmp[1][1] - tmp[1][2] - tmp[1][3] + b;

                const size_t global_t = t0 + ti;
                const int oy = static_cast<int>(global_t / static_cast<size_t>(tiles_w)) * 2;
                const int ox = static_cast<int>(global_t % static_cast<size_t>(tiles_w)) * 2;

                if (oy < h_in) {
                    if (ox < w_in) out_plane[static_cast<size_t>(oy) * w_in + ox] = y00;
                    if (ox + 1 < w_in) out_plane[static_cast<size_t>(oy) * w_in + (ox + 1)] = y01;
                }
                if (oy + 1 < h_in) {
                    if (ox < w_in) out_plane[static_cast<size_t>(oy + 1) * w_in + ox] = y10;
                    if (ox + 1 < w_in) out_plane[static_cast<size_t>(oy + 1) * w_in + (ox + 1)] = y11;
                }
            }
        }
    }
}

void conv2d_3x3_winograd_f16w_f32(const float* input,
                                  const uint16_t* weight_f16,
                                  const float* bias,
                                  float* output,
                                  int c_in,
                                  int h_in,
                                  int w_in,
                                  int c_out,
                                  ScratchArena* arena) noexcept {
    if (!input || !weight_f16 || !output || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0) {
        return;
    }

    const int tiles_h = (h_in + 1) / 2;
    const int tiles_w = (w_in + 1) / 2;
    const size_t total_tiles = static_cast<size_t>(tiles_h) * static_cast<size_t>(tiles_w);
    const size_t hw = static_cast<size_t>(h_in) * static_cast<size_t>(w_in);

    ScratchArena& ws = arena ? *arena : thread_local_scratch();
    ScopedScratch scope(ws);

    const size_t u_stride = static_cast<size_t>(c_out) * static_cast<size_t>(c_in);
    float* U = ws.allocate<float>(16u * u_stride);

    constexpr size_t kTileBatch = 256;
    const size_t batch_cap = std::min(total_tiles, kTileBatch);
    const size_t v_stride = batch_cap * static_cast<size_t>(c_in);
    float* V = ws.allocate<float>(16u * v_stride);
    const size_t m_stride = static_cast<size_t>(c_out) * batch_cap;
    float* M_buf = ws.allocate<float>(16u * m_stride);

    if (!U || !V || !M_buf) return;

    // 1. Fused F16 -> Winograd U = G * g * G^T directly in registers (no F32 weight materialization!)
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(c_out * c_in >= 256)
#endif
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            const uint16_t* gw = weight_f16 + (static_cast<size_t>(oc) * c_in + ic) * 9u;
            float g[9];
            for (int k = 0; k < 9; ++k) g[k] = f16_to_f32(gw[k]);

            float tmp[4][3];
            for (int col = 0; col < 3; ++col) {
                const float g0 = g[0 * 3 + col];
                const float g1 = g[1 * 3 + col];
                const float g2 = g[2 * 3 + col];
                tmp[0][col] = g0;
                tmp[1][col] = 0.5f * (g0 + g1 + g2);
                tmp[2][col] = 0.5f * (g0 - g1 + g2);
                tmp[3][col] = g2;
            }
            const size_t dst_off = static_cast<size_t>(oc) * c_in + ic;
            for (int row = 0; row < 4; ++row) {
                const float t0 = tmp[row][0];
                const float t1 = tmp[row][1];
                const float t2 = tmp[row][2];
                U[(row * 4 + 0) * u_stride + dst_off] = t0;
                U[(row * 4 + 1) * u_stride + dst_off] = 0.5f * (t0 + t1 + t2);
                U[(row * 4 + 2) * u_stride + dst_off] = 0.5f * (t0 - t1 + t2);
                U[(row * 4 + 3) * u_stride + dst_off] = t2;
            }
        }
    }

    // 2. Spatial tile batches
    for (size_t t0 = 0; t0 < total_tiles; t0 += batch_cap) {
        const size_t cur_tiles = std::min(batch_cap, total_tiles - t0);

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(cur_tiles * static_cast<size_t>(c_in) >= 1024)
#endif
        for (int64_t ti = 0; ti < static_cast<int64_t>(cur_tiles); ++ti) {
            const size_t global_t = t0 + static_cast<size_t>(ti);
            const int th = static_cast<int>(global_t / static_cast<size_t>(tiles_w));
            const int tw = static_cast<int>(global_t % static_cast<size_t>(tiles_w));
            const int base_y = th * 2 - 1;
            const int base_x = tw * 2 - 1;

            for (int ic = 0; ic < c_in; ++ic) {
                const float* plane = input + static_cast<size_t>(ic) * hw;
                float d[4][4];
                for (int r = 0; r < 4; ++r) {
                    const int iy = base_y + r;
                    if (iy < 0 || iy >= h_in) {
                        d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.0f;
                    } else {
                        const float* row = plane + static_cast<size_t>(iy) * w_in;
                        for (int c = 0; c < 4; ++c) {
                            const int ix = base_x + c;
                            d[r][c] = (ix >= 0 && ix < w_in) ? row[ix] : 0.0f;
                        }
                    }
                }
                float tmp[4][4];
                for (int c = 0; c < 4; ++c) {
                    tmp[0][c] = d[0][c] - d[2][c];
                    tmp[1][c] = d[1][c] + d[2][c];
                    tmp[2][c] = d[2][c] - d[1][c];
                    tmp[3][c] = d[1][c] - d[3][c];
                }
                const size_t dst_off = static_cast<size_t>(ti) * c_in + ic;
                for (int r = 0; r < 4; ++r) {
                    V[(r * 4 + 0) * v_stride + dst_off] = tmp[r][0] - tmp[r][2];
                    V[(r * 4 + 1) * v_stride + dst_off] = tmp[r][1] + tmp[r][2];
                    V[(r * 4 + 2) * v_stride + dst_off] = tmp[r][2] - tmp[r][1];
                    V[(r * 4 + 3) * v_stride + dst_off] = tmp[r][1] - tmp[r][3];
                }
            }
        }

        for (int p = 0; p < 16; ++p) {
            matmul_f32(U + static_cast<size_t>(p) * u_stride,
                       V + static_cast<size_t>(p) * v_stride,
                       M_buf + static_cast<size_t>(p) * m_stride,
                       static_cast<size_t>(c_out),
                       cur_tiles,
                       static_cast<size_t>(c_in),
                       true);
        }

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(static_cast<size_t>(c_out) * cur_tiles >= 1024)
#endif
        for (int oc = 0; oc < c_out; ++oc) {
            const float b = bias ? bias[oc] : 0.0f;
            float* out_plane = output + static_cast<size_t>(oc) * hw;
            for (size_t ti = 0; ti < cur_tiles; ++ti) {
                const size_t m_off = static_cast<size_t>(oc) * cur_tiles + ti;
                float m[4][4];
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) m[r][c] = M_buf[(r * 4 + c) * m_stride + m_off];
                }
                float tmp[2][4];
                for (int c = 0; c < 4; ++c) {
                    tmp[0][c] = m[0][c] + m[1][c] + m[2][c];
                    tmp[1][c] = m[1][c] - m[2][c] - m[3][c];
                }
                const float y00 = tmp[0][0] + tmp[0][1] + tmp[0][2] + b;
                const float y01 = tmp[0][1] - tmp[0][2] - tmp[0][3] + b;
                const float y10 = tmp[1][0] + tmp[1][1] + tmp[1][2] + b;
                const float y11 = tmp[1][1] - tmp[1][2] - tmp[1][3] + b;

                const size_t global_t = t0 + ti;
                const int oy = static_cast<int>(global_t / static_cast<size_t>(tiles_w)) * 2;
                const int ox = static_cast<int>(global_t % static_cast<size_t>(tiles_w)) * 2;
                if (oy < h_in) {
                    if (ox < w_in) out_plane[static_cast<size_t>(oy) * w_in + ox] = y00;
                    if (ox + 1 < w_in) out_plane[static_cast<size_t>(oy) * w_in + (ox + 1)] = y01;
                }
                if (oy + 1 < h_in) {
                    if (ox < w_in) out_plane[static_cast<size_t>(oy + 1) * w_in + ox] = y10;
                    if (ox + 1 < w_in) out_plane[static_cast<size_t>(oy + 1) * w_in + (ox + 1)] = y11;
                }
            }
        }
    }
}

void conv2d_nchw_f32(const float* input,
                     const float* weight,
                     const float* bias,
                     float* output,
                     int c_in,
                     int h_in,
                     int w_in,
                     int c_out,
                     int k_h,
                     int k_w,
                     int stride,
                     int padding,
                     ScratchArena* arena) noexcept {
    if (k_h == 3 && k_w == 3 && stride == 1 && padding == 1 &&
        c_in >= 16 && c_out >= 16 && h_in >= 4 && w_in >= 4) {
        conv2d_3x3_winograd_f32(input, weight, bias, output, c_in, h_in, w_in, c_out, arena);
        return;
    }
    conv2d_im2col_tiled_f32(input, weight, bias, output, c_in, h_in, w_in, c_out, k_h, k_w, stride, padding, arena);
}

// ============================================================================
// Tiled Online FlashAttention-2 (Self, Cross, GQA, Optional Causal / Mask)
// ============================================================================

void flash_attention_f32(const float* Q,
                         const float* K,
                         const float* V,
                         float* O,
                         int num_heads,
                         int num_kv_heads,
                         int seq_q,
                         int seq_kv,
                         int head_dim,
                         float scale,
                         bool causal,
                         const float* attn_mask) noexcept {
    if (!Q || !K || !V || !O || num_heads <= 0 || num_kv_heads <= 0 ||
        seq_q <= 0 || seq_kv <= 0 || head_dim <= 0 || (num_heads % num_kv_heads) != 0) {
        return;
    }

    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int heads_per_kv = num_heads / num_kv_heads;

    constexpr int kBr = 16;
    constexpr int kBc = 64;
    const int q_blocks = (seq_q + kBr - 1) / kBr;
    const int64_t total_jobs = static_cast<int64_t>(num_heads) * q_blocks;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if(total_jobs > 1 && static_cast<int64_t>(seq_q) * seq_kv * head_dim >= 32768)
#endif
    for (int64_t job = 0; job < total_jobs; ++job) {
        const int h = static_cast<int>(job / q_blocks);
        const int qb = static_cast<int>(job % q_blocks);
        const int kv_h = h / heads_per_kv;

        const float* q_head = Q + static_cast<size_t>(h) * seq_q * head_dim;
        const float* k_head = K + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        const float* v_head = V + static_cast<size_t>(kv_h) * seq_kv * head_dim;
        float* o_head = O + static_cast<size_t>(h) * seq_q * head_dim;

        const int q0 = qb * kBr;
        const int q1 = std::min(q0 + kBr, seq_q);

        // Stack-resident accumulator for standard diffusion & VAE head dims (<= 512); fallback only if larger.
        alignas(64) float stack_acc[512];
        std::vector<float> heap_acc;
        float* acc = stack_acc;
        if (head_dim > 512) {
            heap_acc.resize(static_cast<size_t>(head_dim));
            acc = heap_acc.data();
        }
        alignas(64) float scores[kBc];

        for (int qi = q0; qi < q1; ++qi) {
            const float* q_row = q_head + static_cast<size_t>(qi) * head_dim;
            const float* mask_row = attn_mask ? (attn_mask + static_cast<size_t>(qi) * seq_kv) : nullptr;

            float m_i = -std::numeric_limits<float>::infinity();
            float l_i = 0.0f;
            std::fill_n(acc, head_dim, 0.0f);

            const int kv_limit = causal ? std::min(seq_kv, qi + 1) : seq_kv;
            for (int kv0 = 0; kv0 < kv_limit; kv0 += kBc) {
                const int kv1 = std::min(kv0 + kBc, kv_limit);
                const int tile_len = kv1 - kv0;

                float m_tile = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < tile_len; ++j) {
                    const int kj = kv0 + j;
                    float s = dot_f32(q_row, k_head + static_cast<size_t>(kj) * head_dim, static_cast<size_t>(head_dim)) * eff_scale;
                    if (mask_row) s += mask_row[kj];
                    scores[j] = s;
                    if (s > m_tile) m_tile = s;
                }

                if (!std::isfinite(m_tile)) continue;

                const float m_new = std::max(m_i, m_tile);
                const float alpha = std::isfinite(m_i) ? std::exp(m_i - m_new) : 0.0f;
                l_i *= alpha;

                if (alpha != 1.0f) {
                    int d = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
                    const __m256 va = _mm256_set1_ps(alpha);
                    for (; d + 8 <= head_dim; d += 8) {
                        _mm256_storeu_ps(acc + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), va));
                    }
#endif
                    for (; d < head_dim; ++d) acc[d] *= alpha;
                }

                for (int j = 0; j < tile_len; ++j) {
                    const float p = std::exp(scores[j] - m_new);
                    l_i += p;
                    const float* v_row = v_head + static_cast<size_t>(kv0 + j) * head_dim;
                    int d = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
                    const __m256 vp = _mm256_set1_ps(p);
                    for (; d + 8 <= head_dim; d += 8) {
                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_row + d), _mm256_loadu_ps(acc + d)));
                    }
#endif
                    for (; d < head_dim; ++d) acc[d] += p * v_row[d];
                }
                m_i = m_new;
            }

            float* o_row = o_head + static_cast<size_t>(qi) * head_dim;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            int d = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
            const __m256 vinv = _mm256_set1_ps(inv_l);
            for (; d + 8 <= head_dim; d += 8) {
                _mm256_storeu_ps(o_row + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), vinv));
            }
#endif
            for (; d < head_dim; ++d) o_row[d] = acc[d] * inv_l;
        }
    }
}

// ============================================================================
// Norms, Activations, Upsample & 2D Axial RoPE
// ============================================================================

void group_norm_f32(float* x,
                    const float* gamma,
                    const float* beta,
                    int channels,
                    int height,
                    int width,
                    int num_groups,
                    float eps,
                    bool apply_silu) noexcept {
    if (!x || channels <= 0 || height <= 0 || width <= 0 || num_groups <= 0 || (channels % num_groups) != 0) {
        return;
    }
    const int ch_per_group = channels / num_groups;
    const size_t spatial = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t group_elems = static_cast<size_t>(ch_per_group) * spatial;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(num_groups > 1 && static_cast<size_t>(channels) * spatial >= 16384)
#endif
    for (int g = 0; g < num_groups; ++g) {
        const int c_start = g * ch_per_group;
        float* base = x + static_cast<size_t>(c_start) * spatial;

        double sum = 0.0;
        for (size_t i = 0; i < group_elems; ++i) sum += base[i];
        const float mean = static_cast<float>(sum / static_cast<double>(group_elems));

        double sq_sum = 0.0;
        for (size_t i = 0; i < group_elems; ++i) {
            const float d = base[i] - mean;
            sq_sum += static_cast<double>(d) * static_cast<double>(d);
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(group_elems)) + eps);

        for (int c = c_start; c < c_start + ch_per_group; ++c) {
            const float w = gamma ? gamma[c] : 1.0f;
            const float b = beta ? beta[c] : 0.0f;
            const float scale = inv_std * w;
            const float shift = b - mean * scale;
            float* plane = x + static_cast<size_t>(c) * spatial;

            if (!apply_silu) {
                size_t s = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
                const __m256 vscale = _mm256_set1_ps(scale);
                const __m256 vshift = _mm256_set1_ps(shift);
                for (; s + 8 <= spatial; s += 8) {
                    _mm256_storeu_ps(plane + s, _mm256_fmadd_ps(_mm256_loadu_ps(plane + s), vscale, vshift));
                }
#endif
                for (; s < spatial; ++s) {
                    plane[s] = plane[s] * scale + shift;
                }
            } else {
                for (size_t s = 0; s < spatial; ++s) {
                    const float v = plane[s] * scale + shift;
                    plane[s] = v / (1.0f + std::exp(-v));
                }
            }
        }
    }
}

void layer_norm_f32(float* x,
                    const float* gamma,
                    const float* beta,
                    size_t rows,
                    size_t dim,
                    float eps) noexcept {
    if (!x || rows == 0 || dim == 0) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(rows * dim >= 16384)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        float* row = x + static_cast<size_t>(r) * dim;
        double sum = 0.0;
        for (size_t i = 0; i < dim; ++i) sum += row[i];
        const float mean = static_cast<float>(sum / static_cast<double>(dim));

        double sq = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            const float d = row[i] - mean;
            sq += static_cast<double>(d) * static_cast<double>(d);
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(dim)) + eps);

        for (size_t i = 0; i < dim; ++i) {
            const float w = gamma ? gamma[i] : 1.0f;
            const float b = beta ? beta[i] : 0.0f;
            row[i] = (row[i] - mean) * inv_std * w + b;
        }
    }
}

void rms_norm_f32(float* x,
                  const float* gamma,
                  size_t rows,
                  size_t dim,
                  float eps) noexcept {
    if (!x || rows == 0 || dim == 0) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(rows * dim >= 16384)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        float* row = x + static_cast<size_t>(r) * dim;
        double sq = 0.0;
        for (size_t i = 0; i < dim; ++i) sq += static_cast<double>(row[i]) * static_cast<double>(row[i]);
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(dim)) + eps);

        size_t i = 0;
#if HAVEN_DIFF_USE_AVX2_FMA
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        if (gamma) {
            for (; i + 8 <= dim; i += 8) {
                const __m256 vr = _mm256_mul_ps(_mm256_loadu_ps(row + i), vinv);
                _mm256_storeu_ps(row + i, _mm256_mul_ps(vr, _mm256_loadu_ps(gamma + i)));
            }
        } else {
            for (; i + 8 <= dim; i += 8) {
                _mm256_storeu_ps(row + i, _mm256_mul_ps(_mm256_loadu_ps(row + i), vinv));
            }
        }
#endif
        for (; i < dim; ++i) {
            row[i] = row[i] * inv_rms * (gamma ? gamma[i] : 1.0f);
        }
    }
}

void silu_inplace_f32(float* x, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        const float v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
    }
}

namespace {

inline float gelu_scalar(float v, bool approx_tanh) noexcept {
    if (approx_tanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        return 0.5f * v * (1.0f + std::tanh(inner));
    }
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
}

} // namespace

void gelu_inplace_f32(float* x, size_t count, bool approx_tanh) noexcept {
    for (size_t i = 0; i < count; ++i) {
        x[i] = gelu_scalar(x[i], approx_tanh);
    }
}

void quick_gelu_inplace_f32(float* x, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        const float v = x[i];
        x[i] = v / (1.0f + std::exp(-1.702f * v));
    }
}

void relu_inplace_f32(float* x, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

void geglu_f32(const float* input, float* output, size_t rows, size_t hidden, bool approx_tanh) noexcept {
    if (!input || !output || rows == 0 || hidden == 0) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(rows * hidden >= 16384)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const float* val = input + static_cast<size_t>(r) * (2u * hidden);
        const float* gate = val + hidden;
        float* dst = output + static_cast<size_t>(r) * hidden;
        for (size_t j = 0; j < hidden; ++j) {
            dst[j] = val[j] * gelu_scalar(gate[j], approx_tanh);
        }
    }
}

void softmax_inplace_f32(float* x, size_t count) noexcept {
    if (!x || count == 0) return;
    float mx = x[0];
    for (size_t i = 1; i < count; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < count; ++i) x[i] *= inv;
}

void upsample_nearest2x_nchw_f32(const float* input, float* output, int channels, int height, int width) noexcept {
    if (!input || !output || channels <= 0 || height <= 0 || width <= 0) return;
    const int out_h = height * 2;
    const int out_w = width * 2;
    const size_t in_plane_sz = static_cast<size_t>(height) * width;
    const size_t out_plane_sz = static_cast<size_t>(out_h) * out_w;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(static_cast<size_t>(channels) * out_plane_sz >= 32768)
#endif
    for (int c = 0; c < channels; ++c) {
        const float* src = input + static_cast<size_t>(c) * in_plane_sz;
        float* dst = output + static_cast<size_t>(c) * out_plane_sz;
        for (int y = 0; y < height; ++y) {
            const float* srow = src + static_cast<size_t>(y) * width;
            float* drow0 = dst + static_cast<size_t>(y * 2) * out_w;
            float* drow1 = drow0 + out_w;
            for (int x = 0; x < width; ++x) {
                const float v = srow[x];
                drow0[x * 2 + 0] = v;
                drow0[x * 2 + 1] = v;
                drow1[x * 2 + 0] = v;
                drow1[x * 2 + 1] = v;
            }
        }
    }
}

void apply_rope_2d_f32(float* x,
                       int num_heads,
                       int height,
                       int width,
                       int head_dim,
                       float theta) noexcept {
    if (!x || num_heads <= 0 || height <= 0 || width <= 0 || head_dim < 4 || (head_dim % 4) != 0) {
        return;
    }
    const int half_dim = head_dim / 2;
    const int pairs_per_axis = half_dim / 2;
    const size_t seq_len = static_cast<size_t>(height) * static_cast<size_t>(width);

    alignas(64) float stack_freq[128];
    std::vector<float> heap_freq;
    float* inv_freq = stack_freq;
    if (pairs_per_axis > 128) {
        heap_freq.resize(static_cast<size_t>(pairs_per_axis));
        inv_freq = heap_freq.data();
    }
    for (int i = 0; i < pairs_per_axis; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(half_dim);
        inv_freq[static_cast<size_t>(i)] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), exponent));
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(static_cast<size_t>(num_heads) * seq_len >= 1024)
#endif
    for (int h = 0; h < num_heads; ++h) {
        float* head_ptr = x + static_cast<size_t>(h) * seq_len * head_dim;
        for (int y = 0; y < height; ++y) {
            for (int px = 0; px < width; ++px) {
                float* tok = head_ptr + (static_cast<size_t>(y) * width + px) * head_dim;
                // First half_dim: Y-axis rotation
                for (int i = 0; i < pairs_per_axis; ++i) {
                    const float angle = static_cast<float>(y) * inv_freq[static_cast<size_t>(i)];
                    const float cs = std::cos(angle);
                    const float sn = std::sin(angle);
                    const float a = tok[2 * i];
                    const float b = tok[2 * i + 1];
                    tok[2 * i]     = a * cs - b * sn;
                    tok[2 * i + 1] = a * sn + b * cs;
                }
                // Second half_dim: X-axis rotation
                float* tok_x = tok + half_dim;
                for (int i = 0; i < pairs_per_axis; ++i) {
                    const float angle = static_cast<float>(px) * inv_freq[static_cast<size_t>(i)];
                    const float cs = std::cos(angle);
                    const float sn = std::sin(angle);
                    const float a = tok_x[2 * i];
                    const float b = tok_x[2 * i + 1];
                    tok_x[2 * i]     = a * cs - b * sn;
                    tok_x[2 * i + 1] = a * sn + b * cs;
                }
            }
        }
    }
}

} // namespace haven_diff::compute
