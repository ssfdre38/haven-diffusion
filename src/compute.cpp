#include "haven_diff/compute.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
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
    if (!__get_cpuid_max(0, nullptr) || __get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#endif
#else
    return false;
#endif
}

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
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t rounded = (mant >> shift) + ((mant >> (shift - 1)) & 1u);
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t rounded = ((bits & 0x00001FFFu) + 0x00001000u) >> 13;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant >> 13) + rounded));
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

void convert_f16_to_f32(const uint16_t* src, float* dst, size_t count) noexcept {
    size_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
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

namespace {

inline float dot_f32(const float* a, const float* b, size_t n) noexcept {
    size_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8 <= n; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc);
    }
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    const __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum4 = _mm_add_ps(lo, hi);
    sum4 = _mm_hadd_ps(sum4, sum4);
    sum4 = _mm_hadd_ps(sum4, sum4);
    float sum = _mm_cvtss_f32(sum4);
#else
    float sum = 0.0f;
#endif
    for (; k < n; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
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
        const int64_t m_rows = static_cast<int64_t>(M);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(M * N * K >= 65536)
#endif
        for (int64_t m = 0; m < m_rows; ++m) {
            const float* a_row = A + static_cast<size_t>(m) * K;
            float* c_row = C + static_cast<size_t>(m) * N;
            for (size_t n = 0; n < N; ++n) {
                c_row[n] = dot_f32(a_row, B + n * K, K);
            }
        }
        return;
    }

    const int64_t m_rows = static_cast<int64_t>(M);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(M * N * K >= 65536)
#endif
    for (int64_t m = 0; m < m_rows; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * K;
        float* c_row = C + static_cast<size_t>(m) * N;
        std::fill_n(c_row, N, 0.0f);
        for (size_t k = 0; k < K; ++k) {
            const float av = a_row[k];
            const float* b_row = B + k * N;
            size_t n = 0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 va = _mm256_set1_ps(av);
            for (; n + 8 <= N; n += 8) {
                const __m256 vc = _mm256_loadu_ps(c_row + n);
                const __m256 vb = _mm256_loadu_ps(b_row + n);
                _mm256_storeu_ps(c_row + n, _mm256_fmadd_ps(va, vb, vc));
            }
#endif
            for (; n < N; ++n) {
                c_row[n] += av * b_row[n];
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
                     int padding) noexcept {
    if (c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || k_h <= 0 || k_w <= 0 || stride <= 0) {
        return;
    }

    const int h_out = (h_in + 2 * padding - k_h) / stride + 1;
    const int w_out = (w_in + 2 * padding - k_w) / stride + 1;
    if (h_out <= 0 || w_out <= 0) return;

    const size_t patch_len = static_cast<size_t>(c_in) * static_cast<size_t>(k_h) * static_cast<size_t>(k_w);
    const size_t spatial_out = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);

    // im2col buffer [patch_len, spatial_out] or transpose [spatial_out, patch_len] so dot_f32 reads contiguous memory.
    std::vector<float> col_rows(spatial_out * patch_len, 0.0f);

    for (int oh = 0; oh < h_out; ++oh) {
        for (int ow = 0; ow < w_out; ++ow) {
            float* col = col_rows.data() + (static_cast<size_t>(oh) * w_out + ow) * patch_len;
            size_t idx = 0;
            for (int c = 0; c < c_in; ++c) {
                const float* in_plane = input + static_cast<size_t>(c) * h_in * w_in;
                for (int kh = 0; kh < k_h; ++kh) {
                    const int ih = oh * stride - padding + kh;
                    for (int kw = 0; kw < k_w; ++kw) {
                        const int iw = ow * stride - padding + kw;
                        if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
                            col[idx] = in_plane[static_cast<size_t>(ih) * w_in + iw];
                        }
                        ++idx;
                    }
                }
            }
        }
    }

    // Output [c_out, spatial_out] = Weight[c_out, patch_len] * col_rows[spatial_out, patch_len]^T
    std::vector<float> out_buf(static_cast<size_t>(c_out) * spatial_out);
    matmul_f32(weight, col_rows.data(), out_buf.data(), static_cast<size_t>(c_out), spatial_out, patch_len, true);

    for (int oc = 0; oc < c_out; ++oc) {
        const float b = bias ? bias[oc] : 0.0f;
        const float* src = out_buf.data() + static_cast<size_t>(oc) * spatial_out;
        float* dst = output + static_cast<size_t>(oc) * spatial_out;
        for (size_t s = 0; s < spatial_out; ++s) {
            dst[s] = src[s] + b;
        }
    }
}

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
            float* plane = x + static_cast<size_t>(c) * spatial;
            for (size_t s = 0; s < spatial; ++s) {
                float v = (plane[s] - mean) * inv_std * w + b;
                if (apply_silu) {
                    v = v / (1.0f + std::exp(-v));
                }
                plane[s] = v;
            }
        }
    }
}

void silu_inplace_f32(float* x, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        const float v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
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

} // namespace haven_diff::compute
