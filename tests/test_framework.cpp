// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/arena.hpp"
#include "haven_diff/backend.hpp"
#include "haven_diff/clip.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/diffusion_forge.hpp"
#include "haven_diff/flux.hpp"
#include "haven_diff/haven_features.hpp"
#include "haven_diff/haven_memory.hpp"
#include "haven_diff/image_io.hpp"
#include "haven_diff/lora.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/quant.hpp"
#include "haven_diff/scheduler.hpp"
#include "haven_diff/t5.hpp"
#include "haven_diff/tensor.hpp"
#include "haven_diff/tokenizer.hpp"
#include "haven_diff/unet.hpp"
#include "haven_diff/vae.hpp"
#include "haven_diff/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

float cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
}

void write_bytes_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const size_t off = buf.size();
    buf.resize(off + 8);
    std::memcpy(buf.data() + off, &v, 8);
}

void write_bytes_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const size_t off = buf.size();
    buf.resize(off + 4);
    std::memcpy(buf.data() + off, &v, 4);
}

void write_gguf_string(std::vector<uint8_t>& buf, const std::string& s) {
    write_bytes_u64(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

void reference_conv2d_nchw(const float* in, const float* w, const float* bias, float* out,
                           int c_in, int h_in, int w_in, int c_out, int k_h, int k_w, int stride, int pad) {
    const int h_out = (h_in + 2 * pad - k_h) / stride + 1;
    const int w_out = (w_in + 2 * pad - k_w) / stride + 1;
    for (int oc = 0; oc < c_out; ++oc) {
        const float b = bias ? bias[oc] : 0.0f;
        for (int oh = 0; oh < h_out; ++oh) {
            for (int ow = 0; ow < w_out; ++ow) {
                double acc = b;
                for (int ic = 0; ic < c_in; ++ic) {
                    for (int kh = 0; kh < k_h; ++kh) {
                        const int ih = oh * stride - pad + kh;
                        if (ih < 0 || ih >= h_in) continue;
                        for (int kw = 0; kw < k_w; ++kw) {
                            const int iw = ow * stride - pad + kw;
                            if (iw < 0 || iw >= w_in) continue;
                            const float iv = in[(static_cast<size_t>(ic) * h_in + ih) * w_in + iw];
                            const float wv = w[((static_cast<size_t>(oc) * c_in + ic) * k_h + kh) * k_w + kw];
                            acc += static_cast<double>(iv) * wv;
                        }
                    }
                }
                out[(static_cast<size_t>(oc) * h_out + oh) * w_out + ow] = static_cast<float>(acc);
            }
        }
    }
}

void reference_attention(const float* Q, const float* K, const float* V, float* O,
                         int num_heads, int num_kv_heads, int seq_q, int seq_kv, int head_dim,
                         float scale, bool causal, const float* mask) {
    const int ratio = num_heads / num_kv_heads;
    const float sc = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    std::vector<double> scores(static_cast<size_t>(seq_kv));
    for (int h = 0; h < num_heads; ++h) {
        const int kh = h / ratio;
        for (int qi = 0; qi < seq_q; ++qi) {
            const float* q = Q + (static_cast<size_t>(h) * seq_q + qi) * head_dim;
            double mx = -std::numeric_limits<double>::infinity();
            for (int kj = 0; kj < seq_kv; ++kj) {
                if (causal && kj > qi) {
                    scores[static_cast<size_t>(kj)] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                const float* k = K + (static_cast<size_t>(kh) * seq_kv + kj) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += static_cast<double>(q[d]) * k[d];
                double s = dot * sc + (mask ? static_cast<double>(mask[static_cast<size_t>(qi) * seq_kv + kj]) : 0.0);
                scores[static_cast<size_t>(kj)] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int kj = 0; kj < seq_kv; ++kj) {
                scores[static_cast<size_t>(kj)] = std::isfinite(scores[static_cast<size_t>(kj)])
                    ? std::exp(scores[static_cast<size_t>(kj)] - mx)
                    : 0.0;
                sum += scores[static_cast<size_t>(kj)];
            }
            float* o = O + (static_cast<size_t>(h) * seq_q + qi) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj < seq_kv; ++kj) {
                    const float* v = V + (static_cast<size_t>(kh) * seq_kv + kj) * head_dim;
                    acc += (scores[static_cast<size_t>(kj)] / sum) * v[d];
                }
                o[d] = static_cast<float>(acc);
            }
        }
    }
}

// ============================================================================
// 1. Tensor, DType & ScratchArena
// ============================================================================
void test_tensor_and_arena() {
    haven_diff::TensorBuffer buf(haven_diff::DType::F32, {2, 3, 4});
    check(reinterpret_cast<uintptr_t>(buf.raw_data()) % 64 == 0, "TensorBuffer must be 64-byte aligned");
    check(buf.shape().numel() == 24, "Unexpected element count");
    check(buf.byte_size() == 96, "Unexpected F32 byte size");

    check(haven_diff::dtype_storage_bytes(haven_diff::DType::Q4_0, 32) == 18, "Q4_0 block size mismatch");
    check(haven_diff::dtype_storage_bytes(haven_diff::DType::Q8_0, 32) == 34, "Q8_0 block size mismatch");
    check(haven_diff::dtype_storage_bytes(haven_diff::DType::Q4_K, 256) == 144, "Q4_K block size mismatch");
    check(haven_diff::dtype_storage_bytes(haven_diff::DType::Q6_K, 256) == 210, "Q6_K block size mismatch");
    check(haven_diff::dtype_storage_bytes(haven_diff::DType::IQ4_NL, 32) == 18, "IQ4_NL block size mismatch");
    check(haven_diff::dtype_storage_bytes(haven_diff::DType::IQ4_XS, 256) == 136, "IQ4_XS block size mismatch");
    check(haven_diff::dtype_tensor_bytes(haven_diff::DType::Q8_0, {4, 32}) == 4 * 34, "Per-row Q8_0 tensor bytes mismatch");

    auto scalar_shape = haven_diff::TensorShape::make_scalar();
    check(scalar_shape.numel() == 1 && scalar_shape.dims.empty(), "Scalar TensorShape numel must be 1");

    buf.f32_data()[5] = 3.25f;
    auto v = buf.view("latent");
    check(v.valid() && near(v.as<float>()[5], 3.25f), "TensorView read failed");

    // ScratchArena alignment, scoping, growth without invalidation, and consolidation
    haven_diff::ScratchArena arena(1024);
    float* p1 = arena.allocate<float>(100);
    check(p1 != nullptr && (reinterpret_cast<uintptr_t>(p1) % 64 == 0), "Arena ptr must be 64-byte aligned");
    p1[0] = 7.5f;
    {
        haven_diff::ScopedScratch scope(arena);
        float* big = arena.allocate<float>(512 * 1024); // triggers second slab
        check(big != nullptr, "Arena growth allocation failed");
        big[0] = 9.0f;
        check(near(p1[0], 7.5f), "Arena growth must not invalidate earlier pointers");
    }
    check(arena.used_bytes() < 4096, "ScopedScratch rewind failed");
    arena.reset(true);
    check(arena.slab_count() == 1 && arena.used_bytes() == 0, "Arena consolidation failed");
}

// ============================================================================
// 2. Precision Conversions & F16 Odd-Exponent Carry Regression
// ============================================================================
void test_precision_conversions() {
    // Regression: f32_to_f16 carry on odd exponents (1.9999f must round to 2.0f, NOT 1.0f!)
    check(near(haven_diff::compute::f16_to_f32(haven_diff::compute::f32_to_f16(1.9999f)), 2.0f, 1e-4f),
          "f32_to_f16 odd-exponent carry bug (1.9999f)");
    check(near(haven_diff::compute::f16_to_f32(haven_diff::compute::f32_to_f16(0.9999f)), 1.0f, 1e-4f),
          "f32_to_f16 even-exponent carry bug (0.9999f)");
    check(near(haven_diff::compute::f16_to_f32(haven_diff::compute::f32_to_f16(3.9999f)), 4.0f, 1e-4f),
          "f32_to_f16 carry bug (3.9999f)");
    check(std::isinf(haven_diff::compute::f16_to_f32(haven_diff::compute::f32_to_f16(65536.0f))),
          "f32_to_f16 overflow must produce Inf");

    std::vector<float> src = {-2.5f, -0.25f, 0.0f, 0.5f, 1.0f, 1.9999f, 3.125f, 12.0f, -7.5f, 0.125f, 42.0f};
    std::vector<uint16_t> h16(src.size()), b16(src.size());
    std::vector<uint8_t> f8(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        h16[i] = haven_diff::compute::f32_to_f16(src[i]);
        b16[i] = haven_diff::compute::f32_to_bf16(src[i]);
        f8[i] = haven_diff::compute::f32_to_f8_e4m3(src[i]);
    }
    std::vector<float> dec16(src.size()), decbf(src.size()), decf8(src.size());
    haven_diff::compute::convert_f16_to_f32(h16.data(), dec16.data(), src.size());
    haven_diff::compute::convert_bf16_to_f32(b16.data(), decbf.data(), src.size());
    haven_diff::compute::convert_f8_e4m3_to_f32(f8.data(), decf8.data(), src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        check(near(dec16[i], src[i], 1e-2f), "F16 round-trip mismatch");
        check(near(decbf[i], src[i], 5e-2f), "BF16 round-trip mismatch");
        check(near(decf8[i], src[i], std::max(0.2f, std::fabs(src[i]) * 0.15f)), "FP8 E4M3 round-trip mismatch");
    }
    // OCP FP8 E4M3FN max finite value is 448.0f (0x7E)
    check(near(haven_diff::compute::f8_e4m3_to_f32(0x7Eu), 448.0f, 1e-4f), "FP8 E4M3FN max finite mismatch");
    check(std::isnan(haven_diff::compute::f8_e4m3_to_f32(0x7Fu)), "FP8 E4M3FN 0x7F must be NaN");
}

// ============================================================================
// 3. Blocked AVX2 GEMM & Mixed Precision (F16 / BF16 / FP8)
// ============================================================================
void test_blocked_gemm_and_mixed_precision() {
    haven_diff::DeterministicRng rng(777);
    // Odd prime-ish sizes to stress every micro-kernel + scalar/vector tail loop
    constexpr size_t M = 53, N = 71, K = 67;
    std::vector<float> A(M * K), Bt(N * K), Bn(K * N), C_bt(M * N), C_nn(M * N);
    rng.fill_normal_f32(A.data(), A.size());
    rng.fill_normal_f32(Bt.data(), Bt.size());
    for (size_t n = 0; n < N; ++n) {
        for (size_t k = 0; k < K; ++k) {
            Bn[k * N + n] = Bt[n * K + k];
        }
    }

    haven_diff::compute::matmul_f32(A.data(), Bt.data(), C_bt.data(), M, N, K, true);
    haven_diff::compute::matmul_f32(A.data(), Bn.data(), C_nn.data(), M, N, K, false);

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (size_t k = 0; k < K; ++k) ref += static_cast<double>(A[m * K + k]) * Bt[n * K + k];
            check(near(C_bt[m * N + n], static_cast<float>(ref), 2e-4f), "Blocked matmul B_transposed mismatch");
            check(near(C_nn[m * N + n], static_cast<float>(ref), 2e-4f), "Blocked matmul non-transposed mismatch");
        }
    }

    // F16 / BF16 / FP8 fused GEMM parity vs dequantized matmul
    std::vector<uint16_t> Bf16(N * K), Bbf16(N * K);
    std::vector<uint8_t> Bf8(N * K);
    std::vector<float> Bf16_dec(N * K), Bbf16_dec(N * K), Bf8_dec(N * K);
    for (size_t i = 0; i < N * K; ++i) {
        Bf16[i] = haven_diff::compute::f32_to_f16(Bt[i]);
        Bbf16[i] = haven_diff::compute::f32_to_bf16(Bt[i]);
        Bf8[i] = haven_diff::compute::f32_to_f8_e4m3(Bt[i]);
    }
    haven_diff::compute::convert_f16_to_f32(Bf16.data(), Bf16_dec.data(), N * K);
    haven_diff::compute::convert_bf16_to_f32(Bbf16.data(), Bbf16_dec.data(), N * K);
    haven_diff::compute::convert_f8_e4m3_to_f32(Bf8.data(), Bf8_dec.data(), N * K);

    std::vector<float> C_f16(M * N), Ref_f16(M * N);
    std::vector<float> C_bf16(M * N), Ref_bf16(M * N);
    std::vector<float> C_f8(M * N), Ref_f8(M * N);

    haven_diff::compute::matmul_f32_f16(A.data(), Bf16.data(), C_f16.data(), M, N, K);
    haven_diff::compute::matmul_f32(A.data(), Bf16_dec.data(), Ref_f16.data(), M, N, K, true);
    haven_diff::compute::matmul_f32_bf16(A.data(), Bbf16.data(), C_bf16.data(), M, N, K);
    haven_diff::compute::matmul_f32(A.data(), Bbf16_dec.data(), Ref_bf16.data(), M, N, K, true);
    haven_diff::compute::matmul_f32_f8_e4m3(A.data(), Bf8.data(), C_f8.data(), M, N, K);
    haven_diff::compute::matmul_f32(A.data(), Bf8_dec.data(), Ref_f8.data(), M, N, K, true);

    for (size_t i = 0; i < M * N; ++i) {
        check(near(C_f16[i], Ref_f16[i], 2e-4f), "matmul_f32_f16 parity mismatch");
        check(near(C_bf16[i], Ref_bf16[i], 2e-4f), "matmul_f32_bf16 parity mismatch");
        check(near(C_f8[i], Ref_f8[i], 2e-4f), "matmul_f32_f8_e4m3 parity mismatch");
    }
}

// ============================================================================
// 4. Tiled Conv2D & Winograd F(2x2, 3x3) Exact Parity
// ============================================================================
void test_conv2d_and_winograd() {
    haven_diff::DeterministicRng rng(991);
    haven_diff::ScratchArena arena(4u * 1024u * 1024u);

    // 4a. 1x1 fast path
    {
        constexpr int ci = 24, co = 20, h = 11, w = 13;
        std::vector<float> in(ci * h * w), wt(co * ci), b(co), out(co * h * w), ref(co * h * w);
        rng.fill_normal_f32(in.data(), in.size());
        rng.fill_normal_f32(wt.data(), wt.size());
        rng.fill_normal_f32(b.data(), b.size());
        haven_diff::compute::conv2d_nchw_f32(in.data(), wt.data(), b.data(), out.data(), ci, h, w, co, 1, 1, 1, 0, &arena);
        reference_conv2d_nchw(in.data(), wt.data(), b.data(), ref.data(), ci, h, w, co, 1, 1, 1, 0);
        for (size_t i = 0; i < out.size(); ++i) {
            check(near(out[i], ref[i], 2e-4f), "Conv2D 1x1 mismatch");
        }
    }

    // 4b. Strided 3x3 tiled im2col
    {
        constexpr int ci = 8, co = 12, h = 11, w = 13;
        const int ho = (h + 2 - 3) / 2 + 1;
        const int wo = (w + 2 - 3) / 2 + 1;
        std::vector<float> in(ci * h * w), wt(co * ci * 9), b(co), out(co * ho * wo), ref(co * ho * wo);
        rng.fill_normal_f32(in.data(), in.size());
        rng.fill_normal_f32(wt.data(), wt.size());
        rng.fill_normal_f32(b.data(), b.size());
        haven_diff::compute::conv2d_nchw_f32(in.data(), wt.data(), b.data(), out.data(), ci, h, w, co, 3, 3, 2, 1, &arena);
        reference_conv2d_nchw(in.data(), wt.data(), b.data(), ref.data(), ci, h, w, co, 3, 3, 2, 1);
        for (size_t i = 0; i < out.size(); ++i) {
            check(near(out[i], ref[i], 2e-4f), "Conv2D strided 3x3 mismatch");
        }
    }

    // 4c. Winograd F(2x2, 3x3) on ODD spatial dimensions (17->19, 7x9) to verify tile boundary clipping
    {
        constexpr int ci = 17, co = 19, h = 7, w = 9;
        std::vector<float> in(ci * h * w), wt(co * ci * 9), b(co), out_wino(co * h * w), ref(co * h * w);
        rng.fill_normal_f32(in.data(), in.size());
        rng.fill_normal_f32(wt.data(), wt.size());
        rng.fill_normal_f32(b.data(), b.size());
        // Scale down slightly to avoid huge F32 cancellation noise
        for (float& x : in) x *= 0.25f;
        for (float& x : wt) x *= 0.25f;

        haven_diff::compute::conv2d_3x3_winograd_f32(in.data(), wt.data(), b.data(), out_wino.data(), ci, h, w, co, &arena);
        reference_conv2d_nchw(in.data(), wt.data(), b.data(), ref.data(), ci, h, w, co, 3, 3, 1, 1);
        for (size_t i = 0; i < out_wino.size(); ++i) {
            check(near(out_wino[i], ref[i], 5e-4f), "Winograd 3x3 parity mismatch on odd spatial dims");
        }
    }
}

// ============================================================================
// 5. Online FlashAttention-2 Parity (Self, Cross, GQA, Causal, Mask)
// ============================================================================
void test_flash_attention() {
    haven_diff::DeterministicRng rng(1337);

    // 5a. Self-attention (non-tile-multiple seq=73)
    {
        constexpr int H = 4, S = 73, D = 64;
        std::vector<float> Q(H * S * D), K(H * S * D), V(H * S * D), O(H * S * D), Ref(H * S * D);
        rng.fill_normal_f32(Q.data(), Q.size());
        rng.fill_normal_f32(K.data(), K.size());
        rng.fill_normal_f32(V.data(), V.size());
        haven_diff::compute::flash_attention_f32(Q.data(), K.data(), V.data(), O.data(), H, H, S, S, D);
        reference_attention(Q.data(), K.data(), V.data(), Ref.data(), H, H, S, S, D, 0.0f, false, nullptr);
        for (size_t i = 0; i < O.size(); ++i) {
            check(near(O[i], Ref[i], 1e-4f), "FlashAttention self-attn parity mismatch");
        }
    }

    // 5b. Cross-attention + GQA + additive spatial mask (seq_q=37, seq_kv=77)
    {
        constexpr int H = 4, KVH = 2, SQ = 37, SKV = 77, D = 40;
        std::vector<float> Q(H * SQ * D), K(KVH * SKV * D), V(KVH * SKV * D), O(H * SQ * D), Ref(H * SQ * D);
        std::vector<float> mask(SQ * SKV, 0.0f);
        rng.fill_normal_f32(Q.data(), Q.size());
        rng.fill_normal_f32(K.data(), K.size());
        rng.fill_normal_f32(V.data(), V.size());
        for (int q = 0; q < SQ; ++q) {
            for (int k = 40; k < SKV; ++k) {
                if (q < 18) mask[static_cast<size_t>(q) * SKV + k] = -1e9f; // regional spatial masking simulation
            }
        }
        haven_diff::compute::flash_attention_f32(Q.data(), K.data(), V.data(), O.data(), H, KVH, SQ, SKV, D, 0.0f, false, mask.data());
        reference_attention(Q.data(), K.data(), V.data(), Ref.data(), H, KVH, SQ, SKV, D, 0.0f, false, mask.data());
        for (size_t i = 0; i < O.size(); ++i) {
            check(near(O[i], Ref[i], 1e-4f), "FlashAttention cross-attn/GQA/mask parity mismatch");
        }
    }

    // 5c. Causal attention (CLIP / T5 style)
    {
        constexpr int H = 2, S = 35, D = 32;
        std::vector<float> Q(H * S * D), K(H * S * D), V(H * S * D), O(H * S * D), Ref(H * S * D);
        rng.fill_normal_f32(Q.data(), Q.size());
        rng.fill_normal_f32(K.data(), K.size());
        rng.fill_normal_f32(V.data(), V.size());
        haven_diff::compute::flash_attention_f32(Q.data(), K.data(), V.data(), O.data(), H, H, S, S, D, 0.0f, true, nullptr);
        reference_attention(Q.data(), K.data(), V.data(), Ref.data(), H, H, S, S, D, 0.0f, true, nullptr);
        for (size_t i = 0; i < O.size(); ++i) {
            check(near(O[i], Ref[i], 1e-4f), "FlashAttention causal parity mismatch");
        }
    }
}

// ============================================================================
// 6. Norms, Activations, Upsample2x & 2D Axial RoPE
// ============================================================================
void test_norms_ops_and_rope() {
    // GroupNorm
    std::vector<float> gn = {1.0f, 3.0f, 5.0f, 7.0f};
    haven_diff::compute::group_norm_f32(gn.data(), nullptr, nullptr, 2, 1, 2, 1, 1e-6f, false);
    float mean = (gn[0] + gn[1] + gn[2] + gn[3]) * 0.25f;
    check(near(mean, 0.0f, 1e-4f), "GroupNorm zero-mean invariant failed");

    // LayerNorm
    std::vector<float> ln = {2.0f, 4.0f, 6.0f, 8.0f};
    haven_diff::compute::layer_norm_f32(ln.data(), nullptr, nullptr, 1, 4, 1e-6f);
    check(near((ln[0] + ln[1] + ln[2] + ln[3]) * 0.25f, 0.0f, 1e-4f), "LayerNorm zero-mean failed");

    // RMSNorm
    std::vector<float> rn = {3.0f, 4.0f, 3.0f, 4.0f};
    haven_diff::compute::rms_norm_f32(rn.data(), nullptr, 1, 4, 1e-6f);
    float rms = std::sqrt((rn[0]*rn[0] + rn[1]*rn[1] + rn[2]*rn[2] + rn[3]*rn[3]) * 0.25f);
    check(near(rms, 1.0f, 1e-4f), "RMSNorm unit-RMS invariant failed");

    // GEGLU
    std::vector<float> geglu_in = {2.0f, -1.0f, 0.0f, 10.0f}; // val=[2,-1], gate=[0,10]
    std::vector<float> geglu_out(2);
    haven_diff::compute::geglu_f32(geglu_in.data(), geglu_out.data(), 1, 2, true);
    check(near(geglu_out[0], 0.0f, 1e-4f) && near(geglu_out[1], -10.0f, 1e-3f), "GEGLU output mismatch");

    // Upsample 2x
    std::vector<float> up_in = {1.0f, 2.0f, 3.0f, 4.0f}; // 1x2x2
    std::vector<float> up_out(16, 0.0f);
    haven_diff::compute::upsample_nearest2x_nchw_f32(up_in.data(), up_out.data(), 1, 2, 2);
    check(near(up_out[0], 1.0f) && near(up_out[1], 1.0f) && near(up_out[4], 1.0f) && near(up_out[15], 4.0f),
          "Upsample2x values mismatch");

    // 2D Axial RoPE preserves L2 norm of every token vector
    haven_diff::DeterministicRng rng(42);
    constexpr int H = 2, GH = 4, GW = 4, D = 16;
    std::vector<float> x(H * GH * GW * D);
    rng.fill_normal_f32(x.data(), x.size());
    std::vector<float> orig = x;
    haven_diff::compute::apply_rope_2d_f32(x.data(), H, GH, GW, D);
    for (int t = 0; t < H * GH * GW; ++t) {
        double n0 = 0.0, n1 = 0.0;
        for (int d = 0; d < D; ++d) {
            n0 += static_cast<double>(orig[t * D + d]) * orig[t * D + d];
            n1 += static_cast<double>(x[t * D + d]) * x[t * D + d];
        }
        check(near(static_cast<float>(n0), static_cast<float>(n1), 1e-4f), "2D RoPE must preserve token L2 norm");
    }
    // At (y=0, x=0), rotation angle is 0 -> vector unchanged; at (y=2, x=3), vector rotates
    check(near(x[0], orig[0], 1e-5f), "2D RoPE at (0,0) should be identity");
    check(!near(x[(2 * GW + 3) * D], orig[(2 * GW + 3) * D], 1e-3f), "2D RoPE at (2,3) should rotate");
}

// ============================================================================
// 7. Native Quantized Dequant-GEMM Parity (Q4_0, Q8_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS)
// ============================================================================
void test_quantized_kernels() {
    haven_diff::DeterministicRng rng(2026);
    constexpr size_t M = 7, N = 19, K = 512;

    std::vector<float> A(M * K), B(N * K);
    rng.fill_normal_f32(A.data(), A.size());
    rng.fill_normal_f32(B.data(), B.size());

    std::vector<uint16_t> bias_f16(N);
    for (size_t n = 0; n < N; ++n) bias_f16[n] = haven_diff::compute::f32_to_f16(static_cast<float>(n) * 0.1f - 0.5f);
    haven_diff::TensorView bias_view{
        reinterpret_cast<const uint8_t*>(bias_f16.data()),
        bias_f16.size() * sizeof(uint16_t),
        haven_diff::DType::F16,
        haven_diff::TensorShape::make_contiguous({static_cast<int64_t>(N)}),
        "bias"
    };

    const struct QuantSpec {
        haven_diff::DType dt;
        float min_cos;
    } specs[] = {
        {haven_diff::DType::Q8_0,   0.9995f},
        {haven_diff::DType::Q6_K,   0.9990f},
        {haven_diff::DType::Q4_K,   0.9900f},
        {haven_diff::DType::Q4_0,   0.9850f},
        {haven_diff::DType::IQ4_NL, 0.9900f},
        {haven_diff::DType::IQ4_XS, 0.9900f},
    };

    for (const auto& sp : specs) {
        const size_t row_bytes = haven_diff::dtype_storage_bytes(sp.dt, K);
        std::vector<uint8_t> Bq(N * row_bytes);
        std::vector<float> B_dec(N * K);

        for (size_t n = 0; n < N; ++n) {
            check(haven_diff::quant::quantize_row(sp.dt, B.data() + n * K, Bq.data() + n * row_bytes, K),
                  "quantize_row failed");
            check(haven_diff::quant::dequantize_row(sp.dt, Bq.data() + n * row_bytes, B_dec.data() + n * K, K),
                  "dequantize_row failed");
        }

        const float cos = cosine_sim(B.data(), B_dec.data(), N * K);
        check(cos >= sp.min_cos, "Quantization round-trip cosine similarity too low");

        std::vector<float> C_fused(M * N), C_ref(M * N);
        haven_diff::TensorView w_view{
            Bq.data(),
            Bq.size(),
            sp.dt,
            haven_diff::TensorShape::make_contiguous({static_cast<int64_t>(N), static_cast<int64_t>(K)}),
            "weight"
        };

        check(haven_diff::quant::linear_f32(A.data(), w_view, &bias_view, C_fused.data(), M),
              "linear_f32 failed for quantized weight");
        haven_diff::compute::matmul_f32(A.data(), B_dec.data(), C_ref.data(), M, N, K, true);
        for (size_t m = 0; m < M; ++m) {
            for (size_t n = 0; n < N; ++n) {
                const float ref_val = C_ref[m * N + n] + haven_diff::compute::f16_to_f32(bias_f16[n]);
                check(near(C_fused[m * N + n], ref_val, 1e-3f),
                      "Fused quantized AVX2 GEMM diverged from dequantized F32 reference");
            }
        }

        // Also explicitly test M=1 GEMV fused AVX2 dot_f32_quant path
        std::vector<float> C_gemv(N);
        check(haven_diff::quant::linear_f32(A.data(), w_view, &bias_view, C_gemv.data(), 1),
              "linear_f32 M=1 GEMV failed");
        for (size_t n = 0; n < N; ++n) {
            const float ref_val = C_ref[n] + haven_diff::compute::f16_to_f32(bias_f16[n]);
            check(near(C_gemv[n], ref_val, 1e-3f), "M=1 fused quantized GEMV diverged from reference");
        }
    }
}

// ============================================================================
// 8. IDiffBackend Dispatch (CPU AVX2 Backend)
// ============================================================================
void test_backend_dispatch() {
    auto backend = haven_diff::create_cpu_backend();
    check(backend != nullptr && backend->kind() == haven_diff::BackendKind::CpuAvx2, "CPU backend init failed");

    haven_diff::ScratchArena arena(2u * 1024u * 1024u);
    // Conv2D with F16 weights through IDiffBackend
    std::vector<float> img(9, 1.0f);
    std::vector<uint16_t> kern_f16(9, haven_diff::compute::f32_to_f16(1.0f));
    float bias = 0.5f;
    std::vector<float> out(9, 0.0f);

    haven_diff::TensorView w_tv{
        reinterpret_cast<const uint8_t*>(kern_f16.data()), kern_f16.size() * 2,
        haven_diff::DType::F16, haven_diff::TensorShape::make_contiguous({1, 1, 3, 3}), "conv.w"
    };
    haven_diff::TensorView b_tv{
        reinterpret_cast<const uint8_t*>(&bias), sizeof(float),
        haven_diff::DType::F32, haven_diff::TensorShape::make_contiguous({1}), "conv.b"
    };

    check(backend->conv2d_nchw(img.data(), w_tv, &b_tv, out.data(), 1, 3, 3, 1, 3, 3, 1, 1, &arena),
          "Backend conv2d_nchw F16 failed");
    check(near(out[0], 4.5f) && near(out[1], 6.5f) && near(out[4], 9.5f), "Backend conv2d values mismatch");
}

// ============================================================================
// 9. Zero-Copy Safetensors (incl. FP8 & Scalar) & GGUF v3 (incl. Q6_K/IQ4_XS)
// ============================================================================
void test_safetensors_and_gguf_mmap() {
    const auto tmp_st = std::filesystem::temp_directory_path() / "haven_diff_test_model.safetensors";
    {
        const std::string header =
            "{\"__metadata__\":{\"arch\":\"sdxl\"},"
            "\"conditioner.embedders.0.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
            "\"logit_scale\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[16,20]},"
            "\"fp8_proj\":{\"dtype\":\"F8_E4M3\",\"shape\":[2],\"data_offsets\":[20,22]}}";
        const uint64_t hlen = static_cast<uint64_t>(header.size());
        std::ofstream f(tmp_st, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        const float vals[5] = {1.5f, -2.5f, 3.5f, -4.5f, 2.75f};
        f.write(reinterpret_cast<const char*>(vals), sizeof(vals));
        const uint8_t fp8_vals[2] = {haven_diff::compute::f32_to_f8_e4m3(1.5f), haven_diff::compute::f32_to_f8_e4m3(-2.0f)};
        f.write(reinterpret_cast<const char*>(fp8_vals), sizeof(fp8_vals));
    }

    std::string err;
    auto st = haven_diff::WeightArchive::open(tmp_st.string(), err);
    check(st != nullptr, err.c_str());
    check(st->format() == haven_diff::ArchiveFormat::Safetensors, "Format should be Safetensors");
    check(haven_diff::detect_model_family(*st) == haven_diff::ModelFamily::Sdxl, "SDXL detection failed");
    auto tv = st->find_tensor("conditioner.embedders.0.weight");
    check(tv.has_value() && tv->valid() && tv->numel() == 4, "Tensor lookup failed");
    check(near(tv->as<float>()[0], 1.5f) && near(tv->as<float>()[3], -4.5f), "Mapped float values wrong");
    auto sc = st->find_tensor("logit_scale");
    check(sc.has_value() && sc->numel() == 1 && near(sc->as<float>()[0], 2.75f), "0-D scalar Safetensors failed");
    auto fp8 = st->find_tensor("fp8_proj");
    check(fp8.has_value() && fp8->dtype == haven_diff::DType::F8_E4M3 &&
          near(haven_diff::compute::f8_e4m3_to_f32(fp8->data[0]), 1.5f, 0.1f), "FP8 Safetensors failed");
    st.reset();
    std::filesystem::remove(tmp_st);

    // GGUF v3 with DiffusionForge architecture & Q6_K tensor
    const auto tmp_gg = std::filesystem::temp_directory_path() / "haven_diff_test_forge.gguf";
    {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        write_bytes_u32(buf, 3); // version
        write_bytes_u64(buf, 2); // tensor_count
        write_bytes_u64(buf, 1); // kv_count

        write_gguf_string(buf, "general.architecture");
        write_bytes_u32(buf, 8);
        write_gguf_string(buf, "diffusion_forge");

        write_gguf_string(buf, "dit.blocks.0.qkv.weight");
        write_bytes_u32(buf, 2);
        write_bytes_u64(buf, 256); // dim0 (inner)
        write_bytes_u64(buf, 2);   // dim1 (outer)
        write_bytes_u32(buf, 14);  // Q6_K
        write_bytes_u64(buf, 0);   // rel_offset (size = 2 * 210 = 420 bytes)

        write_gguf_string(buf, "dit.blocks.0.norm.weight");
        write_bytes_u32(buf, 1);
        write_bytes_u64(buf, 4);
        write_bytes_u32(buf, 0);   // F32
        write_bytes_u64(buf, 448); // 32-byte aligned after 420

        while ((buf.size() % 32) != 0) buf.push_back(0);
        buf.resize(buf.size() + 448, 0);
        const float nvals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const auto* raw = reinterpret_cast<const uint8_t*>(nvals);
        buf.insert(buf.end(), raw, raw + sizeof(nvals));

        std::ofstream f(tmp_gg, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    auto gg = haven_diff::WeightArchive::open(tmp_gg.string(), err);
    check(gg != nullptr, err.c_str());
    check(haven_diff::detect_model_family(*gg) == haven_diff::ModelFamily::DiffusionForgeDiT, "DiffusionForge detection failed");
    auto q6 = gg->find_tensor("dit.blocks.0.qkv.weight");
    check(q6.has_value() && q6->dtype == haven_diff::DType::Q6_K && q6->byte_size == 420, "GGUF Q6_K size/dtype mismatch");
    auto nw = gg->find_tensor("dit.blocks.0.norm.weight");
    check(nw.has_value() && near(nw->as<float>()[3], 4.0f), "GGUF F32 payload mismatch");
    gg.reset();
    std::filesystem::remove(tmp_gg);
}

// ============================================================================
// 10. Schedulers (Euler, Euler_a, DPM++ 2M Karras, LCM, RectifiedFlow) & CFG
// ============================================================================
struct TaggedTextEncoder final : public haven_diff::ITextEncoder {
    bool encode(const std::string& prompt, haven_diff::Conditioning& out, std::string&) override {
        out.context = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 1});
        out.pooled = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 1});
        out.context.f32_data()[0] = (prompt == "neg") ? 0.0f : 1.0f;
        return true;
    }
};

struct FlowCfgTestDenoiser final : public haven_diff::IDenoiser {
    explicit FlowCfgTestDenoiser(std::vector<float> initial_noise, float target_cond, float target_uncond)
        : initial_noise_(std::move(initial_noise)), target_cond_(target_cond), target_uncond_(target_uncond) {}

    haven_diff::ModelFamily family() const noexcept override { return haven_diff::ModelFamily::FluxDiT; }
    int latent_channels() const noexcept override { return 4; }
    int spatial_compression() const noexcept override { return 8; }

    bool predict(const haven_diff::TensorBuffer&,
                 double,
                 const haven_diff::Conditioning& cond,
                 haven_diff::TensorBuffer& out,
                 std::string&) override {
        ++call_count;
        const bool is_cond = cond.context.f32_data()[0] > 0.5f;
        const float target = is_cond ? target_cond_ : target_uncond_;
        float* dst = out.f32_data();
        for (size_t i = 0; i < initial_noise_.size(); ++i) {
            dst[i] = initial_noise_[i] - target;
        }
        return true;
    }

    std::vector<float> initial_noise_;
    float target_cond_;
    float target_uncond_;
    int call_count = 0;
};

struct IdentityVae final : public haven_diff::IVaeDecoder {
    bool decode(const haven_diff::TensorBuffer& latent,
                haven_diff::ImageRgb8& out_image,
                std::string&) override {
        const int h = static_cast<int>(latent.shape().dims[2]);
        const int w = static_cast<int>(latent.shape().dims[3]);
        out_image.width = w;
        out_image.height = h;
        out_image.pixels.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 0);
        const float* l = latent.f32_data();
        for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
            const uint8_t px = static_cast<uint8_t>(std::clamp(l[i], 0.0f, 1.0f) * 255.0f + 0.5f);
            out_image.pixels[i * 3 + 0] = px;
            out_image.pixels[i * 3 + 1] = px;
            out_image.pixels[i * 3 + 2] = px;
        }
        return true;
    }
};

void test_schedulers_cfg_and_pipeline() {
    // 10a. RectifiedFlow + CFG verification:
    // target_uncond = 0.1, target_cond = 0.2, cfg_scale = 5.0 => effective target = 0.1 + 5.0 * (0.2 - 0.1) = 0.6!
    {
        haven_diff::GenerationRequest req;
        req.prompt = "pos";
        req.negative_prompt = "neg";
        req.width = 16;
        req.height = 16;
        req.steps = 4;
        req.cfg_scale = 5.0f;
        req.seed = 12345;
        req.sampler = haven_diff::SamplerKind::RectifiedFlow;

        haven_diff::DeterministicRng ref_rng(req.seed);
        std::vector<float> eps(4 * 2 * 2);
        ref_rng.fill_normal_f32(eps.data(), eps.size());

        auto denoiser = std::make_unique<FlowCfgTestDenoiser>(eps, 0.2f, 0.1f);
        auto* raw_denoiser = denoiser.get();

        int progress_calls = 0;
        req.on_progress = [&](const haven_diff::GenerationProgress&) {
            ++progress_calls;
            return true;
        };

        haven_diff::DiffusionSession session(
            std::make_unique<TaggedTextEncoder>(),
            std::move(denoiser),
            std::make_unique<IdentityVae>());

        haven_diff::ImageRgb8 img;
        std::string err;
        check(session.generate(req, img, err), err.c_str());
        check(raw_denoiser->call_count == 8, "CFG>1 must run 2 denoiser passes per step");
        check(progress_calls == 5, "Progress callback should fire steps+1 times");
        // 0.6 * 255 = 153
        check(img.pixels[0] >= 152 && img.pixels[0] <= 154, "CFG effective guidance target mismatch");

        // Verify cfg_scale = 1.0 skips uncond pass
        raw_denoiser->call_count = 0;
        req.cfg_scale = 1.0f;
        check(session.generate(req, img, err), err.c_str());
        check(raw_denoiser->call_count == 4, "CFG==1.0 must skip uncond pass (1 pass/step)");
        // 0.2 * 255 = 51
        check(img.pixels[0] >= 50 && img.pixels[0] <= 52, "CFG==1.0 convergence mismatch");

        const auto tmp_ppm = std::filesystem::temp_directory_path() / "haven_diff_test_out.ppm";
        check(haven_diff::save_ppm(tmp_ppm.string(), img, err), err.c_str());
        check(std::filesystem::file_size(tmp_ppm) > 10, "PPM output empty");
        std::filesystem::remove(tmp_ppm);
    }

    // 10b. DPM++ 2M Karras exact convergence when denoiser predicts exact eps = (x - x0) / sigma
    {
        haven_diff::NoiseScheduler sched(haven_diff::SamplerKind::Dpmpp2mKarras, 10);
        const float target_x0 = 0.75f;
        const float eps_init = -1.25f;
        float x = eps_init * static_cast<float>(sched.schedule().front().sigma);
        float prev_d = 0.0f;
        for (int i = 0; i < sched.steps(); ++i) {
            const float sigma = static_cast<float>(sched.schedule()[static_cast<size_t>(i)].sigma);
            const float eps_pred = (x - target_x0) / sigma;
            sched.step(i, &eps_pred, &x, 1, nullptr, haven_diff::PredictionType::Epsilon, &prev_d);
        }
        check(near(x, target_x0, 1e-3f), "DPM++ 2M Karras exact convergence failed");
    }

    // 10c. V-Prediction exact denoising check (v = alpha*eps - sigma_vp*x0 -> denoised == x0)
    {
        const float sigma = 2.5f;
        const float x0 = 0.4f;
        const float eps = -0.8f;
        const float x = x0 + sigma * eps;
        // In k-diffusion normalized coordinates: alpha = 1/sqrt(s^2+1), sigma_vp = s/sqrt(s^2+1)
        const float denom = std::sqrt(sigma * sigma + 1.0f);
        const float v = (eps - sigma * x0) / denom;
        const float pred_x0 = haven_diff::NoiseScheduler::to_denoised(haven_diff::PredictionType::VPrediction, x, sigma, v);
        check(near(pred_x0, x0, 1e-5f), "VPrediction to_denoised identity failed");
    }

    // 10d. EulerAncestral & LCM zero-alloc smoke convergence
    {
        haven_diff::DeterministicRng rng(99);
        for (auto kind : {haven_diff::SamplerKind::EulerAncestral, haven_diff::SamplerKind::Lcm}) {
            haven_diff::NoiseScheduler sched(kind, 6);
            const float target_x0 = 0.5f;
            float x = 0.9f * static_cast<float>(sched.schedule().front().sigma);
            for (int i = 0; i < sched.steps(); ++i) {
                const float sigma = static_cast<float>(sched.schedule()[static_cast<size_t>(i)].sigma);
                const float eps_pred = (x - target_x0) / sigma;
                sched.step(i, &eps_pred, &x, 1, &rng, haven_diff::PredictionType::Epsilon);
            }
            check(near(x, target_x0, 1e-3f), "Ancestral/LCM final step must converge cleanly to x0");
        }
    }
}

// ============================================================================
// Helper: In-Memory Safetensors Writer for Synthetic Model Parity Tests
// ============================================================================
struct MiniSafetensorsBuilder {
    struct Rec {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<float> data;
    };
    std::vector<Rec> recs;

    void add_f32(std::string name, std::vector<int64_t> shape, std::vector<float> data) {
        recs.push_back(Rec{std::move(name), std::move(shape), std::move(data)});
    }

    void add_filled(std::string name, std::vector<int64_t> shape, float val) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        add_f32(std::move(name), std::move(shape), std::vector<float>(n, val));
    }

    void add_normal(std::string name, std::vector<int64_t> shape, haven_diff::DeterministicRng& rng, float scale = 0.05f) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> v(n);
        rng.fill_normal_f32(v.data(), n);
        for (float& x : v) x *= scale;
        add_f32(std::move(name), std::move(shape), std::move(v));
    }

    std::vector<std::pair<std::string, std::string>> meta;
    void add_meta(std::string k, std::string v) { meta.emplace_back(std::move(k), std::move(v)); }

    void write_to(const std::filesystem::path& path) const {
        std::string hdr = "{";
        bool first_entry = true;
        if (!meta.empty()) {
            hdr += "\"__metadata__\":{";
            for (size_t i = 0; i < meta.size(); ++i) {
                if (i) hdr += ",";
                auto esc = [](const std::string& s) {
                    std::string o;
                    for (char c : s) {
                        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
                        else o.push_back(c);
                    }
                    return o;
                };
                hdr += "\"" + esc(meta[i].first) + "\":\"" + esc(meta[i].second) + "\"";
            }
            hdr += "}";
            first_entry = false;
        }
        size_t off = 0;
        for (size_t i = 0; i < recs.size(); ++i) {
            if (!first_entry) hdr += ",";
            first_entry = false;
            const size_t bytes = recs[i].data.size() * sizeof(float);
            hdr += "\"" + recs[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
            for (size_t j = 0; j < recs[i].shape.size(); ++j) {
                if (j) hdr += ",";
                hdr += std::to_string(recs[i].shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
        }
        hdr += "}";
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& r : recs) {
            f.write(reinterpret_cast<const char*>(r.data.data()), static_cast<std::streamsize>(r.data.size() * sizeof(float)));
        }
    }
};

// ============================================================================
// 11. CLIP BPE Tokenizer & Prompt Emphasis Parser
// ============================================================================
void test_clip_bpe_and_emphasis() {
    const auto segs = haven_diff::parse_weighted_prompt("a (cyberpunk:1.35) ((neon)) [blurry] \\(literal\\)");
    check(segs.size() == 7, "Unexpected parsed weighted segment count");
    check(near(segs[0].weight, 1.0f), "Base segment weight should be 1.0");
    check(segs[1].text == "cyberpunk" && near(segs[1].weight, 1.35f, 1e-4f), "Explicit (word:1.35) weight mismatch");
    check(segs[2].text == " " && near(segs[2].weight, 1.0f, 1e-4f), "Inter-group space should have weight 1.0");

    bool saw_neon = false, saw_blurry = false, saw_literal = false;
    for (const auto& s : segs) {
        if (s.text == "neon") {
            check(near(s.weight, 1.21f, 1e-3f), "Double-paren ((neon)) weight should be 1.21");
            saw_neon = true;
        }
        if (s.text == "blurry") {
            check(near(s.weight, 1.0f / 1.1f, 1e-3f), "Bracket [blurry] weight should be 1/1.1");
            saw_blurry = true;
        }
        if (s.text.find("(literal)") != std::string::npos) {
            check(near(s.weight, 1.0f, 1e-4f), "Escaped literal parens should keep weight 1.0");
            saw_literal = true;
        }
    }
    check(saw_neon && saw_blurry && saw_literal, "Missing expected weighted prompt segments");

    // BPE merge rank priority test
    haven_diff::ClipBpeTokenizer tok;
    tok.load_from_merges({
        {"c", "a"},
        {"ca", "t</w>"},
        {"d", "o"},
        {"do", "g</w>"}
    });
    const auto cat_ids = tok.encode_raw("Cat");
    const auto dog_ids = tok.encode_raw("dog");
    check(cat_ids.size() == 1 && dog_ids.size() == 1 && cat_ids[0] != dog_ids[0],
          "BPE merge should collapse 'cat' and 'dog' into single distinct tokens");

    // CLIP-L pads with EOS, OpenCLIP pads with 0
    const auto cl_chunks = tok.encode_weighted("(cat:1.4) dog", 8, -1);
    const auto oc_chunks = tok.encode_weighted("(cat:1.4) dog", 8, 0);
    check(cl_chunks.size() == 1 && cl_chunks[0].ids.size() == 8, "Chunk length mismatch");
    check(cl_chunks[0].ids[0] == tok.bos_token_id() && cl_chunks[0].ids[3] == tok.eos_token_id(),
          "BOS/EOS framing mismatch");
    check(cl_chunks[0].ids[7] == tok.eos_token_id(), "CLIP-L trailing pad must be EOS");
    check(oc_chunks[0].ids[7] == 0, "OpenCLIP trailing pad must be 0");
    check(near(cl_chunks[0].weights[1], 1.4f, 1e-4f) && near(cl_chunks[0].weights[2], 1.0f, 1e-4f),
          "Per-token prompt weight alignment mismatch");
}

// ============================================================================
// 12. CLIP-L, OpenCLIP-bigG & SDXL Dual-CLIP Forward + Causal Invariance
// ============================================================================
void test_clip_l_and_openclip_dual() {
    haven_diff::DeterministicRng rng(5150);
    constexpr int V = 600;
    constexpr int S = 16;
    constexpr int D = 64; // 1 head of 64
    constexpr int MLP = 128;

    MiniSafetensorsBuilder sb;
    // Build mini SDXL Dual-CLIP checkpoint: embedders.0 (CLIP-L) + embedders.1 (OpenCLIP-bigG)
    const std::string p0 = "conditioner.embedders.0.transformer.text_model.";
    sb.add_normal(p0 + "embeddings.token_embedding.weight", {V, D}, rng);
    sb.add_normal(p0 + "embeddings.position_embedding.weight", {S, D}, rng);
    for (int l = 0; l < 2; ++l) {
        const std::string lp = p0 + "encoder.layers." + std::to_string(l) + ".";
        sb.add_filled(lp + "layer_norm1.weight", {D}, 1.0f);
        sb.add_filled(lp + "layer_norm1.bias", {D}, 0.0f);
        sb.add_normal(lp + "self_attn.q_proj.weight", {D, D}, rng);
        sb.add_filled(lp + "self_attn.q_proj.bias", {D}, 0.0f);
        sb.add_normal(lp + "self_attn.k_proj.weight", {D, D}, rng);
        sb.add_filled(lp + "self_attn.k_proj.bias", {D}, 0.0f);
        sb.add_normal(lp + "self_attn.v_proj.weight", {D, D}, rng);
        sb.add_filled(lp + "self_attn.v_proj.bias", {D}, 0.0f);
        sb.add_normal(lp + "self_attn.out_proj.weight", {D, D}, rng);
        sb.add_filled(lp + "self_attn.out_proj.bias", {D}, 0.0f);
        sb.add_filled(lp + "layer_norm2.weight", {D}, 1.0f);
        sb.add_filled(lp + "layer_norm2.bias", {D}, 0.0f);
        sb.add_normal(lp + "mlp.fc1.weight", {MLP, D}, rng);
        sb.add_filled(lp + "mlp.fc1.bias", {MLP}, 0.0f);
        sb.add_normal(lp + "mlp.fc2.weight", {D, MLP}, rng);
        sb.add_filled(lp + "mlp.fc2.bias", {D}, 0.0f);
    }
    sb.add_filled(p0 + "final_layer_norm.weight", {D}, 1.0f);
    sb.add_filled(p0 + "final_layer_norm.bias", {D}, 0.0f);

    const std::string p1 = "conditioner.embedders.1.model.";
    sb.add_normal(p1 + "token_embedding.weight", {V, D}, rng);
    sb.add_normal(p1 + "positional_embedding", {S, D}, rng);
    for (int l = 0; l < 2; ++l) {
        const std::string lp = p1 + "transformer.resblocks." + std::to_string(l) + ".";
        sb.add_filled(lp + "ln_1.weight", {D}, 1.0f);
        sb.add_filled(lp + "ln_1.bias", {D}, 0.0f);
        sb.add_normal(lp + "attn.in_proj_weight", {3 * D, D}, rng);
        sb.add_filled(lp + "attn.in_proj_bias", {3 * D}, 0.0f);
        sb.add_normal(lp + "attn.out_proj.weight", {D, D}, rng);
        sb.add_filled(lp + "attn.out_proj.bias", {D}, 0.0f);
        sb.add_filled(lp + "ln_2.weight", {D}, 1.0f);
        sb.add_filled(lp + "ln_2.bias", {D}, 0.0f);
        sb.add_normal(lp + "mlp.c_fc.weight", {MLP, D}, rng);
        sb.add_filled(lp + "mlp.c_fc.bias", {MLP}, 0.0f);
        sb.add_normal(lp + "mlp.c_proj.weight", {D, MLP}, rng);
        sb.add_filled(lp + "mlp.c_proj.bias", {D}, 0.0f);
    }
    sb.add_filled(p1 + "ln_final.weight", {D}, 1.0f);
    sb.add_filled(p1 + "ln_final.bias", {D}, 0.0f);
    sb.add_normal(p1 + "text_projection", {D, D}, rng);

    const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_dual_clip.safetensors";
    sb.write_to(tmp);

    std::string err;
    auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
    check(ar != nullptr, err.c_str());

    auto backend = haven_diff::create_cpu_backend();
    auto tok = std::make_shared<haven_diff::ClipBpeTokenizer>();
    auto enc = haven_diff::ClipConditioningEncoder::create_from_archive(*ar, *backend, tok, err);
    check(enc != nullptr && enc->is_sdxl_dual() && enc->output_dim() == 2 * D, "SDXL dual CLIP init failed");

    haven_diff::Conditioning cond1, cond2;
    check(enc->encode("hello world", cond1, err), err.c_str());
    check(enc->encode("hello galaxy", cond2, err), err.c_str());
    check(cond1.context.shape().dims == std::vector<int64_t>({S, 2 * D}), "Dual-CLIP context shape mismatch");
    check(cond1.pooled.shape().dims == std::vector<int64_t>({1, D}), "Dual-CLIP pooled shape mismatch");

    // Causal invariance check: BOS (pos 0) and first word prefix "hello" share identical leading tokens,
    // so token 0 hidden state MUST be bit-nearly identical despite differing later tokens!
    const float* c1 = cond1.context.f32_data();
    const float* c2 = cond2.context.f32_data();
    for (int d = 0; d < 2 * D; ++d) {
        check(near(c1[d], c2[d], 1e-5f), "Causal attention invariance violated on prefix token 0");
    }
    // Pooled embeddings MUST differ because "world" != "galaxy"
    double pooled_diff = 0.0;
    for (int d = 0; d < D; ++d) pooled_diff += std::fabs(cond1.pooled.f32_data()[d] - cond2.pooled.f32_data()[d]);
    check(pooled_diff > 1e-4, "Pooled embeddings should differ for different prompts");

    enc.reset();
    ar.reset();
    std::filesystem::remove(tmp);
}

// ============================================================================
// 13. TAESD & AutoencoderKL (Untiled + Feathered Tiled) VAE Decoders
// ============================================================================
void test_taesd_and_tiled_vae() {
    haven_diff::DeterministicRng rng(8080);
    auto backend = haven_diff::create_cpu_backend();

    // 13a. Synthetic mini TAESD (channels=16, 8x upsample: [1,4,4,4] -> 32x32 RGB8)
    {
        constexpr int C = 16;
        MiniSafetensorsBuilder sb;
        sb.add_normal("1.weight", {C, 4, 3, 3}, rng, 0.1f);
        sb.add_filled("1.bias", {C}, 0.0f);
        for (int id : {3, 4, 5, 8, 9, 10, 13, 14, 15, 18}) {
            const std::string p = std::to_string(id) + ".conv.";
            sb.add_normal(p + "0.weight", {C, C, 3, 3}, rng, 0.05f);
            sb.add_filled(p + "0.bias", {C}, 0.0f);
            sb.add_normal(p + "2.weight", {C, C, 3, 3}, rng, 0.05f);
            sb.add_filled(p + "2.bias", {C}, 0.0f);
            sb.add_normal(p + "4.weight", {C, C, 3, 3}, rng, 0.05f);
            sb.add_filled(p + "4.bias", {C}, 0.0f);
        }
        for (int id : {7, 12, 17}) {
            sb.add_normal(std::to_string(id) + ".weight", {C, C, 3, 3}, rng, 0.05f);
        }
        sb.add_normal("19.weight", {3, C, 3, 3}, rng, 0.1f);
        sb.add_filled("19.bias", {3}, 0.5f);

        const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_taesd.safetensors";
        sb.write_to(tmp);

        std::string err;
        auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
        check(ar != nullptr, err.c_str());
        auto dec = haven_diff::TaesdDecoder::create_auto(*ar, *backend, err);
        check(dec != nullptr, err.c_str());

        haven_diff::TensorBuffer lat(haven_diff::DType::F32, {1, 4, 4, 4});
        rng.fill_normal_f32(lat.f32_data(), static_cast<size_t>(lat.shape().numel()));

        haven_diff::ImageRgb8 img;
        check(dec->decode(lat, img, err), err.c_str());
        check(img.valid() && img.width == 32 && img.height == 32, "TAESD 8x output dimensions wrong");

        dec.reset();
        ar.reset();
        std::filesystem::remove(tmp);
    }

    // 13b. Synthetic mini AutoencoderKL (2 up levels -> 2x upsample; verifies untiled + tiled execution)
    {
        constexpr int C_mid = 32;
        constexpr int C_low = 16;
        MiniSafetensorsBuilder sb;
        sb.add_normal("post_quant_conv.weight", {4, 4, 1, 1}, rng, 0.2f);
        sb.add_filled("post_quant_conv.bias", {4}, 0.0f);
        sb.add_normal("decoder.conv_in.weight", {C_mid, 4, 3, 3}, rng, 0.1f);
        sb.add_filled("decoder.conv_in.bias", {C_mid}, 0.0f);

        auto add_resnet = [&](const std::string& p, int ci, int co) {
            sb.add_filled(p + ".norm1.weight", {ci}, 1.0f);
            sb.add_filled(p + ".norm1.bias", {ci}, 0.0f);
            sb.add_normal(p + ".conv1.weight", {co, ci, 3, 3}, rng, 0.05f);
            sb.add_filled(p + ".conv1.bias", {co}, 0.0f);
            sb.add_filled(p + ".norm2.weight", {co}, 1.0f);
            sb.add_filled(p + ".norm2.bias", {co}, 0.0f);
            sb.add_normal(p + ".conv2.weight", {co, co, 3, 3}, rng, 0.05f);
            sb.add_filled(p + ".conv2.bias", {co}, 0.0f);
            if (ci != co) {
                sb.add_normal(p + ".nin_shortcut.weight", {co, ci, 1, 1}, rng, 0.1f);
                sb.add_filled(p + ".nin_shortcut.bias", {co}, 0.0f);
            }
        };

        add_resnet("decoder.mid.block_1", C_mid, C_mid);
        sb.add_filled("decoder.mid.attn_1.norm.weight", {C_mid}, 1.0f);
        sb.add_filled("decoder.mid.attn_1.norm.bias", {C_mid}, 0.0f);
        sb.add_normal("decoder.mid.attn_1.q.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("decoder.mid.attn_1.q.bias", {C_mid}, 0.0f);
        sb.add_normal("decoder.mid.attn_1.k.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("decoder.mid.attn_1.k.bias", {C_mid}, 0.0f);
        sb.add_normal("decoder.mid.attn_1.v.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("decoder.mid.attn_1.v.bias", {C_mid}, 0.0f);
        sb.add_normal("decoder.mid.attn_1.proj_out.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("decoder.mid.attn_1.proj_out.bias", {C_mid}, 0.0f);
        add_resnet("decoder.mid.block_2", C_mid, C_mid);

        // up.1 (with upsample 2x) -> up.0 (channel reduction C_mid -> C_low, no upsample)
        add_resnet("decoder.up.1.block.0", C_mid, C_mid);
        sb.add_normal("decoder.up.1.upsample.conv.weight", {C_mid, C_mid, 3, 3}, rng, 0.05f);
        sb.add_filled("decoder.up.1.upsample.conv.bias", {C_mid}, 0.0f);
        add_resnet("decoder.up.0.block.0", C_mid, C_low);

        sb.add_filled("decoder.norm_out.weight", {C_low}, 1.0f);
        sb.add_filled("decoder.norm_out.bias", {C_low}, 0.0f);
        sb.add_normal("decoder.conv_out.weight", {3, C_low, 3, 3}, rng, 0.1f);
        sb.add_filled("decoder.conv_out.bias", {3}, 0.0f);

        const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_vae_kl.safetensors";
        sb.write_to(tmp);

        std::string err;
        auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
        check(ar != nullptr, err.c_str());

        haven_diff::TensorBuffer lat(haven_diff::DType::F32, {1, 4, 12, 12});
        rng.fill_normal_f32(lat.f32_data(), static_cast<size_t>(lat.shape().numel()));

        haven_diff::VaeDecodeOptions untiled_opts{0.13025f, 0, 0};
        auto dec = haven_diff::AutoencoderKlDecoder::create_auto(*ar, *backend, err, untiled_opts);
        check(dec != nullptr, err.c_str());

        haven_diff::TensorBuffer rgb_untiled, rgb_tiled;
        check(dec->decode_to_f32(lat, rgb_untiled, err), err.c_str());
        check(rgb_untiled.shape().dims == std::vector<int64_t>({1, 3, 24, 24}), "Untiled VAE output shape mismatch");

        dec->set_options(haven_diff::VaeDecodeOptions{0.13025f, 8, 2});
        check(dec->decode_to_f32(lat, rgb_tiled, err), err.c_str());
        check(rgb_tiled.shape().dims == std::vector<int64_t>({1, 3, 24, 24}), "Tiled VAE output shape mismatch");

        for (size_t i = 0; i < static_cast<size_t>(rgb_tiled.shape().numel()); ++i) {
            const float v = rgb_tiled.f32_data()[i];
            check(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "Tiled VAE produced out-of-range/NaN pixel");
        }

        haven_diff::ImageRgb8 img;
        check(dec->decode(lat, img, err), err.c_str());
        check(img.valid() && img.width == 24 && img.height == 24, "VAE RGB8 decode mismatch");

        dec.reset();
        ar.reset();
        std::filesystem::remove(tmp);
    }
}

// ============================================================================
// 14. Clean-Room SD1.5 / SDXL UNet Forward, Full DiffusionSession & PNG Writer
// ============================================================================
void test_unet_and_png_pipeline() {
    haven_diff::DeterministicRng rng(9001);
    auto backend = haven_diff::create_cpu_backend();

    auto build_mini_unet = [&](MiniSafetensorsBuilder& sb, bool is_sdxl) {
        constexpr int C = 16;
        constexpr int T = 32;
        constexpr int CTX = 16;
        const std::string p = "model.diffusion_model.";

        sb.add_normal(p + "time_embed.0.weight", {T, C}, rng, 0.1f);
        sb.add_filled(p + "time_embed.0.bias", {T}, 0.0f);
        sb.add_normal(p + "time_embed.2.weight", {T, T}, rng, 0.1f);
        sb.add_filled(p + "time_embed.2.bias", {T}, 0.0f);

        if (is_sdxl) {
            constexpr int LBL = 16 + 6 * 8; // pooled=16 + 6 micro-cond * 8 = 64
            sb.add_normal(p + "label_emb.0.0.weight", {T, LBL}, rng, 0.1f);
            sb.add_filled(p + "label_emb.0.0.bias", {T}, 0.0f);
            sb.add_normal(p + "label_emb.0.2.weight", {T, T}, rng, 0.1f);
            sb.add_filled(p + "label_emb.0.2.bias", {T}, 0.0f);
        }

        auto add_res = [&](const std::string& rp, int ci, int co) {
            sb.add_filled(rp + ".in_layers.0.weight", {ci}, 1.0f);
            sb.add_filled(rp + ".in_layers.0.bias", {ci}, 0.0f);
            sb.add_normal(rp + ".in_layers.2.weight", {co, ci, 3, 3}, rng, 0.05f);
            sb.add_filled(rp + ".in_layers.2.bias", {co}, 0.0f);
            sb.add_normal(rp + ".emb_layers.1.weight", {co, T}, rng, 0.05f);
            sb.add_filled(rp + ".emb_layers.1.bias", {co}, 0.0f);
            sb.add_filled(rp + ".out_layers.0.weight", {co}, 1.0f);
            sb.add_filled(rp + ".out_layers.0.bias", {co}, 0.0f);
            sb.add_normal(rp + ".out_layers.3.weight", {co, co, 3, 3}, rng, 0.05f);
            sb.add_filled(rp + ".out_layers.3.bias", {co}, 0.0f);
            if (ci != co) {
                sb.add_normal(rp + ".skip_connection.weight", {co, ci, 1, 1}, rng, 0.1f);
                sb.add_filled(rp + ".skip_connection.bias", {co}, 0.0f);
            }
        };

        auto add_st = [&](const std::string& sp, int ch, int depth) {
            sb.add_filled(sp + ".norm.weight", {ch}, 1.0f);
            sb.add_filled(sp + ".norm.bias", {ch}, 0.0f);
            if (is_sdxl) {
                sb.add_normal(sp + ".proj_in.weight", {ch, ch}, rng, 0.05f);
                sb.add_normal(sp + ".proj_out.weight", {ch, ch}, rng, 0.05f);
            } else {
                sb.add_normal(sp + ".proj_in.weight", {ch, ch, 1, 1}, rng, 0.05f);
                sb.add_normal(sp + ".proj_out.weight", {ch, ch, 1, 1}, rng, 0.05f);
            }
            sb.add_filled(sp + ".proj_in.bias", {ch}, 0.0f);
            sb.add_filled(sp + ".proj_out.bias", {ch}, 0.0f);
            for (int b = 0; b < depth; ++b) {
                const std::string tp = sp + ".transformer_blocks." + std::to_string(b);
                sb.add_filled(tp + ".norm1.weight", {ch}, 1.0f);
                sb.add_filled(tp + ".norm1.bias", {ch}, 0.0f);
                sb.add_normal(tp + ".attn1.to_q.weight", {ch, ch}, rng, 0.05f);
                sb.add_normal(tp + ".attn1.to_k.weight", {ch, ch}, rng, 0.05f);
                sb.add_normal(tp + ".attn1.to_v.weight", {ch, ch}, rng, 0.05f);
                sb.add_normal(tp + ".attn1.to_out.0.weight", {ch, ch}, rng, 0.05f);
                sb.add_filled(tp + ".attn1.to_out.0.bias", {ch}, 0.0f);
                sb.add_filled(tp + ".norm2.weight", {ch}, 1.0f);
                sb.add_filled(tp + ".norm2.bias", {ch}, 0.0f);
                sb.add_normal(tp + ".attn2.to_q.weight", {ch, ch}, rng, 0.05f);
                sb.add_normal(tp + ".attn2.to_k.weight", {ch, CTX}, rng, 0.05f);
                sb.add_normal(tp + ".attn2.to_v.weight", {ch, CTX}, rng, 0.05f);
                sb.add_normal(tp + ".attn2.to_out.0.weight", {ch, ch}, rng, 0.05f);
                sb.add_filled(tp + ".attn2.to_out.0.bias", {ch}, 0.0f);
                sb.add_filled(tp + ".norm3.weight", {ch}, 1.0f);
                sb.add_filled(tp + ".norm3.bias", {ch}, 0.0f);
                sb.add_normal(tp + ".ff.net.0.proj.weight", {ch * 4, ch}, rng, 0.05f);
                sb.add_filled(tp + ".ff.net.0.proj.bias", {ch * 4}, 0.0f);
                sb.add_normal(tp + ".ff.net.2.weight", {ch, ch * 2}, rng, 0.05f);
                sb.add_filled(tp + ".ff.net.2.bias", {ch}, 0.0f);
            }
        };

        // 3 input_blocks: 0=conv_in (C), 1=Res+ST (C), 2=Downsample (C)
        sb.add_normal(p + "input_blocks.0.0.weight", {C, 4, 3, 3}, rng, 0.1f);
        sb.add_filled(p + "input_blocks.0.0.bias", {C}, 0.0f);
        add_res(p + "input_blocks.1.0", C, C);
        add_st(p + "input_blocks.1.1", C, is_sdxl ? 2 : 1);
        sb.add_normal(p + "input_blocks.2.0.op.weight", {C, C, 3, 3}, rng, 0.05f);
        sb.add_filled(p + "input_blocks.2.0.op.bias", {C}, 0.0f);

        // middle_block: Res -> ST -> Res
        add_res(p + "middle_block.0", C, C);
        add_st(p + "middle_block.1", C, 1);
        add_res(p + "middle_block.2", C, C);

        // 3 output_blocks matching the 3 skips:
        // 0: pop skip[2] (C, half-res) -> cat 2C -> Res(2C->C) -> Upsample
        add_res(p + "output_blocks.0.0", 2 * C, C);
        sb.add_normal(p + "output_blocks.0.1.conv.weight", {C, C, 3, 3}, rng, 0.05f);
        sb.add_filled(p + "output_blocks.0.1.conv.bias", {C}, 0.0f);
        // 1: pop skip[1] (C, full-res) -> cat 2C -> Res(2C->C) -> ST
        add_res(p + "output_blocks.1.0", 2 * C, C);
        add_st(p + "output_blocks.1.1", C, 1);
        // 2: pop skip[0] (C, full-res) -> cat 2C -> Res(2C->C)
        add_res(p + "output_blocks.2.0", 2 * C, C);

        sb.add_filled(p + "out.0.weight", {C}, 1.0f);
        sb.add_filled(p + "out.0.bias", {C}, 0.0f);
        sb.add_normal(p + "out.2.weight", {4, C, 3, 3}, rng, 0.1f);
        sb.add_filled(p + "out.2.bias", {4}, 0.0f);
    };

    for (bool is_sdxl : {false, true}) {
        MiniSafetensorsBuilder sb;
        build_mini_unet(sb, is_sdxl);
        const auto tmp = std::filesystem::temp_directory_path() /
            (is_sdxl ? "haven_diff_test_unet_sdxl.safetensors" : "haven_diff_test_unet_sd15.safetensors");
        sb.write_to(tmp);

        std::string err;
        auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
        check(ar != nullptr, err.c_str());

        auto unet = haven_diff::UnetDenoiser::create_auto(*ar, *backend, err);
        check(unet != nullptr, err.c_str());
        check(unet->family() == (is_sdxl ? haven_diff::ModelFamily::Sdxl : haven_diff::ModelFamily::Sd15),
              "UNet family detection mismatch");

        haven_diff::TensorBuffer lat(haven_diff::DType::F32, {1, 4, 4, 4});
        rng.fill_normal_f32(lat.f32_data(), static_cast<size_t>(lat.shape().numel()));

        haven_diff::Conditioning cond;
        cond.context = haven_diff::TensorBuffer(haven_diff::DType::F32, {6, 16});
        rng.fill_normal_f32(cond.context.f32_data(), static_cast<size_t>(cond.context.shape().numel()));
        if (is_sdxl) {
            cond.pooled = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 16});
            rng.fill_normal_f32(cond.pooled.f32_data(), static_cast<size_t>(cond.pooled.shape().numel()));
        }

        haven_diff::TensorBuffer pred;
        check(unet->predict(lat, 500.0, cond, pred, err), err.c_str());
        check(pred.shape().dims == std::vector<int64_t>({1, 4, 4, 4}), "UNet prediction shape mismatch");
        for (int64_t i = 0; i < pred.shape().numel(); ++i) {
            check(std::isfinite(pred.f32_data()[i]), "UNet produced non-finite prediction");
        }

        unet.reset();
        ar.reset();
        std::filesystem::remove(tmp);
    }

    // Zero-dependency PNG writer verification
    haven_diff::ImageRgb8 img;
    img.width = 8;
    img.height = 6;
    img.pixels.resize(8 * 6 * 3);
    for (size_t i = 0; i < img.pixels.size(); ++i) img.pixels[i] = static_cast<uint8_t>((i * 17) & 0xFFu);

    const auto tmp_png = std::filesystem::temp_directory_path() / "haven_diff_test_out.png";
    std::string err;
    check(haven_diff::save_png(tmp_png.string(), img, err), err.c_str());
    std::ifstream pf(tmp_png, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    pf.close();
    check(bytes.size() > 64, "PNG file too small");
    const uint8_t sig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    check(std::memcmp(bytes.data(), sig, 8) == 0, "PNG signature mismatch");
    check(std::memcmp(bytes.data() + 12, "IHDR", 4) == 0, "PNG missing IHDR chunk");
    check(std::memcmp(bytes.data() + bytes.size() - 8, "IEND", 4) == 0, "PNG missing IEND chunk");
    std::filesystem::remove(tmp_png);
}

// ============================================================================
// 15. Fused F16 Winograd Parity + HAVENMEM v2 Binary Round-Trip
// ============================================================================
void test_f16_winograd_and_hmb_v2() {
    haven_diff::DeterministicRng rng(4242);
    haven_diff::ScratchArena arena(4u * 1024u * 1024u);

    // 15a. Fused F16 Winograd 3x3 exact parity vs F32 Winograd on dequantized weights
    {
        constexpr int ci = 20, co = 18, h = 9, w = 7;
        std::vector<float> in(ci * h * w), wf32(co * ci * 9), b(co);
        rng.fill_normal_f32(in.data(), in.size());
        rng.fill_normal_f32(wf32.data(), wf32.size());
        rng.fill_normal_f32(b.data(), b.size());
        for (float& v : in) v *= 0.25f;
        for (float& v : wf32) v *= 0.25f;

        std::vector<uint16_t> wf16(wf32.size());
        std::vector<float> wdec(wf32.size());
        for (size_t i = 0; i < wf32.size(); ++i) {
            wf16[i] = haven_diff::compute::f32_to_f16(wf32[i]);
            wdec[i] = haven_diff::compute::f16_to_f32(wf16[i]);
        }

        std::vector<float> out_fused(co * h * w), out_ref(co * h * w);
        haven_diff::compute::conv2d_3x3_winograd_f16w_f32(in.data(), wf16.data(), b.data(), out_fused.data(), ci, h, w, co, &arena);
        haven_diff::compute::conv2d_3x3_winograd_f32(in.data(), wdec.data(), b.data(), out_ref.data(), ci, h, w, co, &arena);
        for (size_t i = 0; i < out_fused.size(); ++i) {
            check(near(out_fused[i], out_ref[i], 1e-4f), "Fused F16 Winograd diverged from F32 Winograd");
        }
    }

    // 15b. HAVENMEM v2 binary vault round-trip & semantic cosine retrieval
    {
        haven_diff::HavenMemoryVault vault;
        vault.add_memory(haven_diff::HmbAnchor{
            0, "SDXL Lightning Recipe", "4 steps EulerTrailing cfg 1.5 portrait lighting", "SEMANTIC", 0.95f, 0.90f, 0, 0, {}
        });
        vault.add_memory(haven_diff::HmbAnchor{
            0, "Duo Portrait Layout", "disjoint sub-tile isolation prevents subject cloning", "CORE_IDENTITY", 1.0f, 1.0f, 0, 0, {}
        });

        const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_vault.hmb";
        std::string err;
        check(vault.save_to_file(tmp.string(), err), err.c_str());

        haven_diff::HavenMemoryVault loaded;
        check(loaded.load_from_file(tmp.string(), err), err.c_str());
        check(loaded.count() == 2 && loaded.embedding_dim() == 128, "HMB v2 reload count/dim mismatch");

        const auto hits = loaded.search_top_k("portrait sub-tile cloning", 2, 0.1f);
        check(!hits.empty() && hits[0].anchor->concept_name == "Duo Portrait Layout",
              "HMB v2 top-1 semantic retrieval mismatch");
        std::filesystem::remove(tmp);
    }
}

// ============================================================================
// 16. Live Non-Destructive LoRA Overlay Numerical Parity
// ============================================================================
void test_lora_overlay_parity() {
    haven_diff::DeterministicRng rng(6060);
    constexpr int M = 5, N = 16, K = 12, R = 4;

    MiniSafetensorsBuilder base_sb;
    base_sb.add_normal("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight", {N, K}, rng, 0.3f);

    MiniSafetensorsBuilder lora_sb;
    lora_sb.add_normal("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_down.weight", {R, K}, rng, 0.3f);
    lora_sb.add_normal("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_up.weight", {N, R}, rng, 0.3f);
    lora_sb.add_f32("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.alpha", {}, {8.0f}); // alpha/rank = 2.0

    const auto tmp_base = std::filesystem::temp_directory_path() / "haven_diff_test_lora_base.safetensors";
    const auto tmp_lora = std::filesystem::temp_directory_path() / "haven_diff_test_lora_delta.safetensors";
    base_sb.write_to(tmp_base);
    lora_sb.write_to(tmp_lora);

    std::string err;
    {
        auto base_ar = haven_diff::WeightArchive::open(tmp_base.string(), err);
        check(base_ar != nullptr, err.c_str());

        haven_diff::LoraStack stack;
        constexpr float strength = 0.75f;
        check(stack.add_lora(tmp_lora.string(), strength, *base_ar, err), err.c_str());
        check(stack.total_delta_count() == 1, "Expected 1 matched LoRA delta");

        auto cpu = haven_diff::create_cpu_backend();
        haven_diff::LoraOverlayBackend overlay(*cpu, stack);

        auto w_tv = base_ar->find_tensor("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight");
        check(w_tv.has_value(), "Missing base tensor");

        std::vector<float> X(M * K), Y_overlay(M * N);
        rng.fill_normal_f32(X.data(), X.size());
        check(overlay.linear(X.data(), *w_tv, nullptr, Y_overlay.data(), M), "LoraOverlayBackend::linear failed");

        // Analytical reference: W_merged = W + (strength * alpha / rank) * (Up @ Down)
        const auto& W = base_sb.recs[0].data;
        const auto& Down = lora_sb.recs[0].data;
        const auto& Up = lora_sb.recs[1].data;
        const float sc = strength * (8.0f / static_cast<float>(R));
        std::vector<float> W_merged = W;
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                float delta = 0.0f;
                for (int r = 0; r < R; ++r) delta += Up[n * R + r] * Down[r * K + k];
                W_merged[n * K + k] += sc * delta;
            }
        }
        std::vector<float> Y_ref(M * N);
        haven_diff::compute::matmul_f32(X.data(), W_merged.data(), Y_ref.data(), M, N, K, true);
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            check(near(Y_overlay[i], Y_ref[i], 1e-4f), "LoraOverlayBackend output diverged from analytical merged matmul");
        }
    }

    std::filesystem::remove(tmp_base);
    std::filesystem::remove(tmp_lora);
}

// ============================================================================
// 17. AutoCap Resolution Planner, EulerTrailing & RegionalPredictor Isolation
// ============================================================================
void test_autocap_and_regional_predictor() {
    // AutoCap: 1408x2432 SD1.5 must cap down into SD1.5 native budget (~512x768) preserving portrait ratio
    const auto plan_sd15 = haven_diff::plan_native_resolution(haven_diff::ModelFamily::Sd15, 1408, 2432);
    check(plan_sd15.was_capped && plan_sd15.height <= 768 && plan_sd15.width < plan_sd15.height,
          "SD1.5 AutoCap portrait bounds failed");
    const auto plan_sdxl = haven_diff::plan_native_resolution(haven_diff::ModelFamily::Sdxl, 1024, 1024);
    check(!plan_sdxl.was_capped && plan_sdxl.width == 1024 && plan_sdxl.height == 1024,
          "SDXL 1024x1024 should pass uncapped");

    // EulerTrailing 4-step schedule check: [999, 749, 499, 249] -> 0
    haven_diff::NoiseScheduler trailing(haven_diff::SamplerKind::EulerTrailing, 4);
    check(near(static_cast<float>(trailing.schedule()[0].timestep), 999.0f, 1.0f) &&
          near(static_cast<float>(trailing.schedule()[3].timestep), 249.0f, 1.0f) &&
          near(static_cast<float>(trailing.schedule()[3].sigma_next), 0.0f, 1e-6f),
          "EulerTrailing 4-step schedule mismatch");

    // RegionalPredictor disjoint left/right isolation check:
    // Left region predicts target x0=0.2, right region predicts target x0=0.8, 0 polish steps ->
    // left pixel MUST converge to ~0.2 and right pixel MUST converge to ~0.8 with zero bleed!
    struct RegionAwareEncoder final : public haven_diff::ITextEncoder {
        bool encode(const std::string& p, haven_diff::Conditioning& out, std::string&) override {
            out.context = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 1});
            out.context.f32_data()[0] = (p == "left") ? 0.2f : ((p == "right") ? 0.8f : 0.5f);
            return true;
        }
    };
    struct RegionTargetDenoiser final : public haven_diff::IDenoiser {
        haven_diff::ModelFamily family() const noexcept override { return haven_diff::ModelFamily::Sd15; }
        int latent_channels() const noexcept override { return 4; }
        int spatial_compression() const noexcept override { return 8; }
        bool predict(const haven_diff::TensorBuffer& lat, double ts, const haven_diff::Conditioning& cond,
                     haven_diff::TensorBuffer& out, std::string&) override {
            // Reconstruct sigma from timestep via NoiseScheduler helper: for LCM/Euler, exact eps = (x_in/c_in - target)/sigma
            // Simpler: use FlowVelocity where x_in = x_t and v = (x_t - target) / t!
            const float t = std::max(static_cast<float>(ts / 1000.0), 1e-4f);
            const float target = cond.context.f32_data()[0];
            out = haven_diff::TensorBuffer(haven_diff::DType::F32, lat.shape().dims);
            const float* in = lat.f32_data();
            float* dst = out.f32_data();
            for (int64_t i = 0; i < lat.shape().numel(); ++i) dst[i] = (in[i] - target) / t;
            return true;
        }
        haven_diff::PredictionType prediction_type() const noexcept override { return haven_diff::PredictionType::FlowVelocity; }
    };

    RegionAwareEncoder enc;
    RegionTargetDenoiser den;
    IdentityVae vae;
    haven_diff::RegionalPredictor rp(enc, den, vae);

    haven_diff::RegionalGenerationRequest rreq;
    rreq.base.prompt = "global";
    rreq.base.width = 128;  // 16x16 latent
    rreq.base.height = 64;  // 8x16 latent
    rreq.base.steps = 4;
    rreq.base.cfg_scale = 1.0f;
    rreq.base.sampler = haven_diff::SamplerKind::RectifiedFlow;
    rreq.polish_steps = 0;
    rreq.feather_latent = 0;
    rreq.regions = {
        haven_diff::RegionSpec{"left",  0.0f, 0.0f, 0.5f, 1.0f, 1.0f},
        haven_diff::RegionSpec{"right", 0.5f, 0.0f, 1.0f, 1.0f, 1.0f},
    };

    haven_diff::ImageRgb8 img;
    std::string err;
    check(rp.generate(rreq, img, err), err.c_str());
    check(img.valid() && img.width == 16 && img.height == 8, "RegionalPredictor dimensions wrong");
    // Left half pixel (0,0): ~0.2*255=51; right half pixel (15,0): ~0.8*255=204
    const uint8_t px_left = img.pixels[0];
    const uint8_t px_right = img.pixels[15 * 3];
    check(px_left >= 48 && px_left <= 54, "RegionalPredictor left sub-tile bleed detected");
    check(px_right >= 200 && px_right <= 208, "RegionalPredictor right sub-tile bleed detected");
}

// ============================================================================
// 18. Base64, Clean-Room PNG Codec (DEFLATE + Filters), Mitchell, DeHalo & ESRGAN
// ============================================================================
void test_image_io_mitchell_dehalo_and_esrgan() {
    // 18a. Base64 round-trip across padding cases
    for (size_t len : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(17), size_t(256)}) {
        std::vector<uint8_t> raw(len);
        for (size_t i = 0; i < len; ++i) raw[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        const std::string b64 = haven_diff::base64_encode(raw.data(), raw.size());
        std::vector<uint8_t> dec;
        check(haven_diff::base64_decode(b64, dec), "Base64 decode failed");
        check(dec == raw, "Base64 round-trip byte mismatch");
    }

    // 18b. PNG memory encode + decode exact pixel-for-pixel round-trip
    haven_diff::ImageRgb8 src;
    src.width = 19;
    src.height = 13;
    src.pixels.resize(static_cast<size_t>(src.width) * src.height * 3u);
    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * src.width + x) * 3u;
            src.pixels[idx + 0] = static_cast<uint8_t>((x * 13 + y * 5) & 0xFF);
            src.pixels[idx + 1] = static_cast<uint8_t>((x * 7 + y * 19 + 40) & 0xFF);
            src.pixels[idx + 2] = static_cast<uint8_t>((x * 23 ^ (y * 11)) & 0xFF);
        }
    }
    std::vector<uint8_t> png_bytes;
    std::string err;
    check(haven_diff::encode_png_memory(src, png_bytes, err), err.c_str());

    haven_diff::ImageRgb8 decoded;
    check(haven_diff::decode_png_memory(png_bytes.data(), png_bytes.size(), decoded, err), err.c_str());
    check(decoded.width == src.width && decoded.height == src.height && decoded.pixels == src.pixels,
          "PNG encode/decode pixel round-trip mismatch");

    // 18c. PNG decoder on fixed-Huffman compressed zlib stream (btype=1) + Sub/Paeth filters:
    // Hand-craft a valid 2x2 RGB PNG where row 0 uses Filter 1 (Sub) and row 1 uses Filter 4 (Paeth)
    // Raw scanlines (14 bytes):
    //   Row 0 (Sub):  [1,  10, 20, 30,   5, 5, 5]  -> px(0,0)=(10,20,30), px(1,0)=(15,25,35)
    //   Row 1 (Paeth):[4,  10, 10, 10,   0, 0, 0]  -> px(0,1)=(20,30,40), px(1,1)=(25,35,45)
    {
        auto pack_fixed_deflate = [](const std::vector<uint8_t>& raw) {
            std::vector<uint8_t> out;
            out.push_back(0x78u);
            out.push_back(0x01u);
            uint32_t bitbuf = 0;
            int bitcnt = 0;
            auto put_bits = [&](uint32_t val, int n) {
                bitbuf |= (val << bitcnt);
                bitcnt += n;
                while (bitcnt >= 8) {
                    out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                    bitbuf >>= 8;
                    bitcnt -= 8;
                }
            };
            auto put_huff = [&](uint32_t code, int nbits) {
                // Reverse MSB-first Huffman code into LSB-first bitstream
                uint32_t rev = 0;
                for (int i = 0; i < nbits; ++i) rev = (rev << 1) | ((code >> i) & 1u);
                put_bits(rev, nbits);
            };
            put_bits(1u, 1); // BFINAL=1
            put_bits(1u, 2); // BTYPE=1 (Fixed Huffman)
            for (uint8_t b : raw) {
                if (b <= 143) put_huff(0x30u + b, 8);
                else put_huff(0x190u + (b - 144u), 9);
            }
            put_huff(0u, 7); // End-of-block symbol 256 -> 7-bit code 0000000
            if (bitcnt > 0) out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            uint32_t s1 = 1u, s2 = 0u;
            for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
            const uint32_t adler = (s2 << 16) | s1;
            out.push_back(static_cast<uint8_t>((adler >> 24) & 0xFFu));
            out.push_back(static_cast<uint8_t>((adler >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((adler >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(adler & 0xFFu));
            return out;
        };
        const std::vector<uint8_t> raw_scan = {
            1, 10, 20, 30,  5,  5,  5,
            4, 10, 10, 10,  5,  5,  5
        };
        const auto zbuf = pack_fixed_deflate(raw_scan);
        auto push_be = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
            v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
            v.push_back(static_cast<uint8_t>(x & 0xFFu));
        };
        auto add_chunk = [&](std::vector<uint8_t>& dst, const char t[4], const uint8_t* p, size_t n) {
            push_be(dst, static_cast<uint32_t>(n));
            dst.insert(dst.end(), reinterpret_cast<const uint8_t*>(t), reinterpret_cast<const uint8_t*>(t) + 4);
            if (n) dst.insert(dst.end(), p, p + n);
            push_be(dst, 0u); // Decoder checks chunk structure & zlib stream
        };
        std::vector<uint8_t> cpng = {0x89u,0x50u,0x4Eu,0x47u,0x0Du,0x0Au,0x1Au,0x0Au};
        std::vector<uint8_t> ihdr = {0,0,0,2, 0,0,0,2, 8,2,0,0,0};
        add_chunk(cpng, "IHDR", ihdr.data(), ihdr.size());
        add_chunk(cpng, "IDAT", zbuf.data(), zbuf.size());
        add_chunk(cpng, "IEND", nullptr, 0);

        haven_diff::ImageRgb8 cdec;
        check(haven_diff::decode_png_memory(cpng.data(), cpng.size(), cdec, err), err.c_str());
        const std::vector<uint8_t> expected = {10,20,30, 15,25,35, 20,30,40, 25,35,45};
        check(cdec.width == 2 && cdec.height == 2 && cdec.pixels == expected,
              "Fixed-Huffman + Sub/Paeth PNG decode mismatch");
    }

    // 18d. Mitchell-Netravali resize & Anti-Overshoot De-Halo
    haven_diff::ImageRgb8 solid;
    solid.width = 16; solid.height = 16;
    solid.pixels.assign(16 * 16 * 3, 120u);
    const auto solid_up = haven_diff::resize_mitchell_rgb8(solid, 32, 32);
    check(solid_up.valid() && solid_up.width == 32 && solid_up.height == 32, "Mitchell upscale size mismatch");
    for (uint8_t p : solid_up.pixels) check(p == 120u, "Mitchell altered constant image");

    haven_diff::ImageRgb8 step_img;
    step_img.width = 16; step_img.height = 16;
    step_img.pixels.resize(16 * 16 * 3);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            const uint8_t v = (x < 8) ? 40u : 200u;
            const size_t i = (static_cast<size_t>(y) * 16 + x) * 3u;
            step_img.pixels[i] = step_img.pixels[i + 1] = step_img.pixels[i + 2] = v;
        }
    }
    haven_diff::apply_dehalo_rgb8(step_img, 0.30f, 5.0f);
    for (uint8_t p : step_img.pixels) {
        check(p >= 35u && p <= 205u, "De-halo overshoot clamp violated");
    }

    // 18e. Synthetic mini RRDBNet ESRGAN 2x tiled upscaler
    {
        haven_diff::DeterministicRng rng(1818);
        constexpr int NF = 8, NG = 4;
        MiniSafetensorsBuilder sb;
        sb.add_normal("conv_first.weight", {NF, 3, 3, 3}, rng, 0.1f);
        sb.add_filled("conv_first.bias", {NF}, 0.0f);
        for (int rdb = 1; rdb <= 3; ++rdb) {
            const std::string rp = "body.0.rdb" + std::to_string(rdb);
            for (int c = 1; c <= 4; ++c) {
                sb.add_normal(rp + ".conv" + std::to_string(c) + ".weight", {NG, NF + (c - 1) * NG, 3, 3}, rng, 0.05f);
                sb.add_filled(rp + ".conv" + std::to_string(c) + ".bias", {NG}, 0.0f);
            }
            sb.add_normal(rp + ".conv5.weight", {NF, NF + 4 * NG, 3, 3}, rng, 0.05f);
            sb.add_filled(rp + ".conv5.bias", {NF}, 0.0f);
        }
        sb.add_normal("conv_body.weight", {NF, NF, 3, 3}, rng, 0.05f);
        sb.add_filled("conv_body.bias", {NF}, 0.0f);
        sb.add_normal("conv_up1.weight", {NF, NF, 3, 3}, rng, 0.05f);
        sb.add_filled("conv_up1.bias", {NF}, 0.0f);
        sb.add_normal("conv_hr.weight", {NF, NF, 3, 3}, rng, 0.05f);
        sb.add_filled("conv_hr.bias", {NF}, 0.0f);
        sb.add_normal("conv_last.weight", {3, NF, 3, 3}, rng, 0.1f);
        sb.add_filled("conv_last.bias", {3}, 0.5f);

        const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_esrgan.safetensors";
        sb.write_to(tmp);
        {
            auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
            check(ar != nullptr, err.c_str());
            auto be = haven_diff::create_cpu_backend();
            auto up = haven_diff::EsrganUpscaler::create_auto(*ar, *be, err);
            check(up != nullptr && up->scale() == 2, "ESRGAN 2x create_auto failed");

            haven_diff::ImageRgb8 in20 = haven_diff::resize_mitchell_rgb8(src, 20, 20);
            haven_diff::ImageRgb8 out40;
            check(up->upscale(in20, out40, err, 16, 4, true), err.c_str());
            check(out40.valid() && out40.width == 40 && out40.height == 40, "ESRGAN tiled 2x output size mismatch");
        }
        std::filesystem::remove(tmp);
    }
}

// ============================================================================
// 19. AutoencoderKL VAE Encoder + img2img Partial Denoise + Inpainting Mask Lock
// ============================================================================
void test_vae_encoder_img2img_and_inpaint() {
    haven_diff::DeterministicRng rng(1919);
    auto backend = haven_diff::create_cpu_backend();
    std::string err;

    // 19a. Synthetic mini AutoencoderKlEncoder (16x16 RGB8 -> [1, 4, 8, 8] latent)
    {
        constexpr int C_low = 16, C_mid = 32;
        MiniSafetensorsBuilder sb;
        auto add_res = [&](const std::string& p, int ci, int co) {
            sb.add_filled(p + ".norm1.weight", {ci}, 1.0f);
            sb.add_filled(p + ".norm1.bias", {ci}, 0.0f);
            sb.add_normal(p + ".conv1.weight", {co, ci, 3, 3}, rng, 0.05f);
            sb.add_filled(p + ".conv1.bias", {co}, 0.0f);
            sb.add_filled(p + ".norm2.weight", {co}, 1.0f);
            sb.add_filled(p + ".norm2.bias", {co}, 0.0f);
            sb.add_normal(p + ".conv2.weight", {co, co, 3, 3}, rng, 0.05f);
            sb.add_filled(p + ".conv2.bias", {co}, 0.0f);
            if (ci != co) {
                sb.add_normal(p + ".nin_shortcut.weight", {co, ci, 1, 1}, rng, 0.1f);
                sb.add_filled(p + ".nin_shortcut.bias", {co}, 0.0f);
            }
        };
        sb.add_normal("encoder.conv_in.weight", {C_low, 3, 3, 3}, rng, 0.1f);
        sb.add_filled("encoder.conv_in.bias", {C_low}, 0.0f);
        add_res("encoder.down.0.block.0", C_low, C_low);
        sb.add_normal("encoder.down.0.downsample.conv.weight", {C_low, C_low, 3, 3}, rng, 0.05f);
        sb.add_filled("encoder.down.0.downsample.conv.bias", {C_low}, 0.0f);
        add_res("encoder.down.1.block.0", C_low, C_mid);
        add_res("encoder.mid.block_1", C_mid, C_mid);
        sb.add_filled("encoder.mid.attn_1.norm.weight", {C_mid}, 1.0f);
        sb.add_filled("encoder.mid.attn_1.norm.bias", {C_mid}, 0.0f);
        sb.add_normal("encoder.mid.attn_1.q.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("encoder.mid.attn_1.q.bias", {C_mid}, 0.0f);
        sb.add_normal("encoder.mid.attn_1.k.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("encoder.mid.attn_1.k.bias", {C_mid}, 0.0f);
        sb.add_normal("encoder.mid.attn_1.v.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("encoder.mid.attn_1.v.bias", {C_mid}, 0.0f);
        sb.add_normal("encoder.mid.attn_1.proj_out.weight", {C_mid, C_mid, 1, 1}, rng, 0.05f);
        sb.add_filled("encoder.mid.attn_1.proj_out.bias", {C_mid}, 0.0f);
        add_res("encoder.mid.block_2", C_mid, C_mid);
        sb.add_filled("encoder.norm_out.weight", {C_mid}, 1.0f);
        sb.add_filled("encoder.norm_out.bias", {C_mid}, 0.0f);
        sb.add_normal("encoder.conv_out.weight", {8, C_mid, 3, 3}, rng, 0.1f);
        sb.add_filled("encoder.conv_out.bias", {8}, 0.0f);
        sb.add_normal("quant_conv.weight", {8, 8, 1, 1}, rng, 0.1f);
        sb.add_filled("quant_conv.bias", {8}, 0.0f);

        const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_vae_enc.safetensors";
        sb.write_to(tmp);
        {
            auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
            check(ar != nullptr, err.c_str());
            auto enc = haven_diff::AutoencoderKlEncoder::create_auto(*ar, *backend, err, 0.18215f);
            check(enc != nullptr, err.c_str());

            haven_diff::ImageRgb8 img;
            img.width = 16; img.height = 16;
            img.pixels.assign(16 * 16 * 3, 180u);
            haven_diff::TensorBuffer lat;
            check(enc->encode(img, lat, err), err.c_str());
            check(lat.shape().dims == std::vector<int64_t>({1, 4, 8, 8}), "AutoencoderKlEncoder latent shape mismatch");
            for (int64_t i = 0; i < lat.shape().numel(); ++i) {
                check(std::isfinite(lat.f32_data()[i]), "AutoencoderKlEncoder produced non-finite value");
            }
        }
        std::filesystem::remove(tmp);
    }

    // 19b. DiffusionSession img2img partial steps & inpainting mask anchor lock
    struct ConstEncoder final : public haven_diff::ITextEncoder {
        bool encode(const std::string&, haven_diff::Conditioning& out, std::string&) override {
            out.context = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 1});
            out.context.f32_data()[0] = 0.8f;
            return true;
        }
    };
    struct FlowTargetDenoiser final : public haven_diff::IDenoiser {
        haven_diff::ModelFamily family() const noexcept override { return haven_diff::ModelFamily::Sd15; }
        int latent_channels() const noexcept override { return 4; }
        int spatial_compression() const noexcept override { return 8; }
        haven_diff::PredictionType prediction_type() const noexcept override { return haven_diff::PredictionType::FlowVelocity; }
        bool predict(const haven_diff::TensorBuffer& lat, double ts, const haven_diff::Conditioning& cond,
                     haven_diff::TensorBuffer& out, std::string&) override {
            const float t = std::max(static_cast<float>(ts / 1000.0), 1e-4f);
            const float target = cond.context.f32_data()[0];
            out = haven_diff::TensorBuffer(haven_diff::DType::F32, lat.shape().dims);
            for (int64_t i = 0; i < lat.shape().numel(); ++i) {
                out.f32_data()[i] = (lat.f32_data()[i] - target) / t;
            }
            return true;
        }
    };
    struct ConstLatentEncoder final : public haven_diff::IVaeEncoder {
        bool encode(const haven_diff::ImageRgb8& img, haven_diff::TensorBuffer& out_latent, std::string&) override {
            out_latent = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 4, img.height / 8, img.width / 8});
            std::fill_n(out_latent.f32_data(), static_cast<size_t>(out_latent.shape().numel()), 0.2f);
            return true;
        }
    };

    haven_diff::DiffusionSession sess(
        std::make_unique<ConstEncoder>(),
        std::make_unique<FlowTargetDenoiser>(),
        std::make_unique<IdentityVae>(),
        std::make_unique<ConstLatentEncoder>());

    haven_diff::GenerationRequest req;
    req.prompt = "bright right half";
    req.width = 64;   // 8x8 latent
    req.height = 64;
    req.steps = 8;
    req.cfg_scale = 1.0f;
    req.strength = 0.5f; // Should execute exactly 4 effective denoising steps
    req.sampler = haven_diff::SamplerKind::RectifiedFlow;
    req.init_image.width = 64;
    req.init_image.height = 64;
    req.init_image.pixels.assign(64 * 64 * 3, 51u);

    // Mask: left half 0 (preserve orig 0.2 -> ~51), right half 255 (inpaint target 0.8 -> ~204)
    req.mask_image.width = 8;
    req.mask_image.height = 8;
    req.mask_image.pixels.resize(8 * 8 * 3);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const uint8_t m = (x < 4) ? 0u : 255u;
            const size_t i = (static_cast<size_t>(y) * 8 + x) * 3u;
            req.mask_image.pixels[i] = req.mask_image.pixels[i + 1] = req.mask_image.pixels[i + 2] = m;
        }
    }

    int observed_total_steps = 0;
    req.on_progress = [&](const haven_diff::GenerationProgress& p) {
        observed_total_steps = p.total_steps;
        return true;
    };

    haven_diff::ImageRgb8 out_img;
    check(sess.generate(req, out_img, err), err.c_str());
    check(observed_total_steps == 4, "img2img strength=0.5 should run 4 of 8 steps");
    check(out_img.valid() && out_img.width == 8 && out_img.height == 8, "Inpaint output dimensions mismatch");
    const uint8_t unmasked_px = out_img.pixels[0];       // x=0 -> preserved 0.2 * 255 = 51
    const uint8_t masked_px = out_img.pixels[7 * 3];     // x=7 -> inpainted 0.8 * 255 = 204
    check(unmasked_px >= 48 && unmasked_px <= 54, "Unmasked region drifted during inpainting");
    check(masked_px >= 200 && masked_px <= 208, "Masked region failed to converge during inpainting");
}

// ============================================================================
// 20. DiffusionForge Sovereign HavenBundle (CleanRoomTokenizer + Text + HavenDiT + CleanRoomVAE)
// ============================================================================
void test_diffusion_forge_haven_bundle() {
    haven_diff::DeterministicRng rng(2020);
    auto backend = haven_diff::create_cpu_backend();

    constexpr int V = 64, MaxTok = 8, TD = 16;
    constexpr int C = 4, P = 2, PatchDim = C * P * P;
    constexpr int D = 16, H = 2, HD = D / H, FFN = 32;
    constexpr int BaseCh = 4; // 4x downsample mults [1, 2, 4] -> mid_ch = 16

    MiniSafetensorsBuilder sb;
    sb.add_meta("modelspec.architecture", "haven_bundle");
    sb.add_meta("haven_bundle.tokenizer_json",
                "{\"vocab\":{\"<pad>\":0,\"<unk>\":1,\"<bos>\":2,\"<eos>\":3,\"red\":4,\"dragon\":5,\"@@a\":6}}");
    sb.add_meta("haven_vae.scaling_factor", "0.5");
    sb.add_meta("haven_text.config_json", "{\"vocab_size\":64,\"hidden_dim\":16,\"depth\":1,\"num_heads\":2,\"max_tokens\":8}");
    sb.add_meta("haven_dit.config_json", "{\"latent_channels\":4,\"patch_size\":2,\"hidden_dim\":16,\"depth\":1,\"num_heads\":2,\"swiglu_hidden_dim\":32,\"text_dim\":16,\"max_text_tokens\":8}");

    // Text Encoder (text_encoder.*)
    sb.add_normal("text_encoder.token_emb.weight", {V, TD}, rng, 0.1f);
    sb.add_normal("text_encoder.pos_emb", {1, MaxTok, TD}, rng, 0.02f);
    sb.add_filled("text_encoder.encoder.layers.0.norm1.weight", {TD}, 1.0f);
    sb.add_filled("text_encoder.encoder.layers.0.norm1.bias", {TD}, 0.0f);
    sb.add_normal("text_encoder.encoder.layers.0.self_attn.in_proj_weight", {3 * TD, TD}, rng, 0.1f);
    sb.add_filled("text_encoder.encoder.layers.0.self_attn.in_proj_bias", {3 * TD}, 0.0f);
    sb.add_normal("text_encoder.encoder.layers.0.self_attn.out_proj.weight", {TD, TD}, rng, 0.1f);
    sb.add_filled("text_encoder.encoder.layers.0.self_attn.out_proj.bias", {TD}, 0.0f);
    sb.add_filled("text_encoder.encoder.layers.0.norm2.weight", {TD}, 1.0f);
    sb.add_filled("text_encoder.encoder.layers.0.norm2.bias", {TD}, 0.0f);
    sb.add_normal("text_encoder.encoder.layers.0.linear1.weight", {TD * 4, TD}, rng, 0.1f);
    sb.add_filled("text_encoder.encoder.layers.0.linear1.bias", {TD * 4}, 0.0f);
    sb.add_normal("text_encoder.encoder.layers.0.linear2.weight", {TD, TD * 4}, rng, 0.1f);
    sb.add_filled("text_encoder.encoder.layers.0.linear2.bias", {TD}, 0.0f);
    sb.add_filled("text_encoder.final_norm.weight", {TD}, 1.0f);
    sb.add_filled("text_encoder.final_norm.bias", {TD}, 0.0f);

    // HavenDiT (dit.*)
    sb.add_normal("dit.patch_embed.weight", {D, PatchDim}, rng, 0.1f);
    sb.add_filled("dit.patch_embed.bias", {D}, 0.0f);
    sb.add_normal("dit.t_embedder.mlp.0.weight", {D, 256}, rng, 0.05f);
    sb.add_filled("dit.t_embedder.mlp.0.bias", {D}, 0.0f);
    sb.add_normal("dit.t_embedder.mlp.2.weight", {D, D}, rng, 0.05f);
    sb.add_filled("dit.t_embedder.mlp.2.bias", {D}, 0.0f);
    sb.add_normal("dit.text_proj.weight", {D, TD}, rng, 0.1f);
    sb.add_filled("dit.text_proj.bias", {D}, 0.0f);

    const std::string bp = "dit.blocks.0.";
    sb.add_normal(bp + "adaLN_modulation.1.weight", {6 * D, D}, rng, 0.05f);
    sb.add_filled(bp + "adaLN_modulation.1.bias", {6 * D}, 0.0f);
    sb.add_normal(bp + "self_attn.q_proj.weight", {D, D}, rng, 0.1f);
    sb.add_normal(bp + "self_attn.k_proj.weight", {D, D}, rng, 0.1f);
    sb.add_normal(bp + "self_attn.v_proj.weight", {D, D}, rng, 0.1f);
    sb.add_normal(bp + "self_attn.o_proj.weight", {D, D}, rng, 0.1f);
    sb.add_filled(bp + "self_attn.q_norm.weight", {HD}, 1.0f);
    sb.add_filled(bp + "self_attn.k_norm.weight", {HD}, 1.0f);
    sb.add_normal(bp + "cross_attn.q_proj.weight", {D, D}, rng, 0.1f);
    sb.add_normal(bp + "cross_attn.k_proj.weight", {D, D}, rng, 0.1f);
    sb.add_normal(bp + "cross_attn.v_proj.weight", {D, D}, rng, 0.1f);
    sb.add_normal(bp + "cross_attn.o_proj.weight", {D, D}, rng, 0.1f);
    sb.add_filled(bp + "cross_attn.q_norm.weight", {HD}, 1.0f);
    sb.add_filled(bp + "cross_attn.k_norm.weight", {HD}, 1.0f);
    sb.add_normal(bp + "ffn.w_gate.weight", {FFN, D}, rng, 0.1f);
    sb.add_normal(bp + "ffn.w_up.weight", {FFN, D}, rng, 0.1f);
    sb.add_normal(bp + "ffn.w_down.weight", {D, FFN}, rng, 0.1f);

    sb.add_normal("dit.final_layer.adaLN_modulation.1.weight", {2 * D, D}, rng, 0.05f);
    sb.add_filled("dit.final_layer.adaLN_modulation.1.bias", {2 * D}, 0.0f);
    sb.add_normal("dit.final_layer.linear.weight", {PatchDim, D}, rng, 0.1f);
    sb.add_filled("dit.final_layer.linear.bias", {PatchDim}, 0.0f);

    // CleanRoomVAE (vae.*, 4x downsample, mults [1,2,4] -> base=4, mid=16)
    auto add_cr_res = [&](const std::string& p, int ci, int co) {
        sb.add_filled(p + ".norm1.weight", {ci}, 1.0f);
        sb.add_filled(p + ".norm1.bias", {ci}, 0.0f);
        sb.add_normal(p + ".conv1.weight", {co, ci, 3, 3}, rng, 0.05f);
        sb.add_filled(p + ".conv1.bias", {co}, 0.0f);
        sb.add_filled(p + ".norm2.weight", {co}, 1.0f);
        sb.add_filled(p + ".norm2.bias", {co}, 0.0f);
        sb.add_normal(p + ".conv2.weight", {co, co, 3, 3}, rng, 0.05f);
        sb.add_filled(p + ".conv2.bias", {co}, 0.0f);
        if (ci != co) {
            sb.add_normal(p + ".skip.weight", {co, ci, 1, 1}, rng, 0.1f);
            sb.add_filled(p + ".skip.bias", {co}, 0.0f);
        }
    };
    auto add_cr_mid = [&](const std::string& p, int ch) {
        sb.add_filled(p + ".norm.weight", {ch}, 1.0f);
        sb.add_filled(p + ".norm.bias", {ch}, 0.0f);
        sb.add_normal(p + ".qkv.weight", {ch * 3, ch, 1, 1}, rng, 0.05f);
        sb.add_filled(p + ".qkv.bias", {ch * 3}, 0.0f);
        sb.add_normal(p + ".proj.weight", {ch, ch, 1, 1}, rng, 0.05f);
        sb.add_filled(p + ".proj.bias", {ch}, 0.0f);
    };
    // Encoder (4x: mults 1, 2, 4)
    sb.add_normal("vae.encoder.0.weight", {BaseCh, 3, 3, 3}, rng, 0.1f);
    sb.add_filled("vae.encoder.0.bias", {BaseCh}, 0.0f);
    int eidx = 1, ech = BaseCh;
    for (int s = 0; s < 3; ++s) {
        const int mult = (s == 0 ? 1 : (s == 1 ? 2 : 4));
        const int och = BaseCh * mult;
        add_cr_res("vae.encoder." + std::to_string(eidx++), ech, och);
        ech = och;
        add_cr_res("vae.encoder." + std::to_string(eidx++), ech, ech);
        if (s < 2) {
            sb.add_normal("vae.encoder." + std::to_string(eidx) + ".weight", {ech, ech, 3, 3}, rng, 0.05f);
            sb.add_filled("vae.encoder." + std::to_string(eidx) + ".bias", {ech}, 0.0f);
            ++eidx;
        }
    }
    add_cr_res("vae.encoder." + std::to_string(eidx++), ech, ech);
    add_cr_mid("vae.encoder." + std::to_string(eidx++), ech);
    add_cr_res("vae.encoder." + std::to_string(eidx++), ech, ech);
    sb.add_filled("vae.encoder." + std::to_string(eidx) + ".weight", {ech}, 1.0f);
    sb.add_filled("vae.encoder." + std::to_string(eidx) + ".bias", {ech}, 0.0f);
    sb.add_normal("vae.quant_conv.weight", {C * 2, ech, 1, 1}, rng, 0.1f);
    sb.add_filled("vae.quant_conv.bias", {C * 2}, 0.0f);

    // Decoder (4x: rev_mults 4, 2, 1)
    int dch = BaseCh * 4;
    sb.add_normal("vae.post_quant_conv.weight", {dch, C, 1, 1}, rng, 0.1f);
    sb.add_filled("vae.post_quant_conv.bias", {dch}, 0.0f);
    int didx = 0;
    add_cr_res("vae.decoder." + std::to_string(didx++), dch, dch);
    add_cr_mid("vae.decoder." + std::to_string(didx++), dch);
    add_cr_res("vae.decoder." + std::to_string(didx++), dch, dch);
    for (int s = 0; s < 3; ++s) {
        const int mult = (s == 0 ? 4 : (s == 1 ? 2 : 1));
        const int och = BaseCh * mult;
        add_cr_res("vae.decoder." + std::to_string(didx++), dch, och);
        dch = och;
        add_cr_res("vae.decoder." + std::to_string(didx++), dch, dch);
        if (s < 2) {
            ++didx; // Upsample
            sb.add_normal("vae.decoder." + std::to_string(didx) + ".weight", {dch, dch, 3, 3}, rng, 0.05f);
            sb.add_filled("vae.decoder." + std::to_string(didx) + ".bias", {dch}, 0.0f);
            ++didx;
        }
    }
    sb.add_filled("vae.decoder." + std::to_string(didx) + ".weight", {dch}, 1.0f);
    sb.add_filled("vae.decoder." + std::to_string(didx) + ".bias", {dch}, 0.0f);
    didx += 2;
    sb.add_normal("vae.decoder." + std::to_string(didx) + ".weight", {3, dch, 3, 3}, rng, 0.1f);
    sb.add_filled("vae.decoder." + std::to_string(didx) + ".bias", {3}, 0.0f);

    const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_forge_bundle.safetensors";
    sb.write_to(tmp);
    {
        std::string err;
        auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
        check(ar != nullptr, err.c_str());
        check(haven_diff::detect_model_family(*ar) == haven_diff::ModelFamily::DiffusionForgeDiT,
              "Failed detecting HavenBundle as DiffusionForgeDiT");

        auto te = haven_diff::CleanRoomTextEncoder::create_auto(*ar, *backend, nullptr, err);
        auto dit = haven_diff::HavenDitDenoiser::create_auto(*ar, *backend, err);
        auto vdec = haven_diff::CleanRoomVaeDecoder::create_auto(*ar, *backend, err);
        auto venc = haven_diff::CleanRoomVaeEncoder::create_auto(*ar, *backend, err);
        check(te && dit && vdec && venc, "Failed creating DiffusionForge HavenBundle stages");

        haven_diff::DiffusionSession sess(std::move(te), std::move(dit), std::move(vdec), std::move(venc));
        haven_diff::GenerationRequest req;
        req.prompt = "red dragon";
        req.width = 16; // 4x4 latent -> 2x2 patches
        req.height = 16;
        req.steps = 3;
        req.cfg_scale = 2.0f;
        req.sampler = haven_diff::SamplerKind::RectifiedFlow;

        haven_diff::ImageRgb8 out_txt;
        check(sess.generate(req, out_txt, err), err.c_str());
        check(out_txt.valid() && out_txt.width == 16 && out_txt.height == 16, "HavenBundle txt2img size mismatch");

        // Also test img2img with CleanRoomVaeEncoder + RectifiedFlowHeun
        req.init_image = out_txt;
        req.strength = 0.5f;
        req.sampler = haven_diff::SamplerKind::RectifiedFlowHeun;
        haven_diff::ImageRgb8 out_i2i;
        check(sess.generate(req, out_i2i, err), err.c_str());
        check(out_i2i.valid() && out_i2i.width == 16 && out_i2i.height == 16, "HavenBundle img2img Heun size mismatch");
    }
    std::filesystem::remove(tmp);
}

// ============================================================================
// 21. T5 SentencePiece Protobuf/Viterbi Tokenizer & T5EncoderModel (RelBias + GeGLU)
// ============================================================================
void test_t5_sentencepiece_and_encoder() {
    auto encode_varint = [](std::vector<uint8_t>& dst, uint64_t v) {
        while (v >= 0x80u) { dst.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u)); v >>= 7; }
        dst.push_back(static_cast<uint8_t>(v));
    };
    auto add_sp_msg = [&](std::vector<uint8_t>& buf, const std::string& piece, float score) {
        std::vector<uint8_t> msg;
        msg.push_back((1u << 3) | 2u);
        encode_varint(msg, piece.size());
        msg.insert(msg.end(), piece.begin(), piece.end());
        msg.push_back((2u << 3) | 5u);
        uint8_t fb[4];
        std::memcpy(fb, &score, 4);
        msg.insert(msg.end(), fb, fb + 4);

        buf.push_back((1u << 3) | 2u);
        encode_varint(buf, msg.size());
        buf.insert(buf.end(), msg.begin(), msg.end());
    };

    std::vector<uint8_t> proto;
    const std::string sp = "\xE2\x96\x81";
    add_sp_msg(proto, "<pad>", 0.0f);
    add_sp_msg(proto, "</s>", 0.0f);
    add_sp_msg(proto, "<unk>", -10.0f);
    add_sp_msg(proto, sp + "haven", -1.0f);
    add_sp_msg(proto, sp + "forge", -1.2f);
    add_sp_msg(proto, sp + "h", -5.0f);
    add_sp_msg(proto, "aven", -4.0f);

    auto tok = std::make_shared<haven_diff::T5SentencePieceTokenizer>();
    std::string err;
    check(tok->load_from_spiece_bytes(proto.data(), proto.size(), err), err.c_str());
    check(tok->vocab_size() == 7, "T5 protobuf vocab size mismatch");

    std::vector<int32_t> ids;
    std::vector<uint8_t> mask;
    tok->encode("haven forge", 6, ids, mask);
    check(ids.size() == 6 && ids[0] == 3 && ids[1] == 4 && ids[2] == 1 && ids[3] == 0,
          "T5 Viterbi segmentation or EOS/PAD framing mismatch");
    check(mask[0] == 1 && mask[1] == 1 && mask[2] == 1 && mask[3] == 0, "T5 attention mask mismatch");

    haven_diff::DeterministicRng rng(2121);
    constexpr int V = 16, D = 16, H = 2, DKV = 8, DFF = 32;
    MiniSafetensorsBuilder sb;
    sb.add_normal("shared.weight", {V, D}, rng, 0.1f);
    sb.add_filled("encoder.block.0.layer.0.layer_norm.weight", {D}, 1.0f);
    sb.add_normal("encoder.block.0.layer.0.SelfAttention.q.weight", {H * DKV, D}, rng, 0.1f);
    sb.add_normal("encoder.block.0.layer.0.SelfAttention.k.weight", {H * DKV, D}, rng, 0.1f);
    sb.add_normal("encoder.block.0.layer.0.SelfAttention.v.weight", {H * DKV, D}, rng, 0.1f);
    sb.add_normal("encoder.block.0.layer.0.SelfAttention.o.weight", {D, H * DKV}, rng, 0.1f);
    sb.add_normal("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", {32, H}, rng, 0.1f);
    sb.add_filled("encoder.block.0.layer.1.layer_norm.weight", {D}, 1.0f);
    sb.add_normal("encoder.block.0.layer.1.DenseReluDense.wi_0.weight", {DFF, D}, rng, 0.1f);
    sb.add_normal("encoder.block.0.layer.1.DenseReluDense.wi_1.weight", {DFF, D}, rng, 0.1f);
    sb.add_normal("encoder.block.0.layer.1.DenseReluDense.wo.weight", {D, DFF}, rng, 0.1f);
    sb.add_filled("encoder.final_layer_norm.weight", {D}, 1.0f);

    const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_t5.safetensors";
    sb.write_to(tmp);
    {
        auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
        check(ar != nullptr, err.c_str());
        auto be = haven_diff::create_cpu_backend();
        auto t5 = haven_diff::T5EncoderModel::create_auto(*ar, *be, tok, err, 6);
        check(t5 != nullptr, err.c_str());
        haven_diff::Conditioning cond;
        check(t5->encode("haven forge", cond, err), err.c_str());
        check(cond.context.shape().dims == std::vector<int64_t>({6, D}), "T5 output shape mismatch");
        for (int64_t i = 0; i < cond.context.shape().numel(); ++i) {
            check(std::isfinite(cond.context.f32_data()[i]), "T5 output non-finite");
        }
    }
    std::filesystem::remove(tmp);
}

// ============================================================================
// 22. Flux MMDiT (Dual + Single Stream + 3-Axis RoPE + Guidance) & 16ch Flux VAE
// ============================================================================
void test_flux_mmdit_and_16ch_vae() {
    haven_diff::DeterministicRng rng(2222);
    auto backend = haven_diff::create_cpu_backend();

    constexpr int C = 16, P = 2, IN_CH = C * P * P;
    constexpr int D = 32, HD = 16, CTX = 16, VEC = 16, MLP = 64;

    MiniSafetensorsBuilder sb;
    sb.add_normal("img_in.weight", {D, IN_CH}, rng, 0.05f);
    sb.add_filled("img_in.bias", {D}, 0.0f);
    sb.add_normal("txt_in.weight", {D, CTX}, rng, 0.05f);
    sb.add_filled("txt_in.bias", {D}, 0.0f);
    sb.add_normal("time_in.in_layer.weight", {D, 256}, rng, 0.05f);
    sb.add_filled("time_in.in_layer.bias", {D}, 0.0f);
    sb.add_normal("time_in.out_layer.weight", {D, D}, rng, 0.05f);
    sb.add_filled("time_in.out_layer.bias", {D}, 0.0f);
    sb.add_normal("vector_in.in_layer.weight", {D, VEC}, rng, 0.05f);
    sb.add_filled("vector_in.in_layer.bias", {D}, 0.0f);
    sb.add_normal("vector_in.out_layer.weight", {D, D}, rng, 0.05f);
    sb.add_filled("vector_in.out_layer.bias", {D}, 0.0f);
    sb.add_normal("guidance_in.in_layer.weight", {D, 256}, rng, 0.05f);
    sb.add_filled("guidance_in.in_layer.bias", {D}, 0.0f);
    sb.add_normal("guidance_in.out_layer.weight", {D, D}, rng, 0.05f);
    sb.add_filled("guidance_in.out_layer.bias", {D}, 0.0f);

    const std::string db = "double_blocks.0.";
    sb.add_normal(db + "img_mod.lin.weight", {6 * D, D}, rng, 0.05f);
    sb.add_filled(db + "img_mod.lin.bias", {6 * D}, 0.0f);
    sb.add_normal(db + "txt_mod.lin.weight", {6 * D, D}, rng, 0.05f);
    sb.add_filled(db + "txt_mod.lin.bias", {6 * D}, 0.0f);
    sb.add_normal(db + "img_attn.qkv.weight", {3 * D, D}, rng, 0.05f);
    sb.add_filled(db + "img_attn.qkv.bias", {3 * D}, 0.0f);
    sb.add_filled(db + "img_attn.norm.query_norm.scale", {HD}, 1.0f);
    sb.add_filled(db + "img_attn.norm.key_norm.scale", {HD}, 1.0f);
    sb.add_normal(db + "img_attn.proj.weight", {D, D}, rng, 0.05f);
    sb.add_filled(db + "img_attn.proj.bias", {D}, 0.0f);
    sb.add_normal(db + "txt_attn.qkv.weight", {3 * D, D}, rng, 0.05f);
    sb.add_filled(db + "txt_attn.qkv.bias", {3 * D}, 0.0f);
    sb.add_filled(db + "txt_attn.norm.query_norm.scale", {HD}, 1.0f);
    sb.add_filled(db + "txt_attn.norm.key_norm.scale", {HD}, 1.0f);
    sb.add_normal(db + "txt_attn.proj.weight", {D, D}, rng, 0.05f);
    sb.add_filled(db + "txt_attn.proj.bias", {D}, 0.0f);
    sb.add_normal(db + "img_mlp.0.weight", {MLP, D}, rng, 0.05f);
    sb.add_filled(db + "img_mlp.0.bias", {MLP}, 0.0f);
    sb.add_normal(db + "img_mlp.2.weight", {D, MLP}, rng, 0.05f);
    sb.add_filled(db + "img_mlp.2.bias", {D}, 0.0f);
    sb.add_normal(db + "txt_mlp.0.weight", {MLP, D}, rng, 0.05f);
    sb.add_filled(db + "txt_mlp.0.bias", {MLP}, 0.0f);
    sb.add_normal(db + "txt_mlp.2.weight", {D, MLP}, rng, 0.05f);
    sb.add_filled(db + "txt_mlp.2.bias", {D}, 0.0f);

    const std::string sbk = "single_blocks.0.";
    sb.add_normal(sbk + "modulation.lin.weight", {3 * D, D}, rng, 0.05f);
    sb.add_filled(sbk + "modulation.lin.bias", {3 * D}, 0.0f);
    sb.add_normal(sbk + "linear1.weight", {3 * D + MLP, D}, rng, 0.05f);
    sb.add_filled(sbk + "linear1.bias", {3 * D + MLP}, 0.0f);
    sb.add_filled(sbk + "norm.query_norm.scale", {HD}, 1.0f);
    sb.add_filled(sbk + "norm.key_norm.scale", {HD}, 1.0f);
    sb.add_normal(sbk + "linear2.weight", {D, D + MLP}, rng, 0.05f);
    sb.add_filled(sbk + "linear2.bias", {D}, 0.0f);

    sb.add_normal("final_layer.adaLN_modulation.1.weight", {2 * D, D}, rng, 0.05f);
    sb.add_filled("final_layer.adaLN_modulation.1.bias", {2 * D}, 0.0f);
    sb.add_normal("final_layer.linear.weight", {IN_CH, D}, rng, 0.05f);
    sb.add_filled("final_layer.linear.bias", {IN_CH}, 0.0f);

    const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_flux.safetensors";
    sb.write_to(tmp);
    {
        std::string err;
        auto ar = haven_diff::WeightArchive::open(tmp.string(), err);
        check(ar != nullptr, err.c_str());
        check(haven_diff::detect_model_family(*ar) == haven_diff::ModelFamily::FluxDiT, "Flux detection failed");

        auto flux = haven_diff::FluxDitDenoiser::create_auto(*ar, *backend, err);
        check(flux != nullptr && flux->latent_channels() == 16 && flux->config().guidance_embed, err.c_str());

        haven_diff::TensorBuffer lat(haven_diff::DType::F32, {1, 16, 4, 4});
        rng.fill_normal_f32(lat.f32_data(), static_cast<size_t>(lat.shape().numel()));

        haven_diff::Conditioning cond;
        cond.context = haven_diff::TensorBuffer(haven_diff::DType::F32, {6, CTX});
        cond.pooled = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, VEC});
        cond.guidance = 3.5f;
        rng.fill_normal_f32(cond.context.f32_data(), static_cast<size_t>(cond.context.shape().numel()));
        rng.fill_normal_f32(cond.pooled.f32_data(), static_cast<size_t>(cond.pooled.shape().numel()));

        haven_diff::TensorBuffer pred;
        check(flux->predict(lat, 500.0, cond, pred, err), err.c_str());
        check(pred.shape().dims == std::vector<int64_t>({1, 16, 4, 4}), "Flux output shape mismatch");
        for (int64_t i = 0; i < pred.shape().numel(); ++i) {
            check(std::isfinite(pred.f32_data()[i]), "Flux MMDiT produced non-finite velocity");
        }
    }
    std::filesystem::remove(tmp);

    // 22b. Verify 16-channel AutoencoderKlDecoder (Flux VAE with shift_factor=0.1159)
    {
        MiniSafetensorsBuilder vsb;
        constexpr int CM = 16;
        auto add_res = [&](const std::string& p, int ci, int co) {
            vsb.add_filled(p + ".norm1.weight", {ci}, 1.0f);
            vsb.add_filled(p + ".norm1.bias", {ci}, 0.0f);
            vsb.add_normal(p + ".conv1.weight", {co, ci, 3, 3}, rng, 0.05f);
            vsb.add_filled(p + ".conv1.bias", {co}, 0.0f);
            vsb.add_filled(p + ".norm2.weight", {co}, 1.0f);
            vsb.add_filled(p + ".norm2.bias", {co}, 0.0f);
            vsb.add_normal(p + ".conv2.weight", {co, co, 3, 3}, rng, 0.05f);
            vsb.add_filled(p + ".conv2.bias", {co}, 0.0f);
        };
        vsb.add_normal("decoder.conv_in.weight", {CM, 16, 3, 3}, rng, 0.05f);
        vsb.add_filled("decoder.conv_in.bias", {CM}, 0.0f);
        add_res("decoder.mid.block_1", CM, CM);
        add_res("decoder.mid.block_2", CM, CM);
        add_res("decoder.up.0.block.0", CM, CM);
        vsb.add_filled("decoder.norm_out.weight", {CM}, 1.0f);
        vsb.add_filled("decoder.norm_out.bias", {CM}, 0.0f);
        vsb.add_normal("decoder.conv_out.weight", {3, CM, 3, 3}, rng, 0.1f);
        vsb.add_filled("decoder.conv_out.bias", {3}, 0.0f);

        const auto tmpv = std::filesystem::temp_directory_path() / "haven_diff_test_flux_vae16.safetensors";
        vsb.write_to(tmpv);
        {
            std::string err;
            auto ar = haven_diff::WeightArchive::open(tmpv.string(), err);
            haven_diff::VaeDecodeOptions vo;
            vo.scale_factor = 0.3611f;
            vo.shift_factor = 0.1159f;
            vo.tile_size = 0;
            auto dec = haven_diff::AutoencoderKlDecoder::create_auto(*ar, *backend, err, vo);
            check(dec != nullptr, err.c_str());
            haven_diff::TensorBuffer lat16(haven_diff::DType::F32, {1, 16, 4, 4});
            rng.fill_normal_f32(lat16.f32_data(), static_cast<size_t>(lat16.shape().numel()));
            haven_diff::ImageRgb8 rgb;
            check(dec->decode(lat16, rgb, err), err.c_str());
            check(rgb.valid() && rgb.width == 4 && rgb.height == 4, "16ch Flux VAE decode failed");
        }
        std::filesystem::remove(tmpv);
    }
}

// ============================================================================
// 23. Golden Parity Metrics (PSNR/SSIM/Cosine) & Multi-LoRA Additive Parity
// ============================================================================
void test_golden_parity_and_multi_lora() {
    haven_diff::ImageRgb8 a, b;
    a.width = 32; a.height = 32;
    a.pixels.resize(32 * 32 * 3);
    for (size_t i = 0; i < a.pixels.size(); ++i) a.pixels[i] = static_cast<uint8_t>((i * 29u + 17u) & 0xFFu);
    b = a;

    const auto exact = haven_diff::compute_image_parity(a, b);
    check(exact.valid && exact.mse < 1e-9 && exact.psnr_db > 99.0 && exact.ssim > 0.9999 && exact.cosine > 0.9999,
          "Identical image golden parity check failed");

    for (size_t i = 0; i < b.pixels.size(); i += 10) {
        b.pixels[i] = static_cast<uint8_t>(std::min(255, static_cast<int>(b.pixels[i]) + 2));
    }
    const auto pert = haven_diff::compute_image_parity(a, b);
    check(pert.valid && pert.psnr_db > 40.0 && pert.ssim > 0.99 && pert.cosine > 0.999 && pert.max_abs_diff == 2,
          "Perturbed image golden parity bounds mismatch");

    haven_diff::DeterministicRng rng(2323);
    constexpr int M = 4, N = 12, K = 8, R = 2;
    MiniSafetensorsBuilder base_sb, l1_sb, l2_sb;
    base_sb.add_normal("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight", {N, K}, rng, 0.2f);
    l1_sb.add_normal("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_down.weight", {R, K}, rng, 0.2f);
    l1_sb.add_normal("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_up.weight", {N, R}, rng, 0.2f);
    l2_sb.add_normal("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_down.weight", {R, K}, rng, 0.2f);
    l2_sb.add_normal("lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q.lora_up.weight", {N, R}, rng, 0.2f);

    const auto p_base = std::filesystem::temp_directory_path() / "haven_diff_test_mlora_base.safetensors";
    const auto p_l1   = std::filesystem::temp_directory_path() / "haven_diff_test_mlora_1.safetensors";
    const auto p_l2   = std::filesystem::temp_directory_path() / "haven_diff_test_mlora_2.safetensors";
    base_sb.write_to(p_base); l1_sb.write_to(p_l1); l2_sb.write_to(p_l2);
    {
        std::string err;
        auto ar = haven_diff::WeightArchive::open(p_base.string(), err);
        haven_diff::LoraStack stack;
        check(stack.add_lora(p_l1.string(), 0.6f, *ar, err), err.c_str());
        check(stack.add_lora(p_l2.string(), 0.4f, *ar, err), err.c_str());
        check(stack.adapter_count() == 2 && stack.total_delta_count() == 2, "Multi-LoRA count mismatch");

        auto cpu = haven_diff::create_cpu_backend();
        haven_diff::LoraOverlayBackend ov(*cpu, stack);
        auto wtv = ar->find_tensor("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight");
        std::vector<float> X(M * K), Y(M * N), Y_ref(M * N);
        rng.fill_normal_f32(X.data(), X.size());
        check(ov.linear(X.data(), *wtv, nullptr, Y.data(), M), "Multi-LoRA linear failed");

        std::vector<float> W = base_sb.recs[0].data;
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                float d1 = 0.0f, d2 = 0.0f;
                for (int r = 0; r < R; ++r) {
                    d1 += l1_sb.recs[1].data[n * R + r] * l1_sb.recs[0].data[r * K + k];
                    d2 += l2_sb.recs[1].data[n * R + r] * l2_sb.recs[0].data[r * K + k];
                }
                W[n * K + k] += 0.6f * d1 + 0.4f * d2;
            }
        }
        haven_diff::compute::matmul_f32(X.data(), W.data(), Y_ref.data(), M, N, K, true);
        for (size_t i = 0; i < Y.size(); ++i) {
            check(near(Y[i], Y_ref[i], 1e-4f), "Multi-LoRA additive parity diverged");
        }
    }
    std::filesystem::remove(p_base); std::filesystem::remove(p_l1); std::filesystem::remove(p_l2);

    // Random seed helper bounds & non-degeneracy check
    const uint64_t rs1 = haven_diff::generate_random_seed();
    const uint64_t rs2 = haven_diff::generate_random_seed();
    check(rs1 >= 1 && rs1 <= 2147483647ULL && rs2 >= 1 && rs2 <= 2147483647ULL && rs1 != rs2,
          "generate_random_seed out of bounds or constant");
}

} // namespace

int main() {
    try {
        test_tensor_and_arena();
        test_precision_conversions();
        test_blocked_gemm_and_mixed_precision();
        test_conv2d_and_winograd();
        test_flash_attention();
        test_norms_ops_and_rope();
        test_quantized_kernels();
        test_backend_dispatch();
        test_safetensors_and_gguf_mmap();
        test_schedulers_cfg_and_pipeline();
        test_clip_bpe_and_emphasis();
        test_clip_l_and_openclip_dual();
        test_taesd_and_tiled_vae();
        test_unet_and_png_pipeline();
        test_f16_winograd_and_hmb_v2();
        test_lora_overlay_parity();
        test_autocap_and_regional_predictor();
        test_image_io_mitchell_dehalo_and_esrgan();
        test_vae_encoder_img2img_and_inpaint();
        test_diffusion_forge_haven_bundle();
        test_t5_sentencepiece_and_encoder();
        test_flux_mmdit_and_16ch_vae();
        test_golden_parity_and_multi_lora();
        std::cout << "ALL 23 CLEAN-ROOM HAVEN-DIFFUSION FULL-ROADMAP TESTS PASSED (AVX2="
                  << (haven_diff::compute::has_avx2_runtime() ? "ON" : "OFF") << ")\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "TEST FAILED: " << ex.what() << "\n";
        return 1;
    }
}
