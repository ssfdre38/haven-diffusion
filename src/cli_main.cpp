#include "haven_diff/arena.hpp"
#include "haven_diff/backend.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/quant.hpp"
#include "haven_diff/scheduler.hpp"
#include "haven_diff/weights.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

const char* format_label(haven_diff::ArchiveFormat f) noexcept {
    switch (f) {
        case haven_diff::ArchiveFormat::Safetensors: return "Safetensors";
        case haven_diff::ArchiveFormat::Gguf: return "GGUF";
        default: return "Unknown";
    }
}

void print_shape(const std::vector<int64_t>& shape, bool is_scalar) {
    if (is_scalar) {
        std::cout << "[]";
        return;
    }
    std::cout << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) std::cout << "x";
        std::cout << shape[i];
    }
    std::cout << "]";
}

int run_benchmarks() {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    auto backend = haven_diff::create_cpu_backend();
    std::cout << "haven-diff-cli 0.2.0 Phase 1 Compute Benchmarks | Backend=" << backend->name() << "\n";
    std::cout << std::fixed << std::setprecision(2);

    haven_diff::DeterministicRng rng(2026);

    // 1. Blocked F32 GEMM (512 x 1024 x 1024)
    {
        constexpr size_t M = 512, N = 1024, K = 1024;
        std::vector<float> A(M * K), B(N * K), C(M * N);
        rng.fill_normal_f32(A.data(), A.size());
        rng.fill_normal_f32(B.data(), B.size());
        haven_diff::compute::matmul_f32(A.data(), B.data(), C.data(), M, N, K, true); // warmup
        const auto t0 = Clock::now();
        haven_diff::compute::matmul_f32(A.data(), B.data(), C.data(), M, N, K, true);
        const double ms = ms_since(t0);
        const double gflops = (2.0 * M * N * K) / (ms * 1e6);
        std::cout << "  GEMM F32  [512x1024x1024, BT] : " << std::setw(7) << ms << " ms  (" << gflops << " GFLOP/s)\n";

        // Mixed F16 & BF16
        std::vector<uint16_t> Bf16(N * K), Bbf16(N * K);
        for (size_t i = 0; i < B.size(); ++i) {
            Bf16[i] = haven_diff::compute::f32_to_f16(B[i]);
            Bbf16[i] = haven_diff::compute::f32_to_bf16(B[i]);
        }
        const auto t1 = Clock::now();
        haven_diff::compute::matmul_f32_f16(A.data(), Bf16.data(), C.data(), M, N, K);
        const double ms_f16 = ms_since(t1);
        std::cout << "  GEMM F16  [512x1024x1024, BT] : " << std::setw(7) << ms_f16 << " ms  ("
                  << (2.0 * M * N * K) / (ms_f16 * 1e6) << " GFLOP/s)\n";

        const auto t2 = Clock::now();
        haven_diff::compute::matmul_f32_bf16(A.data(), Bbf16.data(), C.data(), M, N, K);
        const double ms_bf16 = ms_since(t2);
        std::cout << "  GEMM BF16 [512x1024x1024, BT] : " << std::setw(7) << ms_bf16 << " ms  ("
                  << (2.0 * M * N * K) / (ms_bf16 * 1e6) << " GFLOP/s)\n";

        // Quantized GEMM (M=128, N=1024, K=1024)
        constexpr size_t QM = 128;
        for (auto dt : {haven_diff::DType::Q8_0, haven_diff::DType::Q4_K, haven_diff::DType::Q6_K, haven_diff::DType::IQ4_XS}) {
            const size_t row_bytes = haven_diff::dtype_storage_bytes(dt, K);
            std::vector<uint8_t> Bq(N * row_bytes);
            for (size_t n = 0; n < N; ++n) {
                haven_diff::quant::quantize_row(dt, B.data() + n * K, Bq.data() + n * row_bytes, K);
            }
            const auto tq = Clock::now();
            haven_diff::quant::matmul_f32_quant(A.data(), dt, Bq.data(), C.data(), QM, N, K);
            const double ms_q = ms_since(tq);
            const double q_gflops = (2.0 * QM * N * K) / (ms_q * 1e6);
            std::cout << "  GEMM " << std::left << std::setw(6) << haven_diff::dtype_name(dt) << std::right
                      << "[128x1024x1024]     : " << std::setw(7) << ms_q << " ms  (" << q_gflops << " GFLOP/s)\n";
        }
    }

    // 2. Conv2D 3x3: Tiled im2col vs Winograd F(2x2, 3x3) on SDXL-scale 128ch 64x64
    {
        constexpr int C_in = 128, C_out = 128, H = 64, W = 64;
        std::vector<float> in(static_cast<size_t>(C_in) * H * W);
        std::vector<float> w(static_cast<size_t>(C_out) * C_in * 9);
        std::vector<float> bias(static_cast<size_t>(C_out), 0.1f);
        std::vector<float> out_im2col(static_cast<size_t>(C_out) * H * W);
        std::vector<float> out_wino(static_cast<size_t>(C_out) * H * W);
        rng.fill_normal_f32(in.data(), in.size());
        rng.fill_normal_f32(w.data(), w.size());

        haven_diff::ScratchArena arena(16u * 1024u * 1024u);
        const auto t0 = Clock::now();
        haven_diff::compute::conv2d_im2col_tiled_f32(in.data(), w.data(), bias.data(), out_im2col.data(),
                                                     C_in, H, W, C_out, 3, 3, 1, 1, &arena);
        const double ms_im = ms_since(t0);

        arena.reset();
        const auto t1 = Clock::now();
        haven_diff::compute::conv2d_3x3_winograd_f32(in.data(), w.data(), bias.data(), out_wino.data(),
                                                     C_in, H, W, C_out, &arena);
        const double ms_wino = ms_since(t1);
        std::cout << "  Conv2D 3x3 [128->128, 64x64]  : im2col=" << ms_im << " ms | winograd=" << ms_wino
                  << " ms (" << (ms_im / std::max(ms_wino, 1e-6)) << "x speedup, arena peak="
                  << (static_cast<double>(arena.peak_bytes()) / (1024.0 * 1024.0)) << " MB)\n";
    }

    // 3. Tiled Online FlashAttention-2 (heads=8, seq=1024, head_dim=64 -> SDXL 32x32 self-attn)
    {
        constexpr int H = 8, S = 1024, D = 64;
        std::vector<float> Q(static_cast<size_t>(H) * S * D);
        std::vector<float> K(static_cast<size_t>(H) * S * D);
        std::vector<float> V(static_cast<size_t>(H) * S * D);
        std::vector<float> O(static_cast<size_t>(H) * S * D);
        rng.fill_normal_f32(Q.data(), Q.size());
        rng.fill_normal_f32(K.data(), K.size());
        rng.fill_normal_f32(V.data(), V.size());

        const auto t0 = Clock::now();
        haven_diff::compute::flash_attention_f32(Q.data(), K.data(), V.data(), O.data(), H, H, S, S, D);
        const double ms_fa = ms_since(t0);
        const double flops = 4.0 * H * S * S * D;
        std::cout << "  FlashAttn  [H=8, S=1024, D=64]: " << std::setw(7) << ms_fa << " ms  ("
                  << (flops / (ms_fa * 1e6)) << " GFLOP/s, zero O(N^2) alloc)\n";
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "haven-diff-cli v0.2.0 (clean-room C++20)\n"
                  << "Usage:\n"
                  << "  haven-diff-cli --version\n"
                  << "  haven-diff-cli --bench\n"
                  << "  haven-diff-cli --inspect <path-to-safetensors-or-gguf>\n";
        return 0;
    }

    const std::string arg1 = argv[1];
    if (arg1 == "--version") {
        auto backend = haven_diff::create_cpu_backend();
        std::cout << "haven-diff-cli 0.2.0 | Backend=" << backend->name()
                  << " | AVX2=" << (haven_diff::compute::has_avx2_runtime() ? "yes" : "no") << "\n";
        return 0;
    }

    if (arg1 == "--bench") {
        return run_benchmarks();
    }

    if (arg1 == "--inspect" && argc >= 3) {
        std::string err;
        auto archive = haven_diff::WeightArchive::open(argv[2], err);
        if (!archive) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        const double size_mb = static_cast<double>(archive->file_size()) / (1024.0 * 1024.0);
        std::cout << "File       : " << argv[2] << "\n"
                  << "Format     : " << format_label(archive->format())
                  << (archive->format_version() ? " v" + std::to_string(archive->format_version()) : "") << "\n"
                  << "Size       : " << std::fixed << std::setprecision(2) << size_mb << " MB ("
                  << archive->file_size() << " bytes)\n"
                  << "Tensors    : " << archive->tensor_count() << "\n"
                  << "Family     : " << haven_diff::model_family_name(haven_diff::detect_model_family(*archive)) << "\n";

        std::cout << "DTypes     :";
        for (const auto& [dt, cnt] : archive->dtype_counts()) {
            std::cout << " " << haven_diff::dtype_name(dt) << "=" << cnt;
        }
        std::cout << "\n";

        const auto& entries = archive->entries();
        const size_t preview = entries.size() < 8 ? entries.size() : 8;
        for (size_t i = 0; i < preview; ++i) {
            std::cout << "  [" << i << "] " << entries[i].name << " ";
            print_shape(entries[i].shape, entries[i].is_scalar);
            std::cout << " (" << haven_diff::dtype_name(entries[i].dtype)
                      << ", " << entries[i].byte_length << " bytes)\n";
        }
        return 0;
    }

    std::cerr << "Unknown or incomplete arguments. Run without args for usage.\n";
    return 1;
}
