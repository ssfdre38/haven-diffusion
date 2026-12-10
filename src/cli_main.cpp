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
#include "haven_diff/tokenizer.hpp"
#include "haven_diff/unet.hpp"
#include "haven_diff/vae.hpp"
#include "haven_diff/weights.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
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

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (suffix.size() > s.size()) return false;
    return to_lower(s.substr(s.size() - suffix.size())) == to_lower(suffix);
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

struct TensorStats {
    double l2 = 0.0;
    double mean = 0.0;
    float mn = 0.0f;
    float mx = 0.0f;
    size_t non_finite = 0;
};

TensorStats compute_stats(const float* p, size_t n) {
    TensorStats st{};
    if (!p || n == 0) return st;
    st.mn = p[0];
    st.mx = p[0];
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = p[i];
        if (!std::isfinite(v)) {
            ++st.non_finite;
            continue;
        }
        sum += v;
        sq += static_cast<double>(v) * v;
        if (v < st.mn) st.mn = v;
        if (v > st.mx) st.mx = v;
    }
    st.mean = sum / static_cast<double>(n);
    st.l2 = std::sqrt(sq);
    return st;
}

std::string auto_find_clip_merges() {
    namespace fs = std::filesystem;
    const std::vector<std::string> local_candidates = {
        "bpe_simple_vocab_16e6.txt",
        "merges.txt",
        "assets/bpe_simple_vocab_16e6.txt",
        "tokenizer/merges.txt",
    };
    for (const auto& c : local_candidates) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) return c;
    }

    const char* home = std::getenv("USERPROFILE");
    if (!home) home = std::getenv("HOME");
    if (home) {
        const fs::path hf_hub = fs::path(home) / ".cache" / "huggingface" / "hub";
        std::error_code ec;
        if (fs::exists(hf_hub, ec) && fs::is_directory(hf_hub, ec)) {
            for (const auto& repo_entry : fs::directory_iterator(hf_hub, ec)) {
                if (!repo_entry.is_directory(ec)) continue;
                const std::string name = to_lower(repo_entry.path().filename().string());
                if (name.find("stable-diffusion") == std::string::npos &&
                    name.find("clip-vit") == std::string::npos) {
                    continue;
                }
                const fs::path snaps = repo_entry.path() / "snapshots";
                if (!fs::exists(snaps, ec)) continue;
                for (const auto& snap : fs::directory_iterator(snaps, ec)) {
                    const fs::path p1 = snap.path() / "tokenizer" / "merges.txt";
                    const fs::path p2 = snap.path() / "merges.txt";
                    if (fs::exists(p1, ec)) return p1.string();
                    if (fs::exists(p2, ec)) return p2.string();
                }
            }
        }
    }
    return {};
}

haven_diff::SamplerKind parse_sampler(const std::string& name) {
    const std::string s = to_lower(name);
    if (s == "lcm") return haven_diff::SamplerKind::Lcm;
    if (s == "euler_a" || s == "euler-a" || s == "euler_ancestral") return haven_diff::SamplerKind::EulerAncestral;
    if (s == "dpmpp2m" || s == "dpm++2m" || s == "dpmpp_2m" || s == "karras") return haven_diff::SamplerKind::Dpmpp2mKarras;
    if (s == "euler_trailing" || s == "trailing" || s == "sgm_uniform" || s == "lightning") return haven_diff::SamplerKind::EulerTrailing;
    if (s == "flow_heun" || s == "heun" || s == "rectified_flow_heun") return haven_diff::SamplerKind::RectifiedFlowHeun;
    if (s == "flow" || s == "rectified_flow") return haven_diff::SamplerKind::RectifiedFlow;
    return haven_diff::SamplerKind::Euler;
}

const char* sampler_label(haven_diff::SamplerKind k) noexcept {
    switch (k) {
        case haven_diff::SamplerKind::Euler: return "Euler";
        case haven_diff::SamplerKind::EulerAncestral: return "EulerAncestral";
        case haven_diff::SamplerKind::Dpmpp2mKarras: return "DPM++2M-Karras";
        case haven_diff::SamplerKind::EulerTrailing: return "Euler-Trailing(SGM)";
        case haven_diff::SamplerKind::Lcm: return "LCM";
        case haven_diff::SamplerKind::RectifiedFlow: return "RectifiedFlow";
        case haven_diff::SamplerKind::RectifiedFlowHeun: return "RectifiedFlow-Heun";
    }
    return "Euler";
}

int run_benchmarks() {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    auto backend = haven_diff::create_cpu_backend();
    std::cout << "haven-diff-cli 0.4.0 Phase 1 Compute Benchmarks | Backend=" << backend->name() << "\n";
    std::cout << std::fixed << std::setprecision(2);

    haven_diff::DeterministicRng rng(2026);

    {
        constexpr size_t M = 512, N = 1024, K = 1024;
        std::vector<float> A(M * K), B(N * K), C(M * N);
        rng.fill_normal_f32(A.data(), A.size());
        rng.fill_normal_f32(B.data(), B.size());
        haven_diff::compute::matmul_f32(A.data(), B.data(), C.data(), M, N, K, true);
        const auto t0 = Clock::now();
        haven_diff::compute::matmul_f32(A.data(), B.data(), C.data(), M, N, K, true);
        const double ms = ms_since(t0);
        std::cout << "  GEMM F32  [512x1024x1024, BT] : " << std::setw(7) << ms << " ms  ("
                  << (2.0 * M * N * K) / (ms * 1e6) << " GFLOP/s)\n";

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
            std::cout << "  GEMM " << std::left << std::setw(6) << haven_diff::dtype_name(dt) << std::right
                      << "[128x1024x1024]     : " << std::setw(7) << ms_q << " ms  ("
                      << (2.0 * QM * N * K) / (ms_q * 1e6) << " GFLOP/s)\n";
        }
    }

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
        std::cout << "  FlashAttn  [H=8, S=1024, D=64]: " << std::setw(7) << ms_fa << " ms  ("
                  << (4.0 * H * S * S * D) / (ms_fa * 1e6) << " GFLOP/s, zero O(N^2) alloc)\n";
    }

    return 0;
}

int run_encode_clip(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const std::string model_path = argv[2];
    const std::string prompt = argv[3];
    std::string bpe_path;
    for (int i = 4; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--bpe") bpe_path = argv[++i];
    }
    if (bpe_path.empty()) bpe_path = auto_find_clip_merges();

    std::string err;
    auto archive = haven_diff::WeightArchive::open(model_path, err);
    if (!archive) {
        std::cerr << "Error opening archive: " << err << "\n";
        return 1;
    }

    auto tok = std::make_shared<haven_diff::ClipBpeTokenizer>();
    if (!bpe_path.empty()) {
        if (!tok->load_from_merges_file(bpe_path, err)) {
            std::cerr << "Error loading BPE merges: " << err << "\n";
            return 1;
        }
    }

    auto backend = haven_diff::create_cpu_backend();
    auto encoder = haven_diff::ClipConditioningEncoder::create_from_archive(*archive, *backend, tok, err);
    if (!encoder) {
        std::cerr << "Error initializing CLIP encoder: " << err << "\n";
        return 1;
    }

    haven_diff::Conditioning cond;
    const auto t0 = Clock::now();
    if (!encoder->encode(prompt, cond, err)) {
        std::cerr << "Error encoding prompt: " << err << "\n";
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    const auto cstats = compute_stats(cond.context.f32_data(), static_cast<size_t>(cond.context.shape().numel()));
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "CLIP Encode (" << (encoder->is_sdxl_dual() ? "SDXL Dual-CLIP" : "Single CLIP")
              << ", vocab=" << tok->vocab_size() << ")\n"
              << "  Prompt     : \"" << prompt << "\"\n"
              << "  Elapsed    : " << ms << " ms\n"
              << "  Context    : ";
    print_shape(cond.context.shape().dims, cond.context.shape().scalar);
    std::cout << " | L2=" << cstats.l2 << " mean=" << cstats.mean
              << " range=[" << cstats.mn << ", " << cstats.mx << "] non_finite=" << cstats.non_finite << "\n";

    if (cond.pooled.raw_data()) {
        const auto pstats = compute_stats(cond.pooled.f32_data(), static_cast<size_t>(cond.pooled.shape().numel()));
        std::cout << "  Pooled     : ";
        print_shape(cond.pooled.shape().dims, cond.pooled.shape().scalar);
        std::cout << " | L2=" << pstats.l2 << " mean=" << pstats.mean
                  << " range=[" << pstats.mn << ", " << pstats.mx << "] non_finite=" << pstats.non_finite << "\n";
    }
    return cstats.non_finite == 0 ? 0 : 2;
}

int run_decode_vae(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const std::string model_path = argv[2];
    const std::string out_path = argv[3];
    int lat_h = 16;
    int lat_w = 16;
    uint64_t seed = 42;
    int tile_sz = 64;
    for (int i = 4; i + 1 < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--lat-size") {
            lat_h = lat_w = std::max(2, std::atoi(argv[++i]));
        } else if (opt == "--seed") {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (opt == "--tile") {
            tile_sz = std::atoi(argv[++i]);
        }
    }

    std::string err;
    auto archive = haven_diff::WeightArchive::open(model_path, err);
    if (!archive) {
        std::cerr << "Error opening VAE archive: " << err << "\n";
        return 1;
    }

    auto backend = haven_diff::create_cpu_backend();
    std::unique_ptr<haven_diff::IVaeDecoder> decoder;
    std::string decoder_kind;

    std::string err_taesd, err_kl;
    if (auto taesd = haven_diff::TaesdDecoder::create_auto(*archive, *backend, err_taesd)) {
        decoder = std::move(taesd);
        decoder_kind = "TAESD";
    } else {
        haven_diff::VaeDecodeOptions opts;
        opts.tile_size = tile_sz;
        if (auto kl = haven_diff::AutoencoderKlDecoder::create_auto(*archive, *backend, err_kl, opts)) {
            decoder = std::move(kl);
            decoder_kind = "AutoencoderKL";
        }
    }
    if (!decoder) {
        std::cerr << "Error creating VAE decoder (" << err_taesd << "; " << err_kl << ")\n";
        return 1;
    }

    haven_diff::TensorBuffer latent(haven_diff::DType::F32, {1, 4, lat_h, lat_w});
    haven_diff::DeterministicRng rng(seed);
    rng.fill_normal_f32(latent.f32_data(), static_cast<size_t>(latent.shape().numel()));

    haven_diff::ImageRgb8 img;
    const auto t0 = Clock::now();
    if (!decoder->decode(latent, img, err)) {
        std::cerr << "Error decoding latent: " << err << "\n";
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    const bool saved = ends_with_ci(out_path, ".png")
        ? haven_diff::save_png(out_path, img, err)
        : haven_diff::save_ppm(out_path, img, err);
    if (!saved) {
        std::cerr << "Error saving image: " << err << "\n";
        return 1;
    }

    double avg_rgb = 0.0;
    for (uint8_t px : img.pixels) avg_rgb += px;
    avg_rgb /= std::max<size_t>(1, img.pixels.size());

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "VAE Decode (" << decoder_kind << ")\n"
              << "  Latent     : [1x4x" << lat_h << "x" << lat_w << "]\n"
              << "  Output     : " << img.width << "x" << img.height << " RGB8 -> " << out_path << "\n"
              << "  Elapsed    : " << ms << " ms | mean_px=" << avg_rgb << "/255\n";
    return 0;
}

int run_txt2img(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const std::string model_path = argv[2];
    const std::string prompt = argv[3];
    const std::string out_path = argv[4];

    std::string neg_prompt;
    std::string bpe_path;
    std::string vae_path;
    std::string taesd_path;
    std::string t5_path;
    std::string clip_path;
    std::string spiece_path;
    std::string clean_tok_path;
    std::string init_image_path;
    std::string mask_image_path;
    std::vector<std::pair<std::string, float>> loras;
    bool use_autocap = false;
    int width = 512;
    int height = 512;
    int steps = 6;
    float cfg = 1.5f;
    float strength = 0.75f;
    float guidance = 3.5f;
    float flow_shift = 3.0f;
    bool flow_shift_set = false;
    int64_t seed_arg = -1;
    int tile_sz = 64;
    bool sampler_set = false;
    haven_diff::SamplerKind sampler = haven_diff::SamplerKind::Euler;

    for (int i = 5; i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--autocap") {
            use_autocap = true;
            continue;
        }
        if (i + 1 >= argc) break;
        if (opt == "--neg") neg_prompt = argv[++i];
        else if (opt == "--bpe") bpe_path = argv[++i];
        else if (opt == "--vae") vae_path = argv[++i];
        else if (opt == "--taesd") taesd_path = argv[++i];
        else if (opt == "--t5") t5_path = argv[++i];
        else if (opt == "--clip") clip_path = argv[++i];
        else if (opt == "--spiece") spiece_path = argv[++i];
        else if (opt == "--tokenizer") clean_tok_path = argv[++i];
        else if (opt == "--guidance") guidance = std::strtof(argv[++i], nullptr);
        else if (opt == "--flow-shift") { flow_shift = std::strtof(argv[++i], nullptr); flow_shift_set = true; }
        else if (opt == "--init-image") init_image_path = argv[++i];
        else if (opt == "--mask") mask_image_path = argv[++i];
        else if (opt == "--strength") strength = std::strtof(argv[++i], nullptr);
        else if (opt == "--lora") {
            const std::string spec = argv[++i];
            const size_t sep = spec.rfind(':');
            // Avoid splitting Windows drive letter like C:\...
            if (sep != std::string::npos && sep > 2) {
                loras.emplace_back(spec.substr(0, sep), std::strtof(spec.substr(sep + 1).c_str(), nullptr));
            } else {
                loras.emplace_back(spec, 1.0f);
            }
        }
        else if (opt == "--width") width = std::atoi(argv[++i]);
        else if (opt == "--height") height = std::atoi(argv[++i]);
        else if (opt == "--steps") steps = std::atoi(argv[++i]);
        else if (opt == "--cfg") cfg = std::strtof(argv[++i], nullptr);
        else if (opt == "--seed") seed_arg = std::strtoll(argv[++i], nullptr, 10);
        else if (opt == "--tile") tile_sz = std::atoi(argv[++i]);
        else if (opt == "--sampler") {
            sampler = parse_sampler(argv[++i]);
            sampler_set = true;
        }
    }

    if (bpe_path.empty()) bpe_path = auto_find_clip_merges();

    std::string err;
    const auto t_total = Clock::now();
    auto archive = haven_diff::WeightArchive::open(model_path, err);
    if (!archive) {
        std::cerr << "Error opening checkpoint: " << err << "\n";
        return 1;
    }

    const auto detected_fam = haven_diff::detect_model_family(*archive);
    if (!sampler_set) {
        if (detected_fam == haven_diff::ModelFamily::DiffusionForgeDiT || detected_fam == haven_diff::ModelFamily::FluxDiT) {
            sampler = haven_diff::SamplerKind::RectifiedFlow;
        } else {
            const std::string lp = to_lower(model_path);
            if (lp.find("lcm") != std::string::npos) {
                sampler = haven_diff::SamplerKind::Lcm;
            } else if (lp.find("lightning") != std::string::npos || lp.find("turbo") != std::string::npos || lp.find("sdxs") != std::string::npos) {
                sampler = haven_diff::SamplerKind::EulerTrailing;
            } else {
                sampler = haven_diff::SamplerKind::Dpmpp2mKarras;
            }
        }
    }

    auto base_backend = haven_diff::create_cpu_backend();
    haven_diff::LoraStack lora_stack;
    std::unique_ptr<haven_diff::LoraOverlayBackend> lora_backend;
    haven_diff::IDiffBackend* active_backend = base_backend.get();

    for (const auto& [lpath, lstrength] : loras) {
        if (!lora_stack.add_lora(lpath, lstrength, *archive, err)) {
            std::cerr << "Error loading LoRA: " << err << "\n";
            return 1;
        }
    }
    if (lora_stack.adapter_count() > 0) {
        lora_backend = std::make_unique<haven_diff::LoraOverlayBackend>(*base_backend, lora_stack);
        active_backend = lora_backend.get();
    }

    std::unique_ptr<haven_diff::WeightArchive> ext_vae_archive;
    std::unique_ptr<haven_diff::WeightArchive> ext_t5_archive;
    std::unique_ptr<haven_diff::WeightArchive> ext_clip_archive;
    std::unique_ptr<haven_diff::ITextEncoder> text_enc;
    std::unique_ptr<haven_diff::IDenoiser> denoiser;
    std::unique_ptr<haven_diff::IVaeDecoder> vae;
    std::unique_ptr<haven_diff::IVaeEncoder> vae_enc;
    std::string vae_kind = "AutoencoderKL(embedded)";
    std::string tok_info;

    if (detected_fam == haven_diff::ModelFamily::DiffusionForgeDiT) {
        auto cr_tok = std::make_shared<haven_diff::CleanRoomTokenizer>();
        if (!clean_tok_path.empty()) {
            if (!cr_tok->load_from_file(clean_tok_path, err)) {
                std::cerr << "Error loading CleanRoom tokenizer: " << err << "\n";
                return 1;
            }
        } else if (auto it = archive->metadata().find("haven_bundle.tokenizer_json"); it != archive->metadata().end()) {
            if (!cr_tok->load_from_json_string(it->second, err)) {
                std::cerr << "Error loading embedded HavenBundle tokenizer: " << err << "\n";
                return 1;
            }
        }
        tok_info = "CleanRoom(vocab=" + std::to_string(cr_tok->vocab_size()) + ")";
        text_enc = haven_diff::CleanRoomTextEncoder::create_auto(*archive, *active_backend, cr_tok, err);
        if (!text_enc) { std::cerr << "Error creating CleanRoomTextEncoder: " << err << "\n"; return 1; }
        auto hdit = haven_diff::HavenDitDenoiser::create_auto(*archive, *active_backend, err);
        if (!hdit) { std::cerr << "Error creating HavenDiT: " << err << "\n"; return 1; }
        if (!flow_shift_set) {
            const int n_tok = std::max(1, (height / hdit->spatial_compression() / hdit->config().patch_size) *
                                          (width / hdit->spatial_compression() / hdit->config().patch_size));
            flow_shift = haven_diff::NoiseScheduler::compute_resolution_flow_shift(n_tok);
        }
        denoiser = std::move(hdit);
        const haven_diff::WeightArchive* vae_ar = archive.get();
        if (!vae_path.empty()) {
            ext_vae_archive = haven_diff::WeightArchive::open(vae_path, err);
            if (!ext_vae_archive) { std::cerr << "Error opening VAE: " << err << "\n"; return 1; }
            vae_ar = ext_vae_archive.get();
        }
        vae = haven_diff::CleanRoomVaeDecoder::create_auto(*vae_ar, *base_backend, err);
        vae_kind = "CleanRoomVAE";
        if (!vae) { std::cerr << "Error creating CleanRoomVAE decoder: " << err << "\n"; return 1; }
        if (!init_image_path.empty()) {
            vae_enc = haven_diff::CleanRoomVaeEncoder::create_auto(*vae_ar, *base_backend, err);
            if (!vae_enc) { std::cerr << "Error creating CleanRoomVAE encoder: " << err << "\n"; return 1; }
        }
    } else if (detected_fam == haven_diff::ModelFamily::FluxDiT) {
        auto fdit = haven_diff::FluxDitDenoiser::create_auto(*archive, *active_backend, err);
        if (!fdit) { std::cerr << "Error creating Flux MMDiT: " << err << "\n"; return 1; }
        denoiser = std::move(fdit);

        auto sp_tok = std::make_shared<haven_diff::T5SentencePieceTokenizer>();
        if (!spiece_path.empty()) {
            const bool ok_sp = ends_with_ci(spiece_path, ".json")
                ? sp_tok->load_from_tokenizer_json(spiece_path, err)
                : sp_tok->load_from_spiece_model(spiece_path, err);
            if (!ok_sp) { std::cerr << "Error loading T5 SentencePiece: " << err << "\n"; return 1; }
        }
        const haven_diff::WeightArchive* t5_ar = archive.get();
        if (!t5_path.empty()) {
            ext_t5_archive = haven_diff::WeightArchive::open(t5_path, err);
            if (!ext_t5_archive) { std::cerr << "Error opening T5 archive: " << err << "\n"; return 1; }
            t5_ar = ext_t5_archive.get();
        }
        auto t5 = haven_diff::T5EncoderModel::create_auto(*t5_ar, *active_backend, sp_tok, err, 256);
        if (!t5) { std::cerr << "Error creating T5 encoder (pass --t5 <t5-xxl.gguf|safetensors>): " << err << "\n"; return 1; }

        std::unique_ptr<haven_diff::ITextEncoder> clip_l;
        if (!clip_path.empty()) {
            ext_clip_archive = haven_diff::WeightArchive::open(clip_path, err);
            if (!ext_clip_archive) { std::cerr << "Error opening CLIP-L archive: " << err << "\n"; return 1; }
            auto bpe_tok = std::make_shared<haven_diff::ClipBpeTokenizer>();
            if (!bpe_path.empty()) bpe_tok->load_from_merges_file(bpe_path, err);
            clip_l = haven_diff::ClipConditioningEncoder::create_from_archive(*ext_clip_archive, *active_backend, bpe_tok, err);
            if (!clip_l) { std::cerr << "Error creating Flux CLIP-L encoder: " << err << "\n"; return 1; }
        }
        tok_info = "SentencePiece(vocab=" + std::to_string(sp_tok->vocab_size()) + ")" + (clip_l ? " + CLIP-L" : "");
        text_enc = std::make_unique<haven_diff::FluxConditioningEncoder>(std::move(clip_l), std::move(t5));

        const haven_diff::WeightArchive* vae_ar = archive.get();
        if (!vae_path.empty()) {
            ext_vae_archive = haven_diff::WeightArchive::open(vae_path, err);
            if (!ext_vae_archive) { std::cerr << "Error opening Flux VAE: " << err << "\n"; return 1; }
            vae_ar = ext_vae_archive.get();
        }
        haven_diff::VaeDecodeOptions vopts;
        vopts.scale_factor = 0.3611f;
        vopts.shift_factor = 0.1159f;
        vopts.tile_size = tile_sz;
        vae = haven_diff::AutoencoderKlDecoder::create_auto(*vae_ar, *base_backend, err, vopts);
        vae_kind = "Flux-16ch-AutoencoderKL";
        if (!vae) { std::cerr << "Error creating Flux 16ch VAE decoder (pass --vae <ae.safetensors>): " << err << "\n"; return 1; }
        if (!init_image_path.empty()) {
            vae_enc = haven_diff::AutoencoderKlEncoder::create_auto(*vae_ar, *base_backend, err, vopts.scale_factor, vopts.shift_factor);
            if (!vae_enc) { std::cerr << "Error creating Flux VAE encoder: " << err << "\n"; return 1; }
        }
    } else {
        auto tok = std::make_shared<haven_diff::ClipBpeTokenizer>();
        if (!bpe_path.empty()) {
            if (!tok->load_from_merges_file(bpe_path, err)) {
                std::cerr << "Error loading BPE merges (" << bpe_path << "): " << err << "\n";
                return 1;
            }
        } else {
            std::cerr << "Warning: No CLIP merges.txt found; pass --bpe <path> for proper English tokenization.\n";
        }
        tok_info = "CLIP-BPE(vocab=" + std::to_string(tok->vocab_size()) + ")";

        text_enc = haven_diff::ClipConditioningEncoder::create_from_archive(*archive, *active_backend, tok, err);
        if (!text_enc) {
            std::cerr << "Error creating CLIP encoder: " << err << "\n";
            return 1;
        }

        denoiser = haven_diff::UnetDenoiser::create_auto(*archive, *active_backend, err);
        if (!denoiser) {
            std::cerr << "Error creating UNet denoiser: " << err << "\n";
            return 1;
        }

        if (!taesd_path.empty()) {
            ext_vae_archive = haven_diff::WeightArchive::open(taesd_path, err);
            if (!ext_vae_archive) {
                std::cerr << "Error opening TAESD: " << err << "\n";
                return 1;
            }
            vae = haven_diff::TaesdDecoder::create_auto(*ext_vae_archive, *base_backend, err);
            vae_kind = "TAESD";
        } else if (!vae_path.empty()) {
            ext_vae_archive = haven_diff::WeightArchive::open(vae_path, err);
            if (!ext_vae_archive) {
                std::cerr << "Error opening external VAE: " << err << "\n";
                return 1;
            }
            haven_diff::VaeDecodeOptions vopts;
            vopts.scale_factor = (denoiser->family() == haven_diff::ModelFamily::Sdxl) ? 0.13025f : 0.18215f;
            vopts.tile_size = tile_sz;
            vae = haven_diff::AutoencoderKlDecoder::create_auto(*ext_vae_archive, *base_backend, err, vopts);
            vae_kind = "AutoencoderKL(external)";
        } else {
            haven_diff::VaeDecodeOptions vopts;
            vopts.scale_factor = (denoiser->family() == haven_diff::ModelFamily::Sdxl) ? 0.13025f : 0.18215f;
            vopts.tile_size = tile_sz;
            vae = haven_diff::AutoencoderKlDecoder::create_auto(*archive, *base_backend, err, vopts);
        }

        if (!vae) {
            std::cerr << "Error creating VAE decoder: " << err << "\n";
            return 1;
        }

        if (!init_image_path.empty()) {
            const float sf = (denoiser->family() == haven_diff::ModelFamily::Sdxl) ? 0.13025f : 0.18215f;
            const haven_diff::WeightArchive& enc_src = (!vae_path.empty() && ext_vae_archive) ? *ext_vae_archive : *archive;
            vae_enc = haven_diff::AutoencoderKlEncoder::create_auto(enc_src, *base_backend, err, sf);
            if (!vae_enc) {
                std::cerr << "Error creating VAE encoder for img2img: " << err << "\n";
                return 1;
            }
        }
    }

    if (use_autocap) {
        const auto plan = haven_diff::plan_native_resolution(denoiser->family(), width, height);
        if (plan.was_capped) {
            std::cout << "  AutoCap    : " << width << "x" << height << " -> " << plan.width << "x" << plan.height << "\n";
            width = plan.width;
            height = plan.height;
        }
    }

    const bool seed_was_random = (seed_arg < 0);
    const uint64_t seed = seed_was_random
        ? haven_diff::generate_random_seed()
        : static_cast<uint64_t>(seed_arg);

    const char* mode_label = init_image_path.empty()
        ? "txt2img"
        : (mask_image_path.empty() ? "img2img" : "inpaint");
    std::cout << "haven-diff-cli 0.7.0 | Clean-Room " << mode_label << " | Backend=" << active_backend->name() << "\n"
              << "  Checkpoint : " << model_path << " (" << haven_diff::model_family_name(denoiser->family()) << ")\n"
              << "  Tokenizer  : " << tok_info << "\n";
    if (lora_stack.adapter_count() > 0) {
        std::cout << "  LoRA Stack : " << lora_stack.adapter_count() << " adapter(s), "
                  << lora_stack.total_delta_count() << " live deltas matched\n";
    }
    std::cout << "  VAE        : " << vae_kind << (vae_enc ? " + Encoder" : "") << " (tile=" << tile_sz << ")\n"
              << "  Params     : " << width << "x" << height << ", steps=" << steps
              << ", cfg=" << cfg << ", sampler=" << sampler_label(sampler)
              << ", seed=" << seed << (seed_was_random ? " (random)" : "");
    if (!init_image_path.empty()) {
        std::cout << ", strength=" << strength;
    }
    std::cout << "\n"
              << "  Prompt     : \"" << prompt << "\"\n";

    haven_diff::DiffusionSession session(std::move(text_enc), std::move(denoiser), std::move(vae), std::move(vae_enc));

    haven_diff::GenerationRequest req;
    req.prompt = prompt;
    req.negative_prompt = neg_prompt;
    req.width = width;
    req.height = height;
    req.steps = steps;
    req.cfg_scale = cfg;
    req.flow_shift = flow_shift;
    req.guidance = guidance;
    req.strength = strength;
    req.seed = seed;
    req.sampler = sampler;

    if (!init_image_path.empty()) {
        if (!haven_diff::load_image_auto(init_image_path, req.init_image, err)) {
            std::cerr << "Error loading --init-image: " << err << "\n";
            return 1;
        }
        std::cout << "  Init Image : " << init_image_path << " (" << req.init_image.width << "x" << req.init_image.height << ")\n";
    }
    if (!mask_image_path.empty()) {
        if (!haven_diff::load_image_auto(mask_image_path, req.mask_image, err)) {
            std::cerr << "Error loading --mask: " << err << "\n";
            return 1;
        }
        std::cout << "  Mask Image : " << mask_image_path << " (" << req.mask_image.width << "x" << req.mask_image.height << ")\n";
    }

    auto step_t0 = Clock::now();
    req.on_progress = [&](const haven_diff::GenerationProgress& p) {
        const auto now = Clock::now();
        if (p.step > 0) {
            const double sec = std::chrono::duration<double>(now - step_t0).count();
            std::cout << std::fixed << std::setprecision(2)
                      << "  [Step " << p.step << "/" << p.total_steps << "] done in " << sec << "s";
            if (p.step < p.total_steps) {
                std::cout << " -> next t=" << p.timestep << " sigma=" << p.sigma;
            }
            std::cout << "\n" << std::flush;
        } else {
            std::cout << std::fixed << std::setprecision(2)
                      << "  [Step 0/" << p.total_steps << "] starting t=" << p.timestep << " sigma=" << p.sigma
                      << "\n" << std::flush;
        }
        step_t0 = now;
        return true;
    };

    haven_diff::ImageRgb8 img;
    if (!session.generate(req, img, err)) {
        std::cerr << "Generation failed: " << err << "\n";
        return 1;
    }

    const bool saved = ends_with_ci(out_path, ".png")
        ? haven_diff::save_png(out_path, img, err)
        : haven_diff::save_ppm(out_path, img, err);
    if (!saved) {
        std::cerr << "Failed saving output image: " << err << "\n";
        return 1;
    }

    const double total_sec = std::chrono::duration<double>(Clock::now() - t_total).count();
    std::cout << std::fixed << std::setprecision(2)
              << "Done! Wrote " << img.width << "x" << img.height << " RGB8 -> " << out_path
              << " in " << total_sec << "s\n";
    return 0;
}

int run_upscale(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];
    float scale = 2.0f;
    std::string esrgan_path;
    int tile_sz = 128;
    bool dehalo = true;

    for (int i = 4; i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--no-dehalo") { dehalo = false; continue; }
        if (opt == "--dehalo") { dehalo = true; continue; }
        if (i + 1 >= argc) break;
        if (opt == "--scale") scale = std::strtof(argv[++i], nullptr);
        else if (opt == "--esrgan") esrgan_path = argv[++i];
        else if (opt == "--tile") tile_sz = std::atoi(argv[++i]);
    }
    scale = std::clamp(scale, 0.25f, 4.0f);

    std::string err;
    haven_diff::ImageRgb8 src;
    if (!haven_diff::load_image_auto(in_path, src, err)) {
        std::cerr << "Error loading input image: " << err << "\n";
        return 1;
    }

    const int target_w = std::max(1, static_cast<int>(std::lround(src.width * scale)));
    const int target_h = std::max(1, static_cast<int>(std::lround(src.height * scale)));
    const auto t0 = Clock::now();
    haven_diff::ImageRgb8 dst;
    std::string method = "Mitchell-Netravali";

    if (!esrgan_path.empty()) {
        auto ar = haven_diff::WeightArchive::open(esrgan_path, err);
        if (!ar) {
            std::cerr << "Error opening ESRGAN weights: " << err << "\n";
            return 1;
        }
        auto backend = haven_diff::create_cpu_backend();
        auto up = haven_diff::EsrganUpscaler::create_auto(*ar, *backend, err);
        if (!up) {
            std::cerr << "Error initializing ESRGAN upscaler: " << err << "\n";
            return 1;
        }
        if (!up->upscale(src, dst, err, tile_sz, 12, dehalo)) {
            std::cerr << "ESRGAN upscale failed: " << err << "\n";
            return 1;
        }
        if (dst.width != target_w || dst.height != target_h) {
            dst = haven_diff::resize_mitchell_rgb8(dst, target_w, target_h);
        }
        method = "ESRGAN-RRDBNet(" + std::to_string(up->scale()) + "x)";
    } else {
        dst = haven_diff::resize_mitchell_rgb8(src, target_w, target_h);
        if (dehalo) {
            haven_diff::apply_dehalo_rgb8(dst, 0.25f, 6.0f);
        }
    }

    const bool saved = ends_with_ci(out_path, ".png")
        ? haven_diff::save_png(out_path, dst, err)
        : haven_diff::save_ppm(out_path, dst, err);
    if (!saved) {
        std::cerr << "Error saving upscaled image: " << err << "\n";
        return 1;
    }

    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(1)
              << "Upscaled (" << method << (dehalo ? " + DeHalo" : "") << "): "
              << src.width << "x" << src.height << " -> " << dst.width << "x" << dst.height
              << " in " << ms << " ms -> " << out_path << "\n";
    return 0;
}

int run_parity(int argc, char** argv) {
    const std::string path_a = argv[2];
    const std::string path_b = argv[3];
    double min_cos = 0.995;
    for (int i = 4; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--min-cosine") min_cos = std::strtod(argv[++i], nullptr);
    }

    std::string err;
    haven_diff::ImageRgb8 a, b;
    if (!haven_diff::load_image_auto(path_a, a, err) || !haven_diff::load_image_auto(path_b, b, err)) {
        std::cerr << "Error loading parity images: " << err << "\n";
        return 1;
    }
    const auto m = haven_diff::compute_image_parity(a, b);
    if (!m.valid) {
        std::cerr << "Parity failed: dimension mismatch (" << a.width << "x" << a.height
                  << " vs " << b.width << "x" << b.height << ")\n";
        return 1;
    }
    const bool pass = (m.cosine >= min_cos);
    std::cout << std::fixed << std::setprecision(4)
              << "Golden Parity Report (" << a.width << "x" << a.height << ")\n"
              << "  Image A    : " << path_a << "\n"
              << "  Image B    : " << path_b << "\n"
              << "  Cosine     : " << m.cosine << " (gate >= " << min_cos << " -> " << (pass ? "PASS" : "FAIL") << ")\n"
              << "  SSIM       : " << m.ssim << "\n"
              << "  PSNR       : " << std::setprecision(2) << m.psnr_db << " dB\n"
              << "  MSE        : " << m.mse << " | MaxAbsDiff=" << m.max_abs_diff << "/255\n";
    return pass ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "haven-diff-cli v0.7.0 (clean-room C++20)\n"
                  << "Usage:\n"
                  << "  haven-diff-cli --version | --license\n"
                  << "  haven-diff-cli --bench\n"
                  << "  haven-diff-cli --inspect <path-to-safetensors-or-gguf>\n"
                  << "  haven-diff-cli --hmb-search <vault.hmb> \"<query>\"\n"
                  << "  haven-diff-cli --parity <ref.png|ppm> <cand.png|ppm> [--min-cosine 0.995]\n"
                  << "  haven-diff-cli --encode-clip <checkpoint> \"<prompt>\" [--bpe <merges.txt>]\n"
                  << "  haven-diff-cli --decode-vae <vae-or-checkpoint> <out.png|out.ppm> [--lat-size 16] [--seed 42] [--tile 64]\n"
                  << "  haven-diff-cli --upscale <in.png|ppm> <out.png|ppm> [--scale 2] [--esrgan <model.safetensors>] [--tile 128] [--dehalo|--no-dehalo]\n"
                  << "  haven-diff-cli --txt2img <checkpoint> \"<prompt>\" <out.png|out.ppm> [options]\n"
                  << "    options: --neg \"...\" --bpe <merges.txt> --vae <vae> --taesd <taesd> --t5 <t5> --clip <clip_l> --spiece <spiece.model> --tokenizer <tok.json>\n"
                  << "             --lora <path>:<strength> (repeatable) --init-image <in.png|ppm> --mask <mask.png|ppm> --strength 0.75\n"
                  << "             --width 512 --height 512 --autocap --steps 6 --cfg 1.5 --guidance 3.5 --flow-shift 3.0\n"
                  << "             --sampler lcm|euler|euler_trailing|euler_a|dpmpp2m|flow|flow_heun --seed -1 --tile 64\n";
        return 0;
    }

    const std::string arg1 = argv[1];
    if (arg1 == "--version" || arg1 == "-v") {
        auto backend = haven_diff::create_cpu_backend();
        std::cout << "haven-diff-cli 0.7.0 | Backend=" << backend->name()
                  << " | AVX2=" << (haven_diff::compute::has_avx2_runtime() ? "yes" : "no") << "\n";
        return 0;
    }
    if (arg1 == "--license") {
        std::cout << "Haven Diffusion (haven-diff-cli v0.7.0)\n"
                  << "Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.\n"
                  << "SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial\n"
                  << "Multi-licensed under:\n"
                  << "  1. GNU Affero General Public License v3.0 (AGPLv3) — LICENSE\n"
                  << "  2. Haven Diffusion Commercial License — COMMERCIAL_LICENSE.md\n"
                  << "  3. Haven Diffusion Resell, Marketplace & OEM License — RESELL_COMMERCIAL_LICENSE.md\n"
                  << "Images you generate and checkpoints you supply are always 100% yours.\n"
                  << "Repository: https://github.com/ssfdre38/haven-diffusion\n";
        return 0;
    }

    if (arg1 == "--bench") return run_benchmarks();
    if (arg1 == "--parity" && argc >= 4) return run_parity(argc, argv);
    if (arg1 == "--encode-clip" && argc >= 4) return run_encode_clip(argc, argv);
    if (arg1 == "--decode-vae" && argc >= 4) return run_decode_vae(argc, argv);
    if (arg1 == "--upscale" && argc >= 4) return run_upscale(argc, argv);
    if (arg1 == "--txt2img" && argc >= 5) return run_txt2img(argc, argv);

    if (arg1 == "--hmb-search" && argc >= 4) {
        haven_diff::HavenMemoryVault vault;
        std::string err;
        if (!vault.load_from_file(argv[2], err)) {
            std::cerr << "Error loading HMB vault: " << err << "\n";
            return 1;
        }
        std::cout << "HMB Vault  : " << argv[2] << " (" << vault.count() << " memories, dim=" << vault.embedding_dim() << ")\n";
        const auto hits = vault.search_top_k(argv[3], 5, 0.10f);
        for (const auto& h : hits) {
            std::cout << std::fixed << std::setprecision(3)
                      << "  [" << h.anchor->id << "] [" << h.anchor->category << "] (score=" << h.score
                      << ") " << h.anchor->concept_name << ": " << h.anchor->text_content << "\n";
        }
        return 0;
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
