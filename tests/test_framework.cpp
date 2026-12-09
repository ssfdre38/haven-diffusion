#include "haven_diff/compute.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/scheduler.hpp"
#include "haven_diff/tensor.hpp"
#include "haven_diff/weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

void test_tensor_and_dtype() {
    haven_diff::TensorBuffer buf(haven_diff::DType::F32, {2, 3, 4});
    check(reinterpret_cast<uintptr_t>(buf.raw_data()) % 64 == 0, "TensorBuffer must be 64-byte aligned");
    check(buf.shape().numel() == 24, "Unexpected element count");
    check(buf.byte_size() == 96, "Unexpected F32 byte size");
    check(haven_diff::dtype_storage_bytes(haven_diff::DType::IQ4_XS, 256) == 136, "IQ4_XS block size mismatch");

    buf.f32_data()[5] = 3.25f;
    auto v = buf.view("latent");
    check(v.valid() && near(v.as<float>()[5], 3.25f), "TensorView read failed");
}

void test_compute_kernels() {
    // 1. F16 & BF16 batch conversions (exercises SIMD paths when AVX2/F16C enabled)
    std::vector<float> src = {-2.5f, -0.25f, 0.0f, 0.5f, 1.0f, 3.125f, 12.0f, -7.5f, 0.125f, 42.0f};
    std::vector<uint16_t> h16(src.size()), b16(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        h16[i] = haven_diff::compute::f32_to_f16(src[i]);
        b16[i] = haven_diff::compute::f32_to_bf16(src[i]);
    }
    std::vector<float> dec16(src.size()), decbf(src.size());
    haven_diff::compute::convert_f16_to_f32(h16.data(), dec16.data(), src.size());
    haven_diff::compute::convert_bf16_to_f32(b16.data(), decbf.data(), src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        check(near(dec16[i], src[i], 1e-2f), "F16 round-trip mismatch");
        check(near(decbf[i], src[i], 5e-2f), "BF16 round-trip mismatch");
    }

    // 2. Matmul non-8-multiple K=11 to exercise AVX2 + scalar tail
    constexpr size_t M = 3, K = 11, N = 5;
    std::vector<float> A(M * K), Bt(N * K), Bn(K * N), C1(M * N), C2(M * N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = static_cast<float>((i % 7) - 3) * 0.25f;
    for (size_t n = 0; n < N; ++n) {
        for (size_t k = 0; k < K; ++k) {
            const float val = static_cast<float>((n + k) % 5) * 0.5f - 1.0f;
            Bt[n * K + k] = val;
            Bn[k * N + n] = val;
        }
    }
    haven_diff::compute::matmul_f32(A.data(), Bt.data(), C1.data(), M, N, K, true);
    haven_diff::compute::matmul_f32(A.data(), Bn.data(), C2.data(), M, N, K, false);
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t k = 0; k < K; ++k) ref += A[m * K + k] * Bt[n * K + k];
            check(near(C1[m * N + n], ref, 1e-4f), "matmul B_transposed mismatch");
            check(near(C2[m * N + n], ref, 1e-4f), "matmul non-transposed mismatch");
        }
    }

    // 3. Conv2D 1x3x3 -> 1x3x3 padding=1 all-ones box kernel + bias
    std::vector<float> img(9, 1.0f);
    std::vector<float> kern(9, 1.0f);
    float bias = 0.5f;
    std::vector<float> conv_out(9, 0.0f);
    haven_diff::compute::conv2d_nchw_f32(img.data(), kern.data(), &bias, conv_out.data(), 1, 3, 3, 1, 3, 3, 1, 1);
    check(near(conv_out[0], 4.5f), "Conv2D corner mismatch");
    check(near(conv_out[1], 6.5f), "Conv2D edge mismatch");
    check(near(conv_out[4], 9.5f), "Conv2D center mismatch");

    // 4. GroupNorm [C=2, H=1, W=2], 1 group -> exact mean 0, std 1 before affine
    std::vector<float> gn = {1.0f, 3.0f, 5.0f, 7.0f};
    haven_diff::compute::group_norm_f32(gn.data(), nullptr, nullptr, 2, 1, 2, 1, 1e-6f, false);
    float mean = 0.0f;
    for (float v : gn) mean += v;
    mean /= 4.0f;
    check(near(mean, 0.0f, 1e-4f), "GroupNorm zero-mean invariant failed");
}

void test_safetensors_mmap() {
    const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_model.safetensors";
    {
        const std::string header =
            "{\"__metadata__\":{\"arch\":\"sdxl\"},"
            "\"conditioner.embedders.0.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
        const uint64_t hlen = static_cast<uint64_t>(header.size());
        std::ofstream f(tmp, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        const float vals[4] = {1.5f, -2.5f, 3.5f, -4.5f};
        f.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    std::string err;
    auto archive = haven_diff::WeightArchive::open(tmp.string(), err);
    check(archive != nullptr, err.c_str());
    check(archive->format() == haven_diff::ArchiveFormat::Safetensors, "Format should be Safetensors");
    check(haven_diff::detect_model_family(*archive) == haven_diff::ModelFamily::Sdxl, "SDXL detection failed");
    auto tv = archive->find_tensor("conditioner.embedders.0.weight");
    check(tv.has_value() && tv->valid() && tv->numel() == 4, "Tensor lookup failed");
    check(near(tv->as<float>()[0], 1.5f) && near(tv->as<float>()[3], -4.5f), "Mapped float values wrong");
    archive.reset();
    std::filesystem::remove(tmp);
}

void test_gguf_mmap() {
    const auto tmp = std::filesystem::temp_directory_path() / "haven_diff_test_flux.gguf";
    {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        write_bytes_u32(buf, 3); // version
        write_bytes_u64(buf, 1); // tensor_count
        write_bytes_u64(buf, 1); // kv_count

        write_gguf_string(buf, "general.architecture");
        write_bytes_u32(buf, 8); // string type
        write_gguf_string(buf, "flux");

        write_gguf_string(buf, "double_blocks.0.img_attn.qkv.weight");
        write_bytes_u32(buf, 2); // n_dims
        write_bytes_u64(buf, 2); // dim0 (inner)
        write_bytes_u64(buf, 3); // dim1 (outer)
        write_bytes_u32(buf, 0); // F32
        write_bytes_u64(buf, 0); // rel_offset

        while ((buf.size() % 32) != 0) buf.push_back(0);
        const float vals[6] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f};
        const auto* raw = reinterpret_cast<const uint8_t*>(vals);
        buf.insert(buf.end(), raw, raw + sizeof(vals));

        std::ofstream f(tmp, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    std::string err;
    auto archive = haven_diff::WeightArchive::open(tmp.string(), err);
    check(archive != nullptr, err.c_str());
    check(archive->format() == haven_diff::ArchiveFormat::Gguf && archive->format_version() == 3, "GGUF v3 expected");
    check(haven_diff::detect_model_family(*archive) == haven_diff::ModelFamily::FluxDiT, "Flux detection failed");
    auto tv = archive->find_tensor("double_blocks.0.img_attn.qkv.weight");
    check(tv.has_value() && tv->shape.dims == std::vector<int64_t>({3, 2}), "GGUF shape order mismatch");
    check(near(tv->as<float>()[0], 10.0f) && near(tv->as<float>()[5], 60.0f), "GGUF tensor payload mismatch");
    archive.reset();
    std::filesystem::remove(tmp);
}

struct MockTextEncoder final : public haven_diff::ITextEncoder {
    bool encode(const std::string&, haven_diff::Conditioning& out, std::string&) override {
        out.context = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 4});
        out.pooled = haven_diff::TensorBuffer(haven_diff::DType::F32, {1, 4});
        return true;
    }
};

struct ConstantTargetDenoiser final : public haven_diff::IDenoiser {
    explicit ConstantTargetDenoiser(std::vector<float> initial_noise)
        : initial_noise_(std::move(initial_noise)) {}

    haven_diff::ModelFamily family() const noexcept override { return haven_diff::ModelFamily::FluxDiT; }
    int latent_channels() const noexcept override { return 4; }
    int spatial_compression() const noexcept override { return 8; }

    bool predict(const haven_diff::TensorBuffer&,
                 double,
                 const haven_diff::Conditioning&,
                 haven_diff::TensorBuffer& out,
                 std::string&) override {
        float* dst = out.f32_data();
        for (size_t i = 0; i < initial_noise_.size(); ++i) {
            // Rectified Flow velocity v = x_1 - x_0; choosing x_0 = 0.25 => v = eps - 0.25
            dst[i] = initial_noise_[i] - 0.25f;
        }
        return true;
    }

    std::vector<float> initial_noise_;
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

void test_scheduler_and_pipeline() {
    haven_diff::GenerationRequest req;
    req.width = 16;
    req.height = 16;
    req.steps = 4;
    req.seed = 12345;
    req.sampler = haven_diff::SamplerKind::RectifiedFlow;

    // Precompute identical RNG noise for exact rectified flow analytical convergence to x0 = 0.25
    haven_diff::DeterministicRng ref_rng(req.seed);
    std::vector<float> eps(4 * 2 * 2);
    ref_rng.fill_normal_f32(eps.data(), eps.size());

    haven_diff::DiffusionSession session(
        std::make_unique<MockTextEncoder>(),
        std::make_unique<ConstantTargetDenoiser>(eps),
        std::make_unique<IdentityVae>());

    haven_diff::ImageRgb8 img;
    std::string err;
    check(session.generate(req, img, err), err.c_str());
    check(img.valid() && img.width == 2 && img.height == 2, "Decoded dimensions wrong");
    // 0.25 * 255 = 63.75 -> 64
    check(img.pixels[0] >= 63 && img.pixels[0] <= 65, "RectifiedFlow convergence mismatch");

    const auto tmp_ppm = std::filesystem::temp_directory_path() / "haven_diff_test_out.ppm";
    check(haven_diff::save_ppm(tmp_ppm.string(), img, err), err.c_str());
    check(std::filesystem::file_size(tmp_ppm) > 10, "PPM output empty");
    std::filesystem::remove(tmp_ppm);
}

} // namespace

int main() {
    try {
        test_tensor_and_dtype();
        test_compute_kernels();
        test_safetensors_mmap();
        test_gguf_mmap();
        test_scheduler_and_pipeline();
        std::cout << "ALL 5 CLEAN-ROOM HAVEN-DIFFUSION FRAMEWORK TESTS PASSED (AVX2="
                  << (haven_diff::compute::has_avx2_runtime() ? "ON" : "OFF") << ")\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "TEST FAILED: " << ex.what() << "\n";
        return 1;
    }
}
