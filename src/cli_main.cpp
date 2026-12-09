#include "haven_diff/compute.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/weights.hpp"

#include <iostream>
#include <string>

namespace {

const char* family_label(haven_diff::ModelFamily f) noexcept {
    switch (f) {
        case haven_diff::ModelFamily::Sdxl: return "SDXL";
        case haven_diff::ModelFamily::FluxDiT: return "Flux/DiT";
        default: return "Unknown";
    }
}

const char* format_label(haven_diff::ArchiveFormat f) noexcept {
    switch (f) {
        case haven_diff::ArchiveFormat::Safetensors: return "Safetensors";
        case haven_diff::ArchiveFormat::Gguf: return "GGUF";
        default: return "Unknown";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "haven-diff-cli v0.1.0 (clean-room C++20)\n"
                  << "Usage:\n"
                  << "  haven-diff-cli --version\n"
                  << "  haven-diff-cli --inspect <path-to-safetensors-or-gguf>\n";
        return 0;
    }

    const std::string arg1 = argv[1];
    if (arg1 == "--version") {
        std::cout << "haven-diff-cli 0.1.0 | AVX2="
                  << (haven_diff::compute::has_avx2_runtime() ? "yes" : "no") << "\n";
        return 0;
    }

    if (arg1 == "--inspect" && argc >= 3) {
        std::string err;
        auto archive = haven_diff::WeightArchive::open(argv[2], err);
        if (!archive) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        std::cout << "File       : " << argv[2] << "\n"
                  << "Format     : " << format_label(archive->format())
                  << (archive->format_version() ? " v" + std::to_string(archive->format_version()) : "") << "\n"
                  << "Size Bytes : " << archive->file_size() << "\n"
                  << "Tensors    : " << archive->tensor_count() << "\n"
                  << "Family     : " << family_label(haven_diff::detect_model_family(*archive)) << "\n";

        const auto& entries = archive->entries();
        const size_t preview = entries.size() < 5 ? entries.size() : 5;
        for (size_t i = 0; i < preview; ++i) {
            std::cout << "  [" << i << "] " << entries[i].name
                      << " (" << haven_diff::dtype_name(entries[i].dtype)
                      << ", " << entries[i].byte_length << " bytes)\n";
        }
        return 0;
    }

    std::cerr << "Unknown or incomplete arguments. Run without args for usage.\n";
    return 1;
}
