// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/tensor.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace haven_diff {

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    static std::unique_ptr<MappedFile> open(const std::string& path, std::string& error);

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    std::string path_;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

enum class ArchiveFormat : uint8_t {
    Unknown = 0,
    Safetensors = 1,
    Gguf = 2,
};

struct WeightTensorEntry {
    std::string name;
    DType dtype = DType::Unknown;
    uint32_t raw_type_id = 0;
    std::vector<int64_t> shape;
    bool is_scalar = false;
    size_t file_offset = 0;
    size_t byte_length = 0;
};

class WeightArchive {
public:
    static std::unique_ptr<WeightArchive> open(const std::string& path, std::string& error);

    ArchiveFormat format() const noexcept { return format_; }
    uint32_t format_version() const noexcept { return version_; }
    size_t file_size() const noexcept { return mapped_ ? mapped_->size() : 0; }
    size_t tensor_count() const noexcept { return entries_.size(); }

    const std::unordered_map<std::string, std::string>& metadata() const noexcept { return metadata_; }
    const std::vector<WeightTensorEntry>& entries() const noexcept { return entries_; }

    std::optional<TensorView> find_tensor(const std::string& name) const noexcept;
    std::map<DType, size_t> dtype_counts() const;

private:
    static bool parse_safetensors(WeightArchive& archive, std::string& error);
    static bool parse_gguf(WeightArchive& archive, std::string& error);

    ArchiveFormat format_ = ArchiveFormat::Unknown;
    uint32_t version_ = 0;
    std::unique_ptr<MappedFile> mapped_;
    std::unordered_map<std::string, std::string> metadata_;
    std::vector<WeightTensorEntry> entries_;
    std::unordered_map<std::string, size_t> index_by_name_;
};

} // namespace haven_diff
