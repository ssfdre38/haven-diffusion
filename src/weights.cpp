// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/weights.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <sstream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace haven_diff {

MappedFile::~MappedFile() {
#ifdef _WIN32
    if (data_) UnmapViewOfFile(data_);
    if (mapping_handle_) CloseHandle(static_cast<HANDLE>(mapping_handle_));
    if (file_handle_ && file_handle_ != INVALID_HANDLE_VALUE) CloseHandle(static_cast<HANDLE>(file_handle_));
#else
    if (data_ && size_ > 0) munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) close(fd_);
#endif
    data_ = nullptr;
    size_ = 0;
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_),
      path_(std::move(other.path_))
#ifdef _WIN32
      , file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
      , fd_(other.fd_)
#endif
{
    other.data_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        this->~MappedFile();
        new (this) MappedFile(std::move(other));
    }
    return *this;
}

std::unique_ptr<MappedFile> MappedFile::open(const std::string& path, std::string& error) {
    auto mf = std::make_unique<MappedFile>();
    mf->path_ = path;

#ifdef _WIN32
    const int wide_len = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wide_len <= 0) {
        error = "Invalid UTF-8 file path";
        return nullptr;
    }
    std::wstring wpath(static_cast<size_t>(wide_len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide_len);

    HANDLE hFile = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        error = "Failed to open file: " + path;
        return nullptr;
    }
    mf->file_handle_ = hFile;

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(hFile, &fsize) || fsize.QuadPart <= 0) {
        error = "File is empty or unreadable: " + path;
        return nullptr;
    }
    mf->size_ = static_cast<size_t>(fsize.QuadPart);

    HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        error = "CreateFileMappingW failed for: " + path;
        return nullptr;
    }
    mf->mapping_handle_ = hMap;

    const void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        error = "MapViewOfFile failed for: " + path;
        return nullptr;
    }
    mf->data_ = static_cast<const uint8_t*>(view);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error = "Failed to open file: " + path;
        return nullptr;
    }
    mf->fd_ = fd;

    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        error = "File is empty or unreadable: " + path;
        return nullptr;
    }
    mf->size_ = static_cast<size_t>(st.st_size);

    void* view = mmap(nullptr, mf->size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        error = "mmap failed for: " + path;
        return nullptr;
    }
    mf->data_ = static_cast<const uint8_t*>(view);
#endif

    return mf;
}

namespace {

DType parse_safetensors_dtype(const std::string& s) {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "F64") return DType::F64;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "I16") return DType::I16;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    if (s == "BOOL") return DType::Bool;
    return DType::Unknown;
}

DType map_gguf_dtype(uint32_t id) {
    // Public GGUF v2/v3 tensor type enum IDs
    switch (id) {
        case 0: return DType::F32;
        case 1: return DType::F16;
        case 2: return DType::Q4_0;
        case 3: return DType::Q4_1;
        case 6: return DType::Q5_0;
        case 7: return DType::Q5_1;
        case 8: return DType::Q8_0;
        case 9: return DType::Q8_1;
        case 10: return DType::Q2_K;
        case 11: return DType::Q3_K;
        case 12: return DType::Q4_K;
        case 13: return DType::Q5_K;
        case 14: return DType::Q6_K;
        case 20: return DType::IQ4_NL;
        case 23: return DType::IQ4_XS;
        case 24: return DType::I8;
        case 25: return DType::I16;
        case 26: return DType::I32;
        case 27: return DType::I64;
        case 28: return DType::F64;
        case 30: return DType::BF16;
        default: return DType::Unknown;
    }
}

struct JsonScanner {
    const char* data;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\n' || data[pos] == '\r')) {
            ++pos;
        }
    }

    bool consume(char ch) {
        skip_ws();
        if (pos < len && data[pos] == ch) {
            ++pos;
            return true;
        }
        return false;
    }

    bool peek(char& out) {
        skip_ws();
        if (pos >= len) return false;
        out = data[pos];
        return true;
    }

    bool parse_string(std::string& out) {
        if (!consume('"')) return false;
        out.clear();
        while (pos < len) {
            char c = data[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                char esc = data[pos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (pos + 4 > len) return false;
                        pos += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos >= len || !std::isdigit(static_cast<unsigned char>(data[pos]))) return false;
        uint64_t v = 0;
        while (pos < len && std::isdigit(static_cast<unsigned char>(data[pos]))) {
            const uint64_t digit = static_cast<uint64_t>(data[pos] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) return false;
            v = v * 10ULL + digit;
            ++pos;
        }
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        char c = 0;
        if (!peek(c)) return false;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        const size_t start = pos;
        while (pos < len && !std::isspace(static_cast<unsigned char>(data[pos])) &&
               data[pos] != ',' && data[pos] != '}' && data[pos] != ']') {
            ++pos;
        }
        return pos > start;
    }
};

struct BinReader {
    const uint8_t* ptr;
    size_t len;
    size_t pos = 0;

    bool read_raw(void* dst, size_t n) {
        if (n > len || pos > len - n) return false;
        std::memcpy(dst, ptr + pos, n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_val(T& out) {
        return read_raw(&out, sizeof(T));
    }

    bool read_string(std::string& out) {
        uint64_t slen = 0;
        if (!read_val(slen) || slen > (64ULL * 1024ULL * 1024ULL) ||
            static_cast<size_t>(slen) > len - pos) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(ptr + pos), static_cast<size_t>(slen));
        pos += static_cast<size_t>(slen);
        return true;
    }

    bool skip_gguf_value(uint32_t vtype, std::string* scalar_text = nullptr, int depth = 0) {
        if (depth > 16) return false;
        switch (vtype) {
            case 0: { uint8_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 1: { int8_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 2: { uint16_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 3: { int16_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 4: { uint32_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 5: { int32_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 6: { float v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 7: { uint8_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = v ? "true" : "false"; return true; }
            case 8: { std::string s; if (!read_string(s)) return false; if (scalar_text) *scalar_text = std::move(s); return true; }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!read_val(elem_type) || !read_val(count) || count > 16'000'000ULL) return false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_gguf_value(elem_type, nullptr, depth + 1)) return false;
                }
                if (scalar_text) *scalar_text = "[array:" + std::to_string(count) + "]";
                return true;
            }
            case 10: { uint64_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 11: { int64_t v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            case 12: { double v = 0; if (!read_val(v)) return false; if (scalar_text) *scalar_text = std::to_string(v); return true; }
            default: return false;
        }
    }
};

} // namespace

std::unique_ptr<WeightArchive> WeightArchive::open(const std::string& path, std::string& error) {
    auto mf = MappedFile::open(path, error);
    if (!mf) return nullptr;

    auto archive = std::make_unique<WeightArchive>();
    archive->mapped_ = std::move(mf);

    if (archive->mapped_->size() >= 4 &&
        std::memcmp(archive->mapped_->data(), "GGUF", 4) == 0) {
        archive->format_ = ArchiveFormat::Gguf;
        if (!parse_gguf(*archive, error)) return nullptr;
        return archive;
    }

    archive->format_ = ArchiveFormat::Safetensors;
    if (!parse_safetensors(*archive, error)) return nullptr;
    return archive;
}

bool WeightArchive::parse_safetensors(WeightArchive& archive, std::string& error) {
    const uint8_t* raw = archive.mapped_->data();
    const size_t total_size = archive.mapped_->size();
    if (total_size < 10) {
        error = "Safetensors file too small";
        return false;
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, raw, sizeof(uint64_t));
    if (header_len == 0 || header_len > 512ULL * 1024ULL * 1024ULL ||
        header_len > total_size - 8ULL) {
        error = "Invalid Safetensors header length";
        return false;
    }

    const size_t data_base = static_cast<size_t>(8ULL + header_len);
    JsonScanner js{reinterpret_cast<const char*>(raw + 8), static_cast<size_t>(header_len)};

    if (!js.consume('{')) {
        error = "Safetensors header must be a JSON object";
        return false;
    }
    if (js.consume('}')) return true;

    while (true) {
        std::string key;
        if (!js.parse_string(key) || !js.consume(':')) {
            error = "Malformed Safetensors key";
            return false;
        }

        if (key == "__metadata__") {
            if (!js.consume('{')) {
                error = "Malformed __metadata__ object";
                return false;
            }
            if (!js.consume('}')) {
                while (true) {
                    std::string mk, mv;
                    if (!js.parse_string(mk) || !js.consume(':')) {
                        error = "Malformed __metadata__ key/colon";
                        return false;
                    }
                    char next = 0;
                    if (js.peek(next) && next == '"') {
                        if (!js.parse_string(mv)) {
                            error = "Malformed __metadata__ string value for " + mk;
                            return false;
                        }
                        archive.metadata_[mk] = mv;
                    } else if (!js.skip_value()) {
                        error = "Malformed __metadata__ value for " + mk;
                        return false;
                    }
                    if (js.consume('}')) break;
                    if (!js.consume(',')) {
                        error = "Expected ',' in __metadata__ object";
                        return false;
                    }
                }
            }
        } else {
            if (!js.consume('{')) {
                error = "Expected tensor descriptor object for " + key;
                return false;
            }
            WeightTensorEntry entry;
            entry.name = key;
            uint64_t start_off = 0, end_off = 0;
            bool has_offsets = false;
            bool has_shape = false;

            if (!js.consume('}')) {
                while (true) {
                    std::string field;
                    if (!js.parse_string(field) || !js.consume(':')) {
                        error = "Malformed tensor field in " + key;
                        return false;
                    }
                    if (field == "dtype") {
                        std::string ds;
                        if (!js.parse_string(ds)) {
                            error = "Invalid dtype string for " + key;
                            return false;
                        }
                        entry.dtype = parse_safetensors_dtype(ds);
                    } else if (field == "shape") {
                        if (!js.consume('[')) {
                            error = "Expected '[' for shape in " + key;
                            return false;
                        }
                        has_shape = true;
                        if (!js.consume(']')) {
                            while (true) {
                                uint64_t dim = 0;
                                if (!js.parse_u64(dim)) {
                                    error = "Invalid shape dimension for " + key;
                                    return false;
                                }
                                entry.shape.push_back(static_cast<int64_t>(dim));
                                if (js.consume(']')) break;
                                if (!js.consume(',')) {
                                    error = "Expected ',' in shape array for " + key;
                                    return false;
                                }
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (!js.consume('[') || !js.parse_u64(start_off) || !js.consume(',') ||
                            !js.parse_u64(end_off) || !js.consume(']')) {
                            error = "Invalid data_offsets for " + key;
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!js.skip_value()) {
                            error = "Failed to skip unknown field '" + field + "' in " + key;
                            return false;
                        }
                    }
                    if (js.consume('}')) break;
                    if (!js.consume(',')) {
                        error = "Expected ',' in tensor descriptor for " + key;
                        return false;
                    }
                }
            }

            if (!has_offsets || end_off < start_off ||
                end_off > static_cast<uint64_t>(total_size - data_base)) {
                error = "Out-of-bounds tensor offsets for " + key;
                return false;
            }
            entry.file_offset = static_cast<size_t>(data_base + start_off);
            entry.byte_length = static_cast<size_t>(end_off - start_off);
            entry.is_scalar = (has_shape && entry.shape.empty() && entry.byte_length > 0);

            archive.index_by_name_[entry.name] = archive.entries_.size();
            archive.entries_.push_back(std::move(entry));
        }

        if (js.consume('}')) break;
        if (!js.consume(',')) {
            error = "Malformed separator in Safetensors header";
            return false;
        }
    }

    return true;
}

bool WeightArchive::parse_gguf(WeightArchive& archive, std::string& error) {
    BinReader br{archive.mapped_->data(), archive.mapped_->size()};

    uint8_t magic[4]{};
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!br.read_raw(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !br.read_val(version) || version < 2 || version > 3 ||
        !br.read_val(tensor_count) || !br.read_val(kv_count)) {
        error = "Invalid GGUF header";
        return false;
    }
    if (tensor_count > 1'000'000ULL || kv_count > 1'000'000ULL) {
        error = "Unreasonable GGUF counts";
        return false;
    }
    archive.version_ = version;

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        std::string text;
        if (!br.read_string(key) || !br.read_val(vtype) || !br.skip_gguf_value(vtype, &text)) {
            error = "Corrupt GGUF metadata entry";
            return false;
        }
        if (key == "general.alignment") {
            const unsigned long long parsed = std::strtoull(text.c_str(), nullptr, 10);
            if (parsed >= 1 && (parsed & (parsed - 1)) == 0) {
                alignment = parsed;
            }
        }
        archive.metadata_[std::move(key)] = std::move(text);
    }

    struct PendingTensor {
        WeightTensorEntry entry;
        uint64_t rel_offset = 0;
    };
    std::vector<PendingTensor> pending;
    pending.reserve(static_cast<size_t>(tensor_count));

    for (uint64_t i = 0; i < tensor_count; ++i) {
        PendingTensor pt;
        uint32_t n_dims = 0;
        if (!br.read_string(pt.entry.name) || !br.read_val(n_dims) || n_dims > 8) {
            error = "Corrupt GGUF tensor info";
            return false;
        }
        pt.entry.shape.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!br.read_val(dim)) {
                error = "Truncated GGUF tensor shape for " + pt.entry.name;
                return false;
            }
            pt.entry.shape[n_dims - 1 - d] = static_cast<int64_t>(dim); // GGUF stores innermost-first
        }
        uint32_t raw_type = 0;
        if (!br.read_val(raw_type) || !br.read_val(pt.rel_offset)) {
            error = "Truncated GGUF tensor metadata for " + pt.entry.name;
            return false;
        }
        pt.entry.raw_type_id = raw_type;
        pt.entry.dtype = map_gguf_dtype(raw_type);
        pt.entry.is_scalar = (n_dims == 0);
        pt.entry.byte_length = dtype_tensor_bytes(pt.entry.dtype, pt.entry.shape, pt.entry.is_scalar);
        pending.push_back(std::move(pt));
    }

    const size_t data_base = static_cast<size_t>(((br.pos + alignment - 1) / alignment) * alignment);
    if (data_base > archive.mapped_->size()) {
        error = "GGUF data section exceeds file size";
        return false;
    }

    const uint64_t remaining = static_cast<uint64_t>(archive.mapped_->size() - data_base);
    for (auto& pt : pending) {
        if (pt.rel_offset > remaining ||
            static_cast<uint64_t>(pt.entry.byte_length) > remaining - pt.rel_offset) {
            error = "GGUF tensor exceeds file size: " + pt.entry.name;
            return false;
        }
        pt.entry.file_offset = static_cast<size_t>(static_cast<uint64_t>(data_base) + pt.rel_offset);
        archive.index_by_name_[pt.entry.name] = archive.entries_.size();
        archive.entries_.push_back(std::move(pt.entry));
    }

    return true;
}

std::optional<TensorView> WeightArchive::find_tensor(const std::string& name) const noexcept {
    auto it = index_by_name_.find(name);
    if (it == index_by_name_.end() || !mapped_) return std::nullopt;
    const auto& entry = entries_[it->second];
    return TensorView{
        mapped_->data() + entry.file_offset,
        entry.byte_length,
        entry.dtype,
        entry.is_scalar ? TensorShape::make_scalar() : TensorShape::make_contiguous(entry.shape),
        entry.name
    };
}

std::map<DType, size_t> WeightArchive::dtype_counts() const {
    std::map<DType, size_t> counts;
    for (const auto& e : entries_) {
        counts[e.dtype]++;
    }
    return counts;
}

} // namespace haven_diff
