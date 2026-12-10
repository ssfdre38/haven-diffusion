// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/tensor.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace haven_diff {

const char* dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::F64: return "F64";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::I16: return "I16";
        case DType::I32: return "I32";
        case DType::I64: return "I64";
        case DType::Bool: return "BOOL";
        case DType::Q4_0: return "Q4_0";
        case DType::Q4_1: return "Q4_1";
        case DType::Q5_0: return "Q5_0";
        case DType::Q5_1: return "Q5_1";
        case DType::Q8_0: return "Q8_0";
        case DType::Q8_1: return "Q8_1";
        case DType::Q2_K: return "Q2_K";
        case DType::Q3_K: return "Q3_K";
        case DType::Q4_K: return "Q4_K";
        case DType::Q5_K: return "Q5_K";
        case DType::Q6_K: return "Q6_K";
        case DType::IQ4_NL: return "IQ4_NL";
        case DType::IQ4_XS: return "IQ4_XS";
        default: return "UNKNOWN";
    }
}

bool dtype_is_quantized(DType dtype) noexcept {
    switch (dtype) {
        case DType::Q4_0:
        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::Q8_0:
        case DType::Q8_1:
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::IQ4_NL:
        case DType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

size_t dtype_block_elements(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:
        case DType::F64:
        case DType::F8_E4M3:
        case DType::F8_E5M2:
        case DType::I8:
        case DType::U8:
        case DType::I16:
        case DType::I32:
        case DType::I64:
        case DType::Bool:
            return 1;
        case DType::Q4_0:
        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::Q8_0:
        case DType::Q8_1:
        case DType::IQ4_NL:
            return 32;
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::IQ4_XS:
            return 256;
        default:
            return 0;
    }
}

size_t dtype_block_bytes(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:
        case DType::I32: return 4;
        case DType::F16:
        case DType::BF16:
        case DType::I16: return 2;
        case DType::F64:
        case DType::I64: return 8;
        case DType::F8_E4M3:
        case DType::F8_E5M2:
        case DType::I8:
        case DType::U8:
        case DType::Bool: return 1;
        case DType::Q4_0: return 18;
        case DType::Q4_1: return 20;
        case DType::Q5_0: return 22;
        case DType::Q5_1: return 24;
        case DType::Q8_0: return 34;
        case DType::Q8_1: return 36;
        case DType::Q2_K: return 84;
        case DType::Q3_K: return 110;
        case DType::Q4_K: return 144;
        case DType::Q5_K: return 176;
        case DType::Q6_K: return 210;
        case DType::IQ4_NL: return 18;
        case DType::IQ4_XS: return 136;
        default: return 0;
    }
}

size_t dtype_storage_bytes(DType dtype, size_t num_elements) noexcept {
    const size_t blk_el = dtype_block_elements(dtype);
    const size_t blk_sz = dtype_block_bytes(dtype);
    if (blk_el == 0 || blk_sz == 0 || num_elements == 0) return 0;
    const size_t n_blocks = (num_elements + blk_el - 1) / blk_el;
    if (n_blocks > std::numeric_limits<size_t>::max() / blk_sz) return 0;
    return n_blocks * blk_sz;
}

size_t dtype_tensor_bytes(DType dtype, const std::vector<int64_t>& dims, bool is_scalar) noexcept {
    const size_t blk_el = dtype_block_elements(dtype);
    const size_t blk_sz = dtype_block_bytes(dtype);
    if (blk_el == 0 || blk_sz == 0) return 0;
    if (dims.empty()) {
        return is_scalar ? dtype_storage_bytes(dtype, 1) : 0;
    }

    size_t rows = 1;
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        if (dims[i] <= 0) return 0;
        const size_t d = static_cast<size_t>(dims[i]);
        if (rows > std::numeric_limits<size_t>::max() / d) return 0;
        rows *= d;
    }
    if (dims.back() <= 0) return 0;
    const size_t inner = static_cast<size_t>(dims.back());
    const size_t row_blocks = (inner + blk_el - 1) / blk_el;
    if (row_blocks > std::numeric_limits<size_t>::max() / blk_sz) return 0;
    const size_t row_bytes = row_blocks * blk_sz;
    if (rows > std::numeric_limits<size_t>::max() / row_bytes) return 0;
    return rows * row_bytes;
}

TensorShape TensorShape::make_contiguous(std::vector<int64_t> shape_dims) {
    TensorShape s;
    s.dims = std::move(shape_dims);
    s.strides.resize(s.dims.size(), 1);
    s.scalar = false;
    int64_t stride = 1;
    for (size_t i = s.dims.size(); i-- > 0;) {
        s.strides[i] = stride;
        stride *= (s.dims[i] > 0 ? s.dims[i] : 1);
    }
    return s;
}

TensorShape TensorShape::make_scalar() noexcept {
    TensorShape s;
    s.scalar = true;
    return s;
}

int64_t TensorShape::numel() const noexcept {
    if (dims.empty()) return scalar ? 1 : 0;
    int64_t total = 1;
    for (int64_t d : dims) {
        if (d <= 0) return 0;
        total *= d;
    }
    return total;
}

bool TensorShape::is_contiguous() const noexcept {
    if (dims.size() != strides.size()) return false;
    int64_t expected = 1;
    for (size_t i = dims.size(); i-- > 0;) {
        if (strides[i] != expected) return false;
        expected *= (dims[i] > 0 ? dims[i] : 1);
    }
    return true;
}

namespace {

uint8_t* alloc_aligned(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return static_cast<uint8_t*>(_aligned_malloc(bytes, 64));
#else
    const size_t rounded = ((bytes + 63) / 64) * 64;
    return static_cast<uint8_t*>(std::aligned_alloc(64, rounded));
#endif
}

void free_aligned(uint8_t* ptr) noexcept {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

TensorBuffer::TensorBuffer(DType dtype, std::vector<int64_t> dims)
    : dtype_(dtype), shape_(TensorShape::make_contiguous(std::move(dims))) {
    const int64_t count = shape_.numel();
    if (count > 0) {
        byte_size_ = dtype_tensor_bytes(dtype_, shape_.dims, shape_.scalar);
        data_ = alloc_aligned(byte_size_);
        zero_fill();
    }
}

TensorBuffer::~TensorBuffer() {
    free_aligned(data_);
    data_ = nullptr;
    byte_size_ = 0;
}

TensorBuffer::TensorBuffer(TensorBuffer&& other) noexcept
    : data_(other.data_), byte_size_(other.byte_size_), dtype_(other.dtype_), shape_(std::move(other.shape_)) {
    other.data_ = nullptr;
    other.byte_size_ = 0;
}

TensorBuffer& TensorBuffer::operator=(TensorBuffer&& other) noexcept {
    if (this != &other) {
        free_aligned(data_);
        data_ = other.data_;
        byte_size_ = other.byte_size_;
        dtype_ = other.dtype_;
        shape_ = std::move(other.shape_);
        other.data_ = nullptr;
        other.byte_size_ = 0;
    }
    return *this;
}

TensorView TensorBuffer::view(const std::string& name) const noexcept {
    return TensorView{data_, byte_size_, dtype_, shape_, name};
}

void TensorBuffer::zero_fill() noexcept {
    if (data_ && byte_size_ > 0) {
        std::memset(data_, 0, byte_size_);
    }
}

} // namespace haven_diff
