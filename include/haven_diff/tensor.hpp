// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace haven_diff {

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    F64 = 3,
    F8_E4M3 = 4,
    F8_E5M2 = 5,
    I8 = 6,
    U8 = 7,
    I16 = 8,
    I32 = 9,
    I64 = 10,
    Bool = 11,

    // Standard block-quantized weight formats
    Q4_0 = 20,
    Q4_1 = 21,
    Q5_0 = 22,
    Q5_1 = 23,
    Q8_0 = 24,
    Q8_1 = 25,
    Q2_K = 26,
    Q3_K = 27,
    Q4_K = 28,
    Q5_K = 29,
    Q6_K = 30,
    IQ4_NL = 31,
    IQ4_XS = 32,

    Unknown = 255,
};

const char* dtype_name(DType dtype) noexcept;
bool dtype_is_quantized(DType dtype) noexcept;
size_t dtype_block_elements(DType dtype) noexcept;
size_t dtype_block_bytes(DType dtype) noexcept;
size_t dtype_storage_bytes(DType dtype, size_t num_elements) noexcept;
size_t dtype_tensor_bytes(DType dtype, const std::vector<int64_t>& dims, bool is_scalar = false) noexcept;

struct TensorShape {
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    bool scalar = false;

    static TensorShape make_contiguous(std::vector<int64_t> shape_dims);
    static TensorShape make_scalar() noexcept;
    int64_t numel() const noexcept;
    bool is_contiguous() const noexcept;
};

struct TensorView {
    const uint8_t* data = nullptr;
    size_t byte_size = 0;
    DType dtype = DType::F32;
    TensorShape shape;
    std::string name;

    template <typename T>
    const T* as() const noexcept {
        return reinterpret_cast<const T*>(data);
    }

    int64_t numel() const noexcept { return shape.numel(); }
    bool valid() const noexcept { return data != nullptr; }
};

class TensorBuffer {
public:
    TensorBuffer() = default;
    TensorBuffer(DType dtype, std::vector<int64_t> dims);
    ~TensorBuffer();

    TensorBuffer(const TensorBuffer&) = delete;
    TensorBuffer& operator=(const TensorBuffer&) = delete;
    TensorBuffer(TensorBuffer&& other) noexcept;
    TensorBuffer& operator=(TensorBuffer&& other) noexcept;

    uint8_t* raw_data() noexcept { return data_; }
    const uint8_t* raw_data() const noexcept { return data_; }
    size_t byte_size() const noexcept { return byte_size_; }
    DType dtype() const noexcept { return dtype_; }
    const TensorShape& shape() const noexcept { return shape_; }

    float* f32_data() noexcept { return reinterpret_cast<float*>(data_); }
    const float* f32_data() const noexcept { return reinterpret_cast<const float*>(data_); }

    TensorView view(const std::string& name = "") const noexcept;
    void zero_fill() noexcept;

private:
    uint8_t* data_ = nullptr;
    size_t byte_size_ = 0;
    DType dtype_ = DType::F32;
    TensorShape shape_;
};

} // namespace haven_diff
