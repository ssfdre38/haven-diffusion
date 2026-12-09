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
    I8 = 3,
    U8 = 4,
    Q8_0 = 5,
    Q4_K = 6,
    IQ4_XS = 7,
    Unknown = 255,
};

const char* dtype_name(DType dtype) noexcept;
bool dtype_is_quantized(DType dtype) noexcept;
size_t dtype_storage_bytes(DType dtype, size_t num_elements) noexcept;

struct TensorShape {
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;

    static TensorShape make_contiguous(std::vector<int64_t> shape_dims);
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
