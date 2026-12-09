#include "haven_diff/tensor.hpp"

#include <cstdlib>
#include <cstring>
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
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::Q8_0: return "Q8_0";
        case DType::Q4_K: return "Q4_K";
        case DType::IQ4_XS: return "IQ4_XS";
        default: return "UNKNOWN";
    }
}

bool dtype_is_quantized(DType dtype) noexcept {
    return dtype == DType::Q8_0 || dtype == DType::Q4_K || dtype == DType::IQ4_XS;
}

size_t dtype_storage_bytes(DType dtype, size_t num_elements) noexcept {
    switch (dtype) {
        case DType::F32: return num_elements * 4;
        case DType::F16:
        case DType::BF16: return num_elements * 2;
        case DType::I8:
        case DType::U8: return num_elements;
        case DType::Q8_0: return ((num_elements + 31) / 32) * 34;
        case DType::Q4_K: return ((num_elements + 255) / 256) * 144;
        case DType::IQ4_XS: return ((num_elements + 255) / 256) * 136;
        default: return 0;
    }
}

TensorShape TensorShape::make_contiguous(std::vector<int64_t> shape_dims) {
    TensorShape s;
    s.dims = std::move(shape_dims);
    s.strides.resize(s.dims.size(), 1);
    int64_t stride = 1;
    for (size_t i = s.dims.size(); i-- > 0;) {
        s.strides[i] = stride;
        stride *= (s.dims[i] > 0 ? s.dims[i] : 1);
    }
    return s;
}

int64_t TensorShape::numel() const noexcept {
    if (dims.empty()) return 0;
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
        byte_size_ = dtype_storage_bytes(dtype_, static_cast<size_t>(count));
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
