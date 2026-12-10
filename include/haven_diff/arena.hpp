// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace haven_diff {

/// 64-byte aligned, slab-backed bump allocator for zero-malloc hot paths.
/// Pointers remain valid until the owning mark is rewound or the arena is reset.
class ScratchArena {
public:
    struct Mark {
        size_t slab_index = 0;
        size_t slab_offset = 0;
        size_t total_used = 0;
    };

    explicit ScratchArena(size_t initial_bytes = 0);
    ~ScratchArena();

    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;
    ScratchArena(ScratchArena&& other) noexcept;
    ScratchArena& operator=(ScratchArena&& other) noexcept;

    /// Pre-reserves a single contiguous slab if capacity is smaller than bytes.
    void reserve(size_t bytes);

    /// Allocates aligned raw memory; returns nullptr if bytes == 0 or allocation fails.
    uint8_t* allocate_bytes(size_t bytes, size_t alignment = 64);

    template <typename T>
    T* allocate(size_t count, size_t alignment = 64) {
        if (count == 0) return nullptr;
        return reinterpret_cast<T*>(allocate_bytes(count * sizeof(T), alignment));
    }

    template <typename T>
    T* allocate_zeroed(size_t count, size_t alignment = 64) {
        T* ptr = allocate<T>(count, alignment);
        if (ptr) {
            std::memset(ptr, 0, count * sizeof(T));
        }
        return ptr;
    }

    Mark mark() const noexcept;
    void rewind(Mark m) noexcept;

    /// Resets used offset to 0; optionally consolidates multiple slabs into one peak-sized slab.
    void reset(bool consolidate = true);

    size_t used_bytes() const noexcept { return total_used_; }
    size_t peak_bytes() const noexcept { return peak_used_; }
    size_t capacity_bytes() const noexcept;
    size_t slab_count() const noexcept { return slabs_.size(); }

private:
    struct Slab {
        uint8_t* ptr = nullptr;
        size_t capacity = 0;
        size_t used = 0;
    };

    void release_all() noexcept;
    bool add_slab(size_t min_bytes);

    std::vector<Slab> slabs_;
    size_t active_slab_ = 0;
    size_t total_used_ = 0;
    size_t peak_used_ = 0;
};

class ScopedScratch {
public:
    explicit ScopedScratch(ScratchArena& arena) noexcept
        : arena_(&arena), mark_(arena.mark()) {}

    ~ScopedScratch() noexcept {
        if (arena_) arena_->rewind(mark_);
    }

    ScopedScratch(const ScopedScratch&) = delete;
    ScopedScratch& operator=(const ScopedScratch&) = delete;

private:
    ScratchArena* arena_;
    ScratchArena::Mark mark_;
};

} // namespace haven_diff
