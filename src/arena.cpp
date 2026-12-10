// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/arena.hpp"

#include <algorithm>
#include <cstdlib>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace haven_diff {

namespace {

uint8_t* aligned_alloc_64(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const size_t rounded = ((bytes + 63u) / 64u) * 64u;
#ifdef _WIN32
    return static_cast<uint8_t*>(_aligned_malloc(rounded, 64));
#else
    return static_cast<uint8_t*>(std::aligned_alloc(64, rounded));
#endif
}

void aligned_free_64(uint8_t* ptr) noexcept {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

size_t align_up(size_t value, size_t alignment) noexcept {
    const size_t a = alignment < 64u ? 64u : alignment;
    return (value + (a - 1u)) & ~(a - 1u);
}

} // namespace

ScratchArena::ScratchArena(size_t initial_bytes) {
    if (initial_bytes > 0) {
        add_slab(initial_bytes);
    }
}

ScratchArena::~ScratchArena() {
    release_all();
}

ScratchArena::ScratchArena(ScratchArena&& other) noexcept
    : slabs_(std::move(other.slabs_)),
      active_slab_(other.active_slab_),
      total_used_(other.total_used_),
      peak_used_(other.peak_used_) {
    other.active_slab_ = 0;
    other.total_used_ = 0;
    other.peak_used_ = 0;
}

ScratchArena& ScratchArena::operator=(ScratchArena&& other) noexcept {
    if (this != &other) {
        release_all();
        slabs_ = std::move(other.slabs_);
        active_slab_ = other.active_slab_;
        total_used_ = other.total_used_;
        peak_used_ = other.peak_used_;
        other.active_slab_ = 0;
        other.total_used_ = 0;
        other.peak_used_ = 0;
    }
    return *this;
}

void ScratchArena::release_all() noexcept {
    for (auto& s : slabs_) {
        aligned_free_64(s.ptr);
        s.ptr = nullptr;
        s.capacity = 0;
        s.used = 0;
    }
    slabs_.clear();
    active_slab_ = 0;
    total_used_ = 0;
}

bool ScratchArena::add_slab(size_t min_bytes) {
    const size_t prev_cap = slabs_.empty() ? 0 : slabs_.back().capacity;
    const size_t target = std::max(min_bytes, std::max(static_cast<size_t>(1024u * 1024u), prev_cap * 2u));
    const size_t cap = align_up(target, 64);
    uint8_t* mem = aligned_alloc_64(cap);
    if (!mem) return false;
    slabs_.push_back(Slab{mem, cap, 0});
    active_slab_ = slabs_.size() - 1;
    return true;
}

void ScratchArena::reserve(size_t bytes) {
    if (bytes == 0) return;
    if (total_used_ == 0 && capacity_bytes() < bytes) {
        release_all();
        add_slab(bytes);
    } else if (slabs_.empty()) {
        add_slab(bytes);
    }
}

uint8_t* ScratchArena::allocate_bytes(size_t bytes, size_t alignment) {
    if (bytes == 0) return nullptr;
    const size_t eff_align = std::max(alignment, static_cast<size_t>(64));

    while (active_slab_ < slabs_.size()) {
        Slab& s = slabs_[active_slab_];
        const size_t aligned_off = align_up(s.used, eff_align);
        if (aligned_off <= s.capacity && bytes <= s.capacity - aligned_off) {
            uint8_t* out = s.ptr + aligned_off;
            const size_t delta = (aligned_off + bytes) - s.used;
            s.used = aligned_off + bytes;
            total_used_ += delta;
            if (total_used_ > peak_used_) peak_used_ = total_used_;
            return out;
        }
        ++active_slab_;
    }

    if (!add_slab(bytes + eff_align)) {
        return nullptr;
    }

    Slab& s = slabs_[active_slab_];
    const size_t aligned_off = align_up(s.used, eff_align);
    uint8_t* out = s.ptr + aligned_off;
    s.used = aligned_off + bytes;
    total_used_ += s.used;
    if (total_used_ > peak_used_) peak_used_ = total_used_;
    return out;
}

ScratchArena::Mark ScratchArena::mark() const noexcept {
    if (slabs_.empty()) return Mark{0, 0, 0};
    const size_t idx = std::min(active_slab_, slabs_.size() - 1);
    return Mark{idx, slabs_[idx].used, total_used_};
}

void ScratchArena::rewind(Mark m) noexcept {
    if (slabs_.empty()) {
        active_slab_ = 0;
        total_used_ = 0;
        return;
    }
    const size_t clamped_idx = std::min(m.slab_index, slabs_.size() - 1);
    for (size_t i = clamped_idx + 1; i < slabs_.size(); ++i) {
        slabs_[i].used = 0;
    }
    slabs_[clamped_idx].used = std::min(m.slab_offset, slabs_[clamped_idx].capacity);
    active_slab_ = clamped_idx;
    total_used_ = m.total_used;
}

void ScratchArena::reset(bool consolidate) {
    if (consolidate && slabs_.size() > 1 && peak_used_ > 0) {
        const size_t target = peak_used_;
        release_all();
        add_slab(target);
        return;
    }
    for (auto& s : slabs_) {
        s.used = 0;
    }
    active_slab_ = 0;
    total_used_ = 0;
}

size_t ScratchArena::capacity_bytes() const noexcept {
    size_t cap = 0;
    for (const auto& s : slabs_) cap += s.capacity;
    return cap;
}

} // namespace haven_diff
