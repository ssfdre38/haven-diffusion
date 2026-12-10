// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include "haven_diff/arena.hpp"
#include "haven_diff/backend.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/tokenizer.hpp"
#include "haven_diff/weights.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace haven_diff {

enum class ClipVariant : uint8_t {
    ClipL = 0,        // HuggingFace / OpenAI CLIP-ViT-L/14 (QuickGELU, separate q/k/v)
    OpenClipBigG = 1, // OpenCLIP-ViT-bigG/14 (GELU, fused in_proj QKV, text_projection)
};

struct ClipModelConfig {
    ClipVariant variant = ClipVariant::ClipL;
    std::string prefix;
    int vocab_size = 49408;
    int max_position = 77;
    int hidden_size = 768;
    int intermediate_size = 3072;
    int num_heads = 12;
    int num_layers = 12;
    int clip_skip = 1;           // 1 = last layer, 2 = penultimate layer
    bool apply_final_ln = true;  // SD1.5: true; SDXL hidden_states: false
    int pad_token_id = -1;       // -1 => eos_token_id (CLIP-L), 0 => OpenCLIP-bigG
    float layer_norm_eps = 1e-5f;
};

struct ClipForwardOutput {
    TensorBuffer hidden_states; // [seq_len, hidden_size] F32
    TensorBuffer pooled;        // [1, hidden_size] F32 (empty if no text_projection / not requested)
};

/// Pure clean-room CLIP / OpenCLIP Transformer text encoder backed by IDiffBackend and zero-copy WeightArchive.
class ClipTextModel {
public:
    ClipTextModel(const WeightArchive& archive,
                  IDiffBackend& backend,
                  ClipModelConfig config);

    /// Auto-detects CLIP-L or OpenCLIP-bigG weights inside `archive` (merged checkpoint or standalone file).
    static std::unique_ptr<ClipTextModel> create_auto(const WeightArchive& archive,
                                                      IDiffBackend& backend,
                                                      ClipVariant preferred,
                                                      std::string& error,
                                                      int clip_skip = -1);

    const ClipModelConfig& config() const noexcept { return cfg_; }

    /// Runs the CLIP Transformer over a single framed TokenChunk (length <= max_position).
    bool forward(const TokenChunk& chunk,
                 ClipForwardOutput& out,
                 std::string& error,
                 bool compute_pooled = false,
                 ScratchArena* arena = nullptr) const;

private:
    bool lookup_embeddings(const std::vector<int32_t>& ids,
                           float* dst_hidden,
                           std::string& error) const;

    const WeightArchive* archive_;
    IDiffBackend* backend_;
    ClipModelConfig cfg_;
};

/// Unified ITextEncoder supporting SD1.5 single CLIP-L and SDXL dual CLIP-L + OpenCLIP-bigG.
class ClipConditioningEncoder final : public ITextEncoder {
public:
    ClipConditioningEncoder(std::shared_ptr<ClipBpeTokenizer> tokenizer,
                            std::unique_ptr<ClipTextModel> clip_l,
                            std::unique_ptr<ClipTextModel> clip_g = nullptr);

    static std::unique_ptr<ClipConditioningEncoder> create_from_archive(
        const WeightArchive& archive,
        IDiffBackend& backend,
        std::shared_ptr<ClipBpeTokenizer> tokenizer,
        std::string& error);

    bool is_sdxl_dual() const noexcept { return clip_l_ != nullptr && clip_g_ != nullptr; }
    int output_dim() const noexcept;

    bool encode(const std::string& prompt,
                Conditioning& out,
                std::string& error) override;

private:
    std::shared_ptr<ClipBpeTokenizer> tokenizer_;
    std::unique_ptr<ClipTextModel> clip_l_;
    std::unique_ptr<ClipTextModel> clip_g_;
    ScratchArena arena_;
};

} // namespace haven_diff
