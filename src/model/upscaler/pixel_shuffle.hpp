#ifndef __SD_MODEL_UPSCALER_PIXEL_SHUFFLE_HPP__
#define __SD_MODEL_UPSCALER_PIXEL_SHUFFLE_HPP__

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"

namespace sd::upscaling {
    /**
     * Spatial-to-depth inverse transpose matching torch.nn.PixelShuffle(r).
     * Input x has ggml shape [w, h, c*r*r, n]; output has shape [w*r, h*r, c, n].
     */
    inline ggml_tensor* pixel_shuffle(ggml_context* ctx, ggml_tensor* x, int r) {
        if (r <= 1) {
            return x;
        }
        const int64_t w = x->ne[0];
        const int64_t h = x->ne[1];
        const int64_t c = x->ne[2] / (r * r);
        const int64_t n = x->ne[3];
        x               = ggml_reshape_4d(ctx, x, w, h, r, r * c * n);       // [n*c*r, r(sy), h, w] -> sx in ne[2]
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // [n*c*r, h, w, r(sx)]
        x               = ggml_reshape_4d(ctx, x, r * w, h, r, c * n);       // [n*c, r(sy), h, w*r]
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));  // [n*c, h, r(sy), w*r]
        return ggml_reshape_4d(ctx, x, r * w, r * h, c, n);
    }

    /**
     * Spatial-to-channel packing matching torch.nn.PixelUnshuffle(r).
     * Input x has ggml shape [w_out*r, h_out*r, c, n]; output has shape [w_out, h_out, c*r*r, n].
     */
    inline ggml_tensor* pixel_unshuffle(ggml_context* ctx, ggml_tensor* x, int r) {
        if (r <= 1) {
            return x;
        }
        GGML_ASSERT(x->ne[0] % r == 0 && x->ne[1] % r == 0);
        const int64_t w_out = x->ne[0] / r;
        const int64_t h_out = x->ne[1] / r;
        const int64_t c     = x->ne[2];
        const int64_t n     = x->ne[3];
        // Move r(sy) behind h_out, then move r(sx) behind (w_out, h_out) so channel order is (c, sy, sx).
        x = ggml_reshape_4d(ctx, x, w_out * r, r, h_out, c * n);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx, x, r, w_out, h_out, r * c * n);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        return ggml_reshape_4d(ctx, x, w_out, h_out, c * r * r, n);
    }

    /**
     * Replicate-pads the right/bottom edges of x so its spatial dimensions become multiples of align.
     */
    inline ggml_tensor* pad_to_multiple_replicate(GGMLRunnerContext* runner_ctx, ggml_tensor* x, int align) {
        if (align <= 1) {
            return x;
        }
        const int64_t w     = x->ne[0];
        const int64_t h     = x->ne[1];
        const int64_t pad_w = (align - (w % align)) % align;
        const int64_t pad_h = (align - (h % align)) % align;
        if (pad_w > 0) {
            auto edge_col = ggml_ext_slice(runner_ctx, x, 0, w - 1, w);
            for (int64_t i = 0; i < pad_w; ++i) {
                x = ggml_concat(runner_ctx->ggml_ctx, x, edge_col, 0);
            }
        }
        if (pad_h > 0) {
            auto edge_row = ggml_ext_slice(runner_ctx, x, 1, x->ne[1] - 1, x->ne[1]);
            for (int64_t i = 0; i < pad_h; ++i) {
                x = ggml_concat(runner_ctx->ggml_ctx, x, edge_row, 1);
            }
        }
        return x;
    }
}  // namespace sd::upscaling

#endif  // __SD_MODEL_UPSCALER_PIXEL_SHUFFLE_HPP__
