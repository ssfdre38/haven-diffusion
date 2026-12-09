# haven-diffusion Clean-Room Roadmap

Sovereign, zero-dependency ISO C++20 diffusion engine by **Barrer Software (`ssfdre38`)**, built completely from scratch (no `ggml`, no `stable-diffusion.cpp`, no `llama.cpp`) alongside [`haven-cpp`](../haven-cpp).

> **Bridge Rule**: Keep [`../haven-diffusion`](../haven-diffusion) running untouched until Phase 3 passes parity benchmarks so existing bots and WebUI workflows never go down mid-build.

---

## Phase 0 — Clean-Room Foundation & Zero-Copy I/O *(Scaffolded)*
- **Repo & Toolchain**: CMake (`>=3.20`) + ISO C++20 (`LLVM-MinGW clang++` / `MSVC` / `g++`), AVX2/FMA/F16C, OpenMP, `ctest`.
- **Tensor Substrate**: `haven_diff::TensorView` / `TensorBuffer` with `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `IQ4_XS` dtype metadata and strided views.
- **Zero-Copy Mapped Weights**: Native Win32 `CreateFileMappingW` / POSIX `mmap` loader (`MappedFile`) + clean-room `Safetensors` JSON-header parser + binary `GGUF v3` parser.
- **Core Math & Schedulers**: AVX2/FMA-ready `matmul_f32`, `im2col` + `conv2d_f32`, fused `group_norm_silu_f32`, `softmax_f32`, deterministic Gaussian latent generator, and `Euler` / `LCM` / `RectifiedFlow` schedulers.

## Phase 1 — High-Throughput Compute Kernels & Quantization
- **Winograd & Blocked Conv2d**: 3x3 Winograd / 8-wide AVX2 FMA micro-kernels for `F16`/`BF16` -> `F32` UNet & VAE convolutions without generic graph interpreter overhead.
- **Tiled Flash Self/Cross-Attention**: Online softmax FlashAttention kernel avoiding $O(N^2)$ attention score materialization on `1024x1024` SDXL / Flux latents.
- **Native Quantized Dequant-GEMM**: Direct fused `IQ4_XS` / `Q4_K` / `Q8_0` dot-product kernels (following `haven-cpp` numeric parity discipline) + optional OpenBLAS / CUDA / Cloud TPU PJRT `libtpu.so` StableHLO backend (`HAVEN_ENABLE_TPU`).

## Phase 2 — Tokenizers & Conditioning Encoders
- **CLIP BPE Tokenizer + Transformer**: Pure C++ CLIP-ViT-L/14 and OpenCLIP-ViT-bigG/14 encoders (`hidden_states`, `pooled_output`, weight/emphasis `(token:1.2)` parsing).
- **T5-XXL SentencePiece + Embedder**: Clean SentencePiece encoder for Flux/SD3 flow models with optional quantized/mmap storage so embeddings stay fast on 6-core workstation CPUs.
- **Clean CFG + Aspect Discipline**: Proper guidance scaling (`cfg`, negative embedding normalization, and native-bucket constraints so SDXL/Flux never stretch into multi-limb artifacts).

## Phase 3 — First-Class Diffusion Architectures & Samplers
- **SDXL Engine (Primary Target 1)**: Full UNet (`down_blocks`, `mid_block`, `up_blocks`, timestep/add_embeds, cross-attention) + AutoencoderKL (tiled GroupNorm VAE decoder + TAESD fast latent preview).
- **Flux / Rectified Flow DiT (Primary Target 2)**: Dual-stream & single-stream MMDiT blocks with 2D axial RoPE and flow-matching ODE solver (`Euler`, `Heun`).
- **Samplers & Pipelines**: `Euler`, `Euler_a`, `DPM++ 2M Karras`, `LCM`, `RectifiedFlow`, `txt2img`, `img2img`, inpainting mask blend, and live non-destructive **LoRA delta merging**.
- **Native Haven Capabilities**: Built-in `RegionalPredictor` (`spatial_blend` sub-tile isolation with no concept bleed) and C++ tiled ESRGAN (`x2`/`x4`) upscaler + de-halo post-filter.
- **Golden Parity Harness**: Automated PSNR/SSIM & per-layer cosine checks (`>= 0.995`) against reference Python/Diffusers outputs before promoting models.

## Phase 4 — Sovereign Server, Haven NB API & Native WebUI
- **`haven-diff-server`**: Clean HTTP server exposing `/v1/images/generations`, `/v1/nb/plan`, `/v1/nb/generate`, `/api/upscale`, `/api/telemetry`, SSE job progress, and gallery management.
- **Embedded Haven Diffusion Studio WebUI**: Branded **haven-diffusion** single-file Vue frontend (`Concept B` obsidian + ember spark mark) compiled straight into C++ with zero `stable-diffusion.cpp` or `sdcpp` UI baggage.
- **Desktop Cutover**: Once SDXL + Flux generate faster with cleaner output than upstream `sd-server`, update `Start_Web_UI.bat` and point Discord `[IMAGE_SD]` directly at `haven-diff-server`.
