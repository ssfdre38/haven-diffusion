# haven-diffusion Clean-Room Roadmap

Sovereign, zero-dependency ISO C++20 diffusion engine by **Barrer Software (`ssfdre38`)**, built completely from scratch (no `ggml`, no `stable-diffusion.cpp`, no `llama.cpp`) as a standalone inference runtime alongside [`haven-cpp`](../haven-cpp) and [`diffusion-forge`](../diffusion-forge).

> **Bridge Rule**: Keep [`../haven-diffusion`](../haven-diffusion) running untouched until Phase 3 passes parity benchmarks so existing bots and WebUI workflows never go down mid-build.

---

## Phase 0 — Clean-Room Foundation & Zero-Copy I/O *(Completed & Hardened)*
- **Repo & Toolchain**: Standalone `.git` repo, CMake (`>=3.20`) + ISO C++20 (`LLVM-MinGW clang++` / `MSVC` / `g++`), AVX2/FMA/F16C, OpenMP, `ctest`.
- **Tensor Substrate & ScratchArena**: `haven_diff::TensorView` / `TensorBuffer` with full dtype coverage (`F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `Q4_0`–`Q8_1`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`), 0-D scalars, per-row quantized byte accounting, and 64-byte aligned zero-malloc `ScratchArena`.
- **Zero-Copy Mapped Weights**: Native Win32 `CreateFileMappingW` / POSIX `mmap` loader (`MappedFile`) + clean-room `Safetensors` JSON-header parser + binary `GGUF v2/v3` parser + multi-family detector (`DiffusionForge/DiT`, `Flux/DiT`, `SDXL`, `SD1.5`, `VAE/TAESD`, `TextEncoder`).
- **Samplers & Pipeline**: Deterministic Gaussian RNG, CFG (`cfg_scale` + `negative_prompt`), k-diffusion `c_in` scaling, `PredictionType` (`Epsilon`, `VPrediction`, `FlowVelocity`), and zero-alloc `Euler`, `EulerAncestral`, `DPM++ 2M Karras`, `LCM`, and `RectifiedFlow` schedulers.

## Phase 1 — High-Throughput Compute Kernels & Quantization *(CPU AVX2 Core Implemented)*
- **Register-Blocked GEMM & Mixed Precision**: 6x16 & 3x4 AVX2/FMA register-tiled `matmul_f32` + zero-copy `F16`, `BF16`, and `F8_E4M3` weight GEMM (`matmul_f32_f16`, `matmul_f32_bf16`, `matmul_f32_f8_e4m3`).
- **Winograd & Spatial-Tiled Conv2D**: 1x1 zero-im2col fast path, `ScratchArena`-backed L2-tiled `im2col`, and **Winograd `F(2x2, 3x3)`** fast convolution (2.25x fewer multiplies for 3x3 UNet/VAE layers).
- **Tiled Online FlashAttention-2**: Online softmax `flash_attention_f32` supporting self-attention, cross-attention, GQA, causal masks, and spatial additive masks without $O(N^2)$ score materialization on `1024x1024` latents.
- **Diffusion/DiT Ops**: OpenMP + AVX2 `group_norm_f32` (fused SiLU), `layer_norm_f32`, `rms_norm_f32`, `gelu_inplace_f32`, `geglu_f32`, `upsample_nearest2x_nchw_f32`, and 2D axial `apply_rope_2d_f32`.
- **Native Quantized Dequant-GEMM & Backend Boundary**: Clean-room fused AVX2+FMA kernels (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS` with `PSHUFB` codebook lookup) + unified `linear_f32` dispatcher + pluggable `IDiffBackend` boundary ready for future CUDA and Cloud TPU PJRT `libtpu.so` StableHLO backends (`HAVEN_ENABLE_TPU`).

## Phase 2 — Tokenizers & Conditioning Encoders *(CLIP BPE + CLIP-L / OpenCLIP-bigG Implemented)*
- **CLIP BPE Tokenizer + Transformer**: Pure C++ byte-level CLIP BPE tokenizer (`parse_weighted_prompt` supporting `(token:1.2)`, `((emphasis))`, `[de-emphasis]`, escaped literals) + `ClipTextModel` / `ClipConditioningEncoder` supporting CLIP-ViT-L/14 (`QuickGELU`), OpenCLIP-ViT-bigG/14 (`GELU` + fused QKV + `text_projection`), and SDXL dual-concat `[77, 2048]` + `[1, 1280]` pooled straight off mmap'd Safetensors & quantized GGUFs.
- **T5-XXL SentencePiece + Embedder**: Clean SentencePiece encoder for Flux/SD3 flow models with optional quantized/mmap storage so embeddings stay fast on 6-core workstation CPUs *(Next)*.
- **Clean CFG + Aspect Discipline**: Proper guidance scaling (`cfg`, negative embedding normalization, and native-bucket AutoCap constraints so SDXL/Flux never stretch into multi-limb artifacts).

## Phase 3 — First-Class Diffusion Architectures & Samplers *(SD1.5/SDXL + LoRA + img2img/Inpaint + ESRGAN + HAVENMEM v2 Verified)*
- **VAE Decoders & Encoder *(Verified Live)***: `TaesdDecoder` (fast 8x preview), `AutoencoderKlDecoder` (SDXL / SD1.5 standalone or `first_stage_model.*` with feathered spatial tiling verified seam-free at `768x768`), and `AutoencoderKlEncoder` powering full `img2img` partial-step denoising and per-step masked inpainting.
- **SD1.5 & SDXL UNet Engine *(Verified Live)***: Unified dynamic `UnetDenoiser` (`input_blocks`, `middle_block`, `output_blocks`, `time_embed`, SDXL `label_emb` micro-conditioning, `SpatialTransformer` self/cross FlashAttention + GEGLU, fused F16 Winograd 3x3 ResBlocks) + zero-dep clean-room PNG/DEFLATE codec + `EulerTrailing` (SGM Uniform) + `haven-diff-cli --txt2img` / `--upscale`.
- **Live Non-Destructive LoRA Merging *(Verified Live)***: `LoraStack` + `LoraOverlayBackend` supporting Kohya SD1.5/SDXL UNet & TE1/TE2 (including fused OpenCLIP QKV slices) directly over mmap'd F16/Q4_K/Q8_0 base weights with zero base weight mutation.
- **Native Haven Capabilities *(Implemented)***: Native `HAVENMEM v2` binary vault (`HavenMemoryVault`, 136B header / 84B record / 128-dim vector compatible with `haven-cpp` & Ash), `plan_native_resolution` AutoCap, `RegionalPredictor` (disjoint spatial sub-tile isolation + proportional global polish), Mitchell-Netravali resampler, anti-overshoot 3x3 de-halo filter, and tiled RRDBNet `EsrganUpscaler` (`x2`/`x4`).
- **DiffusionForge Native DiT + VAE (Target 0 — Sovereign Loop)**: Native loader and inference runner for `DiffusionForge`'s from-scratch `VAE -> DiT` GGUF models, proving full end-to-end Barrer Software train-to-infer parity.
- **Flux / Rectified Flow DiT (Primary Target 2)**: Dual-stream & single-stream MMDiT blocks with 2D axial RoPE and flow-matching ODE solver (`Euler`, `Heun`).
- **Golden Parity Harness**: Automated PSNR/SSIM & per-layer cosine checks (`>= 0.995`) against reference Python/Diffusers & DiffusionForge outputs before promoting models.

## Phase 4 — Sovereign Server, Haven NB API & Native WebUI *(Implemented & Verified Live)*
- **`haven-diff-server`**: Standalone clean-room C++20 Winsock2/POSIX HTTP/1.1 + SSE server (`0` third-party HTTP/JSON libs) exposing `/v1/images/generations`, `/v1/nb/plan`, `/v1/nb/generate`, `/v1/haven/prewarm`, `/api/upscale`, `/api/telemetry`, `/api/models`, `/api/loras`, `/api/events` SSE live progress, and `/api/gallery` + `/gallery/<file>`.
- **Embedded Haven Diffusion Studio WebUI**: Branded **haven-diffusion** obsidian + ember spark single-file WebUI (`Concept B`) compiled directly into `haven-diff-server` (`src/webui_html.hpp`) with zero `stable-diffusion.cpp` or `sdcpp` UI baggage.
- **Desktop Cutover**: Once SDXL + Flux parity and performance benchmarks match or exceed upstream `sd-server`, update `Start_Web_UI.bat` and point Discord `[IMAGE_SD]` directly at `haven-diff-server`.
