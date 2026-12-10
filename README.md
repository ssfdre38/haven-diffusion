# haven-diffusion

**Clean-Room Sovereign ISO C++20 Diffusion Inference Engine** by **Barrer Software (`ssfdre38`)**.

Zero third-party ML, tensor, HTTP, JSON, image, or tokenizer dependencies — no `ggml`, no `stable-diffusion.cpp`, no `llama.cpp`, no `libpng`/`zlib`, no `protobuf`, and no Python runtime required.

> The earlier `v0.1.x` prototype branch is preserved on [`legacy-sdcpp`](../../tree/legacy-sdcpp).

---

## Highlights

- **Zero-Copy Weights**: Native Win32 `CreateFileMappingW` / POSIX `mmap` loader for `Safetensors` (`F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`) and `GGUF v2/v3` (`Q4_0`–`Q8_1`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`).
- **AVX2 / FMA / F16C Compute Core**: Register-blocked GEMM, fused F16 Winograd `F(2x2, 3x3)` Conv2D, tiled online FlashAttention-2 (zero $O(N^2)$ allocation), fused quantized batch GEMM, and a pluggable `IDiffBackend` boundary.
- **4 Model Architectures**:
  - **SD1.5 & SDXL**: Unified dynamic UNet, CLIP-L & SDXL Dual-CLIP (CLIP-L + OpenCLIP-bigG), feathered-tiled `AutoencoderKL` decoder/encoder, `TAESD`, `txt2img`, `img2img`, and masked `inpainting`.
  - **DiffusionForge Sovereign Loop**: 1:1 native C++20 runner for Barrer Software `HavenBundle` models (`CleanRoomTokenizer`, `CleanRoomTextEncoder`, `HavenDiT`, `CleanRoomVAE` 4x/8x).
  - **Flux.1 (dev / schnell) & T5-XXL**: Clean-room binary protobuf `spiece.model` + Viterbi SentencePiece tokenizer, `T5EncoderModel` (32-bucket relative position bias + GeGLU), `FluxDitDenoiser` (dual-stream + single-stream MMDiT + 3-axis RoPE + optional `guidance_in`), and 16-channel Flux `AutoencoderKL`.
- **Samplers**: `LCM`, `EulerTrailing` (SGM Uniform for 4-step Lightning/Turbo), `DPM++ 2M Karras`, `Euler`, `EulerAncestral`, `RectifiedFlow` (Euler), and `RectifiedFlowHeun` (2nd-order predictor-corrector).
- **Live Non-Destructive Multi-LoRA**: Stack multiple Kohya SD1.5/SDXL LoRAs (including fused OpenCLIP QKV slices) directly over mmap'd weights with zero mutation.
- **Haven-Native Capabilities**: Binary-compatible `HAVENMEM v2` vault recall, native-resolution `AutoCap`, `RegionalPredictor` (disjoint spatial sub-tile isolation), clean-room RFC 1951 PNG/DEFLATE codec, Mitchell-Netravali resampler, anti-overshoot 3x3 De-Halo filter, tiled RRDBNet `EsrganUpscaler`, and Golden Parity metrics (`PSNR`, `SSIM`, `MSE`, `cosine`).
- **Sovereign HTTP/SSE Server + Embedded Studio WebUI (`haven-diff-server`)**: Standalone Winsock2/POSIX HTTP/1.1 server with live SSE progress and an embedded Obsidian + Ember Studio frontend.

---

## Install (Prebuilt Installers — Zero Compiler Needed)

Download native installers from [**GitHub Releases**](https://github.com/ssfdre38/haven-diffusion/releases/latest) (all releases include `SHA256SUMS.txt` and GitHub Sigstore Build Provenance Attestations):

| Platform | Installer / Package | How to Launch |
|---|---|---|
| **Windows x64** | `HavenDiffusion-Setup-v*-win-x64.exe` (or portable `.zip`) | Click **Haven Diffusion Studio** in Start Menu / Desktop |
| **Ubuntu / Debian** | `haven-diffusion_*_amd64.deb` | `sudo apt install ./haven-diffusion_*_amd64.deb` → App menu or `haven-diffusion-studio` |
| **Red Hat / Fedora / Rocky / Alma** | `haven-diffusion-*-1.x86_64.rpm` | `sudo dnf install ./haven-diffusion-*-1.x86_64.rpm` → App menu or `haven-diffusion-studio` |
| **macOS (Apple Silicon & Intel)** | `HavenDiffusion-v*-macos-arm64.dmg` / `.pkg` (or `x64`) | Drag **Haven Diffusion Studio.app** to Applications (or run `.pkg`) |

### 1-Line Installers (Auto-Verifies SHA-256)

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.ps1 | iex
```

**Ubuntu, Debian, Red Hat, Fedora, Rocky, Linux & macOS:**
```bash
# Portable user install (~/.local/bin + desktop app launcher):
curl -fsSL https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.sh | bash

# Or install via native OS package (.deb / .rpm / macOS .pkg):
curl -fsSL https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.sh | bash -s -- --package

# Or headless Linux server with systemd user service:
curl -fsSL https://raw.githubusercontent.com/ssfdre38/haven-diffusion/main/scripts/install.sh | bash -s -- --systemd
```

On first launch, **Haven Diffusion Studio** opens automatically in your browser and creates `~/HavenDiffusion/models` (auto-detecting existing checkpoints if present). Drop any SD 1.5, SDXL, Flux.1, or DiffusionForge `.safetensors`/`.gguf` model in that folder and start generating.

---

## Build From Source

Requires CMake `>= 3.20` and a C++20 compiler (`clang++` / LLVM-MinGW, `MSVC`, or `g++`).

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

---

## Quick Start

### Launch Studio WebUI + API Server

On Windows, run [Start_Haven_Diffusion_Studio.bat](Start_Haven_Diffusion_Studio.bat) or launch directly:

```bash
./build/haven-diff-server \
  --host 127.0.0.1 --port 1234 \
  --model /path/to/checkpoint.safetensors \
  --sdxl-vae /path/to/sdxl_vae-fp16-fix.safetensors \
  --models-dir /path/to/models \
  --loras-dir /path/to/lora-models \
  --hmb /path/to/memory_vault.hmb
```

Open `http://127.0.0.1:1234/` in your browser.

### HTTP / SSE Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Embedded **Haven Diffusion Studio** WebUI |
| `GET /health` | Liveness + active model status |
| `GET /api/telemetry` | Backend, AVX2, model family, HMB memory count, active step |
| `GET /api/events` | Server-Sent Events (SSE) live step progress stream |
| `GET /api/models`, `/api/loras`, `/api/gallery` | Discovered checkpoints, LoRAs, and session gallery |
| `POST /v1/images/generations` | OpenAI-compatible generation (`loras`, `autocap`, `img2img`, `inpaint`, `regions`) |
| `POST /v1/nb/plan` | `HAVENMEM v2` semantic recall + AutoCap + duo regional detection |
| `POST /v1/nb/generate` | Smart AutoCap + `RegionalPredictor` generation |
| `POST /v1/haven/prewarm` | Prewarm/switch checkpoint |
| `POST /api/upscale` | Tiled ESRGAN or Mitchell-Netravali + anti-overshoot De-Halo |
| `POST /api/parity` | Golden parity check (`PSNR`, `SSIM`, `MSE`, `cosine`) |

### CLI Examples

```bash
# Inspect any Safetensors or GGUF checkpoint
./build/haven-diff-cli --inspect model.gguf

# Generate txt2img (auto-detects SD1.5, SDXL, Flux, or DiffusionForge HavenBundle)
./build/haven-diff-cli --txt2img model.safetensors "cinematic obsidian forge" out.png \
  --width 512 --height 512 --steps 6 --cfg 1.5 --sampler lcm

# img2img / inpainting
./build/haven-diff-cli --txt2img model.safetensors "oil painting style" out.png \
  --init-image input.png --strength 0.55

# Upscale + De-Halo
./build/haven-diff-cli --upscale out.png out_2x.png --scale 2.0 --dehalo

# Golden parity comparison
./build/haven-diff-cli --parity ref.png cand.png --min-cosine 0.995
```

See [ROADMAP.md](ROADMAP.md) for the complete architecture roadmap and verified milestones.

---

## License

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

`haven-diffusion` is **multi-licensed** under:

1. **GNU Affero General Public License v3.0 (AGPLv3)** — see [LICENSE](LICENSE) (free for personal use, research, and AGPLv3-compliant open-source projects, including network-service disclosure under AGPLv3 Section 13).
2. **Haven Diffusion Commercial License** — see [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md) (required for closed-source embedding, internal enterprise proprietary products, or proprietary hosted SaaS/APIs).
3. **Haven Diffusion Resell, Marketplace & OEM Commercial License** — see [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md) (required for paid AI agent skill marketplaces, white-label platforms, or OEM redistribution).

See [NOTICE](NOTICE) for clean-room provenance and runtime weight separation. Images you generate and weights you supply remain **100% yours**.

