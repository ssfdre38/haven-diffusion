# Haven Diffusion (`haven-diffusion`) Commercial License

**Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.**

Haven Diffusion (`haven-diffusion`, including `haven_diff_core`, `haven-diff-cli`, `haven-diff-server`, and the embedded Haven Diffusion Studio WebUI) is **multi-licensed** under:

1. **GNU Affero General Public License v3.0 (AGPLv3)** — see [LICENSE](LICENSE),
2. **The Haven Diffusion Commercial License** — described below (for internal enterprise, closed-source embedding, and proprietary SaaS), and
3. **The Haven Diffusion Resell, Marketplace & OEM Commercial License** — see [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md) (for commercial redistribution, AI agent skill marketplaces, white-label platforms, and OEM appliances).

You may choose the open-source AGPLv3 license or obtain the applicable commercial license depending on how you use, modify, embed, host, or distribute Haven Diffusion.

---

## Quick Decision Guide: Do You Need a Commercial License?

| Use Case | GNU AGPLv3 (Free) | Commercial License |
| :--- | :---: | :---: |
| Personal local image generation, research, education, or private experimentation | Permitted | Not required |
| Open-source projects & public services that release their complete corresponding source code under AGPLv3 (including network-interaction disclosures per AGPLv3 Section 13) | Permitted | Not required |
| **Proprietary SaaS / Hosted Image Generation APIs** (exposing `haven-diff-server`, `haven-diff-cli`, or `haven_diff_core` over HTTP, SSE, MCP, agent skills, or cloud endpoints without publishing your full service source code under AGPLv3) | Not permitted | **Required** |
| **Closed-Source Product Embedding** (linking `haven_diff_core` or bundling `haven-diff-server` / `haven-diff-cli` inside proprietary desktop, mobile, game, or creative studio applications) | Not permitted | **Required** |
| **Commercial Reselling, AI Agent Skill Marketplaces, White-Label SaaS & OEM Bundles** | Not permitted | **Resell License Required** ([RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)) |
| **Enterprise Support, SLA, Custom Backends (CUDA/Vulkan/TPU) & Legal Indemnification** | Not included | **Included** |

---

## Commercial License Benefits

Organizations purchasing a Haven Diffusion Commercial License receive:

- **Full Proprietary Rights:** Embed or deploy `haven_diff_core`, `haven-diff-cli`, `haven-diff-server`, and the embedded Haven Diffusion Studio WebUI (including the zero-dependency ISO C++20 AVX2/FMA/F16C GEMM, Winograd Conv2D, online FlashAttention-2, quantized GGUF/Safetensors kernels, SD1.5/SDXL/Flux/DiffusionForge DiT engines, T5-XXL & CLIP encoders, live non-destructive Multi-LoRA stack, RegionalPredictor, ESRGAN/Mitchell/De-Halo upscaler, and `HAVENMEM v2` integration) inside closed-source applications and private cloud services with **zero AGPLv3 copyleft or source-disclosure obligations**.
- **Hosted Cloud, Enterprise & Accelerator Fleet Rights:** Run high-throughput inference farms across commercial CPU/GPU clusters and custom hardware backends.
- **Commercial Warranty, Priority Support & Custom Engineering:** Direct access to architecture guidance, custom backend integration (`IDiffBackend`), quantization targets, performance tuning, and priority patches.
- **Clean IP Provenance:** 100% clean-room ISO C++20 codebase authored from scratch in-house with zero third-party ML/HTTP/JSON/PNG/tokenizer dependencies (see [NOTICE](NOTICE)).

---

## Licensing Tiers

- **Startup / Indie Commercial:** For teams embedding `haven_diff_core` or `haven-diff-server` inside proprietary desktop software, internal studio pipelines, or self-hosted commercial products.
- **Cloud & Hosted Inference API:** Per-cluster or per-deployment licensing for SaaS platforms, AI agent backends, and cloud inference providers exposing `haven-diffusion` over network APIs or MCP.
- **Enterprise, OEM & Marketplace Resell:** Unlimited internal deployment, custom SLA, and authorized commercial redistribution/marketplace terms (governed jointly with [RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)).

---

## How to Obtain a Commercial License

To request commercial pricing, evaluation terms, or an enterprise licensing agreement, contact:

- **Copyright Holder:** Daniel Elliott (Barrer Software)
- **Email:** `sales@barrersoftware.com` (Subject: `Haven Diffusion Commercial License Inquiry`)
- **Repository:** https://github.com/ssfdre38/haven-diffusion

Please include a brief description of your deployment model (embedded desktop, internal studio pipeline, or hosted API/agent backend), expected user or compute scale, and whether you require enterprise support or custom hardware backends.

---

## User-Generated Images, Prompts & Checkpoints (Always 100% Yours)

**Haven Diffusion does not claim any ownership or copyleft rights over your creative outputs or model files.** Prompts you author, images you generate or upscale, and model checkpoints/LoRAs/VAEs you supply when running Haven Diffusion belong **100% to you** (subject to the licenses of any third-party model weights you choose to load) — even when using Haven Diffusion under GNU AGPLv3.

The multi-licensing requirements in this document apply strictly to the **Haven Diffusion software itself** (`haven_diff_core`, `haven-diff-cli`, `haven-diff-server`, embedded Studio WebUI, source code, compiled binaries, launcher scripts, and derivative services/wrappers).

---

## Scope, Anti-Circumvention & Effective Date

Effective with the AGPLv3 dual-license adoption of `haven-diffusion`, all current and future source code, binaries, compute kernels, inference engines, HTTP/SSE server code, embedded WebUI assets, and releases on `main` are governed by this multi-licensing model (GNU AGPLv3, Haven Diffusion Commercial License, or Haven Diffusion Resell Commercial License).

- **Network & Subprocess Wrapper Boundary:** Wrapping or invoking `haven-diff-server`, `haven-diff-cli`, or `haven_diff_core` behind a proprietary web UI, REST/gRPC API, MCP server, Discord/chat bot, or cloud agent backend to provide network services to users without making the complete Corresponding Source of the integrated service available under GNU AGPLv3 Section 13 requires a Commercial or Resell Commercial License.
- **No Implied Trademark or Commercial Rights:** Except as expressly granted under GNU AGPLv3 (including Section 7 legal-notice preservation) or a countersigned written Commercial License, no rights are granted to Barrer Software trademarks (`Haven Diffusion`, `Barrer Software`, `Diffusion Forge`, `HAVENMEM`) or proprietary redistribution.
- **Prior Snapshots:** Nothing in this document retroactively revokes permissions already granted for exact snapshots published under prior commits or legacy branches (such as `legacy-sdcpp`).
