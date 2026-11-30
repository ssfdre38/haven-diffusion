# haven-diffusion

High-throughput pure C/C++ local image generation runtime and sovereign Studio server (`sd-server` & `sd-cli`), built on [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and extended by **Barrer Software (`ssfdre38`)**.

## Key Extensions Over Upstream

- **Native Sub-Tile Spatial MultiDiffusion (`RegionalPredictor`)** ([`src/dgl/ops/predictor.cpp`](src/dgl/ops/predictor.cpp), [`src/api/generation_program.cpp`](src/api/generation_program.cpp))
  - Native `spatial_blend` DGL operator supporting `<left>`, `<right>`, `<top>`, `<bottom>`, `<center>`, `<bg>`, `<region:x0,y0,x1,y1[:weight[:feather]]>`, `<spatial_steps:k>`, and `<spatial_base:w>` inline in prompts.
  - UNet sub-tile crop evaluation aligned to 8-cell latent tiles so separate subjects center inside their own bounds with shared pure-backdrop gutter conditioning, avoiding left/right concept bleed and cutting region compute.
- **Haven NB Director & OpenAI API Enhancements** ([`examples/server/routes_haven.cpp`](examples/server/routes_haven.cpp), [`examples/server/routes_openai.cpp`](examples/server/routes_openai.cpp))
  - `/v1/nb/plan` & `/v1/nb/generate` endpoints with deterministic `<1 ms` English spatial & binary-interaction decomposition (e.g., `"A Dragon spitting fire at a goose"`, `"on the left ... on the right ..."`), automatic `3:2` framing for side-by-side layouts, and optional compact local Ollama prompt planning guarded against oversized CPU-resident models (`>7 GB`).
  - Uniform `"spatial": true`, `"regions": [...]`, `"spatial_steps"`, `"spatial_base"`, `"lora": "name:weight"`, and image-edit aliases across `/v1/images/generations`, `/v1/nb/generate`, and `/sdcpp/v1/img_gen`.
- **Expanded Model Catalog & Upscaler Acceleration** ([`examples/server/model_catalog.cpp`](examples/server/model_catalog.cpp), [`src/model/upscaler/`](src/model/upscaler))
  - Recognizes `models/lora-models/` alongside `models/loras/` and `models/lora/` in `/api/telemetry` and fuzzy LoRA resolution.
  - Compact ESRGAN and pixel-shuffle upscaling kernels with `/api/upscale` and inline NB optional upscaling.
- **Embedded Haven Studio WebUI** ([`examples/server/frontend`](examples/server/frontend))
  - Flattened directly in-repo so source edits build and bundle cleanly without nested submodule drift.

## Quick Build (Windows / Linux)

```bash
git clone --recursive https://github.com/ssfdre38/haven-diffusion.git
cd haven-diffusion
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_LLAMAFILE=ON -DSD_BUILD_EXAMPLES=ON
cmake --build build --target sd-server sd-cli -j
```

*(Note: To bundle the embedded Studio WebUI, ensure `pnpm` is available on PATH before running CMake.)*

## Running `sd-server`

```bash
./sd-server \
  -m models/DreamShaper8_LCM_q8_0.gguf \
  --taesd models/taesd.safetensors \
  --sampling-method lcm \
  --cfg-scale 1.8 \
  --steps 4 \
  --listen-ip 127.0.0.1 \
  --listen-port 1234
```

## License & Attribution

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
Retains upstream copyright by **leejet** alongside modification notices for **Barrer Software / Daniel (`ssfdre38`)**.
