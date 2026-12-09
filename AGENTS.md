# AGENTS.md — haven-diffusion Clean-Room Rules

1. **Zero Upstream Code Copy**: Never copy code, headers, macros, or comments from `stable-diffusion.cpp`, `ggml`, `llama.cpp`, or `diffusers`. Every file in this repository must be original clean-room ISO C++20.
2. **Build & Test Before Claiming Done**: After any edit, compile cleanly (`cmake --build build`) with `-Wall -Wextra` zero warnings on modified code and run `ctest --test-dir build --output-on-failure`.
3. **Preserve Clean Separation**:
   - `include/haven_diff/` & `src/`: pure library code (no global mutable server state, no socket code inside math/tensor modules).
   - `tests/`: self-contained unit + numerical parity tests.
4. **Do Not Modify Sibling Repos Unprompted**: Leave `../haven-diffusion` intact while this repo builds out Phases 0–3.
5. **No Secrets or Binaries in Git**: Never commit `.gguf`, `.safetensors`, `.exe`, `build/`, or API tokens.
