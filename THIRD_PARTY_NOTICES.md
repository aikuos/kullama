# Third-Party Notices

`kullama` builds upon and draws inspiration from the following open-source projects:

## 1. mullama (MIT License)
- Repository: https://github.com/local-llm-net/mullama
- Copyright (c) 2024-2026 Dipankar Sarkar
- Licensed under the MIT License.
- Patterns adapted: terminal Unicode half-block QR pairing renderer, atomic `0600`
  CSPRNG bearer token persistence, constant-time token comparison, and multi-API
  (OpenAI / Anthropic / Ollama) daemon ergonomics.

## 2. llama.cpp (MIT License)
- Repository: https://github.com/ggml-org/llama.cpp
- Copyright (c) 2023-2026 The ggml authors
- Licensed under the MIT License.
- Used as the high-performance GGUF inference engine (Intel SYCL F16, Vulkan,
  AMD ROCm/HIP, NVIDIA CUDA, Apple Metal, and CPU).

## 3. GPUI (`aikuos/gpui`, forked from `zed-industries/gpui`) (Apache-2.0 License)
- Repository: https://github.com/aikuos/gpui (upstream: https://github.com/zed-industries/gpui)
- Copyright (c) Zed Industries, Inc.
- Licensed under the Apache License, Version 2.0.
- Used in `crates/kullama-desktop` for the native GPU-accelerated desktop app.

## 4. Shimmy (Apache-2.0 License — architectural inspiration)
- Repository: https://github.com/Michael-A-Kuykendall/shimmy
- Inspired `kullama`'s zero-config multi-source GGUF auto-discovery
  (HuggingFace cache, Ollama blobs/manifests, local & KUOS model directories).
