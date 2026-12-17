# kullama

[![CI](https://github.com/aikuos/kullama/actions/workflows/ci.yml/badge.svg)](https://github.com/aikuos/kullama/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/kullama.svg)](https://crates.io/crates/kullama)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Pure-Rust Local LLM & Audio Runtime** built for **Intel Arc (SYCL F16)** — with experimental Dockerfiles & profiles for **AMD Radeon / Instinct / Ryzen AI Max+ (ROCm/HIP)**, **NVIDIA (CUDA)**, and **Universal Vulkan** — featuring zero-config GGUF auto-discovery, VRAM-budget LRU eviction + in-flight protection + idle sleep, **Cloudflared default remote tunnel**, a **built-in pure-Rust private relay tunnel** (no Tailscale), an **embedded Phone PWA**, and a **native 120fps [`aikuos/gpui`](https://github.com/aikuos/gpui) Desktop app**.

> **Hardware Testing Status:** Currently **only Intel GPU (Intel Arc Pro B70 / oneAPI SYCL F16)** has been verified on real hardware. The AMD ROCm/HIP, NVIDIA CUDA, and Universal Vulkan Dockerfiles/profiles are included as **untested / experimental** starting points — hardware test reports and PRs are very welcome!

---

## Features

- **100% Rust Control Plane:** `tokio` + `axum` daemon with **OpenAI (`/v1/*`)**, **Anthropic (`/v1/messages`)**, **Ollama (`/api/*`)**, **Whisper STT (`/v1/audio/transcriptions`)**, and **Piper TTS (`/v1/audio/speech`)** endpoints.
- **Multi-GPU Native Speed (Intel, AMD, NVIDIA):**
  - **Intel Arc / Battlemage / Xe:** Intel oneAPI SYCL F16 (`GGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON`) + Vulkan
  - **AMD Radeon / Instinct / Strix Halo (Ryzen AI Max+ 395 / 495):** ROCm/HIP (`GGML_HIP=ON`, optional `GGML_HIP_UMA=ON` for unified memory) + Vulkan
  - **NVIDIA GeForce / RTX / Hopper / Blackwell:** CUDA (`GGML_CUDA=ON`) + Vulkan
- **Zero-Config GGUF Auto-Discovery** *(Shimmy-inspired)*: Automatically scans `./models`, `/models`, `KULLAMA_MODELS_DIR`, `~/.cache/huggingface/hub`, and `~/.ollama/models` without duplicating weights — plus optional `kullama.toml` profiles for multimodal `mmproj`, `--embeddings --pooling last`, and `--reasoning-budget 0`.
- **VRAM-Budget Guard & Idle Sleep:** Tracks estimated VRAM per loaded model, evicts LRU models before hitting OOM, and unloads idle GPU workers automatically after `idle_unload_secs` (default `300s`).
- **Phone-Ready Remote Access (Zero Tailscale):**
  - `--tunnel cloudflare` *(default remote)* — zero-config `cloudflared` Quick Tunnel (`*.trycloudflare.com`) or named tunnel + auto-generated `0600` bearer token + scannable terminal QR code.
  - `--tunnel private` + `kullama relay` — built-in 100% pure-Rust HMAC-SHA256 reverse TCP relay for self-hosted NAT traversal with zero third-party dependency.
  - `--tunnel lan` — offline Wi-Fi LAN + QR code.
- **Pure-Rust UIs:** Embedded installable Phone PWA at `/ui` (+ Dioxus 0.7 crate in `crates/kullama-web`) and native GPU-accelerated Desktop app powered by `aikuos/gpui` in `crates/kullama-desktop`.

---

## Installation

### Option 1: Docker / GHCR (Recommended for Intel Arc SYCL GPU)

Pre-built images are published to GitHub Container Registry (`ghcr.io/aikuos/kullama`) on every release tag:

```bash
# Intel Arc / Battlemage / Xe (oneAPI SYCL F16) — ✅ Hardware Tested
docker run -d --name kullama \
  --device /dev/dri:/dev/dri \
  -p 11435:11435 \
  -v /path/to/your/models:/models:ro \
  ghcr.io/aikuos/kullama:intel-sycl

# Verify health & auto-discovered GGUF models
./scripts/smoke-test.sh http://127.0.0.1:11435
```

Or with **Docker Compose** (pick your GPU profile):

#### 1. Intel Arc / Battlemage / Xe (oneAPI SYCL F16) — ✅ Hardware Tested
```bash
MODELS_DIR=/path/to/models docker compose --profile intel up -d
./scripts/smoke-test.sh http://127.0.0.1:11435
```

#### 2. AMD ROCm / HIP (Radeon RX 6000/7000/9000, Instinct, Strix Halo Max+ 395/495) — 🧪 Experimental (Untested)
```bash
MODELS_DIR=/path/to/models docker compose --profile amd up -d --build
./scripts/smoke-test.sh http://127.0.0.1:11435
```
*For AMD Ryzen AI Max+ 395 / 495 (Strix Halo `gfx1151` unified memory):*
```bash
AMDGPU_TARGETS="gfx1151" GGML_HIP_UMA=ON MODELS_DIR=/path/to/models \
  docker compose --profile amd up -d --build
```

#### 3. NVIDIA CUDA (RTX 20/30/40/50, Ada, Hopper, Blackwell) — 🧪 Experimental (Untested)
*(Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html))*
```bash
MODELS_DIR=/path/to/models docker compose --profile nvidia up -d --build
./scripts/smoke-test.sh http://127.0.0.1:11435
```

#### 4. Universal Vulkan (Single image for Intel, AMD, and NVIDIA) — 🧪 Experimental (Untested)
```bash
MODELS_DIR=/path/to/models docker compose --profile vulkan up -d --build
./scripts/smoke-test.sh http://127.0.0.1:11435
```

---

### Option 2: Rust / Cargo (`crates.io`)

```bash
# Install from crates.io
cargo install kullama

# Or latest main directly from GitHub
cargo install --git https://github.com/aikuos/kullama kullama
```

### Option 3: Pre-built Static Linux Binary (GitHub Releases)

```bash
# Static musl binary (works on Ubuntu, Debian, Alpine, NixOS, Arch, etc.)
curl -fsSL https://github.com/aikuos/kullama/releases/latest/download/kullama-x86_64-unknown-linux-musl.tar.gz \
  | tar -xz -C ~/.local/bin
kullama --version
```

### Option 4: NixOS Module

Import [`nix/kuos-kullama.nix`](nix/kuos-kullama.nix) in your NixOS configuration:

```nix
services.kuosKullama = {
  enable = true;
  port = 11435;
  configFile = /etc/kullama/kullama.toml;
  idleUnloadSecs = 300;
  extraModelsDirs = [ "/models" ];
};
```

### Option 5: Build from Source

```bash
git clone https://github.com/aikuos/kullama.git
cd kullama
cargo build --release --bin kullama
./target/release/kullama doctor
```

---

## Native Rust CLI Usage

```bash
# Inspect detected Intel / AMD / NVIDIA GPUs, runtimes, and discovered GGUFs
kullama doctor
kullama discover

# Serve locally + embedded Phone PWA at http://127.0.0.1:11435/ui
kullama serve --config config/kullama.example.toml

# Serve to your phone over Cloudflare Quick Tunnel (prints QR code + 0600 bearer token)
kullama serve --config config/kullama.example.toml --tunnel cloudflare

# Or run your own 100% self-hosted Pure-Rust Private Tunnel (no Cloudflare, no Tailscale)
# On your VPS:
kullama relay --control-listen 0.0.0.0:7443 --public-listen 0.0.0.0:8443 --secret "$KULLAMA_RELAY_SECRET"
# On your GPU machine:
kullama serve --tunnel private \
  --relay-addr your-vps.example.com:7443 \
  --relay-public-url https://llm.yourdomain.com \
  --relay-secret "$KULLAMA_RELAY_SECRET"
```

---

## Benchmarks vs LocalAI (Intel Arc Pro B70 32 GiB)

Measured on the same Intel Arc Pro B70 (32 GiB VRAM) host comparing `kullama` (`ubuntu:24.04` + official Intel oneAPI SYCL F16 runtime, `llama.cpp v1.2.0`) against `LocalAI` (`localai/localai:latest-gpu-intel`):

| Metric / Model | `kullama` (Intel SYCL F16) | LocalAI (`latest-gpu-intel`) | Delta |
|---|---:|---:|---:|
| **Container Image Size** | **5.34 GB** | 18.7 GB | **-71% smaller** |
| **`medgemma-2-e4b`** (`UD-Q4_K_XL`, `mmproj`) | **91.9–92.8 tok/s** | 76.2–81.1 tok/s | **+14% to +21% faster** |
| **`nanbeige4.3-3b`** (`Q8_0`, FA + Q8 KV) | **61.9–63.3 tok/s** | 59.4 tok/s *(Vulkan)* | **+4% to +6.5% faster** |
| **`medgemma-2-26b`** (`UD-Q4_K_XL`, 131k ctx) | **39.1 tok/s** | — | 131k ctx resident |
| **`qwen3-embedding-4b-q8_0`** (`pooling=last`) | **2560-dim** embeddings | 2560-dim embeddings | drop-in compatible |
| **Idle VRAM & Shutdown** | Auto-unload after `300s` + in-flight lease guard + `SIGTERM` reap | Manual / heavier runtime footprint | Zero VRAM leak |

*(Only Intel Arc GPU has been hardware-tested so far; AMD ROCm, NVIDIA CUDA, and Vulkan benchmark tables will be added as hardware tests land.)*

---

## Workspace Layout

```text
kullama/
├── crates/
│   ├── kullama-core/      # InferenceBackend trait, GGUF auto-discovery, Intel/AMD/NVIDIA detection, VRAM watchdog, Whisper/Piper
│   ├── kullama-tunnel/    # Cloudflared (default), Pure-Rust private relay, LAN, 0600 bearer tokens, terminal QR codes
│   ├── kullama-server/    # Axum HTTP daemon (OpenAI, Anthropic, Ollama, Audio, embedded Phone PWA)
│   ├── kullama-cli/       # `kullama` CLI binary
│   ├── kullama-web/       # 100% Rust Dioxus 0.7 Phone PWA
│   └── kullama-desktop/   # Native 120fps Desktop app powered by aikuos/gpui
├── docker/                # Self-contained Intel SYCL, AMD ROCm, NVIDIA CUDA, and Vulkan Dockerfiles
├── config/                # Example kullama.toml profiles
├── nix/                   # NixOS module (kuos-kullama.nix)
└── scripts/               # Multi-GPU smoke-test script
```

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
