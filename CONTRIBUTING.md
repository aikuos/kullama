# Contributing to kullama

Contributions for Intel SYCL, AMD ROCm/HIP (including Strix Halo / RDNA3 / RDNA4 / CDNA), NVIDIA CUDA, Vulkan, tunnel transports, and UIs are very welcome!

## Before Opening a PR

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

When reporting GPU benchmark or compatibility results, please include the output of `kullama doctor` and the exact model quantization tested.
