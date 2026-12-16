#!/usr/bin/env bash
# Unified multi-GPU entrypoint for kullama (Intel SYCL, AMD ROCm, NVIDIA CUDA, Vulkan).
set -euo pipefail

# Intel oneAPI runtime activation (when present)
if [ -f /opt/intel/oneapi/setvars.sh ]; then
  set +u
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  set -u
  export ZES_ENABLE_SYSMAN="${ZES_ENABLE_SYSMAN:-1}"
fi

export LD_LIBRARY_PATH="/usr/local/lib:/opt/piper:${LD_LIBRARY_PATH:-}"

exec /usr/local/bin/kullama "$@"
