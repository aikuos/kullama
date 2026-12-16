#!/usr/bin/env bash
# Quick multi-GPU smoke test for Intel SYCL, AMD ROCm, NVIDIA CUDA, or Vulkan.
# Usage: ./scripts/smoke-test.sh [http://127.0.0.1:11435] [model-id]
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:11435}"
MODEL="${2:-}"

echo "=== 1. Health check ==="
curl -sf "${BASE_URL}/health"; echo ""

echo "=== 2. Hardware & VRAM status ==="
curl -sf "${BASE_URL}/v1/kullama/status"; echo ""

echo "=== 3. Auto-discovered models ==="
MODELS_JSON="$(curl -sf "${BASE_URL}/v1/models")"
echo "${MODELS_JSON}"

if [ -z "${MODEL}" ]; then
  MODEL="$(echo "${MODELS_JSON}" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p' | head -n 1 || true)"
fi

if [ -n "${MODEL}" ]; then
  echo "=== 4. Live chat completion on '${MODEL}' ==="
  curl -sf --max-time 300 -X POST "${BASE_URL}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain how GPU inference works in 3 short bullet points.\"}],\"max_tokens\":96,\"temperature\":0}"
  echo ""
else
  echo "No GGUF models discovered in MODELS_DIR yet; place a .gguf file in ./models and re-run."
fi
