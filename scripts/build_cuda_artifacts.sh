#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ARCH="${CUDA_ARCH:-89}"
NVCC="${NVCC:-}"

if [[ -z "$NVCC" ]]; then
  if [[ -n "${CUDA_INSTALL_PATH:-}" && -x "$CUDA_INSTALL_PATH/bin/nvcc" ]]; then
    NVCC="$CUDA_INSTALL_PATH/bin/nvcc"
  elif command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
  else
    echo "error: nvcc was not found; set NVCC or CUDA_INSTALL_PATH" >&2
    exit 1
  fi
fi

NVCC_FLAGS=(-O3 "-arch=sm_${CUDA_ARCH}" -lineinfo)

"$NVCC" "${NVCC_FLAGS[@]}" "$ROOT/microbench/latency_bench.cu" \
  -o "$ROOT/microbench/latency_bench"

build_workload() {
  local source="$1"
  local output="$2"
  "$NVCC" "${NVCC_FLAGS[@]}" "$ROOT/workloads/$source" \
    -o "$ROOT/workloads/$output"
}

build_workload workloads.cu workloads
build_workload llm_kernels.cu llm_kernels
build_workload qwen14b_decode.cu qwen14b_decode_v5
build_workload qwen7b_decode.cu qwen7b_decode
build_workload qwen14b_down_proj_slice.cu qwen14b_down_proj_slice
build_workload qwen14b_down_proj_wave.cu qwen14b_down_proj_wave

echo "built CUDA artifacts with $NVCC (sm_${CUDA_ARCH})"
