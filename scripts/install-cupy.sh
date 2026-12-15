#!/usr/bin/env bash
# Install a cupy wheel matching the local CUDA version reported by nvidia-smi (or nvcc).
# Does nothing if the CUDA version can not be detected.
set -euo pipefail

cuda_ver=""
if command -v nvidia-smi >/dev/null 2>&1; then
    cuda_ver=$(nvidia-smi 2>/dev/null | grep -i 'cuda version' | sed -E 's/.*CUDA Version: *([0-9]+).*/\1/i' || true)
fi

# fallback: try nvcc if present
if [ -z "$cuda_ver" ] && command -v nvcc >/dev/null 2>&1; then
    cuda_ver=$(nvcc --version 2>/dev/null | sed -nE 's/.*release ([0-9]+).*/\1/p' || true)
fi

if [ -z "$cuda_ver" ]; then
    # not an error, to allow running this on machines without CUDA. The CuPy tests
    # will be skipped in this case.
    echo "warning: could not detect the CUDA version from nvidia-smi or nvcc, cupy will not be installed" >&2
    exit 0
fi

python -m pip install "cupy-cuda${cuda_ver}x"
