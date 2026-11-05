#!/usr/bin/env bash
# build.sh - Compile native kireistrata-dsv41 for NVIDIA RTX 3090 (sm_86 Ampere)
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=========================================================================="
echo "⚡ Building KireiStrataDS41 Engine for sm_86 (RTX 3090 / Ampere)"
echo "=========================================================================="

if ! command -v cmake &> /dev/null; then
    echo "❌ CMake not found. Please install cmake (sudo apt install cmake)."
    exit 1
fi

if ! command -v nvcc &> /dev/null; then
    echo "❌ NVCC (CUDA Compiler) not found. Please ensure CUDA Toolkit is installed and nvcc is in PATH."
    exit 1
fi

ARCH="${CUDAARCHS:-86}"
JOBS="${BUILD_JOBS:-$(nproc)}"

echo "CUDA Compiler  : $(which nvcc) ($(nvcc --version | grep release | awk '{print $5}' | tr -d ','))"
echo "Target Arch    : sm_${ARCH}"
echo "Parallel Jobs  : ${JOBS}"
echo "Source Dir     : ${ROOT_DIR}"
echo "Output Binary  : ${ROOT_DIR}/bin/kireistrata-dsv41"
echo "=========================================================================="

mkdir -p "$ROOT_DIR/bin"
mkdir -p "$ROOT_DIR/build"

# Configure with Ninja if available, else standard Makefile
if command -v ninja &> /dev/null; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
fi

cmake -S "$ROOT_DIR" -B "$ROOT_DIR/build" -G "$GENERATOR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DSTRATA_BUILD_DSV41=ON \
    -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_NATIVE_EXPERTS=ON

cmake --build "$ROOT_DIR/build" --target strata-dsv41 -j "$JOBS"

if [[ -f "$ROOT_DIR/bin/kireistrata-dsv41" ]]; then
    chmod +x "$ROOT_DIR/bin/kireistrata-dsv41"
    echo "=========================================================================="
    echo "✅ Build Successful!"
    echo "Binary location: $ROOT_DIR/bin/kireistrata-dsv41"
    "$ROOT_DIR/bin/kireistrata-dsv41" --version || true
    echo "=========================================================================="
else
    echo "❌ Build failed to create $ROOT_DIR/bin/kireistrata-dsv41"
    exit 1
fi
