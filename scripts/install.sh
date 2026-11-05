#!/usr/bin/env bash
# install.sh - Automated installer for KireiStrataDS41 on RTX 3090 / Linux
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=========================================================================="
echo "🚀 Installing KireiStrataDS41-CUDA3090"
echo "=========================================================================="

# 1. Check prerequisites
echo "🔍 Checking host prerequisites..."
for cmd in g++ cmake nvcc; do
    if ! command -v "$cmd" &> /dev/null; then
        echo "❌ Required tool '$cmd' is not found in PATH."
        echo "👉 Ensure CUDA Toolkit, g++, and cmake are installed."
        exit 1
    fi
done

# 2. Setup Python environment
echo "🐍 Setting up Python environment..."
cd "$ROOT_DIR"

if command -v uv &> /dev/null; then
    echo "Using uv to set up virtualenv..."
    uv venv --python 3.12 .venv || uv venv .venv
    uv pip install -p .venv -r requirements.txt
elif command -v python3 &> /dev/null; then
    if python3 -m venv .venv 2>/dev/null; then
        .venv/bin/pip install --upgrade pip
        .venv/bin/pip install -r requirements.txt
    else
        echo "⚠️  Standard python3 -m venv failed (missing python3-venv?)."
        echo "Trying pip install --user if venv unavailable..."
        pip install --user -r requirements.txt
    fi
fi

# 3. Build the C++/CUDA engine
echo "⚡ Building native C++/CUDA inference engine..."
bash "$SCRIPT_DIR/build.sh"

echo "=========================================================================="
echo "🎉 Installation completed successfully!"
echo "To start the server, run:"
echo "    bash scripts/run-server.sh [PORT] [HOST]"
echo "=========================================================================="
