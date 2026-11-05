#!/usr/bin/env bash
# run-server.sh - High-throughput OpenAI HTTP server for DeepSeek V4.1 on RTX 3090
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PORT="${1:-8085}"
HOST="${2:-0.0.0.0}"

CONFIG_PATH="$ROOT_DIR/config/cuda3090-optimized.json"
VENV_PYTHON="$ROOT_DIR/.venv/bin/python"
SERVER_SCRIPT="$ROOT_DIR/serve/server.py"

if [[ ! -x "$ROOT_DIR/bin/kireistrata-dsv41" ]]; then
    echo "❌ Error: Engine binary not found at $ROOT_DIR/bin/kireistrata-dsv41"
    echo "👉 Please run: bash $SCRIPT_DIR/build.sh"
    exit 1
fi

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "❌ Error: Virtual environment python not found at $VENV_PYTHON"
    echo "👉 Please run: bash $SCRIPT_DIR/install.sh"
    exit 1
fi

# 1. Performance Environment Variables
export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/tools:${PYTHONPATH:-}"
export DS4_STREAM=1
export DS4_STREAM_WIN=1
export DS4_LAND=1
export DS4_STREAM_FORCE=1
export OMP_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=0

echo "=========================================================================="
echo "⚡ KireiStrataDS41-CUDA3090: High-Throughput Engine for RTX 3090 (sm_86)"
echo "=========================================================================="
echo "Host / Port    : $HOST:$PORT"
echo "Model Config   : $CONFIG_PATH"
echo "Engine Binary  : $ROOT_DIR/bin/kireistrata-dsv41"
echo "PCIe Stream    : DS4_STREAM=1, DS4_STREAM_FORCE=1 (Host-to-Device DMA)"
echo "DSpark Drafter : ENABLED (conf=0.65, block=3, speculative MTP)"
echo "CPU Topology   : 6 P-Cores bound (taskset -c 0-11, avoiding E-Core latency)"
echo "Target Hardware: NVIDIA GeForce RTX 3090 (24GB GDDR6X @ 936 GB/s)"
echo "=========================================================================="

cd "$ROOT_DIR"

# Lock execution to Intel Core i5-13500 Performance Cores (0-11)
exec taskset -c 0-11 "$VENV_PYTHON" "$SERVER_SCRIPT" \
  --engine strata \
  --config "$CONFIG_PATH" \
  --host "$HOST" \
  --port "$PORT"
