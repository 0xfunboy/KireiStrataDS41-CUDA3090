#!/usr/bin/env bash
# run-server.sh - High-throughput OpenAI HTTP server for DeepSeek V4.1 on RTX 3090
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PORT="${1:-8085}"
HOST="${2:-0.0.0.0}"

CONFIG_PATH="$ROOT_DIR/config/cuda3090-optimized.json"
VENV_PYTHON="/home/funboy/strata-repo/.venv/bin/python"
SERVER_SCRIPT="/home/funboy/strata-repo/serve/server.py"
LIB_DIR="/home/funboy/strata-repo/engine-dsv41/0.1.56-linux-x86_64-cuda-cuda13"

# 1. Performance Environment Variables
export DS4_STREAM=1
export DS4_STREAM_WIN=1
export DS4_LAND=1
export DS4_STREAM_FORCE=1
export OMP_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$LIB_DIR:${LD_LIBRARY_PATH:-}"

echo "=========================================================================="
echo "⚡ KireiStrataDS41-CUDA3090: High-Throughput Engine for RTX 3090 (sm_86)"
echo "=========================================================================="
echo "Host / Port    : $HOST:$PORT"
echo "Model Config   : $CONFIG_PATH"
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

