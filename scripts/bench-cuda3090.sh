#!/usr/bin/env bash
# bench-cuda3090.sh - Benchmark DeepSeek V4.1 Flash on RTX 3090 with Kirei+Strata optimizations
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

ENGINE_BIN="/home/funboy/strata-repo/engine-dsv41/0.1.56-linux-x86_64-cuda-cuda13/strata-dsv41"
PACK_DIR="/home/funboy/Strata-data/packs/deepseek-v4.1-flash-ist-das-2.00bpw"
LIB_DIR="/home/funboy/strata-repo/engine-dsv41/0.1.56-linux-x86_64-cuda-cuda13"

TOKENS="${1:-32}"
EXPERTS="${2:-5}"

export DS4_STREAM=1
export DS4_STREAM_WIN=1
export DS4_LAND=1
export DS4_STREAM_FORCE=1
export OMP_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$LIB_DIR:${LD_LIBRARY_PATH:-}"

echo ">>> Running KireiStrataDS41 Benchmark ($TOKENS tokens, $EXPERTS experts/token)..."

taskset -c 0-11 "$ENGINE_BIN" \
  --pack "$PACK_DIR" \
  --ids 1,2,3,4 \
  --n "$TOKENS" \
  --max-context 16384 \
  --dspark on \
  --dspark-conf 0.65 \
  --dspark-block 3 \
  --cpu-threads 6 \
  --experts "$EXPERTS"

