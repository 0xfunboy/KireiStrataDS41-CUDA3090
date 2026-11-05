#!/usr/bin/env bash
# bench-cuda3090.sh - Benchmark DeepSeek V4.1 Flash on RTX 3090 with Kirei+Strata optimizations
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

ENGINE_BIN="$ROOT_DIR/bin/kireistrata-dsv41"
PACK_DIR="${PACK_PATH:-/home/funboy/Strata-data/packs/deepseek-v4.1-flash-ist-das-2.00bpw}"

if [[ ! -x "$ENGINE_BIN" ]]; then
    echo "❌ Engine binary not found at $ENGINE_BIN"
    echo "👉 Run bash $SCRIPT_DIR/build.sh first."
    exit 1
fi

TOKENS="${1:-32}"
EXPERTS="${2:-5}"

export DS4_STREAM=1
export DS4_STREAM_WIN=1
export DS4_LAND=1
export DS4_STREAM_FORCE=1
export OMP_NUM_THREADS=6
export CUDA_VISIBLE_DEVICES=0

echo ">>> Running KireiStrataDS41 Benchmark ($TOKENS tokens, $EXPERTS experts/token)..."

exec taskset -c 0-11 "$ENGINE_BIN" \
  --pack "$PACK_DIR" \
  --ids 1,2,3,4 \
  --n "$TOKENS" \
  --max-context 16384 \
  --dspark on \
  --dspark-conf 0.65 \
  --dspark-block 3 \
  --cpu-threads 6 \
  --experts "$EXPERTS"
