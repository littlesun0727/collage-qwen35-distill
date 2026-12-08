#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
test -f "$repo/training/preview_report.py" || { echo 'Run from the collage-qwen35-distill repository root.' >&2; exit 1; }
: "${MODEL_DIR:?Set MODEL_DIR to the local Qwen3.5-9B model directory}"
: "${V5_DIR:?Set V5_DIR to the complete v5 snapshot (reusing images/)}"
export PYTHONPATH="$repo/training${PYTHONPATH:+:$PYTHONPATH}"
exec python "$repo/training/run_epochs_a100.py" --model "$MODEL_DIR" --images "$V5_DIR/images" \
  --bundle-data "$repo/training/a100_v6_data" \
  --pe short --gpus "${GPUS:-0,1,2,3}" --master-port "${MASTER_PORT:-29501}" \
  --output "${OUTPUT_DIR:-$repo/runs/a100-v6-short-$(date +%Y%m%d-%H%M%S)}" "$@"
