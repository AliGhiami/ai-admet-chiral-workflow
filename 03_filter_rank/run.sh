#!/bin/bash
set -e

echo "=== Node 03: Filter & Rank ==="
mkdir -p outputs

TOP_N="${PARAM_TOP_N:-20}"
FILTER_PRESET="${PARAM_FILTER_PRESET:-safe}"

echo "Parameters: top_n='$TOP_N', filter_preset='$FILTER_PRESET'"

python filter_rank.py \
  --top_n "$TOP_N" \
  --filter_preset "$FILTER_PRESET"

echo "=== Node 03 complete ==="
