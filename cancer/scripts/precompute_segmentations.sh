#!/usr/bin/env bash
# Segmentation cache for the whole cohort (optional: the tools segment on demand
# otherwise). Two shards on one GPU; set CUDA_VISIBLE_DEVICES per shard to split GPUs.
#   bash scripts/precompute_segmentations.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
OUT=${CANCER_OUTPUT_DIR:-outputs}/segmentations
mkdir -p "$OUT"
$PY precompute_segmentations.py --cohort expanded --shard 0/2 > "$OUT/precompute_0.log" 2>&1 &
P0=$!
$PY precompute_segmentations.py --cohort expanded --shard 1/2 > "$OUT/precompute_1.log" 2>&1 &
P1=$!
trap 'kill $P0 $P1 2>/dev/null' INT TERM
status=0
wait $P0 || status=1
wait $P1 || status=1
tail -n1 "$OUT/precompute_0.log" "$OUT/precompute_1.log"
exit $status
