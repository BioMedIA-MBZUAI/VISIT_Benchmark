#!/usr/bin/env bash
# NV-Reason-CT alone writes the report (no agent), for every cancer.
#   bash scripts/run_nv_reason_baseline.sh
# Output: outputs/encounters/<cancer>_nv_reason_only.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
OUT=${CANCER_OUTPUT_DIR:-outputs}/encounters
for cancer in ${CANCERS:-liver kidney pancreas}; do
  $PY run_nv_reason_baseline.py --cancer "$cancer" --cohort expanded --resume \
    --output "$OUT/${cancer}_nv_reason_only.jsonl"
done
