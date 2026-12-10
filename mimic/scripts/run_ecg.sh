#!/usr/bin/env bash
# ECG runs, one or more models in turn (oracle routing unless ROUTE=llm). The ECG
# readout (NeuroKit2 + ECGFounder) runs locally on a GPU; no vision model is used.
#   ./scripts/run_ecg.sh qwen9
#   CONCURRENCY=10 ./scripts/run_ecg.sh qwen_think gemma_think
# Models: see MODEL_NAMES in scripts/run_models.sh. Each needs its vLLM server up.
# Options (env): CUDA_VISIBLE_DEVICES for the ECGFounder readout (default 0),
#   MIN_FREE_MIB (default 8000), SUBSET, ROUTE, ROUTE_QUESTIONS, FOLLOWUP_QUESTION,
#   RESUME=1|auto, DRY_RUN=1. ECGFOUNDER_CHECKPOINT: path to 12_lead_ECGFounder.pth.
set -uo pipefail
cd "$(dirname "$0")/.."      # project root
source scripts/run_models.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-8000}"
gpu="${CUDA_VISIBLE_DEVICES%%,*}"
free="$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
if [[ -n "$free" && "$free" -lt "$MIN_FREE_MIB" ]]; then
  echo "GPU $gpu has only ${free} MiB free (need ${MIN_FREE_MIB}). Set CUDA_VISIBLE_DEVICES to another GPU." >&2
  exit 1
fi
run_modality ecg -- "$@"
