#!/usr/bin/env bash
# CXR runs, one or more models in turn (oracle routing unless ROUTE=llm).
#   ./scripts/run_cxr.sh qwen9
#   CONCURRENCY=10 ./scripts/run_cxr.sh qwen_think gemma_think
# Models: see MODEL_NAMES in scripts/run_models.sh. Each needs its vLLM server up.
# Options (env): SUBSET=initial|additions, ROUTE=llm, ROUTE_QUESTIONS,
#   FOLLOWUP_QUESTION=on|off (default on), RESUME=1|auto, DRY_RUN=1.
set -uo pipefail
cd "$(dirname "$0")/.."      # project root
source scripts/run_models.sh
run_modality cxr -- "$@"
