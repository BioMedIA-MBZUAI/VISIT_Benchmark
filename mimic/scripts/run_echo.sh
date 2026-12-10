#!/usr/bin/env bash
# Echo runs, one or more models in turn (oracle routing unless ROUTE=llm).
#   ./scripts/run_echo.sh qwen9
#   CONCURRENCY=10 ./scripts/run_echo.sh qwen_think gemma_think glm9_think
#   SUBSET=additions ./scripts/run_echo.sh qwen_think      # the cohort-expansion cases
#   ROUTE=llm ROUTE_QUESTIONS=2 ./scripts/run_echo.sh qwen_think   # router first
# Models: see MODEL_NAMES in scripts/run_models.sh. Each needs its vLLM server up.
# Options (env): ECHO_STRUCTURE=include|exclude (default include),
#   FOLLOWUP_QUESTION=on|off (default on), ECHO_FRAMES (default 24), RESUME=1|auto, DRY_RUN=1.
set -uo pipefail
cd "$(dirname "$0")/.."      # project root
source scripts/run_models.sh
run_modality echo --echo-structure "${ECHO_STRUCTURE:-include}" -- "$@"
