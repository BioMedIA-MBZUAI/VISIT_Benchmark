#!/usr/bin/env bash
# Triage router only (no specialist encounter): the LLM picks cardiology / pulmonology
# from the chief complaint and opening line, with up to N patient questions, on the full
# cohort (echo + CXR + ECG, initial + additions). One run per question budget.
#
#   ./scripts/run_route_only.sh qwen_think gemma_think
#   QUESTIONS="0 2 5" CONCURRENCY=10 ./scripts/run_route_only.sh qwen_think
#
# Models and thinking settings come from scripts/run_models.sh (same names as the
# oracle runs). Output: outputs/encounters/routing_2026-11/<model>/q<N>/ (one file per
# subset). RESUME=auto finishes unfinished files and skips finished ones.
set -uo pipefail
cd "$(dirname "$0")/.."      # project root
source scripts/run_models.sh

QUESTIONS="${QUESTIONS:-0 1 2 3 4 5}"
ROUTING_DIR="${ROUTING_DIR:-outputs/encounters/routing_2026-11}"
[[ $# -eq 0 ]] && { echo "Usage: $0 <model> [model ...]   models: $MODEL_NAMES" >&2; exit 2; }

failed=()
for name in "$@"; do
  model_config "$name" || { echo "Unknown model '$name'" >&2; failed+=("$name"); continue; }
  for q in $QUESTIONS; do
    for subset in initial additions; do
      out="$ROUTING_DIR/$name/q$q"
      mkdir -p "$out/logs"
      log="$out/logs/route_only_${subset}_$(date -u +%Y%m%dT%H%M%SZ).log"
      resume_args=()
      [[ "${RESUME:-}" == "auto" ]] && resume_args=(--resume auto)
      echo "=== route only · $name · q=$q · $subset → $log"
      if ! python -m encounter_core.runner.run_encounter --dataset mixed --subset "$subset" \
           --route llm --route-only --route-questions "$q" --patient llm \
           --llm "$LLM" "${resume_args[@]}" --concurrency "$CONCURRENCY" \
           --output "$out" 2>&1 | tee "$log"; then
        failed+=("$name q$q $subset")
      fi
    done
  done
done
[[ ${#failed[@]} -gt 0 ]] && { echo "Not completed: ${failed[*]}" >&2; exit 1; }
echo "Done. Accuracy per run: the _scores.json next to each run file (routing.accuracy)."
