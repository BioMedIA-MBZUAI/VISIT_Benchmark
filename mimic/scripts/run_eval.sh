#!/usr/bin/env bash
# Score every finished run of one modality with the small open judges (GREEN of the
# final diagnosis + the follow-up question: EchoQA / CXR / ECG primary diagnosis).
#
#   SAME_FAMILY=1 ./scripts/run_eval.sh echo                 # all four judges on every run
#   SAME_FAMILY=1 JOBS=10 ./scripts/run_eval.sh cxr qwen9    # one judge, 10 run files at once
#   MODELS="qwen9 gemma12_think" ./scripts/run_eval.sh ecg   # only these model folders
#   FILL=1 ./scripts/run_eval.sh echo                        # judge only cases with no GREEN yet
#                                                            # (parse/API failures, empty references)
#   ./scripts/run_eval.sh summary echo                       # quick per-run table
#
# Judges (each on its own vLLM server, thinking off; serving/serve_vllm.sh <judge>):
#   qwen9 = Qwen3.5-9B, gemma12 = Gemma 4 12B, nemotron12 = Nemotron Nano 12B v2 VL,
#   glm9 = GLM-4.6V-Flash 9B.
# By default a judge skips the runs of its own model family (qwen9 skips Qwen runs, and so
# on). SAME_FAMILY=1 lets every judge score every run (that is how the paper's runs were
# scored). results/pooled_summary.py then reports GREEN with the own-family judge and
# without it; the paper's table uses the mean of the judges outside the model's family.
#
# Scores the runs of the current batch: mimic_<modality>_dataset/outputs/encounters/$RUN_BATCH/<model>/<run>.jsonl.
# One scores file per run and judge, next to the run: <run>_scores_judge-<judge>.json;
# its log goes to <model>/logs/eval_<judge>.log.
# Unfinished runs (status != complete) are skipped; finish them with RESUME=1 first.
# Already-scored (run, judge) pairs are skipped unless FORCE=1. DRY_RUN=1 prints only.
# Cases come from $ENCOUNTER_DATASET_ROOT/cases/<modality>/ (see encounter_core/media_paths.py).
set -uo pipefail
cd "$(dirname "$0")/.."      # project root
export RUN_BATCH="${RUN_BATCH:-oracle_low_labs_2026-11}"   # same default as encounter_core/run_layout.py
export PYTHONPATH="${PYTHONPATH:-.}"
export PYTHONUNBUFFERED=1

# Judges: thinking off, fixed here.
export QWEN9_ENABLE_THINKING=0 GEMMA12_ENABLE_THINKING=0 NEMOTRON12_ENABLE_THINKING=0 GLM9_ENABLE_THINKING=0

ALL_JUDGES="qwen9 gemma12 nemotron12 glm9"

judge_config() {   # sets JUDGE_MODEL, JUDGE_FAMILY
  case "$1" in
    qwen9)      JUDGE_MODEL=qwen3.5-9b-server;           JUDGE_FAMILY=qwen ;;
    gemma12)    JUDGE_MODEL=gemma4-12b-server;           JUDGE_FAMILY=gemma ;;
    nemotron12) JUDGE_MODEL=nemotron-nano-12b-vl-server; JUDGE_FAMILY=nvidia ;;
    glm9)       JUDGE_MODEL=glm4.6v-flash-server;        JUDGE_FAMILY=zai ;;
    *) return 1 ;;
  esac
}

run_family() {     # family of the model that produced a run file
  case "$(basename "$1")" in
    *_llm-qwen*)      echo qwen ;;
    *_llm-gemma*)     echo gemma ;;
    *_llm-medgemma*)  echo gemma ;;   # MedGemma 2 is built on Gemma 4
    *_llm-*nemotron*) echo nvidia ;;
    *_llm-glm*)       echo zai ;;
    *_llm-inkling*)   echo thinkingmachines ;;
    *)                echo unknown ;;
  esac
}

if [[ "${1:-}" == "summary" ]]; then
  exec python -m encounter_core.eval.aggregate_judges "${2:?Usage: $0 summary echo|cxr|ecg}"
fi

mod="${1:-}"; shift || true
judges="${*:-$ALL_JUDGES}"
pack="${ENCOUNTER_DATASET_ROOT:-$(python -c 'from encounter_core.media_paths import DATASET_PACK; print(DATASET_PACK)')}"
case "$mod" in
  echo) backend="$pack/cases/echo/initial_subset.jsonl"
        additions_backend="$pack/cases/echo/additions.jsonl" ;;
  cxr)  backend="$pack/cases/cxr/cxr_case_bundles_initial_subset.jsonl"
        additions_backend="$pack/cases/cxr/cxr_case_bundles_additions.jsonl" ;;
  ecg)  backend="$pack/cases/ecg/ecg_case_bundles_initial_subset.jsonl"
        additions_backend="$pack/cases/ecg/ecg_case_bundles_additions.jsonl" ;;
  *) echo "Usage: $0 echo|cxr|ecg [judge ...]   |   $0 summary echo|cxr|ecg" >&2; exit 2 ;;
esac
for j in $judges; do judge_config "$j" || { echo "Unknown judge '$j' (choose: $ALL_JUDGES)" >&2; exit 2; }; done

failed=()
JOBS="${JOBS:-1}"                 # JOBS=10: judge 10 run files at once (servers take 12 requests)
failed_file="$(mktemp)"
shopt -s nullglob
runs=(mimic_${mod}_dataset/outputs/encounters/${RUN_BATCH}/*/*.jsonl)
[[ ${#runs[@]} -eq 0 ]] && { echo "No runs in mimic_${mod}_dataset/outputs/encounters/${RUN_BATCH}/"; exit 0; }
for f in "${runs[@]}"; do
  status="$(head -1 "$f" | python -c 'import json,sys; print(json.load(sys.stdin)["run_config"].get("status"))' 2>/dev/null)"
  if [[ "$status" != "complete" ]]; then
    echo "skip run (status=$status; finish it with RESUME=1): $(basename "$f")"; continue
  fi
  # MODELS="qwen gemma_think qwen9" judges only the runs in those model folders.
  if [[ -n "${MODELS:-}" ]] && [[ " $MODELS " != *" $(basename "$(dirname "$f")") "* ]]; then continue; fi
  fam="$(run_family "$f")"
  [[ "$fam" == unknown ]] && { echo "skip run (unknown model family): $(basename "$f")"; continue; }
  for j in $judges; do
    judge_config "$j"
    [[ "$JUDGE_FAMILY" == "$fam" && -z "${SAME_FAMILY:-}" ]] && continue
    out="${f%.jsonl}_scores_judge-${j}.json"
    if [[ -n "${FILL:-}" ]]; then
      [[ -e "$out" ]] || { echo "skip (no main-pass scores from $j yet): $(basename "$f")"; continue; }
    elif [[ -e "$out" && -z "${FORCE:-}" ]]; then
      echo "skip (already scored by $j; FORCE=1 to redo): $(basename "$f")"; continue
    fi
    run_backend="$backend"                                 # cohort-expansion runs use the additions cases
    [[ "$(basename "$f")" == *_additions_* ]] && run_backend="${additions_backend}"
    if [[ -n "${FILL:-}" ]]; then
      pass="fill"
      cmd=(python -m encounter_core.eval.fill_missing_green "$f" --scores "$out"
           --judge-model "$JUDGE_MODEL" --backend "$run_backend")
      [[ -n "${DRY_RUN:-}" ]] && { "${cmd[@]}" --dry-run; continue; }
    else
      pass="main"
      cmd=(python -m encounter_core.eval.score_encounter "$f" --diagnosis_gt --green-echo
           --judge-model "$JUDGE_MODEL" --backend "$run_backend" --output "$out")
    fi
    if [[ -n "${DRY_RUN:-}" ]]; then echo "[dry run] $pass pass, judge=$j  $(basename "$f")"; continue; fi
    echo "=== $pass pass: $(basename "$f") with $j ($JUDGE_MODEL)"
    mkdir -p "$(dirname "$f")/logs"
    log="$(dirname "$f")/logs/eval_${j}$([[ -n "${FILL:-}" ]] && echo _fill).log"
    if (( JOBS <= 1 )); then
      if ! "${cmd[@]}" 2>&1 | tee "$log"; then
        failed+=("$(basename "$f") [$j]")
      fi
    else
      # JOBS=N: up to N (run, judge) pairs at once, each its own process and scores
      # file; output goes to one log per run file, not to the screen.
      log="${log%.log}_$([[ "$(basename "$f")" == *_additions_* ]] && echo additions || echo initial).log"
      while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
      (
        if "${cmd[@]}" > "$log" 2>&1; then
          echo "    done:   $(basename "$f") with $j"
        else
          echo "    FAILED: $(basename "$f") with $j  (see $log)"
          echo "$(basename "$f") [$j]" >> "$failed_file"
        fi
      ) &
    fi
  done
done
if (( JOBS > 1 )); then
  wait
  while IFS= read -r line; do failed+=("$line"); done < "$failed_file"
fi
rm -f "$failed_file"
if [[ ${#failed[@]} -gt 0 ]]; then
  printf 'Not scored:\n'; printf '  %s\n' "${failed[@]}"; exit 1
fi
echo "Done. Pooled tables: python results/pooled_summary.py && python results/token_summary.py"
