#!/usr/bin/env bash
# Tier-2 cross-family judging, then the aggregate table.
#   1. reference findings for all three cancers (Qwen judge; skips cases already extracted)
#   2. every judge x cancer pair in parallel; each writes outputs/evaluation/tier2x_<cancer>_<judge>/
#   3. outputs/evaluation/tier2x_aggregate.{md,csv}
# Rerunning resumes: finished verdicts are kept.
#
#   bash scripts/run_judges.sh             # predicted-mask runs and the NV-Reason baseline
#   MASK=gt bash scripts/run_judges.sh     # the GT-mask ablation runs
#
# Needs: Qwen server at QWEN_BASE_URL, OPENAI_API_KEY (terra), ANTHROPIC_API_KEY (sonnet),
#        GEMINI_API_KEY (gemini). A judge whose key is missing is skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
MASK=${MASK:-pred}
QWEN_URL=${QWEN_BASE_URL:-http://127.0.0.1:8123/v1}
LOGS=${CANCER_OUTPUT_DIR:-outputs}/logs
mkdir -p "$LOGS"
CANCERS=(liver kidney pancreas)

curl -sf -m 5 "$QWEN_URL/models" > /dev/null \
  || { echo "No Qwen server at $QWEN_URL; it is needed for references and the qwen judge." >&2; exit 1; }

echo "[$(date +%H:%M)] 1/3 reference findings"
pids=()
for cancer in "${CANCERS[@]}"; do
  $PY -c "
import run_cross_judge as x
ids = x.cohort_ids('$cancer')
refs = x.ensure_references('$cancer', ids, '$QWEN_URL')
print('$cancer: references for', sum(c in refs for c in ids), 'of', len(ids), 'cases')
" > "$LOGS/refs_$cancer.log" 2>&1 &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
for cancer in "${CANCERS[@]}"; do tail -n 1 "$LOGS/refs_$cancer.log"; done
[[ $failed -eq 0 ]] || { echo "Reference extraction failed; see $LOGS/refs_*.log, then rerun." >&2; exit 1; }

echo "[$(date +%H:%M)] 2/3 judging ($MASK runs)"
JUDGES=()
for j in qwen terra sonnet gemini; do
  case "$j" in
    terra)  [[ -n "${OPENAI_API_KEY:-}" ]]    || { echo "  skip terra: OPENAI_API_KEY not set"; continue; } ;;
    sonnet) [[ -n "${ANTHROPIC_API_KEY:-}" ]] || { echo "  skip sonnet: ANTHROPIC_API_KEY not set"; continue; } ;;
    gemini) [[ -n "${GEMINI_API_KEY:-}" ]]    || { echo "  skip gemini: GEMINI_API_KEY not set"; continue; } ;;
  esac
  JUDGES+=("$j")
done
declare -A job
for j in "${JUDGES[@]}"; do
  for cancer in "${CANCERS[@]}"; do
    $PY run_cross_judge.py judge "$j" --cancer "$cancer" --mask "$MASK" --qwen-url "$QWEN_URL" \
      > "$LOGS/judge_${j}_${cancer}.log" 2>&1 &
    job[$!]="$j/$cancer"
  done
done
bad=()
for p in "${!job[@]}"; do wait "$p" || bad+=("${job[$p]}"); done
if [[ ${#bad[@]} -gt 0 ]]; then
  echo "  failed: ${bad[*]} (see $LOGS/judge_<judge>_<cancer>.log; rerun this script to finish them)"
else
  echo "  all judging jobs finished"
fi

echo "[$(date +%H:%M)] 3/3 aggregate"
$PY run_cross_judge.py aggregate --mask all > "$LOGS/aggregate.log" 2>&1 \
  && echo "  wrote outputs/evaluation/tier2x_aggregate.{md,csv}" \
  || echo "  aggregate failed; see $LOGS/aggregate.log"
