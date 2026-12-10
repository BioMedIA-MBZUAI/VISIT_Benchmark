#!/usr/bin/env bash
# Physician-agent runs behind the tier-2 table: every physician at reasoning
# effort low, on the expanded cohort, predicted lesion masks ("_gt": reference
# masks, the GT-mask ablation). Resumable: rerun to finish an interrupted run.
#
#   bash scripts/run_physicians.sh flash terra            # all three cancers
#   CANCERS="kidney" bash scripts/run_physicians.sh qwen   # one cancer
#
# Names: terra, sol, astra (OPENAI_API_KEY); opus, sonnet, sonnet_gt (ANTHROPIC_API_KEY);
#        argon, flash, flash_gt (GEMINI_API_KEY); qwen, qwen_gt (vLLM server at QWEN_BASE_URL).
# Output: outputs/encounters/<cancer>_<run>.jsonl (the names run_cross_judge.py reads).
set -euo pipefail

[[ $# -gt 0 ]] || { echo "usage: bash scripts/run_physicians.sh terra|sol|astra|opus|sonnet|sonnet_gt|argon|flash|flash_gt|qwen|qwen_gt ..." >&2; exit 1; }
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export GPT_REASONING_EFFORT=low CLAUDE_EFFORT=low GEMINI_REASONING_EFFORT=low QWEN_REASONING_EFFORT=low
read -r -a CANCER_LIST <<< "${CANCERS:-liver kidney pancreas}"
OUT=${CANCER_OUTPUT_DIR:-outputs}/encounters

for name in "$@"; do
  EXTRA=()
  case "$name" in
    terra)    PRESET=gpt-6.1-terra;     RUN=gpt61_terra ;;
    sol)      PRESET=gpt-6.1-sol;       RUN=gpt61_sol ;;
    astra)    PRESET=gpt-6-astra;       RUN=gpt6_astra ;;
    opus)     PRESET=claude-opus-5-5;   RUN=claude_opus55 ;;
    sonnet)   PRESET=claude-sonnet-5-5; RUN=claude_sonnet55 ;;
    sonnet_gt) PRESET=claude-sonnet-5-5; RUN=claude_sonnet55_gt; EXTRA=(--use-reference-tumor-mask) ;;
    argon)    PRESET=gemini-4-argon;    RUN=gemini4_argon ;;
    flash)    PRESET=gemini-3.8-flash;  RUN=gemini38_flash ;;
    flash_gt) PRESET=gemini-3.8-flash;  RUN=gemini38_flash_gt; EXTRA=(--use-reference-tumor-mask) ;;
    qwen)     PRESET=;                  RUN=qwen38_27b ;;
    qwen_gt)  PRESET=;                  RUN=qwen38_27b_gt; EXTRA=(--use-reference-tumor-mask) ;;
    *) echo "Unknown name '$name'." >&2; exit 1 ;;
  esac
  for cancer in "${CANCER_LIST[@]}"; do
    echo "=== $name / $cancer ==="
    LLM=(); [[ -n $PRESET ]] && LLM=(--llm "$PRESET")
    $PY run_all_cases.py --cancer "$cancer" "${LLM[@]}" \
      --max-tool-calls 20 --case-timeout-minutes 30 --segmentation-device cuda \
      --cohort expanded "${EXTRA[@]}" --resume \
      --output "$OUT/${cancer}_${RUN}.jsonl"
  done
done
