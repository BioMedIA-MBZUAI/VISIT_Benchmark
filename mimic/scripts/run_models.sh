# Shared model table for scripts/run_echo.sh / run_cxr.sh / run_ecg.sh. Sourced, not run.
#
# Each run goes to its own folder:
#   mimic_<modality>_dataset/outputs/encounters/$RUN_BATCH/<model>/
# with the run, its scores, judge scores and logs/ together (encounter_core/run_layout.py).
#
# Every model is an open model on its own vLLM server (serving/serve_vllm.sh <key>), no
# API key. Servers are reached at http://$VLLM_HOST:<port>/v1 (VLLM_HOST defaults to
# localhost); <PREFIX>_API_BASE (e.g. QWEN9_API_BASE) points one model elsewhere.

MODEL_NAMES="qwen qwen_think gemma gemma_think nemotron qwen9 qwen9_think gemma12 gemma12_think nemotron12 nemotron12_think glm glm_think glm9 glm9_think inkling inkling_think medgemma2 medgemma2_think"

# Sets LLM, VLM_BACKEND, VLM_MODEL for one short model name (the run folder name).
# Returns 1 for an unknown name. The served model reads the echo / CXR images itself.
model_config() {
  case "$1" in
    qwen)   LLM=qwen3.8-server;    VLM_BACKEND=openai; VLM_MODEL=Qwen/Qwen3.8-27B
            export QWEN_ENABLE_THINKING=0 QWEN_MAX_TOKENS=4096 QWEN_TIMEOUT=600 ;;
    # Qwen 3.8 27B with thinking ON (all earlier qwen runs were thinking off). Own folder.
    qwen_think) LLM=qwen3.8-server; VLM_BACKEND=openai; VLM_MODEL=Qwen/Qwen3.8-27B
            export QWEN_ENABLE_THINKING=1 QWEN_MAX_TOKENS=8192 QWEN_TIMEOUT=1800 ;;
    gemma)  LLM=gemma4-31b-server; VLM_BACKEND=openai; VLM_MODEL=google/gemma-4-31B-it
            export GEMMA_ENABLE_THINKING=0 GEMMA_MAX_TOKENS=4096 ;;
    # Same server and weights with thinking ON (Gemma has on / off only, no "low").
    # Physician, patient and vision reader all think. Own folder: <batch>/gemma_think/.
    # Thinking tokens count as output, so the output limit is higher.
    gemma_think) LLM=gemma4-31b-server; VLM_BACKEND=openai; VLM_MODEL=google/gemma-4-31B-it
            export GEMMA_ENABLE_THINKING=1 GEMMA_MAX_TOKENS=8192 ;;
    # Nemotron 3 Nano Omni 30B-A3B (port 8125).
    # Thinking with a budget of 512 tokens per call: this model's "low" setting.
    nemotron) LLM=nemotron3-omni-server; VLM_BACKEND=openai
            VLM_MODEL=nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16
            export NEMOTRON_ENABLE_THINKING=1 NEMOTRON_REASONING_BUDGET=512 NEMOTRON_MAX_TOKENS=4096 ;;
    # Small models (ports 8126 / 8127 / 8128).
    # <name> = thinking off (as qwen and gemma), <name>_think = thinking on, own folder.
    # Thinking tokens count as output, so the _think versions get a higher output limit;
    # Qwen3.5-9B thinks the longest (3,000 tokens were not enough for a short question).
    qwen9|qwen9_think) LLM=qwen3.5-9b-server; VLM_BACKEND=openai; VLM_MODEL=Qwen/Qwen3.5-9B
            if [[ "$1" == *_think ]]; then export QWEN9_ENABLE_THINKING=1 QWEN9_MAX_TOKENS=4096 QWEN9_TIMEOUT=1800
            else export QWEN9_ENABLE_THINKING=0 QWEN9_MAX_TOKENS=4096 QWEN9_TIMEOUT=600; fi ;;
    gemma12|gemma12_think) LLM=gemma4-12b-server; VLM_BACKEND=openai; VLM_MODEL=google/gemma-4-12B-it
            if [[ "$1" == *_think ]]; then export GEMMA12_ENABLE_THINKING=1 GEMMA12_MAX_TOKENS=4096 GEMMA12_TIMEOUT=1800
            else export GEMMA12_ENABLE_THINKING=0 GEMMA12_MAX_TOKENS=4096 GEMMA12_TIMEOUT=600; fi ;;
    nemotron12|nemotron12_think) LLM=nemotron-nano-12b-vl-server; VLM_BACKEND=openai
            VLM_MODEL=nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16
            if [[ "$1" == *_think ]]; then export NEMOTRON12_ENABLE_THINKING=1 NEMOTRON12_MAX_TOKENS=4096 NEMOTRON12_TIMEOUT=1800
            else export NEMOTRON12_ENABLE_THINKING=0 NEMOTRON12_MAX_TOKENS=4096 NEMOTRON12_TIMEOUT=600; fi ;;
    # GLM-4.6V FP8 (2 GPUs, port 8129) and GLM-4.6V-Flash 9B (port 8130). <name> = thinking off; <name>_think = thinking
    # on with a 512-token budget per call, the same "low" setting as nemotron.
    glm|glm_think) LLM=glm4.6v-server; VLM_BACKEND=openai; VLM_MODEL=zai-org/GLM-4.6V-FP8
            if [[ "$1" == *_think ]]; then export GLM_ENABLE_THINKING=1 GLM_REASONING_BUDGET=512 GLM_MAX_TOKENS=4096 GLM_TIMEOUT=1800
            else export GLM_ENABLE_THINKING=0 GLM_MAX_TOKENS=4096 GLM_TIMEOUT=600; fi ;;
    glm9|glm9_think) LLM=glm4.6v-flash-server; VLM_BACKEND=openai; VLM_MODEL=zai-org/GLM-4.6V-Flash
            if [[ "$1" == *_think ]]; then export GLM9_ENABLE_THINKING=1 GLM9_REASONING_BUDGET=512 GLM9_MAX_TOKENS=4096 GLM9_TIMEOUT=1800
            else export GLM9_ENABLE_THINKING=0 GLM9_MAX_TOKENS=4096 GLM9_TIMEOUT=600; fi ;;
    # Inkling 2 Mini (thinkingmachines, port 8131). _think = effort "low".
    inkling|inkling_think) LLM=inkling2-mini-server; VLM_BACKEND=openai; VLM_MODEL=thinkingmachines/Inkling-2-Mini
            if [[ "$1" == *_think ]]; then export INKLING_ENABLE_THINKING=1 INKLING_REASONING_EFFORT=low INKLING_MAX_TOKENS=4096 INKLING_TIMEOUT=1800
            else export INKLING_ENABLE_THINKING=0 INKLING_MAX_TOKENS=4096 INKLING_TIMEOUT=600; fi ;;
    # MedGemma 2 26B MoE (port 8132). Gemma 4 based: thinking on / off only, like gemma;
    # <name>_think = thinking on, own folder.
    medgemma2|medgemma2_think) LLM=medgemma2-26b-server; VLM_BACKEND=openai; VLM_MODEL=google/medgemma-2-26B-A4B-it
            if [[ "$1" == *_think ]]; then export MEDGEMMA2_ENABLE_THINKING=1 MEDGEMMA2_MAX_TOKENS=8192 MEDGEMMA2_TIMEOUT=1800
            else export MEDGEMMA2_ENABLE_THINKING=0 MEDGEMMA2_MAX_TOKENS=4096 MEDGEMMA2_TIMEOUT=600; fi ;;
    *) return 1 ;;
  esac
  return 0
}

# Shared settings for every run.
export PYTHONPATH="${PYTHONPATH:-.}"
export PYTHONUNBUFFERED=1   # show per-case progress live (output goes through tee)
# Thinking is set per model name in model_config (<name> = off, <name>_think = on).
export ECHO_FRAMES="${ECHO_FRAMES:-24}"          # echo stills per clip, every model
export QWEN_ECHO_MODE="${QWEN_ECHO_MODE:-frames}" # echo as stills (not native video), every model
export FOLLOWUP_QUESTION="${FOLLOWUP_QUESTION:-on}"
# Cases sent at the same time. The cohort runs in rounds of this size (100 cases at
# CONCURRENCY=10 = 10 rounds of 10; each round waits for all its cases). Default 1.
export CONCURRENCY="${CONCURRENCY:-1}"

# Batch folder for this round of runs (same default as encounter_core/run_layout.py).
export RUN_BATCH="${RUN_BATCH:-oracle_low_labs_2026-11}"

# Routing. ROUTE=llm: an LLM triage router picks cardiology / pulmonology
# from the chief complaint and opening line, with up to ROUTE_QUESTIONS patient questions
# (default 2), then the specialist encounter runs as usual. The run goes to its own
# folder, <model>_route_q<N>, so it never mixes with the oracle runs.
ROUTE_TAG=""
[[ "${ROUTE:-oracle}" == "llm" ]] && ROUTE_TAG="_route_q${ROUTE_QUESTIONS:-2}"
COMMON_ARGS=(
  --subset "${SUBSET:-initial}"   # SUBSET=additions runs only the cohort-expansion cases
  --route "${ROUTE:-oracle}"   # ROUTE=llm: triage router first (see ROUTE_QUESTIONS below)
  --physician llm
  --patient llm
  --eval-mode diagnosis
  --followup-question "$FOLLOWUP_QUESTION"
)
[[ "${ROUTE:-oracle}" == "llm" ]] && COMMON_ARGS+=(--route-questions "${ROUTE_QUESTIONS:-2}")

# run_modality <dataset> <extra args...> -- <model names...>
# Runs each model in turn; a failed model does not stop the others.
# DRY_RUN=1 prints the commands without running them.
# RESUME=1 finishes each model's newest unfinished run instead of starting a new one
# (skips saved cases; refuses if the settings differ from that run).
run_modality() {
  local dataset="$1"; shift
  local extra=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do extra+=("$1"); shift; done
  [[ "${1:-}" == "--" ]] && shift
  if [[ $# -eq 0 ]]; then
    echo "Usage: $0 <model> [model ...]   models: $MODEL_NAMES" >&2
    return 2
  fi
  local failed=() name stamp log out
  for name in "$@"; do
    if ! model_config "$name"; then
      echo "Unknown model '$name'. Choose from: $MODEL_NAMES" >&2
      failed+=("$name"); continue
    fi
    local vlm_args=(--vlm "$VLM_BACKEND" --vlm-model "$VLM_MODEL")
    local resume_args=()
    [[ -n "${RESUME:-}" ]] && resume_args=(--resume latest)
    # RESUME=auto: finish an unfinished run, re-run the error cases of a finished one,
    # start a new run when there is none, and do nothing when the run is complete and clean.
    [[ "${RESUME:-}" == "auto" ]] && resume_args=(--resume auto)
    [[ "$dataset" == "ecg" ]] && vlm_args=(--vlm stub)   # ECG uses the NeuroKit2 + ECGFounder readout
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    out="mimic_${dataset}_dataset/outputs/encounters/${RUN_BATCH}/${name}${ROUTE_TAG}"
    [[ -z "${DRY_RUN:-}" ]] && mkdir -p "$out/logs"
    log="$out/logs/run_${stamp}${RESUME:+_resume}.log"
    if [[ -n "${DRY_RUN:-}" ]]; then
      echo "[dry run] python -m encounter_core.runner.run_encounter --dataset $dataset ${COMMON_ARGS[*]} --llm $LLM ${vlm_args[*]} ${extra[*]} ${resume_args[*]} --concurrency $CONCURRENCY --output $out"
      continue
    fi
    echo "=== $dataset · $name (llm=$LLM, vlm=${vlm_args[*]}, concurrency=$CONCURRENCY) → $log"
    if python -m encounter_core.runner.run_encounter --dataset "$dataset" \
         "${COMMON_ARGS[@]}" --llm "$LLM" "${vlm_args[@]}" "${extra[@]}" "${resume_args[@]}" \
         --concurrency "$CONCURRENCY" --output "$out" 2>&1 | tee "$log"; then
      echo "=== done: $dataset · $name"
    else
      echo "=== FAILED: $dataset · $name (see $log)" >&2
      failed+=("$name")
    fi
  done
  if [[ ${#failed[@]} -gt 0 ]]; then
    echo "Not completed: ${failed[*]}" >&2
    return 1
  fi
}
