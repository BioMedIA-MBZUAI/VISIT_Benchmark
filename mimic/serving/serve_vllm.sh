#!/usr/bin/env bash
# Serve one open model with vLLM (OpenAI-compatible API), with the settings used for the
# paper's runs. Runs in the foreground; start it in its own terminal / tmux window.
#
#   CUDA_VISIBLE_DEVICES=0 ./serving/serve_vllm.sh qwen9          # 1 GPU
#   CUDA_VISIBLE_DEVICES=0,1 TP=2 ./serving/serve_vllm.sh glm      # GLM-4.6V FP8 needs 2 GPUs
#
# Each model has its own port, the one encounter_core/runner/model_presets.py expects:
#   qwen 8123  gemma 8124  nemotron 8125  qwen9 8126  gemma12 8127  nemotron12 8128
#   glm 8129   glm9 8130   inkling 8131   medgemma2 8132
# The run scripts reach them at http://$VLLM_HOST:<port>/v1 (VLLM_HOST defaults to localhost).
#
# Overrides: PORT, TP, MAX_MODEL_LEN (32768), MAX_NUM_SEQS (12: up to 10 encounters at
# once), KV_CACHE (absolute KV-cache budget, per-model default below), VLLM_BIN (vllm).
# Extra arguments are passed to `vllm serve`.
#
# Versions: vLLM 0.31 for every model except Inkling 2 Mini, which needs a vLLM nightly
# (>= 0.34; set VLLM_BIN to that env's vllm). The runs were on 96 GiB Blackwell cards.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
KEY="${1:?usage: serve_vllm.sh qwen|gemma|nemotron|qwen9|gemma12|nemotron12|glm|glm9|inkling|medgemma2 [vllm args]}"
shift

MODEL_ARGS=()
case "$KEY" in
  qwen)      MODEL=Qwen/Qwen3.8-27B;      PORT_D=8123; RP=qwen3;  TP_=qwen3_coder; KV=16G ;;
  gemma)     MODEL=google/gemma-4-31B-it; PORT_D=8124; RP=gemma4; TP_=gemma4;      KV=24G ;;
  # Model code ships with the weights; RTX PRO cards need the Triton MoE backend.
  nemotron)  MODEL=nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16; PORT_D=8125
             RP=nemotron_v3; TP_=qwen3_coder; KV=4G
             MODEL_ARGS=(--trust-remote-code --moe-backend triton) ;;
  qwen9)     MODEL=Qwen/Qwen3.5-9B;       PORT_D=8126; RP=qwen3;  TP_=qwen3_coder; KV=8G ;;
  gemma12)   MODEL=google/gemma-4-12B-it; PORT_D=8127; RP=gemma4; TP_=gemma4;      KV=12G ;;
  # Thinking is switched with /think or /no_think in the system prompt (the client does
  # this); no reasoning parser fits, so thinking arrives in <think> tags and the client
  # strips it. Tool calls need the plugin in this folder.
  nemotron12) MODEL=nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16; PORT_D=8128
             RP=; TP_=nemotron_json; KV=4G
             MODEL_ARGS=(--trust-remote-code --video-pruning-rate 0
                         --tool-parser-plugin "$HERE/nemotron_v2_tool_parser.py") ;;
  glm)       MODEL=zai-org/GLM-4.6V-FP8;   PORT_D=8129; RP=glm45;   TP_=glm45;   KV=4G ;;
  glm9)      MODEL=zai-org/GLM-4.6V-Flash; PORT_D=8130; RP=glm45;   TP_=glm45;   KV=8G ;;
  inkling)   MODEL=thinkingmachines/Inkling-2-Mini; PORT_D=8131; RP=inkling; TP_=inkling; KV=8G ;;
  # Gated on Hugging Face: accept the terms first.
  medgemma2) MODEL=google/medgemma-2-26B-A4B-it; PORT_D=8132; RP=gemma4; TP_=gemma4; KV=16G ;;
  *) echo "unknown model key: $KEY" >&2; exit 2 ;;
esac

PARSER_ARGS=()
[[ -n "$RP" ]] && PARSER_ARGS+=(--reasoning-parser "$RP")
[[ -n "$TP_" ]] && PARSER_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TP_")
SERVE_ARGS=()
if [[ "${TP:-1}" -gt 1 ]]; then
  # Needed on the machine the runs used (no GPU peer-to-peer); harmless elsewhere.
  export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
  SERVE_ARGS+=(--disable-custom-all-reduce)
fi

exec "${VLLM_BIN:-vllm}" serve "$MODEL" \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-$PORT_D}" \
  --tensor-parallel-size "${TP:-1}" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --max-num-seqs "${MAX_NUM_SEQS:-12}" \
  --kv-cache-memory-bytes "${KV_CACHE:-$KV}" \
  "${PARSER_ARGS[@]}" \
  --enforce-eager \
  --compilation-config '{"mode": 0}' \
  "${MODEL_ARGS[@]}" \
  "${SERVE_ARGS[@]}" \
  "$@"
