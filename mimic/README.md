# MIMIC encounters (echo, chest X-ray, ECG)

In each encounter an open-weight physician model does the following:
- interviews a simulated patient;
- calls chart tools: visit context, history, medications, procedures, vitals and this visit's labs;
- orders and reads one study.

Echo and chest X-ray images are read by the served model itself. ECG is read by a NeuroKit2 + ECGFounder readout.

The physician then submits a diagnosis and answers one multiple-choice follow-up question. Small open judges grade the diagnosis with GREEN.

## Setup

```bash
pip install -r requirements.txt
export ENCOUNTER_DATASET_ROOT=/path/to/pack   # cases/{echo,cxr,ecg}/ and media/, built as in DATASETS.md
export VLLM_HOST=localhost                    # where the vLLM servers run
export ECGFOUNDER_CHECKPOINT=/path/to/ecgfounder.pth   # ECG runs only
```

Start each model on its own vLLM server. Use the name without `_think`, e.g. `qwen9`:
```bash
CUDA_VISIBLE_DEVICES=0 ./serving/serve_vllm.sh <model>
```
The run scripts take the full name, which also sets thinking:

| Name | Model | Port | Thinking |
|---|---|---|---|
| `qwen` / `qwen_think` | Qwen 3.8 27B | 8123 | off / on |
| `qwen9` / `qwen9_think` | Qwen 3.5 9B | 8126 | off / on |
| `gemma_think` | Gemma 4 31B | 8124 | on |
| `gemma12` / `gemma12_think` | Gemma 4 12B | 8127 | off / on |
| `medgemma2_think` | MedGemma 2 26B-A4B | 8132 | on |
| `nemotron` | Nemotron 3 Nano Omni 30B | 8125 | budget 512 |
| `nemotron12` / `nemotron12_think` | Nemotron Nano 12B v2 VL | 8128 | off / on |
| `glm_think` | GLM-4.6V (FP8, 2 GPUs) | 8129 | budget 512 |
| `glm9_think` | GLM-4.6V-Flash 9B | 8130 | budget 512 |
| `inkling_think` | Inkling 2 Mini (vLLM nightly) | 8131 | effort low |

## Run

```bash
./scripts/run_echo.sh qwen9 gemma12         # 30 initial cases (CXR 24, ECG 30)
SUBSET=additions ./scripts/run_echo.sh qwen9 # the 70 added cases (CXR 26, ECG 70)
./scripts/run_cxr.sh qwen9
./scripts/run_ecg.sh qwen9

ROUTE=llm ./scripts/run_echo.sh qwen9       # LLM triage router first (up to 2 patient questions)
./scripts/run_route_only.sh qwen_think      # router alone, full cohort

CONCURRENCY=10 ...                          # 10 cases at a time
RESUME=1 ...                                # finish an interrupted run
```

The runs are written to `mimic_<modality>_dataset/outputs/encounters/$RUN_BATCH/<model>/`.

## Score

```bash
SAME_FAMILY=1 ./scripts/run_eval.sh echo    # GREEN + follow-up, judges qwen9 gemma12 nemotron12 glm9
FILL=1 ./scripts/run_eval.sh echo           # re-judge cases that are still unscored
python results/pooled_summary.py            # initial + additions pooled per model
python results/token_summary.py             # output tokens per case
```

The paper's GREEN is the mean over the judges outside the model's own family.

## Layout

- **`encounter_core/runner/`:** encounter loop, prompts, router, patient agent, LLM and vision clients.
- **`encounter_core/tools/`:** chart, imaging, patient and submit tools.
- **`encounter_core/eval/`:** GREEN judge, follow-up scoring, judge aggregation.
- **`mimic_{echo,cxr,ecg}_dataset/`:** case builders (see `DATASETS.md`).
- **`scripts/`, `serving/`, `results/`, `tests/`:** run and eval scripts, vLLM launcher, summaries, unit tests (`python -m unittest discover -s tests -t .`).
