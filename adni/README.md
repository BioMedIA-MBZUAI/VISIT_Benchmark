# ADNI: cognitive state and progression

In each encounter (an "episode" in the code) an open-weight physician model assesses one ADNI participant at one follow-up visit, the index visit. It questions the patient, calls data tools (availability, history, cognitive tests, prior visits, MRI volumes, biomarkers) and two specialist models, then submits a report. Runs are scored against the hidden gold diagnosis, without an LLM judge. The two agents:
- **Physician agent:** reports the current cognitive state (CN, MCI, Dementia or Uncertain) and the expected state at 24 and 36 months.
- **Patient agent:** knows only its age, sex, years of education and its own answers to the Everyday Cognition questionnaire (ECog-Pt).

The specialist models are used as released. They run once, offline; the tools read the stored results:
- **MRI model (`diagnose_from_mri`):** Qiu S. et al. Multimodal deep learning for Alzheimer's disease dementia assessment. *Nat Commun* 13, 3404 (2022). https://github.com/vkola-lab/ncomms2022
- **L2C-FNN (`predict_progression`):** Zhang C. et al. Cross-dataset evaluation of dementia longitudinal progression prediction models. *Hum Brain Mapp* 46(11), e70280 (2025). https://github.com/ThomasYeoLab/Standalone_Zhang2025_L2CFNN

## Setup

```bash
pip install -r requirements.txt               # Python 3.12
export VLLM_HOST=localhost                    # where the vLLM servers run
export ADNI_DATA_DIR=/path/to/adni_download   # ADNI tables and DATADIC.csv (see DATASETS.md)
export ADNI_WORK_DIR=/path/to/adni_work       # built cases, runs and scores; outside this repository
```

Build the cases as in `DATASETS.md`, which lists the other variables.

## Models

Each model runs on its own vLLM server and plays both agents. Start it with the server key:

```bash
CUDA_VISIBLE_DEVICES=0 ../mimic/serving/serve_vllm.sh qwen9                        # Qwen 3.5 9B on :8126
```

`run_batch --model` and `run_local_episode --model-key` take the run name:

| Run name | Server key | Model | Port | Thinking |
|---|---|---|---|---|
| `qwen3.8-27b` | `qwen` | Qwen 3.8 27B | 8123 | on |
| `gemma-4-31b` | `gemma` | Gemma 4 31B | 8124 | on |
| `nemotron-3-nano-omni-30b-a3b` | `nemotron` | Nemotron 3 Nano Omni 30B-A3B | 8125 | 4,096 budget |
| `qwen3.5-9b` | `qwen9` | Qwen 3.5 9B | 8126 | 4,096 budget |
| `gemma-4-12b` | `gemma12` | Gemma 4 12B | 8127 | on |
| `nemotron-nano-12b-v2-vl` | `nemotron12` | Nemotron Nano 12B v2 VL | 8128 | 4,096 budget (client) |
| `glm-4.6v-fp8` | `glm` | GLM-4.6V (FP8, 2 GPUs: `TP=2`) | 8129 | 4,096 budget |
| `glm-4.6v-flash` | `glm9` | GLM-4.6V-Flash 9B | 8130 | on |
| `inkling-2-mini` | `inkling` | Inkling 2 Mini | 8131 | effort high |
| `medgemma-2-26b-a4b` | `medgemma2` | MedGemma 2 26B-A4B | 8132 | on |

## Run

Run every command from `adni/`, in bash (not zsh).

```bash
CASES=$ADNI_WORK_DIR/cases_with_models/adni_cases
PAPER="--seed-base 7 --physician-max-tokens 16384 --patient-max-tokens 2048 --workers 10"
MODELS="qwen3.8-27b gemma-4-31b nemotron-3-nano-omni-30b-a3b qwen3.5-9b gemma-4-12b nemotron-nano-12b-v2-vl \
        glm-4.6v-fp8 glm-4.6v-flash inkling-2-mini medgemma-2-26b-a4b"

python -m scripts.run_local_episode --model-key qwen3.8-27b --seed 7 \
    --physician-max-tokens 16384 --patient-max-tokens 2048           # one encounter (the synthetic sample case)
for M in $MODELS; do                                                   # all cases, one run folder per model
  python -m scripts.run_batch --model $M --cases-dir $CASES --out-dir $ADNI_WORK_DIR/runs/$M $PAPER
done
python -m scripts.run_batch --model qwen3.8-27b --cases-dir $CASES \
    --out-dir $ADNI_WORK_DIR/runs/qwen3.8-27b_no_criteria $PAPER --mask no_criteria   # ablation: MMSE, CDR, Logical Memory hidden
```

- To resume, run the same command again; complete encounters are kept.
- Traces go to `$ADNI_WORK_DIR/runs`.

## Score

```bash
B=$ADNI_WORK_DIR/cases_with_models; R=$ADNI_WORK_DIR/runs; E=$ADNI_WORK_DIR/evaluation
RUNS="$R/qwen3.8-27b $R/gemma-4-31b $R/nemotron-3-nano-omni-30b-a3b $R/qwen3.5-9b $R/gemma-4-12b \
      $R/nemotron-nano-12b-v2-vl $R/glm-4.6v-fp8 $R/glm-4.6v-flash $R/inkling-2-mini $R/medgemma-2-26b-a4b"
LABELS="qwen gemma omni qwen9 gemma12 nano glm glm9 inkling medgemma"

python -m scripts.evaluate --runs $RUNS --cases $B/adni_cases --gold $B/adni_gold \
    --out $E/main                                                     # accuracy, kappa, forecasts, process score, Ask %, Q, Evid. %
python -m scripts.token_means --runs $RUNS --labels $LABELS --cases $B/adni_cases \
    --out $E/token_means                                              # tokens and calls per case
python -m scripts.converter_table --runs $RUNS --labels $LABELS --cases $B/adni_cases --gold $B/adni_gold \
    --per-case-out $ADNI_WORK_DIR/private/converters_DO_NOT_SHARE.csv --out $E/converters   # MCI converters at 24 months

python -m scripts.evaluate --runs $R/qwen3.8-27b $R/qwen3.8-27b_no_criteria --cases $B/adni_cases \
    --gold $B/adni_gold --out $E/no_criteria                          # the no_criteria ablation, with paired McNemar
```

- **Evid. %** is the share of encounters in which every required tool with data was called successfully before the report.
- Analysis choices are fixed in `config/evaluation.json`.
- Files named `*_DO_NOT_SHARE*` hold case IDs: keep them outside the repository.

## Layout

- **`adni_agent/`:** agents, tools, prompts, case adapter.
- **`config/`:** model registry, run and scoring settings, MRI thresholds.
- **`cohort/`:** cohort selection (see `DATASETS.md`).
- **`mri_model/`, `progression_model/`:** offline specialist-model runs.
- **`scripts/`:** case builder, runners, scorer, leakage audit.
- **`sample_data/`, `tests/`, `cohort/tests/`:** one synthetic case and the tests (`python -m pytest tests cohort/tests`).
