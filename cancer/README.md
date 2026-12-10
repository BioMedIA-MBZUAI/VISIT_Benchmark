# Cancer CT encounters (liver, kidney, pancreas)

This folder holds the code behind the cancer tier-2 table (`tab:cancer-tier2`). Each case has two agents:
- **Physician agent:** an LLM with CT-analysis tools. It writes a radiology-style report for a patient with known liver, kidney or pancreatic cancer.
- **Patient agent:** knows only their age and sex.

The reports are compared with the reference radiology reports at the claim level. Three judges grade each physician run, and none of them comes from the physician's model family.

## Data layout

Every path can be set with an environment variable. The defaults are relative to this folder.

| Variable | Default | Contents |
|---|---|---|
| `CANCER_DATA_ROOT` | `./data` | `initial_<cancer>_dataset_metadata.csv` and `initial_<cancer>_dataset_metadata_v2.csv` for liver, kidney and pancreas. Their columns are `CancerVerse ID`, `sex`, `age`, `phase`, `report`, ... It also holds `CancerVerse_<cancer>/<case id>/ct.nii.gz` with the reference lesion mask beside it (`liver_lesion.nii.gz`, `kidney_lesion.nii.gz`, `pancreatic_lesion.nii.gz`). |
| `CANCER_MODEL_ROOT` | `./models` | The nnU-Net model folders `nnUNetTrainer__nnUNetPlannerResEncL_torchres_isotropic__3d_fullres` (organs, pancreas parts) and `nnUnet_resencM_trained_lesion_3_organs` (lesions). |
| `CANCER_OUTPUT_DIR` | `./outputs` | Everything the scripts write: `segmentations/`, `nv_reason/`, `encounters/`, `evaluation/`, `logs/`. |
| `CANCER_NNUNET_CONDA_ENV` | `cancerverse` | The conda env that runs the nnU-Net, TotalSegmentator and NV-Reason-CT workers in subprocesses. |
| `CANCER_NNUNET_DEVICE` | `cuda` | Device for those workers. |

The cohort is selected in `cancer_agentic/dataset.py`:
1. Take the original CSV rows, then the v2 additions.
2. Remove the IDs listed in `excluded_cases.txt` (liver only).
3. Apply a size cap of 150 M voxels for liver and 165 M for kidney and pancreas.
4. Keep the first 30 original liver cases.

The paper uses `--cohort expanded`: liver 110, kidney 53 and pancreas 29 cases. The metadata CSVs come from CancerVerse and are not built by this code.

## Models and keys

The physician models are:
- **OpenAI:** `gpt-6.1-terra`, `gpt-6.1-sol` and `gpt-6-astra`, using `OPENAI_API_KEY` (Responses API).
- **Anthropic:** `claude-opus-5-5` and `claude-sonnet-5-5`, using `ANTHROPIC_API_KEY` (Messages API).
- **Google:** `gemini-4-argon` and `gemini-3.8-flash`, using `GEMINI_API_KEY` (OpenAI-compatible endpoint). `GEMINI_ARGON_MODEL` and `GEMINI_FLASH_MODEL` override the model ids.
- **Qwen 3.8 27B:** served by vLLM at `QWEN_BASE_URL` (default `http://127.0.0.1:8123/v1`) under the model name `QWEN_MODEL` (default `Qwen/Qwen3.8-27B`).

Every physician runs at reasoning effort `low`. `scripts/run_physicians.sh` sets this through `GPT_REASONING_EFFORT`, `CLAUDE_EFFORT`, `GEMINI_REASONING_EFFORT` and `QWEN_REASONING_EFFORT`.

The tools are:
- **Segmentation:** TotalSegmentator plus the two nnU-Net models.
- **Abdominal reasoning:** NV-Reason-CT (`nvidia/NV-Reason-CT`, from Hugging Face).

The judges are Qwen 3.8 27B, GPT-6.1 Terra, Claude Sonnet 5.5 and Gemini 3.8 Flash.

## Run order

```bash
pip install -r requirements.txt        # driver env; the worker env also needs torch, nnunetv2, TotalSegmentator, transformers

# 1. Segmentation cache (optional: the tools segment on demand otherwise)
bash scripts/precompute_segmentations.sh

# 2. Physician-agent encounters, three cancers each. Output: outputs/encounters/<cancer>_<run>.jsonl
bash scripts/run_physicians.sh terra sol astra opus sonnet argon flash qwen
#    GT-mask ablation (reference lesion mask instead of the predicted one):
bash scripts/run_physicians.sh sonnet_gt flash_gt qwen_gt

# 3. NV-Reason-CT alone writes the report (baseline). Output: outputs/encounters/<cancer>_nv_reason_only.jsonl
bash scripts/run_nv_reason_baseline.sh

# 4. Tier-2 evaluation:
#    a. reference findings (Qwen judge)
#    b. every judge x cancer pair
#    c. the aggregate table: outputs/evaluation/tier2x_aggregate.{md,csv}
bash scripts/run_judges.sh             # predicted-mask runs and the NV-Reason baseline
MASK=gt bash scripts/run_judges.sh     # GT-mask ablation runs
```

Every step resumes when it is run again. Finished cases and verdicts are kept.

The aggregate table reports, per run and judge:
- lenient recall (LR), strict recall (SR) and contradiction rate (CR);
- the mean and spread over the run's judges;
- the physician's output tokens per case, including thinking. For Gemini, thinking that is not counted in `completion_tokens` is included, because the count is total minus prompt. NV-Reason-only rows count the generated tokens, over the cases with a recorded count.

## Scripts

| File | What it does |
|---|---|
| `precompute_segmentations.py` | Caches organ, part and lesion segmentations for the cohort. |
| `run_all_cases.py` | Runs one physician model over one cancer's cohort. It writes a JSONL run file whose `run_config` header records the model, effort, cohort and `prompt_version: unordered`. It resumes with `--resume` and refuses to mix settings. |
| `run_nv_reason_baseline.py` | Runs NV-Reason-CT on each CT and saves its report as the "physician" report. |
| `run_tier2_eval.py` | Runs tier 2 for one cancer: reference extraction, per-finding verdicts (supported, partially supported, contradicted, not mentioned) and recall/contradiction rates with bootstrap CIs. |
| `run_cross_judge.py` | `plan`, `judge <judge>` and `aggregate`. It assigns judges by model family, shares one reference extraction per cancer, and writes the aggregate table with token counts. |
| `cancer_agentic/` | The package: cancers, dataset, config, context, prompts, patient, physician (LLM loop and token accounting), tools, imaging, staging, segmentation and NV-Reason workers, model presets, and `evaluation/` (tier-2 schema, judge, stats). |
| `tests/` | Unit tests with mocked models: `python -m unittest discover -s tests`. |

The physician prompt does not list the tools in any order. The offered tool list is shuffled per case with a fixed seed (`tool-order:<cancer>:<case id>`), so every turn of a case sees the same order and runs are reproducible.
