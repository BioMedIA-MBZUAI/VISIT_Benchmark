# VISIT: : Process-Level Benchmarking of Multimodal LLM Agents as Physicians, from Interview to Interpretation

In each encounter an LLM physician interviews a simulated patient, calls imaging and chart tools, and writes a report. The report is then graded by LLM judges.

![Overview](assets/visit_framework.png)

## Contents

| Folder | Encounters | Graded by |
|---|---|---|
| [`cancer/`](cancer/README.md) | Abdominal CT for liver, kidney and pancreatic cancer. The physician uses segmentation, staging and NV-Reason-CT tools. | Claim-level agreement with the reference radiology report, with judges from outside the physician's model family. |
| [`mimic/`](mimic/README.md) | MIMIC-IV echo, chest X-ray and ECG with open-weight models served by vLLM. Specialist routing is either oracle or done by an LLM. | GREEN plus a multiple-choice follow-up question, using small open judges. |

Each folder has its own README with setup and commands. [`mimic/DATASETS.md`](mimic/DATASETS.md) explains how to rebuild the MIMIC cases.

## Quick start

```bash
# Cancer
cd cancer && pip install -r requirements.txt
bash scripts/run_physicians.sh qwen        # encounters
bash scripts/run_judges.sh                 # tier-2 grading

# MIMIC
cd mimic && pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 ./serving/serve_vllm.sh qwen9    # start a model server (separate terminal)
./scripts/run_echo.sh qwen9                             # encounters (also run_cxr.sh, run_ecg.sh)
./scripts/run_eval.sh echo                              # GREEN + follow-up scoring
```

## Data

No data is included. You need credentialed PhysioNet access for MIMIC-IV, MIMIC-IV-ECHO, MIMIC-CXR and MIMIC-IV-ECG, and access to CancerVerse for the CT cases. Keep MIMIC-derived files out of this repository.

## Citation

_To be added._
