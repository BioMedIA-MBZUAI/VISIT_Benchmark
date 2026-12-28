# Zhang et al. 2025 L2C-FNN progression model (predict_progression)

The model runs once, offline, for every case, every possible call (CN, MCI,
Dementia) and both input variants. Encounters only look
up the stored result, so neither the model server nor the agent environment
needs PyTorch.

```
build_l2c_input.py (repository environment) -> run_l2c.py (l2c_py38 environment) -> build_adni_cases.py --progression-model-results
-> leakage audit
```

The paper uses the authors' released ensemble (`bundle_id = released_6f9fed8`):
the vendored `predict_only/pretrained_model/` folder, or a folder holding a copy
of its two files (`L2C_FNN_weights.pt`, `L2C_FNN_ADNI_param.joblib`) passed with
`--bundle-dir`. Either way `run_l2c.py` checks both files against the released
hashes. Every result file, the gold, the build report and every encounter trace
record the bundle ID and the SHA-256 of both files.

## Inputs (build_l2c_input.py)

| Input | Rule |
|---|---|
| Rows | Prior DXSUM diagnosis visits that are not the index visit (adapter rule), MRI-only rows for scans with no visit, and the index row. Nothing dated after the index. One row per date; the first row is `bl`. |
| MMSE, CDR | Prior rows: the adapter's same-visit rule. Index row: the case's agent-visible index view. |
| Scans | Non-failed UCSFFSX7 scans older than the index scan. Same visit code first, else the nearest visit within 182 days; best-ranked scan first (not failed, not flagged, most recent). |
| Hippocampus, Fusiform, MidTemp, ICV | The adapter's mapping, with its regional QC blanking. |
| Ventricles | Lateral + inferior lateral, both sides (`ST37SV + ST96SV + ST30SV + ST89SV`, Table S5). All four needed; blank when VENTQC fails. The agent sees the lateral part only. |
| WholeBrain | The 25 Table S5 columns (see `WHOLE_BRAIN_COLUMNS`). Missing if any is missing; no regional QC. |
| Constants | Education, sex (`patient_visible`), APOE e4 count, marital status (the adapter's label; the authors' `ADNI_marriage_conv`: Married 1, Unknown 2, other labels 0, missing missing). |
| Age | The cohort's `INDEX_AGE` + days / 365.25. |
| DX | Prior rows without DX; index DX = the call (stored under `current_only`). |
| Variants | `full`; `no_mmse_cdr` (MMSE and CDR blank at every row) for the no_criteria mask. `adni_agent.progression_model.input_variant` maps a view to its variant and raises on any setting it does not know. |

The builder report (counts only, for `--cohort`) also
checks FreeSurfer's totals on every scan used: `ST147SV + ST148SV = ST149SV`
and `ST150SV + ST151SV = ST152SV` within 1 mm3, and `ST154SV` within 1% of
`ST149SV + ST153SV + ST17SV + ST76SV`. If one of them does not hold for
nearly all scans, the builder exits with status 3: stop before running
run_l2c.py.

## Prediction (run_l2c.py)

The authors' functions are called directly, one case at a time: step 2
(baselines), step 3 (`gen_test`, with a `test_mask.csv` that keeps every row:
no median split), step 4 (`gen_L2C_test`, horizon 120), step 5 (`gen_data`
with normaliser i for model i), then `load_models_from_bundle`, `predict`,
`build_pred_frame` and `average_ensemble_predictions` over every model of the
bundle. The site is `COHORT`, so step 4 reads `AGE`. The device is set by the
wrapper (`--device`, default cpu). A failing case is recorded as
`failed` with its step and never stops the run.

## Notes for the methods

- The released models were trained on ADNI, and a cohort drawn from ADNI
  can include participants (and outcome visits) from their training data.
  State this overlap whenever results use `released_6f9fed8`.
- The authors ran FreeSurfer 6.0 themselves; our inputs are UCSF FreeSurfer
  7 (UCSFFSX7). The released normalisers were fitted on the authors' volumes.
- A UCSFFSX7 row can have no QC rating: OVERALLQC and the regional flags
  are then blank. For a scan without a rating the regional QC blanking
  (HIPPOQC, TEMPQC, VENTQC) does not apply, to the model inputs or to the
  agent's view. Such scans count as not failed, not as QC-passed.
- WholeBrain uses the dictionary's `LeftCorticalGM`/`RightCorticalGM`
  (ST147SV/ST148SV) and `LeftCorticalWM`/`RightCorticalWM` (ST150SV/ST151SV)
  for Table S5's lh/rhCortexVol and lh/rhCerebralWhiteMatterVol, and
  FreeSurfer 7's Thalamus for FS6's Thalamus-Proper.
- Forecast month m starts at the index row. In the authors' step 4 the age
  moves m x 30.25 days, but `month_bl` moves 30.25 days for the first month
  and one month per further month (`step4_frog_gen.py:189-193`).
- `ADNI_marriage_conv` maps "Unknown" to class 2, which is also the class
  missing values are filled into, so the model cannot tell them apart.
- `predict_only_evaluation.py:191` ignores `--device`; the wrapper does not
  use that script's `main`.

## Scoring

`python -m scripts.evaluate` (see `README.md`, Score) scores the L2C-FNN results and how the agent used `predict_progression`.

## Environment

Linux:

```
conda env create -f progression_model/environment.yml
conda activate l2c_py38
python -c "import platform, torch, sklearn; print(platform.machine(), torch.__version__, sklearn.__version__)"
# x86_64 1.9.0 0.23.2
```

macOS on Apple silicon: the pinned packages have no arm64 builds for Python 3.8, so
create the environment as osx-64 (it runs under Rosetta):

```
CONDA_SUBDIR=osx-64 conda env create -f progression_model/environment.yml
conda activate l2c_py38
conda config --env --set subdir osx-64
python -c "import platform, torch, sklearn; print(platform.machine(), torch.__version__, sklearn.__version__)"
# x86_64 1.9.0 0.23.2
```
