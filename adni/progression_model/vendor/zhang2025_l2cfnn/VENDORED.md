# Vendored from ThomasYeoLab/Standalone_Zhang2025_L2CFNN

Source: https://github.com/ThomasYeoLab/Standalone_Zhang2025_L2CFNN
Commit: `6f9fed852a552f0634a118f74d3daef5b6afb021` ("Initial standalone
release of Zhang2025_L2CFNN", 2025-06-04), the repository's only commit. The
same code is in ThomasYeoLab/CBIG under
`stable_projects/predict_phenotypes/Zhang2025_L2CFNN`.

Licence: MIT. Every file keeps its header, which points to CBIG's licence;
`LICENSE.md` is copied unchanged from ThomasYeoLab/CBIG at commit
`634f676630929a71297852d01dd92a287103e861`.

Paper: Zhang C. et al. Cross-dataset evaluation of dementia longitudinal
progression prediction models. Hum Brain Mapp 46(11), e70280 (2025).
https://doi.org/10.1002/hbm.70280

Only the files `progression_model/run_l2c.py` loads are copied (its imports
and what they import in turn), unchanged and with their folder layout, from the
commit above, so the authors' absolute imports (`from config import
global_config`, `data_processing.misc`, `models.L2C_FNN...`, `utils...`) work
with this folder on `sys.path`:
- `config.py`;
- `data_processing/` (`__init__`, `misc`, `step2_baseline_gen`, `step3_fold_gen`,
  `step4_frog_gen`, `step5_gauss_data_process`);
- `models/__init__.py` and `models/L2C_FNN/` (`dataset`, `evaluation`, `misc`,
  `model_config`, `models`, `predict_only_evaluation`);
- `utils/` (`__init__`, `MAUC`, `evalOneSubmission`, `evalOneSubmissionIndiMetric`);
- `LICENSE.md`.

Everything else in the source repository is left out: its README, sample data
and reference results, the predict-only demo scripts, the other data-processing
steps, examples, replication and training code. `progression_model/vendored.py`
holds the SHA-256 of every copied file.

`predict_only/pretrained_model/` (the released 20-model ensemble and its
normalisers) is not in git: `*.pt` and `*.joblib` are
ignored, and the normaliser file holds ADNI-derived values (per-fold
quantiles and training MMSE/ventricle arrays). Never print or inspect it; only
the authors' own loading code reads it. To restore it on another machine, copy
the folder from a clone of the source repository at the commit above; the
hashes in `vendored.py` check it.

Our changes are all in our own files (`progression_model/*.py`), never here.
