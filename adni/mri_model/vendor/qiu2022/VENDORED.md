# Vendored from vkola-lab/ncomms2022

Source: https://github.com/vkola-lab/ncomms2022
Commit: `e68d9b651e4200f56b5970458be417df82167a7b` (2023-05-06). The MRI
scripts were last changed in `13e38f6` ("publication version", 2022-04-15).
Licence: MIT, see `LICENSE` (copied unchanged).

Paper: Qiu S. et al. Multimodal deep learning for Alzheimer's disease dementia
assessment. Nat Commun 13, 3404 (2022). https://doi.org/10.1038/s41467-022-31037-5

Only the files `mri_model/run_qiu.py` loads or calls are copied, from the commit
above:

| File | Source path | Changes | SHA-256 |
|---|---|---|---|
| `pipeline.sh` | `MRI_process/pipeline.sh` | none | `3300e64d20bfd52d512b82a114556635d7795b85e21d378d956cc38cbee9a7ec` |
| `biasFieldCorrection.sh` | `MRI_process/biasFieldCorrection.sh` | none | `43a9db733956fa6322803d8c518923d97fb9a049771fd1c58693a449df8dd9ce` |
| `models.py` | `models.py` | none | `062ef44c2841f0df3f6bc604d739c0a3a3dc010dc5e76c8d417fdee9064c8520` |
| `task_config.json` | `task_config.json` | none | `8372b5b41c470bb52812b4889517ee2d4a13efb0163f44d7ddb8a0b31d80b5e1` |
| `LICENSE` | `LICENSE` | none | `8fecc85d340a47cae128095ff44893b89dce9633de0e2bc685f96e57bc4cb963` |
| `nifti_to_numpy_normalize.py` | `MRI_process/nifti_to_numpy.py` lines 17-21 (`normalize`) | header comment and `import numpy as np` added | source: `40d69c6ea965cecddeea2cdd5deaf92b8d937afde3a05fe39a9ab70c3447ca4e` |

The checkpoints (`checkpoint_dir/CNN_baseline_new_cross{0..4}/`) and the
validation predictions (`tb_log/CNN_baseline_new_cross{0..4}/valid_eval.csv`)
are not copied; `run_qiu.py` reads the checkpoints from a clone of the
repository at this commit. The thresholds the paper used, recovered from the
validation predictions with the authors' `COG_thresholding`, are stored in
`config/mri_thresholds.json`.

## How the scripts are called

- `pipeline.sh <dir> <name.nii> <root> <step7_f> <step7_g>`: needs `$FSLDIR`;
  writes `<root>/scans/<name.nii>` and uses `<root>/tmp/`.
- `biasFieldCorrection.sh <dir> <name.nii> <out_dir/> <tmp_dir/>`: both
  directories need a trailing slash, as in the authors' `biasFieldCorrection.py`
  (the script runs `mv T1_restore.nii $3$2` and `rm -f $4*`).
- Neither script quotes its arguments, so no path may contain whitespace;
  `run_qiu.py` checks this before calling them.

## Derived, not vendored

`mri_model/preprocess.sh` (the two skull-strip variants) is a copy of `pipeline.sh`
with a header and only the step-7 `bet` line replaced by a variant switch;
`pipeline.sh` itself stays unchanged.
