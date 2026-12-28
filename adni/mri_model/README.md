# Qiu et al. 2022 MRI model (diagnose_from_mri)

The model runs once, offline. Encounters only look up the stored result, so the
model server needs neither FSL nor PyTorch.

```
download_lists.py ptid-list -> (IDA search export) -> download-list --out -> (IDA download)
-> run_qiu.py --strip-variant bet_B / mnimask --preprocess-only -> make_qc_comparison.py (blind QC)
-> run_qiu.py ... --resume (scores) -> select_mri_results.py -> build_adni_cases.py --mri-results ...
```

## The original acquisition of the index scan

The model runs on the same MRI the MRI-features tool uses, as its original
acquisition. The index scan is the UCSFFSX7 row the case builder selected;
its IMAGEUID is often a processed image (ADNI2/GO "MT1; GradWarp; N3m").
The rule is the first section of `download_lists.py` (the case builder and
`run_qiu.py` use the same code). It tries these methods in order and records
the first one that applies:

| # | method | rule |
|---|---|---|
| 1 | `already_original` | the IMAGEUID is an MRIQC `LONIImage` |
| 2 | `series_chain` | IMAGEUID -> `LONIUID` (series) from UCSFFSX51, then UCSFFSX6 -> MRIQC rows with that `LONISeries` -> exactly one T1 image |
| 2b | `ida_source_description` | with `--ida-search`: IDA lists the index image as Pre-processed, "MT1; GradWarp; N3m <- <source>"; the one Original that day described as <source>. An index image IDA lists as Original is `already_original` |
| 3 | `same_session_unique` | exactly one T1 original for the participant on INDEX_MRI_DATE |
| 4 | `same_session_tie` | several: not a repeat, then SeriesQC pass over not assessed, then lowest image ID (the deciding step is recorded) |
| 5 | `missing_image` | nothing found: unavailable, reason in gold |

- Exact matches are `already_original`, `series_chain` and
  `ida_source_description`.
- Methods 1, 2 and 2b must match the participant (`ParticipantID` SSS_S_PPPP ->
  RID) and `StudyDate` == INDEX_MRI_DATE. Otherwise the case counts as
  `failed_consistency` and goes on to method 3.
- T1 means MRIQC `SeriesType == "T1w"`; `localizer`, `derived`,
  `calibration`, FLAIR and the rest are not T1. A repeat is a description
  matching `REPEAT`, `MPR-R` or a `-R` token (so `MP-RAGE` is not a repeat).
- A series with `SeriesQC` = 4 (fail) is never chosen. When the MRIQC export
  has no SeriesQC column, every series counts as not assessed.
- `SeriesChosen` is not used: the dictionary gives it only as a yes/no flag
  for using a series (0 no, 1 yes), not as the series chosen for processing.
- IDs are compared without whitespace, a leading I/S, a trailing .0 or
  leading zeros; empty, NaN, -1 and -4 are missing.

Result files and gold record `index_image_id`, `original_image_id`, the
method and the tie step. The tool output does not change.

**Do not share** the download list. It holds RIDs and image IDs, and must be
written outside the repository.

The IDA export (Advanced Search, "Display in result" ticked for Subject ID,
Study Date, Description, Type and Image ID; search for the PTIDs that
`ptid-list`, below, writes) can hold any participants; pass several with
repeated `--ida-search`.

```
T=$ADNI_DATA_DIR
python -m mri_model.download_lists download-list \
    --cases-dir $ADNI_WORK_DIR/cases/adni_cases --gold-dir $ADNI_WORK_DIR/cases/adni_gold \
    --mriqc $T/MRIQC.csv --ucsffsx51 $T/UCSFFSX51_11_08_19.csv \
    --ucsffsx6 $T/UCSFFSX6.csv \
    --ida-search $ADNI_WORK_DIR/mri/idaSearch.csv --out $ADNI_WORK_DIR/mri/download_list.csv
```

### PTIDs for the IDA search, and the download

Case files hold only the RID. `download_lists.py ptid-list` takes the PTIDs from
`--ptid-table` (any table with RID and PTID: ROSTER, PTDEMOG, REGISTRY,
DXSUM, ADNIMERGE, the cohort file; or MRIQC, whose `ParticipantID` is the
PTID; repeatable, the tables must agree, and PPPP must be the RID). It writes
`ptids_ida_search.txt` (one comma-separated line for the "Subject ID" field)
and `ptids.txt` (one per line) to `--out-dir`, outside the repository.

The IDA search for `ida_source_description` must list the index images too:
leave Type unrestricted (Original and Pre-processed), or the index image's
"... <- <source>" row is missing and the method cannot apply.

Unzip the IDA download into one folder outside the repository; that folder
is `--image-dir` for `run_qiu.py`. `run_qiu.py` finds each original by its
image ID: a NIfTI file named `..._I<image ID>.nii` (or `.nii.gz`), or a DICOM
folder named `I<image ID>`. A case whose image is not there is recorded as
`missing_image`; more than one match fails that case at the locate step.

```
python -m mri_model.download_lists ptid-list --cases-dir $ADNI_WORK_DIR/cases/adni_cases \
    --gold-dir $ADNI_WORK_DIR/cases/adni_gold --ptid-table $ADNI_DATA_DIR/MRIQC.csv \
    --out-dir $ADNI_WORK_DIR/mri
# then download the originals from IDA and unzip them into $ADNI_WORK_DIR/mri/raw
```

## Fixed before any ADNI result

`config/mri_thresholds.json` holds T_NC and T_DE, recovered with the authors'
`COG_thresholding` from their five NACC validation files and averaged over the
folds (source `recovered`; the per-fold values and file hashes are recorded),
and the preprocessing rule (`"preprocessing"`). Commit it before running
`run_qiu.py` on real data. The case
builder refuses results made with other thresholds or settings.

### Preprocessing: two variants of the second skull strip

The authors' single bet setting for the second skull strip (pipeline.sh step
7, `bet -R -f <f> -g <g>`) can leave neck tissue or cut the top of the
brain. `preprocess.sh` is `pipeline.sh` with a header and the
step-7 line replaced by a variant switch (`pipeline.sh` stays byte-identical
in `vendor/qiu2022/`). Both variants stay in FSL and keep the authors'
intensities: the brain image is the registered head masked, never an image
bet has bias-corrected.

| variant | step 7 | `-f` | `-g` |
|---|---|---|---|
| `bet_B` | `bet -B -f <f> -g <g> -m` (bias field and neck cleanup, mutually exclusive with `-R`), used for its mask only: `fslmaths T1_MNI.nii -mas T1_MNI_brain_mask T1_MNI_brain.nii` | 0.45 | 0 |
| `mnimask` | `bet -R -f <f> -g <g> -m`, then brain and mask `-mas MNI152_T1_1mm_brain_mask_dil` (same grid as the registration reference; checked before a run) | 0.30 | 0 |

- **Rule** (config `"preprocessing"`): each variant runs once per case at its
  fixed `-f`, with no retries. After the blind QC of both variants,
  `primary_variant` is set in the config by hand. Per case: the primary
  variant if its QC is `pass`, otherwise the other variant if its QC is
  `pass`, otherwise unavailable (`fail_both`, `crash_both`, `crash_and_fail`
  or `missing_image`). A preprocessing crash counts as not `pass`. The code
  refuses a config whose `-f`, `-g` or fallback differ from this rule.
- QC values: `pass`, `fail_tissue` (non-brain tissue left), `fail_cut` (brain
  removed), `fail_other` (motion, artefact, broken image, misregistration). A
  bare `fail` is refused.
- `run_qiu.py --strip-variant <bet_B|mnimask> [--preprocess-only] [--resume]`.
- Each case has its own folder, `<out>/<case_id>/<variant>_f<F>/`, with
  `result.json`, `qc.png` (neutral title: no case ID, variant or -f) and
  `preprocessed.nii.gz`; `<out>/attempt_0/` holds `qc_review.csv`,
  `qc/<case_id>.png` copies and `run_summary_preprocess.json` /
  `run_summary_model.json`.
- An existing case folder stops the run; `--resume` reuses it only when the
  recorded parameters (variant, attempt, stage, -f, -g, the `preprocess.sh`
  hash and the FSL version record) all match. A model run after
  `--preprocess-only` scores the stored `preprocessed.nii.gz` (checked by its
  hash; the hash of the file scored is recorded in `model_run`), so the rated
  scan is the scored scan. The summary's `newly_preprocessed` must be 0 for a
  scoring run. A model failure is recorded in `model_run` and tried again by
  the next `--resume` run.
- Every result records the variant, -f/-g, the script hash, the FSL version
  (`etc/fslversion` if any, the FSL conda package versions and the bet
  script's hash), and the mask voxel count and hash. Result
  files also carry the tag `"rule_version": "v3"`, the name of the
  preprocessing rule described here (the only one in this repository); the
  selection step and the builder check it.
- `make_qc_comparison.py` copies every case's image of both variants to
  `qc_<code>.png` (random code, text chunks removed, order shuffled with a
  fixed seed), with `qc_blind.csv` (code, qc) to fill in, and
  `key_DO_NOT_OPEN.csv` kept apart. `--score` prints counts per variant, per
  variant and diagnosis group, and the number of cases the variants disagree
  on, and writes each variant's `attempt_0/qc_review.csv`.
- **Select (`select_mri_results.py`):** after scoring, this is the one step
  that reads both variant folders. It applies the rule per case and writes
  one clean folder: `decisions.json` (rule, settings, hashes, per-case
  decisions), `final_results.csv` (one row per case), and `<case_id>/result.json` and
  `qc.png` from the variant used only. From here on, everything reads this
  folder.
  ```
  python -m mri_model.select_mri_results --bet-b <bet_B dir> --mnimask <mnimask dir> \
      --out <selected dir> --gold-dir <gold dir>
  ```
- **Case builder:** `build_adni_cases.py --mri-results <selected dir>`
  (without it the build has no MRI-model results). It reads only the selected
  folder, and refuses a variant folder. Before writing any file it checks the
  folder again, and stops with counts only, if the config's
  `primary_variant`, -f/-g, thresholds or `preprocess.sh` differ from those it
  was selected under, if a `result.json` changed after selecting or a case
  folder is missing or extra, or if a decision does not follow the rule.
  Selecting (the same checks) stops with counts only if a used result has no
  score, if any result's recorded variant, -f, -g or script hash differs from
  the config and code, if the scored volume is not the rated one, if results
  come from different FSL installations, if a thresholds record differs, if a
  case has a result for one variant only, or if a processed scan has no QC
  row. It refuses a null `primary_variant`. Gold gets `mri_rule` (the tag),
  `mri_model_variant_used` (primary / fallback), `mri_model_variant`,
  `mri_model_primary_variant`, `mri_model_qc_by_variant` and the reason. The
  tool output holds no variant, QC or reason. The build report gives, per
  diagnosis group, primary / fallback / unavailable, reasons, the variant
  used, both variants' QC and the three-class confusion matrix.

QC is blind to the diagnosis: QC images have a neutral title and
`qc_review.csv` shows only the case ID; `--gold-dir` only adds group counts
to the printed summary.

## Install

FSL 6.0 (the paper used FSL v6.0):

```
curl -LO https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/releases/fslinstaller.py
python3 fslinstaller.py -d $FSL_INSTALL_DIR
export FSLDIR=$FSL_INSTALL_DIR && source $FSLDIR/etc/fslconf/fsl.sh
cat $FSLDIR/etc/fslversion
```

dcm2niix (only needed for DICOM downloads): `conda install -c conda-forge dcm2niix`
(or `brew install dcm2niix`); check with `dcm2niix -v`.

Python (3.10 or 3.11; torch 2.0.0 has no wheels for newer Python):

```
conda create -n qiu python=3.10 -y && conda activate qiu
pip install -r mri_model/requirements.txt
```

Checkpoints: a clone of the authors' repository at the vendored commit.

```
git clone https://github.com/vkola-lab/ncomms2022.git $QIU_REPO
git -C $QIU_REPO checkout e68d9b651e4200f56b5970458be417df82167a7b
```

## Smoke test (public MNI template, not ADNI)

```
mkdir -p $ADNI_WORK_DIR/qiu_smoke/images
cp $FSLDIR/data/standard/MNI152_T1_1mm.nii.gz $ADNI_WORK_DIR/qiu_smoke/images/MNI152_T1_1mm_I1.nii.gz
printf 'case_id,rid,index_scan_date,index_image_id,original_image_id,method,tie_step\nsmoke_mni,0,2000-01-01,1,1,already_original,\n' > $ADNI_WORK_DIR/qiu_smoke/download_list.csv
python -m mri_model.run_qiu --strip-variant mnimask --download-list $ADNI_WORK_DIR/qiu_smoke/download_list.csv \
    --image-dir $ADNI_WORK_DIR/qiu_smoke/images --out-dir $ADNI_WORK_DIR/qiu_smoke/out \
    --thresholds config/mri_thresholds.json --qiu-repo $QIU_REPO --device cpu
python -c "import json; r=json.load(open('$ADNI_WORK_DIR/qiu_smoke/out/smoke_mni/mnimask_f0.3/result.json')); print(r['preprocessing']['status'], r['input_shape'], r['runtime_seconds'])"
```

Expected: `ok [1, 1, 182, 218, 182]`, the QC image `$ADNI_WORK_DIR/qiu_smoke/out/smoke_mni/mnimask_f0.3/qc.png`
and its copy `$ADNI_WORK_DIR/qiu_smoke/out/attempt_0/qc/smoke_mni.png`.
