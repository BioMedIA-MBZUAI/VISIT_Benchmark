# Building the ADNI cases

The encounter runner reads finished cases from `adni_cases/` (what the agents may see) and `adni_gold/` (the hidden reference). This page lists the steps that build them, in order.

**Every file built here comes from ADNI data, and so do all run outputs and per-case score files.** Keep them outside this repository (`ADNI_WORK_DIR`) and do not share them: the ADNI Data Use Agreement does not allow it. Only reports that hold counts, with no row per participant, may leave your machine, and only as your agreement allows.

The paper's cohort: 60 participants, 20 per diagnosis group (CN, MCI, Dementia), one index visit each, selected with seed 42.

## Inputs

### ADNI data

Apply for access and download from the LONI Image and Data Archive: https://ida.loni.usc.edu (ADNI). Put the study tables into `ADNI_DATA_DIR`. It is searched recursively; the newest date in the file name wins.

| Table | Used for |
|---|---|
| `DATADIC` (data dictionary) | field definitions and codes: score ranges, ECog item wording, history categories |
| `DXSUM`, `REGISTRY` | diagnosis visits, the index visit, follow-up diagnoses (cohort); a cross-check of the gold |
| `PTDEMOG` | sex, years of education, marital status |
| `MMSE`, `MOCA`, `CDR`, `ADAS`, `FAQ`, `NEUROBAT` | cognitive assessments |
| `ECOGPT` (`ECOG12PT` for ADNI4, cohort only) | the patient agent's ECog-Pt answers (the participant's own answers to the Everyday Cognition questionnaire, ECog) |
| `RECMHIST`, `INITHEALTH`, `MEDHIST` (cohort only) | health problems |
| `RECCMEDS` | current medications |
| `FHQ`, `FAMHXPAR`, `FAMHXSIB` | family history |
| `UCSFFSX7` | FreeSurfer 7 volumes and QC of the index MRI |
| `MRIMETA`, `MRI3META` | MRI field strength |
| `UPENNBIOMK_ROCHE_ELECSYS` (or `UPENNBIOMK12_2020`, `UPENNBIOMK10`) | CSF biomarkers |
| `UCBERKELEY_AMY_6MM`, `UCBERKELEY_TAU_6MM` | amyloid and tau PET |
| `APOERES` | APOE genotype (L2C-FNN input) |
| `MRIQC`, `UCSFFSX51_11_08_19`, `UCSFFSX6` | finding the original T1 acquisition of each index scan (MRI model) |

The MRI model also needs:
- an IDA Advanced Search export for the cohort's participants, showing Subject ID, Study Date, Description, Type and Image ID (step 3 writes their PTIDs);
- the original T1 image of each index scan, downloaded from IDA (step 3 writes the list).

With a newer ADNI download, the same rule and seed can pick other participants.

### The two specialist models

- **MRI model, Qiu et al. 2022.** Clone https://github.com/vkola-lab/ncomms2022 at commit `e68d9b651e4200f56b5970458be417df82167a7b` to `QIU_REPO`; it holds the checkpoints. The model needs FSL 6.0 and, for DICOM, dcm2niix; setup is in `mri_model/README.md`.
- **L2C-FNN, Zhang et al. 2025.** Copy `predict_only/pretrained_model/` from https://github.com/ThomasYeoLab/Standalone_Zhang2025_L2CFNN at commit `6f9fed852a552f0634a118f74d3daef5b6afb021` to the same path inside `progression_model/vendor/zhang2025_l2cfnn/`, or give `run_l2c.py` a copy with `--bundle-dir`. Its environment is `progression_model/environment.yml`.

Do not commit the model weights.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ADNI_DATA_DIR` | `./data` | your ADNI download (the tables above) |
| `ADNI_WORK_DIR` | `./work` | everything built: `cohort/`, `cases/`, `mri/`, `l2c/`, `cases_with_models/`, then `runs/`, `evaluation/`, `private/` |
| `QIU_REPO` | none | the clone of `vkola-lab/ncomms2022` |
| `FSLDIR` | none | FSL 6.0 |

Set `ADNI_DATA_DIR` and `ADNI_WORK_DIR` to folders outside the repository. Run every command from the `adni/` folder.

## 1. Cohort

```bash
python cohort/analyze_visits.py --select-cohort --per-group 20 --seed 42 \
    --min-changed Dementia=5,MCI=5,CN=0 --min-mci-converters 5 --balance-sex
```

This is the paper cohort's command. The rules (`cohort/config.py`, `cohort/eligibility.py`, `cohort/select_cohort.py`):
- **Index visit.** A follow-up visit in ADNIGO, ADNI2 or ADNI3 with:
  - MMSE and CDR at the visit;
  - a non-failed UCSFFSX7 scan within the 12 months before;
  - an earlier, separate visit with MMSE or with another MRI;
  - a diagnosis at +24 months (within 6 months).
- **Index scan.** The most recent non-failed scan in those 12 months. Scans flagged as MRI outliers are ranked last, never removed.
- **Selection.** Groups are filled in the order Dementia, MCI, CN, one visit per person:
  - first 5 Dementia and 5 MCI participants whose diagnosis changed since the previous visit;
  - then 5 MCI participants who converted by 24 months;
  - then the rest at random. `--balance-sex` aims for half women and half men in each group.

If a group size or minimum cannot be met, no `cohort.csv` is written and the selection report says why. Writes to `$ADNI_WORK_DIR/cohort/`: `cohort.csv`, `visits.csv` and `participants.csv` (**they contain RIDs**), and `summary.*` and `selection_report.*` (counts only).

## 2. Cases without the model results

```bash
python -m scripts.build_adni_cases --data-dir $ADNI_DATA_DIR --cohort $ADNI_WORK_DIR/cohort/cohort.csv \
    --out-dir $ADNI_WORK_DIR/cases
```

This build gives each case its index scan, which steps 3 and 4 need. Writes `adni_cases/`, `adni_gold/` and a counts-only build report.

## 3. MRI model (Qiu et al. 2022)

In the `qiu` environment (`mri_model/README.md`), with `FSLDIR` and `QIU_REPO` set:

```bash
python -m mri_model.download_lists ptid-list --cases-dir $ADNI_WORK_DIR/cases/adni_cases --gold-dir $ADNI_WORK_DIR/cases/adni_gold \
    --ptid-table $ADNI_DATA_DIR/MRIQC.csv --out-dir $ADNI_WORK_DIR/mri                       # 1. PTIDs for the IDA search
#    2. IDA Advanced Search for those PTIDs (ptids_ida_search.txt); save the export as $ADNI_WORK_DIR/mri/idaSearch.csv
python -m mri_model.download_lists download-list --cases-dir $ADNI_WORK_DIR/cases/adni_cases --gold-dir $ADNI_WORK_DIR/cases/adni_gold \
    --mriqc $ADNI_DATA_DIR/MRIQC.csv --ucsffsx51 $ADNI_DATA_DIR/UCSFFSX51_11_08_19.csv --ucsffsx6 $ADNI_DATA_DIR/UCSFFSX6.csv \
    --ida-search $ADNI_WORK_DIR/mri/idaSearch.csv --out $ADNI_WORK_DIR/mri/download_list.csv   # 3. the original T1 of each index scan
#    4. download those originals from IDA and unzip them into $ADNI_WORK_DIR/mri/raw
#       (run_qiu.py finds each by image ID: ..._I<id>.nii[.gz] or a folder I<id>)
for V in bet_B mnimask; do                                                                   # 5. preprocess both variants
  python -m mri_model.run_qiu --strip-variant $V --preprocess-only \
      --download-list $ADNI_WORK_DIR/mri/download_list.csv --image-dir $ADNI_WORK_DIR/mri/raw \
      --out-dir $ADNI_WORK_DIR/mri/qiu_$V --thresholds config/mri_thresholds.json --qiu-repo $QIU_REPO
done
python -m mri_model.make_qc_comparison --variant-dir $ADNI_WORK_DIR/mri/qiu_bet_B \
    --variant-dir $ADNI_WORK_DIR/mri/qiu_mnimask --out-dir $ADNI_WORK_DIR/mri/qc_compare  # 6. blind QC images
#    7. rate every image in qc_blind.csv (pass, fail_tissue, fail_cut, fail_other)
python -m mri_model.make_qc_comparison --score --out-dir $ADNI_WORK_DIR/mri/qc_compare
for V in bet_B mnimask; do                                                                   # 8. score the rated scans
  python -m mri_model.run_qiu --strip-variant $V --resume \
      --download-list $ADNI_WORK_DIR/mri/download_list.csv --image-dir $ADNI_WORK_DIR/mri/raw \
      --out-dir $ADNI_WORK_DIR/mri/qiu_$V --thresholds config/mri_thresholds.json --qiu-repo $QIU_REPO
done
python -m mri_model.select_mri_results --bet-b $ADNI_WORK_DIR/mri/qiu_bet_B --mnimask $ADNI_WORK_DIR/mri/qiu_mnimask \
    --out $ADNI_WORK_DIR/mri/selected                                                       # 9. the result used, per case
```

- **Original scan.** `mri_model/download_lists.py` matches each index scan to its original acquisition.
- **Preprocessing.** The authors' pipeline, with the second skull strip replaced by one of two variants (`bet_B`, `mnimask`).
- **Result used.** The primary variant (`mnimask`) if its QC is `pass`, otherwise the other variant if its QC is `pass`, otherwise unavailable.
- **Labels.** The score is mapped to CN, MCI or Dementia with the authors' thresholds (`config/mri_thresholds.json`).

The download list, PTID files, QC key and QC images hold IDs: keep them in `ADNI_WORK_DIR`.

## 4. L2C-FNN (Zhang et al. 2025)

```bash
python -m progression_model.build_l2c_input --data-dir $ADNI_DATA_DIR --cohort $ADNI_WORK_DIR/cohort/cohort.csv \
    --cases-dir $ADNI_WORK_DIR/cases/adni_cases --input-table $ADNI_WORK_DIR/l2c/input.csv \
    --map $ADNI_WORK_DIR/l2c/map.csv --report-dir $ADNI_WORK_DIR/l2c/report       # repository environment
conda activate l2c_py38
python -m progression_model.run_l2c --input-table $ADNI_WORK_DIR/l2c/input.csv --map $ADNI_WORK_DIR/l2c/map.csv \
    --out-dir $ADNI_WORK_DIR/l2c/results --cohort $ADNI_WORK_DIR/cohort/cohort.csv   # the released ensemble
```

- Every case is run for each possible current state, with and without MMSE and CDR (without: the no_criteria ablation).
- The only diagnosis the model receives is the state the physician passes to `predict_progression`; earlier visits enter without theirs.
- The input rules are in `progression_model/README.md`.

## 5. Cases with the model results

```bash
python -m scripts.build_adni_cases --data-dir $ADNI_DATA_DIR --cohort $ADNI_WORK_DIR/cohort/cohort.csv \
    --out-dir $ADNI_WORK_DIR/cases_with_models \
    --mri-results $ADNI_WORK_DIR/mri/selected --progression-model-results $ADNI_WORK_DIR/l2c/results
```

The encounters run on this build, `$ADNI_WORK_DIR/cases_with_models`.

## What a case holds

- **Index date and lookback.** The index date is the cohort's `INDEX_DATE`. Cognitive tests, MRI, CSF and PET come from the 12 months before it.
- **Nothing later.** MRI, CSF, PET, history and prior visits are never dated after the index date. Only the index visit's own cognitive tests can be: they share its visit code or lie within 30 days of it.
- **Missing values.** ADNI missing codes stay missing; nothing is imputed.
- **Patient agent.** It gets age, sex, years of education and the ECog-Pt answers of the index visit. No tool returns education or ECog-Pt.
- **Gold.** It holds the diagnosis at the index visit and at 24 and 36 months, and whether the participant converted by 24 months. None of it is in the case file.
