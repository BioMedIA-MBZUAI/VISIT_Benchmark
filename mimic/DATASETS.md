# Building the MIMIC cases

The encounter runner reads finished cases from `$ENCOUNTER_DATASET_ROOT/cases/<modality>/`.
This page lists the scripts that build them, in order. Every case comes from MIMIC data, so keep
the output folder outside this repository and do not share it. Access to the PhysioNet datasets
needs credentialed PhysioNet access.

The paper's cohorts:

| Modality | Initial subset | Additions | Total |
|---|---|---|---|
| Echo | 30 | 70 | 100 |
| CXR | 24 | 26 | 50 |
| ECG | 30 | 70 | 100 |

## Inputs

Download from PhysioNet into one root folder (`PHYSIONET_ROOT`, default `./physionet.org/files`):

| Dataset | Folder under `PHYSIONET_ROOT` | Used for |
|---|---|---|
| MIMIC-IV 3.1 (hosp) | `mimiciv/3.1/hosp` | admissions, diagnoses, prescriptions, procedures, OMR, labevents |
| MIMIC-IV-Note 2.2 | `mimic-iv-note/2.2/note` | discharge notes: chief complaint and history of present illness |
| MIMIC-IV-ECHO 0.1 | `mimic-iv-echo/0.1` | `echo-study-list.csv` (study time, for linking to an admission) |
| MIMICEchoQA 1.0.0 | `mimic-iv-echo-ext-mimicechoqa-a-benchmark-dataset-for-echocardiogram-based-visual-question-answering-1.0.0` | questions, answers, reports and echo clips |
| MIMIC-CXR 2.1.0 | `mimic-cxr/2.1.0` | study and record lists, reports, DICOMs |
| MIMIC-IV-ECG 1.0 | `mimic-iv-ecg/1.0` | `record_list.csv`, `machine_measurements.csv`, `waveform_note_links.csv`, WFDB waveforms |

CXR also needs two files beside the MIMIC-CXR download that are not part of PhysioNet:
- `sampled_subject_ids.txt`: the sampled patients (200 for the initial subset).
- `report_disease_labels.tsv`: per-patient report labels with columns `subject_id`, `pulmonary`, `cardiac` and `keep`. `keep=1` means pulmonary findings without cardiac findings.

The CXR additions used a second download of 255 pulmonary-only patients. That folder holds `cxr-study-list.csv.gz`, `cxr-record-list.csv.gz`, `patients_pulmonary_only.txt` and `mimic-cxr/2.1.0/files/...`.

## Environment variables

All paths are set in `mimic_echo_dataset/data_paths.py`.

| Variable | Default | Meaning |
|---|---|---|
| `PHYSIONET_ROOT` | `./physionet.org/files` | PhysioNet root |
| `ENCOUNTER_DATASET_ROOT` | `~/MIMIC_Datasets` | case pack: `cases/<modality>/` finished cases, `work/<modality>/` intermediate tables |
| `MIMIC_HOSP_ROOT`, `MIMIC_NOTE_ROOT`, `MIMIC_ECHO_ROOT`, `ECHOQA_EXT_ROOT`, `MIMIC_CXR_ROOT`, `MIMIC_ECG_ROOT` | under `PHYSIONET_ROOT` | override one source folder |
| `MIMIC_CXR_EXTRA_SAMPLE` | none | CXR additions: the second patient sample (or `--extra-sample-root`) |

Run every command from the `mimic/` folder. The scripts that use `encounter_core` (echo frame
check, ECG readout check, labs) need it on the path: `export PYTHONPATH=.`

## Echo

```bash
python mimic_echo_dataset/build_case_bundles.py        # 1. every EchoQA item -> case bundle; definitive pool
python mimic_echo_dataset/build_encounter_start.py     # 2. encounter_start (physician t=0, patient_private) for the pool
python mimic_echo_dataset/build_initial_subset.py --n 30 --seed 42   # 3. initial subset (30)
python mimic_echo_dataset/build_additions.py           # 4. additions (70): dry run, prints the funnel
python mimic_echo_dataset/build_additions.py --write
```

1. **Case bundles.** For each MIMICEchoQA item, the study is linked to its index admission via `echo-study-list.csv` (study time inside the admission). The EchoQA answer is then checked against the admission's ICD codes (`finding_validation.py`): a yes/no answer must agree with the codes, and a severity grade must have a matching code. Each bundle gets:
   - a pre-admission snapshot (`mimic_snapshot.py`);
   - the patient's presentation (`patient_presentation.py`, enriched from the discharge note by `mimic_note_link.py`).

   Writes `work/echo/echo_case_bundles_{all,definitive}.jsonl`.
2. **Encounter start.** Writes `work/echo/encounter_start_definitive.jsonl`.
3. **Initial subset.** A stratified pick by question type and heart structure, balanced on prior history. Numeric ejection-fraction questions are left out. Writes `cases/echo/initial_subset.jsonl`, `encounter_start_initial_subset.jsonl` and `initial_subset_manifest.json`.
4. **Additions.** Drawn from the same pool:
   - yes/no or severity questions only;
   - one question per patient, and no patient from the initial subset;
   - the patient's story comes from the discharge note;
   - the clip must give 24 non-blank stills;
   - 23 "Yes" and 14 "No" yes/no questions, plus 33 severity questions including every "Normal" answer;
   - seed 42.

   Writes `cases/echo/additions.jsonl`, `encounter_start_additions.jsonl` and `additions_manifest.json`.

## CXR

```bash
python mimic_cxr_dataset/build_pulmonary_cohort.py     # initial subset (24 of 30 requested qualify)
python mimic_cxr_dataset/build_pulmonary_cohort.py --additions --extra-sample-root /path/to/sample_255
```

The selection rule is the same for both runs:
- the report is labelled `keep=1`;
- the CXR study date falls inside an admission (calendar days);
- the primary admission ICD is pulmonary;
- the discharge note has a chief complaint, and the report has findings or an impression;
- one earliest in-admission study per patient;
- stratified by primary pulmonary group, seed 42.

The additions run uses the second patient sample, leaves out patients from the initial subset, and keeps every eligible case. Writes `cases/cxr/cxr_case_bundles_{initial_subset,additions}.jsonl`, the matching `encounter_start_*.jsonl` and the manifests. Working tables, including the DICOM header cache, go to `work/cxr/`.

## ECG

```bash
python mimic_ecg_dataset/build_ecg_cohort_table.py     # 1. cohort table (slow: scans all discharge notes)
python mimic_ecg_dataset/build_ecg_subset.py           # 2. initial subset (30)
python mimic_ecg_dataset/build_ecg_subset.py --additions           # 3. additions (70): dry run
python mimic_ecg_dataset/build_ecg_subset.py --additions --write
```

1. **Cohort table.** Keeps ECGs that meet all of these:
   - taken during a hospital admission;
   - have a cardiologist overread id (EK note);
   - the discharge note has a chief complaint;
   - the machine (cart) report is attached.

   Then takes one earliest ECG per admission whose primary diagnosis is cardiac. Writes `work/ecg/admissions_first_ecg_primary_cardiac_icd.csv`.
2. **Initial subset.** Requires the WFDB `.hea` and `.dat` files on disk. Picks one earliest ECG per patient, stratified by group quotas (`GROUP_QUOTAS`, 30 cases), seed 42.
3. **Additions.**
   - group quotas are scaled to 100 in total, minus the initial subset's counts;
   - no patient from the initial subset;
   - every new case must pass the `read_ecg` readout (NeuroKit2 + ECGFounder, from `encounter_core`; needs the ECGFounder weights and a GPU).

   Writes `cases/ecg/ecg_case_bundles_{initial_subset,additions}.jsonl`, the matching `encounter_start_*.jsonl` and the manifests.

## All modalities: current-visit labs

```bash
python -m encounter_core.build_current_labs            # dry run: counts only
python -m encounter_core.build_current_labs --write    # adds current_labs to every bundle file
```

This step adds the labs for the `request_labs` tool. It runs after all initial and additions files exist. The window starts at arrival and ends at the study time, capped at 24 h. Each bundle file is backed up once as `*.pre_labs_bak`. Every case of the paper has the `current_labs` field.
