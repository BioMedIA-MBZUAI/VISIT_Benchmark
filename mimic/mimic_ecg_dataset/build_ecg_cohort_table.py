"""Step 1 for ECG: the cohort table build_ecg_subset.py samples from.

The selection steps of the exploration notebook used for the paper, as a script (the
notebook's descriptive printouts are left out; the table it writes is the same):

  1. MIMIC-IV-ECG record_list.csv: every ECG with its time and waveform path.
  2. ECGs taken during a hospital admission (admittime <= ecg_time <= dischtime);
     one index admission per study (earliest admittime if stays overlap).
  3. Admission diagnoses: primary ICD (seq_num 1) mapped to a coarse cardiac group
     (classify_cardiac_icd), plus every cardiac group on the admission.
  4. Studies with a cardiologist overread id (waveform_note_links.csv, EK note).
  5. Discharge note of the admission with a parsed chief complaint (MIMIC-IV-Note).
  6. Machine (cart) report text from machine_measurements.csv.
  7. One earliest ECG per admission, primary diagnosis cardiac ->
     admissions_first_ecg_primary_cardiac_icd.csv

    python mimic_ecg_dataset/build_ecg_cohort_table.py

Writes $ENCOUNTER_DATASET_ROOT/work/ecg/admissions_first_ecg_primary_cardiac_icd.csv and
cohort_summary.json (see data_paths.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mimic_echo_dataset"))

from data_paths import MIMIC_ECG_ROOT as ECG_ROOT, MIMIC_HOSP, MIMIC_NOTE, work_dir  # noqa: E402
from mimic_note_link import parse_discharge_sections  # noqa: E402  (same CC/HPI parser as echo)

OUT_DIR = work_dir("ecg")


def join_machine_reports(row: pd.Series, n_cols: int = 18) -> str:
    parts = []
    for i in range(n_cols):
        col = f"report_{i}"
        if col not in row.index:
            continue
        val = row[col]
        if pd.notna(val) and str(val).strip():
            parts.append(str(val).strip())
    return " | ".join(parts)


def classify_cardiac_icd(icd_code: str, icd_version: int) -> str | None:
    """Map a MIMIC ICD code (no dots) to a coarse cardiac/circulatory group."""
    code = str(icd_code).upper().replace(".", "")
    if int(icd_version) == 10:
        if not code.startswith("I"):
            return None
        stem = code[:3]
        if stem in {f"I{i:02d}" for i in range(10, 17)}:
            return "hypertension"
        if stem in {"I21", "I22"}:
            return "myocardial_infarction"
        if stem in {"I20", "I23", "I24", "I25"}:
            return "ischemic_heart_disease"
        if stem in {"I05", "I06", "I07", "I08", "I09", "I34", "I35", "I36", "I37"}:
            return "valvular_disease"
        if stem in {"I30", "I31", "I32"}:
            return "pericardial_disease"
        if stem == "I42":
            return "cardiomyopathy"
        if stem in {"I44", "I45", "I46", "I47", "I49"}:
            return "conduction_arrhythmia"
        if stem == "I48":
            return "atrial_fibrillation_flutter"
        if stem == "I50":
            return "heart_failure"
        if stem == "I26":
            return "pulmonary_embolism"
        if stem in {f"I{i:02d}" for i in range(60, 70)}:
            return "cerebrovascular"
        return "other_circulatory"

    # ICD-9 numeric, no decimal in MIMIC
    if not code[:3].isdigit():
        return None
    prefix = int(code[:3])
    if prefix < 390 or prefix > 459:
        return None
    if 401 <= prefix <= 405:
        return "hypertension"
    if prefix == 410:
        return "myocardial_infarction"
    if 411 <= prefix <= 414:
        return "ischemic_heart_disease"
    if prefix in {394, 395, 396, 397, 424}:
        return "valvular_disease"
    if 420 <= prefix <= 423:
        return "pericardial_disease"
    if prefix == 425:
        return "cardiomyopathy"
    if prefix in {426, 427}:
        if code.startswith("4273"):
            return "atrial_fibrillation_flutter"
        return "conduction_arrhythmia"
    if prefix == 428:
        return "heart_failure"
    if prefix == 415:
        return "pulmonary_embolism"
    if 430 <= prefix <= 438:
        return "cerebrovascular"
    return "other_circulatory"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ECG lookup tables…")
    records = pd.read_csv(ECG_ROOT / "record_list.csv", parse_dates=["ecg_time"])
    note_links = pd.read_csv(ECG_ROOT / "waveform_note_links.csv", parse_dates=["charttime"])
    mm_usecols = [
        "subject_id", "study_id", "cart_id", "ecg_time", "rr_interval",
        "qrs_onset", "qrs_end", "p_axis", "qrs_axis", "t_axis",
    ] + [f"report_{i}" for i in range(18)]
    mm = pd.read_csv(ECG_ROOT / "machine_measurements.csv", usecols=mm_usecols, low_memory=False)

    print("Loading MIMIC-IV hosp tables…")
    admissions = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        usecols=[
            "subject_id", "hadm_id", "admittime", "dischtime", "admission_type",
            "admission_location", "hospital_expire_flag", "edregtime", "edouttime",
        ],
        parse_dates=["admittime", "dischtime", "edregtime", "edouttime"],
    )
    icd_dict = pd.read_csv(MIMIC_HOSP / "d_icd_diagnoses.csv.gz")

    ecg_subjects = set(records["subject_id"])
    adm_ecg = admissions[admissions["subject_id"].isin(ecg_subjects)].copy()
    merged = records.merge(
        adm_ecg[
            ["subject_id", "hadm_id", "admittime", "dischtime", "admission_type",
             "edregtime", "edouttime", "hospital_expire_flag"]
        ],
        on="subject_id",
        how="inner",
    )
    in_hosp = merged[
        merged["ecg_time"].notna()
        & (merged["ecg_time"] >= merged["admittime"])
        & (merged["ecg_time"] <= merged["dischtime"])
    ].copy()
    # One index admission per study (if overlapping stays, keep earliest admittime)
    in_hosp = in_hosp.sort_values(["study_id", "admittime"]).drop_duplicates("study_id", keep="first")
    print("ECGs during a hospital admission:", in_hosp["study_id"].nunique())

    linked_hadm = set(in_hosp["hadm_id"])
    dx = pd.read_csv(MIMIC_HOSP / "diagnoses_icd.csv.gz")
    dx = dx[dx["hadm_id"].isin(linked_hadm)].copy()
    dx = dx.merge(icd_dict, on=["icd_code", "icd_version"], how="left")
    dx["cardiac_group"] = [classify_cardiac_icd(c, v) for c, v in zip(dx["icd_code"], dx["icd_version"])]
    primary = dx[dx["seq_num"] == 1].copy()
    primary_small = primary[["hadm_id", "icd_code", "icd_version", "long_title", "cardiac_group"]].rename(
        columns={
            "icd_code": "primary_icd_code",
            "icd_version": "primary_icd_version",
            "long_title": "primary_icd_title",
            "cardiac_group": "primary_cardiac_group",
        }
    )
    cardiac_titles = (
        dx.dropna(subset=["cardiac_group"])
        .sort_values(["hadm_id", "seq_num"])
        .groupby("hadm_id")
        .agg(
            cardiac_groups=("cardiac_group", lambda s: "|".join(dict.fromkeys(s.dropna()))),
            cardiac_icd_titles=("long_title", lambda s: " | ".join(dict.fromkeys(s.dropna().astype(str)[:8]))),
            n_cardiac_icds=("icd_code", "nunique"),
        )
        .reset_index()
    )
    in_hosp = in_hosp.merge(primary_small, on="hadm_id", how="left").merge(cardiac_titles, on="hadm_id", how="left")

    note_link_ids = set(note_links["study_id"])
    in_hosp["has_cardiologist_note_id"] = in_hosp["study_id"].isin(note_link_ids)
    candidate = in_hosp[in_hosp["has_cardiologist_note_id"]].copy()
    candidate_hadm = set(candidate["hadm_id"].astype(int))

    print("Scanning discharge notes for", len(candidate_hadm), "admissions (slow)…")
    usecols = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "text"]
    notes_by_hadm: dict[int, dict] = {}
    for chunk in pd.read_csv(MIMIC_NOTE / "discharge.csv.gz", usecols=usecols, chunksize=8_000):
        sub = chunk[chunk["hadm_id"].isin(candidate_hadm)]
        if sub.empty:
            continue
        for row in sub.itertuples(index=False):
            hid = int(row.hadm_id)
            raw_text = str(getattr(row, "text", "") or "")
            sections = parse_discharge_sections(raw_text[:8000])  # CC/HPI are at the top of the note
            cc = (sections.get("chief_complaint") or "").strip()
            hpi = (sections.get("history_of_present_illness") or "").strip()
            if cc in {"___", "None", "none"}:
                cc = ""
            rec = {
                "hadm_id": hid,
                "discharge_note_id": str(row.note_id),
                "discharge_charttime": str(getattr(row, "charttime", "")),
                "chief_complaint": cc,
                "hpi_excerpt": (hpi[:500] + "...") if len(hpi) > 500 else hpi,
                "has_chief_complaint": bool(cc) and len(cc) > 2,
                "has_hpi": bool(hpi) and len(hpi) > 20,
                "discharge_sections": "|".join(sections.keys()),
            }
            prev = notes_by_hadm.get(hid)
            if prev is None or rec["discharge_charttime"] >= prev["discharge_charttime"]:
                notes_by_hadm[hid] = rec
    discharge_df = pd.DataFrame(list(notes_by_hadm.values()))

    cohort = candidate.merge(discharge_df, on="hadm_id", how="left")
    cohort["has_discharge_note"] = cohort["discharge_note_id"].notna()
    cohort["has_chief_complaint"] = cohort["has_chief_complaint"].fillna(False).astype(bool)
    funnel = {
        "all_ecg_studies": int(len(records)),
        "unique_ecg_patients": int(records["subject_id"].nunique()),
        "studies_with_cardiologist_note_id": int(records["study_id"].isin(note_link_ids).sum()),
        "studies_in_hospital_admission": int(len(in_hosp)),
        "in_hospital_AND_cardiologist_note_id": int(len(candidate)),
        "above_AND_discharge_note": int(cohort["has_discharge_note"].sum()),
        "above_AND_chief_complaint": int(cohort["has_chief_complaint"].sum()),
    }
    final = cohort[cohort["has_chief_complaint"]].copy()

    # EK note id + machine report for the final set
    final = final.merge(
        note_links[["study_id", "note_id", "note_seq"]].rename(columns={"note_id": "ek_note_id"}),
        on="study_id",
        how="left",
    )
    mm_sub = mm[mm["study_id"].isin(set(final["study_id"]))].copy()
    mm_sub["machine_report"] = mm_sub.apply(join_machine_reports, axis=1)
    final = final.merge(mm_sub[["study_id", "report_0", "machine_report", "rr_interval"]], on="study_id", how="left")

    study_cols = [
        "subject_id", "study_id", "hadm_id", "ecg_time", "admittime", "dischtime", "admission_type",
        "path", "ek_note_id", "discharge_note_id", "chief_complaint", "hpi_excerpt",
        "primary_icd_code", "primary_icd_version", "primary_icd_title", "primary_cardiac_group",
        "cardiac_groups", "cardiac_icd_titles", "n_cardiac_icds", "report_0", "machine_report",
    ]
    study_out = (
        final[[c for c in study_cols if c in final.columns]]
        .drop_duplicates("study_id")
        .sort_values(["subject_id", "ecg_time"])
    )
    one_per_hadm = study_out.sort_values(["hadm_id", "ecg_time"]).drop_duplicates("hadm_id")
    one_cardiac = one_per_hadm[one_per_hadm["primary_cardiac_group"].notna()]
    out_path = OUT_DIR / "admissions_first_ecg_primary_cardiac_icd.csv"
    one_cardiac.to_csv(out_path, index=False)

    summary = {
        "funnel": funnel,
        "final_studies": int(len(study_out)),
        "final_patients": int(study_out["subject_id"].nunique()),
        "admissions_first_ecg": int(len(one_per_hadm)),
        "admissions_first_ecg_primary_cardiac": int(len(one_cardiac)),
        "primary_cardiac_group_counts": one_cardiac["primary_cardiac_group"].value_counts().to_dict(),
        "output": str(out_path),
    }
    (OUT_DIR / "cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    for k, v in funnel.items():
        print(f"  {k:45s} {v:,}")
    print("Wrote", out_path, "rows=", len(one_cardiac))


if __name__ == "__main__":
    main()
