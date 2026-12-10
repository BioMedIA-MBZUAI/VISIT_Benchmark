"""Build the pulmonary-primary CXR cohort and its physician/patient case bundles.

Inputs (see data_paths.py for the environment variables):
  - MIMIC-CXR 2.1.0 download of a patient sample: cxr-study-list.csv.gz, cxr-record-list.csv.gz,
    the reports and DICOMs, plus two local files beside them:
      sampled_subject_ids.txt    the sampled patients (200 for the initial subset)
      report_disease_labels.tsv  per-patient report labels (pulmonary, cardiac, keep);
                                 keep=1 = pulmonary findings without cardiac findings
  - MIMIC-IV hosp and MIMIC-IV-Note discharge notes.

Selection: CXR study date inside an admission (calendar days); primary admission ICD is
pulmonary; discharge-note chief complaint and report findings/impression present; one earliest
in-admission study per patient; stratified by primary pulmonary group (up to 4 per group in
priority order, then filled); seed 42; 30 cases, or every eligible case if fewer (24).

    python mimic_cxr_dataset/build_pulmonary_cohort.py
        initial subset -> $ENCOUNTER_DATASET_ROOT/cases/cxr/*_initial_subset.jsonl

    python mimic_cxr_dataset/build_pulmonary_cohort.py --additions --extra-sample-root DIR
        cohort expansion: the same selection on a second pulmonary-only patient sample
        (DIR holds cxr-study-list.csv.gz, cxr-record-list.csv.gz, patients_pulmonary_only.txt
        and mimic-cxr/2.1.0/files/...; 255 patients for the paper, 26 eligible), patients of
        the initial subset dropped, every eligible case kept -> *_additions.jsonl

Working tables (cohort CSVs, DICOM header cache) go to $ENCOUNTER_DATASET_ROOT/work/cxr/.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pydicom

ECHO_DS = Path(__file__).resolve().parent.parent / "mimic_echo_dataset"
sys.path.insert(0, str(ECHO_DS))

from data_paths import MIMIC_CXR_ROOT, MIMIC_HOSP, MIMIC_NOTE, cases_dir, work_dir  # noqa: E402

CXR_ROOT = MIMIC_CXR_ROOT
# Inputs/outputs that --additions switches (defaults = the initial-subset build)
LIST_DIR = CXR_ROOT                                   # cxr-study-list / cxr-record-list
SAMPLE_IDS_FILE = CXR_ROOT / "sampled_subject_ids.txt"
LABELS_FILE = CXR_ROOT / "report_disease_labels.tsv"
OUT_DIR = work_dir("cxr")
CASES_DIR = cases_dir("cxr")
KIND = "initial"                                      # or "additions"
EXCLUDE_SUBJECTS: set[int] = set()

from mimic_note_link import parse_discharge_sections  # noqa: E402
from mimic_snapshot import build_mimic_snapshot, format_procedures_for_patient  # noqa: E402
from patient_presentation import (  # noqa: E402
    chronic_pmh_from_index_dx,
    format_meds_for_patient,
    format_pmh_for_patient,
    opening_statement_from_complaint,
    visit_context_phrase,
)
from build_encounter_start import (  # noqa: E402
    _patient_facing_history,
    _patient_voice_meds,
    _patient_voice_pmh,
    _patient_voice_procedures,
)

SEED = 42
N = 30

_CXR_SECTION_RE = re.compile(
    r"^\s*(FINAL REPORT|EXAMINATION|TYPE OF EXAMINATION|INDICATION|HISTORY|"
    r"TECHNIQUE|COMPARISON|FINDINGS|IMPRESSION|CONCLUSION|RECOMMENDATION)\s*:",
    re.MULTILINE | re.IGNORECASE,
)

GROUP_OBJECTIVE = {
    "pneumonia_influenza": "Evaluate pneumonia using history and chest radiograph.",
    "copd": "Evaluate COPD exacerbation using history and chest radiograph.",
    "asthma": "Evaluate asthma exacerbation using history and chest radiograph.",
    "aspiration": "Evaluate aspiration using history and chest radiograph.",
    "ards": "Evaluate acute respiratory distress using history and chest radiograph.",
    "interstitial": "Evaluate interstitial / alveolar lung disease using history and chest radiograph.",
    "pleural": "Evaluate pleural disease (effusion or pneumothorax) using history and chest radiograph.",
    "respiratory_failure": "Evaluate respiratory failure using history and chest radiograph.",
    "pulmonary_embolism": "Evaluate pulmonary embolism using history and chest radiograph.",
    "lung_neoplasm": "Evaluate known or suspected lung neoplasm using history and chest radiograph.",
    "tuberculosis": "Evaluate pulmonary tuberculosis using history and chest radiograph.",
    "chest_trauma": "Evaluate chest trauma using history and chest radiograph.",
    "acute_lower_respiratory": "Evaluate acute lower respiratory infection using history and chest radiograph.",
    "other_respiratory": "Evaluate this pulmonary presentation using history and chest radiograph.",
}

PRIORITY = [
    "pneumonia_influenza",
    "copd",
    "asthma",
    "pulmonary_embolism",
    "respiratory_failure",
    "pleural",
    "aspiration",
    "interstitial",
    "ards",
    "lung_neoplasm",
    "chest_trauma",
    "acute_lower_respiratory",
    "tuberculosis",
    "other_respiratory",
]


def classify_pulmonary_icd(icd_code: str, icd_version: int) -> str | None:
    """Primary-ICD groups that are pulmonary / lower-airway (not cardiac, not URI)."""
    code = str(icd_code).upper().replace(".", "")
    try:
        ver = int(icd_version)
    except Exception:
        return None
    if ver == 10:
        if code.startswith("J"):
            stem = code[:3]
            if stem in {f"J{i:02d}" for i in range(0, 7)}:
                return None  # upper respiratory
            if stem in {f"J{i:02d}" for i in range(9, 19)}:
                return "pneumonia_influenza"
            if stem in {"J20", "J21", "J22"}:
                return "acute_lower_respiratory"
            if stem in {f"J{i:02d}" for i in range(40, 45)}:
                return "copd"
            if stem in {"J45", "J46"}:
                return "asthma"
            if stem == "J69":
                return "aspiration"
            if stem == "J80":
                return "ards"
            if stem == "J81":
                return None  # pulmonary edema — usually cardiac
            if stem in {"J82", "J84"}:
                return "interstitial"
            if stem in {"J85", "J86"}:
                return "other_respiratory"
            if stem in {f"J{i:02d}" for i in range(90, 95)}:
                return "pleural"
            if stem == "J96":
                return "respiratory_failure"
            if stem in {f"J{i:02d}" for i in range(60, 71)}:
                return "other_respiratory"
            if stem in {"J95", "J98", "J99"}:
                return "other_respiratory"
            return None
        if code.startswith("I26"):
            return "pulmonary_embolism"
        if code.startswith("C34") or code.startswith("C780"):
            return "lung_neoplasm"
        if code.startswith("A15") or code.startswith("A16"):
            return "tuberculosis"
        if code.startswith("S27"):
            return "chest_trauma"
        return None
    if not code[:3].isdigit():
        return None
    prefix = int(code[:3])
    if prefix in {480, 481, 482, 483, 484, 485, 486, 487, 488}:
        return "pneumonia_influenza"
    if prefix in {490, 491, 492, 496}:
        return "copd"
    if prefix == 493:
        return "asthma"
    if prefix == 507:
        return "aspiration"
    if prefix in {515, 516, 517}:
        return "interstitial"
    if prefix in {510, 511, 512}:
        return "pleural"
    if prefix == 518:
        if code.startswith("5185") or code.startswith("51882"):
            return "ards"
        return "respiratory_failure"
    if prefix == 415:
        return "pulmonary_embolism"
    if prefix == 162 or code.startswith("1970"):
        return "lung_neoplasm"
    if 11 <= prefix <= 12:
        return "tuberculosis"
    if prefix == 860:
        return "chest_trauma"
    if prefix in {494, 495, 500, 501, 502, 503, 504, 505, 506, 508, 513, 519}:
        return "other_respiratory"
    return None


def parse_cxr_report(text: str) -> dict[str, str]:
    if not text or not isinstance(text, str):
        return {}
    t = text.replace("\r\n", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    sections: dict[str, str] = {}
    matches = list(_CXR_SECTION_RE.finditer(t))
    for i, m in enumerate(matches):
        name = m.group(1).strip().lower().replace(" ", "_")
        if name == "type_of_examination":
            name = "examination"
        if name == "conclusion":
            name = "impression"
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(t)
        body = t[start:end].strip()
        if body and body not in {"___", "None", "none"}:
            sections[name] = body
    return sections


def parse_dicom_datetime(study_date, study_time):
    if not study_date or str(study_date) in {"", "None"}:
        return pd.NaT
    d = str(study_date).split(".")[0].zfill(8)
    t = str(study_time or "000000").split(".")[0].zfill(6)[:6]
    try:
        return pd.to_datetime(f"{d}{t}", format="%Y%m%d%H%M%S", errors="coerce")
    except Exception:
        return pd.NaT


def clean_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.replace("\r\n", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def truncate(t: str, n: int = 1000) -> str:
    t = clean_text(t)
    if len(t) <= n:
        return t
    return t[: n - 3].rsplit(" ", 1)[0] + "..."


def infer_presenting_label(cc: str) -> str | None:
    t = (cc or "").lower()
    if any(x in t for x in ["chest pain", "chest pressure", "angina"]):
        return "chest pain"
    if any(x in t for x in ["shortness of breath", "dyspnea", "sob", "hypoxia", "cough"]):
        return "shortness of breath"
    if any(x in t for x in ["syncope", "faint", "dizziness"]):
        return "fainting"
    return None


def load_or_read_headers(records: pd.DataFrame) -> pd.DataFrame:
    cache = OUT_DIR / "dicom_headers.csv"
    if cache.exists():
        cached = pd.read_csv(cache, parse_dates=["study_datetime"])
        if len(cached) == len(records) and set(cached["dicom_id"]) == set(records["dicom_id"]):
            print("Loaded cached DICOM headers:", len(cached))
            return cached
    print("Reading DICOM headers (stop_before_pixels)…")
    header_rows = []
    for i, row in enumerate(records.itertuples(index=False), start=1):
        dcm_path = CXR_ROOT / row.path
        info = {
            "subject_id": int(row.subject_id),
            "study_id": int(row.study_id),
            "dicom_id": row.dicom_id,
            "dicom_path": row.path,
            "study_datetime": pd.NaT,
            "view_position": "",
            "modality": "",
            "rows": None,
            "columns": None,
            "dicom_exists": dcm_path.exists(),
        }
        if dcm_path.exists():
            try:
                ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True, force=True)
                info["study_datetime"] = parse_dicom_datetime(
                    getattr(ds, "StudyDate", None), getattr(ds, "StudyTime", None)
                )
                info["view_position"] = str(getattr(ds, "ViewPosition", "") or "")
                info["modality"] = str(getattr(ds, "Modality", "") or "")
                info["rows"] = int(getattr(ds, "Rows", 0) or 0) or None
                info["columns"] = int(getattr(ds, "Columns", 0) or 0) or None
            except Exception as exc:
                info["view_position"] = f"read_error:{type(exc).__name__}"
        if i % 250 == 0:
            print(f"  headers {i}/{len(records)}")
        header_rows.append(info)
    headers = pd.DataFrame(header_rows)
    headers.to_csv(cache, index=False)
    print("Wrote", cache)
    return headers


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sampled_ids = {
        int(x) for x in SAMPLE_IDS_FILE.read_text().split() if x.strip().isdigit()
    }
    labels = pd.read_csv(LABELS_FILE, sep="\t")
    labels_s = labels[labels["subject_id"].isin(sampled_ids)]
    print("sampled patients:", len(sampled_ids))
    print("keep flags in sample:\n", labels_s[["pulmonary", "cardiac", "keep"]].value_counts().to_string())

    studies = pd.read_csv(LIST_DIR / "cxr-study-list.csv.gz")
    records = pd.read_csv(LIST_DIR / "cxr-record-list.csv.gz")
    studies["report_exists"] = [(CXR_ROOT / p).exists() for p in studies["path"]]
    records["dicom_exists"] = [(CXR_ROOT / p).exists() for p in records["path"]]
    print("studies", len(studies), "reports on disk", int(studies.report_exists.sum()))
    print("records", len(records), "dicoms on disk", int(records.dicom_exists.sum()))

    headers = load_or_read_headers(records)
    study_dt = (
        headers.dropna(subset=["study_datetime"])
        .groupby("study_id", as_index=False)
        .agg(
            study_datetime=("study_datetime", "min"),
            n_dicoms=("dicom_id", "nunique"),
            dicom_ids=("dicom_id", lambda s: "|".join(map(str, s))),
            dicom_paths=("dicom_path", lambda s: "|".join(map(str, s))),
            view_positions=("view_position", lambda s: "|".join(map(str, s))),
        )
    )
    studies = studies.merge(study_dt, on="study_id", how="left")
    parsed = []
    for row in studies.itertuples(index=False):
        p = CXR_ROOT / row.path
        text = p.read_text(errors="replace") if p.exists() else ""
        sec = parse_cxr_report(text)
        parsed.append(
            {
                "study_id": int(row.study_id),
                "examination": sec.get("examination", ""),
                "indication": sec.get("indication", "") or sec.get("history", ""),
                "findings": sec.get("findings", ""),
                "impression": sec.get("impression", ""),
            }
        )
    studies = studies.merge(pd.DataFrame(parsed), on="study_id", how="left")
    studies = studies.merge(
        labels[["subject_id", "pulmonary", "cardiac", "keep"]].drop_duplicates("subject_id"),
        on="subject_id",
        how="left",
    )

    patients = pd.read_csv(MIMIC_HOSP / "patients.csv.gz")
    admissions = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "edregtime", "edouttime"],
    )
    dx = pd.read_csv(MIMIC_HOSP / "diagnoses_icd.csv.gz")
    d_icd = pd.read_csv(MIMIC_HOSP / "d_icd_diagnoses.csv.gz")

    cxr_pts = set(studies.subject_id.astype(int))
    print("CXR patients also in patients.csv:", int(patients.subject_id.isin(cxr_pts).sum()), "/", len(cxr_pts))
    adm = admissions[admissions.subject_id.isin(cxr_pts)].copy()
    timed = studies.dropna(subset=["study_datetime"]).copy()
    timed["study_datetime"] = pd.to_datetime(timed["study_datetime"])
    merged = timed.merge(adm, on="subject_id", how="inner")
    # Calendar-day overlap: DICOM StudyTime is often shifted vs EHR clocks
    # (same issue as ECG). Require the study date to fall on an admission date.
    merged["study_date"] = pd.to_datetime(merged["study_datetime"]).dt.normalize()
    merged["admit_date"] = pd.to_datetime(merged["admittime"]).dt.normalize()
    merged["disch_date"] = pd.to_datetime(merged["dischtime"]).dt.normalize()
    in_hosp = merged[
        (merged.admit_date <= merged.study_date) & (merged.study_date <= merged.disch_date)
    ].copy()
    in_hosp_dt = merged[
        (merged.admittime <= merged.study_datetime) & (merged.study_datetime <= merged.dischtime)
    ]
    print(
        "in-hospital CXR studies (calendar-day):",
        len(in_hosp),
        "patients",
        in_hosp.subject_id.nunique(),
        "| datetime-strict:",
        len(in_hosp_dt),
        "patients",
        in_hosp_dt.subject_id.nunique(),
    )
    in_hosp["_dt_hit"] = (
        (in_hosp.admittime <= in_hosp.study_datetime) & (in_hosp.study_datetime <= in_hosp.dischtime)
    )
    in_hosp = (
        in_hosp.sort_values(["study_id", "_dt_hit", "admittime"], ascending=[True, False, True])
        .drop_duplicates("study_id", keep="first")
        .drop(columns=["_dt_hit"])
    )

    dx_s = dx[dx.hadm_id.isin(set(in_hosp.hadm_id.astype(int)))].copy()
    dx_s = dx_s.merge(d_icd, on=["icd_code", "icd_version"], how="left")
    dx_s["pulmonary_group"] = [
        classify_pulmonary_icd(c, v) for c, v in zip(dx_s.icd_code, dx_s.icd_version)
    ]
    primary = dx_s[dx_s.seq_num == 1][
        ["hadm_id", "icd_code", "icd_version", "long_title", "pulmonary_group"]
    ].rename(
        columns={
            "icd_code": "primary_icd_code",
            "icd_version": "primary_icd_version",
            "long_title": "primary_icd_title",
            "pulmonary_group": "primary_pulmonary_group",
        }
    )
    pulm_titles = (
        dx_s[dx_s.pulmonary_group.notna()]
        .groupby("hadm_id")
        .agg(
            pulmonary_groups=("pulmonary_group", lambda s: "|".join(sorted(set(s)))),
            pulmonary_icd_titles=("long_title", lambda s: " | ".join(str(x) for x in s.head(8))),
            n_pulmonary_icds=("icd_code", "nunique"),
        )
        .reset_index()
    )
    in_hosp = in_hosp.merge(primary, on="hadm_id", how="left").merge(pulm_titles, on="hadm_id", how="left")
    print(
        "in-hospital primary pulmonary groups:\n",
        in_hosp.drop_duplicates("hadm_id")["primary_pulmonary_group"]
        .fillna("(non-pulmonary)")
        .value_counts()
        .to_string(),
    )

    candidate_hadm = set(in_hosp.hadm_id.astype(int))
    print("Scanning discharge notes…")
    notes_by_hadm: dict[int, dict] = {}
    usecols = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "text"]
    for chunk in pd.read_csv(MIMIC_NOTE / "discharge.csv.gz", usecols=usecols, chunksize=8_000):
        sub = chunk[chunk["hadm_id"].isin(candidate_hadm)]
        if sub.empty:
            continue
        for row in sub.itertuples(index=False):
            hid = int(row.hadm_id)
            sections = parse_discharge_sections(str(getattr(row, "text", "") or "")[:8000])
            cc = (sections.get("chief_complaint") or "").strip()
            hpi = (sections.get("history_of_present_illness") or "").strip()
            if cc in {"___", "None", "none"}:
                cc = ""
            rec = {
                "hadm_id": hid,
                "discharge_note_id": row.note_id,
                "chief_complaint": cc,
                "hpi_excerpt": hpi[:2000],
            }
            prev = notes_by_hadm.get(hid)
            if prev is None or str(row.charttime) >= str(prev.get("charttime", "")):
                rec["charttime"] = str(row.charttime)
                notes_by_hadm[hid] = rec
    notes_df = pd.DataFrame(notes_by_hadm.values()) if notes_by_hadm else pd.DataFrame(
        columns=["hadm_id", "discharge_note_id", "chief_complaint", "hpi_excerpt"]
    )
    notes_df = notes_df.drop(columns=["charttime"], errors="ignore")
    study_out = in_hosp.merge(notes_df, on="hadm_id", how="left")
    study_out["has_cc"] = study_out["chief_complaint"].fillna("").str.len() > 2
    with_cc = study_out[study_out.has_cc].copy()
    pulm = with_cc[with_cc.primary_pulmonary_group.notna()].copy()
    print("in-hospital + CC studies:", len(with_cc), "patients", with_cc.subject_id.nunique())
    print("… and pulmonary primary ICD:", len(pulm), "patients", pulm.subject_id.nunique())
    print(pulm.drop_duplicates("hadm_id").primary_pulmonary_group.value_counts().to_string())

    one_per_hadm = pulm.sort_values(["hadm_id", "study_datetime"]).drop_duplicates("hadm_id", keep="first")
    one_per_pt = pulm.sort_values(["subject_id", "admittime", "study_datetime"]).drop_duplicates(
        "subject_id", keep="first"
    )

    keep_cols = [
        "subject_id", "study_id", "hadm_id", "path", "study_datetime", "admittime", "dischtime",
        "admission_type", "admission_location", "n_dicoms", "dicom_ids", "dicom_paths",
        "view_positions", "examination", "indication", "findings", "impression",
        "primary_icd_code", "primary_icd_version", "primary_icd_title", "primary_pulmonary_group",
        "pulmonary_groups", "pulmonary_icd_titles", "n_pulmonary_icds",
        "discharge_note_id", "chief_complaint", "hpi_excerpt", "keep", "pulmonary", "cardiac",
    ]
    for c in keep_cols:
        if c not in study_out.columns:
            study_out[c] = None
        if c not in with_cc.columns:
            with_cc[c] = None
        if c not in pulm.columns:
            pulm[c] = None

    study_path = OUT_DIR / "studies_radiology_report_and_cc.csv"
    patient_path = OUT_DIR / "patients_radiology_report_and_cc.csv"
    one_path = OUT_DIR / "admissions_first_cxr_radiology_report_and_cc.csv"
    primary_path = OUT_DIR / "studies_primary_pulmonary_icd.csv"
    one_p_path = OUT_DIR / "admissions_first_cxr_primary_pulmonary_icd.csv"

    with_cc[keep_cols].to_csv(study_path, index=False)
    (
        with_cc.groupby("subject_id")
        .agg(n_studies=("study_id", "nunique"), n_admissions=("hadm_id", "nunique"))
        .reset_index()
        .to_csv(patient_path, index=False)
    )
    one_per_hadm_all = with_cc.sort_values(["hadm_id", "study_datetime"]).drop_duplicates("hadm_id", keep="first")
    one_per_hadm_all[keep_cols].to_csv(one_path, index=False)
    pulm[keep_cols].to_csv(primary_path, index=False)
    one_per_hadm[keep_cols].to_csv(one_p_path, index=False)

    summary = {
        "sampled_patients": len(sampled_ids),
        "keep_definition": "report_disease_labels.tsv keep=1: pulmonary findings without cardiac findings",
        "local_studies": int(len(studies)),
        "in_hospital_studies": int(len(in_hosp)),
        "in_hospital_patients": int(in_hosp.subject_id.nunique()),
        "in_hospital_and_cc_studies": int(len(with_cc)),
        "in_hospital_and_cc_patients": int(with_cc.subject_id.nunique()),
        "primary_pulmonary_icd_studies": int(len(pulm)),
        "primary_pulmonary_icd_patients": int(pulm.subject_id.nunique()),
        "admissions_first_cxr_primary_pulmonary": int(len(one_per_hadm)),
        "primary_pulmonary_group_counts": pulm.drop_duplicates("hadm_id")["primary_pulmonary_group"]
        .value_counts()
        .to_dict(),
        "outputs": {
            "studies": str(study_path),
            "patients": str(patient_path),
            "admissions_first_cxr": str(one_path),
            "primary_pulmonary_icd_studies": str(primary_path),
            "admissions_first_cxr_primary_pulmonary": str(one_p_path),
        },
    }
    (OUT_DIR / "exploration_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("Wrote exploration CSVs + summary")

    # ---- 30-case (or all eligible) subset ----
    CASES = CASES_DIR
    CASES.mkdir(parents=True, exist_ok=True)
    pool = one_per_pt.copy()
    pool = pool[~pool["subject_id"].astype(int).isin(EXCLUDE_SUBJECTS)]
    pool = pool[pool["chief_complaint"].fillna("").str.len() > 2]
    has_report = pool["impression"].fillna("").str.len().gt(5) | pool["findings"].fillna("").str.len().gt(5)
    pool = pool[has_report]
    pool = pool[pool["n_dicoms"].fillna(0).astype(float) >= 1]
    print("Eligible unique patients (pulmonary primary + CC + report + DICOM):", len(pool))
    print(pool["primary_pulmonary_group"].value_counts().to_string())

    rng = random.Random(SEED)
    by_g: dict[str, list] = defaultdict(list)
    for rec in pool.to_dict(orient="records"):
        by_g[str(rec["primary_pulmonary_group"])].append(rec)
    for g in by_g:
        rng.shuffle(by_g[g])

    selected: list[dict] = []
    used: set[int] = set()
    target = min(N, len(pool))
    for g in PRIORITY:
        taken = 0
        for rec in by_g.get(g, []):
            if taken >= 4 or len(selected) >= target:
                break
            sid = int(rec["subject_id"])
            if sid in used:
                continue
            selected.append(rec)
            used.add(sid)
            taken += 1
    for g in PRIORITY:
        for rec in by_g.get(g, []):
            if len(selected) >= target:
                break
            sid = int(rec["subject_id"])
            if sid in used:
                continue
            selected.append(rec)
            used.add(sid)
        if len(selected) >= target:
            break
    selected = selected[:target]
    print(f"Selected {len(selected)} patients / studies")
    print(Counter(r["primary_pulmonary_group"] for r in selected))

    subj_ids = {int(r["subject_id"]) for r in selected}
    print("Loading snapshot tables…")
    admissions_all = admissions[admissions.subject_id.isin(subj_ids)].copy()
    diagnoses_all = dx[dx.subject_id.isin(subj_ids)].copy()
    procedures = pd.read_csv(MIMIC_HOSP / "procedures_icd.csv.gz")
    procedures = procedures[procedures.subject_id.isin(subj_ids)].copy()
    d_icd_procedures = pd.read_csv(MIMIC_HOSP / "d_icd_procedures.csv.gz")
    rx_chunks = []
    rx_usecols = ["subject_id", "hadm_id", "starttime", "drug", "formulary_drug_cd", "route"]
    for chunk in pd.read_csv(MIMIC_HOSP / "prescriptions.csv.gz", usecols=rx_usecols, chunksize=500_000):
        sub = chunk[chunk.subject_id.isin(subj_ids)]
        if len(sub):
            rx_chunks.append(sub)
    prescriptions = pd.concat(rx_chunks, ignore_index=True) if rx_chunks else pd.DataFrame(columns=rx_usecols)
    omr = pd.read_csv(MIMIC_HOSP / "omr.csv.gz")
    omr = omr[omr.subject_id.isin(subj_ids)].copy()
    pat_demo = patients[patients.subject_id.isin(subj_ids)].set_index("subject_id")

    def index_dx_list(subject_id: int, hadm_id: int) -> list[dict]:
        dxx = diagnoses_all[(diagnoses_all.subject_id == subject_id) & (diagnoses_all.hadm_id == hadm_id)]
        if dxx.empty:
            return []
        merged_dx = dxx.merge(d_icd, on=["icd_code", "icd_version"], how="left")
        out = []
        for _, r in merged_dx.sort_values("seq_num").iterrows():
            out.append(
                {
                    "seq_num": int(r["seq_num"]),
                    "icd_code": str(r["icd_code"]),
                    "icd_version": int(r["icd_version"]),
                    "title": str(r.get("long_title", "")),
                }
            )
        return out

    bundles = []
    encounter_rows = []
    manifest_cases = []
    for row in selected:
        subject_id = int(row["subject_id"])
        study_id = str(int(row["study_id"]))
        hadm_id = int(row["hadm_id"])
        case_id = f"{subject_id}_{study_id}"
        group = str(row["primary_pulmonary_group"])
        cc = clean_text(str(row["chief_complaint"]))
        hpi = truncate(str(row.get("hpi_excerpt") or ""), 1000)
        indication = truncate(str(row.get("indication") or ""), 400)
        findings = truncate(str(row.get("findings") or ""), 1200)
        impression = truncate(str(row.get("impression") or ""), 800)
        primary_title = clean_text(str(row.get("primary_icd_title") or ""))
        cutoff = str(row["admittime"])
        study_dt_s = str(row["study_datetime"])
        if subject_id in pat_demo.index:
            dem = pat_demo.loc[subject_id]
            sex = "female" if str(dem["gender"]).upper() == "F" else "male"
            demographics = f"{int(dem['anchor_age'])}-year-old {sex}"
        else:
            demographics = "Adult patient"
        snapshot = build_mimic_snapshot(
            subject_id, hadm_id, cutoff,
            admissions_all, diagnoses_all, d_icd, prescriptions, omr,
            procedures, d_icd_procedures, labevents=None,
        )
        pre = snapshot.get("pre_visit") or {}
        idx = snapshot.get("index_visit") or {}
        index_dx = index_dx_list(subject_id, hadm_id)
        index_chronic = chronic_pmh_from_index_dx(index_dx, infer_presenting_label(cc))
        pmh_text = format_pmh_for_patient(pre.get("pmh_diagnoses") or [], index_chronic)
        med_text = format_meds_for_patient(pre.get("medications") or [])
        proc_text = format_procedures_for_patient(pre.get("procedures") or [])
        vctx = visit_context_phrase(idx) or str(row.get("admission_type") or "")
        history = (
            f"{demographics}. {hpi} They do not know the chest radiograph interpretation yet."
            if hpi
            else (
                f"{demographics} presents for {vctx or 'hospital evaluation'}. "
                f"The main concern is: {cc}. They do not know the chest radiograph interpretation yet."
            )
        )
        dicom_paths = [p for p in str(row.get("dicom_paths") or "").split("|") if p]
        dicom_ids = [d for d in str(row.get("dicom_ids") or "").split("|") if d]
        views = [v for v in str(row.get("view_positions") or "").split("|")]
        abs_paths = [str(CXR_ROOT / p) for p in dicom_paths]
        physician_objective = GROUP_OBJECTIVE.get(
            group, "Evaluate this pulmonary presentation using history and chest radiograph."
        )
        patient_actor = {
            "demographics": demographics,
            "chief_complaint": cc,
            "history": history,
            "symptoms": {"primary": cc, "secondary": []},
            "past_medical_history": pmh_text,
            "procedures_pre_visit": proc_text,
            "medications_pre_visit": med_text,
            "social_history": (
                f"Insurance: {idx.get('insurance', 'unknown')}. "
                f"Marital status: {idx.get('marital_status', 'unknown')}."
            ),
            "review_of_systems": "Answer based on the history of present illness only.",
            "presentation_source": "mimic_discharge_note",
            "visit_context": vctx,
            "history_from_note": bool(hpi),
            "forbidden_terms": ["impression", "radiograph shows", "chest x-ray shows", primary_title.lower()],
        }
        bundle = {
            "case_id": case_id,
            "schema_version": "0.2-cxr",
            "subject_id": subject_id,
            "study_id": study_id,
            "included": True,
            "exclusion_reasons": [],
            "agents": ["physician", "patient"],
            "cxr_encounter": {
                "report_relpath": str(row["path"]),
                "report_abspath": str(CXR_ROOT / row["path"]),
                "study_datetime": study_dt_s,
                "n_dicoms": int(row.get("n_dicoms") or len(dicom_paths)),
                "dicom_ids": dicom_ids,
                "dicom_relpaths": dicom_paths,
                "dicom_abspaths": abs_paths,
                "view_positions": views,
                "examination": clean_text(str(row.get("examination") or "")),
                "indication": indication,
                "findings": findings,
                "impression": impression,
                "primary_pulmonary_group": group,
            },
            "mimic_linkage": {
                "index_hadm_id": hadm_id,
                "index_time_cutoff": cutoff,
                "study_datetime": study_dt_s,
                "linkage_method": "dicom_study_date_within_admission_calendar_dates",
                "linkage_confidence": "high",
                "admission_type": str(row.get("admission_type") or ""),
                "admission_location": idx.get("admission_location"),
            },
            "physician_objective": physician_objective,
            "patient_actor": patient_actor,
            "mimic_notes": {
                "index_discharge": {
                    "note_id": str(row.get("discharge_note_id") or ""),
                    "hadm_id": hadm_id,
                    "chief_complaint": cc,
                    "hpi_excerpt": hpi,
                    "presentation_safe": {"chief_complaint": cc, "hpi_excerpt": hpi},
                    "source": "mimic_iv_note_discharge",
                },
                "index_radiology_report": {
                    "study_id": study_id,
                    "source": "mimic_cxr_txt",
                    "indication": indication,
                    "findings": findings,
                    "impression": impression,
                    "usage_rule": "findings/impression are oracle / tool-after-order only; not shown at t=0",
                },
            },
            "mimic_snapshot": snapshot,
            "mimic_validation": {
                "primary_icd_code": str(row.get("primary_icd_code") or ""),
                "primary_icd_version": row.get("primary_icd_version"),
                "primary_icd_title": primary_title,
                "primary_pulmonary_group": group,
                "pulmonary_groups": str(row.get("pulmonary_groups") or ""),
                "pulmonary_icd_titles": str(row.get("pulmonary_icd_titles") or ""),
                "n_pulmonary_icds": row.get("n_pulmonary_icds"),
                "report_keep": int(row.get("keep") or 1),
                "index_diagnoses": index_dx,
            },
            "hidden_eval": {
                "question": f"What are the main chest radiograph findings for this {group.replace('_', ' ')} presentation?",
                "answer_impression": impression,
                "answer_findings": findings,
                "answer_primary_icd_title": primary_title,
                "answer_primary_pulmonary_group": group,
                "ground_truth_source": "mimic_cxr_report_impression_plus_primary_icd",
            },
            "correct_finding": {
                "primary_pulmonary_group": group,
                "primary_icd_title": primary_title,
                "impression": impression,
            },
            "oracle": {
                "impression": impression,
                "findings": findings,
                "indication": indication,
                "primary_icd_title": primary_title,
                "radiology_report_available": True,
            },
        }
        bundles.append(bundle)
        hist = _patient_facing_history(history, vctx)
        hist = hist.replace("echocardiogram", "chest radiograph").replace("echo ", "CXR ")
        encounter_rows.append(
            {
                "case_id": case_id,
                "schema_version": "1.0-cxr",
                "backend_ref": {
                    "file": f"cxr_case_bundles_{'initial_subset' if KIND == 'initial' else 'additions'}.jsonl",
                    "schema_version": "0.2-cxr",
                    "subject_id": subject_id,
                    "study_id": study_id,
                },
                "encounter_start": {
                    "demographics": demographics,
                    "chief_complaint": cc,
                    "opening_statement": opening_statement_from_complaint(cc),
                    "physician_objective": physician_objective,
                },
                "patient_private": {
                    "symptoms": {"primary": cc, "secondary": []},
                    "history_narrative": hist,
                    "past_medical_history": _patient_voice_pmh(pmh_text),
                    "procedures": _patient_voice_procedures(proc_text),
                    "procedures_from_admission_note": None,
                    "medications": _patient_voice_meds(med_text),
                    "social_history": patient_actor["social_history"],
                    "review_of_systems": patient_actor["review_of_systems"],
                    "visit_context": vctx,
                    "does_not_know": [
                        "Chest radiograph findings / impression",
                        "Detailed lab numbers unless told before visit",
                        "Final diagnosis from this admission",
                    ],
                    "presentation_source": "mimic_discharge_note",
                    "admission_type": idx.get("admission_type"),
                    "admission_location": idx.get("admission_location"),
                    "n_prior_admissions": pre.get("n_prior_admissions", 0),
                },
                "runtime_notes": {
                    "physician_visible_fields": [
                        "demographics",
                        "chief_complaint",
                        "opening_statement",
                        "physician_objective",
                    ],
                    "backend_fields_via_tools_only": [
                        "mimic_snapshot",
                        "cxr_encounter.dicom_abspaths",
                        "hidden_eval",
                        "oracle",
                    ],
                },
            }
        )
        manifest_cases.append(
            {
                "case_id": case_id,
                "subject_id": subject_id,
                "study_id": study_id,
                "hadm_id": hadm_id,
                "primary_pulmonary_group": group,
                "primary_icd_title": primary_title,
                "chief_complaint": cc,
                "impression": impression[:160],
                "n_dicoms": len(dicom_paths),
                "n_prior_admissions": pre.get("n_prior_admissions", 0),
            }
        )

    bundles.sort(key=lambda c: c["case_id"])
    encounter_rows.sort(key=lambda c: c["case_id"])
    manifest_cases.sort(key=lambda c: c["case_id"])
    tag = "initial_subset" if KIND == "initial" else "additions"
    bundle_path = CASES / f"cxr_case_bundles_{tag}.jsonl"
    enc_path = CASES / f"encounter_start_{tag}.jsonl"
    with bundle_path.open("w") as f:
        for b in bundles:
            f.write(json.dumps(b, default=str) + "\n")
    with enc_path.open("w") as f:
        for e in encounter_rows:
            f.write(json.dumps(e, default=str) + "\n")
    sample_path = OUT_DIR / "sample_studies.jsonl"
    with sample_path.open("w") as f:
        for b in bundles:
            rec = {
                "case_id": b["case_id"],
                "subject_id": b["subject_id"],
                "study_id": b["study_id"],
                "hadm_id": b["mimic_linkage"]["index_hadm_id"],
                "chief_complaint": b["patient_actor"]["chief_complaint"],
                "primary_icd_title": b["mimic_validation"]["primary_icd_title"],
                "primary_pulmonary_group": b["mimic_validation"]["primary_pulmonary_group"],
                "indication": b["cxr_encounter"]["indication"],
                "impression": b["cxr_encounter"]["impression"],
                "n_dicoms": b["cxr_encounter"]["n_dicoms"],
                "report_path": b["cxr_encounter"]["report_relpath"],
            }
            f.write(json.dumps(rec, default=str) + "\n")
    group_counts = Counter(c["primary_pulmonary_group"] for c in manifest_cases)
    manifest = {
        "name": "initial_subset_primary_pulmonary",
        "n_requested": N,
        "n_selected": len(bundles),
        "n_unique_patients": len({b["subject_id"] for b in bundles}),
        "n_unique_studies": len({b["study_id"] for b in bundles}),
        "seed": SEED,
        "source_sample": str(CXR_ROOT / "sampled_subject_ids.txt"),
        "keep_source": str(CXR_ROOT / "report_disease_labels.tsv"),
        "selection_rule": (
            "Local 200 keep=1 (pulmonary-only CXR reports) patients; CXR study date "
            "overlaps an admission calendar window; primary ICD is pulmonary; "
            "discharge CC + radiology findings/impression; one earliest in-admission "
            "study per patient; stratified by primary_pulmonary_group; seed=42. "
            "If fewer than 30 patients qualify, keep all eligible."
        ),
        "agents": ["physician", "patient"],
        "group_counts": dict(group_counts),
        "n_with_prior_admissions": sum(1 for c in manifest_cases if c["n_prior_admissions"] > 0),
        "cases": manifest_cases,
        "outputs": {
            "bundles": str(bundle_path),
            "encounter_start": str(enc_path),
            "sample_studies": str(sample_path),
        },
    }
    if KIND == "additions":
        manifest.update({
            "name": "additions",
            "extends": "initial_subset_primary_pulmonary",
            "n_requested": "all eligible",
            "source_sample": str(SAMPLE_IDS_FILE),
            "selection_rule": (
                "Same rules as the initial subset, on the extra keep=1 patient sample; "
                "no patient from the initial subset; every eligible case kept."
            ),
            "case_ids": [b["case_id"] for b in bundles],
        })
        (CASES / "additions_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        print("Wrote", bundle_path, enc_path, CASES / "additions_manifest.json")
        return
    (CASES / "initial_subset_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (CASES / "README.md").write_text(
        "# CXR cases — physician + patient only\n\n"
        f"{len(bundles)} studies / {len(bundles)} patients from the sampled MIMIC-CXR patients.\n\n"
        "- Report labels: `keep=1` (pulmonary findings, no cardiac findings) in `report_disease_labels.tsv`\n"
        "- Primary admission ICD is **pulmonary** (ICD-10 J* lower airway / I26 / C34 / etc.)\n"
        "- One earliest in-admission CXR per patient\n"
        "- Radiology report text (indication/findings/impression) present\n"
        "- Discharge chief complaint present\n"
        "- `mimic_snapshot` pre-visit PMH/meds/procedures included (no labs)\n"
        "- Ground truth = CXR impression + primary ICD\n"
    )
    print("Wrote", bundle_path)
    print("groups:", dict(group_counts))
    for c in manifest_cases:
        print(
            f"  {c['case_id']}: {c['primary_pulmonary_group']} | "
            f"{c['primary_icd_title'][:65]} | CC={c['chief_complaint'][:40]}"
        )


if __name__ == "__main__":
    import argparse
    import os

    _ap = argparse.ArgumentParser()
    _ap.add_argument("--additions", action="store_true", help="cohort expansion (see module docstring)")
    _ap.add_argument(
        "--extra-sample-root", type=Path, default=os.environ.get("MIMIC_CXR_EXTRA_SAMPLE"),
        help="--additions only: folder of the second patient sample (env MIMIC_CXR_EXTRA_SAMPLE)",
    )
    _args = _ap.parse_args()
    if _args.additions:
        if not _args.extra_sample_root:
            raise SystemExit("--additions needs --extra-sample-root (or MIMIC_CXR_EXTRA_SAMPLE)")
        NEW = Path(_args.extra_sample_root).expanduser()
        LABELS_FILE = CXR_ROOT / "report_disease_labels.tsv"   # labels of the main download
        CXR_ROOT = NEW / "mimic-cxr" / "2.1.0"
        LIST_DIR = NEW
        SAMPLE_IDS_FILE = NEW / "patients_pulmonary_only.txt"
        OUT_DIR = work_dir("cxr") / "additions"
        KIND = "additions"
        N = 10_000                                        # keep every eligible case
        _init = CASES_DIR / "cxr_case_bundles_initial_subset.jsonl"
        EXCLUDE_SUBJECTS = {json.loads(l)["subject_id"] for l in _init.read_text().splitlines() if l.strip()}
    main()
