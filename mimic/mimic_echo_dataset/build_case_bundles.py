"""
Step 2 (v0.2): Build case bundles with MIMIC visit linkage and pre-visit history.

Includes only cases where:
  1. Echo study links to an index hadm_id (high/medium confidence preferred)
  2. Yes/no EchoQA question maps to MIMIC ICD on index visit
  3. EchoQA answer aligns with MIMIC (definitive correct_finding)

Outputs (in $ENCOUNTER_DATASET_ROOT/work/echo/, see data_paths.py):
  echo_case_bundles_definitive.jsonl   — filtered agentic-ready cases
  echo_case_bundles_all.jsonl          — all built cases with exclusion flags
  echo_case_bundles_summary.json

Requires echo-study-list.csv (EchoQA extension bundle or MIMIC-IV-ECHO) for visit linkage:
  .../mimic-iv-echo-ext-mimicechoqa-.../echo-study-list.csv

Usage:
  python build_case_bundles.py
  python build_case_bundles.py --include-low-linkage
  python build_case_bundles.py --yes-no-only          # original yes/no ICD filter only
  python build_case_bundles.py --with-labs
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

import pandas as pd

from finding_validation import (
    build_correct_finding,
    validate_echoqa_against_mimic,
)
from mimic_note_link import (
    build_index_discharge_note,
    enrich_patient_from_note,
    load_discharge_notes_for_hadm_ids,
)
from mimic_snapshot import build_mimic_snapshot, format_procedures_for_patient
from patient_presentation import (
    build_chief_complaint,
    build_history,
    build_review_of_systems,
    build_secondary_symptoms,
    format_meds_for_patient,
    format_pmh_for_patient,
    visit_context_phrase,
    chronic_pmh_from_index_dx,
)
from mimic_visit_link import VisitLink, link_studies
from data_paths import ECHOQA_EXT_ROOT, MIMIC_HOSP, work_dir

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ECHOQA_JSON = ECHOQA_EXT_ROOT / "MIMICEchoQA" / "MIMICEchoQA.json"
ECHOQA_ROOT = ECHOQA_JSON.parent
OUTPUT_DIR = work_dir("echo")

SCHEMA_VERSION = "0.2"

SUBJECT_RE = re.compile(r"/p(\d{8})/")
STUDY_RE = re.compile(r"/s(\d+)/")

FORBIDDEN_TERM_PATTERNS = [
    r"aortic stenosis",
    r"aortic regurgitation",
    r"mitral stenosis",
    r"mitral regurgitation",
    r"tricuspid regurgitation",
    r"pericardial effusion",
    r"atrial fibrillation",
    r"ejection fraction",
    r"\bef\b",
    r"\blvef\b",
    r"\d+\s*%",
]

STRUCTURE_OBJECTIVE: dict[str, str] = {
    "Left Ventricle": "left ventricular function and related findings",
    "Aortic Valve": "aortic valve function and related findings",
    "Mitral Valve": "mitral valve function and related findings",
    "Tricuspid Valve": "tricuspid valve function and related findings",
    "Pulmonic Valve": "pulmonic valve function and related findings",
    "Pericardium": "pericardial status",
    "Left Atrium": "left atrial size and related findings",
    "Right Atrium": "right atrial size and related findings",
    "Right Ventricle": "right ventricular size and function",
    "Atrial Septum": "atrial septum",
    "Aorta": "aortic size and related findings",
    "Pulmonary Artery": "pulmonary artery pressures and related findings",
    "Resting Segmental Wall Motion Analysis": "regional wall motion",
    "IVC": "inferior vena cava and volume status",
}


def resolve_video_path(video_rel: str) -> str:
    rel = video_rel.replace("mimic-iv-echo/", "", 1)
    return str((ECHOQA_ROOT / rel).resolve())


def extract_ids(video_rel: str, study_field: str) -> tuple[int, str]:
    subject_m = SUBJECT_RE.search(video_rel)
    study_m = STUDY_RE.search(video_rel)
    subject_id = int(subject_m.group(1)) if subject_m else 0
    study_id = study_m.group(1) if study_m else study_field.lstrip("s")
    return subject_id, study_id


def build_options(row: dict[str, Any]) -> dict[str, str]:
    opts = {}
    for letter in "ABCD":
        val = row.get(f"option_{letter}", "") or ""
        if val.strip():
            opts[letter] = val.strip()
    return opts


def classify_question_type(question: str, answer: str, options: dict[str, str]) -> str:
    ans = answer.strip().lower()
    opts = [v.strip().lower() for v in options.values() if v and v.strip()]
    if ans in {"yes", "no"} or set(opts) <= {"yes", "no"}:
        return "yes_no"
    if re.match(r"^\d+(\.\d+)?%?$", ans):
        return "numeric"
    if ans in {"normal", "mild", "moderate", "severe", "mild/moderate", "moderate/severe"}:
        return "severity"
    return "other"


def demographics_str(gender: str | float, age: int | float) -> str:
    g = str(gender).strip().upper() if pd.notna(gender) else "Unknown"
    sex_word = "male" if g == "M" else "female" if g == "F" else "person"
    age_int = int(age) if pd.notna(age) else "unknown age"
    return f"{age_int}-year-old {sex_word}"


def build_physician_objective(structure: str) -> str:
    focus = STRUCTURE_OBJECTIVE.get(structure, f"findings related to {structure.lower()}")
    return (
        f"Evaluate the patient with focused history and echocardiogram. "
        f"Determine {focus} and state your final conclusion."
    )


def check_patient_text_leakage(text: str) -> list[str]:
    hits = []
    for pat in FORBIDDEN_TERM_PATTERNS:
        if re.search(pat, text, re.I):
            hits.append(pat)
    return hits


def build_patient_actor(
    demo: str,
    snapshot: dict[str, Any],
    report: str,
    structure: str,
    index_dx: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pre = snapshot.get("pre_visit", {})
    idx = snapshot.get("index_visit", {})
    pmh = pre.get("pmh_diagnoses", [])
    procs = pre.get("procedures", [])
    meds = pre.get("medications", [])
    index_dx = index_dx or []

    cc, cc_source, symptom_labels = build_chief_complaint(
        structure, report, index_dx, idx, pmh
    )
    chief_label = symptom_labels[0] if symptom_labels else None
    secondary = build_secondary_symptoms(report, chief_label, index_dx)
    index_chronic = chronic_pmh_from_index_dx(index_dx, chief_label)

    pmh_text = format_pmh_for_patient(pmh, index_chronic)
    proc_text = format_procedures_for_patient(procs)
    med_text = format_meds_for_patient(meds)
    vctx = visit_context_phrase(idx)
    history = build_history(cc, secondary, demo, vctx)

    patient_block = {
        "demographics": demo,
        "chief_complaint": cc,
        "history": history,
        "symptoms": {"primary": cc, "secondary": secondary},
        "past_medical_history": pmh_text,
        "procedures_pre_visit": proc_text,
        "medications_pre_visit": med_text,
        "social_history": (
            f"Insurance: {idx.get('insurance', 'unknown')}. "
            f"Marital status: {idx.get('marital_status', 'unknown')}."
        ),
        "review_of_systems": build_review_of_systems(symptom_labels),
        "presentation_source": cc_source,
        "visit_context": vctx,
    }

    leakage_text = " ".join(
        [
            patient_block["chief_complaint"],
            patient_block["history"],
            patient_block["past_medical_history"],
        ]
    )
    patient_block["leakage_check_patterns"] = check_patient_text_leakage(leakage_text)

    return patient_block


def load_labs_for_subjects(subject_ids: set[int]) -> pd.DataFrame | None:
    """Chunk-read labevents for echo subjects (can be slow)."""
    path = MIMIC_HOSP / "labevents.csv.gz"
    if not path.exists():
        return None
    chunks = []
    usecols = ["subject_id", "hadm_id", "charttime", "itemid", "valuenum", "value", "valueuom"]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=2_000_000):
        sub = chunk[chunk["subject_id"].isin(subject_ids)]
        if len(sub):
            chunks.append(sub)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    return pd.concat(chunks, ignore_index=True)


def dx_on_index(
    diagnoses: pd.DataFrame,
    d_icd: pd.DataFrame,
    subject_id: int,
    hadm_id: int,
) -> pd.DataFrame:
    dx = diagnoses[
        (diagnoses["subject_id"] == subject_id) & (diagnoses["hadm_id"] == hadm_id)
    ]
    return dx.merge(d_icd, on=["icd_code", "icd_version"], how="left")


def build_case(
    row: dict[str, Any],
    patient_row: pd.Series | None,
    visit: VisitLink,
    admissions: pd.DataFrame,
    diagnoses: pd.DataFrame,
    d_icd: pd.DataFrame,
    prescriptions: pd.DataFrame,
    omr: pd.DataFrame,
    labevents: pd.DataFrame | None,
    procedures: pd.DataFrame,
    d_icd_procedures: pd.DataFrame,
    discharge_notes: dict[int, pd.Series],
    include_low_linkage: bool,
    yes_no_only: bool,
) -> dict[str, Any]:
    video_rel = row["videos"][0]
    subject_id, study_id = extract_ids(video_rel, row.get("study", ""))
    case_id = f"{subject_id}_{study_id}"
    structure = row.get("structure", "")
    report = row.get("report", "") or ""
    options = build_options(row)
    answer = row.get("answer", "")
    question = row.get("question", "")
    qtype = classify_question_type(question, answer, options)

    if patient_row is not None and len(patient_row):
        demo = demographics_str(patient_row.get("gender"), patient_row.get("anchor_age"))
    else:
        demo = "Adult patient"

    exclusion_reasons: list[str] = []

    allowed_linkage = {"high", "medium"}
    if include_low_linkage:
        allowed_linkage.add("low")

    if visit.linkage_confidence not in allowed_linkage or visit.index_hadm_id is None:
        exclusion_reasons.append(f"visit_linkage:{visit.linkage_method}")

    snapshot: dict[str, Any] = {}
    dx_index = pd.DataFrame()
    validation = validate_echoqa_against_mimic(
        question, answer, qtype, None, structure, yes_no_only=yes_no_only
    )

    if visit.index_hadm_id and visit.index_time_cutoff:
        snapshot = build_mimic_snapshot(
            subject_id,
            visit.index_hadm_id,
            visit.index_time_cutoff,
            admissions,
            diagnoses,
            d_icd,
            prescriptions,
            omr,
            procedures,
            d_icd_procedures,
            labevents,
        )
        dx_index = dx_on_index(diagnoses, d_icd, subject_id, visit.index_hadm_id)
        validation = validate_echoqa_against_mimic(
            question, answer, qtype, dx_index, structure, yes_no_only=yes_no_only
        )

    if not validation.definitive:
        exclusion_reasons.append(f"mimic_validation:{validation.reason}")

    index_dx_list: list[dict[str, Any]] = []
    if not dx_index.empty and "seq_num" in dx_index.columns:
        for _, r in dx_index.sort_values("seq_num").iterrows():
            index_dx_list.append(
                {
                    "seq_num": int(r["seq_num"]),
                    "icd_code": str(r["icd_code"]),
                    "icd_version": int(r["icd_version"]),
                    "title": str(r.get("long_title", "")),
                }
            )

    patient_actor = (
        build_patient_actor(demo, snapshot, report, structure, index_dx_list)
        if snapshot and "error" not in snapshot
        else {
            "demographics": demo,
            "chief_complaint": "Cardiac evaluation",
            "history": f"{demo} presents for cardiac evaluation.",
            "presentation_source": "fallback_minimal",
        }
    )

    mimic_notes: dict[str, Any] | None = None
    if visit.index_hadm_id:
        note_row = discharge_notes.get(int(visit.index_hadm_id))
        index_note = build_index_discharge_note(subject_id, int(visit.index_hadm_id), note_row)
        if index_note:
            mimic_notes = {"index_discharge": index_note}
            patient_actor = enrich_patient_from_note(patient_actor, index_note)

    correct_finding = build_correct_finding(question, answer, options)
    hidden_eval = {
        "messages_id": row.get("messages_id"),
        "question": question,
        "options": options,
        "correct_option": row.get("correct_option"),
        "answer": answer,
        "structure": structure,
        "view": row.get("view"),
        "question_type": qtype,
    }

    included = len(exclusion_reasons) == 0

    return {
        "case_id": case_id,
        "schema_version": SCHEMA_VERSION,
        "subject_id": subject_id,
        "study_id": study_id,
        "included": included,
        "exclusion_reasons": exclusion_reasons,
        "correct_finding": correct_finding,
        "echo_encounter": {
            "messages_id": row.get("messages_id"),
            "video_path": resolve_video_path(video_rel),
            "view": row.get("view"),
            "structure": structure,
            "question_type": qtype,
        },
        "mimic_linkage": {
            "index_hadm_id": visit.index_hadm_id,
            "index_time_cutoff": visit.index_time_cutoff,
            "study_datetime": visit.study_datetime,
            "linkage_method": visit.linkage_method,
            "linkage_confidence": visit.linkage_confidence,
            "n_matching_admissions": visit.n_matching_admissions,
        },
        "mimic_snapshot": snapshot if snapshot else None,
        "physician_objective": build_physician_objective(structure),
        "patient_actor": patient_actor,
        "mimic_notes": mimic_notes,
        "hidden_eval": hidden_eval,
        "mimic_validation": {
            "definitive": validation.definitive,
            "reason": validation.reason,
            "rule_name": validation.rule_name,
            "alignment": validation.alignment,
            "mimic_positive_on_index": validation.mimic_positive,
            "inclusion_tier": validation.inclusion_tier,
            "matched_icds": validation.matched_icds,
        },
        "oracle": {
            "echo_report": report,
            "index_visit_diagnoses": index_dx_list,
            "echoqa_ground_truth": answer,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-low-linkage",
        action="store_true",
        help="Include single-admission heuristic (low confidence) linkage",
    )
    parser.add_argument(
        "--yes-no-only",
        action="store_true",
        help="Include only yes/no questions with strict ICD validation (not used for the paper cohort)",
    )
    parser.add_argument(
        "--with-labs",
        action="store_true",
        help="Load labevents for pre-visit labs (slow)",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {ECHOQA_JSON}")
    rows = json.loads(ECHOQA_JSON.read_text())

    pairs = [extract_ids(r["videos"][0], r.get("study", "")) for r in rows]
    subject_ids = {p[0] for p in pairs}

    print("Linking echo studies to MIMIC admissions...")
    visit_map = link_studies(pairs)
    link_counts = {}
    for v in visit_map.values():
        link_counts[v.linkage_confidence] = link_counts.get(v.linkage_confidence, 0) + 1
    print(f"  Linkage confidence: {link_counts}")

    print("Loading MIMIC tables...")
    patients = pd.read_csv(MIMIC_HOSP / "patients.csv.gz").set_index("subject_id")
    admissions = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "edregtime", "edouttime"],
    )
    diagnoses = pd.read_csv(MIMIC_HOSP / "diagnoses_icd.csv.gz")
    d_icd = pd.read_csv(MIMIC_HOSP / "d_icd_diagnoses.csv.gz")
    prescriptions = pd.read_csv(MIMIC_HOSP / "prescriptions.csv.gz", low_memory=False)
    omr = pd.read_csv(MIMIC_HOSP / "omr.csv.gz")
    procedures = pd.read_csv(MIMIC_HOSP / "procedures_icd.csv.gz")
    d_icd_procedures = pd.read_csv(MIMIC_HOSP / "d_icd_procedures.csv.gz")

    labevents = None
    if args.with_labs:
        print("Loading labevents for echo subjects (may take a few minutes)...")
        labevents = load_labs_for_subjects(subject_ids)

    linked_hadm_ids = {
        v.index_hadm_id
        for v in visit_map.values()
        if v.index_hadm_id is not None
    }
    print(f"Loading discharge notes for {len(linked_hadm_ids)} index admissions...")
    discharge_notes = load_discharge_notes_for_hadm_ids(linked_hadm_ids)
    print(f"  Discharge notes found: {len(discharge_notes)}")

    all_cases: list[dict[str, Any]] = []
    for row in rows:
        subject_id, study_id = extract_ids(row["videos"][0], row.get("study", ""))
        visit = visit_map[(subject_id, study_id)]
        pat = patients.loc[subject_id] if subject_id in patients.index else None
        case = build_case(
            row,
            pat,
            visit,
            admissions,
            diagnoses,
            d_icd,
            prescriptions,
            omr,
            labevents,
            procedures,
            d_icd_procedures,
            discharge_notes,
            args.include_low_linkage,
            args.yes_no_only,
        )
        all_cases.append(case)

    definitive = [c for c in all_cases if c["included"]]
    yes_no_def = [c for c in definitive if c["mimic_validation"].get("inclusion_tier") == "yes_no_icd_validated"]
    severity_def = [c for c in definitive if c["mimic_validation"].get("inclusion_tier") == "severity_icd_mapped"]
    numeric_def = [c for c in definitive if c["mimic_validation"].get("inclusion_tier") == "numeric_icd_mapped"]
    prior_gt0 = sum(
        1
        for c in definitive
        if (c.get("mimic_snapshot") or {}).get("pre_visit", {}).get("n_prior_admissions", 0) > 0
    )

    all_path = OUTPUT_DIR / "echo_case_bundles_all.jsonl"
    def_path = OUTPUT_DIR / "echo_case_bundles_definitive.jsonl"

    with all_path.open("w") as f:
        for c in all_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with def_path.open("w") as f:
        for c in definitive:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    excl_reasons: dict[str, int] = {}
    for c in all_cases:
        if not c["included"]:
            for r in c["exclusion_reasons"]:
                excl_reasons[r] = excl_reasons.get(r, 0) + 1

    summary = {
        "schema_version": SCHEMA_VERSION,
        "n_echoqa_total": len(rows),
        "n_cases_built": len(all_cases),
        "n_definitive_included": len(definitive),
        "n_yes_no_icd_validated": len(yes_no_def),
        "n_severity_icd_mapped": len(severity_def),
        "n_numeric_icd_mapped": len(numeric_def),
        "n_with_prior_admissions": prior_gt0,
        "n_excluded": len(all_cases) - len(definitive),
        "linkage_confidence_counts": link_counts,
        "exclusion_reason_counts": excl_reasons,
        "validation_mode": "yes_no_only" if args.yes_no_only else "yes_no_and_severity",
        "outputs": {
            "all": str(all_path),
            "definitive": str(def_path),
        },
        "notes": [
            "Definitive: visit linked + EchoQA validation (yes/no ICD-aligned, or severity/numeric with ICD mapping).",
            "Severity/numeric: EchoQA grade is ground truth; matched_icds are presence-only (no severity in ICD).",
            "Pre-visit history uses only data before index admittime.",
            "echo-study-list.csv loaded from EchoQA extension bundle when available.",
        ],
    }
    (OUTPUT_DIR / "echo_case_bundles_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 60)
    print("Case bundles v0.2")
    print("=" * 60)
    print(f"Total EchoQA:     {len(rows)}")
    print(f"Definitive:       {len(definitive)}")
    print(f"  yes/no ICD:     {len(yes_no_def)}")
    print(f"  severity:       {len(severity_def)}")
    print(f"  numeric:        {len(numeric_def)}")
    print(f"  w/ prior PMH:   {prior_gt0}")
    print(f"Excluded:         {len(all_cases) - len(definitive)}")
    print(f"Linkage:          {link_counts}")
    print("Top exclusions:")
    for k, v in sorted(excl_reasons.items(), key=lambda x: -x[1])[:10]:
        print(f"  {k}: {v}")
    print(f"\nWrote {def_path}")


if __name__ == "__main__":
    main()
