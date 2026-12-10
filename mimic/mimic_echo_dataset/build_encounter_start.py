"""
Step 2 (Option 2): Build minimal encounter-start JSONL from backend case bundles.

Physician t=0 sees only encounter_start.
Patient agent uses patient_private (never sent to physician prompt).
Full backend (mimic_snapshot, hidden_eval, oracle) stays in source JSONL.

Reads and writes $ENCOUNTER_DATASET_ROOT/work/echo/ (see data_paths.py).
The CXR and ECG builders import build_encounter_record / build_patient_private from here.

Usage:
  python build_encounter_start.py      # echo_case_bundles_definitive.jsonl -> encounter_start_definitive.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from data_paths import work_dir
from patient_presentation import opening_statement_from_complaint

CASES_DIR = work_dir("echo")

ENCOUNTER_SCHEMA_VERSION = "1.0"
BACKEND_SCHEMA_VERSION = "0.2"
DEFAULT_BACKEND = CASES_DIR / "echo_case_bundles_definitive.jsonl"
DEFAULT_OUTPUT = CASES_DIR / "encounter_start_definitive.jsonl"


def _patient_voice_pmh(pmh_text: str) -> str:
    if not pmh_text or "not included" in pmh_text.lower():
        return pmh_text
    if pmh_text.startswith("My doctors have told me"):
        return pmh_text
    if "no prior hospitalizations" in pmh_text.lower():
        return "I haven't been hospitalized before, as far as I know."
    return pmh_text.replace("Prior medical history includes:", "My doctors told me I have:")


def _patient_voice_meds(med_text: str) -> str:
    if not med_text:
        return "I'm not on any regular medications that I remember."
    if med_text.startswith("I take:"):
        return med_text
    return med_text.replace("Medications before this visit include:", "I take:")


def _patient_facing_history(history: str, visit_context: str | None) -> str:
    """First-person HPI for patient agent."""
    if not history:
        return "I've been having the symptoms I came in for."
    h = history
    for phrase in [
        "They do not know the results yet.",
        "Their doctor ordered a heart ultrasound (echocardiogram).",
    ]:
        h = h.replace(phrase, "")
    h = re.sub(r"\s+", " ", h).strip()
    if visit_context:
        h = h.replace("presents for hospital evaluation", f"came in for {visit_context}")
        h = h.replace("presents for cardiac evaluation", f"came in for {visit_context}")
    return h if len(h) > 20 else "I've been having the symptoms I came in for."


def _patient_voice_procedures(proc_text: str) -> str:
    if not proc_text:
        return "I don't remember any hospital procedures before this visit."
    if proc_text.startswith("Procedures I have had"):
        return proc_text
    return proc_text.replace(
        "No prior hospital procedures recorded before this visit.",
        "I don't remember any hospital procedures before this visit.",
    )


def build_patient_private(case: dict[str, Any]) -> dict[str, Any]:
    """Knowledge the patient may reveal when asked; not shown to physician at t=0."""
    pa = case.get("patient_actor") or {}
    symptoms = pa.get("symptoms") or {}
    snapshot = case.get("mimic_snapshot") or {}
    idx = snapshot.get("index_visit") or {}

    pmh = _patient_voice_pmh(pa.get("past_medical_history", ""))
    meds = _patient_voice_meds(pa.get("medications_pre_visit", ""))
    procs = _patient_voice_procedures(pa.get("procedures_pre_visit", ""))
    note_proc = pa.get("procedures_from_note", "")

    return {
        "symptoms": {
            "primary": symptoms.get("primary") or pa.get("chief_complaint", ""),
            "secondary": symptoms.get("secondary") or [],
        },
        "history_narrative": _patient_facing_history(
            pa.get("history", ""), pa.get("visit_context")
        ),
        "past_medical_history": pmh,
        "procedures": procs,
        "procedures_from_admission_note": note_proc or None,
        "medications": meds,
        "social_history": pa.get("social_history") or "Not discussed in detail before the visit.",
        "review_of_systems": pa.get("review_of_systems")
        or "Patient will answer symptom questions as recalled.",
        "visit_context": pa.get("visit_context"),
        "does_not_know": [
            "Echocardiogram results",
            "Detailed lab numbers unless told before visit",
            "Final diagnosis from this admission",
        ],
        "presentation_source": pa.get("presentation_source"),
        "admission_type": idx.get("admission_type"),
        "admission_location": idx.get("admission_location"),
    }


def build_encounter_record(case: dict[str, Any], backend_filename: str) -> dict[str, Any]:
    pa = case.get("patient_actor") or {}
    demo = pa.get("demographics", "Adult patient")
    cc = pa.get("chief_complaint", "General medical concern")

    return {
        "case_id": case["case_id"],
        "schema_version": ENCOUNTER_SCHEMA_VERSION,
        "backend_ref": {
            "file": backend_filename,
            "schema_version": case.get("schema_version", BACKEND_SCHEMA_VERSION),
            "subject_id": case.get("subject_id"),
            "study_id": case.get("study_id"),
        },
        "encounter_start": {
            "demographics": demo,
            "chief_complaint": cc,
            "opening_statement": opening_statement_from_complaint(cc),
            "physician_objective": case.get("physician_objective", ""),
        },
        "patient_private": build_patient_private(case),
        "runtime_notes": {
            "physician_visible_fields": [
                "demographics",
                "chief_complaint",
                "opening_statement",
            ],
            "backend_fields_via_tools_only": [
                "mimic_snapshot",
                "echo_encounter.video_path",
                "hidden_eval",
                "correct_finding",
                "oracle",
            ],
        },
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Option 2 encounter-start JSONL")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_BACKEND,
        help="Backend case bundles JSONL (v0.2)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: encounter_start_<stem>.jsonl)",
    )
    parser.add_argument(
        "--included-only",
        action="store_true",
        help="When reading echo_case_bundles_all.jsonl, keep only included=true",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")

    output_path = args.output or (CASES_DIR / f"encounter_start_{input_path.stem.replace('echo_case_bundles_', '')}.jsonl")
    output_path = output_path.resolve()

    backend_name = input_path.name
    cases = load_jsonl(input_path)

    if args.included_only:
        cases = [c for c in cases if c.get("included") is True]

    encounters = [build_encounter_record(c, backend_name) for c in cases]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for e in encounters:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    from collections import Counter

    cc_counts = Counter(e["encounter_start"]["chief_complaint"] for e in encounters)
    src_counts = Counter(
        (c.get("patient_actor") or {}).get("presentation_source") for c in cases
    )

    summary = {
        "encounter_schema_version": ENCOUNTER_SCHEMA_VERSION,
        "backend_file": str(input_path),
        "backend_schema_version": BACKEND_SCHEMA_VERSION,
        "n_encounters": len(encounters),
        "output": str(output_path),
        "chief_complaint_unique": len(cc_counts),
        "chief_complaint_top": cc_counts.most_common(8),
        "presentation_source_counts": dict(src_counts),
        "design": "Option 2 — minimal physician t=0; backend via tools (step 3+)",
    }
    if output_path.stem.endswith("_definitive"):
        summary_path = CASES_DIR / "encounter_start_summary.json"
    else:
        summary_path = CASES_DIR / f"{output_path.stem}_summary.json"

    summary_path.write_text(json.dumps(summary, indent=2))

    print("=" * 60)
    print("Encounter start (Option 2) built")
    print("=" * 60)
    print(f"Backend input:  {input_path} ({len(cases)} cases)")
    print(f"Output:         {output_path}")
    print(f"Summary:        {summary_path}")
    print(f"Unique CCs:     {len(cc_counts)}")
    if encounters:
        sample = encounters[0]
        print("\nSample encounter_start:")
        print(json.dumps(sample["encounter_start"], indent=2))
        print("\nSample patient_private (symptoms + PMH):")
        pp = sample["patient_private"]
        print(json.dumps(
            {
                "symptoms": pp["symptoms"],
                "past_medical_history": pp["past_medical_history"][:200],
                "presentation_source": pp["presentation_source"],
            },
            indent=2,
        ))


if __name__ == "__main__":
    main()
