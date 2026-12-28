"""Synthetic test fixtures: adapter-shaped cases and gold, and a complete submit_report payload.

All values are invented. The layout follows what ADNIDataAdapter.build_case
and build_gold write, so the tools see the same shapes as with real cases.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from adni_agent.schemas import AgentCase, GoldEvaluationData


INDEX_DATE = "2020-06-15"


def _source(column: str, visit: str = "m24", day: str = INDEX_DATE) -> dict[str, Any]:
    return {
        "source_table": "SYNTH_TABLE.csv",
        "source_column": column,
        "source_visit": visit,
        "source_date": day,
    }


def case_payload(rid: str = "9001", **overrides: Any) -> dict[str, Any]:
    """A clean case: nothing in it should trip the audit except by design."""

    payload: dict[str, Any] = {
        "case_id": f"adni_{rid}",
        "source": "adni",
        "patient_visible": {
            "case_id": f"adni_{rid}",
            "age": 74,
            "sex": "Female",
            "education_years": 16,
            "ecog_items": [
                "Remembering a few shopping items without a list: questionable or occasionally worse",
                "Concerned that you have a memory or other thinking problem: yes",
            ],
        },
        "tool_data": {
            "data_availability": {
                "demographics": True,
                "clinical_history": True,
                "cognitive_assessments": True,
                "mri_features": True,
                "csf_biomarkers": True,
                "amyloid_pet": True,
                "tau_pet": False,
                "longitudinal_data": True,
            },
            "demographics": {
                "index_visit_date": INDEX_DATE,
                "index_visit_source_code": "m24",
                "marital_status": "Widowed",
                "provenance": {"marital_status": _source("PTMARRY", "bl", "2018-06-01")},
            },
            "clinical_history": {
                "health_problems": [
                    {
                        "description": "Hypertension",
                        "body_system": "Cardiovascular",
                        "onset_year": 2009,
                        "current_when_recorded": "yes",
                        "recorded_months_before_index": 24,
                    }
                ],
                "family_history": {
                    "mother": {"dementia": "yes", "alzheimers_disease": "unknown"},
                    "father": {"dementia": "no", "alzheimers_disease": "no"},
                    "siblings": {
                        "has_siblings": "yes",
                        "dementia": "no",
                        "alzheimers_disease": "no",
                    },
                },
                "medication_records": [
                    {
                        "name": "Lisinopril",
                        "status_at_index": "active",
                        "status_summary": "Active at the index visit.",
                        "status_basis": "continuing",
                        "start_date": "03/2015",
                        "provenance": {"name": _source("CMMED")},
                    }
                ],
                "visit": "current_visit",
                "index_date": INDEX_DATE,
            },
            "cognitive_assessments": {
                "mmse": 26,
                "moca": 22,
                "cdr_global": 0.5,
                "cdr_sum_of_boxes": 1.5,
                "adas_total": 11.0,
                "adas_total_13": 17.0,
                "faq_total": 3,
                "logical_memory_immediate": 9,
                "logical_memory_delayed": 6,
                "ravlt_immediate": 33,
                "ravlt_delayed_recall": 4,
                "trail_making_a_seconds": 41,
                "trail_making_b_seconds": 102,
                "visit": "current_visit",
                "index_date": INDEX_DATE,
                "days_before_index": {
                    "mmse": 0,
                    "moca": 0,
                    "cdr_global": 0,
                    "cdr_sum_of_boxes": 0,
                    "adas_total": 0,
                    "adas_total_13": 0,
                    "faq_total": 0,
                    "logical_memory_immediate": 0,
                    "logical_memory_delayed": 0,
                    "ravlt_immediate": 0,
                    "ravlt_delayed_recall": 0,
                    "trail_making_a_seconds": 0,
                    "trail_making_b_seconds": 0,
                },
                "index_row_offsets": {"mmse": 0, "cdr": 2, "faq": 0, "neurobat": 5},
                "provenance": {
                    "mmse": _source("MMSCORE"),
                    "cdr_global": _source("CDGLOBAL"),
                    "faq_total": _source("FAQTOTAL"),
                },
            },
            "mri_features": {
                "visit": "current_visit",
                "index_date": INDEX_DATE,
                "acquisition_date": "2020-05-30",
                "hippocampal_volume_mm3": 6800.0,
                "ventricular_volume_mm3": 41000.0,
                "days_before_index": {
                    "hippocampal_volume_mm3": 16,
                    "ventricular_volume_mm3": 16,
                },
                "image_uid": 7654321,
                "provenance": {"hippocampal_volume_mm3": _source("ST29SV", "m24", "2020-05-30")},
            },
            "biomarkers": {
                "csf": {
                    "visit": "current_visit",
                    "index_date": INDEX_DATE,
                    "abeta42": 900.0,
                    "phosphorylated_tau": 21.0,
                    "days_before_index": {"abeta42": 40, "phosphorylated_tau": 40},
                    "batch": "SYNTHBATCH7",
                },
                "amyloid_pet": {
                    "visit": "current_visit",
                    "index_date": INDEX_DATE,
                    "tracer": "FBP",
                    "centiloid": 12.0,
                    "days_before_index": {"centiloid": 60},
                },
                "tau_pet": None,
            },
            "longitudinal_data": {
                "cognitive": [
                    {
                        "visit": "m12",
                        "months_before_index": 12,
                        "days_before_index": 365,
                        "mmse": 27,
                        "cdr_global": 0.5,
                        "cdr_sum_of_boxes": 1.0,
                        "faq_total": 2,
                        "adas_total_13": 15.0,
                        "logical_memory_delayed": 7,
                        "provenance": {"mmse": _source("MMSCORE", "m12", "2019-06-10")},
                    },
                    {
                        "visit": "bl",
                        "months_before_index": 24,
                        "days_before_index": 731,
                        "mmse": 28,
                        "cdr_global": 0.0,
                        "faq_total": 0,
                        "provenance": {},
                    },
                ],
                "mri": [
                    {
                        "visit": "m12",
                        "months_before_index": 12,
                        "days_before_index": 370,
                        "hippocampal_volume_mm3": 6900.0,
                    }
                ],
            },
            "genetics": {
                "apoe_genotype": "3/4",
                "provenance": {"apoe_genotype": {"source_table": "SYNTH_APOE.csv", "source_visit": "sc"}},
            },
        },
    }

    return _merge(payload, overrides)


def gold_payload(rid: str = "9001", state: str = "MCI", **overrides: Any) -> dict[str, Any]:
    payload = {
        "case_id": f"adni_{rid}",
        "gold_cognitive_state": state,
        "gold_progression": {"dx_at_24m": state, "dx_at_36m": "Dementia", "converted_24m": False},
        "index_viscode": "m24",
        "index_date": INDEX_DATE,
        "prev_diagnosis": state,
        "changed_since_prev": False,
        "has_mri_outlier": False,
        "mri_outlier_triggers": None,
        "selected_for": "multimodal",
        "phase": "ADNI2",
        "index_mri_date": "2020-05-29",
        "selected_mri_scan_date": "2020-05-30",
        "education_recorded": True,
        "education_provenance": {"source_table": "PTDEMOG", "source_column": "PTEDUCAT"},
    }
    return _merge(payload, overrides)


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply "a.b.c" style overrides to a deep copy."""

    merged = deepcopy(base)

    for dotted, value in overrides.items():
        target = merged
        *parents, leaf = dotted.split("__")

        for parent in parents:
            target = target[parent]

        target[leaf] = value

    return merged


def make_case(rid: str = "9001", **overrides: Any) -> AgentCase:
    return AgentCase.model_validate(case_payload(rid, **overrides))


def make_gold(rid: str = "9001", state: str = "MCI", **overrides: Any) -> GoldEvaluationData:
    return GoldEvaluationData.model_validate(gold_payload(rid, state, **overrides))


def write_case_and_gold(
    root: Path,
    cases: list[dict[str, Any]],
    golds: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Write payloads to <root>/adni_cases and <root>/adni_gold."""

    cases_dir = root / "adni_cases"
    gold_dir = root / "adni_gold"
    cases_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)

    for payload in cases:
        (cases_dir / f"{payload['case_id']}.json").write_text(json.dumps(payload, indent=2))

    for payload in golds:
        (gold_dir / f"{payload['case_id']}.json").write_text(json.dumps(payload, indent=2))

    return cases_dir, gold_dir


# A complete submit_report payload for tests that need a valid report.


def report_arguments(**overrides: Any) -> dict[str, Any]:
    """Return every required report field, with optional overrides."""

    return {
        "cognitive_state": "Uncertain",
        "progression_24m": "Uncertain",
        "progression_36m": "Uncertain",
        "age": "not available",
        "sex": "not available",
        "data_reviewed": "not available",
        "relevant_history": "not available",
        "cognitive_findings": "not available",
        "mri_findings": "not available",
        "biomarker_findings": "not available",
        "impression": "not available",
        "missing_information": "not available",
        "limitations": "not available",
        **overrides,
    }
