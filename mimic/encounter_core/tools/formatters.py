"""Format structured backend data as physician-readable tool output."""

from __future__ import annotations

from typing import Any


def format_visit_context(index_visit: dict[str, Any], linkage: dict[str, Any] | None) -> str:
    if not index_visit:
        return "No index visit metadata available."
    lines = [
        f"Admission time: {index_visit.get('admittime', 'unknown')}",
        f"Admission type: {index_visit.get('admission_type', 'unknown')}",
        f"Admission location: {index_visit.get('admission_location', 'unknown')}",
        # Discharge location removed (2026-11-17): it is an outcome of this admission
        # (home / nursing facility / hospice / died), not known at presentation.
        # f"Discharge location: {index_visit.get('discharge_location', 'unknown')}",
    ]
    if index_visit.get("edregtime"):
        lines.append(f"ED registration: {index_visit['edregtime']}")
    if linkage:
        conf = linkage.get("linkage_confidence")
        if conf:
            lines.append(f"Study-to-visit linkage confidence: {conf}")
    return "\n".join(lines)


def format_pmh_diagnoses(pmh: list[dict[str, Any]]) -> str:
    if not pmh:
        return "No prior hospital diagnoses documented before this visit."
    lines = []
    for p in pmh:
        title = p.get("title") or p.get("icd_code", "")
        date_hint = f" (prior admission ending before index visit)" if p.get("from_hadm_id") else ""
        lines.append(f"- {title}{date_hint}")
    return "Prior hospital diagnoses (before index admission):\n" + "\n".join(lines)


def format_procedures(procs: list[dict[str, Any]]) -> str:
    if not procs:
        return "No prior hospital procedures documented before this visit."
    lines = []
    for p in procs:
        title = p.get("title") or p.get("icd_code", "")
        extra = ""
        if p.get("chartdate"):
            extra = f" — {p['chartdate']}"
        lines.append(f"- {title}{extra}")
    return "Prior hospital procedures (before index admission):\n" + "\n".join(lines)


def format_medications(meds: list[dict[str, Any]]) -> str:
    if not meds:
        return "No medications documented before this visit."
    seen: set[str] = set()
    lines = []
    for m in meds:
        drug = m.get("drug", "").strip()
        if not drug or drug in seen:
            continue
        seen.add(drug)
        route = m.get("route", "")
        suffix = f" ({route})" if route else ""
        lines.append(f"- {drug}{suffix}")
    return "Medications documented before index admission:\n" + "\n".join(lines)


def format_vitals(vitals: list[dict[str, Any]]) -> str:
    if not vitals:
        return "No outpatient vitals (OMR) recorded before this visit."
    lines = []
    for v in vitals:
        name = v.get("result_name", "Vital")
        val = v.get("value", "")
        date = v.get("chartdate", "")
        lines.append(f"- {date}: {name} = {val}")
    return "Outpatient vitals before index admission:\n" + "\n".join(lines)
