"""MIMIC snapshot tools (time-bounded pre-visit data)."""

from __future__ import annotations

from typing import Any

from encounter_core.tools.context import ToolContext
from encounter_core.tools.formatters import (
    format_medications,
    format_pmh_diagnoses,
    format_procedures,
    format_visit_context,
    format_vitals,
)


def get_visit_context(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    snapshot = ctx.backend.get("mimic_snapshot") or {}
    linkage = ctx.backend.get("mimic_linkage") or {}
    index_visit = snapshot.get("index_visit") or {}
    text = format_visit_context(index_visit, linkage)
    return {
        "content": text,
        "index_hadm_id": snapshot.get("index_hadm_id"),
        "index_time_cutoff": snapshot.get("index_time_cutoff"),
        "n_prior_admissions": (snapshot.get("pre_visit") or {}).get("n_prior_admissions", 0),
    }


def access_history(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    pre = (ctx.backend.get("mimic_snapshot") or {}).get("pre_visit") or {}
    pmh = pre.get("pmh_diagnoses") or []
    return {
        "content": format_pmh_diagnoses(pmh),
        "n_diagnoses": len(pmh),
    }


def get_procedures(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    pre = (ctx.backend.get("mimic_snapshot") or {}).get("pre_visit") or {}
    procs = pre.get("procedures") or []
    return {
        "content": format_procedures(procs),
        "n_procedures": len(procs),
    }


def get_medications(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    pre = (ctx.backend.get("mimic_snapshot") or {}).get("pre_visit") or {}
    meds = pre.get("medications") or []
    return {
        "content": format_medications(meds),
        "n_medications": len(meds),
    }


def get_vitals(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    pre = (ctx.backend.get("mimic_snapshot") or {}).get("pre_visit") or {}
    vitals = pre.get("vitals_omr") or []
    return {
        "content": format_vitals(vitals),
        "n_readings": len(vitals),
    }


# Orderable lab items for request_labs (same keys as PANEL in encounter_core/build_current_labs.py).
LAB_ORDER_ITEMS: dict[str, str] = {
    "troponin": "Troponin (T or I)",
    "ck_mb": "CK-MB",
    "nt_probnp": "NT-proBNP",
    "cbc": "Complete blood count: WBC, hemoglobin, platelets",
    "bmp": "Basic metabolic panel: sodium, potassium, creatinine, BUN, glucose",
    "magnesium": "Magnesium",
    "d_dimer": "D-dimer",
    "lactate": "Lactate",
    "blood_gas": "Blood gas: pH, pCO2, pO2",
    "crp": "C-reactive protein",
    "inr": "INR",
    "tsh": "TSH",
}


def _fmt_lab(r: dict[str, Any]) -> str:
    value = r.get("value")
    if isinstance(value, float):
        value = f"{value:g}"
    unit = f" {r['unit']}" if r.get("unit") else ""
    lo, hi = r.get("ref_low"), r.get("ref_high")
    ref = ""
    if lo is not None or hi is not None:
        ref = f" (ref {'' if lo is None else f'{lo:g}'}–{'' if hi is None else f'{hi:g}'})"
    flag = " ABNORMAL" if r.get("abnormal") else ""
    when = r.get("hours_after_arrival")
    when_s = f", {when:g} h after arrival" if when is not None else ""
    return f"- {r['test']}: {value}{unit}{ref}{flag}{when_s}"


def request_labs(ctx: ToolContext, tests: list[str] | None = None, **_kwargs: Any) -> dict[str, Any]:
    """Laboratory results from this visit, drawn before the imaging study (first 24 h)."""
    tests = [str(t).strip().lower() for t in (tests or []) if str(t).strip()]
    unknown = [t for t in tests if t not in LAB_ORDER_ITEMS]
    valid = [t for t in tests if t in LAB_ORDER_ITEMS]
    menu = ", ".join(LAB_ORDER_ITEMS)
    if not valid:
        return {
            "content": f"No valid tests requested. Available: {menu}.",
            "status": "error",
            "requested": tests,
        }
    results = ((ctx.backend.get("current_labs") or {}).get("results")) or {}
    lines = ["Laboratory results from this visit (drawn before the imaging study):"]
    for t in valid:
        rows = results.get(t) or []
        if rows:
            lines += [_fmt_lab(r) for r in rows]
        else:
            lines.append(f"- {LAB_ORDER_ITEMS[t]}: not resulted at this point of the visit")
    if unknown:
        lines.append(f"Not on the lab menu: {', '.join(unknown)}. Available: {menu}.")
    return {
        "content": "\n".join(lines),
        "requested": valid,
        "n_resulted": sum(bool(results.get(t)) for t in valid),
    }
