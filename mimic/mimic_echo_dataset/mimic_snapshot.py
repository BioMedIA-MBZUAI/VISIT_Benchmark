"""
Build time-bounded MIMIC snapshots: all clinical data strictly BEFORE index admittime.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _parse_ts(s: str) -> pd.Timestamp:
    return pd.to_datetime(s)


def build_mimic_snapshot(
    subject_id: int,
    index_hadm_id: int,
    index_time_cutoff: str,
    admissions: pd.DataFrame,
    diagnoses: pd.DataFrame,
    d_icd: pd.DataFrame,
    prescriptions: pd.DataFrame,
    omr: pd.DataFrame,
    procedures: pd.DataFrame | None = None,
    d_icd_procedures: pd.DataFrame | None = None,
    labevents: pd.DataFrame | None = None,
    max_prior_dx: int = 15,
    max_prior_meds: int = 20,
    max_prior_procedures: int = 15,
    max_labs: int = 25,
) -> dict[str, Any]:
    """
    index_time_cutoff: ISO admittime of index visit.
    Only data with timestamp < cutoff is included in pre_visit history.
    Index visit metadata (no diagnoses) included separately.
    """
    cutoff = _parse_ts(index_time_cutoff)

    sub_adm = admissions[admissions["subject_id"] == subject_id].copy()
    sub_adm["admittime"] = pd.to_datetime(sub_adm["admittime"])
    sub_adm["dischtime"] = pd.to_datetime(sub_adm["dischtime"])

    index_row = sub_adm[sub_adm["hadm_id"] == index_hadm_id]
    if index_row.empty:
        return {"error": "index_hadm_not_found"}
    index_row = index_row.iloc[0]

    prior_adm = sub_adm[sub_adm["dischtime"] < cutoff].sort_values("dischtime", ascending=False)

    # Prior PMH from earlier admissions (all diagnosis rows)
    prior_hadm_ids = prior_adm["hadm_id"].tolist()
    pmh_rows = diagnoses[
        (diagnoses["subject_id"] == subject_id)
        & (diagnoses["hadm_id"].isin(prior_hadm_ids))
    ].merge(d_icd, on=["icd_code", "icd_version"], how="left")

    pmh_list = []
    seen = set()
    for _, r in pmh_rows.sort_values(["hadm_id", "seq_num"]).iterrows():
        key = (str(r["icd_code"]), int(r["icd_version"]))
        if key in seen:
            continue
        seen.add(key)
        pmh_list.append(
            {
                "icd_code": str(r["icd_code"]),
                "icd_version": int(r["icd_version"]),
                "title": r.get("long_title", ""),
                "from_hadm_id": int(r["hadm_id"]),
            }
        )
        if len(pmh_list) >= max_prior_dx:
            break

    # Prior procedures from earlier admissions (ICD procedure codes)
    proc_list: list[dict[str, Any]] = []
    if procedures is not None and d_icd_procedures is not None and len(prior_hadm_ids):
        proc_rows = procedures[
            (procedures["subject_id"] == subject_id)
            & (procedures["hadm_id"].isin(prior_hadm_ids))
        ].merge(d_icd_procedures, on=["icd_code", "icd_version"], how="left")
        seen_proc: set[tuple[str, int]] = set()
        for _, r in proc_rows.sort_values(["hadm_id", "seq_num"]).iterrows():
            key = (str(r["icd_code"]), int(r["icd_version"]))
            if key in seen_proc:
                continue
            seen_proc.add(key)
            chartdate = r.get("chartdate", "")
            proc_list.append(
                {
                    "icd_code": str(r["icd_code"]),
                    "icd_version": int(r["icd_version"]),
                    "title": str(r.get("long_title", "")),
                    "from_hadm_id": int(r["hadm_id"]),
                    "chartdate": str(chartdate) if pd.notna(chartdate) else "",
                }
            )
            if len(proc_list) >= max_prior_procedures:
                break

    # Prior medications: prescriptions on prior admissions, or index admission with start before cutoff
    rx_sub = prescriptions[prescriptions["subject_id"] == subject_id].copy()
    if "starttime" in rx_sub.columns:
        rx_sub["starttime"] = pd.to_datetime(rx_sub["starttime"], errors="coerce")
        rx_prior = rx_sub[
            (rx_sub["hadm_id"].isin(prior_hadm_ids))
            | (
                (rx_sub["hadm_id"] == index_hadm_id)
                & (rx_sub["starttime"].notna())
                & (rx_sub["starttime"] < cutoff)
            )
        ]
        rx_prior = rx_prior.sort_values("starttime", ascending=False)
    else:
        rx_prior = rx_sub[rx_sub["hadm_id"].isin(prior_hadm_ids)]

    med_list = []
    for _, r in rx_prior.head(max_prior_meds).iterrows():
        med_list.append(
            {
                "drug": str(r.get("drug", "") or r.get("formulary_drug_cd", "")),
                "route": str(r.get("route", "")),
                "hadm_id": int(r["hadm_id"]),
            }
        )

    # OMR vitals before cutoff date
    omr_sub = omr[omr["subject_id"] == subject_id].copy()
    omr_sub["chartdate"] = pd.to_datetime(omr_sub["chartdate"], errors="coerce")
    omr_prior = omr_sub[omr_sub["chartdate"] < cutoff.normalize()].sort_values(
        "chartdate", ascending=False
    )
    vitals = []
    for _, r in omr_prior.head(10).iterrows():
        vitals.append(
            {
                "chartdate": str(r["chartdate"].date()) if pd.notna(r["chartdate"]) else "",
                "result_name": str(r.get("result_name", "")),
                "value": str(r.get("result_value", "")),
            }
        )

    labs_list = []
    if labevents is not None and len(labevents):
        le = labevents[
            (labevents["subject_id"] == subject_id) & (labevents["hadm_id"].isin(prior_hadm_ids + [index_hadm_id]))
        ].copy()
        if "charttime" in le.columns:
            le["charttime"] = pd.to_datetime(le["charttime"], errors="coerce")
            le = le[le["charttime"] < cutoff].sort_values("charttime", ascending=False)
            for _, r in le.head(max_labs).iterrows():
                labs_list.append(
                    {
                        "charttime": r["charttime"].isoformat() if pd.notna(r["charttime"]) else "",
                        "label": str(r.get("label", r.get("itemid", ""))),
                        "value": str(r.get("valuenum", r.get("value", ""))),
                        "unit": str(r.get("valueuom", "")),
                    }
                )

    return {
        "subject_id": subject_id,
        "index_hadm_id": index_hadm_id,
        "index_time_cutoff": index_time_cutoff,
        "index_visit": {
            "admittime": index_row["admittime"].isoformat(),
            "dischtime": index_row["dischtime"].isoformat(),
            "admission_type": str(index_row.get("admission_type", "")),
            "admission_location": str(index_row.get("admission_location", "")),
            "discharge_location": str(index_row.get("discharge_location", "")),
            "insurance": str(index_row.get("insurance", "")),
            "language": str(index_row.get("language", "")),
            "marital_status": str(index_row.get("marital_status", "")),
            "race": str(index_row.get("race", "")),
            "edregtime": (
                index_row["edregtime"].isoformat()
                if pd.notna(index_row.get("edregtime"))
                else None
            ),
        },
        "pre_visit": {
            "n_prior_admissions": int(len(prior_adm)),
            "prior_admissions": [
                {
                    "hadm_id": int(r["hadm_id"]),
                    "admittime": r["admittime"].isoformat(),
                    "dischtime": r["dischtime"].isoformat(),
                }
                for _, r in prior_adm.head(5).iterrows()
            ],
            "pmh_diagnoses": pmh_list,
            "procedures": proc_list,
            "medications": med_list,
            "vitals_omr": vitals,
            "labs": labs_list,
        },
    }


def format_procedures_for_patient(procs: list[dict[str, Any]], max_items: int = 8) -> str:
    if not procs:
        return "No prior hospital procedures recorded before this visit."
    titles = [p["title"] for p in procs[:max_items] if p.get("title")]
    if not titles:
        return "Prior hospital procedures documented; specific names not listed."
    return "Procedures I have had before this visit include: " + "; ".join(titles) + "."
