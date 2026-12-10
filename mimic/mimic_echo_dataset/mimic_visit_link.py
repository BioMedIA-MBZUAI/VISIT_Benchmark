"""
Link EchoQA study_id to MIMIC-IV index hospital admission (hadm_id).

Preferred: MIMIC-IV-ECHO echo-study-list.csv (study_datetime within admittime–dischtime).
Fallback: subject has exactly one hospital admission (low confidence).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data_paths import ECHOQA_EXT_ROOT, MIMIC_ECHO_ROOT, MIMIC_HOSP


@dataclass
class VisitLink:
    subject_id: int
    study_id: str
    index_hadm_id: int | None
    index_time_cutoff: str | None  # ISO admittime — data must be strictly before this
    study_datetime: str | None
    linkage_method: str
    linkage_confidence: str  # high | medium | low | unavailable
    n_matching_admissions: int = 0


def _load_admissions(subject_ids: set[int]) -> pd.DataFrame:
    adm = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "edregtime", "edouttime"],
    )
    adm = adm[adm["subject_id"].isin(subject_ids)].copy()
    return adm


def _load_study_datetimes() -> pd.DataFrame | None:
    """Load study_id → study_datetime from echo metadata if present."""
    candidates = [
        ECHOQA_EXT_ROOT / "echo-study-list.csv",
        ECHOQA_EXT_ROOT / "echo-study-list.csv.gz",
        MIMIC_ECHO_ROOT / "echo-study-list.csv",
        MIMIC_ECHO_ROOT / "echo-study-list.csv.gz",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            # normalize column names
            cols = {c.lower(): c for c in df.columns}
            sid = cols.get("study_id", "study_id")
            dt = cols.get("study_datetime", "study_datetime")
            sub = cols.get("subject_id", "subject_id")
            out = df[[sub, sid, dt]].rename(
                columns={sub: "subject_id", sid: "study_id", dt: "study_datetime"}
            )
            out["study_datetime"] = pd.to_datetime(out["study_datetime"], errors="coerce")
            out["study_id"] = out["study_id"].astype(str)
            return out.dropna(subset=["study_datetime"])

    # Fallback: aggregate acquisition times from record list
    for root in (ECHOQA_EXT_ROOT, MIMIC_ECHO_ROOT):
        for name in ("echo-record-list.csv", "echo-record-list.csv.gz"):
            path = root / name
            if not path.exists():
                continue
            df = pd.read_csv(path)
            colmap = {c.lower(): c for c in df.columns}
            sub = colmap.get("subject_id", "subject_id")
            sid = colmap.get("study_id", "study_id")
            acq = colmap.get("acquisition_datetime", "acquisition_datetime")
            df[acq] = pd.to_datetime(df[acq], errors="coerce")
            agg = (
                df.groupby([sub, sid], as_index=False)[acq]
                .min()
                .rename(
                    columns={
                        sub: "subject_id",
                        sid: "study_id",
                        acq: "study_datetime",
                    }
                )
            )
            agg["study_id"] = agg["study_id"].astype(str)
            return agg.dropna(subset=["study_datetime"])
    return None


def link_studies(
    pairs: list[tuple[int, str]],
) -> dict[tuple[int, str], VisitLink]:
    """
    pairs: list of (subject_id, study_id) from EchoQA.
    Returns mapping to VisitLink.
    """
    subject_ids = {s for s, _ in pairs}
    admissions = _load_admissions(subject_ids)
    study_times = _load_study_datetimes()

    # Pre-index admissions per subject
    adm_by_sub: dict[int, pd.DataFrame] = {
        int(s): g for s, g in admissions.groupby("subject_id")
    }

    study_time_map: dict[tuple[int, str], pd.Timestamp] = {}
    if study_times is not None:
        for _, row in study_times.iterrows():
            study_time_map[(int(row["subject_id"]), str(row["study_id"]))] = row[
                "study_datetime"
            ]

    results: dict[tuple[int, str], VisitLink] = {}

    for subject_id, study_id in pairs:
        key = (subject_id, study_id)
        sub_adm = adm_by_sub.get(subject_id)

        if sub_adm is None or sub_adm.empty:
            results[key] = VisitLink(
                subject_id=subject_id,
                study_id=study_id,
                index_hadm_id=None,
                index_time_cutoff=None,
                study_datetime=None,
                linkage_method="no_admissions",
                linkage_confidence="unavailable",
            )
            continue

        study_dt = study_time_map.get(key)

        if study_dt is not None:
            # Admission where echo occurred: study_datetime in [admittime, dischtime]
            mask = (sub_adm["admittime"] <= study_dt) & (sub_adm["dischtime"] >= study_dt)
            matches = sub_adm.loc[mask]
            if len(matches) == 1:
                row = matches.iloc[0]
                results[key] = VisitLink(
                    subject_id=subject_id,
                    study_id=study_id,
                    index_hadm_id=int(row["hadm_id"]),
                    index_time_cutoff=row["admittime"].isoformat(),
                    study_datetime=study_dt.isoformat(),
                    linkage_method="echo_study_datetime",
                    linkage_confidence="high",
                    n_matching_admissions=1,
                )
                continue
            if len(matches) > 1:
                # pick earliest matching admission
                row = matches.sort_values("admittime").iloc[0]
                results[key] = VisitLink(
                    subject_id=subject_id,
                    study_id=study_id,
                    index_hadm_id=int(row["hadm_id"]),
                    index_time_cutoff=row["admittime"].isoformat(),
                    study_datetime=study_dt.isoformat(),
                    linkage_method="echo_study_datetime_multi",
                    linkage_confidence="medium",
                    n_matching_admissions=len(matches),
                )
                continue

        # No study datetime or no overlapping admission
        if len(sub_adm) == 1:
            row = sub_adm.iloc[0]
            results[key] = VisitLink(
                subject_id=subject_id,
                study_id=study_id,
                index_hadm_id=int(row["hadm_id"]),
                index_time_cutoff=row["admittime"].isoformat(),
                study_datetime=study_dt.isoformat() if study_dt is not None else None,
                linkage_method="single_admission_heuristic",
                linkage_confidence="low",
                n_matching_admissions=1,
            )
        else:
            results[key] = VisitLink(
                subject_id=subject_id,
                study_id=study_id,
                index_hadm_id=None,
                index_time_cutoff=None,
                study_datetime=study_dt.isoformat() if study_dt is not None else None,
                linkage_method="unlinkable",
                linkage_confidence="unavailable",
                n_matching_admissions=0,
            )

    return results
