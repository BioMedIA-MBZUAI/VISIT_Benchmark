"""
Add current-visit laboratory results to every case bundle (for the request_labs tool).

Window: from arrival (the earlier of ED registration and admission time) to the
imaging study's time, capped at 24 hours after arrival. Labs drawn after the study,
or later in the stay, reflect treatment and the eventual diagnosis, so they are left
out. Within the window, the earliest value of each test is kept.

    python -m encounter_core.build_current_labs            # dry run: counts only
    python -m encounter_core.build_current_labs --write    # write current_labs into the pack bundles

Each bundle file in $ENCOUNTER_DATASET_ROOT/cases/<modality>/ is backed up once as
<file>.pre_labs_bak before it is rewritten. Writes the field:

    current_labs = {"window": {...}, "results": {<order item>: [{test, value, unit, ...}]}}
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import os

import pandas as pd

from encounter_core.media_paths import DATASET_PACK

# PHYSIONET_ROOT: the PhysioNet download root (the folder holding mimiciv/3.1/...).
PHYSIONET = Path(os.environ.get("PHYSIONET_ROOT", "physionet.org/files")).expanduser()
LABEVENTS = PHYSIONET / "mimiciv" / "3.1" / "hosp" / "labevents.csv.gz"
PACK = DATASET_PACK / "cases"
WINDOW_HOURS = 24

BUNDLE_FILES = {
    "echo": ["initial_subset.jsonl", "additions.jsonl"],
    "cxr": ["cxr_case_bundles_initial_subset.jsonl", "cxr_case_bundles_additions.jsonl"],
    "ecg": ["ecg_case_bundles_initial_subset.jsonl", "ecg_case_bundles_additions.jsonl"],
}

# Orderable item -> list of (test name, MIMIC itemids). Grouped as tests are ordered
# clinically (CBC, BMP, blood gas). Keep in step with LAB_ORDER_ITEMS in mimic_tools.py.
PANEL: dict[str, list[tuple[str, list[int]]]] = {
    "troponin": [("Troponin T", [51003]), ("Troponin I", [51002, 52642])],
    "ck_mb": [("CK-MB", [50911])],
    "nt_probnp": [("NT-proBNP", [50963])],
    "cbc": [("WBC", [51301, 51300, 51755, 51756]), ("Hemoglobin", [51222, 51640, 50811]),
            ("Platelets", [51265, 53189])],
    "bmp": [("Sodium", [50983, 52623]), ("Potassium", [50971, 52610]),
            ("Creatinine", [50912, 52546]), ("BUN", [51006, 52647]),
            ("Glucose", [50931, 52569, 50809])],
    "magnesium": [("Magnesium", [50960])],
    "d_dimer": [("D-dimer", [50915, 51196, 52551])],
    "lactate": [("Lactate", [50813, 52442, 53154])],
    "blood_gas": [("pH", [50820]), ("pCO2", [50818]), ("pO2", [50821])],
    "crp": [("C-reactive protein", [50889])],
    "inr": [("INR", [51237, 51675])],
    "tsh": [("TSH", [50993])],
}
ALL_ITEMIDS = sorted({i for tests in PANEL.values() for _, ids in tests for i in ids})


def load_bundles() -> dict[Path, list[dict]]:
    out = {}
    for mod, names in BUNDLE_FILES.items():
        for name in names:
            path = PACK / mod / name
            if path.is_file():
                out[path] = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return out


def extract_labs(subjects: set[int]) -> pd.DataFrame:
    cols = ["subject_id", "itemid", "charttime", "value", "valuenum", "valueuom",
            "ref_range_lower", "ref_range_upper", "flag"]
    parts = []
    for chunk in pd.read_csv(LABEVENTS, usecols=cols, chunksize=2_000_000, low_memory=False):
        parts.append(chunk[chunk.subject_id.isin(subjects) & chunk.itemid.isin(ALL_ITEMIDS)])
    df = pd.concat(parts, ignore_index=True)
    df["charttime"] = pd.to_datetime(df["charttime"])
    return df


def window(bundle: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    iv = (bundle.get("mimic_snapshot") or {}).get("index_visit") or {}
    starts = [pd.Timestamp(t) for t in (iv.get("edregtime"), iv.get("admittime")) if t]
    arrival = min(starts)
    study = pd.Timestamp(bundle["mimic_linkage"]["study_datetime"])
    return arrival, min(study, arrival + pd.Timedelta(hours=WINDOW_HOURS))


def _num(x):
    try:
        return None if pd.isna(x) else float(x)
    except (TypeError, ValueError):
        return None


def current_labs(bundle: dict, labs: pd.DataFrame) -> dict:
    arrival, end = window(bundle)
    x = labs[(labs.subject_id == int(bundle["subject_id"])) & (labs.charttime >= arrival)
             & (labs.charttime <= end)].sort_values("charttime")
    results: dict[str, list[dict]] = {}
    for item, tests in PANEL.items():
        found = []
        for test, ids in tests:
            rows = x[x.itemid.isin(ids) & (x.value.notna() | x.valuenum.notna())]
            if rows.empty:
                continue
            r = rows.iloc[0]
            found.append({
                "test": test,
                "value": _num(r.valuenum) if _num(r.valuenum) is not None else str(r.value),
                "unit": "" if pd.isna(r.valueuom) else str(r.valueuom),
                "ref_low": _num(r.ref_range_lower),
                "ref_high": _num(r.ref_range_upper),
                "abnormal": str(r.flag).lower() == "abnormal",
                "hours_after_arrival": round((r.charttime - arrival).total_seconds() / 3600, 1),
            })
        if found:
            results[item] = found
    return {
        "window": {
            "from": "arrival (earlier of ED registration and admission)",
            "to": f"imaging study time, capped at {WINDOW_HOURS} h after arrival",
            "hours": round((end - arrival).total_seconds() / 3600, 1),
        },
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    files = load_bundles()
    subjects = {int(b["subject_id"]) for bs in files.values() for b in bs}
    print(f"Extracting panel labs for {len(subjects)} patients from {LABEVENTS.name} …")
    labs = extract_labs(subjects)
    for path, bundles in files.items():
        n_any = 0
        for b in bundles:
            b["current_labs"] = current_labs(b, labs)
            n_any += bool(b["current_labs"]["results"])
        print(f"{path.parent.name}/{path.name}: {len(bundles)} cases, {n_any} with any lab in the window")
        if args.write:
            backup = path.with_name(path.name + ".pre_labs_bak")
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text("".join(json.dumps(b) + "\n" for b in bundles))
    print("Written." if args.write else "Dry run. Add --write to update the bundles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
