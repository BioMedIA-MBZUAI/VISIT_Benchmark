"""Build the ECG physician/patient case bundles (local WFDB .hea + .dat required).

Reads $ENCOUNTER_DATASET_ROOT/work/ecg/admissions_first_ecg_primary_cardiac_icd.csv
(written by build_ecg_cohort_table.py), keeps studies whose waveform files exist under
MIMIC-IV-ECG, then stratified-samples 30 patients (seed 42) and writes bundles +
encounter_start + manifest to $ENCOUNTER_DATASET_ROOT/cases/ecg/:

    python mimic_ecg_dataset/build_ecg_subset.py                        # initial subset (30)

Cohort expansion: `--additions` picks extra patients on top of the initial subset (which
stays as it is) up to TARGET_TOTAL (100), with the group quotas scaled up, and writes
*_additions files. Each new case must also pass the read_ecg readout (NeuroKit2 +
ECGFounder; needs encounter_core and a GPU) without error.

    python mimic_ecg_dataset/build_ecg_subset.py --additions            # dry run
    python mimic_ecg_dataset/build_ecg_subset.py --additions --write
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

MIMIC_DIR = Path(__file__).resolve().parent.parent   # holds encounter_core and mimic_echo_dataset
sys.path.insert(0, str(MIMIC_DIR / "mimic_echo_dataset"))

from data_paths import MIMIC_ECG_ROOT as ECG_ROOT, MIMIC_HOSP, cases_dir, work_dir  # noqa: E402

PACK = cases_dir("ecg")   # dataset pack the runner reads
TARGET_TOTAL = 100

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

SOURCE_CSV = work_dir("ecg") / "admissions_first_ecg_primary_cardiac_icd.csv"

GROUP_QUOTAS = {
    "myocardial_infarction": 5,
    "ischemic_heart_disease": 4,
    "heart_failure": 4,
    "atrial_fibrillation_flutter": 4,
    "conduction_arrhythmia": 3,
    "valvular_disease": 3,
    "hypertension": 2,
    "pericardial_disease": 1,
    "cardiomyopathy": 1,
    "pulmonary_embolism": 1,
    "cerebrovascular": 1,
    "other_circulatory": 1,
}

GROUP_OBJECTIVE = {
    "myocardial_infarction": "Evaluate for acute coronary syndrome / myocardial infarction using history and ECG.",
    "ischemic_heart_disease": "Evaluate ischemic heart disease using history and ECG.",
    "heart_failure": "Evaluate heart failure presentation using history and ECG.",
    "atrial_fibrillation_flutter": "Evaluate atrial fibrillation / flutter using history and ECG.",
    "conduction_arrhythmia": "Evaluate conduction disease / arrhythmia using history and ECG.",
    "valvular_disease": "Evaluate valvular heart disease using history and ECG.",
    "hypertension": "Evaluate hypertensive urgency / related presentation using history and ECG.",
    "pericardial_disease": "Evaluate pericardial disease using history and ECG.",
    "cardiomyopathy": "Evaluate cardiomyopathy presentation using history and ECG.",
    "pulmonary_embolism": "Evaluate possible pulmonary embolism using history and ECG.",
    "cerebrovascular": "Evaluate this cerebrovascular presentation using history and ECG.",
    "other_circulatory": "Evaluate this circulatory presentation using history and ECG.",
}


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", str(t or "")).strip()


def truncate(t: str, n: int = 1000) -> str:
    t = clean_text(t)
    if len(t) <= n:
        return t
    return t[: n - 3].rstrip() + "..."


def infer_presenting_label(cc: str) -> str | None:
    c = (cc or "").lower()
    if "chest pain" in c:
        return "chest pain"
    if "shortness" in c or "dyspnea" in c or "sob" in c:
        return "dyspnea"
    if "palpit" in c:
        return "palpitations"
    if "syncope" in c or "faint" in c:
        return "syncope"
    return None


def resolve_waveform_stem(relpath: str) -> Path | None:
    rel = str(relpath or "").strip()
    if not rel:
        return None
    stem = ECG_ROOT / rel
    if Path(f"{stem}.hea").exists() and Path(f"{stem}.dat").exists():
        return stem
    return None


def stratified_pick(pool: pd.DataFrame, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_g: dict[str, list] = defaultdict(list)
    for rec in pool.to_dict(orient="records"):
        by_g[str(rec["primary_cardiac_group"])].append(rec)
    for g in by_g:
        rng.shuffle(by_g[g])

    selected: list[dict] = []
    used: set[int] = set()

    for g, quota in GROUP_QUOTAS.items():
        taken = 0
        for rec in by_g.get(g, []):
            if taken >= quota or len(selected) >= n:
                break
            sid = int(rec["subject_id"])
            if sid in used:
                continue
            selected.append(rec)
            used.add(sid)
            taken += 1

    leftovers: list[dict] = []
    for g in GROUP_QUOTAS:
        for rec in by_g.get(g, []):
            leftovers.append(rec)
    for g, recs in by_g.items():
        if g not in GROUP_QUOTAS:
            leftovers.extend(recs)
    rng.shuffle(leftovers)
    for rec in leftovers:
        if len(selected) >= n:
            break
        sid = int(rec["subject_id"])
        if sid in used:
            continue
        selected.append(rec)
        used.add(sid)

    return selected[:n]


def load_pool() -> pd.DataFrame:
    print("Loading", SOURCE_CSV)
    df = pd.read_csv(SOURCE_CSV)
    df["path"] = df["path"].astype(str)
    df["chief_complaint"] = df["chief_complaint"].fillna("").astype(str)
    df["machine_report"] = df["machine_report"].fillna("").astype(str)
    df["ek_note_id"] = df["ek_note_id"].fillna("").astype(str)

    print("Resolving local waveforms…")
    stems = []
    for rel in df["path"]:
        stems.append(resolve_waveform_stem(rel))
    df["waveform_stem"] = stems
    df["waveform_ok"] = df["waveform_stem"].notna()

    pool = df[
        df["waveform_ok"]
        & (df["chief_complaint"].str.len() > 2)
        & (df["machine_report"].str.len() > 5)
        & (df["ek_note_id"].str.len() > 2)
        & df["primary_cardiac_group"].notna()
    ].copy()
    # one row per patient already in admissions_first_* but enforce uniqueness
    pool = pool.sort_values(["subject_id", "ecg_time"]).drop_duplicates("subject_id", keep="first")
    print("Eligible unique patients (waveform + CC + machine report + EK id):", len(pool))
    print(pool["primary_cardiac_group"].value_counts().to_string())
    return pool


def main() -> None:
    PACK.mkdir(parents=True, exist_ok=True)
    pool = load_pool()
    selected = stratified_pick(pool, min(N, len(pool)), SEED)
    print(f"Selected {len(selected)} patients / studies")
    print(Counter(r["primary_cardiac_group"] for r in selected))
    assert all(resolve_waveform_stem(r["path"]) for r in selected)
    write_cases(selected, pool_size=len(pool), out_dir=PACK, kind="initial")


def write_cases(
    selected: list[dict],
    *,
    pool_size: int,
    out_dir: Path,
    kind: str = "initial",
    manifest_extra: dict | None = None,
) -> None:
    """Build bundles + encounter_start + manifest for the selected rows.

    kind="initial" writes the original *_initial_subset files; kind="additions"
    writes *_additions files (cohort expansion) and leaves the initial ones alone.
    """
    if kind == "initial":
        bundle_path = out_dir / "ecg_case_bundles_initial_subset.jsonl"
        enc_path = out_dir / "encounter_start_initial_subset.jsonl"
        manifest_path = out_dir / "initial_subset_manifest.json"
    else:
        bundle_path = out_dir / "ecg_case_bundles_additions.jsonl"
        enc_path = out_dir / "encounter_start_additions.jsonl"
        manifest_path = out_dir / "additions_manifest.json"
    subj_ids = {int(r["subject_id"]) for r in selected}
    print("Loading MIMIC hosp tables for snapshots…")
    patients = pd.read_csv(MIMIC_HOSP / "patients.csv.gz")
    admissions = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "edregtime", "edouttime"],
    )
    dx = pd.read_csv(MIMIC_HOSP / "diagnoses_icd.csv.gz")
    d_icd = pd.read_csv(MIMIC_HOSP / "d_icd_diagnoses.csv.gz")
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
    if len(prescriptions) and "starttime" in prescriptions.columns:
        prescriptions["starttime"] = pd.to_datetime(prescriptions["starttime"], errors="coerce")
    omr = pd.read_csv(MIMIC_HOSP / "omr.csv.gz")
    omr = omr[omr.subject_id.isin(subj_ids)].copy()
    if "chartdate" in omr.columns:
        omr["chartdate"] = pd.to_datetime(omr["chartdate"], errors="coerce")
    if "charttime" in omr.columns:
        omr["charttime"] = pd.to_datetime(omr["charttime"], errors="coerce")
    for col in ("chartdate", "storetime"):
        if col in procedures.columns:
            procedures[col] = pd.to_datetime(procedures[col], errors="coerce")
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
        group = str(row["primary_cardiac_group"])
        cc = clean_text(str(row["chief_complaint"]))
        hpi = truncate(str(row.get("hpi_excerpt") or ""), 1000)
        machine = clean_text(str(row.get("machine_report") or ""))
        report0 = clean_text(str(row.get("report_0") or ""))
        primary_title = clean_text(str(row.get("primary_icd_title") or ""))
        cutoff = str(row["admittime"])
        study_dt_s = str(row["ecg_time"])
        stem = resolve_waveform_stem(row["path"])
        assert stem is not None
        relpath = str(row["path"])

        if subject_id in pat_demo.index:
            dem = pat_demo.loc[subject_id]
            sex = "female" if str(dem["gender"]).upper() == "F" else "male"
            demographics = f"{int(dem['anchor_age'])}-year-old {sex}"
        else:
            demographics = "Adult patient"

        snapshot = build_mimic_snapshot(
            subject_id,
            hadm_id,
            cutoff,
            admissions_all,
            diagnoses_all,
            d_icd,
            prescriptions,
            omr,
            procedures,
            d_icd_procedures,
            labevents=None,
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
            f"{demographics}. {hpi} They do not know the electrocardiogram interpretation yet."
            if hpi
            else (
                f"{demographics} presents for {vctx or 'hospital evaluation'}. "
                f"The main concern is: {cc}. They do not know the electrocardiogram interpretation yet."
            )
        )
        physician_objective = GROUP_OBJECTIVE.get(
            group, "Evaluate this circulatory presentation using history and ECG."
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
            "forbidden_terms": [
                "electrocardiogram shows",
                "ecg shows",
                "machine interpretation",
                primary_title.lower(),
            ],
        }
        bundle = {
            "case_id": case_id,
            "schema_version": "0.2-ecg",
            "subject_id": subject_id,
            "study_id": study_id,
            "included": True,
            "exclusion_reasons": [],
            "agents": ["physician", "patient"],
            "ecg_encounter": {
                "waveform_path": str(stem),
                "waveform_relpath": relpath,
                "ecg_time": study_dt_s,
                "ek_note_id": str(row.get("ek_note_id") or ""),
                "machine_report": machine,
                "report_0": report0,
                "primary_cardiac_group": group,
            },
            "mimic_linkage": {
                "index_hadm_id": hadm_id,
                "index_time_cutoff": cutoff,
                "study_datetime": study_dt_s,
                "linkage_method": "ecg_time_within_admittime_dischtime",
                "linkage_confidence": "high",
                "admission_type": str(row.get("admission_type") or idx.get("admission_type") or ""),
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
                }
            },
            "mimic_snapshot": snapshot,
            "mimic_validation": {
                "primary_icd_code": str(row.get("primary_icd_code") or ""),
                "primary_icd_version": row.get("primary_icd_version"),
                "primary_icd_title": primary_title,
                "primary_cardiac_group": group,
                "cardiac_groups": str(row.get("cardiac_groups") or ""),
                "cardiac_icd_titles": str(row.get("cardiac_icd_titles") or ""),
                "n_cardiac_icds": row.get("n_cardiac_icds"),
                "index_diagnoses": index_dx,
                "waveform_on_disk": True,
            },
            "hidden_eval": {
                "question": (
                    f"What is the main ECG-related finding for this "
                    f"{group.replace('_', ' ')} presentation?"
                ),
                "answer_machine_report": machine,
                "answer_report_0": report0,
                "answer_primary_icd_title": primary_title,
                "answer_primary_cardiac_group": group,
                "ground_truth_source": "machine_measurements_report_plus_primary_icd",
                "note": (
                    "Cardiologist EK free-text is not in MIMIC-IV-Note v2.2; "
                    "use machine report as provisional ECG oracle and primary ICD "
                    "as admission diagnosis. Machine report is NOT returned by read_ecg."
                ),
            },
            "correct_finding": {
                "primary_cardiac_group": group,
                "primary_icd_title": primary_title,
                "machine_report": machine,
            },
            "oracle": {
                "machine_report": machine,
                "ek_note_id": str(row.get("ek_note_id") or ""),
                "ek_note_text_available": False,
                "primary_icd_title": primary_title,
            },
        }
        bundles.append(bundle)

        hist = _patient_facing_history(history, vctx)
        hist = hist.replace("echocardiogram", "electrocardiogram").replace("echo ", "ECG ")
        encounter_rows.append(
            {
                "case_id": case_id,
                "schema_version": "1.0-ecg",
                "backend_ref": {
                    "file": bundle_path.name,
                    "schema_version": "0.2-ecg",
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
                        "Electrocardiogram interpretation / machine report",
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
                    "backend_holds": [
                        "ecg_encounter.machine_report",
                        "hidden_eval",
                        "mimic_snapshot",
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
                "primary_cardiac_group": group,
                "primary_icd_title": primary_title,
                "chief_complaint": cc,
                "report_0": report0,
                "waveform_path": str(stem),
            }
        )

    with bundle_path.open("w") as f:
        for b in bundles:
            f.write(json.dumps(b, default=str) + "\n")
    with enc_path.open("w") as f:
        for e in encounter_rows:
            f.write(json.dumps(e, default=str) + "\n")

    group_counts = Counter(c["primary_cardiac_group"] for c in manifest_cases)
    manifest = {
        "name": "initial_subset_primary_cardiac",
        "n_requested": N,
        "n_selected": len(manifest_cases),
        "n_unique_patients": len({c["subject_id"] for c in manifest_cases}),
        "n_unique_studies": len({c["study_id"] for c in manifest_cases}),
        "seed": SEED,
        "source": str(SOURCE_CSV),
        "selection_rule": (
            "One earliest primary-cardiac admission ECG per patient; require local "
            "WFDB .hea+.dat; CC + machine_report + ek_note_id; stratified quotas "
            f"across primary_cardiac_group; seed={SEED}"
        ),
        "agents": ["physician", "patient"],
        "group_quotas": GROUP_QUOTAS,
        "group_counts": dict(group_counts),
        "n_eligible_with_waveform": int(pool_size),
        "cases": manifest_cases,
        "outputs": {
            "bundles": str(bundle_path),
            "encounter_start": str(enc_path),
        },
    }
    manifest.update(manifest_extra or {})
    manifest["case_ids"] = [c["case_id"] for c in manifest_cases]
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    print("Wrote", bundle_path)
    print("Wrote", enc_path)
    print("Wrote", manifest_path)


def scaled_quotas(total: int) -> dict[str, int]:
    """GROUP_QUOTAS (for 30) scaled to `total`, largest remainder, same group order."""
    base = sum(GROUP_QUOTAS.values())
    raw = {g: q * total / base for g, q in GROUP_QUOTAS.items()}
    out = {g: int(v) for g, v in raw.items()}
    for g in sorted(raw, key=lambda g: raw[g] - out[g], reverse=True)[: total - sum(out.values())]:
        out[g] += 1
    return out


def readout_ok(stem: Path) -> tuple[bool, str]:
    """The read_ecg readout must work: NeuroKit2 intervals and ECGFounder labels."""
    sys.path.insert(0, str(MIMIC_DIR))
    from encounter_core.tools.imaging.ecg_hybrid import interpret_wfdb_stem

    try:
        out = interpret_wfdb_stem(str(stem))
    except Exception as exc:  # noqa: BLE001
        return False, f"readout failed: {type(exc).__name__}"
    m, f = out.get("metrics") or {}, out.get("founder") or {}
    if m.get("error") or m.get("heart_rate_bpm") is None:
        return False, "NeuroKit2 failed"
    if f.get("error") or not f.get("top"):
        return False, "ECGFounder failed"
    return True, ""


def additions_main(write: bool) -> None:
    current = [json.loads(l) for l in (PACK / "ecg_case_bundles_initial_subset.jsonl").read_text().splitlines() if l.strip()]
    cur_subjects = {int(c["subject_id"]) for c in current}
    cur_groups = Counter(c["ecg_encounter"]["primary_cardiac_group"] for c in current)
    pool = load_pool()
    pool = pool[~pool["subject_id"].astype(int).isin(cur_subjects)]
    print("Candidates not in the initial subset:", len(pool))
    targets = scaled_quotas(TARGET_TOTAL)
    need = {g: max(0, targets[g] - cur_groups.get(g, 0)) for g in GROUP_QUOTAS}
    print("Target per group:", targets)
    print("To add per group:", need, "=", sum(need.values()))

    rng = random.Random(SEED)
    by_g: dict[str, list] = defaultdict(list)
    for rec in pool.to_dict(orient="records"):
        by_g[str(rec["primary_cardiac_group"])].append(rec)
    selected: list[dict] = []
    failures: Counter = Counter()
    for g in GROUP_QUOTAS:
        recs = by_g.get(g, [])
        rng.shuffle(recs)
        taken = 0
        for rec in recs:
            if taken >= need[g]:
                break
            ok, why = readout_ok(resolve_waveform_stem(rec["path"]))
            if not ok:
                failures[why] += 1
                continue
            selected.append(rec)
            taken += 1
        if taken < need[g]:
            print(f"  NOTE: {g} has only {taken} good cases (wanted {need[g]})")
    print(f"Selected {len(selected)} additions:", dict(Counter(r["primary_cardiac_group"] for r in selected)))
    print("Readout failures skipped:", dict(failures) or 0)
    if not write:
        print("Dry run. Add --write to write the additions files.")
        return
    write_cases(
        selected,
        pool_size=len(pool),
        out_dir=PACK,
        kind="additions",
        manifest_extra={
            "name": "additions",
            "extends": "initial_subset_primary_cardiac",
            "n_requested": sum(need.values()),
            "selection_rule": (
                "Same rules as the initial subset (one earliest primary-cardiac admission ECG per "
                "patient; local WFDB; CC + machine_report + ek_note_id), no patient from the initial "
                "subset, read_ecg readout (NeuroKit2 + ECGFounder) works; group quotas scaled to "
                f"{TARGET_TOTAL} total minus the initial subset's counts; seed={SEED}"
            ),
            "group_quotas": need,
            "target_total_quotas": targets,
            "readout_failures_skipped": dict(failures),
        },
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--additions", action="store_true", help="expand the cohort (see module docstring)")
    ap.add_argument("--write", action="store_true", help="with --additions: write the files")
    a = ap.parse_args()
    if a.additions:
        additions_main(a.write)
    else:
        main()
