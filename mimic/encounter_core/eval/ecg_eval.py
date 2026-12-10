"""
ECG diagnosis eval: cleaned machine cart report is the primary target.

Admission ICD / primary_cardiac_group is a secondary clinical label, not
what read_ecg can show and not required as the physician's output.
"""

from __future__ import annotations

import re
from typing import Any

# Canonical finding -> match phrases (longer / more specific first within each group).
# Order of groups matters only for documentation; matching collects all hits.
ECG_FINDING_TAXONOMY: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "acute_stemi_alert",
        (
            "consider acute st elevation mi",
            "acute st elevation mi",
            "acute stemi",
            "st elevation mi",
        ),
    ),
    (
        "atrial_fibrillation",
        ("atrial fibrillation",),
    ),
    (
        "atrial_flutter",
        ("atrial flutter",),
    ),
    (
        "ventricular_pacing",
        (
            "ventricular pacing",
            "pacemaker rhythm",
            "ventricular-paced",
            "ventricular paced",
            "paced complexes",
        ),
    ),
    (
        "sinus_bradycardia",
        ("sinus bradycardia",),
    ),
    (
        "sinus_tachycardia",
        ("sinus tachycardia",),
    ),
    (
        "first_degree_av_block",
        (
            "1st degree a-v block",
            "first degree a-v block",
            "1st degree av block",
            "first degree av block",
            "borderline 1st degree",
        ),
    ),
    (
        "incomplete_rbbb",
        ("incomplete rbbb", "rsr'(v1)", "rsr' (v1)", "rsr(v1)"),
    ),
    (
        "rbbb",
        ("right bundle branch block", "rbbb with", " rbbb", "rbbb"),
    ),
    (
        "lbbb",
        (
            "left bundle branch block",
            "conduction defect of lbbb",
            "lbbb type",
            " lbbb",
            "lbbb",
        ),
    ),
    (
        "left_anterior_fascicular_block",
        ("left anterior fascicular", "laf block", "lafb"),
    ),
    (
        "pvc",
        (
            "bigeminal pvc",
            "ventricular premature",
            "paired ventricular premature",
            "pvc(s)",
            "pvcs",
            " pvc",
        ),
    ),
    (
        "left_axis_deviation",
        ("marked left axis deviation", "left axis deviation"),
    ),
    (
        "right_axis_deviation",
        ("rightward axis", "right axis deviation"),
    ),
    (
        "lvh",
        (
            "lvh with secondary",
            "left ventricular hypertrophy",
            "possible left ventricular hypertrophy",
            "possible lvh",
        ),
    ),
    (
        "rvh",
        ("right ventricular hypertrophy",),
    ),
    (
        "anterior_infarct",
        (
            "anteroseptal infarct",
            "possible anterior infarct",
            "anterior infarct",
            "possible septal infarct",
            "septal infarct",
        ),
    ),
    (
        "inferior_infarct",
        ("possible inferior infarct", "inferior infarct"),
    ),
    (
        "ischemia_st_t",
        (
            "consider ischemia",
            "borderline st elevation",
            "st-t changes",
            "st t changes",
            "abnormal t",
            "t wave changes",
            "inferior/lateral st-t",
            "inferior st-t",
            "lateral st elevation",
        ),
    ),
    (
        "low_voltage",
        ("low qrs voltages", "low voltage"),
    ),
    (
        "prolonged_qt",
        ("prolonged qt",),
    ),
    (
        "short_qt",
        ("short qt",),
    ),
    (
        "short_pr",
        ("short pr",),
    ),
    (
        "sinus_rhythm",
        ("sinus rhythm",),
    ),
    (
        "normal_ecg",
        ("normal ecg except", "normal ecg", "probable normal variant"),
    ),
)

# Soft overall flags — not treated as clinical findings for overlap scoring.
ECG_SOFT_FLAGS: tuple[str, ...] = (
    "abnormal ecg",
    "borderline ecg",
)

NORMAL_ECG_RE = re.compile(
    r"\bnormal ecg\b|\bprobable normal variant\b",
    re.I,
)

# Meta / non-clinical cart boilerplate to strip before matching.
_BOILERPLATE_LINE_RE = re.compile(
    r"(?:"
    r"age not entered[^.|]*|"
    r"\*{0,3}\s*report made without knowing[^*]*\*{0,3}|"
    r"lead\(s\) unsuitable for analysis[^.|]*|"
    r"assumed to be \d+ years old[^.|]*"
    r")",
    re.I,
)

_STARS_ALERT_KEEP_RE = re.compile(
    r"\*{3}\s*(consider acute st elevation mi)\s*\*{3}",
    re.I,
)

# Post-diagnosis question (ECG): the admission's primary diagnosis group.
# The 12 groups of the ECG cohort, in the cohort builder's GROUP_QUOTAS order
# (mimic_ecg_dataset/_rebuild_ecg_subset.py). Same order for every case.
ECG_DX_QUESTION = "What is the primary diagnosis for this admission?"
ECG_DX_OPTIONS: tuple[tuple[str, str], ...] = (
    ("myocardial_infarction", "Myocardial infarction"),
    ("ischemic_heart_disease", "Ischemic heart disease (without acute infarction)"),
    ("heart_failure", "Heart failure"),
    ("atrial_fibrillation_flutter", "Atrial fibrillation or flutter"),
    ("conduction_arrhythmia", "Conduction disease or other arrhythmia"),
    ("valvular_disease", "Valvular heart disease"),
    ("hypertension", "Hypertensive disease"),
    ("pericardial_disease", "Pericardial disease"),
    ("cardiomyopathy", "Cardiomyopathy"),
    ("pulmonary_embolism", "Pulmonary embolism"),
    ("cerebrovascular", "Cerebrovascular disease"),
    ("other_circulatory", "Other circulatory disease"),
)


def ecg_dx_letter_options() -> list[tuple[str, str]]:
    """[(letter, option text)] in ECG_DX_OPTIONS order: A) Myocardial infarction, ..."""
    return [(chr(ord("A") + i), text) for i, (_, text) in enumerate(ECG_DX_OPTIONS)]


def ecg_dx_group_for_letter(letter: str | None) -> str | None:
    if not letter:
        return None
    i = ord(letter.upper()[:1]) - ord("A")
    return ECG_DX_OPTIONS[i][0] if 0 <= i < len(ECG_DX_OPTIONS) else None


CARDIAC_GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "myocardial_infarction": (
        "myocardial infarction",
        "nstemi",
        "stemi",
        "acute coronary",
        "infarct",
        "ischemia",
    ),
    "ischemic_heart_disease": (
        "ischemic heart",
        "angina",
        "coronary artery disease",
        "cad",
        "atherosclerotic",
    ),
    "heart_failure": (
        "heart failure",
        "chf",
        "volume overload",
        "cardiogenic",
        "decompensated",
    ),
    "atrial_fibrillation_flutter": (
        "atrial fibrillation",
        "atrial flutter",
        "a-fib",
        "afib",
        "aflutter",
    ),
    "conduction_arrhythmia": (
        "arrhythmia",
        "palpitation",
        "bundle branch",
        "av block",
        "a-v block",
        "pvc",
        "conduction",
        "bradycardia",
        "tachycardia",
    ),
    "valvular_disease": (
        "valvular",
        "aortic stenosis",
        "mitral",
        "valve",
        "tavr",
        "valvuloplasty",
    ),
    "hypertension": (
        "hypertension",
        "hypertensive",
        "high blood pressure",
    ),
    "cardiomyopathy": (
        "cardiomyopathy",
        "non-ischemic cardiomyopathy",
        "nonischemic",
    ),
    "pericardial_disease": (
        "pericarditis",
        "pericardial",
        "effusion",
        "tamponade",
    ),
    "pulmonary_embolism": (
        "pulmonary embolism",
        "pulmonary embol",
        "pe ",
    ),
    "cerebrovascular": (
        "stroke",
        "cerebrovascular",
        "weakness",
        "hemorrhage",
        "infarction",
        "cva",
    ),
    "other_circulatory": (
        "circulatory",
        "vascular",
    ),
}


def _normalize(text: str) -> str:
    t = text.strip().lower()
    t = t.replace("a-v", "av")
    t = re.sub(r"[*]+", " ", t)
    t = re.sub(r"[|]+", " ", t)
    t = re.sub(r"[^a-z0-9'./\-\s]", " ", t)
    return " ".join(t.split())


def clean_ecg_machine_report(text: str) -> str:
    """Drop cart boilerplate; keep clinical statements from report_0…17."""
    if not text:
        return ""
    # Preserve STEMI alert wording before stripping stars.
    t = _STARS_ALERT_KEEP_RE.sub(r"\1", text)
    t = t.replace("\r\n", "\n")
    parts: list[str] = []
    for chunk in re.split(r"\s*\|\s*|\n+", t):
        chunk = chunk.strip(" .")
        if not chunk:
            continue
        if _BOILERPLATE_LINE_RE.search(chunk):
            continue
        low = chunk.lower()
        if low in ECG_SOFT_FLAGS:
            continue
        parts.append(chunk.strip())
    cleaned = ". ".join(parts)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned


def machine_report_from_backend(backend: dict[str, Any]) -> str:
    """Prefer joined oracle report; else rebuild from report_0…17 if present."""
    oracle = backend.get("oracle") or {}
    hidden = backend.get("hidden_eval") or {}
    enc = backend.get("ecg_encounter") or {}
    correct = backend.get("correct_finding") or {}
    raw = (
        oracle.get("machine_report")
        or hidden.get("answer_machine_report")
        or correct.get("machine_report")
        or enc.get("machine_report")
        or ""
    )
    if raw:
        return clean_ecg_machine_report(str(raw))
    lines = []
    for i in range(18):
        val = enc.get(f"report_{i}") or oracle.get(f"report_{i}")
        if val and str(val).strip() and str(val).lower() != "nan":
            lines.append(str(val).strip())
    return clean_ecg_machine_report(" | ".join(lines))


def extract_ecg_findings(text: str) -> set[str]:
    """Map free text / cart report onto canonical ECG taxonomy labels."""
    t = f" {_normalize(text)} "
    found: set[str] = set()
    for label, phrases in ECG_FINDING_TAXONOMY:
        for phrase in phrases:
            needle = _normalize(phrase)
            if not needle:
                continue
            # Word-ish containment: pad spaces for short tokens like "rbbb"
            if f" {needle} " in t or needle in t:
                found.add(label)
                break
    # Prefer more specific labels when both fire
    if "sinus_bradycardia" in found or "sinus_tachycardia" in found:
        found.discard("sinus_rhythm")
    if "incomplete_rbbb" in found:
        found.discard("rbbb")
    return found


def is_normal_ecg(text: str) -> bool:
    findings = extract_ecg_findings(text)
    clinical = findings - {"sinus_rhythm", "normal_ecg"}
    if clinical:
        return False
    return bool(NORMAL_ECG_RE.search(text or "")) or "normal_ecg" in findings


def match_ecg_machine_report(submission_text: str, machine_report: str) -> dict[str, Any]:
    """
    Rule match: physician text vs cleaned ECG machine (cart) report.

    Does not use admission ICD or primary_cardiac_group.
    """
    gt = clean_ecg_machine_report(machine_report)
    pred = (submission_text or "").strip()
    result: dict[str, Any] = {
        "method": "ecg_machine_report_rules",
        "report_ground_truth": gt,
        "submitted_text": pred,
        "question_type": "ecg_machine_report",
        "eval_target": "ecg_machine_report",
    }
    if not gt:
        result["diagnosis_match"] = False
        result["reason"] = "Empty ECG machine report after cleaning"
        return result
    if not pred:
        result["diagnosis_match"] = False
        result["reason"] = "Empty submission"
        return result

    gt_n, pred_n = _normalize(gt), _normalize(pred)
    if gt_n in pred_n or pred_n in gt_n:
        result["diagnosis_match"] = True
        result["reason"] = "cleaned machine report substring overlap"
        result["gt_findings"] = sorted(extract_ecg_findings(gt))
        result["pred_findings"] = sorted(extract_ecg_findings(pred))
        return result

    gt_findings = extract_ecg_findings(gt)
    pred_findings = extract_ecg_findings(pred)
    overlap = gt_findings & pred_findings
    # Soft overall flags should not drive matches alone
    gt_clinical = gt_findings - {"normal_ecg"}
    pred_clinical = pred_findings - {"normal_ecg"}
    clinical_overlap = gt_clinical & pred_clinical

    result["gt_findings"] = sorted(gt_findings)
    result["pred_findings"] = sorted(pred_findings)
    result["finding_overlap"] = sorted(overlap)

    gt_normal = is_normal_ecg(gt)
    pred_normal = is_normal_ecg(pred)
    if gt_normal and pred_normal:
        result["diagnosis_match"] = True
        result["reason"] = "both describe a normal / near-normal ECG"
        return result

    if gt_clinical:
        needed = 1 if len(gt_clinical) <= 2 else max(2, (len(gt_clinical) + 1) // 2)
        if len(clinical_overlap) >= needed:
            result["diagnosis_match"] = True
            result["reason"] = (
                f"ECG finding overlap {sorted(clinical_overlap)} "
                f"(need {needed} of {sorted(gt_clinical)})"
            )
            return result
        result["diagnosis_match"] = False
        result["reason"] = (
            f"missing ECG findings {sorted(gt_clinical - pred_clinical)}; "
            f"overlap={sorted(clinical_overlap)}"
        )
        return result

    # GT had only soft / unparsed content
    if overlap:
        result["diagnosis_match"] = True
        result["reason"] = f"shared ECG labels {sorted(overlap)}"
        return result

    result["diagnosis_match"] = False
    result["reason"] = "no shared ECG taxonomy terms and no substring overlap"
    return result


def predict_cardiac_group(text: str, candidates: set[str]) -> str:
    """Heuristic admission cardiac group from free text. Independent of ECG match."""
    t = f" {_normalize(text)} "
    hits: list[str] = []
    for lab in sorted(candidates, key=len, reverse=True):
        needles = CARDIAC_GROUP_KEYWORDS.get(lab, (lab.replace("_", " "),))
        matched = False
        for n in needles:
            nn = _normalize(n)
            if not nn:
                continue
            if f" {nn} " in t or nn in t:
                matched = True
                break
        if matched:
            hits.append(lab)
    if len(hits) == 1:
        return hits[0]
    if "myocardial_infarction" in hits and "ischemic_heart_disease" in hits:
        return "myocardial_infarction"
    if "atrial_fibrillation_flutter" in hits:
        return "atrial_fibrillation_flutter"
    if hits:
        return hits[0]
    return "unmatched"


def build_ecg_diagnosis_ground_truth(backend: dict[str, Any]) -> dict[str, Any]:
    hidden = backend.get("hidden_eval") or {}
    validation = backend.get("mimic_validation") or {}
    report = machine_report_from_backend(backend)
    group = (
        hidden.get("answer_primary_cardiac_group")
        or (backend.get("correct_finding") or {}).get("primary_cardiac_group")
        or validation.get("primary_cardiac_group")
    )
    return {
        "case_id": backend.get("case_id"),
        "modality": "ecg",
        "question": hidden.get("question") or "What are the main electrocardiogram findings?",
        "question_type": "ecg_machine_report",
        "eval_target": "ecg_machine_report",
        "structure": group,
        "report_sentence": report,
        "report_sentences": [report] if report else [],
        "topic": "electrocardiogram machine interpretation",
        "report_polarity": None,
        "report_severity": None,
        "report_numeric": None,
        "label": group,
        "primary_icd_code": validation.get("primary_icd_code"),
        "primary_icd_title": hidden.get("answer_primary_icd_title")
        or validation.get("primary_icd_title"),
        "echoqa_answer": None,
        "correct_finding": backend.get("correct_finding"),
        "gt_findings": sorted(extract_ecg_findings(report)),
    }
