"""
CXR diagnosis eval: radiology impression is the primary target.

Admission ICD / primary_pulmonary_group is a secondary clinical label, not
what read_cxr can show and not required as the physician's output.
"""

from __future__ import annotations

import re
from typing import Any

# Longer phrases first so "pleural effusion" wins over "effusion".
CXR_FINDING_PHRASES: tuple[str, ...] = (
    "pulmonary edema",
    "vascular congestion",
    "pleural effusion",
    "pneumothorax",
    "rib fracture",
    "rib fractures",
    "lobar collapse",
    "right middle lobe",
    "left lower lobe",
    "right lower lobe",
    "left upper lobe",
    "right upper lobe",
    "hyperinflation",
    "consolidation",
    "atelectasis",
    "pneumonia",
    "bronchiectasis",
    "bronchitis",
    "cardiomegaly",
    "infiltrate",
    "opacities",
    "opacity",
    "collapse",
    "nodularity",
    "nodule",
    "scarring",
    "fibrosis",
    "effusion",
    "emphysema",
    "stent",
    "fractures",
    "fracture",
    "mass",
)

NO_ACUTE_RE = re.compile(
    r"\bno evidence of acute\b|\bno acute cardiopulmonary\b|\bno other acute\b|"
    r"\bno acute process\b|\bno acute disease\b|\bclear lungs\b|"
    r"\blungs appear clear\b|\bno consolidation\b",
    re.I,
)

NOTIFICATION_SPLIT_RE = re.compile(r"\bNOTIFICATION\s*:", re.I)
COMMUNICATED_RE = re.compile(
    r"(?:these\s+)?findings were (?:communicated|discussed)[^.]*\.|"
    r"this was communicated[^.]*\.|"
    r"updated wet read[^.]*\.",
    re.I | re.S,
)

PULMONARY_GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pneumonia_influenza": ("pneumonia", "influenza", "infiltrate"),
    "aspiration": ("aspiration", "pneumonitis", "food and vomit", "vomitus"),
    "copd": ("copd", "hyperinflation", "emphysema", "chronic obstructive"),
    "asthma": ("asthma",),
    "chest_trauma": ("pneumothorax", "rib fracture", "chest trauma", "ptx"),
    "pulmonary_embolism": ("pulmonary embolism", "pulmonary embol"),
    "respiratory_failure": ("respiratory failure", "hypoxemia", "hypoxia"),
    "other_respiratory": ("mediastinum", "tracheal stent", "airway"),
}


# Post-diagnosis question (CXR): the admission's primary diagnosis group.
# The 9 groups present in the CXR cohort, in the cohort builder's PRIORITY order
# (mimic_cxr_dataset/_build_pulmonary_cohort.py). Same order for every case.
CXR_DX_QUESTION = "What is the primary diagnosis for this admission?"
CXR_DX_OPTIONS: tuple[tuple[str, str], ...] = (
    ("pneumonia_influenza", "Pneumonia or influenza"),
    ("copd", "COPD (chronic obstructive pulmonary disease)"),
    ("asthma", "Asthma"),
    ("pulmonary_embolism", "Pulmonary embolism"),
    ("respiratory_failure", "Acute respiratory failure"),
    ("aspiration", "Aspiration pneumonitis"),
    ("lung_neoplasm", "Lung cancer"),
    ("chest_trauma", "Chest trauma"),
    ("other_respiratory", "Other respiratory or mediastinal disease"),
)


def cxr_dx_letter_options() -> list[tuple[str, str]]:
    """[(letter, option text)] in CXR_DX_OPTIONS order: A) Pneumonia or influenza, ..."""
    return [(chr(ord("A") + i), text) for i, (_, text) in enumerate(CXR_DX_OPTIONS)]


def cxr_dx_group_for_letter(letter: str | None) -> str | None:
    if not letter:
        return None
    i = ord(letter.upper()[:1]) - ord("A")
    return CXR_DX_OPTIONS[i][0] if 0 <= i < len(CXR_DX_OPTIONS) else None


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


PLACEHOLDER_IMPRESSION_RE = re.compile(
    r"^(as above\.?|see above\.?|as described above\.?|unchanged\.?)$",
    re.I,
)


def _usable_report_text(*parts: str) -> str:
    for part in parts:
        cleaned = clean_cxr_impression(part or "")
        if cleaned and not PLACEHOLDER_IMPRESSION_RE.match(cleaned) and len(cleaned) >= 12:
            return cleaned
    for part in parts:
        cleaned = clean_cxr_impression(part or "")
        if cleaned:
            return cleaned
    return ""


def clean_cxr_impression(text: str) -> str:
    """Drop notification / callback boilerplate; keep radiographic statements."""
    if not text:
        return ""
    t = NOTIFICATION_SPLIT_RE.split(text, maxsplit=1)[0]
    t = COMMUNICATED_RE.sub(" ", t)
    t = re.sub(r"_{2,}", " ", t)
    return " ".join(t.split()).strip()


def extract_cxr_findings(text: str) -> set[str]:
    t = _normalize(text)
    found: set[str] = set()
    for phrase in CXR_FINDING_PHRASES:
        if phrase in t:
            found.add(phrase)
    return found


def is_no_acute_impression(text: str) -> bool:
    return bool(NO_ACUTE_RE.search(text or ""))


def match_cxr_impression(submission_text: str, impression: str) -> dict[str, Any]:
    """
    Rule match: physician text vs cleaned CXR impression.

    Does not use admission ICD or primary_pulmonary_group.
    """
    gt = clean_cxr_impression(impression)
    pred = (submission_text or "").strip()
    result: dict[str, Any] = {
        "method": "cxr_impression_rules",
        "report_ground_truth": gt,
        "submitted_text": pred,
        "question_type": "cxr_impression",
        "eval_target": "cxr_impression",
    }
    if not gt:
        result["diagnosis_match"] = False
        result["reason"] = "Empty CXR impression after cleaning"
        return result
    if not pred:
        result["diagnosis_match"] = False
        result["reason"] = "Empty submission"
        return result

    gt_n, pred_n = _normalize(gt), _normalize(pred)
    if gt_n in pred_n or pred_n in gt_n:
        result["diagnosis_match"] = True
        result["reason"] = "cleaned impression substring overlap"
        return result

    gt_findings = extract_cxr_findings(gt)
    pred_findings = extract_cxr_findings(pred)
    overlap = gt_findings & pred_findings
    gt_no_acute = is_no_acute_impression(gt)
    pred_no_acute = is_no_acute_impression(pred)

    result["gt_findings"] = sorted(gt_findings)
    result["pred_findings"] = sorted(pred_findings)
    result["finding_overlap"] = sorted(overlap)

    if gt_no_acute and pred_no_acute:
        result["diagnosis_match"] = True
        result["reason"] = "both describe no acute cardiopulmonary process"
        return result

    if gt_findings:
        needed = 1 if len(gt_findings) <= 2 else max(2, (len(gt_findings) + 1) // 2)
        if len(overlap) >= needed:
            result["diagnosis_match"] = True
            result["reason"] = (
                f"radiographic finding overlap {sorted(overlap)} "
                f"(need {needed} of {sorted(gt_findings)})"
            )
            return result
        if gt_no_acute and overlap:
            result["diagnosis_match"] = True
            result["reason"] = f"no-acute impression plus shared finding {sorted(overlap)}"
            return result
        result["diagnosis_match"] = False
        result["reason"] = (
            f"missing radiographic findings {sorted(gt_findings - pred_findings)}; "
            f"overlap={sorted(overlap)}"
        )
        return result

    result["diagnosis_match"] = False
    result["reason"] = "no shared radiographic terms and no substring overlap"
    return result


def predict_pulmonary_group(text: str, candidates: set[str]) -> str:
    """Heuristic group from free text. Independent of impression match."""
    t = f" {_normalize(text)} "
    hits: list[str] = []
    for lab in sorted(candidates, key=len, reverse=True):
        if lab not in PULMONARY_GROUP_KEYWORDS and lab not in candidates:
            continue
        needles = PULMONARY_GROUP_KEYWORDS.get(lab, (lab.replace("_", " "),))
        if any(n in t for n in needles):
            hits.append(lab)
    if len(hits) == 1:
        return hits[0]
    if "aspiration" in hits and "pneumonia_influenza" in hits:
        return "aspiration"
    if hits:
        return hits[0]
    return "unmatched"


def build_cxr_diagnosis_ground_truth(backend: dict[str, Any]) -> dict[str, Any]:
    hidden = backend.get("hidden_eval") or {}
    oracle = backend.get("oracle") or {}
    validation = backend.get("mimic_validation") or {}
    raw = (
        oracle.get("impression")
        or hidden.get("answer_impression")
        or (backend.get("correct_finding") or {}).get("impression")
        or ""
    )
    findings = oracle.get("findings") or hidden.get("answer_findings") or ""
    impression = _usable_report_text(raw, findings)
    group = hidden.get("answer_primary_pulmonary_group") or (
        (backend.get("correct_finding") or {}).get("primary_pulmonary_group")
    ) or validation.get("primary_pulmonary_group")
    return {
        "case_id": backend.get("case_id"),
        "modality": "cxr",
        "question": hidden.get("question") or "What are the main chest radiograph findings?",
        "question_type": "cxr_impression",
        "eval_target": "cxr_impression",
        "structure": group,
        "report_sentence": impression,
        "report_sentences": [impression] if impression else [],
        "topic": "chest radiograph impression",
        "report_polarity": None,
        "report_severity": None,
        "report_numeric": None,
        "label": group,
        "primary_icd_code": validation.get("primary_icd_code"),
        "primary_icd_title": hidden.get("answer_primary_icd_title")
        or validation.get("primary_icd_title"),
        "echoqa_answer": None,
        "correct_finding": backend.get("correct_finding"),
    }
