"""
Patient-facing presentation: chief complaint, HPI, PMH.

Combines:
  1. Index-visit presenting diagnoses (why the patient came in today)
  2. Symptom keywords from echo report (non-diagnostic phrases only)
  3. Prior-admission PMH from mimic_snapshot.pre_visit
  4. Chronic conditions on the index visit the patient would know
  5. Structure-based defaults (EchoQA structure field)
"""

from __future__ import annotations

import re
from typing import Any

# (regex, patient_phrase, short_label)
SYMPTOM_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bsyncope\b|\bfainting\b|\bpassed out\b", "Episodes of fainting or near-fainting", "fainting"),
    (r"\bshortness of breath\b|\bdyspnea\b|\bdyspnoea\b", "Shortness of breath", "shortness of breath"),
    (r"\bchest pain\b|\bchest discomfort\b", "Chest pain", "chest pain"),
    (r"\bpalpitation", "Heart palpitations", "palpitations"),
    (r"\bfatigue\b|\btired\b", "Fatigue", "fatigue"),
    (r"\bedema\b|\bswelling in (?:the )?legs\b|\bleg swelling\b", "Leg swelling", "leg swelling"),
    (r"\bcough\b", "Cough", "cough"),
    (r"\bdizziness\b|\blightheaded", "Dizziness", "dizziness"),
    (r"\bheart murmur\b|\bmurmur\b", "Heart murmur noted by doctor", "heart murmur"),
    (r"\bhypertension\b|\bhigh blood pressure\b", "Known high blood pressure", "hypertension"),
]

STRUCTURE_DEFAULT_CC: dict[str, str] = {
    "Left Ventricle": "Shortness of breath and reduced exercise tolerance",
    "Aortic Valve": "Shortness of breath on exertion; heart murmur evaluation",
    "Mitral Valve": "Shortness of breath and fatigue",
    "Tricuspid Valve": "Swelling in the legs and fatigue",
    "Pulmonic Valve": "Shortness of breath",
    "Pericardium": "Chest discomfort",
    "Left Atrium": "Heart palpitations and shortness of breath",
    "Right Atrium": "Leg swelling and fatigue",
    "Right Ventricle": "Shortness of breath on exertion",
    "Atrial Septum": "Heart rhythm concerns",
    "Aorta": "Chest pain; aortic evaluation",
    "Pulmonary Artery": "Shortness of breath",
    "Resting Segmental Wall Motion Analysis": "Chest pain; heart attack evaluation",
    "IVC": "Leg swelling and shortness of breath",
}

# ICD title keyword → patient-facing chief complaint (checked in seq order)
PRESENTING_DX_PATTERNS: list[tuple[str, str, str]] = [
    (r"chest pain|angina|myocardial infarction|nste?mi|stemi|acs|coronary", "Chest pain", "chest pain"),
    (r"shortness of breath|dyspnea|respiratory failure|pulmonary edema", "Shortness of breath", "shortness of breath"),
    (r"syncope|collapse|loss of consciousness", "Episodes of fainting or near-fainting", "fainting"),
    (r"palpitation|bradycardia|tachycardia|arrhythmia|atrioventricular block|heart block", "Heart rhythm concerns", "palpitations"),
    (r"heart failure|cardiomyopathy|volume overload", "Worsening shortness of breath and leg swelling", "heart failure"),
    (r"shortness of breath|dyspnea|respiratory failure|pulmonary edema", "Shortness of breath", "shortness of breath"),
    (r"syncope|collapse|loss of consciousness", "Episodes of fainting or near-fainting", "fainting"),
    (r"palpitation|bradycardia|tachycardia|arrhythmia|atrioventricular block|heart block", "Heart rhythm concerns", "palpitations"),
    (r"hypertensive emergency|hypertensive crisis", "Severe headache and very high blood pressure", "hypertension"),
    (r"melena|gi bleed|hemorrhage", "Lightheadedness and black stools", "gi bleed"),
    (r"abdominal pain|epigastric", "Stomach pain", "abdominal pain"),
    (r"pneumonia|respiratory", "Cough and shortness of breath", "respiratory"),
    (r"stroke|cerebrovascular", "Weakness on one side of the body", "stroke"),
    (r"back pain|dorsalgia", "Back pain", "back pain"),
]

# Chronic conditions the patient may report as known history (index visit or prior)
CHRONIC_PMH_KEYWORDS = [
    "hypertension",
    "diabetes",
    "hyperlipidemia",
    "hypercholesterolemia",
    "obesity",
    "coronary",
    "atherosclerotic",
    "atrial fibrillation",
    "valve",
    "cardiomyopathy",
    "heart failure",
    "copd",
    "chronic kidney",
    "anemia",
    "depression",
    "gout",
    "reflux",
    "hypothyroid",
    "hyperthyroid",
    "osteoporosis",
    "glaucoma",
    "insomnia",
    "alcohol",
    "nicotine",
    "carotid",
    "peripheral vascular",
]

# Acute / visit-specific — not listed as longstanding PMH
ACUTE_DX_KEYWORDS = [
    "unspecified whether",
    "initial encounter",
    "sequela",
    "poisoning",
    "toxic",
    "acute kidney",
    "acute respiratory",
    "pressure ulcer",
    "encephalopathy",
    "infection",
    "pneumonia",
    "myocarditis",
    "infarction",
    "cardiomyopathy, unspecified",
    "nste?mi",
    "stemi",
    "chest pain",
    "syncope",
    "melena",
    "dehydration",
    "acidosis",
    "hypocalcemia",
    "hypomagnesemia",
    "elevation of levels",
]


def extract_symptoms_from_text(text: str) -> list[tuple[str, str]]:
    """Return list of (patient_phrase, short_label) in order found."""
    t = text.lower()
    found: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    for pattern, patient_phrase, label in SYMPTOM_PATTERNS:
        if re.search(pattern, t, re.I) and label not in seen_labels:
            found.append((patient_phrase, label))
            seen_labels.add(label)
    return found


def _first_presenting_from_index_dx(index_dx: list[dict[str, Any]]) -> tuple[str, str, str] | None:
    """Return best (patient_phrase, label, source_tag) by clinical priority, not seq_num alone."""
    titles = [str(dx.get("title", "")).lower() for dx in index_dx if dx.get("title")]
    if not titles:
        return None

    for pattern, phrase, label in PRESENTING_DX_PATTERNS:
        for title in titles:
            if title.startswith("family history") or title.startswith("body mass index"):
                continue
            if re.search(pattern, title, re.I):
                return phrase, label, "mimic_index_dx"
    return None


def chronic_pmh_from_index_dx(
    index_dx: list[dict[str, Any]],
    presenting_label: str | None,
) -> list[str]:
    """Chronic conditions on index visit the patient might know (plain language)."""
    titles: list[str] = []
    seen: set[str] = set()
    for dx in sorted(index_dx, key=lambda d: d.get("seq_num", 999)):
        title = str(dx.get("title", "")).strip()
        tl = title.lower()
        if not title or tl.startswith("family history") or tl.startswith("body mass index"):
            continue
        if "without diagnosis of hypertension" in tl or "elevated blood-pressure reading" in tl:
            continue
        if any(re.search(kw, tl, re.I) for kw in ACUTE_DX_KEYWORDS):
            continue
        if presenting_label and any(re.search(p[0], tl, re.I) for p in PRESENTING_DX_PATTERNS):
            # Skip if this dx drove the chief complaint
            if presenting_label in ("chest pain", "shortness of breath", "fainting", "palpitations"):
                continue
        if any(kw in tl for kw in CHRONIC_PMH_KEYWORDS):
            plain = _plain_language_dx(title)
            if plain not in seen:
                seen.add(plain)
                titles.append(plain)
    return titles[:8]


def _plain_language_dx(title: str) -> str:
    """Rough ICD title → patient language."""
    t = title.lower()
    mapping = [
        ("essential (primary) hypertension", "high blood pressure"),
        ("type 2 diabetes", "diabetes"),
        ("hyperlipidemia", "high cholesterol"),
        ("hypercholesterolemia", "high cholesterol"),
        ("obesity", "obesity"),
        ("atrial fibrillation", "an irregular heartbeat"),
        ("atherosclerotic heart disease", "coronary artery disease"),
        ("gastro-esophageal reflux", "acid reflux"),
        ("iron deficiency anemia", "anemia"),
        ("major depressive disorder", "depression"),
        ("hypothyroidism", "underactive thyroid"),
        ("obstructive hypertrophic cardiomyopathy", "a heart muscle condition"),
        ("rheumatic disorders of both mitral and aortic valves", "heart valve problems from rheumatic fever"),
        ("occlusion and stenosis of", "blockage in an artery"),
        ("gout", "gout"),
        ("insomnia", "trouble sleeping"),
        ("alcohol abuse", "a history of drinking too much alcohol"),
        ("nicotine dependence", "smoking in the past"),
    ]
    for key, plain in mapping:
        if key in t:
            return plain
    # Fallback: strip ICD boilerplate
    plain = re.sub(r", unspecified.*", "", title, flags=re.I)
    plain = re.sub(r" unspecified.*", "", plain, flags=re.I)
    return plain[0].lower() + plain[1:] if plain else title


def build_chief_complaint(
    structure: str,
    report: str,
    index_dx: list[dict[str, Any]] | None,
    index_visit: dict[str, Any] | None,
    prior_pmh: list[dict[str, Any]] | None,
) -> tuple[str, str, list[str]]:
    """
    Returns (chief_complaint, source_tag, symptom_labels).
    Priority: index presenting dx → report symptoms → prior PMH → structure default → visit context.
    """
    labels: list[str] = []

    if index_dx:
        hit = _first_presenting_from_index_dx(index_dx)
        if hit:
            phrase, label, source = hit
            labels.append(label)
            return phrase, source, labels

    symptoms = extract_symptoms_from_text(report)
    if symptoms:
        labels = [s[1] for s in symptoms]
        return symptoms[0][0], "symptom_extracted", labels

    if prior_pmh:
        titles = " ".join(p.get("title", "").lower() for p in prior_pmh)
        if "heart failure" in titles or "congestive" in titles:
            return "Worsening shortness of breath and leg swelling", "mimic_pmh_inferred", ["heart failure"]
        if "coronary" in titles or "myocardial" in titles or "angina" in titles:
            return "Chest pressure and shortness of breath on exertion", "mimic_pmh_inferred", ["chest pain"]
        if "valve" in titles or "aortic" in titles or "mitral" in titles:
            return "Shortness of breath; known heart valve disease follow-up", "mimic_pmh_inferred", []

    default = STRUCTURE_DEFAULT_CC.get(structure)
    if default:
        cc = default.split(";")[0].strip()
        return cc, "structure_default", []

    if index_visit:
        loc = str(index_visit.get("admission_location", "")).lower()
        adm = str(index_visit.get("admission_type", "")).lower()
        if "emergency" in loc or "emer" in adm:
            return "Sudden symptoms that brought me to the emergency department", "mimic_visit_inferred", []
        if "transfer" in loc:
            return "Worsening symptoms after transfer from another hospital", "mimic_visit_inferred", []

    return "Cardiac symptoms requiring echocardiogram", "generic_fallback", []


def build_secondary_symptoms(
    report: str,
    chief_label: str | None,
    index_dx: list[dict[str, Any]] | None,
) -> list[str]:
    """Secondary symptoms beyond primary CC."""
    secondary: list[str] = []
    seen: set[str] = set()

    for phrase, label in extract_symptoms_from_text(report):
        if label == chief_label or label in seen:
            continue
        secondary.append(phrase)
        seen.add(label)

    if index_dx:
        for dx in sorted(index_dx, key=lambda d: d.get("seq_num", 999))[1:4]:
            title = str(dx.get("title", "")).lower()
            for pattern, phrase, label in PRESENTING_DX_PATTERNS:
                if label == chief_label or label in seen:
                    continue
                if re.search(pattern, title, re.I):
                    secondary.append(phrase)
                    seen.add(label)
                    break

    return secondary[:4]


def format_pmh_for_patient(
    prior_pmh: list[dict[str, Any]],
    index_chronic: list[str] | None = None,
    max_items: int = 8,
) -> str:
    parts: list[str] = []
    seen: set[str] = set()

    for p in prior_pmh[:max_items]:
        title = p.get("title", "")
        if title:
            plain = _plain_language_dx(str(title))
            if plain not in seen:
                seen.add(plain)
                parts.append(plain)

    for item in index_chronic or []:
        if item not in seen:
            seen.add(item)
            parts.append(item)

    if not parts:
        return "No prior hospitalizations documented in the record before this visit."
    return "My doctors have told me I have: " + "; ".join(parts) + "."


def format_meds_for_patient(meds: list[dict[str, Any]], max_items: int = 8) -> str:
    if not meds:
        return "I'm not on any regular medications that I remember, or none were listed."
    drugs = list(dict.fromkeys(m["drug"] for m in meds[:max_items] if m.get("drug")))
    return "I take: " + ", ".join(drugs) + "."


def build_history(
    chief_complaint: str,
    secondary_symptoms: list[str],
    demographics: str,
    visit_context: str | None = None,
) -> str:
    setting = visit_context or "cardiac evaluation"
    parts = [
        f"{demographics} presents for {setting}.",
        f"The main concern is: {chief_complaint}.",
    ]
    if secondary_symptoms:
        parts.append(f"They also report {', '.join(s.lower() for s in secondary_symptoms[:3])}.")
    parts.append("Their doctor ordered a heart ultrasound (echocardiogram).")
    parts.append("They do not know the results yet.")
    return " ".join(parts)


def visit_context_phrase(index_visit: dict[str, Any]) -> str:
    loc = str(index_visit.get("admission_location", "")).lower()
    adm = str(index_visit.get("admission_type", "")).lower()
    if "emergency" in loc or "emer" in adm:
        return "emergency department evaluation"
    if "transfer" in loc:
        return "evaluation after hospital transfer"
    if "observation" in adm:
        return "hospital observation stay"
    if "referral" in loc:
        return "cardiology referral evaluation"
    return "hospital evaluation"


def build_review_of_systems(symptom_labels: list[str]) -> str:
    denies = []
    if "chest pain" not in symptom_labels:
        denies.append("chest pain at rest")
    if "shortness of breath" not in symptom_labels:
        denies.append("shortness of breath at rest")
    if not denies:
        return "Focused review of systems otherwise non-contributory in available history."
    return "Denies " + ", ".join(denies) + ". Other symptoms not clearly recalled."


def opening_statement_from_complaint(chief_complaint: str) -> str:
    cc = chief_complaint.strip().rstrip(".")
    if len(cc) < 45:
        return f"I'm here because of {cc.lower()}."
    return f"My main problem is {cc.lower()}."
