"""
Map EchoQA questions to MIMIC index-visit ICD codes (presence only).

Yes/no: full alignment check (Yes requires ICD, No requires absence).
Severity/numeric: EchoQA grade is ground truth; ICD links underlying finding only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class FindingRule:
    name: str
    question_patterns: list[str]
    positive_icd10: list[str]
    positive_icd9: list[str]
    contradict_no_icd10: list[str] | None = None
    contradict_no_icd9: list[str] | None = None


FINDING_RULES: list[FindingRule] = [
    FindingRule(
        name="aortic_stenosis",
        question_patterns=[r"aortic.*stenosis", r"aortic valve stenosis"],
        positive_icd10=[r"^I35\.0", r"^I35\.2", r"^I06\.0", r"^Q23\.0"],
        positive_icd9=[r"^4241"],
        contradict_no_icd10=[r"^I35\.0", r"^I35\.2", r"^I06\.0"],
        contradict_no_icd9=[r"^4241"],
    ),
    FindingRule(
        name="aortic_regurgitation",
        question_patterns=[r"aortic regurgitation", r"aortic valve regurgitation"],
        positive_icd10=[r"^I35\.1", r"^I06\.1", r"^I35\.2", r"^I08"],
        positive_icd9=[r"^4241"],
        contradict_no_icd10=[r"^I35\.1", r"^I06\.1"],
        contradict_no_icd9=[r"^4241"],
    ),
    FindingRule(
        name="mitral_regurgitation",
        question_patterns=[r"mitral regurgitation", r"mitral valve regurgitation"],
        positive_icd10=[r"^I34\.0", r"^I05", r"^I08", r"^I34"],
        positive_icd9=[r"^4240", r"^394"],
        contradict_no_icd10=[r"^I34\.0", r"^I05\.0"],
        contradict_no_icd9=[r"^4240"],
    ),
    FindingRule(
        name="mitral_stenosis",
        question_patterns=[r"mitral.*stenosis", r"mitral valve stenosis"],
        positive_icd10=[r"^I05", r"^I34\.2", r"^Q23\.2"],
        positive_icd9=[r"^394", r"^4240"],
        contradict_no_icd10=[r"^I05", r"^I34\.2"],
        contradict_no_icd9=[r"^394"],
    ),
    FindingRule(
        name="tricuspid_regurgitation",
        question_patterns=[r"tricuspid regurgitation", r"tricuspid valve regurgitation"],
        positive_icd10=[r"^I07\.1", r"^I36\.1", r"^I36", r"^I08"],
        positive_icd9=[r"^3970", r"^4242"],
        contradict_no_icd10=[r"^I07\.1", r"^I36\.1"],
        contradict_no_icd9=[r"^3970"],
    ),
    FindingRule(
        name="pericardial_effusion",
        question_patterns=[r"pericardial effusion"],
        positive_icd10=[r"^I31\.3", r"^I30", r"^I31\.4", r"^I31"],
        positive_icd9=[r"^420", r"^423"],
        contradict_no_icd10=[r"^I31\.3", r"^I31\.4"],
        contradict_no_icd9=[r"^423"],
    ),
    FindingRule(
        name="mitral_prolapse",
        question_patterns=[r"mitral valve prolapse", r"mitral prolapse"],
        positive_icd10=[r"^I34\.1", r"^Q23\.3"],
        positive_icd9=[r"^4240"],
        contradict_no_icd10=[r"^I34\.1"],
        contradict_no_icd9=[r"^4240"],
    ),
    FindingRule(
        name="atrial_septal_defect",
        question_patterns=[r"atrial septal defect"],
        positive_icd10=[r"^Q21\.1", r"^Q21\.2"],
        positive_icd9=[r"^745\.5", r"^745\.6"],
        contradict_no_icd10=[r"^Q21\.1"],
        contradict_no_icd9=[r"^745\.5", r"^745\.6"],
    ),
    FindingRule(
        name="lv_hypertrophy",
        question_patterns=[
            r"left ventricular hypertrophy",
            r"lv hypertrophy",
            r"symmetric left ventricular hypertrop",
            r"ventricular hypertrophy",
        ],
        positive_icd10=[r"^I51\.7", r"^I11", r"^I42", r"^I50"],
        positive_icd9=[r"^4293", r"^402", r"^425"],
        contradict_no_icd10=[r"^I51\.7"],
        contradict_no_icd9=[r"^4293"],
    ),
    FindingRule(
        name="lv_dysfunction",
        question_patterns=[
            r"left ventricular systolic",
            r"left ventricular function",
            r"global left ventricular hypokinesis",
            r"regional left ventricular systolic",
            r"left ventricular ejection fraction",
            r"ejection fraction",
            r"wall motion",
            r"hypokinesis",
        ],
        positive_icd10=[r"^I50", r"^I42", r"^I25", r"^I21", r"^I11"],
        positive_icd9=[r"^428", r"^425", r"^414", r"^410"],
    ),
    FindingRule(
        name="aortic_dilation",
        question_patterns=[
            r"aortic.*dilat",
            r"aorta dilat",
            r"ascending aorta",
            r"descending.*aorta",
            r"aortic aneurysm",
            r"aortic root",
            r"aortic sinus",
        ],
        positive_icd10=[r"^I71", r"^I77"],
        positive_icd9=[r"^441"],
    ),
    FindingRule(
        name="la_enlargement",
        question_patterns=[
            r"left atrial volume",
            r"left atrium dilat",
            r"left atrium.*size",
            r"left atrial enlarg",
        ],
        positive_icd10=[r"^I51\.7", r"^I48", r"^I50", r"^I42"],
        positive_icd9=[r"^4293", r"^4273", r"^428"],
    ),
    FindingRule(
        name="ra_enlargement",
        question_patterns=[r"right atrium dilat", r"right atrial", r"right atrium.*size"],
        positive_icd10=[r"^I51\.7", r"^I50", r"^I27", r"^I26"],
        positive_icd9=[r"^4293", r"^428", r"^416"],
    ),
    FindingRule(
        name="rv_dysfunction",
        question_patterns=[
            r"right ventricular",
            r"right ventricle",
            r"rv systolic",
        ],
        positive_icd10=[r"^I50", r"^I27", r"^I26", r"^I42"],
        positive_icd9=[r"^428", r"^416", r"^425"],
    ),
    FindingRule(
        name="pulmonary_hypertension",
        question_patterns=[
            r"pulmonary artery",
            r"pulmonary hypertension",
            r"pulmonary arterial pressure",
        ],
        positive_icd10=[r"^I27", r"^I26"],
        positive_icd9=[r"^416", r"^415"],
    ),
    FindingRule(
        name="valve_thickening",
        question_patterns=[
            r"aortic valve leaflet.*thick",
            r"mitral valve leaflet.*thick",
            r"tricuspid valve leaflet.*thick",
            r"valve leaflet.*thick",
        ],
        positive_icd10=[r"^I35", r"^I34", r"^I38", r"^I08", r"^I05"],
        positive_icd9=[r"^424", r"^394"],
    ),
    FindingRule(
        name="valvular_pathology",
        question_patterns=[
            r"valvular pathology",
            r"valve structurally normal",
            r"valve leaflets structurally normal",
            r"mitral valve structurally",
            r"tricuspid valve structurally",
            r"aortic valve leaflets structurally",
        ],
        positive_icd10=[r"^I3[4-8]", r"^I05", r"^I06", r"^I07", r"^I08", r"^I34", r"^I35"],
        positive_icd9=[r"^394", r"^424", r"^396", r"^397"],
    ),
]

STRUCTURE_RULE_FALLBACK: dict[str, str] = {
    "Left Ventricle": "lv_dysfunction",
    "Aortic Valve": "aortic_stenosis",
    "Mitral Valve": "mitral_regurgitation",
    "Tricuspid Valve": "tricuspid_regurgitation",
    "Pulmonic Valve": "valvular_pathology",
    "Pericardium": "pericardial_effusion",
    "Left Atrium": "la_enlargement",
    "Right Atrium": "ra_enlargement",
    "Right Ventricle": "rv_dysfunction",
    "Atrial Septum": "atrial_septal_defect",
    "Aorta": "aortic_dilation",
    "Pulmonary Artery": "pulmonary_hypertension",
    "Resting Segmental Wall Motion Analysis": "lv_dysfunction",
    "IVC": "rv_dysfunction",
}

NORMAL_SEVERITY_ANSWERS = {"normal", "none", "physiologic"}


def _code_matches(code: str, version: int, patterns: list[str]) -> bool:
    c = str(code).upper()
    for pat in patterns:
        if re.match(pat, c, re.I):
            return True
    return False


def _normalize_question(question: str) -> str:
    q = question.strip().lower().rstrip("?")
    q = re.sub(r"^what is the severity of (the )?", "", q)
    q = re.sub(r"^what is the (.*?) of (the )?", r"\1 ", q)
    return q


def match_finding_rule(question: str, structure: str | None = None) -> FindingRule | None:
    q = _normalize_question(question)
    for rule in FINDING_RULES:
        for pat in rule.question_patterns:
            if re.search(pat, q, re.I):
                return rule
    if structure:
        fallback_name = STRUCTURE_RULE_FALLBACK.get(structure)
        if fallback_name:
            for rule in FINDING_RULES:
                if rule.name == fallback_name:
                    return rule
    return None


def icd_presence_on_hadm(
    dx_hadm: pd.DataFrame,
    rule: FindingRule,
) -> dict[str, bool]:
    pos10 = pos9 = con10 = con9 = False
    for _, row in dx_hadm.iterrows():
        code, ver = row["icd_code"], int(row["icd_version"])
        if ver == 10:
            if _code_matches(code, ver, rule.positive_icd10):
                pos10 = True
            if rule.contradict_no_icd10 and _code_matches(code, ver, rule.contradict_no_icd10):
                con10 = True
        elif ver == 9:
            if _code_matches(code, ver, rule.positive_icd9):
                pos9 = True
            if rule.contradict_no_icd9 and _code_matches(code, ver, rule.contradict_no_icd9):
                con9 = True
    return {
        "mimic_positive": pos10 or pos9,
        "mimic_contradicts_no": con10 or con9,
    }


def matched_icds_on_hadm(
    dx_hadm: pd.DataFrame,
    rule: FindingRule,
    max_items: int = 5,
) -> list[dict[str, str]]:
    """Closest ICD matches on index visit (presence labels only — no severity)."""
    hits: list[dict[str, str]] = []
    seen: set[tuple[str, int]] = set()
    for _, row in dx_hadm.sort_values("seq_num").iterrows():
        code, ver = str(row["icd_code"]), int(row["icd_version"])
        key = (code, ver)
        if key in seen:
            continue
        matched = False
        if ver == 10 and _code_matches(code, ver, rule.positive_icd10):
            matched = True
        elif ver == 9 and _code_matches(code, ver, rule.positive_icd9):
            matched = True
        if matched:
            seen.add(key)
            hits.append(
                {
                    "icd_code": code,
                    "icd_version": str(ver),
                    "title": str(row.get("long_title", "")),
                }
            )
        if len(hits) >= max_items:
            break
    return hits


@dataclass
class ValidationResult:
    definitive: bool
    reason: str
    rule_name: str | None
    echoqa_answer: str
    mimic_positive: bool | None
    alignment: str  # aligned | conflict | mimic_absent | not_applicable | echoqa_ground_truth
    inclusion_tier: str = "excluded"  # yes_no_icd_validated | severity_icd_mapped | numeric_icd_mapped
    matched_icds: list[dict[str, str]] = field(default_factory=list)


def validate_yes_no_against_mimic(
    question: str,
    answer: str,
    dx_index_hadm: pd.DataFrame | None,
    structure: str | None = None,
) -> ValidationResult:
    ans = answer.strip().lower()
    if ans not in {"yes", "no"}:
        return ValidationResult(
            definitive=False,
            reason="not_yes_no",
            rule_name=None,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )

    rule = match_finding_rule(question, structure)
    if rule is None:
        return ValidationResult(
            definitive=False,
            reason="no_icd_mapping_for_question",
            rule_name=None,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )

    if dx_index_hadm is None or dx_index_hadm.empty:
        return ValidationResult(
            definitive=False,
            reason="no_index_diagnoses",
            rule_name=rule.name,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )

    pres = icd_presence_on_hadm(dx_index_hadm, rule)
    mimic_pos = pres["mimic_positive"]
    mimic_contra = pres["mimic_contradicts_no"]
    matched = matched_icds_on_hadm(dx_index_hadm, rule)

    if ans == "yes":
        if mimic_pos:
            return ValidationResult(
                definitive=True,
                reason="echoqa_yes_mimic_positive",
                rule_name=rule.name,
                echoqa_answer=answer,
                mimic_positive=True,
                alignment="aligned",
                inclusion_tier="yes_no_icd_validated",
                matched_icds=matched,
            )
        return ValidationResult(
            definitive=False,
            reason="echoqa_yes_mimic_no_icd",
            rule_name=rule.name,
            echoqa_answer=answer,
            mimic_positive=False,
            alignment="conflict",
            matched_icds=matched,
        )

    if mimic_contra or mimic_pos:
        return ValidationResult(
            definitive=False,
            reason="echoqa_no_mimic_positive",
            rule_name=rule.name,
            echoqa_answer=answer,
            mimic_positive=True,
            alignment="conflict",
            matched_icds=matched,
        )
    return ValidationResult(
        definitive=True,
        reason="echoqa_no_mimic_absent",
        rule_name=rule.name,
        echoqa_answer=answer,
        mimic_positive=False,
        alignment="aligned",
        inclusion_tier="yes_no_icd_validated",
        matched_icds=matched,
    )


def validate_severity_against_mimic(
    question: str,
    answer: str,
    dx_index_hadm: pd.DataFrame | None,
    structure: str | None = None,
) -> ValidationResult:
    """
    Severity grade comes from EchoQA. ICD links underlying finding presence only.
    """
    rule = match_finding_rule(question, structure)
    if rule is None:
        return ValidationResult(
            definitive=False,
            reason="no_icd_mapping_for_question",
            rule_name=None,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )

    if dx_index_hadm is None or dx_index_hadm.empty:
        return ValidationResult(
            definitive=False,
            reason="no_index_diagnoses",
            rule_name=rule.name,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )

    pres = icd_presence_on_hadm(dx_index_hadm, rule)
    matched = matched_icds_on_hadm(dx_index_hadm, rule)
    ans = answer.strip().lower()

    if ans in NORMAL_SEVERITY_ANSWERS:
        if pres["mimic_positive"]:
            return ValidationResult(
                definitive=False,
                reason="echoqa_normal_mimic_positive",
                rule_name=rule.name,
                echoqa_answer=answer,
                mimic_positive=True,
                alignment="conflict",
                matched_icds=matched,
            )
        return ValidationResult(
            definitive=True,
            reason="echoqa_severity_normal_icd_absent",
            rule_name=rule.name,
            echoqa_answer=answer,
            mimic_positive=False,
            alignment="aligned",
            inclusion_tier="severity_icd_mapped",
            matched_icds=matched,
        )

    # mild / moderate / severe / etc. — EchoQA is ground truth; record ICD if present
    return ValidationResult(
        definitive=True,
        reason="echoqa_severity_icd_linked" if pres["mimic_positive"] else "echoqa_severity_no_icd",
        rule_name=rule.name,
        echoqa_answer=answer,
        mimic_positive=pres["mimic_positive"],
        alignment="echoqa_ground_truth",
        inclusion_tier="severity_icd_mapped",
        matched_icds=matched,
    )


def validate_numeric_against_mimic(
    question: str,
    answer: str,
    dx_index_hadm: pd.DataFrame | None,
    structure: str | None = None,
) -> ValidationResult:
    """Numeric answers (e.g. EF): EchoQA value is ground truth; ICD optional link."""
    rule = match_finding_rule(question, structure)
    if rule is None:
        return ValidationResult(
            definitive=False,
            reason="no_icd_mapping_for_question",
            rule_name=None,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )
    if dx_index_hadm is None or dx_index_hadm.empty:
        return ValidationResult(
            definitive=False,
            reason="no_index_diagnoses",
            rule_name=rule.name,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )
    pres = icd_presence_on_hadm(dx_index_hadm, rule)
    matched = matched_icds_on_hadm(dx_index_hadm, rule)
    return ValidationResult(
        definitive=True,
        reason="echoqa_numeric_icd_linked" if pres["mimic_positive"] else "echoqa_numeric_no_icd",
        rule_name=rule.name,
        echoqa_answer=answer,
        mimic_positive=pres["mimic_positive"],
        alignment="echoqa_ground_truth",
        inclusion_tier="numeric_icd_mapped",
        matched_icds=matched,
    )


def validate_echoqa_against_mimic(
    question: str,
    answer: str,
    question_type: str,
    dx_index_hadm: pd.DataFrame | None,
    structure: str | None = None,
    *,
    yes_no_only: bool = False,
) -> ValidationResult:
    """Route to yes/no, severity, or numeric validator."""
    if question_type == "yes_no":
        return validate_yes_no_against_mimic(question, answer, dx_index_hadm, structure)
    if yes_no_only:
        return ValidationResult(
            definitive=False,
            reason="not_yes_no",
            rule_name=None,
            echoqa_answer=answer,
            mimic_positive=None,
            alignment="not_applicable",
        )
    if question_type == "severity":
        return validate_severity_against_mimic(question, answer, dx_index_hadm, structure)
    if question_type == "numeric":
        return validate_numeric_against_mimic(question, answer, dx_index_hadm, structure)
    return ValidationResult(
        definitive=False,
        reason="unsupported_question_type",
        rule_name=None,
        echoqa_answer=answer,
        mimic_positive=None,
        alignment="not_applicable",
    )


def build_correct_finding(question: str, answer: str, options: dict[str, str]) -> str:
    q = question.strip().rstrip("?")
    ans = answer.strip()
    if ans.lower() in {"yes", "no"}:
        if ans.lower() == "yes":
            topic = q.lower()
            if topic.startswith("is there "):
                topic = topic[9:]
            elif topic.startswith("is "):
                topic = topic[3:]
            return f"{topic.capitalize()} present"
        topic = q.lower()
        if topic.startswith("is there "):
            topic = topic[9:]
        elif topic.startswith("is "):
            topic = topic[3:]
        return f"No {topic}"
    if re.match(r"^\d+(\.\d+)?%?$", ans):
        if "ejection fraction" in q.lower():
            return f"Left ventricular ejection fraction {ans}"
        return f"{q.rstrip('?')}: {ans}"
    if ans.lower() in {"normal", "mild", "moderate", "severe", "mild/moderate", "moderate/severe"}:
        topic = _normalize_question(q)
        return f"{topic.capitalize()}: {ans}"
    return f"{q}: {ans}"
