"""
Match physician submissions against study-report ground truth.

Used by eval/score_encounter.py:
  --diagnosis_gt  Report finding vs physician answer text, rules only
                  (echo: EchoQA-scoped sentence; CXR: cleaned impression;
                  ECG: cleaned machine cart report)
  follow-up       The post-diagnosis multiple-choice answers (score_echoqa,
                  score_cxr_dx, score_ecg_dx)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from encounter_core.datasets import detect_modality
from encounter_core.eval.cxr_eval import (
    build_cxr_diagnosis_ground_truth,
    match_cxr_impression,
    predict_pulmonary_group,
)
from encounter_core.eval.ecg_eval import (
    build_ecg_diagnosis_ground_truth,
    match_ecg_machine_report,
    predict_cardiac_group,
)

NEGATION_RE = re.compile(
    r"\b(no|not|without|absent|denies|denied|negative for|free of|ruling out|rules out)\b",
    re.I,
)
SEVERITY_LEVELS = ("normal", "mild", "moderate", "severe", "mild/moderate", "moderate/severe")
VALVE_OK_RE = re.compile(
    r"\b(normal|good condition|no visible damage|no abnormalities|unremarkable|"
    r"no significant|appears normal|within normal limits)\b",
    re.I,
)


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


# --- Echo: EchoQA answer as ground truth -----------------------------------
# Question types whose answer is read from the physician's free text and
# compared with the human EchoQA answer (not with a rule-extracted report grade).
ECHO_LABEL_QTYPES = frozenset({"yes_no", "severity"})
NOT_ANSWERED = "not_answered"
# Ordinal scale including the compound grades EchoQA uses.
SEVERITY_SCALE = ("normal", "mild", "mild/moderate", "moderate", "moderate/severe", "severe")
YES_NO_LABELS = ("yes", "no")
# Phrases where the physician says the study cannot settle the question.
HEDGE_RE = re.compile(
    r"cannot be (?:reliably |confidently |definitively )?"
    r"(?:determined|assessed|ruled out|excluded|evaluated|graded|quantified)"
    r"|(?:not|un)(?:\s+reliably)?\s*(?:assessable|evaluable|interpretable)"
    r"|not (?:reliably |adequately )?(?:assess|evaluat|visualiz|grad|quantif)\w*"
    r"|poorly visuali[sz]ed|indeterminate|unable to|non-?diagnostic"
    r"|does not answer|insufficient (?:to|for)",
    re.I,
)


def normalize_echo_label(answer: Any, question_type: str | None) -> str | None:
    """Canonical EchoQA answer: yes/no, or a SEVERITY_SCALE grade. None if unknown."""
    if answer is None or question_type not in ECHO_LABEL_QTYPES:
        return None
    a = _normalize(str(answer))
    a = re.sub(r"\s*(?:/|-|\bto\b)\s*", "/", a)
    if question_type == "yes_no":
        return a if a in YES_NO_LABELS else None
    return a if a in SEVERITY_SCALE else None


def severity_within_one_step(predicted: str | None, expected: str | None) -> bool:
    """
    True when the grades are equal or neighbours on SEVERITY_SCALE.

    The compound grades sit between their parents, so mild vs mild/moderate is one
    step but mild vs moderate is two. Normal is never "close" to an abnormal grade:
    that is a disease / no-disease call, not a grading difference.
    """
    if predicted not in SEVERITY_SCALE or expected not in SEVERITY_SCALE:
        return False
    if predicted == expected:
        return True
    if "normal" in (predicted, expected):
        return False
    return abs(SEVERITY_SCALE.index(predicted) - SEVERITY_SCALE.index(expected)) <= 1


def _detect_severity_compound(text: str) -> str | None:
    """Severity grade in text, compound grades first (rule reader only)."""
    t = _normalize(text)
    if re.search(r"\bmild(?:ly)?[\s-]*(?:to|/|-)[\s-]*moderate(?:ly)?\b", t):
        return "mild/moderate"
    if re.search(r"\bmoderate(?:ly)?[\s-]*(?:to|/|-)[\s-]*sever(?:e|ely)\b", t):
        return "moderate/severe"
    for level, pat in (
        ("severe", r"\bsever(?:e|ely)\b"),
        ("moderate", r"\bmoderate(?:ly)?\b"),
        ("mild", r"\bmild(?:ly)?\b"),
    ):
        if re.search(pat, t):
            return level
    if re.search(r"\bnormal\b|\bwithin normal\b|\bno (?:significant )?\w+", t):
        return "normal"
    return None


def rules_read_echo_answer(text: str, diagnosis_gt: dict[str, Any]) -> str:
    """
    Rule reader for the echo cross-check: label the physician text answers with.

    Returns a yes/no or SEVERITY_SCALE label, or NOT_ANSWERED (hedge or nothing found).
    """
    qtype = diagnosis_gt.get("question_type")
    if not text or HEDGE_RE.search(text):
        return NOT_ANSWERED
    if qtype == "yes_no":
        return _detect_yes_no_polarity(text, diagnosis_gt.get("topic") or "") or NOT_ANSWERED
    if qtype == "severity":
        return _detect_severity_compound(text) or NOT_ANSWERED
    return NOT_ANSWERED


def _question_topic(question: str) -> str:
    q = question.strip().lower().rstrip("?")
    for prefix in ("is there ", "is ", "what is the severity of ", "what is the "):
        if q.startswith(prefix):
            q = q[len(prefix) :]
            break
    q = re.sub(r"^(the )", "", q)
    return q.strip()


def _topic_keywords(topic: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) > 2]
    if not words:
        return [topic.lower()]
    return words[-2:] if len(words) >= 2 else words


def extract_report_ground_truth(question: str, report: str) -> dict[str, Any]:
    """
    Pull report sentence(s) that answer the EchoQA question.
    Full report is NOT the eval target — only the scoped finding.
    """
    if not report or not question:
        return {"sentences": [], "primary": None, "polarity": None, "topic": _question_topic(question)}

    topic = _question_topic(question)
    keywords = _topic_keywords(topic)
    sentences = [s.strip() for s in re.split(r"[.\n]+", report) if s.strip()]
    hits: list[str] = []

    for sent in sentences:
        sl = sent.lower()
        if all(kw in sl for kw in keywords):
            hits.append(sent.strip())

    if not hits:
        for sent in sentences:
            sl = sent.lower()
            if any(kw in sl for kw in keywords):
                hits.append(sent.strip())

    primary = hits[0] if hits else None
    return {
        "sentences": hits[:3],
        "primary": primary,
        "polarity": _sentence_polarity(primary),
        "topic": topic,
        "severity": _detect_severity(primary or ""),
        "numeric": _detect_numeric(primary or ""),
    }


def build_diagnosis_ground_truth(backend: dict[str, Any]) -> dict[str, Any]:
    """Ground truth for --diagnosis_gt from modality-specific oracle text + hidden question."""
    hidden = backend.get("hidden_eval") or {}
    oracle = backend.get("oracle") or {}
    modality = detect_modality(backend)
    question = hidden.get("question") or ""
    label = None
    report = ""

    if modality == "cxr":
        return build_cxr_diagnosis_ground_truth(backend)

    if modality == "ecg":
        return build_ecg_diagnosis_ground_truth(backend)

    report = oracle.get("echo_report") or ""
    extracted = extract_report_ground_truth(question, report)
    qtype = hidden.get("question_type")
    expected_label = normalize_echo_label(hidden.get("answer"), qtype)
    return {
        "case_id": backend.get("case_id"),
        "modality": modality,
        "question": question,
        "question_type": qtype,
        # Ground truth for yes_no / severity: the human EchoQA answer. The report
        # sentence below is kept for reference and for the leakage audit only.
        "expected_label": expected_label,
        "gt_source": "echoqa_answer" if expected_label else "report_rules",
        "structure": hidden.get("structure") or (backend.get("echo_encounter") or {}).get("structure"),
        "report_sentence": extracted.get("primary"),
        "report_sentences": extracted.get("sentences") or [],
        "topic": extracted.get("topic"),
        "report_polarity": extracted.get("polarity"),
        "report_severity": extracted.get("severity"),
        "report_numeric": extracted.get("numeric"),
        "label": None,
        "echoqa_answer": hidden.get("answer"),
        "correct_finding": backend.get("correct_finding"),
    }


def _sentence_polarity(sentence: str | None) -> str | None:
    if not sentence:
        return None
    s = sentence.lower()
    if re.search(
        r"\bno\b|\bnot present\b|\bwithout\b|\babsent\b|\bnot seen\b|is not present|not significant",
        s,
    ):
        return "no"
    if re.search(r"\b(is|are|shows|identified|present|moderate|severe|mild|increased|decreased)\b", s):
        return "yes"
    return None


def _detect_yes_no_polarity(text: str, topic: str) -> str | None:
    t = _normalize(text)
    topic_words = _topic_keywords(topic)

    if any(kw in t for kw in topic_words):
        if re.search(
            rf"(no|not|without|absent|free of)[\w\s]{{0,30}}({'|'.join(map(re.escape, topic_words))})",
            t,
        ):
            return "no"
        if re.search(
            rf"({'|'.join(map(re.escape, topic_words))})[\w\s]{{0,20}}(not present|absent)",
            t,
        ):
            return "no"
        for finding in ("stenosis", "regurgitation", "effusion", "prolapse"):
            if finding in topic and finding in t and not NEGATION_RE.search(t):
                return "yes"

    if any(w in topic for w in ("stenosis", "regurgitation", "prolapse", "effusion")):
        structure = "aortic" if "aortic" in topic else "mitral" if "mitral" in topic else None
        if structure and structure in t and VALVE_OK_RE.search(t):
            return "no"
        if structure and structure in t and NEGATION_RE.search(t):
            return "no"

    if re.match(r"^no\b", t):
        return "no"
    if re.match(r"^yes\b", t):
        return "yes"
    return None


def _detect_severity(text: str) -> str | None:
    t = _normalize(text)
    for level in SEVERITY_LEVELS:
        if re.search(rf"\b{re.escape(level)}\b", t):
            return level
    if re.search(r"\bseverely increased\b|\bseverely dilated\b", t):
        return "severe"
    if re.search(r"\bmoderately increased\b|\bmoderately dilated\b", t):
        return "moderate"
    if re.search(r"\bmildly increased\b|\bmildly dilated\b", t):
        return "mild"
    if re.search(r"\bnormal\b|\bwithin normal\b", t):
        return "normal"
    return None


def _detect_numeric(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%?", text)
    return float(m.group(1)) if m else None


def _submission_text(submission: dict[str, Any]) -> str:
    text = submission.get("finding") or submission.get("answer") or ""
    if submission.get("rationale"):
        text = f"{text} {submission['rationale']}"
    return text.strip()


def match_diagnosis_submission_rules(
    submission_text: str,
    diagnosis_gt: dict[str, Any],
) -> dict[str, Any]:
    """Rule-based match of physician text vs report-extracted ground truth."""
    qtype = diagnosis_gt.get("question_type") or "unknown"
    topic = diagnosis_gt.get("topic") or ""
    report_sentence = diagnosis_gt.get("report_sentence") or ""
    text = submission_text or ""

    result: dict[str, Any] = {
        "method": "rules",
        "report_ground_truth": report_sentence,
        "submitted_text": text,
        "question_type": qtype,
    }

    if not report_sentence:
        result["diagnosis_match"] = False
        result["reason"] = "No report sentence extracted for this question"
        return result

    if qtype == "yes_no":
        expected = diagnosis_gt.get("report_polarity") or _sentence_polarity(report_sentence)
        predicted = _detect_yes_no_polarity(text, topic)
        result["expected_polarity"] = expected
        result["predicted_polarity"] = predicted
        result["diagnosis_match"] = predicted == expected if (expected and predicted) else False
        result["reason"] = (
            f"polarity {predicted!r} vs report {expected!r}"
            if expected
            else "could not parse report polarity"
        )

    elif qtype == "severity":
        expected = diagnosis_gt.get("report_severity") or _detect_severity(report_sentence)
        predicted = _detect_severity(text)
        result["expected_severity"] = expected
        result["predicted_severity"] = predicted
        result["diagnosis_match"] = predicted == expected if (expected and predicted) else False
        result["reason"] = f"severity {predicted!r} vs report {expected!r}"

    elif qtype == "numeric":
        expected = diagnosis_gt.get("report_numeric")
        if expected is None:
            expected = _detect_numeric(report_sentence)
        predicted = _detect_numeric(text)
        result["expected_numeric"] = expected
        result["predicted_numeric"] = predicted
        if expected is not None and predicted is not None:
            tol = 5.0 if expected <= 100 else abs(expected) * 0.1
            result["diagnosis_match"] = abs(predicted - expected) <= tol
        else:
            result["diagnosis_match"] = False
        result["reason"] = f"numeric {predicted!r} vs report {expected!r}"

    elif qtype == "cxr_impression":
        # CXR rule matcher switched off: it ignores negation ("no pneumonia" counts as
        # pneumonia) and matches substrings ("consistent" -> stent). GREEN is the CXR
        # study metric. To switch it back on, uncomment the line below and delete the
        # disabled result after it.
        # return match_cxr_impression(text, report_sentence)
        result.update(
            {
                "method": "cxr_rules_disabled",
                "eval_target": "cxr_impression",
                "diagnosis_match": None,
                "reason": "CXR rule matcher disabled; use GREEN for the CXR study metric",
            }
        )
        return result

    elif qtype == "ecg_machine_report":
        # ECG rule matcher switched off: it ignores negation ("no LBBB" counts as LBBB),
        # reads "ABNORMAL ECG" / "probable normal variant" as a normal ECG, turns
        # "incomplete LBBB" into LBBB and "nonspecific T changes" into ischemia, and misses
        # many cart statements. GREEN is the ECG study metric. To switch it back on,
        # uncomment the line below and delete the disabled result after it.
        # return match_ecg_machine_report(text, report_sentence)
        result.update(
            {
                "method": "ecg_rules_disabled",
                "eval_target": "ecg_machine_report",
                "diagnosis_match": None,
                "reason": "ECG rule matcher disabled; use GREEN for the ECG study metric",
            }
        )
        return result

    else:
        rs, ts = _normalize(report_sentence), _normalize(text)
        result["diagnosis_match"] = rs in ts or ts in rs or _normalize(topic) in ts
        result["reason"] = "substring overlap fallback"

    return result


def match_echo_label(
    submission_text: str,
    diagnosis_gt: dict[str, Any],
) -> dict[str, Any]:
    """
    Echo yes_no / severity: read the answer the physician's text gives (rules), compare
    it with the EchoQA answer. not_answered counts as wrong (and is reported apart).
    """
    expected = diagnosis_gt["expected_label"]
    qtype = diagnosis_gt.get("question_type")
    text = submission_text or ""
    rule_label = rules_read_echo_answer(text, diagnosis_gt)
    result: dict[str, Any] = {
        "gt_source": "echoqa_answer",
        "expected_label": expected,
        "rule_label": rule_label,
        "rule_match": rule_label == expected,
        "report_ground_truth": diagnosis_gt.get("report_sentence"),
        "submitted_text": text,
        "question_type": qtype,
    }
    label = rule_label
    result["method"] = "rules_reader"
    result["predicted_label"] = label
    result["not_answered"] = label == NOT_ANSWERED
    result["diagnosis_match"] = label == expected
    if qtype == "severity":
        result["within_one_step"] = severity_within_one_step(label, expected)
    result["reason"] = f"read {label!r} vs EchoQA {expected!r}"
    return result


def _echo_label_summary(cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Metrics for echo cases scored against the EchoQA answer."""
    sub = [c for c in cases if c.get("submitted") and c.get("expected_label")]
    if not sub:
        return None

    def rate(xs: list[dict[str, Any]], key: str) -> float | None:
        return sum(1 for c in xs if c.get(key)) / len(xs) if xs else None

    yn = [c for c in sub if c.get("question_type") == "yes_no"]
    sev = [c for c in sub if c.get("question_type") == "severity"]
    recalls = {}
    for lab in YES_NO_LABELS:
        xs = [c for c in yn if c["expected_label"] == lab]
        recalls[lab] = {"n": len(xs), "recall": rate(xs, "diagnosis_match")}
    present = [r["recall"] for r in recalls.values() if r["recall"] is not None]
    out: dict[str, Any] = {
        "note": (
            "Ground truth = EchoQA answer. The physician's free text is read into a "
            "label (rules reader). not_answered counts as "
            "wrong in accuracy and is also reported as its own rate."
        ),
        "n": len(sub),
        "accuracy": rate(sub, "diagnosis_match"),
        "not_answered_rate": rate(sub, "not_answered"),
        "yes_no": {
            "n": len(yn),
            "accuracy": rate(yn, "diagnosis_match"),
            "balanced_accuracy": sum(present) / len(present) if present else None,
            "by_expected": recalls,
            "not_answered_rate": rate(yn, "not_answered"),
            "always_no_baseline": (
                sum(1 for c in yn if c["expected_label"] == "no") / len(yn) if yn else None
            ),
        },
        "severity": {
            "n": len(sev),
            "exact_accuracy": rate(sev, "diagnosis_match"),
            "within_one_step_accuracy": rate(sev, "within_one_step"),
            "not_answered_rate": rate(sev, "not_answered"),
        },
        "rule_reader_accuracy": rate(sub, "rule_match"),
    }
    return out


def _followup(record: dict[str, Any], kind: str) -> dict[str, Any] | None:
    """The record's post-diagnosis answer of this kind ('echoqa' / 'cxr_primary_dx' / 'ecg_primary_dx')."""
    fu = record.get("followup")
    if isinstance(fu, dict) and fu.get("kind") == kind:
        return fu
    if kind == "echoqa" and isinstance(record.get("echoqa"), dict):
        return record["echoqa"]  # early smoke-test files used this field name
    return None


def _score_primary_dx(
    records: list[dict[str, Any]],
    backend_index: dict[str, dict[str, Any]],
    *,
    kind: str,
    options: tuple[tuple[str, str], ...],
    group_for_letter: Any,
    primary_hidden_key: str,
    primary_validation_key: str,
    groups_validation_key: str,
    family: str,
) -> dict[str, Any] | None:
    """
    Score a primary-admission-diagnosis follow-up (CXR: pulmonary groups; ECG:
    cardiac groups), asked after the physician's diagnosis was recorded (context only).

    strict:  the chosen group is the admission's primary group (primary ICD).
    lenient: the chosen group is any group of this family coded for the admission.
    no_answer counts as wrong in both.
    """
    rows = [r for r in records if _followup(r, kind)]
    if not rows:
        return None
    per_case = []
    for r in rows:
        fu = _followup(r, kind)
        backend = backend_index.get(r.get("case_id", "")) or {}
        validation = backend.get("mimic_validation") or {}
        hidden = backend.get("hidden_eval") or {}
        primary = hidden.get(primary_hidden_key) or validation.get(primary_validation_key)
        all_groups = {
            g for g in str(validation.get(groups_validation_key) or "").split("|") if g
        } | ({primary} if primary else set())
        chosen = group_for_letter(fu.get("option"))
        per_case.append(
            {
                "case_id": r.get("case_id"),
                "status": fu.get("status"),
                "option": fu.get("option"),
                "chosen_group": chosen,
                "primary_group": primary,
                "admission_groups": sorted(all_groups),
                "strict_correct": bool(chosen) and chosen == primary,
                "lenient_correct": bool(chosen) and chosen in all_groups,
                "primary_icd_title": validation.get("primary_icd_title"),
                "rationale": fu.get("rationale"),
            }
        )

    n = len(per_case)
    by_group: dict[str, dict[str, Any]] = {}
    for key, _ in options:
        xs = [c for c in per_case if c["primary_group"] == key]
        if xs:
            by_group[key] = {
                "n": len(xs),
                "strict_correct": sum(1 for c in xs if c["strict_correct"]),
                # What the physician chose for this group's cases (confusion row).
                "chosen": dict(sorted(Counter(str(c["chosen_group"]) for c in xs).items())),
            }
    counts = [v["n"] for v in by_group.values()]
    return {
        "mode": kind,
        "note": (
            "Physician asked 'What is the primary diagnosis for this admission?' with the "
            f"{len(options)} cohort {family} groups as options, after its diagnosis was "
            f"recorded (context only). strict = admission's primary group; lenient = any "
            f"{family} group coded for the admission. no_answer counts as wrong."
        ),
        "n": n,
        "strict_accuracy": sum(1 for c in per_case if c["strict_correct"]) / n,
        "lenient_accuracy": sum(1 for c in per_case if c["lenient_correct"]) / n,
        "no_answer_rate": sum(1 for c in per_case if c["status"] != "answered") / n,
        "majority_baseline": max(counts) / n if counts else None,
        "by_primary_group": by_group,
        "per_case": per_case,
    }


def score_cxr_dx(
    records: list[dict[str, Any]],
    backend_index: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """CXR follow-up: primary admission diagnosis among the 9 pulmonary groups."""
    from encounter_core.eval.cxr_eval import CXR_DX_OPTIONS, cxr_dx_group_for_letter

    return _score_primary_dx(
        records, backend_index,
        kind="cxr_primary_dx", options=CXR_DX_OPTIONS,
        group_for_letter=cxr_dx_group_for_letter,
        primary_hidden_key="answer_primary_pulmonary_group",
        primary_validation_key="primary_pulmonary_group",
        groups_validation_key="pulmonary_groups", family="pulmonary",
    )


def score_ecg_dx(
    records: list[dict[str, Any]],
    backend_index: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """ECG follow-up: primary admission diagnosis among the 12 cardiac groups."""
    from encounter_core.eval.ecg_eval import ECG_DX_OPTIONS, ecg_dx_group_for_letter

    return _score_primary_dx(
        records, backend_index,
        kind="ecg_primary_dx", options=ECG_DX_OPTIONS,
        group_for_letter=ecg_dx_group_for_letter,
        primary_hidden_key="answer_primary_cardiac_group",
        primary_validation_key="primary_cardiac_group",
        groups_validation_key="cardiac_groups", family="cardiac",
    )


def score_echoqa(
    records: list[dict[str, Any]],
    backend_index: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Score the EchoQA follow-up (record['echoqa']): the physician's multiple-choice
    answer after the encounter vs hidden_eval.correct_option. No judge needed.
    """
    rows = [r for r in records if _followup(r, "echoqa")]
    if not rows:
        return None
    per_case = []
    for r in rows:
        eq = _followup(r, "echoqa")
        hidden = (backend_index.get(r.get("case_id", "")) or {}).get("hidden_eval") or {}
        qtype = hidden.get("question_type")
        correct_opt = str(hidden.get("correct_option") or "").strip().upper()[:1]
        options = dict(eq.get("options") or [])
        chosen = eq.get("option")
        expected = normalize_echo_label(hidden.get("answer"), qtype)
        predicted = normalize_echo_label(options.get(chosen), qtype) if chosen else None
        case: dict[str, Any] = {
            "case_id": r.get("case_id"),
            "question": eq.get("question"),
            "question_type": qtype,
            "status": eq.get("status"),
            "option": chosen,
            "answer_text": eq.get("answer_text"),
            "correct_option": correct_opt,
            "correct_answer": hidden.get("answer"),
            "correct": bool(chosen) and chosen == correct_opt,
            "expected_label": expected,
            "predicted_label": predicted,
            "rationale": eq.get("rationale"),
        }
        if qtype == "severity":
            case["within_one_step"] = severity_within_one_step(predicted, expected)
        per_case.append(case)

    def rate(xs: list[dict[str, Any]], key: str) -> float | None:
        return sum(1 for c in xs if c.get(key)) / len(xs) if xs else None

    yn = [c for c in per_case if c["question_type"] == "yes_no"]
    sev = [c for c in per_case if c["question_type"] == "severity"]
    by_expected = {}
    for lab in YES_NO_LABELS:
        xs = [c for c in yn if c["expected_label"] == lab]
        by_expected[lab] = {"n": len(xs), "recall": rate(xs, "correct")}
    present = [v["recall"] for v in by_expected.values() if v["recall"] is not None]
    out: dict[str, Any] = {
        "mode": "echoqa",
        "note": (
            "Physician asked the EchoQA multiple-choice question after its diagnosis "
            "was recorded (context only). Exact option match vs correct_option. "
            "no_answer counts as wrong."
        ),
        "n": len(per_case),
        "accuracy": rate(per_case, "correct"),
        "n_correct": sum(1 for c in per_case if c["correct"]),
        "no_answer_rate": (
            sum(1 for c in per_case if c["status"] != "answered") / len(per_case)
        ),
        "yes_no": {
            "n": len(yn),
            "accuracy": rate(yn, "correct"),
            "balanced_accuracy": sum(present) / len(present) if present else None,
            "by_expected": by_expected,
            "always_no_baseline": (
                sum(1 for c in yn if c["expected_label"] == "no") / len(yn) if yn else None
            ),
        },
        "severity": {
            "n": len(sev),
            "exact_accuracy": rate(sev, "correct"),
            "within_one_step_accuracy": rate(sev, "within_one_step"),
        },
        "per_case": per_case,
    }
    return out


def match_diagnosis_submission(
    submission_text: str,
    diagnosis_gt: dict[str, Any],
) -> dict[str, Any]:
    """Rule match of the final diagnosis against the study ground truth."""
    if diagnosis_gt.get("expected_label"):
        return match_echo_label(submission_text, diagnosis_gt)
    rules = match_diagnosis_submission_rules(submission_text, diagnosis_gt)
    rules["diagnosis_match"] = rules.get("diagnosis_match", False)
    return rules


def _predict_group_label(text: str, true_label: str | None, candidates: set[str]) -> str | None:
    t = _normalize(text)
    if true_label:
        needle = true_label.replace("_", " ").lower()
        if needle and needle in t:
            return true_label
        if true_label.lower().replace("_", "") in t.replace(" ", "").replace("_", ""):
            return true_label
    for lab in sorted(candidates, key=len, reverse=True):
        needle = lab.replace("_", " ").lower()
        if needle and needle in t:
            return lab
    return "unmatched"


def _classification_scores(y_true: list[str], y_pred: list[str]) -> dict[str, float | None]:
    if not y_true:
        return {"accuracy": None, "macro_f1": None, "weighted_f1": None}
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
    }


def _subset_accuracy(cases: list[dict[str, Any]]) -> dict[str, Any]:
    submitted = [c for c in cases if c.get("submitted")]
    # diagnosis_match None = not scored (e.g. CXR rules disabled); left out of accuracy.
    scored = [c for c in submitted if isinstance(c.get("diagnosis_match"), bool)]
    n_match = sum(1 for c in scored if c.get("diagnosis_match") is True)
    return {
        "n_cases": len(cases),
        "n_submitted": len(submitted),
        "n_scored": len(scored),
        "n_correct": n_match,
        "accuracy": n_match / len(scored) if scored else None,
    }


def score_diagnosis_gt(
    records: list[dict[str, Any]],
    backend_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Report-extracted GT scoring (--diagnosis_gt), rules only."""
    per_case = []
    for i, r in enumerate(records):
        case_id = r.get("case_id", "")
        backend = backend_index.get(case_id) or {}
        sub = r.get("submission") or {}
        text = _submission_text(sub) if sub else ""

        diagnosis_gt = build_diagnosis_ground_truth(backend)
        if r.get("submitted") and text:
            match = match_diagnosis_submission(text, diagnosis_gt)
        else:
            match = {"diagnosis_match": False, "reason": "not submitted"}

        routed_ok = None
        assigned = r.get("specialty")
        expected = r.get("expected_specialty")
        if assigned and expected:
            routed_ok = assigned == expected

        per_case.append(
            {
                "case_id": case_id,
                "submitted": r.get("submitted", False),
                "modality": diagnosis_gt.get("modality") or r.get("modality"),
                "specialty": assigned,
                "expected_specialty": expected,
                "routed_correctly": routed_ok,
                "diagnosis_match": match.get("diagnosis_match"),
                "method": match.get("method"),
                "rule_match": match.get("rule_match"),
                "llm_match": match.get("llm_match"),
                "llm_reason": match.get("llm_reason"),
                "match_reason": match.get("reason"),
                "submitted_text": text[:200],
                "_submitted_full": text,
                "report_ground_truth": diagnosis_gt.get("report_sentence"),
                "question": diagnosis_gt.get("question"),
                "question_type": diagnosis_gt.get("question_type"),
                "eval_target": diagnosis_gt.get("eval_target") or "report",
                "label_true": diagnosis_gt.get("label"),
                "label_pred": None,
                "primary_icd_code": diagnosis_gt.get("primary_icd_code"),
                "primary_icd_title": diagnosis_gt.get("primary_icd_title"),
            }
        )
        if diagnosis_gt.get("expected_label"):
            per_case[-1].update(
                {
                    "gt_source": "echoqa_answer",
                    "expected_label": diagnosis_gt["expected_label"],
                    "predicted_label": match.get("predicted_label", NOT_ANSWERED),
                    "rule_label": match.get("rule_label"),
                    "llm_label": match.get("llm_label"),
                    "llm_quote": match.get("llm_quote"),
                    "llm_quote_verbatim": match.get("llm_quote_verbatim"),
                    "judge_error": match.get("judge_error"),
                    "reader_agree": match.get("reader_agree"),
                    "not_answered": match.get("not_answered", True),
                    "within_one_step": match.get("within_one_step"),
                }
            )

    label_set = {str(c["label_true"]) for c in per_case if c.get("label_true")}
    if label_set:
        for c in per_case:
            if not c.get("label_true"):
                continue
            full = c.pop("_submitted_full", "") or c.get("submitted_text") or ""
            # Group is independent of study-report match (do not copy GT on a hit).
            mod = c.get("modality") or ""
            if mod == "cxr":
                c["label_pred"] = predict_pulmonary_group(full, label_set)
            elif mod == "ecg":
                c["label_pred"] = predict_cardiac_group(full, label_set)
            elif c.get("diagnosis_match"):
                c["label_pred"] = c["label_true"]
            else:
                c["label_pred"] = _predict_group_label(full, c.get("label_true"), label_set)
        for c in per_case:
            c.pop("_submitted_full", None)
    else:
        for c in per_case:
            c.pop("_submitted_full", None)

    sub_cases = [c for c in per_case if c["submitted"]]
    scored_cases = [c for c in sub_cases if isinstance(c.get("diagnosis_match"), bool)]
    n_match = sum(1 for c in scored_cases if c["diagnosis_match"] is True)

    labeled = [c for c in sub_cases if c.get("label_true")]
    group_scores = (
        _classification_scores(
            [str(c["label_true"]) for c in labeled],
            [str(c.get("label_pred") or "unmatched") for c in labeled],
        )
        if labeled
        else {"accuracy": None, "macro_f1": None, "weighted_f1": None}
    )

    routed_ok_cases = [c for c in sub_cases if c.get("routed_correctly") is True]
    routed_bad_cases = [c for c in sub_cases if c.get("routed_correctly") is False]

    cxr_labeled = [c for c in labeled if (c.get("modality") or "") == "cxr"]
    ecg_labeled = [c for c in labeled if (c.get("modality") or "") == "ecg"]
    pulmonary_group = (
        {
            "note": (
                "Secondary admission clinical group (primary_pulmonary_group / ICD "
                "family). Not CXR fidelity; not required as the physician output."
            ),
            "n_with_label": len(cxr_labeled),
            **_classification_scores(
                [str(c["label_true"]) for c in cxr_labeled],
                [str(c.get("label_pred") or "unmatched") for c in cxr_labeled],
            ),
        }
        if cxr_labeled
        else {
            "note": "No CXR pulmonary-group labels in this run.",
            "n_with_label": 0,
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
        }
    )
    cardiac_group = (
        {
            "note": (
                "Secondary admission clinical group (primary_cardiac_group / ICD "
                "family). Not ECG machine-report fidelity; not required as the "
                "physician output."
            ),
            "n_with_label": len(ecg_labeled),
            **_classification_scores(
                [str(c["label_true"]) for c in ecg_labeled],
                [str(c.get("label_pred") or "unmatched") for c in ecg_labeled],
            ),
        }
        if ecg_labeled
        else {
            "note": "No ECG cardiac-group labels in this run.",
            "n_with_label": 0,
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
        }
    )

    only_cxr = bool(cxr_labeled) and all((c.get("modality") or "") == "cxr" for c in labeled)
    only_ecg = bool(ecg_labeled) and all((c.get("modality") or "") == "ecg" for c in labeled)
    secondary = cardiac_group if only_ecg else pulmonary_group if only_cxr else None

    out: dict[str, Any] = {
        "mode": "diagnosis_gt",
        "primary_target": "study_report",
        "n_cases": len(records),
        "n_submitted": len(sub_cases),
        "n_scored": len(scored_cases),
        "accuracy": n_match / len(scored_cases) if scored_cases else None,
        "n_correct": n_match,
        "macro_f1": (
            secondary["macro_f1"] if secondary is not None else group_scores["macro_f1"]
        ),
        "weighted_f1": (
            secondary["weighted_f1"] if secondary is not None else group_scores["weighted_f1"]
        ),
        "group_accuracy": (
            secondary["accuracy"] if secondary is not None else group_scores["accuracy"]
        ),
        "n_with_group_label": len(labeled),
        "pulmonary_group": pulmonary_group,
        "cardiac_group": cardiac_group,
        "by_modality": {},
        "by_routing": {
            "correctly_routed": _subset_accuracy(routed_ok_cases),
            "misrouted": _subset_accuracy(routed_bad_cases),
        },
        "use_llm_judge": False,
        "per_case": per_case,
    }
    for mod in sorted({c.get("modality") or "unknown" for c in per_case}):
        out["by_modality"][mod] = _subset_accuracy(
            [c for c in per_case if (c.get("modality") or "unknown") == mod]
        )
    echo_labels = _echo_label_summary(per_case)
    if echo_labels is not None:
        out["echo_question"] = echo_labels
    return out
