"""
GREEN-like structured LLM evaluation for encounter diagnoses.

Compares physician free-text against an oracle report excerpt:
  echo — structure-scoped echo report
  cxr  — cleaned radiology impression
  ecg  — cleaned machine (cart) ECG interpretation

Scores finding-level match (polarity + severity) with partial credit — eval only.

Inspired by GREEN (Ostmeier et al., EMNLP Findings 2024): matched findings vs clinically
significant errors, with a bounded [0, 1] score.
"""

from __future__ import annotations

import json
import re
from typing import Any

from encounter_core.datasets import detect_modality
from encounter_core.eval.structure_report import build_structure_ground_truth
from encounter_core.runner.llm_client import ChatClient, build_chat_client, message_to_api

# Current output format: every miss says whether it is weak, every significant error
# says what kind it is. The score is then counted in code (see count_green_errors),
# the same way for echo, CXR and ECG.
_GREEN_JSON_SCHEMA = """
Finding fields:
- label: short clinical label
- polarity: "present" | "absent" | "not_stated"
- severity: "normal" | "mild" | "moderate" | "severe" | "mild_moderate" | "moderate_severe" | null

Match quality:
- "full": correct finding, polarity, and severity (or severity not applicable)
- "partial": correct finding and polarity but wrong severity by one step, OR correct severity but imprecise wording
- "none": not matched

Every reference finding goes in exactly one list: matched_findings or missed_findings.

Missed findings:
- weak: true only when the rules above call this reference finding weak / minor;
  otherwise false. When no rule above names weak findings, weak is always false.

Significant errors are things the physician STATED that are wrong. Each has a kind:
- "wrong_polarity": says present for a finding the reference calls absent, or the reverse
- "wrong_severity": severity off by 2+ levels
- "false_finding": a finding the reference does not support and that could change management
- "missed": a reference finding the physician left out. You may list it here as well,
  but it must also be in missed_findings; it is counted once, from missed_findings.
Insignificant errors: minor wording, omitted nuance, severity off by one step on a secondary detail.

understanding_tier (overall):
- "full": all reference findings fully matched, no significant errors
- "partial": at least one full/partial match on the target scope but misses or minor/significant severity gaps
- "wrong_topic": physician focuses on a different organ/system/finding than the reference
- "none": empty, non-clinical, or no relevant content

Reply with JSON only:
{
  "reference_findings": [{"label": str, "polarity": str, "severity": str|null}],
  "matched_findings": [{"label": str, "match_quality": "full"|"partial", "note": str}],
  "missed_findings": [{"label": str, "weak": bool, "note": str}],
  "significant_errors": [{"kind": "wrong_polarity"|"wrong_severity"|"false_finding"|"missed", "description": str}],
  "insignificant_errors": [{"description": str}],
  "understanding_tier": "full"|"partial"|"wrong_topic"|"none"
}"""

GREEN_ECHO_SYSTEM = """You are a clinical evaluator for echocardiogram findings.

You compare a physician's final diagnosis against a reference excerpt from the official echo report,
scoped to ONE cardiac structure (e.g. aortic valve, left ventricle, pericardium).

Your job:
1. List clinically relevant findings in the REFERENCE excerpt (polarity + severity when stated).
2. Compare the PHYSICIAN diagnosis to those findings.
3. Classify matches, misses, and errors.

Rules:
- Missing a reference finding is a significant error: list it in missed_findings
  with weak: false. No echo finding is weak.
""" + _GREEN_JSON_SCHEMA

GREEN_CXR_SYSTEM = """You are a clinical evaluator for chest radiograph findings.

You compare a physician's final diagnosis against the official radiology IMPRESSION
(not the admission ICD code, not the history).

Your job:
1. List clinically relevant findings in the REFERENCE impression (polarity + laterality/severity when stated).
2. Compare the PHYSICIAN diagnosis to those findings.
3. Classify matches, misses, and errors.

Rules for the reference:
- The physician saw only the current radiograph, never a prior one. Grade the CURRENT
  state a comparison describes, not the change: "unchanged rib fractures" = rib fractures
  present; "resolution of pneumothorax" = no pneumothorax; "new left lower lobe
  pneumonia" = left lower lobe pneumonia. A statement that is only about change
  ("no significant interval change") is not a finding.
- Recommendations and follow-up advice ("recommend CT", "correlate clinically",
  "repeat after treatment") are not findings.
- A hedged differential ("opacity may reflect atelectasis, though infection cannot be
  excluded") is ONE finding: the opacity at that location. The physician matches it
  by describing that opacity, or any of the named possibilities at that location.
- Missing any other reference finding is a significant error: list it in
  missed_findings with weak: false. No chest radiograph finding is weak.

Typical labels: pneumonia, pleural effusion, pulmonary edema, pneumothorax, atelectasis,
cardiomegaly, nodule/mass, fibrosis, device/line position, "no acute process".
""" + _GREEN_JSON_SCHEMA

GREEN_ECG_SYSTEM = """You are a clinical evaluator for electrocardiogram findings.

You compare a physician's final diagnosis against the cleaned machine (cart) ECG
interpretation (not the admission ICD code, not the history).

Your job:
1. List clinically relevant findings in the REFERENCE (rhythm, blocks, ischemia/infarct,
   hypertrophy, pacing, ST-T changes).
2. Compare the PHYSICIAN diagnosis to those findings.
3. Classify matches, misses, and errors.

Rules for the reference:
- Ignore cart boilerplate (age/sex unknown, unsuitable leads) and summary flags
  ("Abnormal ECG", "Borderline ECG"); they are not findings.
- Grade findings as stated: "incomplete LBBB" is not LBBB; "nonspecific T wave
  changes" is not ischemia.
- Weak statements are MINOR findings: findings the reference calls "nonspecific",
  "probable normal variant", "possible", or "borderline". Missing one is an
  insignificant error: list it in missed_findings with weak: true. Calling it
  normal / absent is also an insignificant error. It is a significant error only when
  the physician turns it into a definite, management-changing diagnosis (e.g. calling
  a nonspecific T wave change an acute STEMI).
- A hedge about cause or age does not weaken the finding: "inferior infarct - age
  undetermined" is an inferior infarct (the physician need not state its age);
  "ST-T changes may be due to myocardial ischemia" is an ST-T change finding.
- Missing any finding that is not a weak statement is a significant error: list it in
  missed_findings with weak: false.
- Statements about comparison with a prior tracing ("since last tracing", "no
  significant change") are not findings.
""" + _GREEN_JSON_SCHEMA

_STUDY_LABEL = {
    "echo": "echocardiogram (target cardiac structure)",
    "cxr": "chest radiograph impression",
    "ecg": "electrocardiogram interpretation",
}


def build_green_reference(backend: dict[str, Any]) -> dict[str, Any]:
    """Oracle excerpt used by GREEN: structure (echo), impression (CXR), machine report (ECG)."""
    modality = detect_modality(backend) or "echo"
    if modality == "cxr":
        from encounter_core.eval.cxr_eval import build_cxr_diagnosis_ground_truth

        gt = build_cxr_diagnosis_ground_truth(backend)
        return {
            "case_id": backend.get("case_id"),
            "modality": "cxr",
            "structure": "chest radiograph",
            "physician_objective": backend.get("physician_objective"),
            "structure_excerpt": gt.get("report_sentence") or "",
            "echoqa_question": gt.get("question"),
            "echoqa_answer": None,
        }
    if modality == "ecg":
        from encounter_core.eval.finding_match import build_diagnosis_ground_truth

        gt = build_diagnosis_ground_truth(backend)
        return {
            "case_id": backend.get("case_id"),
            "modality": "ecg",
            "structure": "electrocardiogram",
            "physician_objective": backend.get("physician_objective"),
            "structure_excerpt": gt.get("report_sentence") or "",
            "echoqa_question": gt.get("question"),
            "echoqa_answer": None,
        }
    echo_gt = build_structure_ground_truth(backend)
    echo_gt["modality"] = "echo"
    return echo_gt


def _green_system(modality: str) -> str:
    if modality == "cxr":
        return GREEN_CXR_SYSTEM
    if modality == "ecg":
        return GREEN_ECG_SYSTEM
    return GREEN_ECHO_SYSTEM


def compute_green_score(
    n_matched: float,
    n_significant_errors: int,
    n_reference_findings: int | None = None,
) -> float | None:
    """
    GREEN-style score in [0, 1].
    Partial matches count as 0.5 toward matched findings.

    Returns None only when there is genuinely nothing to score: no match, no
    significant error AND no reference findings. If the judge listed reference
    findings and the physician matched none of them, that is a miss and scores
    0.0 (it must not be dropped from the mean, which would reward off-topic answers).
    Callers that do not know the reference count (None) keep the old behaviour.
    """
    if n_matched <= 0 and n_significant_errors <= 0:
        if n_reference_findings is not None and n_reference_findings > 0:
            return 0.0
        return None
    if n_matched <= 0:
        return 0.0
    denom = n_matched + n_significant_errors
    return round(n_matched / denom, 4) if denom > 0 else 0.0


ERROR_KINDS = ("wrong_polarity", "wrong_severity", "false_finding", "missed")


def count_green_errors(parsed: dict[str, Any]) -> dict[str, Any]:
    """
    Count the errors that lower the GREEN score, the same way for every modality:

        errors = misses that are not weak + wrong statements (significant errors
                 whose kind is not "missed")

    So a miss counts once whether or not the judge also copied it into
    significant_errors, and a weak miss (ECG "nonspecific" / "possible" / ...) never
    counts. If any significant error has no valid kind (older judge output, or a judge
    that ignored the format), misses and wrong statements cannot be told apart; the
    count falls back to the larger of the two lists, which never double-counts.
    """
    missed = [m for m in parsed.get("missed_findings") or [] if isinstance(m, dict)]
    sig = parsed.get("significant_errors") or []
    n_weak = sum(1 for m in missed if m.get("weak") is True)
    n_missed_sig = len(missed) - n_weak
    typed = all(
        isinstance(e, dict) and str(e.get("kind") or "").lower() in ERROR_KINDS for e in sig
    )
    if typed:
        n_false = sum(1 for e in sig if str(e.get("kind")).lower() != "missed")
        n_errors = n_missed_sig + n_false
        rule = "typed"
    else:
        n_errors = max(len(sig), n_missed_sig)
        n_false = n_errors - n_missed_sig
        rule = "fallback_max"
    return {
        "n_errors_counted": n_errors,
        "n_missed_significant": n_missed_sig,
        "n_missed_weak": n_weak,
        "n_false_statements": n_false,
        "error_count_rule": rule,
    }


def _count_matched(parsed: dict[str, Any]) -> float:
    total = 0.0
    for item in parsed.get("matched_findings") or []:
        q = (item.get("match_quality") or "none").lower()
        if q == "full":
            total += 1.0
        elif q == "partial":
            total += 0.5
    return total


def _parse_judge_json(content: str) -> dict[str, Any]:
    content = (content or "").strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {
        "reference_findings": [],
        "matched_findings": [],
        "missed_findings": [],
        "significant_errors": [{"type": "parse_error", "description": "Could not parse judge JSON"}],
        "insignificant_errors": [],
        "understanding_tier": "none",
        "raw": content[:300],
    }


def green_echo_judge(
    submission_text: str,
    structure_gt: dict[str, Any],
    *,
    client: ChatClient | None = None,
    model: str = "",
    timeout: int = 300,
    system_prompt: str | None = None,
    include_objective: bool | None = None,
) -> dict[str, Any]:
    """
    Run GREEN-like LLM judge for one case.

    system_prompt / include_objective override the defaults (used to compare prompt
    versions). By default the "Physician objective" line is left out for CXR: it names
    the admission's ICD group, and the judge must grade against the impression only.

    Returns structured finding comparison + green_score + understanding_tier.
    """
    excerpt = structure_gt.get("structure_excerpt") or ""
    structure = structure_gt.get("structure") or ""
    modality = structure_gt.get("modality") or "echo"
    text = (submission_text or "").strip()
    study = _STUDY_LABEL.get(modality, "clinical report")

    if not excerpt:
        return {
            "method": "green",
            "green_score": None,
            "understanding_tier": "none",
            "reason": "No oracle reference excerpt for GREEN scoring",
            "structure": structure,
            "modality": modality,
        }
    if not text:
        return {
            "method": "green",
            "green_score": 0.0,
            "understanding_tier": "none",
            "reason": "Empty physician submission",
            "structure": structure,
            "modality": modality,
            "reference_excerpt": excerpt[:500],
        }

    chat = client or build_chat_client(model, timeout=timeout)
    if include_objective is None:
        # Echo keeps the objective (it names the structure). CXR and ECG objectives name
        # the admission's ICD group, which the judge should not see.
        include_objective = modality == "echo"
    objective_line = (
        f"Physician objective: {structure_gt.get('physician_objective') or '(not stated)'}\n"
        if include_objective
        else ""
    )
    user_prompt = (
        f"Target structure: {structure}\n"
        f"{objective_line}\n"
        f"REFERENCE excerpt (oracle report):\n{excerpt}\n\n"
        f"PHYSICIAN diagnosis:\n{text}\n\n"
        f"Evaluate whether the physician understands the {study} findings in the reference."
    )
    system = system_prompt or _green_system(modality)
    messages = [message_to_api("system", system), message_to_api("user", user_prompt)]
    msg = chat.chat(messages, tools=None, temperature=0.0)
    content, usage, from_cache = msg.content or "", msg.usage, False
    parsed = _parse_judge_json(content)
    if "raw" in parsed:
        # The judge's reply could not be read. Not a physician error: no score, and
        # the case shows up as unscored in the summary instead of as a zero.
        return {
            "method": "green",
            "green_score": None,
            "understanding_tier": "none",
            "error": "Could not parse judge JSON",
            "judge_raw": parsed["raw"],
            "structure": structure,
            "modality": modality,
            "token_usage": usage,
        }

    n_matched = _count_matched(parsed)
    errors = count_green_errors(parsed)
    n_ref = len(parsed.get("reference_findings") or [])
    green_score = compute_green_score(n_matched, errors["n_errors_counted"], n_ref)
    tier = parsed.get("understanding_tier") or "none"

    return {
        "method": "green",
        "green_score": green_score,
        "understanding_tier": tier,
        "n_matched": n_matched,
        **errors,
        "n_significant_errors": len(parsed.get("significant_errors") or []),
        "n_missed": len(parsed.get("missed_findings") or []),
        "n_reference_findings": len(parsed.get("reference_findings") or []),
        "reference_findings": parsed.get("reference_findings") or [],
        "matched_findings": parsed.get("matched_findings") or [],
        "missed_findings": parsed.get("missed_findings") or [],
        "significant_errors": parsed.get("significant_errors") or [],
        "insignificant_errors": parsed.get("insignificant_errors") or [],
        "structure": structure,
        "modality": modality,
        "reference_excerpt": excerpt[:800],
        "submitted_text": text[:400],
        "token_usage": usage,
        "from_cache": from_cache,
    }


def score_green_echo(
    records: list[dict[str, Any]],
    backend_index: dict[str, dict[str, Any]],
    *,
    judge_model: str,
    judge_timeout: int = 300,
) -> dict[str, Any]:
    """Aggregate GREEN-like scores of the physician's final diagnosis over a run."""
    judge = build_chat_client(judge_model, timeout=judge_timeout)
    per_case: list[dict[str, Any]] = []

    for i, r in enumerate(records):
        case_id = r.get("case_id", "")
        backend = backend_index.get(case_id) or {}
        sub = r.get("submission") or {}
        text = sub.get("finding") or sub.get("answer") or ""
        if sub.get("rationale"):
            text = f"{text} {sub['rationale']}"
        text = text.strip()
        has_text = bool(r.get("submitted") and text)
        if has_text:
            print(f"  GREEN [{i + 1}/{len(records)}] {case_id}...", flush=True)

        green_ref = build_green_reference(backend)
        if has_text:
            try:
                result = green_echo_judge(
                    text,
                    green_ref,
                    client=judge,
                    model=judge_model,
                    timeout=judge_timeout,
                )
            except RuntimeError as exc:
                result = {
                    "method": "green",
                    "green_score": None,
                    "understanding_tier": "none",
                    "error": str(exc),
                    "structure": green_ref.get("structure"),
                    "modality": green_ref.get("modality"),
                }
        else:
            result = {
                "method": "green",
                "green_score": None,
                "understanding_tier": "none",
                "reason": "not submitted",
                "structure": green_ref.get("structure"),
                "modality": green_ref.get("modality"),
            }

        per_case.append(
            {
                "case_id": case_id,
                "submitted": r.get("submitted", False),
                "modality": green_ref.get("modality"),
                "structure": green_ref.get("structure"),
                "reference_excerpt": (green_ref.get("structure_excerpt") or "")[:300],
                "echoqa_question": green_ref.get("echoqa_question"),
                "echoqa_answer": green_ref.get("echoqa_answer"),
                **result,
            }
        )

    return summarize_green(per_case, source="submission", judge_model=judge_model,
                           n_cases=len(records))


def summarize_green(
    per_case: list[dict[str, Any]], *, source: str, judge_model: str, n_cases: int
) -> dict[str, Any]:
    """Summary block of a GREEN pass from its per-case results (also used by
    fill_missing_green after it fills in unscored cases)."""
    submitted = [c for c in per_case if c.get("submitted")]
    scored = [c for c in submitted if c.get("green_score") is not None]
    tiers = [c.get("understanding_tier") for c in submitted if c.get("understanding_tier")]

    def _tier_rate(tier: str) -> float | None:
        if not submitted:
            return None
        return sum(1 for t in tiers if t == tier) / len(submitted)

    mean_green = (
        sum(c["green_score"] for c in scored) / len(scored) if scored else None
    )

    by_modality: dict[str, list[float]] = {}
    for c in scored:
        m = str(c.get("modality") or "unknown")
        by_modality.setdefault(m, []).append(float(c["green_score"]))
    by_modality_mean = {
        m: (sum(vals) / len(vals) if vals else None) for m, vals in by_modality.items()
    }

    # Judge cost for the whole run. Cases that errored before a reply have no usage.
    token_total: dict[str, int] = {}
    for c in per_case:
        for key, value in (c.get("token_usage") or {}).items():
            if isinstance(value, (int, float)):
                token_total[key] = token_total.get(key, 0) + int(value)
    token_total["judge_calls"] = sum(1 for c in per_case if c.get("token_usage"))

    return {
        "mode": "green",
        "source": source,
        "judge_model": judge_model,
        "judge_token_usage": token_total,
        "n_cases": n_cases,
        "n_submitted": len(submitted),
        "n_scored": len(scored),
        "mean_green_score": mean_green,
        "by_modality": by_modality_mean,
        "tier_full": _tier_rate("full"),
        "tier_partial": _tier_rate("partial"),
        "tier_wrong_topic": _tier_rate("wrong_topic"),
        "tier_none": _tier_rate("none"),
        "per_case": per_case,
    }
