"""Patient interview tool."""

from __future__ import annotations

import re
from typing import Any

from encounter_core.tools.context import ToolContext

_STUDY_LEAK = re.compile(
    r"\b(echo|echocardiogram|ultrasound|ef|ejection|stenosis|regurgitation|"
    r"mitral|aortic|tricuspid|pulmonary valve|pericardial effusion|"
    r"chest x-?ray|radiograph|cxr|electrocardiogram|\becg\b|\bekg\b)\b",
    re.I,
)
_LAB_LEAK = re.compile(r"\b(lab|blood test|creatinine|bnp|troponin|hemoglobin)\b", re.I)
_DX_LEAK = re.compile(r"\b(diagnosis|diagnosed|what do i have|what is wrong)\b", re.I)


def _default_patient_responder(question: str, patient_private: dict[str, Any]) -> str:
    """Rule-based fallback when no LLM patient agent is attached."""
    q = question.strip().lower()
    pp = patient_private

    if _STUDY_LEAK.search(q):
        return "No one has told me the test results yet."

    if _LAB_LEAK.search(q):
        return "I'm not sure about the exact numbers. Nobody explained those to me yet."

    if _DX_LEAK.search(q):
        return "I'm not sure — the doctors haven't told me a final diagnosis."

    if any(w in q for w in ("chief complaint", "why are you here", "what brings you", "main problem")):
        primary = (pp.get("symptoms") or {}).get("primary") or "I'm here because I've been feeling unwell."
        return primary

    if any(w in q for w in ("history", "when did", "how long", "started", "symptom", "feel", "happening")):
        from encounter_core.runner.prompts import _patient_narrative

        return _patient_narrative(pp) or "I've been having the symptoms I came in for."

    if any(w in q for w in ("past medical", "pmh", "medical history", "conditions", "prior")):
        return pp.get("past_medical_history") or "I don't remember all my past conditions."

    if any(w in q for w in ("medication", "medicine", "pill", "drug", "take anything")):
        return pp.get("medications") or "I'm not sure about all my medications."

    if any(w in q for w in ("procedure", "surgery", "operation")):
        note_proc = pp.get("procedures_from_admission_note")
        proc = pp.get("procedures") or ""
        if note_proc and "this admission" in q:
            return note_proc
        return proc or "I don't remember any procedures."

    if any(w in q for w in ("social", "smok", "drink", "alcohol", "work")):
        return pp.get("social_history") or "I haven't discussed that in detail."

    if any(w in q for w in ("review of systems", "ros", "chest pain", "shortness of breath", "swelling")):
        return pp.get("review_of_systems") or "I'll answer as best I can from what I remember."

    secondary = (pp.get("symptoms") or {}).get("secondary") or []
    if secondary:
        primary = (pp.get("symptoms") or {}).get("primary", "how I have been feeling")
        return (
            f"My main concern is {primary}. "
            f"I've also noticed: {', '.join(secondary[:3])}."
        )
    return "I'm not sure how to answer that. Could you ask differently?"


def ask_patient(ctx: ToolContext, question: str, **_kwargs: Any) -> dict[str, Any]:
    if not question or not question.strip():
        return {"content": "Please provide a question for the patient.", "status": "error"}

    pp = ctx.patient_private
    responder = ctx.patient_responder or _default_patient_responder
    answer = responder(question.strip(), pp)
    return {
        "content": answer,
        "question": question.strip(),
        "status": "answered",
        "responder": "llm" if ctx.patient_responder else "rule_stub",
    }
