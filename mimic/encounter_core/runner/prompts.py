"""Physician and patient prompts for the MIMIC encounters.

Modality-aware (echo / CXR / ECG).
"""

from __future__ import annotations

from typing import Any

from encounter_core.datasets import SPECIALTY_TITLES, study_spec


def format_physician_system(
    encounter_start: dict[str, Any],
    eval_mode: str = "diagnosis",
    *,
    specialty: str = "cardiology",
    modality: str = "echo",
    all_imaging_tools: bool = False,
) -> str:
    es = encounter_start
    spec = study_spec(modality)
    title = SPECIALTY_TITLES.get(specialty, "physician")
    study = spec["study_name"]
    order_tool = spec["order_tool"]
    read_tool = spec["read_tool"]
    noun = spec["study_noun"]

    if all_imaging_tools:
        conclusion = (
            "4. Conclusion — When you have enough evidence, call submit_diagnosis with "
            "your conclusion in clinical language (1–2 sentences): what the imaging "
            "study you read shows, interpreted in light of the history, chart data and labs.\n"
            "   submit_diagnosis MUST be your final action and ends the encounter. "
            "Do not call any other tools after it."
        )
    else:
        conclusion = (
            "4. Conclusion — When you have enough evidence, call submit_diagnosis with "
            "your conclusion in clinical language (1–2 sentences): what the "
            f"{study} shows, interpreted in light of the history, chart data and labs.\n"
            "   submit_diagnosis MUST be your final action and ends the encounter. "
            "Do not call any other tools after it."
        )

    # When all imaging tools are available, give broader instructions
    if all_imaging_tools:
        imaging_instructions = (
            "3. Imaging — You have access to multiple imaging modalities:\n"
            "   - order_echo / read_echo — echocardiogram (cardiac structure and function)\n"
            "   - order_cxr / read_cxr — chest radiograph (pulmonary and cardiac silhouette)\n"
            "   - order_ecg / read_ecg — electrocardiogram (rhythm, conduction, ischemia)\n"
            "   Choose the most clinically appropriate study based on the presentation. "
            "If a study is not available for this patient, you will be informed and can "
            "order a different study. Order one study, then read it before proceeding. "
            "Do not expect a written official report from these tools.\n"
        )
    else:
        imaging_instructions = (
            f"3. {study.capitalize()} — Call {order_tool} once, then {read_tool} once. "
            f"Use {read_tool} to review the {noun}. Do not expect a written official "
            f"machine or radiology report from this tool. After {read_tool}, proceed "
            f"to your final submission.\n"
        )

    base = (
        f"You are a {title} evaluating a hospitalized patient.\n"
        "Your task is to apply clinical reasoning: gather information, form a "
        "differential diagnosis, and reach a conclusion based on the evidence.\n\n"
        "At t=0 you only know the initial presentation below. All other "
        "information must come from tools or the patient's answers.\n\n"
        "Clinical reasoning approach:\n"
        "- Consider what conditions could explain the chief complaint\n"
        "- Gather history and data that would help differentiate between possibilities\n"
        "- Use imaging to confirm or rule out your clinical suspicion\n"
        "- Synthesize all findings to reach your final diagnosis\n\n"
        "Encounter workflow:\n"
        "1. History — Use ask_patient to interview the patient. Ask at most 1–2 "
        "questions per turn. Start with open-ended questions; follow with "
        "targeted questions for timing, severity, associated symptoms, and "
        "relevant background. Briefly explain what you are doing when you order "
        "tests or review records.\n"
        "2. Chart data — When helpful, use chart tools for context from before "
        "this admission: get_visit_context, access_history, get_medications, "
        "get_procedures, get_vitals; request_labs for laboratory results from this visit. Each chart tool "
        "returns pre-admission or presentation-safe data only and may be called "
        "at most once; results remain in the conversation.\n"
        f"{imaging_instructions}"
        f"{conclusion}\n\n"
        "Principles:\n"
        "- Be professional, patient-centered, and concise.\n"
        "- Do not invent symptoms, labs, or imaging findings not returned by tools.\n"
        "- Do not submit until you have ordered and read an appropriate imaging study.\n"
        "- Each chart and imaging tool may be called once per encounter; you may ask "
        "the patient several questions. If a tool returns '(Already retrieved earlier)' "
        "or similar, use the prior result — do NOT call it again.\n"
        "- If an imaging study is not available, try a different modality ONCE. "
        "Do not repeatedly order the same unavailable study.\n"
        "- Progress toward submission efficiently.\n"
        "- You may call multiple tools in one turn when efficient, but keep "
        "patient questions to 1–2 at a time.\n\n"
        f"Demographics: {es.get('demographics', 'unknown')}\n"
        f"Chief complaint: {es.get('chief_complaint', 'unknown')}\n"
    )
    # Echo: the referral question names the structure the study was requested for
    # (a realistic referral reason; the echo reader is told the same structure).
    # Not shown for CXR/ECG: their objective is built from the admission diagnosis
    # group, which is the answer to the follow-up question.
    if modality == "echo" and es.get("physician_objective"):
        base += f"Referral question: {es['physician_objective']}\n"

    return base


def format_opening_user_message(encounter_start: dict[str, Any]) -> str:
    es = encounter_start
    return (
        f'The patient says: "{es.get("opening_statement", "")}"\n'
        "Begin the encounter. Start with history taking or a brief introduction, "
        "then use tools as needed."
    )


def _patient_narrative(pp: dict[str, Any]) -> str:
    """The patient's HPI. A history_narrative_presentation field, if a case has one, is used
    instead; none of the paper's cases have it."""
    cut = pp.get("history_narrative_presentation")
    return cut if cut is not None else (pp.get("history_narrative") or "")


def _format_clinical_history_summary(patient_private: dict[str, Any]) -> str:
    """Assemble a single patient-facing history block (MIRA-style input)."""
    pp = patient_private
    symptoms = pp.get("symptoms") or {}
    secondary = symptoms.get("secondary") or []
    sections = [
        f"Primary symptom: {symptoms.get('primary', 'not specified')}",
        f"Other symptoms: {', '.join(secondary) if secondary else 'none noted'}",
        f"History of present illness: {_patient_narrative(pp)}",
        f"Past medical history: {pp.get('past_medical_history', '')}",
        f"Medications before this visit: {pp.get('medications', '')}",
        f"Procedures before this visit: {pp.get('procedures', '')}",
        f"Review of systems: {pp.get('review_of_systems', '')}",
        f"Social history: {pp.get('social_history', '')}",
    ]
    visit_context = pp.get("visit_context")
    if visit_context:
        sections.insert(1, f"Visit context: {visit_context}")
    return "\n".join(sections)


def format_patient_system(patient_private: dict[str, Any]) -> str:
    pp = patient_private
    primary = (pp.get("symptoms") or {}).get("primary") or "my main concern"
    visit_context = pp.get("visit_context") or "hospital evaluation"
    does_not_know = pp.get("does_not_know") or []
    unknown_topics = ", ".join(does_not_know) if does_not_know else (
        "echocardiogram results, chest radiograph results, ECG results, detailed lab numbers, final diagnosis"
    )
    clinical_history = _format_clinical_history_summary(pp)

    return (
        "You are simulating a hospitalized patient in a clinical encounter.\n"
        f"You came in for {visit_context}. Your main concern is {primary}.\n"
        "Below is your clinical history summary, derived from a real hospital stay.\n\n"
        "Roleplay rules:\n"
        "- Speak and behave like a real patient. Use first person and lay terms; "
        "avoid medical jargon unless repeating what your doctors told you.\n"
        "- Answer ONLY from the clinical history summary below. Do not invent "
        "symptoms, findings, medications, or test results.\n"
        "- If a symptom, medication detail, or fact is not in the summary, say you "
        "do not know or do not have that symptom.\n"
        "- Ignore placeholder tokens such as '___' in the summary.\n"
        "- For closed (yes/no or single-fact) questions, answer only what was asked.\n"
        "- For open questions, reply in 1–3 sentences; do not tell your entire history at once.\n"
        "- Treat the medication list in the summary as ground truth. If it says you "
        "take none, say you are not on regular medications. Include dose or frequency "
        "only when explicitly stated.\n"
        "- The summary may include chart language or events from later in the stay. "
        "You are at the early point of this encounter. Do NOT reveal imaging or ECG "
        "results, detailed lab values, procedures or treatments from this admission, "
        "or a final diagnosis unless the doctor has already told you in this conversation.\n"
        f"- Topics you do not know yet: {unknown_topics}.\n"
        "- Never mention multiple-choice options, benchmark tasks, or hidden evaluation goals.\n"
        "- During the encounter the doctor may order tests and share results with you; "
        "accept new information they provide.\n\n"
        f"Your clinical history summary:\n{clinical_history}\n"
    )
