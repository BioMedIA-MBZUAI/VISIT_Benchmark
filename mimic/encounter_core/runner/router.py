"""Triage router: CC + opening, optional 1–2 patient questions, then specialty."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal

from encounter_core.runner.llm_client import ChatClient, parse_fallback_tool_call, tool_result_message
from encounter_core.tools.patient_tools import _default_patient_responder

Specialty = Literal["cardiology", "pulmonology"]
PatientResponder = Callable[[str, dict[str, Any]], str]

def _router_system(max_questions: int, *, disable_thinking: bool = False) -> str:
    n = max(0, int(max_questions))
    json_line = (
        'Final reply must be JSON only: '
        '{"specialty": "cardiology"|"pulmonology", "reason": "one short sentence"}'
    )
    if n == 0:
        ask_lines = "Do not interview the patient. " + json_line + "\n"
    else:
        ask_lines = (
            f"If unsure, ask the patient up to {n} questions via ask_patient to clarify. "
            "Ask one question per tool call. Use only what the patient knows.\n"
            f"After at most {n} answers (or immediately if the presentation is clearly one specialty), "
            + json_line
            + "\n"
        )
    prompt = (
        "You are an ED triage router. Choose the single best specialty: "
        "cardiology or pulmonology.\n"
        "You do NOT see imaging, ECG traces, labs, ICD codes, or the physician objective.\n"
        "You start with only the chief complaint and the patient's opening sentence. "
        + ask_lines
        + "If tools are unavailable, ask with a single line: ASK: <one question>\n"
    )
    return prompt + ("/no_think" if disable_thinking else "")

ASK_PATIENT_TOOL: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ask_patient",
            "description": (
                "Ask the patient one history question. They only know their own "
                "symptoms and background; they do not know test results or diagnoses."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "One plain-language question.",
                    }
                },
                "required": ["question"],
            },
        },
    }
]

_JSON_RE = re.compile(r"\{.*\}", re.S)
_SPEC_RE = re.compile(
    r'["\']?specialty["\']?\s*:\s*["\'](cardiology|pulmonology)["\']',
    re.I,
)
_WORD_SPEC_RE = re.compile(r"\b(cardiology|pulmonology)\b", re.I)
_ASK_LINE_RE = re.compile(r"(?im)^ASK:\s*(.+)$")


def router_user_message(encounter_start: dict[str, Any]) -> str:
    es = encounter_start or {}
    return (
        f"Chief complaint: {es.get('chief_complaint', 'unknown')}\n"
        f'Opening: "{es.get("opening_statement", "")}"'
    )


def parse_router_json(text: str) -> dict[str, Any]:
    raw = text or ""
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.S | re.I).strip()
    blobs: list[str] = []
    for src in (cleaned, raw):
        if not src:
            continue
        match = _JSON_RE.search(src)
        blobs.append(match.group(0) if match else src)
    data: dict[str, Any] = {}
    for blob in blobs:
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            data = parsed
            break
    specialty = str(data.get("specialty") or "").strip().lower()
    if specialty not in {"cardiology", "pulmonology"}:
        m = _SPEC_RE.search(cleaned) or _SPEC_RE.search(raw)
        if m:
            specialty = m.group(1).lower()
        else:
            hits = [h.lower() for h in _WORD_SPEC_RE.findall(cleaned or raw)]
            if len(set(hits)) == 1:
                specialty = hits[-1]
    if specialty not in {"cardiology", "pulmonology"}:
        preview = (cleaned or raw or "").replace("\n", " ")[:160]
        raise ValueError(f"unparsed router reply: {preview!r}")
    reason = str(data.get("reason") or "").strip()
    return {"specialty": specialty, "reason": reason}


def _extract_question(tool_call: dict[str, Any]) -> str:
    fn = tool_call.get("function") or {}
    raw_args = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        args = {}
    return str(args.get("question") or "").strip()


def _answer_patient(
    question: str,
    patient_private: dict[str, Any],
    patient_responder: PatientResponder | None,
) -> str:
    if not question:
        return "Please ask a specific question."
    responder = patient_responder or _default_patient_responder
    return responder(question, patient_private)


def run_router(
    chat_client: ChatClient,
    encounter_start: dict[str, Any],
    *,
    patient_private: dict[str, Any] | None = None,
    patient_responder: PatientResponder | None = None,
    max_questions: int = 2,
) -> dict[str, Any]:
    """
    LLM triage. Optional ask_patient turns (default 2), then JSON specialty.

    Does not use chart or imaging. Parse failures raise; caller maps to unparsed.
    """
    # The router follows the run's thinking setting (the preset's
    # chat_template_kwargs.enable_thinking): with thinking off, Qwen also gets /no_think;
    # with thinking on, nothing switches it off.
    preset_kwargs = (getattr(chat_client, "extra_body", None) or {}).get("chat_template_kwargs") or {}
    thinking_on = bool(preset_kwargs.get("enable_thinking"))
    qwen_no_think = "qwen" in chat_client.model.lower() and not thinking_on
    no_think = "\n/no_think" if qwen_no_think else ""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": _router_system(
                max_questions,
                disable_thinking=qwen_no_think,
            ),
        },
        {
            "role": "user",
            "content": router_user_message(encounter_start) + no_think,
        },
    ]
    interview: list[dict[str, str]] = []
    remaining = max(0, int(max_questions))
    last_raw = ""
    pp = patient_private or {}
    asked_for_json = False
    # JSON-constrained decoding only with thinking off: with thinking on, the reply is
    # parsed from free text (parse_router_json, with one "not valid JSON" retry), so the
    # grammar cannot interfere with the thinking.
    json_mode = not thinking_on

    def _chat(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Any:
        nonlocal json_mode
        extra: dict[str, Any] = {}
        if qwen_no_think:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        if json_mode and not tools:
            extra["response_format"] = {"type": "json_object"}
        try:
            return chat_client.chat(msgs, tools=tools, temperature=0.2, extra_body=extra)
        except RuntimeError as exc:
            if json_mode and "400" in str(exc):
                json_mode = False
                return chat_client.chat(
                    msgs,
                    tools=tools,
                    temperature=0.2,
                    extra_body=(
                        {"chat_template_kwargs": {"enable_thinking": False}}
                        if qwen_no_think
                        else None
                    ),
                )
            raise

    for _step in range(max(remaining, 0) + 4):
        tools = ASK_PATIENT_TOOL if remaining > 0 else None
        if remaining == 0 and interview and not asked_for_json:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You have used your patient questions. "
                        "Reply with JSON only (specialty and reason)."
                        + no_think
                    ),
                }
            )
            asked_for_json = True
        try:
            msg = _chat(messages, tools)
        except RuntimeError as exc:
            if tools and "tool" in str(exc).lower():
                tools = None
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool calling is not available. To interview the patient, "
                            "reply with one line: ASK: <question>. Otherwise JSON only."
                            + no_think
                        ),
                    }
                )
                msg = _chat(messages, None)
            else:
                raise
        last_raw = msg.content or ""
        calls = list(msg.tool_calls or [])
        if not calls and last_raw:
            calls = parse_fallback_tool_call(last_raw) or []

        ask_calls = [c for c in calls if (c.get("function") or {}).get("name") == "ask_patient"]
        if not ask_calls and remaining > 0:
            ask_m = _ASK_LINE_RE.search(last_raw or "")
            if ask_m:
                question = ask_m.group(1).strip()
                answer = _answer_patient(question, pp, patient_responder)
                interview.append({"question": question, "answer": answer})
                remaining -= 1
                messages.append({"role": "assistant", "content": last_raw})
                messages.append(
                    {"role": "user", "content": f"Patient: {answer}{no_think}"}
                )
                continue
        if ask_calls and remaining > 0:
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": ask_calls,
            }
            messages.append(assistant_record)
            for tc in ask_calls[:remaining]:
                question = _extract_question(tc)
                answer = _answer_patient(question, pp, patient_responder)
                interview.append({"question": question, "answer": answer})
                remaining -= 1
                messages.append(
                    tool_result_message(tc.get("id", "ask_patient"), "ask_patient", answer)
                )
            continue

        try:
            parsed = parse_router_json(last_raw)
            return {
                **parsed,
                "raw": last_raw,
                "mode": "llm",
                "interview": interview,
                "n_questions": len(interview),
            }
        except (ValueError, json.JSONDecodeError):
            messages.append({"role": "assistant", "content": last_raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That reply was not valid JSON. "
                        'Reply with JSON only: {"specialty": "cardiology" or "pulmonology", "reason": "one short sentence"} '
                        + no_think
                    ),
                }
            )
            continue

    parsed = parse_router_json(last_raw)
    return {
        **parsed,
        "raw": last_raw,
        "mode": "llm",
        "interview": interview,
        "n_questions": len(interview),
    }


def oracle_route(expected_specialty: Specialty) -> dict[str, Any]:
    return {
        "specialty": expected_specialty,
        "reason": "oracle route from case modality",
        "raw": None,
        "mode": "oracle",
        "interview": [],
        "n_questions": 0,
    }
