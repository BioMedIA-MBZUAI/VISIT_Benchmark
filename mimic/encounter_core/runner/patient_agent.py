"""Patient agent for ask_patient tool."""

from __future__ import annotations

from typing import Any, Callable

from encounter_core.runner.llm_client import ChatClient, message_to_api
from encounter_core.runner.prompts import format_patient_system
from encounter_core.tools.patient_tools import _default_patient_responder

PatientResponder = Callable[[str, dict[str, Any]], str]


def build_patient_responder(
    patient_private: dict[str, Any],
    mode: str = "rule",
    chat_client: ChatClient | None = None,
) -> PatientResponder:
    if mode == "rule":
        return lambda q, _pp: _default_patient_responder(q, patient_private)

    if mode == "llm":
        if chat_client is None:
            raise ValueError("chat_client required for patient mode=llm")
        system = format_patient_system(patient_private)
        history: list[dict[str, Any]] = [message_to_api("system", system)]

        def _llm_respond(question: str, _pp: dict[str, Any]) -> str:
            history.append(message_to_api("user", question))
            msg = chat_client.chat(history, tools=None, temperature=0.3)
            answer = (msg.content or "").strip() or "I'm not sure."
            history.append(message_to_api("assistant", answer))
            return answer

        return _llm_respond

    raise ValueError(f"Unknown patient mode: {mode!r}")
