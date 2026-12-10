"""Runtime context for physician tools during an encounter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from encounter_core.datasets import Modality, Specialty, detect_modality, expected_specialty

PatientResponder = Callable[[str, dict[str, Any]], str]
VlmResponder = Callable[[str, dict[str, Any]], str]


@dataclass
class EncounterState:
    """Mutable per-encounter flags."""

    study_ordered: bool = False
    study_read: bool = False
    echo_ordered: bool = False
    echo_read: bool = False
    cxr_ordered: bool = False
    cxr_read: bool = False
    ecg_ordered: bool = False
    ecg_read: bool = False
    submitted: bool = False
    submission: dict[str, Any] | None = None
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    tool_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    role_tool_log: list[dict[str, Any]] = field(default_factory=list)
    # Track ordering attempts when all imaging tools are available
    order_attempts: list[dict[str, Any]] = field(default_factory=list)
    # Total tool calls counter
    tool_call_count: int = 0

    def mark_ordered(self, modality: str = "echo") -> None:
        self.study_ordered = True
        if modality == "echo":
            self.echo_ordered = True
        elif modality == "cxr":
            self.cxr_ordered = True
        elif modality == "ecg":
            self.ecg_ordered = True

    def mark_read(self, modality: str = "echo") -> None:
        self.study_read = True
        if modality == "echo":
            self.echo_read = True
        elif modality == "cxr":
            self.cxr_read = True
        elif modality == "ecg":
            self.ecg_read = True

    def log_order_attempt(self, modality: str, available: bool) -> None:
        self.order_attempts.append({"modality": modality, "available": available})


@dataclass
class ToolContext:
    """
    Backend + encounter records and optional agent callbacks.

    backend: full case bundle (mimic_snapshot, imaging encounter, hidden_eval, …)
    encounter: encounter_start + patient_private
    """

    backend: dict[str, Any]
    encounter: dict[str, Any]
    eval_mode: str = "diagnosis"
    modality: Modality = "echo"
    specialty: Specialty = "cardiology"
    expected_specialty: Specialty = "cardiology"
    route_mode: str = "oracle"
    routing: dict[str, Any] | None = None
    state: EncounterState = field(default_factory=EncounterState)
    patient_responder: PatientResponder | None = None
    vlm_responder: VlmResponder | None = None
    vlm_backend: str = "stub"
    # Echo only: tell the vision reader which structure the question is about
    # (MIMICEchoQA `structure`). False = the reader gets no structure hint.
    echo_structure_hint: bool = True
    # Diagnosis mode: after submit_diagnosis, ask the physician one multiple-choice
    # question (echo: EchoQA; CXR/ECG: primary admission diagnosis), context only.
    followup_question: bool = False

    def __post_init__(self) -> None:
        self.modality = detect_modality(self.backend)
        self.expected_specialty = expected_specialty(self.backend, self.modality)

    @property
    def all_imaging_tools(self) -> bool:
        """When routing is LLM-based, specialist gets all imaging tools and must choose."""
        return self.route_mode == "llm"

    @property
    def case_id(self) -> str:
        return self.backend["case_id"]

    @property
    def patient_private(self) -> dict[str, Any]:
        return self.encounter.get("patient_private") or {}

    def log_tool(self, name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        self.state.tool_log.append({"tool": name, "args": args, "result": result})

    def log_role_tool(
        self,
        role: str,
        name: str,
        args: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        self.state.role_tool_log.append(
            {"role": role, "tool": name, "args": args, "result": result}
        )
