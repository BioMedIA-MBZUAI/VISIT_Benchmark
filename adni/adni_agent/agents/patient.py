"""Restricted patient agent."""

from pathlib import Path

from adni_agent.llm_backend import ChatBackend, ChatMessage
from adni_agent.schemas import PatientVisibleData
from adni_agent.session import CaseSession


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIRECTORY = PROJECT_ROOT / "adni_agent" / "prompts"

# The prompt file, adni_agent/prompts/patient.txt; every run records the name.
DEFAULT_PATIENT_PROMPT_VERSION = "patient"

# Recorded in every run as patient_ecog: the patient always knows its ECog-Pt
# answers, as in the paper's runs.
PATIENT_ECOG = "on"

# Shown in place of {ecog_items} when the case has none.
ECOG_NOT_RECORDED = "(nothing recorded)"

# Shown in place of {education} when the case has no years of education.
EDUCATION_NOT_RECORDED = "not recorded"


def patient_prompt_path(prompt_version: str) -> Path:
    """Return the patient prompt file; any other name is refused."""

    if prompt_version != DEFAULT_PATIENT_PROMPT_VERSION:
        raise ValueError(
            f"Unknown patient prompt version {prompt_version!r}; expected "
            f"{DEFAULT_PATIENT_PROMPT_VERSION}."
        )

    path = PROMPTS_DIRECTORY / f"{prompt_version}.txt"

    if not path.exists():
        raise FileNotFoundError(
            f"Patient prompt does not exist: {path}"
        )

    return path


def render_ecog_items(items: list[str]) -> str:
    """One "- " line per item, or one fixed line if none."""

    return "\n".join(f"- {line}" for line in items or [ECOG_NOT_RECORDED])


def patient_prompt_template(prompt_version: str) -> str:
    """The template that is rendered: the prompt file as it is."""

    return patient_prompt_path(prompt_version).read_text(encoding="utf-8")


def render_education(education_years: int | None) -> str:
    if education_years is None:
        return EDUCATION_NOT_RECORDED

    return str(education_years)


def build_patient_system_prompt(
    patient: PatientVisibleData,
    prompt_version: str = DEFAULT_PATIENT_PROMPT_VERSION,
) -> str:
    """Load the patient prompt and insert permitted information."""

    template = patient_prompt_template(prompt_version)

    return template.format(
        age=int(patient.age),
        sex=patient.sex,
        education=render_education(patient.education_years),
        ecog_items=render_ecog_items(patient.ecog_items),
    ).strip()


class PatientAgent:
    """Patient agent restricted to age, sex, education and ECog-Pt answers."""

    def __init__(
        self,
        patient: PatientVisibleData,
        backend: ChatBackend,
        model: str,
        prompt_version: str = DEFAULT_PATIENT_PROMPT_VERSION,
    ) -> None:
        self.patient = patient.model_copy(deep=True)
        self.backend = backend
        self.model = model
        self.prompt_version = prompt_version
        # Whether the latest answer hit the output limit; None if unknown.
        self.last_answer_truncated: bool | None = None
        # Token usage of the latest model call, for the trace only; None if
        # the backend reports none.
        self.last_usage: dict | None = None

        system_prompt = build_patient_system_prompt(
            patient=self.patient,
            prompt_version=prompt_version,
        )

        self._messages: list[ChatMessage] = [
            {
                "role": "system",
                "content": system_prompt,
            }
        ]

    @classmethod
    def from_session(
        cls,
        session: CaseSession,
        backend: ChatBackend,
        model: str,
        prompt_version: str = DEFAULT_PATIENT_PROMPT_VERSION,
    ) -> "PatientAgent":
        """Create an agent using only patient-visible session data."""

        patient_context = session.get_patient_context()

        return cls(
            patient=patient_context,
            backend=backend,
            model=model,
            prompt_version=prompt_version,
        )

    @property
    def messages(self) -> list[ChatMessage]:
        """Return a copy of the patient conversation."""

        return [
            message.copy()
            for message in self._messages
        ]

    @property
    def system_prompt(self) -> str:
        """Return the rendered system prompt."""

        return self._messages[0]["content"]

    def answer(self, physician_question: str) -> str:
        """Answer one physician question."""

        question = physician_question.strip()

        if not question:
            raise ValueError(
                "Physician question cannot be empty."
            )

        self._messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        self.last_usage = None

        try:
            response = self.backend.generate(
                model=self.model,
                messages=self.messages,
            ).strip()
        finally:
            # Kept even when the call fails after a response arrived.
            self.last_usage = getattr(self.backend, "last_usage", None)

        done_reason = getattr(self.backend, "last_done_reason", None)
        self.last_answer_truncated = (
            done_reason == "length" if done_reason is not None else None
        )

        if not response:
            raise ValueError(
                "Patient backend returned an empty response."
            )

        self._messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

        return response