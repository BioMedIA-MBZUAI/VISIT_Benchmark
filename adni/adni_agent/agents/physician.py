"""Tool-using physician agent."""

from copy import deepcopy
from pathlib import Path

from adni_agent.llm_backend import (
    ChatMessage,
    ModelResponse,
    ToolCall,
    ToolCallingBackend,
    ToolDefinition,
    assistant_history_message,
    history_style,
    tool_history_message,
)

from adni_agent import glm_tool_fallback
from adni_agent.tools.definitions import ASK_PATIENT_DEFINITION
from adni_agent.tools.registry import ToolRegistry
from adni_agent.tools.reporting import (
    missing_report_fields,
    unexpected_report_fields,
)

from adni_agent.agents.patient import PatientAgent
from adni_agent.session import (
    EpisodeResult,
    InvalidActionLimitExceededError,
    MaxStepsExceededError,
    ProgressCallback,
    TraceEvent,
)
from adni_agent.session import CaseSession
from adni_agent.token_usage import usage_record
from adni_agent.agent_view import tool_result_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The prompt file, adni_agent/prompts/physician.txt; every run records the name.
DEFAULT_PHYSICIAN_PROMPT_VERSION = "physician"

# The first user message of every episode, sent after the system prompt.
PHYSICIAN_TASK = (
    "Assess the participant's current cognitive "
    "state using the available information. "
    "Interact with the patient when necessary, "
    "use the appropriate clinical tools, and "
    "finish by calling submit_report."
)


def load_physician_system_prompt(
    prompt_version: str = DEFAULT_PHYSICIAN_PROMPT_VERSION,
) -> str:
    """Load the physician system prompt; any other name is refused."""

    if prompt_version != DEFAULT_PHYSICIAN_PROMPT_VERSION:
        raise ValueError(
            f"Unknown physician prompt version {prompt_version!r}; expected "
            f"{DEFAULT_PHYSICIAN_PROMPT_VERSION}."
        )

    path = PROJECT_ROOT / "adni_agent" / "prompts" / f"{prompt_version}.txt"

    if not path.exists():
        raise FileNotFoundError(
            f"Physician prompt does not exist: {path}"
        )

    return path.read_text(
        encoding="utf-8"
    ).strip()


class InvalidToolArgumentsError(ValueError):
    """A tool call's arguments were not valid JSON or not a JSON object."""


FAILED_OUTPUT_KEYS = ("finish_reason", "text", "thinking", "raw_tool_calls")


def failed_output(output: dict | None) -> dict:
    """The model_error fields: what the failed call's response held, each
    None when nothing arrived (a timeout or HTTP error)."""

    output = output if isinstance(output, dict) else {}
    return {key: output.get(key) for key in FAILED_OUTPUT_KEYS}


def _trace_tool_call(call: ToolCall) -> dict:
    """One requested tool call for the trace.

    A call whose arguments could not be parsed also keeps the reason and the
    arguments as the server sent them.
    """

    record: dict = {
        "name": call.name,
        "arguments": call.arguments,
    }

    if call.arguments_error is not None:
        record["arguments_error"] = call.arguments_error
        record["raw_arguments"] = call.raw_arguments

    return record


class PhysicianAgent:
    """Physician agent that can ask questions or request tools."""

    def __init__(
        self,
        backend: ToolCallingBackend,
        model: str,
        tool_registry: ToolRegistry,
        task: str,
        prompt_version: str = DEFAULT_PHYSICIAN_PROMPT_VERSION,
        tool_call_repair: str | None = None,
    ) -> None:
        if not task.strip():
            raise ValueError(
                "Physician task cannot be empty."
            )

        self.backend = backend
        self.model = model
        self.tool_registry = tool_registry
        self._last_available_tool_names: list[str] = []
        self.submit_report_rejections = 0
        self.prompt_version = prompt_version
        # Token usage of the latest model call, for the trace only; never
        # added to the messages. None if the backend reports none.
        self.last_usage: dict | None = None
        # What the latest response held (adni_agent/llm_backend.returned_output),
        # for a model_error event only.
        self.last_output: dict | None = None
        # "glm" (config/models.json tool_call_repair): the GLM tool-call
        # repairs (adni_agent/glm_tool_fallback.py); None: none, nothing changes.
        self.tool_call_repair = tool_call_repair
        # The repairs of the latest response, per call, and the text they
        # were read from; for the trace only.
        self.last_tool_call_repairs: list[dict] = []
        self.last_tool_call_repair_source: str | None = None
        self._fallback_calls = 0
        self._call_index = 0

        system_prompt = load_physician_system_prompt(
            prompt_version
        )

        self._messages: list[ChatMessage] = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": task.strip(),
            },
        ]

    @property
    def messages(self) -> list[ChatMessage]:
        """Return a deep copy of physician message history."""

        return deepcopy(self._messages)

    @property
    def system_prompt(self) -> str:
        """Return the physician system prompt."""

        return self._messages[0]["content"]

    @property
    def last_available_tool_names(self) -> list[str]:
        """Return names from the latest backend tool list."""

        return list(self._last_available_tool_names)

    def _repair_glm_tags(self, response: ModelResponse, tools: list[ToolDefinition]) -> ModelResponse:
        """GLM's wrong tool-call tags, put right (adni_agent/glm_tool_fallback.py); content never changed.

        A call written as text (no tool_calls) is read as calls; a
        server-parsed call with {} arguments to a tool with required fields
        gets its pairs from the raw output. Anything else is left as it came.
        """

        response, records, source = glm_tool_fallback.apply(response, self._fallback_calls)

        if records:
            self._fallback_calls += len(response.tool_calls)
        else:
            response, records, source = glm_tool_fallback.repair_empty_arguments(
                response, tools, getattr(self.backend, "last_raw_output", None)
            )

        self.last_tool_call_repairs = records
        self.last_tool_call_repair_source = source
        return response

    def act(
        self,
        additional_tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        """Request the physician's next action."""

        tools = list(
            self.tool_registry.get_tool_definitions())

        if additional_tools:
            tools.extend(additional_tools)

        self._last_available_tool_names = [
            tool["function"]["name"]
            for tool in tools
        ]

        self.last_usage = None
        self.last_output = None
        self.last_tool_call_repairs = []
        self.last_tool_call_repair_source = None

        try:
            response = self.backend.generate_with_tools(
                model=self.model,
                messages=self._messages,
                tools=tools,
            )
        finally:
            # Kept even when the call fails after a response arrived.
            self.last_usage = getattr(self.backend, "last_usage", None)
            self.last_output = getattr(self.backend, "last_output", None)

        if self.tool_call_repair == "glm":
            response = self._repair_glm_tags(response, tools)

        has_content = bool(
            response.content
            and response.content.strip()
        )
        has_tool_calls = bool(response.tool_calls)

        if not has_content and not has_tool_calls:
            raise ValueError(
                "Physician backend returned no content "
                "and no tool calls."
            )

        # Thinking is not sent back to the model, to save context; it is
        # kept only in the trace. The message is written in the backend's
        # own history format (adni_agent/llm_backend.py).
        self._messages.append(
            assistant_history_message(
                response,
                history_style(self.backend),
            )
        )

        return response

    def add_patient_answer(self, answer: str) -> None:
        """Add the patient's answer to physician history."""

        cleaned_answer = answer.strip()

        if not cleaned_answer:
            raise ValueError(
                "Patient answer cannot be empty."
            )

        self._messages.append(
            {
                "role": "user",
                "content": cleaned_answer,
            }
        )

    def add_tool_result(
        self,
        tool_name: str,
        result: dict,
        tool_call_id: str | None = None,
    ) -> None:
        """Add an executed tool result to physician history.

        The content is the same text for every backend; tool_call_id names
        the call it answers where the backend's history format has ids.
        """

        if not tool_name.strip():
            raise ValueError(
                "Tool name cannot be empty."
            )

        self._messages.append(
            tool_history_message(
                tool_name,
                tool_result_text(result),
                history_style(self.backend),
                tool_call_id,
            )
        )

    def run_episode(
        self,
        session: CaseSession,
        patient_agent: PatientAgent,
        max_steps: int = 20,
        max_consecutive_invalid_actions: int = 3,
        progress_callback: ProgressCallback | None = None,
    ) -> EpisodeResult:
        """Interact with the patient and tools until report submission."""

        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        if max_consecutive_invalid_actions < 1:
            raise ValueError(
                "max_consecutive_invalid_actions must be at least 1."
            )

        def emit_progress(message: str) -> None:
            if progress_callback is None:
                return

            try:
                progress_callback(message)
            except Exception as error:
                raise RuntimeError(
                    "Progress callback failed."
                ) from error

        self.trace: list[TraceEvent] = []
        self.submit_report_rejections = 0
        self._call_index = 0
        self._fallback_calls = 0
        consecutive_invalid_actions = 0

        for step in range(1, max_steps + 1):
            step_prefix = f"Step {step}/{max_steps}"
            emit_progress(
                f"{step_prefix}: waiting for physician model..."
            )

            try:
                response = self.act(
                    additional_tools=[ASK_PATIENT_DEFINITION]
                )
            except Exception as error:
                # The failed call still counts; its usage, if any arrived,
                # and whatever the response held, recorded only: none of it
                # goes back to the model or into the history.
                self.trace.append(
                    TraceEvent(
                        step=step,
                        actor="physician",
                        action="model_error",
                        content={
                            "error_type": type(error).__name__,
                            **failed_output(self.last_output),
                        },
                        usage=self._usage_record(
                            "physician", step, self.last_usage
                        ),
                    )
                )
                emit_progress(
                    f"{step_prefix}: physician model failed "
                    f"with {type(error).__name__}."
                )
                raise

            emit_progress(
                f"{step_prefix}: physician response received."
            )

            self.trace.append(
                TraceEvent(
                    step=step,
                    actor="physician",
                    action="model_response",
                    content={
                        "text": response.content,
                        "thinking": response.thinking,
                        "tool_calls": [
                            _trace_tool_call(call)
                            for call in response.tool_calls
                        ],
                        "available_tools": (
                            self.last_available_tool_names
                        ),
                        # Only when a GLM tag repair applied.
                        **(
                            {"tool_call_repairs": self.last_tool_call_repairs,
                             "tool_call_repair_source": self.last_tool_call_repair_source}
                            if self.last_tool_call_repairs
                            else {}
                        ),
                    },
                    usage=self._usage_record(
                        "physician", step, self.last_usage
                    ),
                )
            )

            if len(response.tool_calls) > 1:
                consecutive_invalid_actions += 1
                tool_calls = [
                    {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                    for call in response.tool_calls
                ]
                feedback = (
                    "Your previous response requested multiple tools. "
                    "Exactly one tool call is allowed per turn. None "
                    "of the requested tools were executed. Call exactly "
                    "one tool in your next response."
                )

                for tool_call in response.tool_calls:
                    emit_progress(
                        f"{step_prefix}: physician requested "
                        f"{tool_call.name}."
                    )
                    self.add_tool_result(
                        tool_name=tool_call.name,
                        result={
                            "status": "error",
                            "tool_name": tool_call.name,
                            "error_type": (
                                "InvalidMultipleToolCalls"
                            ),
                            "message": feedback,
                        },
                        tool_call_id=tool_call.id,
                    )

                self.trace.append(
                    TraceEvent(
                        step=step,
                        actor="runtime",
                        action="invalid_multiple_tool_calls",
                        content={
                            "tool_calls": tool_calls,
                            "feedback": feedback,
                            "consecutive_invalid_actions": (
                                consecutive_invalid_actions
                            ),
                        },
                    )
                )

                for tool_call in response.tool_calls:
                    if tool_call.name == "submit_report":
                        self._record_submit_rejection(
                            step=step,
                            reason="multiple_tool_calls",
                            arguments=tool_call.arguments,
                        )

                self.add_runtime_feedback(feedback)
                emit_progress(
                    f"{step_prefix}: invalid multiple tool calls "
                    f"({consecutive_invalid_actions}/"
                    f"{max_consecutive_invalid_actions})."
                )

                if (
                    consecutive_invalid_actions
                    >= max_consecutive_invalid_actions
                ):
                    emit_progress(
                        f"{step_prefix}: episode failed because the "
                        "consecutive invalid-action limit was reached."
                    )
                    raise InvalidActionLimitExceededError(
                        "The physician returned an invalid action "
                        f"{consecutive_invalid_actions} consecutive "
                        "times."
                    )

                continue

            if response.tool_calls:
                valid_tool_call = False

                for tool_call in response.tool_calls:
                    emit_progress(
                        f"{step_prefix}: physician requested "
                        f"{tool_call.name}."
                    )

                    if session.terminated:
                        emit_progress(
                            f"{step_prefix}: episode failed because "
                            "a tool was requested after report "
                            "submission."
                        )
                        raise RuntimeError(
                            "A tool was requested after "
                            "report submission."
                        )

                    if tool_call.name == "ask_patient":
                        question = tool_call.arguments.get("question")

                        if isinstance(question, str):
                            question = question.strip()

                        if not isinstance(question, str) or not question:
                            result = {
                                "status": "error",
                                "tool_name": "ask_patient",
                                "message": (
                                    tool_call.arguments_error
                                    or "question must be a non-empty string."
                                ),
                            }
                            self.trace.append(
                                TraceEvent(
                                    step=step,
                                    actor="runtime",
                                    action="invalid_ask_patient",
                                    content={
                                        "arguments": tool_call.arguments,
                                        "feedback": result["message"],
                                    },
                                )
                            )
                        else:
                            session.record_tool_call("ask_patient")
                            emit_progress(
                                f"{step_prefix}: waiting for patient "
                                "model..."
                            )

                            try:
                                patient_answer = patient_agent.answer(
                                    question
                                )
                            except Exception as error:
                                emit_progress(
                                    f"{step_prefix}: patient model "
                                    f"failed with "
                                    f"{type(error).__name__}."
                                )
                                result = {
                                    "status": "error",
                                    "tool_name": "ask_patient",
                                    "question": question,
                                    "error_type": type(error).__name__,
                                    "message": (
                                        "The patient could not answer: "
                                        f"{error}"
                                    ),
                                }
                                self.trace.append(
                                    TraceEvent(
                                        step=step,
                                        actor="patient",
                                        action="answer_failed",
                                        content={
                                            "question": question,
                                            "error_type": (
                                                type(error).__name__
                                            ),
                                            "message": str(error),
                                        },
                                        usage=self._patient_usage(
                                            patient_agent, step
                                        ),
                                    )
                                )
                            else:
                                valid_tool_call = True
                                emit_progress(
                                    f"{step_prefix}: patient response "
                                    "received."
                                )

                                result = {
                                    "status": "success",
                                    "tool_name": "ask_patient",
                                    "question": question,
                                    "answer": patient_answer,
                                }

                                # The full answer and whether it hit the
                                # patient model's output limit.
                                self.trace.append(
                                    TraceEvent(
                                        step=step,
                                        actor="patient",
                                        action="answer",
                                        content={
                                            "question": question,
                                            "answer": patient_answer,
                                            "answer_truncated": getattr(
                                                patient_agent,
                                                "last_answer_truncated",
                                                None,
                                            ),
                                        },
                                        usage=self._patient_usage(
                                            patient_agent, step
                                        ),
                                    )
                                )

                        self.add_tool_result(
                            tool_name="ask_patient",
                            result=result,
                            tool_call_id=tool_call.id,
                        )

                        continue

                    registered_tool = (
                        tool_call.name in self.tool_registry.names
                    )
                    emit_progress(
                        f"{step_prefix}: executing "
                        f"{tool_call.name}..."
                    )
                    try:
                        # Arguments that were not valid JSON, or not an
                        # object, are handled like any other arguments a
                        # tool cannot take: an error result, tool not run.
                        if (
                            tool_call.arguments_error is not None
                            and registered_tool
                        ):
                            raise InvalidToolArgumentsError(
                                tool_call.arguments_error
                            )

                        result = self.tool_registry.execute(
                            tool_call.name,
                            tool_call.arguments,
                        )
                    except Exception as error:
                        result = {
                            "status": "error",
                            "tool_name": tool_call.name,
                            "error_type": type(error).__name__,
                            "message": str(error),
                        }

                    result_status = result.get("status", "unknown")
                    emit_progress(
                        f"{step_prefix}: {tool_call.name} completed "
                        f"with status={result_status}."
                    )

                    if (
                        registered_tool
                        and result.get("status")
                        not in {"error", "invalid_argument"}
                    ):
                        valid_tool_call = True

                    # Source detail is for the trace; the model gets result.
                    trace_detail = session.pop_trace_detail()
                    self.trace.append(
                        TraceEvent(
                            step=step,
                            actor="tool",
                            action=tool_call.name,
                            content=(
                                result
                                if trace_detail is None
                                else {
                                    **result,
                                    "trace_detail": trace_detail,
                                }
                            ),
                        )
                    )

                    self.add_tool_result(
                        tool_name=tool_call.name,
                        result=result,
                        tool_call_id=tool_call.id,
                    )

                    if (
                        tool_call.name == "submit_report"
                        and result.get("status") != "success"
                    ):
                        self._record_submit_rejection(
                            step=step,
                            reason="invalid_report",
                            arguments=tool_call.arguments,
                            result=result,
                        )
                        consecutive_invalid_actions += 1
                        emit_progress(
                            f"{step_prefix}: submit_report rejected "
                            f"({self.submit_report_rejections} this "
                            f"episode; {consecutive_invalid_actions}/"
                            f"{max_consecutive_invalid_actions} consecutive "
                            "invalid actions)."
                        )

                        if (
                            consecutive_invalid_actions
                            >= max_consecutive_invalid_actions
                        ):
                            emit_progress(
                                f"{step_prefix}: episode failed because the "
                                "consecutive invalid-action limit was "
                                "reached."
                            )
                            raise InvalidActionLimitExceededError(
                                "The physician returned an invalid action "
                                f"{consecutive_invalid_actions} consecutive "
                                "times."
                            )

                if valid_tool_call:
                    consecutive_invalid_actions = 0

                if session.terminated:
                    report = session.submitted_report

                    if report is None:
                        emit_progress(
                            f"{step_prefix}: episode failed because "
                            "the session terminated without a report."
                        )
                        raise RuntimeError(
                            "Session terminated without a report."
                        )

                    emit_progress(
                        "Report submitted successfully at "
                        f"step {step}."
                    )

                    return EpisodeResult(
                        report=report,
                        trace=list(self.trace),
                        steps=step,
                        submit_report_rejections=(
                            self.submit_report_rejections
                        ),
                    )

                continue

            if response.content:
                feedback = (
                    "Your previous response did not contain an "
                    "action. Do not narrate your plan or ask the "
                    "patient using ordinary text. You must call "
                    "ask_patient, call an available clinical tool, "
                    "or call submit_report."
                )

                self.trace.append(
                    TraceEvent(
                        step=step,
                        actor="runtime",
                        action="invalid_plain_text",
                        content={
                            "physician_text": response.content,
                            "feedback": feedback,
                        },
                    )
                )

                self.add_runtime_feedback(feedback)
                consecutive_invalid_actions += 1
                emit_progress(
                    f"{step_prefix}: invalid plain-text action "
                    f"({consecutive_invalid_actions}/"
                    f"{max_consecutive_invalid_actions})."
                )

                if (
                    consecutive_invalid_actions
                    >= max_consecutive_invalid_actions
                ):
                    emit_progress(
                        f"{step_prefix}: episode failed because the "
                        "consecutive invalid-action limit was reached."
                    )
                    raise InvalidActionLimitExceededError(
                        "The physician returned an invalid action "
                        f"{consecutive_invalid_actions} consecutive "
                        "times."
                    )

        emit_progress(
            "Episode failed because the maximum step limit "
            f"of {max_steps} was reached."
        )
        raise MaxStepsExceededError(
            f"The physician did not submit a report "
            f"within {max_steps} steps."
        )

    def _usage_record(
        self,
        agent: str,
        step: int,
        call: dict | None,
    ) -> dict:
        """Usage record of the next model call in this episode."""

        self._call_index += 1
        return usage_record(agent, step, self._call_index, call)

    def _patient_usage(
        self,
        patient_agent: PatientAgent,
        step: int,
    ) -> dict:
        return self._usage_record(
            "patient",
            step,
            getattr(patient_agent, "last_usage", None),
        )

    def _record_submit_rejection(
        self,
        step: int,
        reason: str,
        arguments: dict,
        result: dict | None = None,
    ) -> None:
        """Count one rejected submit_report call and log it in the trace."""

        self.submit_report_rejections += 1
        self.trace.append(
            TraceEvent(
                step=step,
                actor="runtime",
                action="submit_report_rejected",
                content={
                    "rejection_number": self.submit_report_rejections,
                    "reason": reason,
                    "missing_fields": missing_report_fields(arguments),
                    "unexpected_fields": unexpected_report_fields(arguments),
                    "invalid_fields": [
                        error["field"]
                        for error in (result or {}).get(
                            "validation_errors",
                            [],
                        )
                    ],
                    "arguments": arguments,
                },
            )
        )

    def add_runtime_feedback(
        self,
        feedback: str,
    ) -> None:
        """Add execution feedback to the physician context."""

        self._messages.append(
            {
                "role": "system",
                "content": feedback,
            }
        )
