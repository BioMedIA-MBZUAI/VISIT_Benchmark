"""Core physician encounter loop with tool execution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from encounter_core.datasets import study_spec
from encounter_core.runner.llm_client import (
    ChatClient,
    FatalAPIError,
    message_to_api,
    parse_fallback_tool_call,
    tool_result_message,
)
from encounter_core.runner.prompts import format_opening_user_message, format_physician_system
from encounter_core.tools.context import ToolContext
from encounter_core.tools.registry import EvalMode, execute_tool, get_tool_schemas

@dataclass
class EncounterResult:
    case_id: str
    physician_mode: str
    patient_mode: str
    vlm_backend: str
    eval_mode: str
    submitted: bool
    submission: dict[str, Any] | None
    modality: str = "echo"
    specialty: str = "cardiology"
    expected_specialty: str = "cardiology"
    route_mode: str = "oracle"
    routing: dict[str, Any] | None = None
    llm_model: str | None = None
    vlm_model: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    role_tool_log: list[dict[str, Any]] = field(default_factory=list)
    order_attempts: list[dict[str, Any]] = field(default_factory=list)
    tool_call_count: int = 0
    error: str | None = None
    token_usage: dict[str, Any] | None = None
    # Post-diagnosis multiple-choice answer (EchoQA for echo, primary dx for CXR).
    followup: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = self._base_dict()
        if self.followup is not None:
            out["followup"] = self.followup
        return out

    def _base_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "physician_mode": self.physician_mode,
            "patient_mode": self.patient_mode,
            "vlm_backend": self.vlm_backend,
            "vlm_model": self.vlm_model,
            "llm_model": self.llm_model,
            "eval_mode": self.eval_mode,
            "modality": self.modality,
            "specialty": self.specialty,
            "expected_specialty": self.expected_specialty,
            "route_mode": self.route_mode,
            "routing": self.routing,
            "submitted": self.submitted,
            "submission": self.submission,
            "transcript": self.transcript,
            "tool_log": self.tool_log,
            "role_tool_log": self.role_tool_log,
            "order_attempts": self.order_attempts,
            "tool_call_count": self.tool_call_count,
            "error": self.error,
            "token_usage": self.token_usage,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }


def _submit_tool_schemas(eval_mode: EvalMode, submit_tool: str) -> list[dict[str, Any]]:
    return [s for s in get_tool_schemas(eval_mode) if s["function"]["name"] == submit_tool]


def _fallback_finding_from_transcript(transcript: list[dict[str, Any]]) -> str:
    """Best-effort echo conclusion from the last substantive assistant message."""
    for entry in reversed(transcript):
        if entry.get("role") != "assistant":
            continue
        content = (entry.get("content") or "").strip()
        if content and len(content) > 20:
            return content[:500]
    return "Unable to determine a clinical finding from available data."


def _execute_tool_calls_from_message(
    ctx: ToolContext,
    msg_tool_calls: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
) -> None:
    assistant_record: dict[str, Any] = {
        "role": "assistant",
        "content": None,
        "tool_calls": msg_tool_calls,
    }
    messages.append(assistant_record)
    transcript.append(assistant_record)

    for tc in msg_tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            args = {}
        result = execute_tool(ctx, name, args)
        content = result.get("content", "")
        tool_msg = tool_result_message(tc.get("id", name), name, content)
        messages.append(tool_msg)
        transcript.append({"role": "tool", "name": name, "content": content})
        if ctx.state.submitted:
            break


def _force_final_submission(
    ctx: ToolContext,
    chat_client: ChatClient,
    messages: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    eval_mode: EvalMode,
    submit_tool: str,
) -> str | None:
    """Require submit_* on the final step; fallback to direct submit if the model refuses."""
    if ctx.state.submitted:
        return None

    prompt = (
        f"You have reached the maximum number of encounter steps. "
        f"You MUST call {submit_tool} now as your final and only action. "
        f"Summarize your conclusion from everything gathered so far."
    )
    if eval_mode == "diagnosis" and not ctx.state.study_read:
        prompt += " If you did not read the echo, state your best finding from other available data."

    messages.append({"role": "user", "content": prompt})
    transcript.append({"role": "user", "content": prompt})

    submit_schemas = _submit_tool_schemas(eval_mode, submit_tool)
    forced_choice: dict[str, Any] = {"type": "function", "function": {"name": submit_tool}}
    error: str | None = None

    try:
        msg = chat_client.chat(messages, tools=submit_schemas, tool_choice=forced_choice)
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        try:
            msg = chat_client.chat(messages, tools=submit_schemas)
        except Exception as exc2:  # noqa: BLE001
            msg = None
            error = str(exc2)

    if msg and msg.tool_calls:
        _execute_tool_calls_from_message(ctx, msg.tool_calls, messages, transcript)
        if ctx.state.submitted:
            return error

    if not ctx.state.submitted:
        finding = (msg.content if msg else "") or _fallback_finding_from_transcript(transcript)
        execute_tool(
            ctx,
            "submit_diagnosis",
            {
                "finding": finding.strip() or _fallback_finding_from_transcript(transcript),
                "rationale": "Auto-submitted at step limit.",
            },
        )
        transcript.append(
            {
                "role": "assistant",
                "tool_call": {
                    "name": "submit_diagnosis",
                    "arguments": {"finding": finding, "rationale": "Auto-submitted at step limit."},
                },
            }
        )

    return error


CUT_OFF_NOTE = "[My previous turn reached the output limit before I called a tool.]"
CUT_OFF_NUDGE = "Your last turn was cut off at the output limit. Keep your reasoning short and call a tool now."


def _nudge_message(ctx: ToolContext, eval_mode: EvalMode, submit_tool: str) -> str:
    spec = study_spec(ctx.modality)
    order_tool, read_tool = spec["order_tool"], spec["read_tool"]
    study = spec["study_name"]
    if ctx.state.study_read and not ctx.state.submitted:
        return (
            f"You have read the {study}. If you still need information, use ask_patient "
            f"or any chart tools you have not called yet. When ready, call {submit_tool} as "
            f"your final action to end the encounter. Do not call {order_tool} or {read_tool} again."
        )
    if ctx.state.study_ordered and not ctx.state.study_read:
        return f"The {study} is ordered. Call {read_tool} once, then submit your final finding."
    return (
        f"Continue the encounter using tools. When finished, {submit_tool} must be your "
        f"last action and ends the encounter. Chart tools and {study} tools ({order_tool}, "
        f"{read_tool}) can each be called only once — their results stay in this conversation."
    )


ECHOQA_TOOL = "answer_question"


def _echoqa_tool_schema(letters: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": ECHOQA_TOOL,
            "description": "Answer the question with the letter of one option.",
            "parameters": {
                "type": "object",
                "properties": {
                    "option": {
                        "type": "string",
                        "enum": letters,
                        "description": "Letter of the chosen option.",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Brief reasoning for the choice.",
                    },
                },
                "required": ["option", "rationale"],
            },
        },
    }


def echoqa_followup_prompt(question: str, options: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"{letter}) {text}" for letter, text in options)
    return (
        "The encounter is complete and your diagnosis has been recorded. "
        "Based on this encounter, answer the following question about the "
        "patient's case.\n\n"
        f"Question: {question}\n{lines}\n\n"
        f"Call {ECHOQA_TOOL} with the letter of one option and a brief rationale."
    )


def _close_dangling_tool_calls(messages: list[dict[str, Any]]) -> None:
    """
    The loop stops right after submit_*, so later tool calls in the same assistant
    turn have no result. APIs reject a follow-up turn while a call is unanswered.
    """
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                tc_id = tc.get("id")
                if tc_id and tc_id not in answered:
                    name = (tc.get("function") or {}).get("name", "")
                    messages.append(
                        tool_result_message(tc_id, name, "Not run: the encounter had ended.")
                    )
            break


def followup_spec(ctx: ToolContext) -> dict[str, Any] | None:
    """
    The post-diagnosis multiple-choice question for this case, or None.

    echo: the case's EchoQA question and options (dataset order).
    cxr:  "primary diagnosis for this admission" over the cohort's 9 pulmonary
          groups (fixed order, same for every case).
    ecg:  the same question over the cohort's 12 cardiac groups.
    """
    if ctx.modality == "echo":
        hidden = ctx.backend.get("hidden_eval") or {}
        question = (hidden.get("question") or "").strip()
        options = [(str(k), str(v)) for k, v in (hidden.get("options") or {}).items()]
        if not question or not options:
            return None
        return {"kind": "echoqa", "question": question,
                "question_type": hidden.get("question_type"), "options": options}
    if ctx.modality == "cxr":
        from encounter_core.eval.cxr_eval import CXR_DX_QUESTION, cxr_dx_letter_options

        return {"kind": "cxr_primary_dx", "question": CXR_DX_QUESTION,
                "question_type": "primary_dx", "options": cxr_dx_letter_options()}
    if ctx.modality == "ecg":
        from encounter_core.eval.ecg_eval import ECG_DX_QUESTION, ecg_dx_letter_options

        return {"kind": "ecg_primary_dx", "question": ECG_DX_QUESTION,
                "question_type": "primary_dx", "options": ecg_dx_letter_options()}
    return None


def run_followup_question(
    ctx: ToolContext,
    chat_client: ChatClient,
    messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Follow-up question; record["token_usage"] = tokens spent on it (both attempts)."""
    from encounter_core.runner.llm_client import usage_delta

    def snapshot() -> dict[str, Any]:
        u = getattr(chat_client, "token_usage", None)
        return dict(u) if isinstance(u, dict) else {}

    before = snapshot()
    try:
        record = _run_followup_question(ctx, chat_client, messages)
    finally:
        spent = usage_delta(snapshot(), before)
    if record is not None:
        record["token_usage"] = spent
    return record


def _run_followup_question(
    ctx: ToolContext,
    chat_client: ChatClient,
    messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Ask the physician one multiple-choice question after its diagnosis is recorded
    (EchoQA for echo, primary admission diagnosis for CXR and ECG; see followup_spec).

    Context only: the conversation so far plus the question; the one tool offered
    just records the answer. One retry if the model does not call the tool with a
    valid letter; after that the answer is None (never a default option). Fatal
    API errors propagate and stop the run.
    """
    spec = followup_spec(ctx)
    if spec is None:
        return None
    question, options = spec["question"], spec["options"]
    letters = [k for k, _ in options]
    prompt = echoqa_followup_prompt(question, options)
    record: dict[str, Any] = {
        "kind": spec["kind"],
        "question": question,
        "question_type": spec["question_type"],
        "options": options,
        "option": None,
        "answer_text": None,
        "rationale": None,
        "status": "no_answer",
        "attempts": 0,
        "messages": [{"role": "user", "content": prompt}],
        "error": None,
    }
    msgs = list(messages)
    _close_dangling_tool_calls(msgs)
    msgs.append({"role": "user", "content": prompt})
    schema = [_echoqa_tool_schema(letters)]

    for attempt in range(2):
        record["attempts"] = attempt + 1
        try:
            msg = chat_client.chat(msgs, tools=schema)
        except FatalAPIError:
            raise
        except Exception as exc:  # noqa: BLE001
            record["status"] = "error"
            record["error"] = str(exc)
            return record
        assistant = {"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls}
        record["messages"].append({k: v for k, v in assistant.items() if v})
        chosen = None
        # A tool call written as text in the model's own syntax counts (same fallback as
        # the main loop; added 2026-11-24 for GLM). A prose answer ("B) No") does not.
        calls = msg.tool_calls or parse_fallback_tool_call(msg.content or "") or []
        for tc in calls:
            fn = tc.get("function") or {}
            if fn.get("name") != ECHOQA_TOOL:
                continue
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except json.JSONDecodeError:
                args = {}
            opt = str(args.get("option") or "").strip().upper()[:1]
            if opt in letters:
                chosen = (opt, str(args.get("rationale") or "").strip() or None)
                break
        if chosen:
            record["option"], record["rationale"] = chosen
            record["answer_text"] = dict(options)[chosen[0]]
            record["status"] = "answered"
            return record
        if attempt == 0:
            if msg.tool_calls:
                msgs.append(assistant)
                for tc in msg.tool_calls:
                    name = (tc.get("function") or {}).get("name", "")
                    msgs.append(tool_result_message(tc.get("id", name), name, "Invalid answer."))
            else:
                msgs.append({"role": "assistant", "content": msg.content or ""})
            retry = (
                f"Please call {ECHOQA_TOOL} with exactly one option letter "
                f"({', '.join(letters)}) and a brief rationale."
            )
            msgs.append({"role": "user", "content": retry})
            record["messages"].append({"role": "user", "content": retry})
    return record


def _physician_system(ctx: ToolContext, eval_mode: EvalMode) -> str:
    opening = ctx.encounter.get("encounter_start") or {}
    return format_physician_system(
        opening,
        eval_mode=eval_mode,
        specialty=ctx.specialty,
        modality=ctx.modality,
        all_imaging_tools=ctx.all_imaging_tools,
    )


def _result_fields(ctx: ToolContext) -> dict[str, Any]:
    return {
        "modality": ctx.modality,
        "specialty": ctx.specialty,
        "expected_specialty": ctx.expected_specialty,
        "route_mode": ctx.route_mode,
        "routing": ctx.routing,
        "order_attempts": ctx.state.order_attempts,
        "tool_call_count": ctx.state.tool_call_count,
    }


def run_llm_encounter(
    ctx: ToolContext,
    chat_client: ChatClient,
    max_steps: int = 20,
    max_tool_calls: int = 20,
    *,
    llm_model: str | None = None,
    vlm_model: str | None = None,
) -> EncounterResult:
    eval_mode: EvalMode = ctx.eval_mode  # type: ignore[assignment]
    opening = ctx.encounter.get("encounter_start") or {}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _physician_system(ctx, eval_mode)},
        {"role": "user", "content": format_opening_user_message(opening)},
    ]
    submit_tool = "submit_diagnosis"
    transcript: list[dict[str, Any]] = list(messages)
    error: str | None = None

    for step in range(max_steps):
        if ctx.state.submitted:
            break

        # Enforce max tool calls limit
        if ctx.state.tool_call_count >= max_tool_calls:
            error = f"Exceeded maximum tool calls ({max_tool_calls})"
            force_error = _force_final_submission(
                ctx, chat_client, messages, transcript, eval_mode, submit_tool
            )
            if force_error and not error:
                error = force_error
            break

        if step == max_steps - 1:
            force_error = _force_final_submission(
                ctx, chat_client, messages, transcript, eval_mode, submit_tool
            )
            if force_error and not error:
                error = force_error
            break

        tools = get_tool_schemas(eval_mode, ctx)
        try:
            msg = chat_client.chat(messages, tools=tools)
        except Exception as exc:  # noqa: BLE001 — surface API failures in result
            error = str(exc)
            break

        if msg.tool_calls:
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": msg.tool_calls,
            }
            messages.append(assistant_record)
            transcript.append(assistant_record)

            for tc in msg.tool_calls:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}
                ctx.state.tool_call_count += 1
                try:
                    result = execute_tool(ctx, name, args)
                except Exception as exc:  # noqa: BLE001
                    result = {"content": f"Tool {name} failed: {exc}", "status": "error"}
                content = result.get("content", "")
                tool_msg = tool_result_message(tc.get("id", name), name, content)
                messages.append(tool_msg)
                transcript.append({"role": "tool", "name": name, "content": content})
                if ctx.state.submitted:
                    break
                # Check tool call limit after each call
                if ctx.state.tool_call_count >= max_tool_calls:
                    break
            continue

        content = msg.content or ""
        # A turn cut off at the output cap with no tool call is unfinished thinking.
        # Sending it back makes small models repeat the same loop until the context
        # window is full, so the conversation gets a short note instead. The saved
        # transcript keeps the full text, marked cut_off.
        if msg.finish_reason == "length":
            transcript.append({"role": "assistant", "content": content, "cut_off": True})
            messages.append({"role": "assistant", "content": CUT_OFF_NOTE})
            nudge = CUT_OFF_NUDGE + " " + _nudge_message(ctx, eval_mode, submit_tool)
            messages.append({"role": "user", "content": nudge})
            transcript.append({"role": "user", "content": nudge})
            continue
        fallback_calls = parse_fallback_tool_call(content)
        if fallback_calls:
            for tc in fallback_calls:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                args = json.loads(fn.get("arguments") or "{}")
                ctx.state.tool_call_count += 1
                result = execute_tool(ctx, name, args)
                transcript.append({"role": "assistant", "tool_call": {"name": name, "arguments": args}})
                transcript.append({"role": "tool", "name": name, "content": result.get("content", "")})
                messages.append(message_to_api("assistant", content))
                messages.append(tool_result_message(tc.get("id", name), name, result.get("content", "")))
                if ctx.state.submitted:
                    break
                if ctx.state.tool_call_count >= max_tool_calls:
                    break
            if ctx.state.submitted:
                break
            if ctx.state.tool_call_count >= max_tool_calls:
                break
            continue

        assistant_record = {"role": "assistant", "content": content}
        messages.append(assistant_record)
        transcript.append(assistant_record)

        if ctx.state.submitted:
            break

        nudge = _nudge_message(ctx, eval_mode, submit_tool)
        messages.append({"role": "user", "content": nudge})
        transcript.append({"role": "user", "content": nudge})

    if not ctx.state.submitted and error is None:
        force_error = _force_final_submission(
            ctx, chat_client, messages, transcript, eval_mode, submit_tool
        )
        if force_error and not error:
            error = force_error

    followup = None
    if ctx.followup_question and eval_mode == "diagnosis" and ctx.state.submitted:
        followup = run_followup_question(ctx, chat_client, messages)

    return EncounterResult(
        followup=followup,
        case_id=ctx.case_id,
        physician_mode="llm",
        patient_mode="llm" if ctx.patient_responder else "rule",
        vlm_backend="configured" if ctx.vlm_responder else "stub",
        vlm_model=vlm_model,
        llm_model=llm_model or chat_client.model,
        eval_mode=eval_mode,
        submitted=ctx.state.submitted,
        submission=ctx.state.submission,
        transcript=transcript,
        tool_log=ctx.state.tool_log,
        role_tool_log=ctx.state.role_tool_log,
        error=error,
        **_result_fields(ctx),
    )
