import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adni_agent.agents.patient import (
    DEFAULT_PATIENT_PROMPT_VERSION,
    PATIENT_ECOG,
    PatientAgent,
    patient_prompt_template,
)
from adni_agent.agents.physician import (
    DEFAULT_PHYSICIAN_PROMPT_VERSION,
    PHYSICIAN_TASK,
    PhysicianAgent,
)
from adni_agent.session import trace_event_dict
from adni_agent.masking import (
    MASK_PRESETS,
    mask_settings,
)
from adni_agent.tools.definitions import ASK_PATIENT_DEFINITION
from adni_agent.backend_settings import (
    MIN_THINKING_MAX_TOKENS,
    BackendSettings,
    add_backend_arguments,
    check_max_tokens,
    resolve_backend,
    thinking_request,
)
from adni_agent.openai_backend import OpenAICompatibleBackend, OpenAITimeoutError
from adni_agent.sampling import (
    resolve_sampling,
    sampling_text,
)
from adni_agent.mri_model import (
    DEFAULT_MRI_MODEL,
    MRI_LABELS,
    MRI_MODEL_SETTINGS,
    run_threshold_record,
)
from adni_agent.progression_model import (
    CURRENT_ONLY,
    DEFAULT_PROGRESSION_MODEL,
    PROGRESSION_MODEL_SETTINGS,
    run_bundle_record,
)
from adni_agent.run_metadata import (
    ALLOW_UNCOMMITTED_FLAG,
    RunStartError,
    output_folder_problem,
    start_metadata,
)
from adni_agent.session import CaseSession
from adni_agent.token_usage import episode_token_usage
from adni_agent.tools.registry import ToolRegistry
from scripts.model_registry import (
    CLIENT_BUDGET_MIN_ANSWER_TOKENS,
    ClientThinkingBudgetBackend,
    ReasoningInContentBackend,
    RunModels,
    SystemAsUserBackend,
    SystemWordBackend,
    add_registry_arguments,
    resolve_run_models,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASE_PATH = (
    PROJECT_ROOT
    / "sample_data"
    / "cases"
    / "sample_001.json"
)

# Episode traces go under $ADNI_WORK_DIR/runs. Without ADNI_WORK_DIR the default is
# adni/work/runs (git-ignored), which only the synthetic sample cases may use.
RUNS_DIRECTORY = Path(os.environ.get("ADNI_WORK_DIR") or PROJECT_ROOT / "work") / "runs"
PROMPTS_DIRECTORY = PROJECT_ROOT / "adni_agent" / "prompts"

MAX_STEPS = 20

# Sampling (temperature, top_p, top_k) of both agents: adni_agent/sampling.py.
# The paper's patient cap (room for every ECog-Pt item in one answer).
DEFAULT_PATIENT_NUM_PREDICT = 2048

# The paper's physician cap; thinking tokens count toward it.
DEFAULT_PHYSICIAN_NUM_PREDICT = 16384
# The paper's seed and physician thinking setting.
DEFAULT_SEED = 7
DEFAULT_PHYSICIAN_THINK = "on"

# --physician-think values and the think option each one sends.
PHYSICIAN_THINK_SETTINGS: dict[str, bool | str] = {
    "off": False,
    "on": True,
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
}


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the local-runner command-line parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Run one physician-patient episode against an "
            "OpenAI-compatible server such as vLLM (config/run_settings.json)."
        ),
    )
    parser.add_argument(
        "--case-path",
        type=Path,
        default=CASE_PATH,
        help=(
            "Normalized case JSON path "
            f"(default: {CASE_PATH})"
        ),
    )
    parser.add_argument(
        "--trace-output-dir",
        type=Path,
        default=RUNS_DIRECTORY,
        help=(
            "Folder for the episode trace (the saved episode record), outside the repository "
            "unless the case is in sample_data/ "
            f"(default: {RUNS_DIRECTORY})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Seed sent to both models (default: %(default)s, the paper's seed)."
        ),
    )
    parser.add_argument(
        "--patient-max-tokens",
        dest="patient_num_predict",
        metavar="PATIENT_MAX_TOKENS",
        type=int,
        default=DEFAULT_PATIENT_NUM_PREDICT,
        help=(
            "Maximum tokens in one patient answer (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--physician-think",
        choices=tuple(PHYSICIAN_THINK_SETTINGS),
        default=DEFAULT_PHYSICIAN_THINK,
        help=(
            "Physician reasoning, sent as thinking_control (or the registry "
            "model's setting) says; the patient never thinks "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--physician-max-tokens",
        dest="physician_num_predict",
        metavar="PHYSICIAN_MAX_TOKENS",
        type=int,
        default=DEFAULT_PHYSICIAN_NUM_PREDICT,
        help=(
            "Maximum tokens in one physician response, thinking included "
            "(default: %(default)s)."
        ),
    )
    # --base-url, --model, --timeout-s, --thinking-control, --max-context
    # (adni_agent/backend_settings.py).
    add_backend_arguments(parser)
    # --model-key (scripts/model_registry.py, config/models.json).
    add_registry_arguments(parser)
    parser.add_argument(
        "--mask",
        choices=MASK_PRESETS,
        default="none",
        help=(
            "Ablation: no_criteria removes MMSE, CDR and Logical Memory from "
            "get_cognitive_assessments and get_prior_visits. The case file and "
            "the patient are unchanged (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--mri-model",
        choices=MRI_MODEL_SETTINGS,
        default=DEFAULT_MRI_MODEL,
        help=(
            "Offer diagnose_from_mri (the stored Qiu et al. 2022 MRI-model "
            "result). off removes the tool and the mri_model line of "
            "check_data_availability (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--progression-model",
        choices=PROGRESSION_MODEL_SETTINGS,
        default=DEFAULT_PROGRESSION_MODEL,
        help=(
            "Offer predict_progression (the stored Zhang et al. 2025 L2C-FNN "
            "result). off removes the tool and the progression_model line of "
            "check_data_availability (default: %(default)s)."
        ),
    )
    parser.add_argument(
        ALLOW_UNCOMMITTED_FLAG,
        action="store_true",
        help=(
            "Development only: run although tracked files have uncommitted "
            "changes. The run JSON then records code_uncommitted. Without it "
            "the runner refuses to start on such a tree."
        ),
    )
    return parser


def parse_arguments(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    """Parse local-runner arguments for CLI and deterministic tests."""

    return build_argument_parser().parse_args(arguments)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_metadata(
    physician_prompt: str,
    patient_prompt: str,
) -> dict[str, Any]:
    """Names and SHA-256 hashes of the prompt files and ask_patient tool.

    ask_patient_description is the name of the physician prompt whose wording
    the tool uses, as the paper's runs recorded it.

    The tool is hashed as canonical JSON (sorted keys, no spaces) of the
    definition the physician is sent. patient_template is the patient file
    as it is rendered, before case values go in.
    """

    tool_json = json.dumps(ASK_PATIENT_DEFINITION, sort_keys=True, separators=(",", ":"))

    return {
        "ask_patient_description": physician_prompt,
        "prompt_sha256": {
            "physician_prompt": hashlib.sha256(
                (PROMPTS_DIRECTORY / f"{physician_prompt}.txt").read_bytes()
            ).hexdigest(),
            "patient_prompt": hashlib.sha256(
                (PROMPTS_DIRECTORY / f"{patient_prompt}.txt").read_bytes()
            ).hexdigest(),
            "patient_template": sha256_text(
                patient_prompt_template(patient_prompt)
            ),
            "ask_patient_definition": sha256_text(tool_json),
        },
    }


def print_progress(message: str) -> None:
    """Print one episode progress update immediately."""

    print(message, flush=True)


def create_openai_backends(
    settings: BackendSettings,
    sampling: dict[str, dict[str, Any]],
    patient_num_predict: int,
    physician_think: str,
    physician_num_predict: int,
    seed: int | None = None,
    transport: Any | None = None,
) -> tuple[OpenAICompatibleBackend, OpenAICompatibleBackend]:
    """Patient and physician backends for an OpenAI-compatible server.

    Raises RunStartError, before any request, for an output cap below the
    reasoning minimum or a thinking setting the control cannot send. The patient's thinking is always off (sent as off where
    the control can say so). num_predict is sent as max_tokens; no context
    length is sent.
    """

    openai = settings.openai
    check_max_tokens(openai.thinking_control, physician_num_predict, patient_num_predict)
    physician_thinking = thinking_request(openai.thinking_control, physician_think, "physician")
    patient_thinking = thinking_request(openai.thinking_control, "off", "patient")
    shared = {
        "base_url": openai.base_url,
        "timeout_seconds": openai.timeout_s,
        "seed": seed,
        "max_context": openai.max_context,
        "transport": transport,
    }
    patient_backend = OpenAICompatibleBackend(
        **shared,
        **{field: sampling["patient"][field] for field in ("temperature", "top_p", "top_k")},
        max_tokens=patient_num_predict,
        thinking_fields=patient_thinking,
    )
    physician_backend = OpenAICompatibleBackend(
        **shared,
        **{field: sampling["physician"][field] for field in ("temperature", "top_p", "top_k")},
        max_tokens=physician_num_predict,
        thinking_fields=physician_thinking,
    )
    return patient_backend, physician_backend


def create_registry_backends(
    models: RunModels,
    sampling: dict[str, dict[str, Any]],
    patient_num_predict: int,
    physician_think: str,
    physician_num_predict: int,
    seed: int | None = None,
    transport: Any | None = None,
) -> tuple[Any, Any]:
    """Patient and physician backends for registry models (config/models.json).

    The same requests as create_openai_backends (the URL, served name and
    thinking control come from the entry), with three per-model rules: a
    model without thinking refuses --physician-think other than off and sends
    no thinking field; the patient's output cap needs the reasoning minimum
    only when the model can think and its control cannot switch that off;
    and a model that refuses
    mid-conversation system messages gets the physician's runtime feedback
    with the user role (scripts/model_registry.SystemAsUserBackend). A
    model with system_prompt_thinking gets its /think or /no_think word
    appended to each agent's system prompt (SystemWordBackend). A
    model with a thinking_budget gets its budget fields on the physician's
    requests when the physician thinks (ModelEntry.physician_thinking_fields).
    A model with a client_thinking_budget gets it enforced by the client on
    the physician's requests when the physician thinks
    (ClientThinkingBudgetBackend). A model with tool_call_repair "glm" gets
    logprobs asked for on the physician's requests (the raw output the GLM
    tool-call repairs read; adni_agent/glm_tool_fallback.py). A model with
    reasoning_effort_levels gets chat_template_kwargs reasoning_effort on
    each agent's requests: the physician's level per --physician-think, the
    patient's the "off" level (ModelEntry.reasoning_effort_fields).
    """

    physician, patient = models.physician, models.patient

    if physician.entry.thinking_supported is False and physician_think != "off":
        raise RunStartError(
            f"model {physician.entry.key} has no thinking (config/models.json); run it with "
            f"--physician-think off, not {physician_think}."
        )

    patient_can_think = patient.entry.thinking_supported is not False
    check_max_tokens(
        physician.settings.openai.thinking_control,
        physician_num_predict,
        # Only the physician's cap is checked here; the patient's below.
        MIN_THINKING_MAX_TOKENS,
    )

    if (
        patient_can_think
        and patient_num_predict < MIN_THINKING_MAX_TOKENS
        # A request field or a system-prompt word (system_prompt_thinking).
        and not patient.entry.thinking_can_be_switched_off
    ):
        raise RunStartError(
            f"--patient-max-tokens {patient_num_predict} is below {MIN_THINKING_MAX_TOKENS} and the "
            f"model {patient.entry.key} can think with thinking_control "
            f"{patient.settings.openai.thinking_control}, which cannot switch it off, so the whole "
            f"cap could go to reasoning. Pass --patient-max-tokens {MIN_THINKING_MAX_TOKENS} or more."
        )

    # A thinking_budget (config/models.json) adds its fields when the
    # physician thinks; the patient's thinking stays off, without a budget.
    physician_thinking = physician.entry.physician_thinking_fields(
        thinking_request(physician.settings.openai.thinking_control, physician_think, "physician"),
        physician_think,
    )
    # reasoning_effort_levels (config/models.json, thinking_control none, so
    # nothing else is sent): the physician's level per its setting.
    physician_thinking = {**physician_thinking, **physician.entry.reasoning_effort_fields(physician_think)}

    if "thinking_token_budget" in physician_thinking and physician_num_predict <= physician_thinking[
        "thinking_token_budget"
    ]:
        raise RunStartError(
            f"--physician-max-tokens {physician_num_predict} leaves no room for the answer after the "
            f"thinking budget of {physician.entry.key} ({physician_thinking['thinking_token_budget']} "
            "tokens with the margin): raise it."
        )

    client_budget = physician.entry.client_thinking_budget if physician_think != "off" else None

    if client_budget is not None and physician_num_predict < client_budget + CLIENT_BUDGET_MIN_ANSWER_TOKENS:
        raise RunStartError(
            f"--physician-max-tokens {physician_num_predict} leaves no room for the answer after the client "
            f"thinking budget of {physician.entry.key} ({client_budget} tokens; at least "
            f"{CLIENT_BUDGET_MIN_ANSWER_TOKENS} more are needed): raise it."
        )

    patient_thinking = thinking_request(patient.settings.openai.thinking_control, "off", "patient")
    # With reasoning_effort_levels the patient always gets the "off" level.
    patient_thinking = {**patient_thinking, **patient.entry.reasoning_effort_fields("off")}

    def backend(agent_model: Any, agent: str, max_tokens: int, thinking: dict[str, Any]) -> Any:
        openai = agent_model.settings.openai
        return OpenAICompatibleBackend(
            base_url=openai.base_url,
            timeout_seconds=openai.timeout_s,
            seed=seed,
            max_context=openai.max_context,
            transport=transport,
            **{field: sampling[agent][field] for field in ("temperature", "top_p", "top_k")},
            max_tokens=max_tokens,
            thinking_fields=thinking,
            # Only for the GLM tool-call repairs: logprobs give the raw output.
            **({"raw_output": True}
               if agent == "physician" and agent_model.entry.tool_call_repair == "glm" else {}),
        )

    patient_backend = backend(patient, "patient", patient_num_predict, patient_thinking)
    physician_backend = backend(physician, "physician", physician_num_predict, physician_thinking)

    # A client thinking budget: innermost, so that it sends the messages as
    # sent and sees the server's responses as they came.
    if client_budget is not None:
        physician_backend = ClientThinkingBudgetBackend(physician_backend, client_budget)

    # Reasoning inside content (reasoning_in_content keep): recorded as the
    # trace's thinking, the content (and so the history) unchanged. First,
    # so that it sees the server's response as it came.
    if physician.entry.reasoning_in_content == "keep" and physician_think != "off":
        physician_backend = ReasoningInContentBackend(physician_backend, physician.entry.served_name)

    # Only the physician gets system messages after the first one.
    if physician.entry.mid_conversation_system_allowed is False:
        physician_backend = SystemAsUserBackend(physician_backend)

    # A model switched by a word in the system prompt (/think, /no_think):
    # the physician's per its setting, the patient's always off.
    if physician.entry.system_prompt_thinking is not None:
        physician_backend = SystemWordBackend(physician_backend, physician.entry.system_prompt_word(physician_think))

    if patient.entry.system_prompt_thinking is not None:
        patient_backend = SystemWordBackend(patient_backend, patient.entry.system_prompt_word("off"))

    return patient_backend, physician_backend


def models_record(
    models: RunModels,
    patient_backend: Any,
    physician_backend: Any,
) -> dict[str, Any]:
    """The registry models of a run, for the run JSON (no secret)."""

    record = models.record()
    record["physician"]["runtime_feedback_role"] = (
        "user" if models.physician.entry.mid_conversation_system_allowed is False else "system"
    )

    if getattr(physician_backend, "client_thinking_budget", None) is not None:
        # Only when the client enforces it (the physician thinks).
        record["physician"]["client_thinking_budget_applied"] = physician_backend.client_thinking_budget

    for agent, backend in (("physician", physician_backend), ("patient", patient_backend)):
        word = getattr(backend, "system_word", None)

        if word is not None:
            # Appended to that agent's system prompt on every request.
            record[agent]["system_prompt_word_sent"] = word

        if getattr(models, agent).entry.reasoning_effort_levels is not None:
            # chat_template_kwargs reasoning_effort on every request of that agent.
            record[agent]["reasoning_effort_sent"] = backend.thinking_fields["chat_template_kwargs"]["reasoning_effort"]

    return record


def openai_record(
    settings: BackendSettings,
    patient_backend: Any,
    physician_backend: Any,
    server_models: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """The OpenAI-compatible backend's settings for the run JSON.

    No secret: the host only (no scheme, path or credentials).
    """

    openai = settings.openai
    return {
        "base_url_host": openai.host,
        "timeout_s": openai.timeout_s,
        "max_context": openai.max_context,
        "thinking_control": openai.thinking_control,
        # Exactly the fields that carried the thinking setting; {} when
        # nothing was sent and thinking is whatever the server does.
        "thinking_fields_sent": {
            "physician": physician_backend.thinking_fields,
            "patient": patient_backend.thinking_fields,
        },
        "max_tokens": {
            "physician": physician_backend.max_tokens,
            "patient": patient_backend.max_tokens,
        },
        # GET {base_url}/models at start: ids and max_model_len; null if it failed.
        "server_models": server_models,
    }


def openai_outcome(patient_backend: Any, physician_backend: Any) -> dict[str, Any]:
    """What the server's responses said, known only after the episode."""

    return {
        "model_reported": (
            getattr(physician_backend, "model_reported", None)
            or getattr(patient_backend, "model_reported", None)
        ),
        "reasoning_returned": {
            "physician": bool(getattr(physician_backend, "reasoning_returned", False)),
            "patient": bool(getattr(patient_backend, "reasoning_returned", False)),
        },
    }


def save_result(
    model: str,
    case_id: str,
    payload: dict[str, Any],
    output_dir: str | Path | None = None,
) -> Path:
    runs_directory = Path(output_dir or RUNS_DIRECTORY)
    runs_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_model_name = (
        model.replace(":", "_")
        .replace("/", "_")
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    base_output_path = (
        runs_directory
        / (
            f"local_{case_id}_"
            f"{safe_model_name}_{timestamp}.json"
        )
    )

    serialized_payload = json.dumps(
        payload,
        indent=2,
        default=str,
    )

    output_path = base_output_path
    collision_number = 0

    while True:
        try:
            with output_path.open(
                "x",
                encoding="utf-8",
            ) as output_file:
                output_file.write(serialized_payload)

            return output_path
        except FileExistsError:
            collision_number += 1
            output_path = base_output_path.with_name(
                f"{base_output_path.stem}_"
                f"{collision_number}"
                f"{base_output_path.suffix}"
            )


def main(arguments: list[str] | None = None) -> int:
    parsed_arguments = parse_arguments(arguments)

    problem = output_folder_problem(
        parsed_arguments.trace_output_dir, [parsed_arguments.case_path], "--trace-output-dir"
    )

    if problem:
        print(f"Error: {problem}")
        return 2

    # The code commit and setup label, checked before any model is contacted.
    try:
        origin = start_metadata(parsed_arguments.allow_uncommitted)
    except RunStartError as error:
        print(f"Error: {error}")
        return 2

    # Backend and sampling: flags over config/run_settings.json over the
    # defaults. Also checked before any model is contacted.
    # With --model-key, config/models.json names each agent's model and
    # server (scripts/model_registry.py); without it, config/run_settings.json does.
    try:
        run_models = resolve_run_models(origin["run_settings_file"], parsed_arguments)
        backend_settings = (
            run_models.physician.settings
            if run_models is not None
            else resolve_backend(origin["run_settings_file"], parsed_arguments)
        )
        sampling = resolve_sampling(origin["run_settings_file"])
    except RunStartError as error:
        print(f"Error: {error}")
        return 2

    case_path = parsed_arguments.case_path
    trace_output_dir = parsed_arguments.trace_output_dir

    model = backend_settings.openai.model

    # The patient plays on the physician's model.
    patient_model = model

    print(f"Model: {model}")

    if run_models is not None:
        for agent_model in (run_models.physician, run_models.patient):
            print(
                f"{agent_model.agent.capitalize()} model: {agent_model.entry.key} "
                f"({agent_model.entry.served_name}) at {agent_model.settings.openai.host}"
            )

    print(f"Case: {case_path.name}")
    print(
        f"Prompts: {DEFAULT_PATIENT_PROMPT_VERSION}, "
        f"{DEFAULT_PHYSICIAN_PROMPT_VERSION} "
        f"(patient ECog: {PATIENT_ECOG})"
    )
    print(f"Physician thinking: {parsed_arguments.physician_think}")

    openai = backend_settings.openai
    print(f"Backend: openai-compatible at {openai.host}")
    print(f"Thinking control: {openai.thinking_control}")
    print(f"Timeout per response: {openai.timeout_s:g} s")

    for agent in ("physician", "patient"):
        print(f"{agent.capitalize()} sampling: {sampling_text(sampling[agent])}")

    mask = mask_settings(parsed_arguments.mask)

    if not mask.is_default:
        print(f"Mask: {mask.preset}")

    print(f"MRI model tool: {parsed_arguments.mri_model} (labels: {MRI_LABELS})")
    print(f"Progression model tool: {parsed_arguments.progression_model}")

    try:
        if run_models is not None:
            patient_backend, physician_backend = create_registry_backends(
                run_models,
                sampling,
                patient_num_predict=parsed_arguments.patient_num_predict,
                physician_think=parsed_arguments.physician_think,
                physician_num_predict=parsed_arguments.physician_num_predict,
                seed=parsed_arguments.seed,
            )
        else:
            patient_backend, physician_backend = create_openai_backends(
                backend_settings,
                sampling,
                patient_num_predict=parsed_arguments.patient_num_predict,
                physician_think=parsed_arguments.physician_think,
                physician_num_predict=parsed_arguments.physician_num_predict,
                seed=parsed_arguments.seed,
            )
    except RunStartError as error:
        print(f"Error: {error}")
        return 2

    server_models = physician_backend.server_models()
    print(
        "Server models: "
        + (
            ", ".join(
                f"{entry['id']} (max_model_len {entry['max_model_len']})"
                for entry in server_models
            )
            if server_models
            else "unknown"
        )
    )
    backend_record = {
        "backend": "openai",
        **openai_record(backend_settings, patient_backend, physician_backend, server_models),
    }

    if run_models is not None:
        # Each agent's registry entry and the URL it used.
        backend_record["models"] = models_record(run_models, patient_backend, physician_backend)
    versions: dict[str, Any] = {}

    print("Starting episode...\n")

    # The unmasked view by default; a mask only when asked.
    session = (
        CaseSession.from_file(case_path)
        if mask.is_default
        else CaseSession.from_file(case_path, mask=mask)
    )
    tool_registry = ToolRegistry(
        session,
        mri_model=parsed_arguments.mri_model,
        progression_model=parsed_arguments.progression_model,
    )

    patient = PatientAgent.from_session(
        session=session,
        backend=patient_backend,
        model=patient_model,
        prompt_version=DEFAULT_PATIENT_PROMPT_VERSION,
    )

    # Recorded in every run JSON, so runs can be compared by setting.
    run_settings = {
        # code_commit, code_uncommitted (with --allow-uncommitted only), setup
        # and run_settings_file (the content of config/run_settings.json).
        **origin,
        # openai with its settings (no secret values).
        **backend_record,
        # Fixed settings, recorded as in the paper's runs (the scorer compares them).
        "prompt_versions": {
            "patient": DEFAULT_PATIENT_PROMPT_VERSION,
            "physician": DEFAULT_PHYSICIAN_PROMPT_VERSION,
        },
        "physician_prompt": DEFAULT_PHYSICIAN_PROMPT_VERSION,
        "patient_prompt": DEFAULT_PATIENT_PROMPT_VERSION,
        "patient_ecog": PATIENT_ECOG,
        **prompt_metadata(
            DEFAULT_PHYSICIAN_PROMPT_VERSION,
            DEFAULT_PATIENT_PROMPT_VERSION,
        ),
        "seed": parsed_arguments.seed,
        # Per agent: every value sent (null when not sent) and its source
        # (default, settings).
        "sampling": sampling,
        "patient_temperature": sampling["patient"]["temperature"],
        "patient_num_predict": parsed_arguments.patient_num_predict,
        "physician_think": parsed_arguments.physician_think,
        "physician_num_predict": parsed_arguments.physician_num_predict,
        **mask.as_record(),
        "mri_model": parsed_arguments.mri_model,
        "mri_labels": MRI_LABELS,
        # Thresholds the stored labels were made with (config/mri_thresholds.json).
        "mri_thresholds": run_threshold_record(),
        "progression_model": parsed_arguments.progression_model,
        "progression_dx_history": CURRENT_ONLY,
        # The bundle the stored L2C-FNN results were made with, from the
        # record the case builder writes next to the case folder.
        **run_bundle_record(case_path),
    }

    physician = PhysicianAgent(
        backend=physician_backend,
        model=model,
        prompt_version=DEFAULT_PHYSICIAN_PROMPT_VERSION,
        tool_registry=tool_registry,
        task=PHYSICIAN_TASK,
        # config/models.json tool_call_repair: the GLM tag repairs; None without the registry.
        tool_call_repair=run_models.physician.entry.tool_call_repair if run_models is not None else None,
    )

    try:
        result = physician.run_episode(
            session=session,
            patient_agent=patient,
            max_steps=MAX_STEPS,
            progress_callback=print_progress,
        )
    except Exception as error:
        trace = [
            trace_event_dict(event)
            for event in getattr(
                physician,
                "trace",
                [],
            )
        ]

        payload = {
            "status": "failed",
            "model": model,
            **versions,
            **(
                openai_outcome(patient_backend, physician_backend)
                if backend_settings.is_openai
                else {}
            ),
            **run_settings,
            "case_id": session.case_id,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "submit_report_rejections": getattr(
                physician,
                "submit_report_rejections",
                0,
            ),
            "tools_called": list(
                session.called_tools
            ),
            # Token counts only (adni_agent/token_usage.py), never sent to a model.
            "token_usage": episode_token_usage(trace),
            "trace": trace,
        }

        output_path = save_result(
            model=model,
            case_id=session.case_id,
            payload=payload,
            output_dir=trace_output_dir,
        )

        print("Episode failed.")

        if isinstance(error, OpenAITimeoutError):
            print(str(error))
        else:
            print(
                f"{type(error).__name__}: {error}"
            )
        print(f"Trace saved to: {output_path}")

        return 1

    trace = [
        trace_event_dict(event)
        for event in result.trace
    ]
    payload = {
        "status": "success",
        "model": model,
        **versions,
        **(
            openai_outcome(patient_backend, physician_backend)
            if backend_settings.is_openai
            else {}
        ),
        **run_settings,
        "case_id": result.report.case_id,
        "steps": result.steps,
        "submit_report_rejections": result.submit_report_rejections,
        "tools_called": list(
            session.called_tools
        ),
        "report": result.report.model_dump(),
        "token_usage": episode_token_usage(trace),
        "trace": trace,
    }

    output_path = save_result(
        model=model,
        case_id=result.report.case_id,
        payload=payload,
        output_dir=trace_output_dir,
    )

    print("Episode completed successfully.")
    print(
        "Rejected submit_report calls: "
        f"{result.submit_report_rejections}\n"
    )
    print("Tools called:")

    for tool_name in session.called_tools:
        print(f"- {tool_name}")

    print("\nSubmitted report:")

    print(
        json.dumps(
            result.report.model_dump(),
            indent=2,
        )
    )

    print(f"\nFull trace saved to: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
