#!/usr/bin/env python3
"""Run every case with the episode runner, resumably.

Each case gets its own folder, <out-dir>/<case-id>/rep1/, with the runner's
run JSON and its console output (runner.log). Each run is sent seed
--seed-base (default 7, the paper's seed). Every flag the batch does not
know is passed to scripts.run_local_episode unchanged (--mask,
--physician-max-tokens, ...). The defaults are the paper's settings:
thinking on (--physician-think), seed 7 and the runner's 16384 / 2048
output caps.

Models: --model KEY runs a model from config/models.json
(scripts/model_registry.py); the same model plays physician and patient.
--base-url overrides the registry's server for this invocation. Without
--model the server and model come from config/run_settings.json.

Parallel episodes: --workers N keeps up to N episodes in flight (threads;
each episode stays sequential inside): how many encounters run in
parallel (default 10); --workers 1 is the sequential batch. With N > 1 the server batches the concurrent
requests, so outputs may differ slightly from a sequential run with the
same seed. Each episode writes only its own folder; batch_settings.json,
infra_failures.json and the console are written by the main thread only
(the two files atomically). A first Ctrl-C starts no new episode and waits
for the running ones (they are kept); a second stops at once (unfinished
runs are redone on resume).

One out-dir, one batch: <out-dir>/.run_batch.lock is held while the batch
runs, so a second batch in the same out-dir is refused. Batches in
different out-dirs (for example two models in two terminals) share no file
they write.

Before any episode: the runner's start checks (committed code, settings
file, backend settings, output caps) and a connection check without a model
call (GET /models answers and lists the model). The run settings file (it never
holds a key), the models and the exact command line go into
<out-dir>/batch_settings.json; a later invocation with other settings,
models or batch flags is refused, so one out-dir never mixes settings.
--workers and the server URLs may change between invocations; each
invocation records its own.

Resuming: a case whose folder holds a complete run JSON is skipped.
A folder without one (an interrupted run), or whose run failed because the
model server could not be reached or timed out, is moved aside
(rep<r>.aside-<reason>-<UTC time>, kept, never deleted) and run again. Runs
that failed for any other reason are complete and never rerun.

The server going away: when an episode fails because the server was
unreachable or timed out, the connection is checked again after 1, 5 and
15 minutes (no new episode starts meanwhile). If it answers, that run (and
any other run that failed during the outage) is moved aside and redone
once; if it does not, the batch starts nothing new and stops when the
running episodes end (failed runs are kept and redone on resume).

Patient questions without a server reply: a patient timeout or HTTP error
does not end an episode (the physician gets an error result instead), so
such a run completes. Every case with one or more of those is listed in
<out-dir>/infra_failures.json (case ID, repeat, count, error types; no
content) and counted in the end report. --rerun-infra-failures moves those
runs aside and runs them again. Empty or refused patient answers are the
model's behaviour and never count.

Console output is counts only (case k of n, never a case ID).

Exit code: 0 when every run in scope was attempted, 2 when the batch could
not start or the runner could not start, 3 when the server stayed down,
130 when stopped with Ctrl-C (--workers above 1).

Example:
    python -m scripts.run_batch --cases-dir $ADNI_WORK_DIR/cases/adni_cases \\
        --out-dir $ADNI_WORK_DIR/runs/gemma-4-31b --seed-base 7 \\
        --model gemma-4-31b --workers 10
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import errno
import json
import os
import re
import shlex
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_local_episode
from scripts.model_registry import RunModels, resolve_run_models
from adni_agent.backend_settings import resolve_backend
from adni_agent.run_metadata import RunStartError, output_folder_problem, start_metadata
from adni_agent.sampling import resolve_sampling


BATCH_SETTINGS_FILE = "batch_settings.json"
INFRA_FAILURES_FILE = "infra_failures.json"
RUNNER_LOG = "runner.log"
LOCK_FILE = ".run_batch.lock"
# One run per case, in <case-id>/rep1/ (the folder layout the scorer reads).
REPEATS = 1

# Set by the batch for each run, so they cannot be passed through.
RESERVED_FLAGS = (
    "--case-path", "--trace-output-dir", "--seed",
    # The batch's own --model sets this.
    "--model-key",
)

# run_local_episode.main() exit codes.
RUNNER_SUCCESS, RUNNER_FAILED, RUNNER_COULD_NOT_START = 0, 1, 2
# This script's own.
EXIT_DONE, EXIT_COULD_NOT_START, EXIT_SERVER_DOWN, EXIT_INTERRUPTED = 0, 2, 3, 130

# Minutes to wait before each new connection check when the server is gone.
RETRY_WAITS_S = (60, 300, 900)

WORKERS_NOTE = (
    "With workers > 1 the server batches the concurrent requests, so outputs may differ "
    "slightly from a sequential run (workers 1) with the same seed."
)

# Errors that mean the model server could not be reached or did not answer
# in time (not the model's behaviour).
TIMEOUT_ERRORS = frozenset({"OpenAITimeoutError", "OllamaTimeoutError", "TimeoutError", "ReadTimeout"})
CONNECTION_ERRORS = frozenset({"ConnectError", "ConnectionError", "ConnectionRefusedError"})
TRANSPORT_MESSAGE = "The request to the model server failed"
SERVER_DOWN_STATUSES = frozenset({502, 503, 504})
HTTP_STATUS = re.compile(r"HTTP (\d{3})")

# Model failures with their own type (failure_type): never infra, never rerun.
OUTPUT_CAP, CONTEXT_EXCEEDED = "output_cap", "context_exceeded"
# The backend's EmptyResponseError text when finish_reason was "length".
OUTPUT_CAP_MESSAGE = "The output cap was hit"
# vLLM's (and other OpenAI-compatible servers') HTTP 400 text when the
# messages plus max_tokens do not fit the model's context length.
CONTEXT_STATUSES = frozenset({400, 413})
CONTEXT_TEXT = re.compile(
    r"maximum (?:context|model) length|max_model_len|context length|context window|prompt is too long",
    re.IGNORECASE,
)

# Replaced in tests.
sleep = time.sleep
hard_exit = os._exit
wait_for_any = concurrent.futures.wait
# Seconds the main thread waits for an episode before it looks again (so
# that Ctrl-C is seen promptly).
POLL_S = 1.0

_print_lock = threading.Lock()


def say(message: str) -> None:
    """One console line; whole lines even when episodes run in parallel."""

    with _print_lock:
        print(message, flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_atomically(path: Path, text: str) -> None:
    """Readers see the old file or the new one, never a half-written one."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


# --- what a run JSON says ------------------------------------------------------


def _http_status(message: Any) -> int | None:
    match = HTTP_STATUS.search(message) if isinstance(message, str) else None
    return int(match.group(1)) if match else None


def server_unreachable(error_type: Any, message: Any) -> bool:
    """An episode-ending error that means the server was gone or too slow."""

    if error_type in TIMEOUT_ERRORS or error_type in CONNECTION_ERRORS:
        return True

    if error_type == "OpenAIBackendError":
        return isinstance(message, str) and message.startswith(TRANSPORT_MESSAGE)

    if error_type == "OpenAIHTTPError":
        return _http_status(message) in SERVER_DOWN_STATUSES

    return False


def context_exceeded(error_type: Any, message: Any) -> bool:
    """The server refused the request as longer than the model's context (HTTP 400)."""

    return (
        error_type == "OpenAIHTTPError"
        and _http_status(message) in CONTEXT_STATUSES
        and bool(CONTEXT_TEXT.search(message))
    )


def _hit_output_cap(event: dict[str, Any]) -> bool:
    usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
    content = event.get("content") if isinstance(event.get("content"), dict) else {}
    return usage.get("hit_output_cap") is True or content.get("finish_reason") == "length"


def last_physician_call(run: dict[str, Any]) -> dict[str, Any] | None:
    """The trace event of the physician's last model call (response or error)."""

    for event in reversed(run.get("trace") or []):
        if (
            isinstance(event, dict)
            and event.get("actor") == "physician"
            and event.get("action") in ("model_response", "model_error")
        ):
            return event

    return None


def failure_type(run: dict[str, Any]) -> str | None:
    """Why a run failed, for the console, the counts and the scorer; None if it did not.

    context_exceeded  the server refused a physician request as longer than
                      the context length (HTTP 400 "maximum context length");
    output_cap        the physician's last call stopped at max_tokens: an
                      empty answer (EmptyResponseError), or a cut-off answer
                      that ended the episode as an invalid action;
    otherwise the error type (server failures among them: server_unreachable).
    Both of the first two are the model's behaviour: complete, never rerun.
    """

    if run.get("status") != "failed":
        return None

    error_type = run.get("error_type")
    message = run.get("error_message") if isinstance(run.get("error_message"), str) else ""

    if context_exceeded(error_type, message):
        return CONTEXT_EXCEEDED

    last = last_physician_call(run)
    capped = last is not None and _hit_output_cap(last)

    if error_type == "EmptyResponseError" and (message.startswith(OUTPUT_CAP_MESSAGE) or capped):
        return OUTPUT_CAP

    if error_type == "InvalidActionLimitExceededError" and capped:
        return OUTPUT_CAP

    return str(error_type or "unknown")


def patient_infra_failure(content: dict[str, Any]) -> bool:
    """A patient answer lost to a timeout or HTTP error (not an empty answer).

    A refusal for context length is the conversation's size, not the
    server: not infra (patient_context_exceeded counts it).
    """

    error_type = content.get("error_type")

    if context_exceeded(error_type, content.get("message")):
        return False

    return error_type == "OpenAIHTTPError" or server_unreachable(error_type, content.get("message"))


def patient_context_exceeded(run: dict[str, Any]) -> int:
    """Patient answers the server refused for context length."""

    return sum(
        1
        for event in run.get("trace") or []
        if isinstance(event, dict)
        and event.get("actor") == "patient"
        and event.get("action") == "answer_failed"
        and isinstance(event.get("content"), dict)
        and context_exceeded(event["content"].get("error_type"), event["content"].get("message"))
    )


def patient_infra_failures(run: dict[str, Any]) -> dict[str, int]:
    """Error type -> count of patient questions without a server reply."""

    found: dict[str, int] = {}

    for event in run.get("trace") or []:
        if not isinstance(event, dict):
            continue

        content = event.get("content") if isinstance(event.get("content"), dict) else {}

        if event.get("actor") == "patient" and event.get("action") == "answer_failed" and patient_infra_failure(content):
            error_type = str(content.get("error_type"))
            found[error_type] = found.get(error_type, 0) + 1

    return found


@dataclass
class RunState:
    """missing, partial, complete or server_failed; run is the run JSON."""

    kind: str
    run: dict[str, Any] | None = None


def run_state(folder: Path) -> RunState:
    if not folder.exists():
        return RunState("missing")

    complete = []

    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        if isinstance(data, dict) and data.get("status") in ("success", "failed") and isinstance(data.get("trace"), list):
            complete.append(data)

    if len(complete) != 1:
        # None (interrupted) or, unexpectedly, more than one: run it again.
        return RunState("partial")

    run = complete[0]

    if run["status"] == "failed" and server_unreachable(run.get("error_type"), run.get("error_message")):
        return RunState("server_failed", run)

    return RunState("complete", run)


def move_aside(folder: Path, reason: str) -> Path:
    """Rename a run folder out of the way; nothing is deleted."""

    target = folder.with_name(f"{folder.name}.aside-{reason}-{utc_now()}")
    number = 1

    while target.exists():
        number += 1
        target = folder.with_name(f"{folder.name}.aside-{reason}-{utc_now()}-{number}")

    folder.rename(target)
    return target


# --- arguments ------------------------------------------------------------------------


def positive_workers(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from error

    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return value


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run all cases with scripts.run_local_episode, resumably. Any other flag is "
            "passed to the runner unchanged."
        ),
        # A passed-through runner flag must never match a batch flag by prefix.
        allow_abbrev=False,
    )
    parser.add_argument("--cases-dir", type=Path, required=True, help="Folder of case JSON files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Batch folder (one per setting), outside the repository unless the cases are in sample_data/.")
    parser.add_argument(
        "--physician-think",
        default=run_local_episode.DEFAULT_PHYSICIAN_THINK,
        choices=tuple(run_local_episode.PHYSICIAN_THINK_SETTINGS),
        help="Physician thinking, passed to the runner (default: %(default)s, the paper's setting).",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=run_local_episode.DEFAULT_SEED,
        help="Seed sent with every run (default: %(default)s, the paper's seed).",
    )
    parser.add_argument(
        "--rerun-infra-failures",
        action="store_true",
        help="Move aside and run again the runs listed in infra_failures.json (patient questions without a server reply).",
    )
    parser.add_argument(
        "--workers",
        type=positive_workers,
        default=10,
        help=(
            "How many encounters run in parallel (default: %(default)s; 1 runs them one after "
            "another). Above 1 the "
            "server batches requests, so outputs may differ slightly from a sequential run."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "A model key from config/models.json; it plays physician and patient "
            "(default: model and server from config/run_settings.json)."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "The server for this invocation (physician and patient), overriding config/models.json "
            "(with --model) or the run settings."
        ),
    )
    return parser


def model_flags(parsed: argparse.Namespace) -> list[str]:
    """The batch's model flags, as the runner takes them."""

    flags = []

    for value, flag in (
        (parsed.model, "--model-key"),
        (parsed.base_url, "--base-url"),
    ):
        if value is not None:
            flags += [flag, value]

    return flags


def parse(arguments: list[str]) -> tuple[argparse.Namespace, list[str], argparse.Namespace]:
    """Batch flags, the passed-through flags, and the runner's view of them."""

    parser = build_argument_parser()
    parsed, passthrough = parser.parse_known_args(arguments)
    reserved = [item for item in passthrough if item.split("=", 1)[0] in RESERVED_FLAGS]

    if reserved:
        parser.error(f"{', '.join(reserved)} is set by the batch for each run and cannot be passed through.")

    # Exits with the runner's own error for an unknown flag or value.
    runner = run_local_episode.parse_arguments(
        [*model_flags(parsed), *passthrough, "--physician-think", parsed.physician_think]
    )
    return parsed, passthrough, runner


def case_files(cases_dir: Path) -> list[Path]:
    return sorted(path for path in cases_dir.glob("*.json") if not path.name.startswith("."))


# --- before the first episode ------------------------------------------------------------


def server_ready(runner: argparse.Namespace, settings_file: dict[str, Any]) -> tuple[bool, str]:
    """The runner's backend checks plus a connection check; no model call.

    Raises RunStartError for settings that would stop the runner.
    """

    models = resolve_run_models(settings_file, runner)
    sampling = resolve_sampling(settings_file)

    if models is not None:
        # The patient plays on the physician's model and server.
        _, physician = run_local_episode.create_registry_backends(
            models,
            sampling,
            patient_num_predict=runner.patient_num_predict,
            physician_think=runner.physician_think,
            physician_num_predict=runner.physician_num_predict,
            seed=runner.seed,
        )
        agent_model = models.physician
        ok, message = server_lists(physician, agent_model.settings.openai.host, agent_model.entry.served_name)

        if not ok:
            return False, f"{agent_model.agent} model {agent_model.entry.key}: {message}"

        return True, f"{agent_model.agent}: {message}"

    settings = resolve_backend(settings_file, runner)

    if settings.is_openai:
        _, physician = run_local_episode.create_openai_backends(
            settings,
            sampling,
            patient_num_predict=runner.patient_num_predict,
            physician_think=runner.physician_think,
            physician_num_predict=runner.physician_num_predict,
            seed=runner.seed,
        )
        return server_lists(physician, settings.openai.host, settings.openai.model)

    raise RunStartError(f"backend {settings.backend!r} is not supported; use openai.")


def server_lists(backend: Any, host: str, model: str) -> tuple[bool, str]:
    models = backend.server_models()

    if models is None:
        return False, f"GET /models at {host} gave no usable answer"

    ids = [entry["id"] for entry in models]

    if model not in ids:
        return False, f"the server does not list {model} (it lists: {', '.join(ids) or 'nothing'})"

    return True, f"{host} lists {model}"


def batch_record(
    parsed: argparse.Namespace,
    passthrough: list[str],
    models: RunModels | None = None,
) -> dict[str, Any]:
    """The flags that must stay the same for every run in one out-dir."""

    record: dict[str, Any] = {
        "physician_think": parsed.physician_think,
        "seed_base": parsed.seed_base,
        "passthrough": passthrough,
    }

    if models is not None:
        # Key, served name and per-model settings; the URLs may change
        # between invocations and are recorded with each.
        record["models"] = {
            "physician": models.physician.entry.settings_record(),
            "patient": models.patient.entry.settings_record(),
        }

    return record


def write_batch_settings(
    out_dir: Path,
    arguments: list[str],
    parsed: argparse.Namespace,
    passthrough: list[str],
    origin: dict[str, Any],
    models: RunModels | None = None,
) -> str | None:
    """Create or extend batch_settings.json; a reason to refuse, or None."""

    path = out_dir / BATCH_SETTINGS_FILE
    invocation: dict[str, Any] = {
        "started_utc": utc_now(),
        "command": shlex.join(["python", "-m", "scripts.run_batch", *arguments]),
        "arguments": list(arguments),
        "code_commit": origin.get("code_commit"),
        "rerun_infra_failures": parsed.rerun_infra_failures,
        "workers": parsed.workers,
    }

    if parsed.workers > 1:
        invocation["workers_note"] = WORKERS_NOTE

    if models is not None:
        invocation["models"] = {
            agent_model.agent: {
                "model_key": agent_model.entry.key,
                "served_name": agent_model.entry.served_name,
                "base_url": agent_model.base_url,
                "base_url_source": agent_model.url_source,
            }
            for agent_model in (models.physician, models.patient)
        }
        invocation["models_registry_sha256"] = models.registry_sha256

    batch = batch_record(parsed, passthrough, models)
    settings_file = origin.get("run_settings_file")

    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))

        if stored.get("run_settings_file") != settings_file:
            return f"{path} was written with another config/run_settings.json; use a new --out-dir."

        if stored.get("batch") != batch:
            return (
                f"{path} was written with other batch flags ({stored.get('batch')}); "
                "use the same --physician-think, --seed-base, --model and runner "
                "flags (and the same config/models.json entries), or a new --out-dir."
            )

        stored.setdefault("invocations", []).append(invocation)
    else:
        stored = {"run_settings_file": settings_file, "batch": batch, "invocations": [invocation]}

    out_dir.mkdir(parents=True, exist_ok=True)
    write_atomically(path, json.dumps(stored, indent=2) + "\n")
    return None


class OutDirLock:
    """<out-dir>/.run_batch.lock, held (flock) while one batch runs there.

    The OS releases it when the process ends, however it ends, so a crashed
    batch never leaves a stale lock. On a file system without flock the
    batch runs unlocked, with a warning.
    """

    def __init__(self, out_dir: Path) -> None:
        self.path = out_dir / LOCK_FILE
        self.handle: Any = None

    def acquire(self) -> str | None:
        """None when held; else why it is not (a refusal, or a warning)."""

        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="utf-8")

        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                self.release()
                return "refused"

            return f"warning: {self.path.parent} cannot be locked ({error.strerror}); running unlocked"

        return None

    def release(self) -> None:
        if self.handle is not None:
            self.handle.close()  # closing releases the flock
            self.handle = None


# --- running -----------------------------------------------------------------------------


def run_one(
    case_path: Path,
    folder: Path,
    parsed: argparse.Namespace,
    passthrough: list[str],
    repeat: int,
    redirect: Callable[[Any], contextlib.AbstractContextManager] | None = None,
) -> int:
    """One episode; the runner's console output goes to runner.log.

    redirect(log) sends this thread's output to log (parallel batches);
    without it, stdout and stderr are redirected for the whole process.
    """

    seed = None if parsed.seed_base is None else parsed.seed_base + repeat - 1
    arguments = [
        "--case-path", str(case_path),
        "--trace-output-dir", str(folder),
        "--physician-think", parsed.physician_think,
        *(["--seed", str(seed)] if seed is not None else []),
        *model_flags(parsed),
        *passthrough,
    ]
    folder.mkdir(parents=True, exist_ok=True)

    with (folder / RUNNER_LOG).open("a", encoding="utf-8") as log:
        if redirect is None:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                return call_runner(arguments)

        with redirect(log):
            return call_runner(arguments)


def call_runner(arguments: list[str]) -> int:
    try:
        return run_local_episode.main(arguments)
    except SystemExit as error:
        return error.code if isinstance(error.code, int) else RUNNER_COULD_NOT_START
    except Exception as error:  # noqa: BLE001 - recorded in the log, then the batch stops
        print(f"Runner crashed: {type(error).__name__}: {error}")
        return RUNNER_COULD_NOT_START


def wait_for_server(runner: argparse.Namespace, settings_file: dict[str, Any]) -> bool:
    for attempt, seconds in enumerate(RETRY_WAITS_S, 1):
        say(
            f"  The model server did not answer; checking again in {seconds // 60} min "
            f"(attempt {attempt} of {len(RETRY_WAITS_S)})."
        )
        sleep(seconds)

        try:
            ok, message = server_ready(runner, settings_file)
        except RunStartError as error:
            ok, message = False, str(error)

        if ok:
            say(f"  The server is back ({message}).")
            return True

        say(f"  Still no answer ({message}).")

    return False


class ServerGate:
    """One server check at a time, shared by every episode in flight.

    An episode that fails because the server was gone asks the gate. The
    first one waits for the server (1, 5, 15 min); episodes that failed in
    the same outage get its answer without waiting again. While the check
    runs, no new episode starts. Once the server stayed down, it is down for
    the rest of the batch.
    """

    BACK, DOWN_NOW, DOWN_BEFORE = "back", "down_now", "down_before"

    def __init__(self, check: Callable[[], bool]) -> None:
        self._check = check
        self._lock = threading.Lock()
        # Counts the checks that found the server back.
        self.generation = 0
        self.down = False
        self.checking = threading.Event()

    def server_failed(self, generation_at_start: int) -> str:
        with self._lock:
            if self.down:
                return self.DOWN_BEFORE

            if self.generation != generation_at_start:
                # The server was found back after this episode started.
                return self.BACK

            self.checking.set()

            try:
                ok = self._check()
            finally:
                self.checking.clear()

            if ok:
                self.generation += 1
                return self.BACK

            self.down = True
            return self.DOWN_NOW


@dataclass
class Tally:
    completed: int = 0
    failed: dict[str, int] = field(default_factory=dict)
    skipped: int = 0
    moved_aside: int = 0
    server_failed_kept: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def bump(self, name: str) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + 1)

    def add_failure(self, reason: str) -> None:
        with self._lock:
            self.failed[reason] = self.failed.get(reason, 0) + 1


def outcome(state: RunState) -> str:
    if state.kind == "complete" and state.run["status"] == "success":
        refused = patient_context_exceeded(state.run)
        return "completed" + (f" ({refused} patient answers refused for context length)" if refused else "")

    if state.run is not None:
        kind = failure_type(state.run)

        if kind in (OUTPUT_CAP, CONTEXT_EXCEEDED):
            return f"failed ({kind}; model failure, kept)"

        return f"failed ({kind})"

    return "no run JSON written"


@dataclass
class Batch:
    parsed: argparse.Namespace
    passthrough: list[str]
    out_dir: Path
    cases: list[Path]
    tally: Tally
    gate: ServerGate
    redirect: Callable[[Any], contextlib.AbstractContextManager] | None = None


def process(batch: Batch, k: int, case_path: Path, repeat: int) -> int | None:
    """One case: skip, or move aside and run (again).

    None to go on; EXIT_COULD_NOT_START or EXIT_SERVER_DOWN to stop the batch.
    """

    parsed, tally = batch.parsed, batch.tally
    label = f"[case {k}/{len(batch.cases)}]"
    folder = batch.out_dir / case_path.stem / f"rep{repeat}"
    state = run_state(folder)

    if state.kind == "complete":
        if parsed.rerun_infra_failures and patient_infra_failures(state.run):
            move_aside(folder, "patient-infra")
            tally.bump("moved_aside")
            say(f"{label} moved aside (patient questions without a server reply); running again")
        else:
            tally.bump("skipped")
            say(f"{label} skipped (already complete: {outcome(state)})")
            return None
    elif state.kind in ("partial", "server_failed"):
        move_aside(folder, "interrupted" if state.kind == "partial" else "server-error")
        tally.bump("moved_aside")
        say(f"{label} moved aside ({'interrupted run' if state.kind == 'partial' else 'server error'}); "
            "running again")

    redone = False

    while True:
        generation = batch.gate.generation
        started = time.monotonic()
        code = run_one(case_path, folder, parsed, batch.passthrough, repeat, batch.redirect)
        seconds = time.monotonic() - started

        if code == RUNNER_COULD_NOT_START:
            say(f"{label} could not start (see {RUNNER_LOG} in its folder); stopping the batch.")
            return EXIT_COULD_NOT_START

        state = run_state(folder)
        say(f"{label} {outcome(state)} ({seconds:.0f} s)")

        if state.kind != "server_failed":
            break

        if redone:
            # Once is enough within a batch; it is redone on resume.
            tally.bump("server_failed_kept")
            tally.add_failure(f"{state.run.get('error_type')} (server; kept, redone on resume)")
            return None

        verdict = batch.gate.server_failed(generation)

        if verdict == ServerGate.DOWN_NOW:
            say(
                "Stopping the batch: the model server is still not answering after 1, 5 and 15 "
                "minutes. The failed run is kept and is redone when you run the same command again."
            )
            tally.bump("server_failed_kept")
            return EXIT_SERVER_DOWN

        if verdict == ServerGate.DOWN_BEFORE:
            say(f"{label} kept (the server is down); it is redone when you run the same command again.")
            tally.bump("server_failed_kept")
            return EXIT_SERVER_DOWN

        move_aside(folder, "server-error")
        tally.bump("moved_aside")
        redone = True

    if state.kind == "complete" and state.run["status"] == "success":
        tally.bump("completed")
    elif state.run is not None:
        tally.add_failure(failure_type(state.run) or "unknown")
    else:
        tally.add_failure("no run JSON written")

    return None


def run_sequential(batch: Batch, items: list[tuple[int, Path, int]]) -> int:
    for k, case_path, repeat in items:
        code = process(batch, k, case_path, repeat)

        if code is not None:
            return code

    return EXIT_DONE


class ThreadRoutedStream:
    """sys.stdout/sys.stderr stand-in: each thread writes where it is routed.

    An episode thread is routed to its own runner.log while the runner
    runs; every other write (the main thread, the batch's own lines) goes
    to the stream that was there before.
    """

    def __init__(self, default: Any) -> None:
        self.default = default
        self._local = threading.local()

    @property
    def target(self) -> Any:
        return getattr(self._local, "target", None) or self.default

    def route(self, target: Any) -> None:
        self._local.target = target

    def write(self, text: str) -> int:
        return self.target.write(text)

    def flush(self) -> None:
        self.target.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.target, name)


@contextlib.contextmanager
def routed_output() -> Iterator[Callable[[Any], contextlib.AbstractContextManager]]:
    """Install per-thread stdout/stderr; yield redirect(log) for one thread."""

    saved = sys.stdout, sys.stderr
    streams = ThreadRoutedStream(sys.stdout), ThreadRoutedStream(sys.stderr)
    sys.stdout, sys.stderr = streams

    @contextlib.contextmanager
    def redirect(log: Any) -> Iterator[None]:
        for stream in streams:
            stream.route(log)

        try:
            yield
        finally:
            for stream in streams:
                stream.route(None)

    try:
        yield redirect
    finally:
        sys.stdout, sys.stderr = saved


def run_parallel(batch: Batch, items: list[tuple[int, Path, int]], workers: int) -> int:
    """Up to workers episodes in flight; the first stop code ends the batch.

    Returns EXIT_INTERRUPTED after a Ctrl-C (the running episodes finished);
    a second Ctrl-C reports and exits the process at once.
    """

    pending = iter(items)
    exhausted = False
    in_flight: dict[concurrent.futures.Future, tuple[int, Path, int]] = {}
    finished_count = 0
    exit_code = EXIT_DONE
    crash: BaseException | None = None

    def collect(finished: set[concurrent.futures.Future]) -> None:
        nonlocal finished_count, exit_code, crash

        for future in finished:
            in_flight.pop(future)
            finished_count += 1

            try:
                code = future.result()
            except Exception as error:  # noqa: BLE001 - re-raised once the running episodes end
                say(f"  A batch worker crashed ({type(error).__name__}); no new episode starts.")
                crash = crash or error
                code = EXIT_COULD_NOT_START

            if code is not None and exit_code == EXIT_DONE:
                exit_code = code

            say(f"  {finished_count}/{len(items)} runs done, {len(in_flight)} running")

    def drain() -> None:
        while in_flight:
            finished, _ = wait_for_any(set(in_flight), timeout=POLL_S, return_when=concurrent.futures.FIRST_COMPLETED)
            collect(set(finished))

    with routed_output() as redirect:
        batch.redirect = redirect
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="episode")

        try:
            try:
                while True:
                    while (
                        not exhausted
                        and exit_code == EXIT_DONE
                        and len(in_flight) < workers
                        and not batch.gate.checking.is_set()
                        and not batch.gate.down
                    ):
                        item = next(pending, None)

                        if item is None:
                            exhausted = True
                            break

                        in_flight[executor.submit(process, batch, *item)] = item

                    if not in_flight:
                        break

                    finished, _ = wait_for_any(
                        set(in_flight), timeout=POLL_S, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    collect(set(finished))
            except KeyboardInterrupt:
                say(
                    f"\nCtrl-C: no new episode starts. Waiting for the {len(in_flight)} running to finish "
                    "(they are kept); press Ctrl-C again to stop now (unfinished runs are redone when "
                    "you run the same command again)."
                )

                try:
                    drain()
                except KeyboardInterrupt:
                    say("Stopping now; unfinished runs are redone when you run the same command again.")
                    # The main thread's output still reaches the console.
                    report(batch.out_dir, batch.cases, REPEATS, batch.tally)
                    sys.stdout.flush()
                    # Episode threads cannot be stopped otherwise; their
                    # folders have no run JSON and are redone on resume.
                    hard_exit(EXIT_INTERRUPTED)

                if exit_code == EXIT_DONE:
                    exit_code = EXIT_INTERRUPTED
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    if crash is not None:
        report(batch.out_dir, batch.cases, REPEATS, batch.tally)
        raise crash

    return exit_code


def main(arguments: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    parsed, passthrough, runner = parse(arguments)

    if not parsed.cases_dir.is_dir():
        print(f"Error: {parsed.cases_dir} is not a folder.")
        return EXIT_COULD_NOT_START

    cases = case_files(parsed.cases_dir)

    if not cases:
        print(f"Error: no case JSON files in {parsed.cases_dir}.")
        return EXIT_COULD_NOT_START

    problem = output_folder_problem(parsed.out_dir, cases, "--out-dir")

    if problem:
        print(f"Error: {problem}")
        return EXIT_COULD_NOT_START

    # The runner's own start checks, once, before any folder or episode.
    try:
        origin = start_metadata(runner.allow_uncommitted)
        models = resolve_run_models(origin["run_settings_file"], runner)
        ok, message = server_ready(runner, origin["run_settings_file"])
    except RunStartError as error:
        print(f"Error: {error}")
        return EXIT_COULD_NOT_START

    if not ok:
        print(f"Error: the model server is not ready: {message}.")
        return EXIT_COULD_NOT_START

    print(f"Server: {message}")
    lock = OutDirLock(parsed.out_dir)
    locked = lock.acquire()

    if locked == "refused":
        print(f"Error: another run_batch is running in {parsed.out_dir} (it holds {LOCK_FILE}); "
              "wait for it, or use another --out-dir.")
        return EXIT_COULD_NOT_START

    if locked is not None:
        print(locked)

    try:
        return run_all(arguments, parsed, passthrough, runner, origin, models, cases)
    finally:
        lock.release()


def run_all(
    arguments: list[str],
    parsed: argparse.Namespace,
    passthrough: list[str],
    runner: argparse.Namespace,
    origin: dict[str, Any],
    models: RunModels | None,
    cases: list[Path],
) -> int:
    refused = write_batch_settings(parsed.out_dir, arguments, parsed, passthrough, origin, models)

    if refused:
        print(f"Error: {refused}")
        return EXIT_COULD_NOT_START

    settings_file = origin["run_settings_file"]
    tally = Tally()
    batch = Batch(
        parsed=parsed,
        passthrough=passthrough,
        out_dir=parsed.out_dir,
        cases=cases,
        tally=tally,
        gate=ServerGate(lambda: wait_for_server(runner, settings_file)),
    )
    items = [(k, path, r) for k, path in enumerate(cases, 1) for r in range(1, REPEATS + 1)]
    print(f"{len(cases)} cases; code {origin['code_commit'][:12]}"
          + (f"; {parsed.workers} workers" if parsed.workers > 1 else ""))

    if parsed.workers > 1:
        code = run_parallel(batch, items, parsed.workers)
    else:
        code = run_sequential(batch, items)

    report(parsed.out_dir, cases, REPEATS, tally)
    return code


def report(out_dir: Path, cases: list[Path], repeats: int, tally: Tally) -> None:
    """End counts, and infra_failures.json over every run in scope."""

    flagged = []
    positions = []
    patient_refused = 0
    # Failed runs of every invocation, by failure_type (the console counts
    # above are this invocation's only).
    failed_in_scope: dict[str, int] = {}

    for k, case_path in enumerate(cases, 1):
        for repeat in range(1, repeats + 1):
            state = run_state(out_dir / case_path.stem / f"rep{repeat}")

            if state.run is None:
                continue

            found = patient_infra_failures(state.run)
            patient_refused += bool(patient_context_exceeded(state.run))
            kind = failure_type(state.run)

            if kind is not None:
                failed_in_scope[kind] = failed_in_scope.get(kind, 0) + 1

            if found:
                flagged.append(
                    {"case_id": case_path.stem, "repeat": repeat, "count": sum(found.values()), "error_types": found}
                )
                positions.append(f"case {k} repeat {repeat}: {sum(found.values())} ({', '.join(sorted(found))})")

    write_atomically(out_dir / INFRA_FAILURES_FILE, json.dumps(flagged, indent=2) + "\n")
    print("\nBatch counts")
    print(f"  completed this time: {tally.completed}")
    print(f"  failed this time: {sum(tally.failed.values())}"
          + (f" ({', '.join(f'{reason} {n}' for reason, n in sorted(tally.failed.items()))})" if tally.failed else ""))
    print(f"  skipped (already complete): {tally.skipped}")
    print(f"  failed runs in the out-dir, all invocations: {sum(failed_in_scope.values())}"
          + (f" ({', '.join(f'{kind} {n}' for kind, n in sorted(failed_in_scope.items()))})" if failed_in_scope else ""))
    print(f"  moved aside (kept): {tally.moved_aside}")
    print(f"  runs with patient questions without a server reply: {len(flagged)} (listed in {INFRA_FAILURES_FILE})")
    print(f"  runs with patient answers refused for context length: {patient_refused} (model behaviour, not rerun)")

    for line in positions:
        print(f"    {line}")


if __name__ == "__main__":
    raise SystemExit(main())
