"""CLI for the MIMIC encounter runs (echo / CXR / ECG), oracle or LLM-routed.

The physician, patient simulator and (with --route llm) triage router are all the same
open model on its vLLM server (--llm <preset>); --vlm openai lets that model read the
echo frames / CXR images itself, --vlm stub gives no visual read (ECG uses the
NeuroKit2 + ECGFounder readout either way). See scripts/run_models.sh.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
import shutil
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from encounter_core.datasets import DATASETS, detect_modality, expected_specialty
from encounter_core.paths import AGENTS_ROOT
from encounter_core.runner.encounter_loop import run_llm_encounter
from encounter_core.runner.llm_client import ChatClient, merge_token_usage, sum_token_usage, usage_delta
from encounter_core.runner.model_presets import (
    LLM_PRESETS,
    LLM_PRESET_HELP,
    chat_client_options,
    hosted_vllm_model,
    is_hosted_vllm_preset,
    resolve_llm_model,
)
from encounter_core.runner.patient_agent import build_patient_responder
from encounter_core.runner.router import oracle_route, run_router
from encounter_core.runner.llm_client import is_fatal_api_error


def is_fatal_record(record: dict) -> bool:
    """True when a case ended on a billing or auth error that every case will repeat."""
    error = record.get("error")
    return bool(error) and is_fatal_api_error(RuntimeError(str(error)))

from encounter_core.runner.vlm_client import build_vlm_responder, preflight_echo_frames, resolve_vlm_model_id, slug_model_id
from encounter_core.tools.context import ToolContext
from encounter_core.tools.loaders import load_backend_case, load_encounter, load_jsonl


def _is_ef_numeric_case(backend: dict) -> bool:
    echo = backend.get("echo_encounter") or {}
    if echo.get("question_type") != "numeric":
        return False
    question = (echo.get("question") or "").lower()
    hidden_q = ((backend.get("hidden_eval") or {}).get("question") or "").lower()
    return "ejection fraction" in question or "ejection fraction" in hidden_q


def _filter_case_ids(
    case_ids: list[str],
    backend_index: dict[str, dict],
    *,
    exclude_numeric: bool,
) -> list[str]:
    if not exclude_numeric:
        return case_ids
    kept = [cid for cid in case_ids if not _is_ef_numeric_case(backend_index[cid])]
    dropped = len(case_ids) - len(kept)
    if dropped:
        print(f"Excluded {dropped} numeric ejection-fraction case(s).")
    return kept


def _load_backend_index(path: Path) -> dict[str, dict]:
    return {r["case_id"]: r for r in load_jsonl(path)}


def _run_output_stem(
    physician_mode: str,
    patient_mode: str,
    eval_mode: str,
    llm_model: str,
    vlm_backend: str,
    vlm_model: str | None,
) -> str:
    llm_slug = slug_model_id(llm_model)
    if vlm_backend == "stub" or not vlm_model:
        vlm_slug = "no_vlm"
    else:
        vlm_slug = slug_model_id(vlm_model)
    return f"run_{physician_mode}_{patient_mode}_{eval_mode}_llm-{llm_slug}_vlm-{vlm_slug}"


def _route_llm(
    chat_client: ChatClient | None,
    opening: dict[str, Any],
    *,
    patient_private: dict[str, Any] | None = None,
    patient_responder: Any = None,
    max_questions: int = 2,
) -> dict[str, Any]:
    """LLM triage. Parse failures are labeled unparsed (scored wrong), not the GT specialty."""
    if chat_client is None:
        raise RuntimeError("LLM routing requires a chat client (--route llm).")
    try:
        return run_router(
            chat_client,
            opening,
            patient_private=patient_private,
            patient_responder=patient_responder,
            max_questions=max_questions,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "specialty": "unparsed",
            "reason": f"router failed ({exc})",
            "raw": getattr(exc, "raw", None),
            "mode": "llm_error",
            "error": str(exc),
            "interview": [],
            "n_questions": 0,
        }


def run_one(
    case_id: str,
    physician_mode: str,
    patient_mode: str,
    vlm_backend: str,
    vlm_model: str | None,
    model: str,
    max_steps: int,
    eval_mode: str,
    backend_path: Path,
    encounter_path: Path,
    *,
    route_mode: str = "oracle",
    route_only: bool = False,
    route_questions: int = 2,
    chat_options: dict[str, Any] | None = None,
    echo_structure_hint: bool = True,
    followup_question: bool = False,
) -> dict:
    backend = load_backend_case(case_id, backend_path)
    encounter = load_encounter(case_id, encounter_path)
    opening = encounter.get("encounter_start") or {}
    modality = detect_modality(backend)
    expected = expected_specialty(backend, modality)

    needs_llm = (not route_only and physician_mode == "llm") or route_mode == "llm"
    # Physician (and router) client. The patient gets its own client with the same
    # settings so its tokens are counted separately.
    chat_client = ChatClient(model=model, **(chat_options or {})) if (
        needs_llm or patient_mode == "llm"
    ) else None
    patient_client = (
        ChatClient(model=model, **(chat_options or {})) if patient_mode == "llm" else None
    )
    holder: dict[str, Any] = {"vlm": None, "router": None}

    def usage_by_role(followup: dict[str, Any] | None = None) -> dict[str, Any]:
        """Tokens per role for this case; the parts add up to the case total."""
        physician_all = dict(chat_client.token_usage) if chat_client is not None else None
        router = holder["router"]
        fu = (followup or {}).get("token_usage")
        roles: dict[str, Any] = {}
        if router and router.get("calls"):
            roles["router"] = router
        if physician_all is not None:
            roles["physician"] = usage_delta(usage_delta(physician_all, router), fu)
        if fu:
            roles["followup"] = fu
        if patient_client is not None:
            roles["patient"] = dict(patient_client.token_usage)
        vlm_usage = getattr(holder["vlm"], "token_usage", None) if holder["vlm"] else None
        if isinstance(vlm_usage, dict):
            roles["vlm"] = dict(vlm_usage)
        return roles

    try:
        out = _run_one_inner(
            case_id, backend, encounter, opening, modality, expected,
            chat_client=chat_client, patient_client=patient_client, holder=holder,
            physician_mode=physician_mode, patient_mode=patient_mode,
            vlm_backend=vlm_backend, vlm_model=vlm_model, model=model,
            max_steps=max_steps, eval_mode=eval_mode,
            route_mode=route_mode, route_only=route_only,
            route_questions=route_questions, chat_options=chat_options,
            echo_structure_hint=echo_structure_hint, followup_question=followup_question,
        )
    except Exception as exc:
        # Keep what this case spent before it failed; the caller saves it.
        roles = usage_by_role()
        exc.token_usage_by_role = roles  # type: ignore[attr-defined]
        exc.token_usage = sum_token_usage(list(roles.values()))  # type: ignore[attr-defined]
        raise
    roles = usage_by_role(out.get("followup"))
    out["token_usage_by_role"] = roles
    out["token_usage"] = sum_token_usage(list(roles.values()))
    if "vlm" in roles:
        out["vlm_token_usage"] = roles["vlm"]  # kept for older readers
    return out


def _run_one_inner(
    case_id, backend, encounter, opening, modality, expected, *,
    chat_client, patient_client, holder, physician_mode, patient_mode, vlm_backend,
    vlm_model, model, max_steps, eval_mode, route_mode,
    route_only, route_questions, chat_options, echo_structure_hint, followup_question,
) -> dict:
    patient_responder = None
    if route_mode == "llm" and route_questions > 0:
        patient_responder = build_patient_responder(
            encounter.get("patient_private") or {},
            mode=patient_mode,
            chat_client=patient_client,
        )

    if route_mode == "llm":
        routing = _route_llm(
            chat_client,
            opening,
            patient_private=encounter.get("patient_private") or {},
            patient_responder=patient_responder,
            max_questions=route_questions,
        )
        holder["router"] = dict(chat_client.token_usage)
    else:
        routing = oracle_route(expected)

    if route_only:
        return {
            "case_id": case_id,
            "dataset_modality": modality,
            "modality": modality,
            "physician_mode": "skipped",
            "patient_mode": patient_mode if route_questions else "skipped",
            "vlm_backend": "stub",
            "vlm_model": None,
            "llm_model": model,
            "eval_mode": "routing_only",
            "route_only": True,
            "route_mode": route_mode,
            "specialty": routing.get("specialty"),
            "expected_specialty": expected,
            "routing": routing,
            "submitted": False,
            "submission": None,
            "transcript": [],
            "tool_log": [],
            "error": routing.get("error"),
        }

    patient_responder = build_patient_responder(
        encounter.get("patient_private") or {},
        mode=patient_mode,
        chat_client=patient_client,
    )
    vlm_responder, resolved_vlm_model, resolved_vlm_backend = build_vlm_responder(
        backend=vlm_backend,
        model_id=vlm_model,
        chat_options=chat_options if vlm_backend == "openai" else None,
    )
    holder["vlm"] = vlm_responder

    ctx = ToolContext(
        backend=backend,
        encounter=encounter,
        eval_mode=eval_mode,
        patient_responder=patient_responder,
        vlm_responder=vlm_responder,
        vlm_backend=resolved_vlm_backend if vlm_responder else "stub",
    )
    ctx.route_mode = route_mode
    ctx.echo_structure_hint = echo_structure_hint
    ctx.followup_question = followup_question
    predicted = routing.get("specialty")
    if predicted in {"cardiology", "pulmonology"}:
        ctx.specialty = predicted  # type: ignore[assignment]
    else:
        ctx.specialty = "cardiology"
    ctx.routing = routing

    if physician_mode == "llm":
        if chat_client is None:
            raise RuntimeError("LLM physician mode requires ChatClient.")
        result = run_llm_encounter(
            ctx,
            chat_client=chat_client,
            max_steps=max_steps,
            llm_model=model,
            vlm_model=resolved_vlm_model,
        )
    else:
        raise ValueError(f"Unknown physician mode: {physician_mode}")

    out = result.to_dict()
    out["vlm_backend"] = resolved_vlm_backend if vlm_responder else "stub"
    out["specialty"] = routing.get("specialty")
    out["expected_specialty"] = expected
    return out

def _jobs_for_dataset(
    dataset: str,
    *,
    subset: str | None,
    case_id: str | None,
    exclude_numeric: bool,
    backend_override: Path | None,
    encounter_override: Path | None,
) -> list[dict[str, Any]]:
    spec = DATASETS[dataset]
    if subset == "additions":
        b_name, e_name = ADDITIONS_FILES[dataset]
        backend_path = backend_override or (spec.cases_dir / b_name)
        encounter_path = encounter_override or (spec.cases_dir / e_name)
        if not backend_path.is_file():
            raise SystemExit(f"No additions built for {dataset}: {backend_path} is missing.")
    else:
        backend_path = backend_override or (
            spec.backend_initial
        )
        encounter_path = encounter_override or (
            spec.encounter_initial
        )
    backend_index = _load_backend_index(backend_path.resolve())
    if case_id:
        case_ids = [case_id]
    elif subset == "additions":
        manifest = spec.cases_dir / "additions_manifest.json"
        case_ids = list(json.loads(manifest.read_text()).get("case_ids") or []) if manifest.exists() \
            else list(backend_index.keys())
    elif subset == "initial":
        manifest = spec.cases_dir / "initial_subset_manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text())
            case_ids = list(data.get("case_ids") or [])
            if not case_ids and data.get("cases"):
                case_ids = [c["case_id"] for c in data["cases"] if c.get("case_id")]
        else:
            case_ids = list(backend_index.keys())
    else:
        raise SystemExit("Provide --case-id or --subset initial")
    if dataset == "echo":
        present = [cid for cid in case_ids if cid in backend_index]
        if present:
            case_ids = _filter_case_ids(present, backend_index, exclude_numeric=exclude_numeric)
    return [
        {
            "case_id": cid,
            "dataset": dataset,
            "backend_path": backend_path,
            "encounter_path": encounter_path,
        }
        for cid in case_ids
    ]


def _collect_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.dataset == "mixed":
        jobs: list[dict[str, Any]] = []
        for name in ("echo", "cxr", "ecg"):
            jobs.extend(
                _jobs_for_dataset(
                    name,
                    subset=args.subset or "initial",
                    case_id=None,
                    exclude_numeric=args.exclude_numeric,
                    backend_override=None,
                    encounter_override=None,
                )
            )
        if args.case_id:
            jobs = [j for j in jobs if j["case_id"] == args.case_id]
        return jobs
    return _jobs_for_dataset(
        args.dataset,
        subset=args.subset,
        case_id=args.case_id,
        exclude_numeric=args.exclude_numeric,
        backend_override=args.backend,
        encounter_override=args.encounter,
    )


def _thinking_label(extra_body: dict) -> str | None:
    kwargs = extra_body.get("chat_template_kwargs") or {}
    if not kwargs.get("enable_thinking"):
        return None
    budget = kwargs.get("reasoning_budget")
    if kwargs.get("reasoning_effort"):   # Inkling: effort level instead of a budget
        return f"thinking_effort_{kwargs['reasoning_effort']}"
    return f"thinking_budget_{budget}" if budget else "thinking_on"


def _append_record(path: Path, record: dict) -> None:
    """Append one finished case to the run file and force it to disk."""
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# Settings that must match for a resumed run to belong to the same run.
from encounter_core.tools.registry import CHART_TOOLS as _CHART_TOOLS  # noqa: E402

RESUME_MUST_MATCH = (
    "dataset", "route_only", "route_questions", "physician_mode", "patient_mode",
    "eval_mode", "llm_preset", "llm_model", "llm_api", "reasoning_effort",
    "vlm_backend", "vlm_model", "exclude_numeric", "echo_structure_hint",
    "followup_question", "max_steps", "subset", "lab_tool",
)

# Cohort expansion (2026-11): new cases live beside the initial subset in the pack as
# *_additions files; `--subset additions` runs only those, so earlier runs stay valid.
ADDITIONS_FILES = {
    "echo": ("additions.jsonl", "encounter_start_additions.jsonl"),
    "cxr": ("cxr_case_bundles_additions.jsonl", "encounter_start_additions.jsonl"),
    "ecg": ("ecg_case_bundles_additions.jsonl", "encounter_start_additions.jsonl"),
}


def _resolve_resume(arg: Path, output_dir: Path, output_stem: str) -> Path | None:
    """'latest' = the newest unfinished run file of exactly these settings' file name
    (same dataset, model, vision model, structure option); otherwise the given path."""
    if str(arg) not in ("latest", "auto"):
        return arg
    import re as _re

    pat = _re.compile(_re.escape(output_stem) + r"_\d{8}T\d{6}Z\.jsonl$")
    files = sorted(
        (f for f in output_dir.glob(f"{output_stem}_*.jsonl") if pat.fullmatch(f.name)),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    for f in files:
        try:
            status = json.loads(f.open().readline()).get("run_config", {}).get("status")
        except (OSError, json.JSONDecodeError):
            continue
        if status != "complete":
            return f
        # 'auto' also reopens a finished run that still has error records.
        if str(arg) == "auto" and any(
            '"error": "' in line and json.loads(line).get("error") for line in f.open()
        ):
            return f
    if str(arg) == "auto":
        if files:
            print(f"--resume auto: {files[0].name} is complete with no error records, nothing to run.")
            raise SystemExit(0)
        return None   # no earlier run: start a new one
    raise SystemExit(f"--resume latest: no unfinished run file {output_stem}_<time>.jsonl in {output_dir}")


def _prepare_resume(path: Path, run_config: dict, jobs: list) -> tuple[list, list, list, Path]:
    """Load an earlier run file, check it used the same settings, and return
    (kept records, earlier unsaved token blocks, jobs still to run, output path).
    Records with an error are dropped and re-run (their tokens still count)."""
    if not path.exists():
        raise SystemExit(f"--resume: file not found: {path}")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows or "run_config" not in rows[0]:
        raise SystemExit(f"--resume: {path} has no run_config header")
    old = dict(rows[0]["run_config"])
    old.setdefault("subset", "initial")   # runs from before cohort expansion had no subset key
    old.setdefault("lab_tool", "off")     # runs from before request_labs
    diffs = [
        f"{k}: earlier={old.get(k)!r} now={run_config.get(k)!r}"
        for k in RESUME_MUST_MATCH
        if old.get(k) != run_config.get(k)
    ]
    if diffs:
        raise SystemExit("--resume: settings differ from the earlier run:\n  " + "\n  ".join(diffs))
    records = [r for r in rows[1:] if r.get("case_id")]
    kept = [r for r in records if not r.get("error")]
    done = {r["case_id"] for r in kept}
    earlier_unsaved = list((old.get("token_usage_total") or {}).get("earlier_unsaved_cases") or [])
    ab = (old.get("token_usage_total") or {}).get("aborted_case")
    if ab:
        earlier_unsaved.append({**ab, "reason": "earlier session aborted on this case"})
    for r in records:
        if r.get("error"):
            earlier_unsaved.append({
                "case_id": r["case_id"], "reason": "error record re-run",
                "token_usage": r.get("token_usage"),
                "token_usage_by_role": r.get("token_usage_by_role"),
            })
    todo = [j for j in jobs if j["case_id"] not in done]
    backup = path.with_name(path.name + f".bak_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    shutil.copy2(path, backup)
    print(f"Backed up the earlier file to {backup.name}", flush=True)
    sessions = list(old.get("sessions") or [
        {"started_at": old.get("started_at"), "n_cases_run": old.get("n_cases_run"),
         "aborted": old.get("aborted")}
    ])
    sessions.append({"started_at": run_config["started_at"], "resumed": True})
    run_config["started_at"] = old.get("started_at")
    run_config["sessions"] = sessions
    print(f"Resuming {path.name}: {len(kept)} cases kept, {len(todo)} to run"
          + (f", {len(records) - len(kept)} error record(s) re-run" if len(records) != len(kept) else ""),
          flush=True)
    return kept, earlier_unsaved, todo, path


def _run_token_totals(
    results: list, aborted_case_usage: dict | None, earlier_unsaved: list | None = None
) -> dict:
    """Run-wide tokens: every saved case, the case that aborted the run (if any), and,
    for a resumed run, tokens of earlier sessions' cases that were not kept (the case
    an earlier session aborted on, error records that were re-run)."""
    blocks = [r.get("token_usage") for r in results]
    by_role: dict[str, dict] = {}
    rows = [r.get("token_usage_by_role") or {} for r in results]
    for extra in [aborted_case_usage, *(earlier_unsaved or [])]:
        if extra:
            blocks.append(extra.get("token_usage"))
            rows.append(extra.get("token_usage_by_role") or {})
    for roles in rows:
        for role, usage in roles.items():
            by_role[role] = merge_token_usage(by_role.get(role), usage)
    return {
        "total": sum_token_usage(blocks),
        "by_role": by_role,
        "n_cases": len(results),
        "n_cases_missing_usage": sum(1 for r in results if not r.get("token_usage")),
        "aborted_case": aborted_case_usage,
        "earlier_unsaved_cases": earlier_unsaved or [],
    }


def _finalize_output(path: Path, run_config: dict, results: list) -> None:
    """Rewrite the file with the final header, atomically (temp file + rename)."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps({"run_config": run_config}, ensure_ascii=False) + "\n")
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a modality-agnostic clinical encounter")
    parser.add_argument(
        "--dataset",
        choices=["echo", "cxr", "ecg", "mixed"],
        default="echo",
        help="Case source (default: echo). mixed = echo+cxr+ecg initial subsets.",
    )
    parser.add_argument(
        "--route",
        choices=["oracle", "llm"],
        default="oracle",
        help="Specialty assignment: oracle from case modality, or LLM triage "
        "(CC+opening, optional patient questions).",
    )
    parser.add_argument(
        "--route-only",
        action="store_true",
        help="Score the triage router only (no specialist encounter). Use with --route llm "
        "and --dataset mixed.",
    )
    parser.add_argument(
        "--route-questions",
        type=int,
        default=2,
        help="Max ask_patient questions for the LLM router (default: 2; 0 = CC+opening only).",
    )
    parser.add_argument("--case-id", help="Single case_id to run")
    parser.add_argument("--subset", choices=["initial", "additions"],
                        help="Run all cases in a named subset (additions = cohort expansion cases only)")
    parser.add_argument(
        "--physician",
        choices=["llm"],
        default="llm",
        help="Physician agent: llm (the only mode; kept as a flag for the run_config)",
    )
    parser.add_argument(
        "--patient",
        choices=["rule", "llm"],
        default="rule",
        help="Patient agent for ask_patient: llm (the paper's runs) or rule (keyword fallback)",
    )
    parser.add_argument(
        "--eval-mode",
        choices=["diagnosis"],
        default="diagnosis",
        help="Eval mode: diagnosis (free-text submit_diagnosis, then the follow-up question)",
    )
    parser.add_argument(
        "--vlm",
        choices=["openai", "stub"],
        default="stub",
        help="Vision reader for read_echo / read_cxr (default: stub = no visual read). "
        "openai = the same vLLM server as --llm reads the echo frames / CXR images.",
    )
    parser.add_argument("--vlm-model", default=None, help="VLM model id")
    parser.add_argument("--llm", choices=sorted(LLM_PRESETS.keys()), default=None, help=LLM_PRESET_HELP)
    parser.add_argument("--model", default=None, help="Served model id (instead of --llm)")
    parser.add_argument("--max-steps", type=int, default=20, help="Max physician turns (llm mode)")
    parser.add_argument(
        "--exclude-numeric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude numeric ejection-fraction echo cases (default: true)",
    )
    parser.add_argument("--backend", type=Path, default=None)
    parser.add_argument("--encounter", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None,
                        help="Run file (.jsonl) or a folder to write the run into.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Finish an earlier run file: skip cases already saved without an error, "
        "run the rest into the same file. Refuses if any run setting differs. "
        "'latest' = the newest unfinished run file with these settings. "
        "'auto' = that file or a finished one with error records; a new run if none.",
    )
    parser.add_argument(
        "--echo-structure",
        choices=["include", "exclude"],
        default="include",
        help=(
            "Echo only. include (default, previous behaviour): the vision reader is told "
            "the MIMICEchoQA structure the question is about ('Focus structure: X'). "
            "exclude: the reader gets no structure and describes the whole clip. "
            "Scoring is unchanged either way. Output files get a _nostruct suffix."
        ),
    )
    parser.add_argument(
        "--followup-question",
        "--echoqa-followup",
        dest="followup_question",
        choices=["on", "off"],
        default="on",
        help=(
            "on (default): after submit_diagnosis the "
            "physician answers one multiple-choice question (context only, no tools); "
            "stored in the record's 'followup' field. echo: the EchoQA question and "
            "options (dataset order). cxr: primary admission diagnosis over the 9 "
            "pulmonary groups. ecg: primary admission diagnosis over the 12 cardiac "
            "groups. The open-ended diagnosis is recorded first "
            "and is not affected. off: no follow-up."
        ),
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=5,
        help=(
            "Stop after this many cases in a row end in an error. A billing or auth "
            "error stops the run at once. Default: 5."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("CONCURRENCY") or 1),
        help=(
            "Cases sent at the same time. The cohort is run in rounds of this size: "
            "a round's cases run together and the next round starts when all of them "
            "have finished (100 cases at 10 = 10 rounds of 10). Default 1 (one case "
            "at a time), or the CONCURRENCY env var."
        ),
    )
    args = parser.parse_args()

    if args.route_only and args.route != "llm":
        raise SystemExit("--route-only requires --route llm")
    if args.route_questions < 0:
        raise SystemExit("--route-questions must be >= 0")

    llm_model, llm_preset = resolve_llm_model(args.llm, args.model)
    llm_chat_options = chat_client_options(llm_preset)
    if args.vlm == "openai" and not args.vlm_model and is_hosted_vllm_preset(llm_preset):
        args.vlm_model = hosted_vllm_model(llm_preset)
    if args.route_only and args.dataset != "mixed":
        print(
            "WARNING: --route-only on a single modality is a weak router eval "
            "(only one expected specialty). Prefer --dataset mixed.",
            flush=True,
        )
    if not args.subset and not args.case_id:
        args.subset = "initial"

    jobs = _collect_jobs(args)
    if not jobs:
        raise SystemExit("No cases to run after filtering.")
    vlm_model_resolved = resolve_vlm_model_id(args.vlm, args.vlm_model)
    if any(j.get("dataset") == "ecg" for j in jobs) and not args.route_only:
        from encounter_core.tools.imaging.ecg_hybrid import assert_ecg_hybrid_ready

        assert_ecg_hybrid_ready()
        print("ECG hybrid readout: wfdb + neurokit2 + ECGFounder weights OK", flush=True)
    if llm_chat_options.get("base_url"):
        print(f"LLM: {llm_model} via {llm_chat_options['base_url']} (preset={llm_preset})", flush=True)

    backend_index: dict[str, dict] = {}
    for job in jobs:
        backend_index.update(_load_backend_index(Path(job["backend_path"]).resolve()))

    if not args.route_only and any(j["dataset"] == "echo" for j in jobs):
        try:
            preflight_echo_frames(args.vlm, vlm_model_resolved)
        except RuntimeError as exc:
            raise SystemExit(f"ERROR: {exc}")

    output_dir = AGENTS_ROOT / "outputs" / "encounters" if args.dataset == "mixed" else DATASETS[args.dataset].outputs
    # --output may name a folder (no .jsonl suffix): the run is written there and
    # --resume latest looks there too (scripts use one folder per model and batch).
    if args.output is not None and args.output.suffix != ".jsonl":
        output_dir, args.output = args.output, None
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_stem = f"{args.dataset}_{args.route}_" + (
        "route_only_" if args.route_only else ""
    ) + _run_output_stem(
        "skipped" if args.route_only else args.physician,
        "skipped" if args.route_only else args.patient,
        "routing" if args.route_only else args.eval_mode,
        llm_model,
        "stub" if args.route_only else args.vlm,
        None if args.route_only else vlm_model_resolved,
    )
    if args.echo_structure == "exclude":
        output_stem += "_nostruct"
    if args.subset == "additions":
        output_stem += "_additions"
    output_path = args.output or (output_dir / f"{output_stem}_{stamp}.jsonl")
    if output_path.is_dir():
        output_path = output_path / f"{output_stem}_{stamp}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_config = {
        "dataset": args.dataset,
        "subset": args.subset or "case",
        "lab_tool": "request_labs" if "request_labs" in _CHART_TOOLS else "off",
        "route_only": args.route_only,
        "route_questions": args.route_questions,
        # Route-only runs record "scripted" here (the old default; no physician runs),
        # so --resume still matches the route-only runs made before the cleanup.
        "physician_mode": "scripted" if args.route_only else args.physician,
        "patient_mode": args.patient,
        "eval_mode": args.eval_mode,
        "llm_preset": llm_preset,
        "llm_model": llm_model,
        "llm_base_url": llm_chat_options.get("base_url") or os.environ.get("OPENAI_BASE_URL"),
        "llm_api": "chat_completions",
        "reasoning_effort": ((llm_chat_options.get("extra_body") or {}).get("reasoning_effort"))
        # Local models with a thinking switch (Qwen, Gemma): None = off, as in earlier runs.
        # A thinking budget in tokens (Nemotron) is recorded as thinking_budget_<n>.
        or _thinking_label(llm_chat_options.get("extra_body") or {})
        or ("thinking_on" if llm_chat_options.get("system_flag") == "/think" else None),
        "vlm_backend": args.vlm,
        "vlm_model": vlm_model_resolved,
        "exclude_numeric": args.exclude_numeric,
        "echo_structure_hint": args.echo_structure == "include",
        "followup_question": args.followup_question == "on",
        "max_steps": args.max_steps,
        "concurrency": max(1, args.concurrency),
        "n_cases": len(jobs),
        "case_ids": [j["case_id"] for j in jobs],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    results = []
    earlier_unsaved: list = []
    if args.resume:
        resume_path = _resolve_resume(args.resume, output_dir, output_stem)
        if resume_path is None:   # --resume auto with no earlier run file
            args.resume = None
        else:
            results, earlier_unsaved, jobs, output_path = _prepare_resume(resume_path, run_config, jobs)
    consecutive_errors = 0
    aborted: str | None = None
    aborted_case_usage: dict | None = None
    # Write the header now and append each case as it finishes, so a crash, a
    # kill or a power cut keeps every completed case. status stays "running"
    # until the run ends, which makes a truncated file easy to spot.
    run_config["status"] = "running"
    jobs_ran: list[str] = []
    with output_path.open("w") as f:
        f.write(json.dumps({"run_config": run_config}, ensure_ascii=False) + "\n")
        for row in results:  # resumed run: the cases kept from earlier sessions
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    save_lock = threading.Lock()

    def describe(record: dict) -> str:
        sub = record.get("submission") or {}
        route_note = f" route={record.get('specialty')}/{record.get('expected_specialty')}"
        if args.route_only:
            nq = (record.get("routing") or {}).get("n_questions", 0)
            return (
                f"  {route_note}  q={nq}  "
                f"reason={(record.get('routing') or {}).get('reason', '')[:80]!r}"
            )
        preview = (sub.get("finding") or "")[:60]
        err = record.get("error")
        err_note = f" error={err[:120]!r}" if err else ""
        return f"  submitted={record.get('submitted')} finding={preview!r} tools={len(record.get('tool_log', []))}{route_note}{err_note}"

    def run_job(job: dict) -> tuple[dict, bool]:
        """Run one case and save it as soon as it finishes. Returns (record, fatal).
        fatal = billing or auth error that every case would repeat: the record is not
        saved, only its token usage is kept."""
        cid = job["case_id"]
        try:
            record = run_one(
                case_id=cid,
                physician_mode=args.physician,
                patient_mode=args.patient,
                vlm_backend=args.vlm,
                vlm_model=args.vlm_model,
                model=llm_model,
                max_steps=args.max_steps,
                eval_mode=args.eval_mode,
                backend_path=Path(job["backend_path"]),
                encounter_path=Path(job["encounter_path"]),
                route_mode=args.route,
                route_only=args.route_only,
                route_questions=args.route_questions,
                chat_options=llm_chat_options,
                echo_structure_hint=args.echo_structure == "include",
                followup_question=args.followup_question == "on",
            )
        except Exception as exc:  # noqa: BLE001
            record = {
                "case_id": cid,
                "physician_mode": args.physician,
                "patient_mode": args.patient,
                "vlm_backend": args.vlm,
                "vlm_model": vlm_model_resolved,
                "llm_model": llm_model,
                "eval_mode": args.eval_mode,
                "submitted": False,
                "submission": None,
                "transcript": [],
                "tool_log": [],
                "error": str(exc),
                # Tokens the case spent before it failed.
                "token_usage": getattr(exc, "token_usage", None),
                "token_usage_by_role": getattr(exc, "token_usage_by_role", None),
            }
        # The encounter loop turns API failures into record["error"] instead of
        # raising, so the record is checked whichever way the case ended.
        fatal = is_fatal_record(record)
        with save_lock:   # one writer at a time; lines of different cases never mix
            if fatal:
                print(f"{job['dataset']}:{cid}\n  ERROR: {record['error']}", flush=True)
            else:
                _append_record(output_path, record)
                print(f"{job['dataset']}:{cid}\n{describe(record)}", flush=True)
        return record, fatal

    # Rounds of --concurrency cases: a round's cases run at the same time, the next
    # round starts when all of them are saved. Concurrency 1 = one case at a time.
    concurrency = max(1, args.concurrency)
    rounds = [jobs[i:i + concurrency] for i in range(0, len(jobs), concurrency)]
    for round_no, round_jobs in enumerate(rounds, start=1):
        if concurrency > 1:
            print(
                f"Round {round_no}/{len(rounds)}: {len(round_jobs)} cases at once "
                f"({', '.join(j['case_id'] for j in round_jobs)})",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=len(round_jobs)) as pool:
                outcomes = list(pool.map(run_job, round_jobs))
        else:
            print(f"Running {round_jobs[0]['dataset']}:{round_jobs[0]['case_id']} ...", flush=True)
            outcomes = [run_job(round_jobs[0])]
        for job, (record, fatal) in zip(round_jobs, outcomes):
            cid = job["case_id"]
            if fatal:
                usage = {
                    "case_id": cid,
                    "token_usage": record.get("token_usage"),
                    "token_usage_by_role": record.get("token_usage_by_role"),
                }
                if aborted is None:
                    # Every remaining case would fail the same way (no credit, bad key).
                    aborted = f"fatal API error on {cid}: {record['error']}"
                    aborted_case_usage = usage
                else:   # more cases of the same round hit it: keep their tokens too
                    earlier_unsaved.append({**usage, "reason": "fatal API error, same round"})
                continue
            results.append(record)
            jobs_ran.append(cid)
            consecutive_errors = consecutive_errors + 1 if record.get("error") else 0
            if consecutive_errors >= args.max_consecutive_errors and aborted is None:
                aborted = (
                    f"{consecutive_errors} cases in a row ended in an error; stopping so a "
                    "broken setup does not log an error for every case"
                )
        if aborted:
            break

    if aborted:
        print(f"STOP: {aborted}", flush=True)
    run_config["aborted"] = aborted
    run_config["n_cases_run"] = len(results)
    run_config["token_usage_total"] = _run_token_totals(results, aborted_case_usage, earlier_unsaved)
    if args.resume:
        run_config["sessions"][-1].update({"n_cases_run": len(jobs_ran), "aborted": aborted})
    if args.resume or concurrency > 1:   # the file is kept in cohort order
        order = {c: i for i, c in enumerate(run_config.get("case_ids") or [])}
        results.sort(key=lambda r: order.get(r.get("case_id"), len(order)))
    run_config["status"] = "aborted" if aborted else "complete"
    _finalize_output(output_path, run_config, results)

    print("=" * 60)
    print(f"Wrote {len(results)} encounters → {output_path}")
    tt = run_config["token_usage_total"]
    tot = tt["total"]
    print(
        f"Tokens (whole run): prompt={tot.get('prompt_tokens', 0):,} "
        f"completion={tot.get('completion_tokens', 0):,} total={tot.get('total_tokens', 0):,} "
        f"calls={tot.get('calls', 0)} calls_missing_usage={tot.get('calls_missing_usage', 0)}"
    )
    for role, u in tt["by_role"].items():
        print(f"  {role:<9} total={u.get('total_tokens', 0):,} calls={u.get('calls', 0)}")
    print(f"Dataset: {args.dataset}  Route: {args.route}" + ("  [route-only]" if args.route_only else ""))
    if not args.route_only:
        print(f"Physician: {args.physician}  Patient: {args.patient}")
        print(f"Eval mode: {args.eval_mode}")
    print(f"LLM model: {llm_model}" + (f" (preset: {llm_preset})" if llm_preset else ""))
    if not args.route_only:
        print(f"VLM: {args.vlm} ({vlm_model_resolved or 'none'})")

    from encounter_core.eval.score_encounter import default_scores_path
    from encounter_core.eval.routing_metrics import score_routing

    score_summary: dict[str, Any] = {
        "source_run": str(output_path.resolve()),
        "run_config": run_config,
        "modes": ["routing"],
    }
    routing = score_routing(results)
    score_summary["routing"] = routing
    print(
        f"Routing accuracy: {routing.get('n_correct')}/{routing.get('n_scored')} "
        f"({routing.get('accuracy')})  macro-F1={routing.get('macro_f1')}  "
        f"weighted-F1={routing.get('weighted_f1')}  parse-errors={routing.get('n_parse_error')}"
    )

    trace_outcomes: list[bool | None] | None = None
    if not args.route_only:
        from encounter_core.eval.finding_match import score_diagnosis_gt

        diag = score_diagnosis_gt(results, backend_index)
        score_summary["diagnosis_gt"] = diag
        score_summary["modes"].append("diagnosis_gt")
        trace_outcomes = [
            case.get("diagnosis_match")
            if isinstance(case.get("diagnosis_match"), bool)
            else None
            for case in diag.get("per_case", [])
        ]
        n = diag["n_submitted"]
        acc = diag.get("accuracy")
        if diag.get("n_scored") == 0:
            print("Diagnosis (study report) rules: not scored (rule matcher off for this modality; use GREEN)")
        else:
            print(f"Diagnosis (study report) accuracy: {diag['n_correct']}/{diag.get('n_scored', n)}"
                  + (f" ({acc:.1%})" if acc is not None else ""))
        pg = diag.get("pulmonary_group") or {}
        if pg.get("n_with_label"):
            print(
                "  CXR pulmonary-group (secondary, not impression): "
                f"acc={pg.get('accuracy')}  macro-F1={pg.get('macro_f1')}  "
                f"weighted-F1={pg.get('weighted_f1')}"
            )
        else:
            print(f"  group macro-F1={diag.get('macro_f1')}  weighted-F1={diag.get('weighted_f1')}")
        by_r = diag.get("by_routing") or {}
        ok = by_r.get("correctly_routed") or {}
        bad = by_r.get("misrouted") or {}
        print(f"  correctly routed diagnosis acc={ok.get('accuracy')}  misrouted acc={bad.get('accuracy')}")
    if not args.route_only:
        from encounter_core.eval.trace_eval import score_traces

        if trace_outcomes is not None and len(trace_outcomes) != len(results):
            trace_outcomes = None
        trace = score_traces(results, outcomes=trace_outcomes)
        score_summary["trace"] = trace
        score_summary["modes"].append("trace")
        print(
            f"Trace process mean={trace.get('mean_process_score')}  "
            f"valid={trace.get('n_valid_traces')}/{trace.get('n_applicable')}  "
            f"macro-F1={trace.get('macro_f1')}  weighted-F1={trace.get('weighted_f1')}"
        )

    scores_path = default_scores_path(output_path)
    scores_path.write_text(json.dumps(score_summary, indent=2))
    print(f"Wrote scores → {scores_path}")

    if aborted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
