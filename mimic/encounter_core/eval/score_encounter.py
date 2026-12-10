"""
Score encounter run JSONL.

Modes (can run together):
  --diagnosis_gt  Rule match of the final diagnosis against the study ground truth (kept for
                  the per-case table and routing splits); with follow-up answers in the run it
                  also scores the follow-up question (echo: EchoQA option; CXR / ECG: primary
                  admission diagnosis group, strict + lenient).
  --followup      Only the follow-up question.
  --green-echo    GREEN judge (echo structure, CXR impression, ECG machine report).
  --routing       Specialty routing vs expected_specialty.
  --trace         Tool-trace process scores (on by default; pooled_summary.py reads them).

Usage (scripts/run_eval.sh runs this once per run file and judge):
  python -m encounter_core.eval.score_encounter run.jsonl --backend <cases.jsonl> \\
      --diagnosis_gt --green-echo --judge-model qwen3.5-9b-server --output run_scores_judge-qwen9.json

Writes <run_stem>_scores.json by default (use --no-save for stdout only).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from encounter_core.eval.finding_match import (
    score_cxr_dx,
    score_diagnosis_gt,
    score_echoqa,
    score_ecg_dx,
)
from encounter_core.eval.green_echo import score_green_echo
from encounter_core.eval.routing_metrics import score_routing
from encounter_core.eval.trace_eval import score_traces


def default_scores_path(run_path: Path) -> Path:
    """Default score summary path next to the encounter run JSONL."""
    return run_path.with_name(f"{run_path.stem}_scores.json")


def load_run_jsonl(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    run_config: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("run_config") is not None and "case_id" not in row:
                run_config = row.get("run_config")
                continue
            if row.get("case_id"):
                rows.append(row)
    return run_config, rows


def load_backend_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for line in path.read_text().strip().split("\n"):
        if line.strip():
            row = json.loads(line)
            index[row["case_id"]] = row
    return index


def _require_backend(path: Path | None, flag: str) -> Path:
    if path is None:
        from encounter_core.datasets import ECHO

        default = ECHO.backend_initial
        if default.exists():
            print(f"{flag}: using default backend {default}", flush=True)
            return default
        raise SystemExit(
            f"{flag} requires --backend pointing to case bundles JSONL "
            f"(looked for {default})"
        )
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise SystemExit(
            f"{flag}: backend not found: {path} "
            f"(resolved {resolved})."
        )
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Score encounter run outputs")
    parser.add_argument("runs", nargs="+", type=Path, help="Encounter run JSONL file(s)")
    parser.add_argument(
        "--backend",
        type=Path,
        default=None,
        help="Backend case bundles (required for --diagnosis_gt)",
    )
    parser.add_argument(
        "--routing",
        action="store_true",
        help="Score specialty routing vs expected_specialty (accuracy / macro-F1 / weighted-F1)",
    )
    parser.add_argument(
        "--diagnosis_gt",
        action="store_true",
        help="Score physician finding vs study-report ground truth "
        "(CXR: impression; ECG: machine cart report; echo: EchoQA-scoped sentence)",
    )
    parser.add_argument(
        "--followup",
        "--echoqa",
        dest="echoqa",
        action="store_true",
        help=(
            "Score the post-diagnosis follow-up answers (record 'followup'): echo EchoQA vs "
            "correct_option, CXR / ECG primary diagnosis (strict + lenient). Also runs "
            "automatically with --diagnosis_gt when the run has follow-ups."
        ),
    )
    parser.add_argument(
        "--green-echo",
        "--green",
        dest="green_echo",
        action="store_true",
        help="GREEN-like LLM eval vs oracle excerpt (echo structure, CXR impression, ECG machine report)",
    )
    parser.add_argument(
        "--trace",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Score ordered tool traces (default: enabled; use --no-trace to disable). "
            "Allows get_visit_context before ask_patient, but requires patient interaction "
            "before imaging order, order before read, and read before terminal submission."
        ),
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge preset for --green-echo, e.g. qwen3.5-9b-server (see scripts/run_eval.sh)",
    )
    parser.add_argument(
        "--judge-timeout",
        type=int,
        default=int(os.environ.get("JUDGE_TIMEOUT", "300")),
        help="Seconds to wait per judge LLM call (default: 300; env JUDGE_TIMEOUT)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write summary JSON here (default: <run_stem>_scores.json beside the input JSONL)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="With --output: keep the scores already in that file and add the ones "
        "computed now (used by scripts/run_eval.sh to add scores to a judged run)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print summary to stdout only; do not write a scores file",
    )
    args = parser.parse_args()

    if (
        not args.diagnosis_gt
        and not args.echoqa
        and not args.green_echo
        and not args.routing
        and args.trace is not True
    ):
        args.diagnosis_gt = True
        args.routing = True

    if args.green_echo:
        if not args.judge_model:
            raise SystemExit("--green-echo needs --judge-model (e.g. qwen3.5-9b-server)")
        from encounter_core.runner.model_presets import chat_client_options

        opts = chat_client_options(args.judge_model)
        if opts.get("base_url"):
            print(f"Judge LLM: {args.judge_model} via {opts['base_url']}", flush=True)

    all_records: list[dict[str, Any]] = []
    run_config: dict[str, Any] | None = None
    source_runs: list[str] = []
    for path in args.runs:
        cfg, rows = load_run_jsonl(path)
        if cfg and run_config is None:
            run_config = cfg
        source_runs.append(str(path.resolve()))
        all_records.extend(rows)

    summary: dict[str, Any] = {
        "source_runs": source_runs,
        "run_config": run_config,
        "n_cases": len(all_records),
        "n_submitted": sum(1 for r in all_records if r.get("submitted")),
        "modes": [],
    }

    if args.routing:
        routing = score_routing(all_records)
        summary["routing"] = routing
        summary["modes"].append("routing")

    backend_index: dict[str, dict[str, Any]] | None = None
    need_backend = args.diagnosis_gt or args.green_echo or args.echoqa
    backend_path: Path | None = None
    if need_backend:
        backend_path = _require_backend(args.backend, "--backend")
        backend_index = load_backend_index(backend_path)

    if args.diagnosis_gt:
        diag = score_diagnosis_gt(all_records, backend_index or {})
        summary["diagnosis_gt"] = diag
        summary["modes"].append("diagnosis_gt")

    has_followup = any(r.get("followup") or r.get("echoqa") for r in all_records)
    if args.echoqa or (args.diagnosis_gt and has_followup):
        if backend_index is None:
            backend_index = load_backend_index(_require_backend(args.backend, "--backend"))
        echoqa = score_echoqa(all_records, backend_index)
        if echoqa is not None:
            summary["echoqa"] = echoqa
            summary["modes"].append("echoqa")
        cxr_dx = score_cxr_dx(all_records, backend_index)
        if cxr_dx is not None:
            summary["cxr_primary_dx"] = cxr_dx
            summary["modes"].append("cxr_primary_dx")
        ecg_dx = score_ecg_dx(all_records, backend_index)
        if ecg_dx is not None:
            summary["ecg_primary_dx"] = ecg_dx
            summary["modes"].append("ecg_primary_dx")
        if echoqa is None and cxr_dx is None and ecg_dx is None and args.echoqa:
            print("Note: no follow-up answers in these runs.", flush=True)

    if args.green_echo:
        print(
            f"Scoring GREEN ({args.judge_model}, timeout={args.judge_timeout}s)...",
            flush=True,
        )
        green = score_green_echo(
            all_records,
            backend_index or {},
            judge_model=args.judge_model,
            judge_timeout=args.judge_timeout,
        )
        summary["green"] = green
        summary["modes"].append("green")

    if args.trace is not False:
        outcomes: list[bool | None] | None = None
        if summary.get("diagnosis_gt"):
            outcomes = [
                case.get("diagnosis_match")
                if isinstance(case.get("diagnosis_match"), bool)
                else None
                for case in summary["diagnosis_gt"].get("per_case", [])
            ]
        if outcomes is not None and len(outcomes) != len(all_records):
            outcomes = None
        trace = score_traces(all_records, outcomes=outcomes)
        summary["trace"] = trace
        summary["modes"].append("trace")

    print(json.dumps(summary, indent=2))

    if args.no_save:
        return

    out_path = args.output or default_scores_path(args.runs[0].resolve())
    if out_path.exists() and (args.output is None or args.merge):
        try:
            prev = json.loads(out_path.read_text())
        except json.JSONDecodeError:
            prev = {}
        for key in (
            "routing",
            "diagnosis_gt",
            "echoqa",
            "cxr_primary_dx",
            "ecg_primary_dx",
            "green",
            "green_echo",
            "trace",
        ):
            if key not in summary and key in prev:
                summary[key] = prev[key]
                if key not in summary["modes"]:
                    summary["modes"].append(key)
        if prev.get("run_config") and not summary.get("run_config"):
            summary["run_config"] = prev["run_config"]
        if prev.get("source_run") and "source_run" not in summary:
            summary["source_run"] = prev["source_run"]

    if "green_echo" in summary and "green" not in summary:
        summary["green"] = summary.pop("green_echo")
    else:
        summary.pop("green_echo", None)
    if summary.get("green"):
        summary["green"]["mode"] = "green"
    modes: list[str] = []
    for m in summary.get("modes") or []:
        name = "green" if m == "green_echo" else m
        if name not in modes:
            modes.append(name)
    summary["modes"] = modes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote scores → {out_path}", flush=True)


if __name__ == "__main__":
    main()
