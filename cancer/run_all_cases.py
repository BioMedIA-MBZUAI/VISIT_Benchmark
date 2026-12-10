"""Run one resumable experiment over every case of one cancer (liver, kidney, or pancreas)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cancer_agentic import api_errors
from cancer_agentic.cancers import CANCER_KEYS, DEFAULT_CANCER, get_profile
from cancer_agentic.config import SETTINGS
from cancer_agentic.context import EncounterContext
from cancer_agentic.dataset import select_cases
from cancer_agentic.model_presets import LLM_CHOICES, apply_llm_preset
from cancer_agentic.physician import run_llm_physician, tool_use_summary
from cancer_agentic.segmentation import SegmentationTimeout


def _partial_encounter(context: EncounterContext | None) -> dict[str, Any]:
    """Keep the tool log of a case that ended before it submitted a report."""
    if context is None:
        return {}
    partial = {
        "tool_log": context.state.tool_log,
        "tool_call_count": len(context.state.tool_log),
        **tool_use_summary(context),
    }
    if context.token_usage:
        # Tokens were billed even though the case never submitted.
        partial["token_usage"] = dict(context.token_usage)
    return partial


MASK_FILE_NAMES = {
    "liver": (
        "organs_total.nii.gz",
        "liver_vessels.nii.gz",
        "liver_segments.nii.gz",
        "liver_lesions.nii.gz",
    ),
    "kidney": ("kidney_organs_total.nii.gz", "kidney_lesions.nii.gz"),
    "pancreas": (
        "pancreas_organs_total.nii.gz",
        "organs.nii.gz",
        "pancreas_lesions.nii.gz",
    ),
}


def _mask_files(case_id: str, cancer: str = DEFAULT_CANCER) -> dict[str, str]:
    """Saved segmentation masks for a case that exist on disk."""
    folder = SETTINGS.output_dir / "segmentations" / case_id
    return {
        name.removesuffix(".nii.gz"): str(folder / name)
        for name in MASK_FILE_NAMES[cancer]
        if (folder / name).is_file()
    }


def _save_report_file(output: Path, case_id: str, report: str) -> Path:
    """Write the submitted report as plain text next to the JSONL file."""
    folder = output.with_name(f"{output.stem}_reports")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case_id}.txt"
    path.write_text(report, encoding="utf-8")
    return path


def _reasoning_effort(call_options: dict[str, Any] | None) -> str | None:
    """Effort sent to the model: Claude's effort, GPT's reasoning effort, or none."""
    if call_options is None:
        from cancer_agentic.physician import local_reasoning_effort

        return local_reasoning_effort()
    options = call_options
    effort = options.get("claude_effort") or options.get("reasoning_effort")
    if not effort:
        effort = (options.get("extra_body") or {}).get("reasoning_effort")
    return effort


def _llm_api(call_options: dict[str, Any] | None) -> str:
    options = call_options or {}
    if options.get("claude_effort"):
        return "messages"
    if options.get("use_responses"):
        return "responses"
    return "chat_completions"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _model_slug(model: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in model).strip("_")


def _default_output(model: str, cancer: str = DEFAULT_CANCER) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        SETTINGS.output_dir
        / "encounters"
        / f"{cancer}_{_model_slug(model)}_{stamp}.jsonl"
    )


def _completed_case_ids(output: Path) -> set[str]:
    completed: set[str] = set()
    if not output.is_file():
        return completed
    with output.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "case" and (
                row.get("submitted") or row.get("skipped")
            ):
                completed.add(str(row["case_id"]))
    return completed


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def _run_state(output: Path) -> dict[str, Any]:
    """Final state of every case in the file, across all invocations of this run."""
    submitted: set[str] = set()
    timed_out: set[str] = set()
    seen: list[str] = []
    error_rows = 0
    if output.is_file():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("record_type") != "case":
                    continue
                case_id = str(row["case_id"])
                if case_id not in seen:
                    seen.append(case_id)
                if row.get("submitted"):
                    submitted.add(case_id)
                elif row.get("skipped"):
                    timed_out.add(case_id)
                if row.get("error"):
                    error_rows += 1
    failed = [c for c in seen if c not in submitted and c not in timed_out]
    return {
        "submitted": sorted(submitted),
        "timed_out": sorted(timed_out - submitted),
        "failed": failed,
        "error_rows": error_rows,
    }


def _write_summary(
    output: Path,
    *,
    total_cases: int,
    started_at: float,
    aborted: str | None = None,
) -> Path:
    """Summary of the file as a whole. A timeout is not counted as submitted."""
    summary_path = output.with_name(f"{output.stem}_summary.json")
    state = _run_state(output)
    summary = {
        "run_file": str(output),
        "n_cases": total_cases,
        "n_submitted": len(state["submitted"]),
        "n_timed_out": len(state["timed_out"]),
        "timed_out_case_ids": state["timed_out"],
        "n_failed": len(state["failed"]),
        "failed_case_ids": state["failed"],
        "n_error_rows_in_file": state["error_rows"],
        "aborted": aborted,
        "elapsed_seconds_this_invocation": round(time.monotonic() - started_at, 2),
        "finished_at": _utc_now(),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary_path


# The physician prompt version written to run_config. Only the "unordered"
# prompt (no ordered tool list, tools shuffled per case) is kept in this code.
PROMPT_VERSION = "unordered"

# Settings that must match when --resume appends to an existing file, so one
# file never mixes two experimental conditions.
RESUME_MUST_MATCH = (
    "cancer",
    "physician",
    "model",
    "reasoning_effort",
    "llm_api",
    "use_reference_tumor_mask",
    "max_tool_calls",
)


def _check_resume_config(output: Path, new: dict[str, Any]) -> None:
    """Refuse to resume a file that was started with different settings."""
    with output.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "run_config":
                old = row
                break
        else:
            return
    # Files written before a field existed do not record it; skip those fields.
    different = {
        key: (old[key], new.get(key))
        for key in RESUME_MUST_MATCH
        if key in old and old[key] != new.get(key)
    }
    # Files without the field used an older prompt.
    old_prompt = old.get("prompt_version", "previous")
    if old_prompt != new.get("prompt_version"):
        different["prompt_version"] = (old_prompt, new.get("prompt_version"))
    if different:
        detail = "; ".join(f"{k}: file has {a!r}, this run {b!r}" for k, (a, b) in different.items())
        raise SystemExit(
            f"{output} was started with different settings ({detail}). "
            "Choose another --output so the two conditions are not mixed."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the physician over all cases of one cancer cohort "
            "(initial_<cancer>_dataset_metadata.csv)."
        )
    )
    parser.add_argument(
        "--cancer",
        choices=CANCER_KEYS,
        default=DEFAULT_CANCER,
        help="Cancer cohort and toolset. Each run covers one cancer. Default: liver.",
    )
    parser.add_argument(
        "--llm",
        choices=LLM_CHOICES,
        help=(
            "Hosted physician. gpt-6.1-terra, gpt-6.1-sol and gpt-6-astra use OPENAI_API_KEY; "
            "claude-opus-5-5 and claude-sonnet-5-5 use ANTHROPIC_API_KEY; gemini-4-argon and "
            "gemini-3.8-flash use GEMINI_API_KEY. Omit this to use the local Qwen server."
        ),
    )
    parser.add_argument(
        "--model",
        default=SETTINGS.llm_model,
        help=f"Physician model on --base-url. Default: {SETTINGS.llm_model} (QWEN_MODEL).",
    )
    parser.add_argument(
        "--base-url",
        default=SETTINGS.llm_base_url,
        help=f"OpenAI-compatible base URL. Default: {SETTINGS.llm_base_url} (QWEN_BASE_URL).",
    )
    parser.add_argument(
        "--api-key",
        default="not-needed",
        help="Key for --base-url (a local vLLM server needs none). Hosted presets read their own key.",
    )
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-tool-calls", type=int, default=20)
    parser.add_argument(
        "--case-timeout-minutes",
        type=float,
        default=15,
        help="Skip a case when it exceeds this wall-clock limit. Default: 15.",
    )
    parser.add_argument(
        "--segmentation-device",
        choices=("cuda", "cpu", "mps"),
        default=SETTINGS.nnunet_device,
    )
    parser.add_argument("--conda-env", default=SETTINGS.conda_env)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--max-voxels-millions",
        type=float,
        help="Skip CTs with more voxels than this (millions). Applied before --limit.",
    )
    parser.add_argument(
        "--cohort",
        choices=("expanded", "original", "none"),
        default="expanded",
        help="Benchmark cohort (overrides --max-voxels-millions and --limit). "
        "expanded (default, the paper's cohort: liver 110, kidney 53, pancreas 29) = "
        "the original cases plus the v2 additions under the size cap; original = the "
        "capped original cases only; none = every case, filtered by the two options below.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run only the first N cases left after exclusions and the size cap.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip submitted case IDs already present in --output.",
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=5,
        help=(
            "Stop the batch after this many cases in a row end in an error. "
            "A billing or auth error stops it at once. Default: 5."
        ),
    )
    parser.add_argument(
        "--use-reference-tumor-mask",
        action="store_true",
        help="Give the agent the CancerVerse reference lesion mask instead of the "
        "predicted one (the GT-mask ablation).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.cohort == "none":
        args.cohort = None
    apply_llm_preset(args)
    cases, skipped_large = select_cases(
        max_voxels_millions=args.max_voxels_millions,
        limit=args.limit,
        cancer=args.cancer,
        cohort=args.cohort,
    )
    print(
        f"Cohort ({args.cancer}): {len(cases)} cases"
        + (f"; skipped as too large: {', '.join(skipped_large)}" if skipped_large else ""),
        flush=True,
    )
    output = args.output or _default_output(args.model, args.cancer)
    output = output.resolve()
    if output.exists() and not args.resume:
        raise SystemExit(
            f"Output already exists: {output}. Use --resume or choose another --output."
        )

    completed = _completed_case_ids(output) if args.resume else set()
    run_config = {
        "record_type": "run_config",
        "started_at": _utc_now(),
        "cancer": args.cancer,
        "metadata_csv": str(get_profile(args.cancer).metadata_csv()),
        "metadata_v2_csv": str(get_profile(args.cancer).additions_csv()),
        "cohort": args.cohort,
        "n_cases": len(cases),
        "max_voxels_millions": args.max_voxels_millions,
        "limit": args.limit,
        "skipped_too_large": skipped_large,
        "case_ids": [case.case_id for case in cases],
        "physician": "llm",
        "llm_preset": args.llm,
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": _reasoning_effort(getattr(args, "call_options", None)),
        "llm_api": _llm_api(getattr(args, "call_options", None)),
        "segmentation_device": args.segmentation_device,
        "conda_env": args.conda_env,
        "max_tool_calls": args.max_tool_calls,
        "case_timeout_minutes": args.case_timeout_minutes,
        "use_reference_tumor_mask": args.use_reference_tumor_mask,
        "prompt_version": PROMPT_VERSION,
    }
    if output.exists():
        _check_resume_config(output, run_config)
    else:
        _append_jsonl(output, run_config)

    started_at = time.monotonic()
    failed: list[str] = []
    consecutive_errors = 0
    aborted: str | None = None
    for index, case in enumerate(cases, start=1):
        if case.case_id in completed:
            print(f"[{index}/{len(cases)}] skip {case.case_id} (already submitted)")
            continue

        print(f"[{index}/{len(cases)}] run {case.case_id}", flush=True)
        case_started = time.monotonic()
        context = None
        try:
            context = EncounterContext(
                case=case,
                segmentation_device=args.segmentation_device,
                conda_env=args.conda_env,
                use_reference_masks=args.use_reference_tumor_mask,
                case_timeout_seconds=args.case_timeout_minutes * 60,
            )
            result = run_llm_physician(
                context,
                model=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                max_steps=args.max_steps,
                max_tool_calls=args.max_tool_calls,
                call_options=args.call_options,
            )
            result.update(
                {
                    "record_type": "case",
                    "elapsed_seconds": round(time.monotonic() - case_started, 2),
                    "finished_at": _utc_now(),
                }
            )
            result["mask_files"] = _mask_files(case.case_id, args.cancer)
            if result.get("report"):
                result["report_file"] = str(
                    _save_report_file(output, case.case_id, result["report"])
                )
            _append_jsonl(output, result)
            if result.get("submitted"):
                completed.add(case.case_id)
                consecutive_errors = 0
            else:
                failed.append(case.case_id)
        except SegmentationTimeout as exc:
            failed.append(case.case_id)
            _append_jsonl(
                output,
                {
                    "record_type": "case",
                    "case_id": case.case_id,
                    "submitted": False,
                    "skipped": True,
                    "skip_reason": "timeout",
                    "error": str(exc),
                    "elapsed_seconds": round(time.monotonic() - case_started, 2),
                    "finished_at": _utc_now(),
                    **_partial_encounter(context),
                },
            )
            completed.add(case.case_id)
            consecutive_errors = 0
            print(f"[{index}/{len(cases)}] timed out {case.case_id}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001 - preserve the remaining batch
            if api_errors.is_fatal_api_error(exc):
                # Every remaining case would fail the same way. Write no error row
                # for this case, so a --resume run picks it up cleanly.
                aborted = f"fatal API error on {case.case_id}: {exc}"
                print(f"[{index}/{len(cases)}] STOP: {aborted}", flush=True)
                break
            failed.append(case.case_id)
            consecutive_errors += 1
            _append_jsonl(
                output,
                {
                    "record_type": "case",
                    "case_id": case.case_id,
                    "submitted": False,
                    "error": str(exc),
                    "elapsed_seconds": round(time.monotonic() - case_started, 2),
                    "finished_at": _utc_now(),
                    **_partial_encounter(context),
                },
            )
            print(f"[{index}/{len(cases)}] failed {case.case_id}: {exc}", flush=True)
            if consecutive_errors >= args.max_consecutive_errors:
                aborted = (
                    f"{consecutive_errors} cases in a row ended in an error; "
                    "stopping so a broken setup does not log an error for every case"
                )
                print(f"STOP: {aborted}", flush=True)
                break

    summary_path = _write_summary(
        output,
        total_cases=len(cases),
        started_at=started_at,
        aborted=aborted,
    )
    state = _run_state(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": str(summary_path),
                "submitted": len(state["submitted"]),
                "timed_out": len(state["timed_out"]),
                "failed": len(state["failed"]),
                "aborted": aborted,
            }
        )
    )
    if aborted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
