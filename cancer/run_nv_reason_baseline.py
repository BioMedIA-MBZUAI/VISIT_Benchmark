"""Baseline: NV-Reason-CT alone writes the report (no agent, no other tools).

Uses the same cohort selection, prompt, anatomy region and generation settings as
the `reason_abdominal_ct` tool, so the only difference from the agentic runs is
that nothing else is added. The model is loaded once and every case is run in
turn. Output layout matches run_all_cases.py:

  <output>.jsonl              one record per case (report, raw_output, timings)
  <output>_reports/<id>.txt   the report text, for evaluation
  <output>_summary.json

Results are also cached in outputs/nv_reason/<id>/abdominal_reasoning.json, the
same place the agent's tool reads. Cached results come from the same worker and
decoding settings (greedy), so reusing them does not change the baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from cancer_agentic.config import SETTINGS
from cancer_agentic.cancers import CANCER_KEYS, DEFAULT_CANCER
from cancer_agentic.dataset import select_cases
from cancer_agentic.nv_reason_worker import (
    ANATOMY_REGION,
    MAX_NEW_TOKENS,
    MODEL_ID,
    REASONING_PROMPT,
    generate_response_with_count,
)

ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def final_report(raw_output: str) -> str:
    """Drop the thinking preamble (everything up to </think>)."""
    return raw_output.split("</think>", 1)[-1].strip()


def answer_labels(raw_output: str) -> list[str]:
    match = ANSWER_PATTERN.search(raw_output)
    if not match:
        return []
    return [label.strip() for label in match.group(1).split(",") if label.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def finished_case_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("record_type") == "case" and row.get("submitted"):
                    done.add(row["case_id"])
    return done


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cancer",
        choices=CANCER_KEYS,
        default=DEFAULT_CANCER,
        help="Cohort to run. Default: liver.",
    )
    parser.add_argument("--max-voxels-millions", type=float)
    parser.add_argument(
        "--cohort",
        choices=("expanded", "original", "none"),
        default="expanded",
        help="Benchmark cohort (overrides --max-voxels-millions and --limit); "
        "expanded (default) is the paper's cohort, none = every case.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.cohort == "none":
        args.cohort = None
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise SystemExit(f"Output exists: {output}. Use --resume or another --output.")

    cases, skipped_large = select_cases(
        max_voxels_millions=args.max_voxels_millions,
        limit=args.limit,
        cancer=args.cancer,
        cohort=args.cohort,
    )
    print(
        f"Cohort: {len(cases)} cases"
        + (f"; skipped as too large: {', '.join(skipped_large)}" if skipped_large else ""),
        flush=True,
    )
    if not output.exists():
        append_jsonl(
            output,
            {
                "record_type": "run_config",
                "started_at": utc_now(),
                "mode": "nv_reason_only",
                "cancer": args.cancer,
                "model": MODEL_ID,
                "anatomy_region": ANATOMY_REGION,
                "prompt": REASONING_PROMPT,
                "max_new_tokens": MAX_NEW_TOKENS,
                "n_cases": len(cases),
                "case_ids": [case.case_id for case in cases],
                "max_voxels_millions": args.max_voxels_millions,
                "limit": args.limit,
                "skipped_too_large": skipped_large,
            },
        )

    done = finished_case_ids(output)
    todo = [case for case in cases if case.case_id not in done]
    model = processor = None
    if todo and any(
        not (SETTINGS.output_dir / "nv_reason" / c.case_id / "abdominal_reasoning.json").is_file()
        for c in todo
    ):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            dtype=dtype,
            attn_implementation="sdpa",
        ).eval().to(args.device)
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    reports_dir = output.with_name(f"{output.stem}_reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    failed: list[str] = []
    for index, case in enumerate(cases, start=1):
        if case.case_id in done:
            print(f"[{index}/{len(cases)}] skip {case.case_id} (already done)")
            continue
        print(f"[{index}/{len(cases)}] run {case.case_id}", flush=True)
        cache = SETTINGS.output_dir / "nv_reason" / case.case_id / "abdominal_reasoning.json"
        case_started = time.monotonic()
        try:
            from_cache = cache.is_file()
            if from_cache:
                payload = json.loads(cache.read_text())
                raw_output = payload["report"]
                new_tokens = payload.get("new_tokens")
                hit_limit = payload.get("hit_token_limit")
            else:
                raw_output, new_tokens = generate_response_with_count(
                    model, processor, str(case.ct_path), REASONING_PROMPT
                )
                hit_limit = new_tokens >= MAX_NEW_TOKENS
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".json.partial")
                temporary.write_text(
                    json.dumps(
                        {
                            "status": "ok",
                            "model": MODEL_ID,
                            "anatomy_region": ANATOMY_REGION,
                            "prompt": REASONING_PROMPT,
                            "report": raw_output,
                            "new_tokens": new_tokens,
                            "hit_token_limit": hit_limit,
                        }
                    )
                )
                temporary.replace(cache)
            report = final_report(raw_output)
            labels = answer_labels(raw_output)
            report_file = reports_dir / f"{case.case_id}.txt"
            report_file.write_text(report, encoding="utf-8")
            append_jsonl(
                output,
                {
                    "record_type": "case",
                    "case_id": case.case_id,
                    "physician_mode": "nv_reason_only",
                    "submitted": True,
                    "report": report,
                    "raw_output": raw_output,
                    "answer_labels": labels,
                    "new_tokens": new_tokens,
                    "hit_token_limit": hit_limit,
                    "no_answer_tag": not labels,
                    "from_cache": from_cache,
                    "report_file": str(report_file),
                    "elapsed_seconds": round(time.monotonic() - case_started, 2),
                    "finished_at": utc_now(),
                },
            )
            done.add(case.case_id)
            if hit_limit or not labels:
                print(
                    f"  warning: {case.case_id} may be truncated "
                    f"(tokens={new_tokens}, answer tag found={bool(labels)})",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 - keep the batch going
            failed.append(case.case_id)
            append_jsonl(
                output,
                {
                    "record_type": "case",
                    "case_id": case.case_id,
                    "physician_mode": "nv_reason_only",
                    "submitted": False,
                    "error": str(exc),
                    "elapsed_seconds": round(time.monotonic() - case_started, 2),
                    "finished_at": utc_now(),
                },
            )
            print(f"[{index}/{len(cases)}] failed {case.case_id}: {exc}", flush=True)
            if args.device == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "run_file": str(output),
        "n_cases": len(cases),
        "n_submitted": len(done),
        "n_failed": len(failed),
        "failed_case_ids": failed,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "finished_at": utc_now(),
    }
    summary_path = output.with_name(f"{output.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"output": str(output), "summary": str(summary_path)}))


if __name__ == "__main__":
    main()
