"""Tier 2 evaluation: reference-anchored, claim-level report scoring by LLM judges.

    python run_tier2_eval.py --cancer liver \\
        --system agent=outputs/encounters/liver_qwen38_27b.jsonl \\
        --system nv_only=outputs/encounters/liver_nv_reason_only.jsonl \\
        --judge qwen=Qwen/Qwen3.8-27B \\
        --output-dir outputs/evaluation/tier2_liver

run_cross_judge.py calls this once per (cancer, judge) with the cross-family
assignment used for the paper.

Steps (each is cached and resumable):
  1. reference_extraction.json   what each reference report states (first judge).
     Edit it into reference_extraction_reviewed.json to override cases by hand.
  2. judgments.jsonl             verdict per stated reference finding, per
                                 system and judge. The judge never sees the system name.
  3. tier2_summary.json, tier2_findings.csv (one row per verdict, for review).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

from cancer_agentic.cancers import DEFAULT_CANCER
from cancer_agentic.config import SETTINGS
from cancer_agentic.dataset import case_index
from cancer_agentic.evaluation.judge import (
    DEFAULT_BASE_URL,
    JudgeError,
    LLMJudge,
    parse_judge_spec,
)
from cancer_agentic.evaluation.schema import SCHEMAS, get_schema
from cancer_agentic.evaluation.tier2 import (
    aggregate,
    extract_reference,
    judge_candidate,
    normalise_extraction,
)

DEFAULT_JUDGE = f"qwen={SETTINGS.llm_model}"


def read_reports(path: Path) -> dict[str, str]:
    reports = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("record_type") == "case" and row.get("submitted") and row.get("report"):
                # First submitted report wins.
                reports.setdefault(row["case_id"], row["report"])
    return reports


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_extractions(
    judge: LLMJudge, case_ids: list[str], out_dir: Path, cancer: str = DEFAULT_CANCER
) -> dict[str, dict[str, Any]]:
    cases = case_index(cancer=cancer)
    path = out_dir / "reference_extraction.json"
    extractions: dict[str, dict[str, Any]] = json.loads(path.read_text()) if path.is_file() else {}
    started = time.monotonic()
    for i, case_id in enumerate(case_ids, start=1):
        if case_id in extractions:
            continue
        print(f"[extract {i}/{len(case_ids)}] {case_id}", flush=True)
        try:
            extractions[case_id] = extract_reference(judge, cases[case_id].reference_report, cancer)
        except JudgeError as exc:
            print(f"  extraction failed: {exc}", flush=True)
            continue
        path.write_text(json.dumps(extractions, indent=2))
    reviewed_path = out_dir / "reference_extraction_reviewed.json"
    if reviewed_path.is_file():
        for case_id, edited in json.loads(reviewed_path.read_text()).items():
            extractions[case_id] = normalise_extraction(edited, cancer)
            extractions[case_id]["reviewed"] = True
    print(f"extraction done in {time.monotonic() - started:.0f}s", flush=True)
    return {c: extractions[c] for c in case_ids if c in extractions}


def write_review_sheet(
    extractions: dict[str, dict[str, Any]], out_dir: Path, cancer: str = DEFAULT_CANCER
) -> None:
    cases = case_index(cancer=cancer)
    with (out_dir / "reference_extraction_review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "usable", "reference_type", "field", "scorable",
                         "assessable_from_single_ct", "value", "evidence", "reference_report"])
        for case_id, entry in extractions.items():
            for key in get_schema(cancer).field_keys:
                field = entry["fields"][key]
                if field["stated"]:
                    writer.writerow([case_id, entry["usable"], entry["reference_type"], key,
                                     field["scorable"], field["assessable_from_single_ct"],
                                     field["value"], field["evidence"],
                                     cases[case_id].reference_report])


def _add_counts(total: dict[str, int], part: dict[str, int]) -> None:
    for key, value in (part or {}).items():
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


def _record_extraction_tokens(out_dir: Path, judge: LLMJudge) -> None:
    """Extraction runs once per folder; keep its tokens across resumed runs."""
    if not judge.token_usage.get("calls") and not judge.token_usage.get("calls_missing_usage"):
        return
    path = out_dir / "extraction_token_usage.json"
    saved = json.loads(path.read_text()) if path.is_file() else {}
    _add_counts(saved.setdefault(judge.config.name, {}), judge.token_usage)
    path.write_text(json.dumps(saved, indent=2))


def _write_judge_token_usage(out_dir: Path, judges: list[LLMJudge]) -> dict[str, Any]:
    """Tokens for everything in this folder, summed over all resumed runs.

    judgments.jsonl keeps each verdict's tokens, so a resumed run does not reset
    the count. A verdict served from the response cache cost no new tokens.
    """
    extraction_path = out_dir / "extraction_token_usage.json"
    extraction = json.loads(extraction_path.read_text()) if extraction_path.is_file() else {}
    payload: dict[str, Any] = {}
    for judge in judges:
        name = judge.config.name
        judging: dict[str, int] = {}
        for row in read_jsonl(out_dir / "judgments.jsonl"):
            if row.get("judge") == name:
                _add_counts(judging, row.get("token_usage") or {})
        total: dict[str, int] = {}
        _add_counts(total, extraction.get(name, {}))
        _add_counts(total, judging)
        payload[name] = {**total, "extraction": extraction.get(name, {}), "judging": judging,
                         "this_invocation": dict(judge.token_usage)}
    (out_dir / "judge_token_usage.json").write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cancer", choices=sorted(SCHEMAS), default=DEFAULT_CANCER,
                        help="Cancer whose references and findings schema to use (default liver).")
    parser.add_argument("--system", action="append", required=True,
                        help="NAME=PATH to an encounter JSONL (repeatable).")
    parser.add_argument("--judge", action="append",
                        help=f"NAME=MODEL[@BASE_URL] (repeatable). Default {DEFAULT_JUDGE}.")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: outputs/evaluation/tier2 (liver) or tier2_<cancer>.")
    parser.add_argument("--limit-cases", type=int, help="Pilot: only the first N shared cases.")
    parser.add_argument("--case-ids", type=Path,
                        help="File with one case ID per line: score only these cases.")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--reasoning-effort", help='Pass reasoning_effort (e.g. "none") to judges.')
    args = parser.parse_args()

    cancer = args.cancer
    out_dir = (args.output_dir or SETTINGS.output_dir / "evaluation" / (
        "tier2" if cancer == DEFAULT_CANCER else f"tier2_{cancer}"
    )).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    configs = [parse_judge_spec(s, base_url) for s in (args.judge or [DEFAULT_JUDGE])]
    if args.reasoning_effort:
        from dataclasses import replace

        configs = [replace(c, reasoning_effort=args.reasoning_effort) for c in configs]
    judges = [LLMJudge(c, out_dir / f"cache_{c.name}.jsonl") for c in configs]

    systems: dict[str, dict[str, str]] = {}
    for spec in args.system:
        name, _, path = spec.partition("=")
        systems[name] = read_reports(Path(path))
    case_ids = sorted(set.intersection(*(set(r) for r in systems.values())))
    if args.case_ids:
        wanted = {l.strip() for l in args.case_ids.read_text().splitlines() if l.strip()}
        missing = wanted - set(case_ids)
        if missing:
            print(f"WARNING: {len(missing)} requested cases lack a report in some system: "
                  f"{sorted(missing)[:5]}", flush=True)
        case_ids = [c for c in case_ids if c in wanted]
    if args.limit_cases:
        case_ids = case_ids[: args.limit_cases]
    print(f"{cancer}: {len(case_ids)} cases shared by all systems; "
          f"judges: {[c.name for c in configs]}")

    extractions = build_extractions(judges[0], case_ids, out_dir, cancer)
    write_review_sheet(extractions, out_dir, cancer)
    usable = [c for c in case_ids if c in extractions and extractions[c]["usable"]]
    print(f"{len(usable)}/{len(case_ids)} references usable for finding-level scoring", flush=True)
    _record_extraction_tokens(out_dir, judges[0])
    _write_judge_token_usage(out_dir, judges)
    if args.extract_only:
        return

    judgments_path = out_dir / "judgments.jsonl"
    done = {(r["system"], r["judge"], r["case_id"]) for r in read_jsonl(judgments_path)}
    total = len(systems) * len(judges) * len(usable)
    step = 0
    for judge in judges:
        for system, reports in systems.items():
            for case_id in usable:
                step += 1
                if (system, judge.config.name, case_id) in done:
                    continue
                print(f"[judge {step}/{total}] {judge.config.name} {system} {case_id}", flush=True)
                row: dict[str, Any] = {"system": system, "judge": judge.config.name,
                                       "case_id": case_id}
                before = dict(judge.token_usage)
                try:
                    row["verdicts"] = judge_candidate(
                        judge, extractions[case_id], reports[case_id], cancer
                    )
                except JudgeError as exc:
                    row["error"] = str(exc)
                row["token_usage"] = {
                    key: judge.token_usage.get(key, 0) - before.get(key, 0)
                    for key in judge.token_usage
                }
                with judgments_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")

    judgments = [r for r in read_jsonl(judgments_path) if r["case_id"] in set(usable)]
    summary = {"cancer": cancer,
               "judge_settings": {j.config.name: {"model": j.config.model, "provider": j.config.provider,
                                                  "reasoning_effort": j.config.reasoning_effort}
                                  for j in judges},
               "judge_token_usage": _write_judge_token_usage(out_dir, judges),
               **aggregate(judgments, reference_extraction=extractions)}
    (out_dir / "tier2_summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "tier2_findings.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "judge", "case_id", "field", "verdict", "reference_value",
                         "reference_evidence", "candidate_evidence", "reason"])
        for row in judgments:
            for v in row.get("verdicts", []):
                ref = extractions[row["case_id"]]["fields"][v["key"]]
                writer.writerow([row["system"], row["judge"], row["case_id"], v["key"],
                                 v["verdict"], ref["value"], ref["evidence"],
                                 v["candidate_evidence"], v["reason"]])
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir}/tier2_summary.json and tier2_findings.csv")


if __name__ == "__main__":
    main()
