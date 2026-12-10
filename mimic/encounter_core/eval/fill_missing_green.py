"""
Score only the cases that have no GREEN score yet in an existing scores file, and merge
them in. Cheaper than re-running the main pass with FORCE=1, which re-judges every case.

A case is filled when it was submitted, has no green_score, and is not in
exclusions.GREEN_EXCLUDE. Typical causes: a judge reply that could not be parsed, an
API error, or a reference that was empty when the main pass ran (echo whole-report
fallback, 2026-11-18). If the reference is still empty, the case is left as it is.

    python -m encounter_core.eval.fill_missing_green RUN.jsonl --scores RUN_scores_judge-X.json \\
        --judge-model MODEL --backend CASES.jsonl [--dry-run]

Used by scripts/run_eval.sh with FILL=1. The scores file is copied once to
<file>.pre_fill_bak before it is first rewritten.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from encounter_core.eval.exclusions import green_excluded
from encounter_core.eval.green_echo import (
    build_chat_client,
    build_green_reference,
    green_echo_judge,
    summarize_green,
)
from encounter_core.eval.score_encounter import load_backend_index, load_run_jsonl


def _submission_text(r: dict) -> str:
    # Same text as score_green_echo
    sub = r.get("submission") or {}
    text = sub.get("finding") or sub.get("answer") or ""
    if sub.get("rationale"):
        text = f"{text} {sub['rationale']}"
    return text.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--backend", type=Path, required=True)
    ap.add_argument("--judge-timeout", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data = json.loads(args.scores.read_text())
    green = data.get("green") or {}
    per_case = green.get("per_case") or []
    _, records = load_run_jsonl(args.run)
    by_id = {r.get("case_id"): r for r in records}
    backend_index = load_backend_index(args.backend)

    todo = []
    for i, c in enumerate(per_case):
        r = by_id.get(c.get("case_id")) or {}
        mod = c.get("modality") or (r.get("modality")) or ""
        if c.get("green_score") is not None or not r.get("submitted"):
            continue
        if green_excluded(mod, c["case_id"]):
            continue
        if not _submission_text(r):
            continue
        todo.append(i)

    print(f"{args.scores.name}: {len(todo)} case(s) to fill"
          + (": " + ", ".join(per_case[i]["case_id"] for i in todo) if todo else ""))
    if not todo or args.dry_run:
        return 0

    judge = build_chat_client(args.judge_model, timeout=args.judge_timeout)
    filled = 0
    for i in todo:
        old = per_case[i]
        r = by_id[old["case_id"]]
        ref = build_green_reference(backend_index.get(old["case_id"]) or {})
        if not ref.get("structure_excerpt"):
            print(f"  {old['case_id']}: reference still empty, left as is")
            continue
        try:
            result = green_echo_judge(_submission_text(r), ref, client=judge,
                                      model=args.judge_model, timeout=args.judge_timeout)
        except RuntimeError as exc:
            print(f"  {old['case_id']}: judge error again: {exc}")
            continue
        per_case[i] = {
            "case_id": old["case_id"],
            "submitted": r.get("submitted", False),
            "modality": ref.get("modality"),
            "structure": ref.get("structure"),
            "reference_excerpt": (ref.get("structure_excerpt") or "")[:300],
            "echoqa_question": ref.get("echoqa_question"),
            "echoqa_answer": ref.get("echoqa_answer"),
            **result,
            "filled_later": True,
        }
        filled += result.get("green_score") is not None
        print(f"  {old['case_id']}: green_score={result.get('green_score')}")

    summary = summarize_green(per_case, source="submission",
                              judge_model=green.get("judge_model") or args.judge_model,
                              n_cases=green.get("n_cases") or len(per_case))
    data["green"] = {**green, **summary}
    backup = args.scores.with_name(args.scores.name + ".pre_fill_bak")
    if not backup.exists():
        shutil.copy2(args.scores, backup)
    args.scores.write_text(json.dumps(data, indent=2))
    print(f"  filled {filled}/{len(todo)}; n_scored now {summary['n_scored']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
