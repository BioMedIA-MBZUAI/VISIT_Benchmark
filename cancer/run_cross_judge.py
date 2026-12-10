"""Tier 2 with cross-family judges, then one aggregate table per cancer.

Four judges: qwen (Qwen 3.8 27B, local vLLM server), terra (GPT-6.1 Terra),
sonnet (Claude Sonnet 5.5) and gemini (Gemini 3.8 Flash). A judge never grades
a run from its own model family, so every physician run gets exactly three
judges. The NV-Reason-only baseline belongs to no family and gets all four.

    python run_cross_judge.py plan                     # who grades what, nothing run
    python run_cross_judge.py judge qwen               # all cancers
    python run_cross_judge.py judge terra --cancer liver
    python run_cross_judge.py aggregate                # tables from finished judges

Each (cancer, judge) pair writes outputs/evaluation/tier2x_<cancer>_<judge>/.
Every judge grades against the same reference findings: one shared file per
cancer, outputs/evaluation/tier2x_reference/<cancer>/reference_extraction.json,
extracted once with the Qwen judge (so the Qwen server must be up for the first
call). Re-running resumes: finished verdicts are kept. A run is graded only
when it submitted a report for every case of the cohort.

Run files are outputs/encounters/<cancer>_<run>.jsonl (see RUNS), as written
by scripts/run_physicians.sh and scripts/run_nv_reason_baseline.sh.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from cancer_agentic.config import SETTINGS

ROOT = Path(__file__).resolve().parent
ENC = SETTINGS.output_dir / "encounters"
EVAL = SETTINGS.output_dir / "evaluation"

CANCERS = ("liver", "kidney", "pancreas")
REFERENCE_DIR = EVAL / "tier2x_reference"
REFERENCE_JUDGE = "qwen"

JUDGES = {
    # name: (family, run_tier2_eval --judge spec; {qwen_url} and {gemini_model} are filled in)
    "qwen": ("qwen", "qwen=Qwen/Qwen3.8-27B@{qwen_url}"),
    "terra": ("gpt", "terra=gpt-6.1-terra"),
    "sonnet": ("claude", "sonnet=claude-sonnet-5-5"),
    "gemini": ("gemini", "gemini={gemini_model}"),
}

# run name: (family, mask). The run file is outputs/encounters/<cancer>_<run>.jsonl.
# "gt" runs use the reference lesion mask instead of the predicted one (ablation).
RUNS: dict[str, tuple[str, str]] = {
    "gpt61_terra": ("gpt", "pred"),
    "gpt61_sol": ("gpt", "pred"),
    "gpt6_astra": ("gpt", "pred"),
    "claude_opus55": ("claude", "pred"),
    "claude_sonnet55": ("claude", "pred"),
    "claude_sonnet55_gt": ("claude", "gt"),
    "gemini4_argon": ("gemini", "pred"),
    "gemini38_flash": ("gemini", "pred"),
    "gemini38_flash_gt": ("gemini", "gt"),
    "qwen38_27b": ("qwen", "pred"),
    "qwen38_27b_gt": ("qwen", "gt"),
    "nv_reason_only": ("none", "-"),
}
METRICS = ("strict_recall_by_case", "lenient_recall_by_case", "contradiction_rate_by_case")

MASK = "all"  # set from --mask: pred (predicted-mask runs and the NV-Reason baseline), gt, or all


@lru_cache(maxsize=None)
def cohort_ids(cancer: str) -> tuple[str, ...]:
    """Case IDs of the benchmark cohort, in metadata order."""
    from cancer_agentic.dataset import select_cases

    cases, _ = select_cases(cancer=cancer, cohort="expanded")
    return tuple(c.case_id for c in cases)


def run_file(run: str, cancer: str) -> Path:
    return ENC / f"{cancer}_{run}.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def complete(run: str, cancer: str) -> tuple[bool, str]:
    """True when the run submitted a report for every case of the cohort."""
    path = run_file(run, cancer)
    if not path.is_file():
        return False, "not run yet"
    wanted = cohort_ids(cancer)
    submitted = {r["case_id"] for r in read_jsonl(path) if r.get("case_id") and r.get("submitted")}
    have = sum(1 for c in wanted if c in submitted)
    if have < len(wanted):
        return False, f"{have}/{len(wanted)} submitted"
    return True, ""


def judges_for(run: str) -> list[str]:
    family = RUNS[run][0]
    return [j for j, (jfam, _) in JUDGES.items() if jfam != family]


def selected_runs() -> list[str]:
    if MASK == "pred":
        return [r for r in RUNS if RUNS[r][1] in ("pred", "-")]
    if MASK == "gt":
        return [r for r in RUNS if RUNS[r][1] == "gt"]
    return list(RUNS)


def runs_for(judge: str, cancer: str, *, verbose: bool = True) -> list[str]:
    """Finished runs this judge grades."""
    chosen = []
    for run in selected_runs():
        if judge not in judges_for(run):
            continue
        ok, why = complete(run, cancer)
        if ok:
            chosen.append(run)
        elif verbose:
            print(f"  skip {run} ({cancer}): {why}")
    return chosen


def out_dir(cancer: str, judge: str) -> Path:
    return EVAL / f"tier2x_{cancer}_{judge}"


def reference_file(cancer: str) -> Path:
    return REFERENCE_DIR / cancer / "reference_extraction.json"


def ensure_references(cancer: str, case_ids: tuple[str, ...], qwen_url: str) -> dict[str, Any]:
    """Shared reference extraction covering case_ids (missing cases via the Qwen judge)."""
    path = reference_file(cancer)
    path.parent.mkdir(parents=True, exist_ok=True)
    refs = json.loads(path.read_text()) if path.is_file() else {}
    missing = [c for c in case_ids if c not in refs]
    if missing:
        from cancer_agentic.evaluation.judge import LLMJudge, parse_judge_spec
        from run_tier2_eval import build_extractions

        print(f"  extracting reference findings for {len(missing)} {cancer} cases "
              f"with the {REFERENCE_JUDGE} judge", flush=True)
        spec = JUDGES[REFERENCE_JUDGE][1].format(qwen_url=qwen_url, gemini_model="")
        judge = LLMJudge(parse_judge_spec(spec), path.parent / f"cache_{REFERENCE_JUDGE}.jsonl")
        build_extractions(judge, list(case_ids), path.parent, cancer)
        refs = json.loads(path.read_text())
        still = [c for c in case_ids if c not in refs]
        if still:
            raise SystemExit(f"reference extraction failed for {len(still)} {cancer} cases: {still[:5]}; rerun")
    return refs


def cmd_plan(args: argparse.Namespace) -> None:
    for cancer in args.cancer:
        print(f"\n{cancer} ({len(cohort_ids(cancer))} cases)")
        for run in selected_runs():
            ok, why = complete(run, cancer)
            print(f"  {run:20} family={RUNS[run][0]:7} judges={','.join(judges_for(run)):24}"
                  f"{'' if ok else '  [' + why + ']'}")


def cmd_judge(args: argparse.Namespace) -> None:
    judge = args.judge
    spec = JUDGES[judge][1].format(qwen_url=args.qwen_url, gemini_model=args.gemini_model)
    for cancer in args.cancer:
        runs = runs_for(judge, cancer)
        ids = cohort_ids(cancer)
        print(f"\n=== {cancer} ({len(ids)} cases), judge {judge}: {len(runs)} runs ===", flush=True)
        if not runs:
            continue
        out = out_dir(cancer, judge)
        out.mkdir(parents=True, exist_ok=True)
        refs = ensure_references(cancer, ids, args.qwen_url)
        folder_refs_path = out / "reference_extraction.json"
        folder_refs = json.loads(folder_refs_path.read_text()) if folder_refs_path.is_file() else {}
        added = {c: refs[c] for c in ids if c not in folder_refs}
        if added:
            folder_refs.update(added)
            folder_refs_path.write_text(json.dumps(folder_refs, indent=2))
        (out / "cohort_case_ids.txt").write_text("\n".join(ids) + "\n")
        cmd = [sys.executable, str(ROOT / "run_tier2_eval.py"), "--cancer", cancer,
               "--judge", spec, "--output-dir", str(out), "--case-ids", str(out / "cohort_case_ids.txt")]
        for run in runs:
            cmd += ["--system", f"{run}={run_file(run, cancer)}"]
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            raise SystemExit(f"run_tier2_eval.py failed for {cancer} / {judge}")
        summary = json.loads((out / "tier2_summary.json").read_text())
        usable = summary.get("n_usable_cases")
        usable_refs = sum(1 for c in ids if refs.get(c, {}).get("usable"))
        if usable != usable_refs:
            print(f"  WARNING: {usable} usable cases, expected {usable_refs}")


def physician_tokens(run: str, cancer: str) -> tuple[dict[str, int], int]:
    """Summed token usage over the run's case rows, and the number of cases with usage.

    NV-Reason-only rows record only their generated tokens (`new_tokens`; no
    prompt is counted), and rows reused from its report cache record none.
    """
    total: dict[str, int] = {}
    n_cases = 0
    for row in read_jsonl(run_file(run, cancer)):
        if not row.get("case_id"):
            continue
        if row.get("new_tokens") is not None and not row.get("token_usage"):
            n_cases += 1
            total["total_tokens"] = total.get("total_tokens", 0) + int(row["new_tokens"])
            continue
        if not row.get("token_usage"):
            continue
        n_cases += 1
        for key, value in row["token_usage"].items():
            if isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + value
    return total, n_cases


def cmd_aggregate(args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    judge_tokens: list[dict[str, Any]] = []
    md = ["# Tier 2, cross-family judges", "",
          "Each run is graded by the judges outside its own family "
          "(the NV-Reason-only baseline by all four). Scores are per-case means; "
          "`mean` is the unweighted mean over that run's judges, `spread` is max minus min. "
          "Output tokens per case include thinking. Runs are ranked by mean lenient recall.", ""]
    for cancer in args.cancer:
        summaries = {}
        for judge in JUDGES:
            path = out_dir(cancer, judge) / "tier2_summary.json"
            if path.is_file():
                summaries[judge] = json.loads(path.read_text())
                for usage in (summaries[judge].get("judge_token_usage") or {}).values():
                    judge_tokens.append({"cancer": cancer, "judge": judge,
                                         **{k: v for k, v in usage.items() if not isinstance(v, dict)}})
        cancer_rows = []
        for run in selected_runs():
            if not complete(run, cancer)[0]:
                continue
            row: dict[str, Any] = {"cancer": cancer, "run": run, "family": RUNS[run][0],
                                   "mask": RUNS[run][1]}
            wanted = judges_for(run)
            have = [j for j in wanted if run in (summaries.get(j, {}).get("systems") or {})]
            row["judges"] = ",".join(have)
            row["judges_missing"] = ",".join(j for j in wanted if j not in have)
            for metric in METRICS:
                short = metric.replace("_by_case", "")
                values = []
                for j in have:
                    value = summaries[j]["systems"][run][j][metric]["value"]
                    row[f"{short}[{j}]"] = value
                    values.append(value)
                row[f"{short}_mean"] = statistics.fmean(values) if values else None
                row[f"{short}_spread"] = (max(values) - min(values)) if len(values) > 1 else None
            tokens, n_cases = physician_tokens(run, cancer)
            row["physician_total_tokens"] = tokens.get("total_tokens")
            # Total minus prompt also covers Gemini thinking left out of completion_tokens.
            row["physician_output_tokens"] = tokens.get("total_tokens", 0) - tokens.get("prompt_tokens", 0)
            row["physician_cases_with_usage"] = n_cases
            row["physician_output_tokens_per_case"] = (row["physician_output_tokens"] / n_cases
                                                       if n_cases else None)
            row["physician_calls_missing_usage"] = tokens.get("calls_missing_usage", 0)
            cancer_rows.append(row)
        cancer_rows.sort(key=lambda r: -(r["lenient_recall_mean"] if r["lenient_recall_mean"] is not None else -1))
        for rank, row in enumerate(cancer_rows, 1):
            row["rank"] = rank if row["lenient_recall_mean"] is not None else None
        rows += cancer_rows

        md += [f"## {cancer.capitalize()} ({len(cohort_ids(cancer))} cases)", "",
               "| Rank | Run | Mask | Judges | Lenient recall | Strict recall | Contradiction rate | Output tokens / case |",
               "|---|---|---|---|---|---|---|---|"]

        def cell(r: dict[str, Any], short: str) -> str:
            if r[f"{short}_mean"] is None:
                return "—"
            spread = r[f"{short}_spread"]
            return f"{r[f'{short}_mean']:.3f}" + (f" ±{spread / 2:.3f}" if spread is not None else "")

        for r in cancer_rows:
            judges = r["judges"] + (f" (missing {r['judges_missing']})" if r["judges_missing"] else "")
            per_case = r["physician_output_tokens_per_case"]
            tokens = f"{per_case:,.0f} (n={r['physician_cases_with_usage']})" if per_case else "—"
            md.append(f"| {r['rank'] or '—'} | {r['run']} | {r['mask']} | {judges} | {cell(r, 'lenient_recall')} | "
                      f"{cell(r, 'strict_recall')} | {cell(r, 'contradiction_rate')} | {tokens} |")
        md.append("")
    md += ["± is half the range across judges.", "", "## Judge tokens", "",
           "| Cancer | Judge | Calls | Prompt | Output | Output not in completion (Gemini thinking) | Total | Calls without usage |",
           "|---|---|---|---|---|---|---|---|"]
    for t in judge_tokens:
        md.append(f"| {t['cancer']} | {t['judge']} | {t.get('calls', 0):,} | {t.get('prompt_tokens', 0):,} | "
                  f"{t.get('completion_tokens', 0):,} | {t.get('uncounted_output_tokens', 0):,} | "
                  f"{t.get('total_tokens', 0):,} | {t.get('calls_missing_usage', 0)} |")

    EVAL.mkdir(parents=True, exist_ok=True)
    stem = "tier2x_aggregate"
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("cancer", "rank", "run"), k))
    with (EVAL / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (EVAL / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (EVAL / "tier2x_judge_tokens.json").write_text(json.dumps(judge_tokens, indent=2))
    print("\n".join(md))
    print(f"\nwrote {EVAL / (stem + '.md')} and {stem}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "judge", "aggregate"):
        p = sub.add_parser(name)
        p.add_argument("--cancer", action="append", choices=CANCERS)
        p.add_argument("--mask", choices=("all", "pred", "gt"), default="all",
                       help="Which runs: pred = predicted-mask runs plus the NV-Reason baseline; "
                       "gt = reference-mask runs; all (default).")
        if name == "judge":
            p.add_argument("judge", choices=sorted(JUDGES))
            p.add_argument("--qwen-url", default=SETTINGS.llm_base_url)
            p.add_argument("--gemini-model", default="gemini-3.8-flash")
    args = parser.parse_args()
    args.cancer = args.cancer or list(CANCERS)
    global MASK
    MASK = args.mask
    {"plan": cmd_plan, "judge": cmd_judge, "aggregate": cmd_aggregate}[args.command](args)


if __name__ == "__main__":
    main()
