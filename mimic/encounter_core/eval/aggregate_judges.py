"""
One table per modality: every finished run, its GREEN score from each judge, the
aggregate across judges, the follow-up question scores, and cost / tool use.

Reads the current batch (encounter_core/run_layout.py): <run>.jsonl and its
<run>_scores_judge-<judge>.json files (written by scripts/run_eval.sh). Aggregate GREEN =
per case, the mean over the open judges that scored it, then the mean over cases (a quick
per-run view; the paper's numbers come from results/pooled_summary.py). Follow-up scores do not depend on the judge (they compare
the chosen option with the answer key), so they are taken from any one scores file.

    python -m encounter_core.eval.aggregate_judges echo
Writes results/<modality>_summary.md and .csv.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean

from encounter_core.run_layout import batch_runs
from encounter_core.eval.exclusions import green_excluded

AGENTS_ROOT = Path(__file__).resolve().parents[2]
JUDGES = ("qwen9", "gemma12", "nemotron12", "glm9")   # the small open judges
SCORES_RE = re.compile(r"_scores_judge-([a-z0-9]+)\.json$")   # judge names may hold digits (qwen9)


def _run_model(path: Path) -> str:
    m = re.search(r"_llm-(.+?)_vlm-", path.name)
    name = m.group(1) if m else path.stem
    # cohort-expansion runs (new cases only) are listed on their own row for now
    return name + (" (additions)" if "_additions_" in path.name else "")


def _fmt(x, digits=3):
    return "" if x is None else (f"{x:.{digits}f}" if isinstance(x, float) else str(x))


def summarize(modality: str) -> list[dict]:
    rows = []
    for run in batch_runs(modality):
        lines = [json.loads(l) for l in run.read_text().splitlines() if l.strip()]
        if not lines or "run_config" not in lines[0]:
            continue
        rc = lines[0]["run_config"]
        recs = [r for r in lines[1:] if r.get("case_id")]
        n = len(recs)
        row: dict = {"model": _run_model(run), "folder": run.parent.name,
                     "status": rc.get("status"), "n_cases": n}
        # GREEN per judge, and per case for the aggregate
        per_case: dict[str, list[float]] = {}
        judges_used = []
        any_scores = None
        for sf in sorted(run.parent.glob(f"{run.stem}_scores_judge-*.json")):
            j = SCORES_RE.search(sf.name).group(1)
            data = json.loads(sf.read_text())
            any_scores = any_scores or data
            g = data.get("green") or {}
            if j not in JUDGES:
                continue
            judges_used.append(j)
            vals = []
            for c in g.get("per_case") or []:
                if c.get("green_score") is not None and not green_excluded(modality, c["case_id"]):
                    vals.append(float(c["green_score"]))
                    per_case.setdefault(c["case_id"], []).append(float(c["green_score"]))
            row[f"green_{j}"] = mean(vals) if vals else None
            row[f"green_{j}_n"] = len(vals)
        row["judges"] = " ".join(judges_used)
        row["green_aggregate"] = mean(mean(v) for v in per_case.values()) if per_case else None
        row["green_cases_scored"] = len(per_case)

        # Follow-up (judge-independent)
        s = any_scores or {}
        if modality == "echo" and s.get("echoqa"):
            e = s["echoqa"]
            row.update({
                "followup_acc": e.get("accuracy"),
                "followup_no_answer": e.get("no_answer_rate"),
                "yes_no_balanced": (e.get("yes_no") or {}).get("balanced_accuracy"),
                "severity_within_one": (e.get("severity") or {}).get("within_one_step_accuracy"),
            })
        key = {"cxr": "cxr_primary_dx", "ecg": "ecg_primary_dx"}.get(modality)
        if key and s.get(key):
            d = s[key]
            row.update({
                "followup_strict": d.get("strict_accuracy"),
                "followup_lenient": d.get("lenient_accuracy"),
                "followup_no_answer": d.get("no_answer_rate"),
                "majority_baseline": d.get("majority_baseline"),
            })

        # Trace process score (computed by run_encounter at the end of the run,
        # saved in <run>_scores.json; no judge involved)
        own = run.with_name(f"{run.stem}_scores.json")
        if own.exists():
            t = json.loads(own.read_text()).get("trace") or {}
            row["trace_score"] = t.get("mean_process_score")
            row["trace_valid"] = (f"{t.get('n_valid_traces')}/{t.get('n_applicable')}"
                                  if t.get("n_applicable") is not None else None)

        # Cost and behaviour
        tot = ((rc.get("token_usage_total") or {}).get("total") or {})
        row["tokens_per_case"] = round(tot.get("total_tokens", 0) / n) if n else None
        row["tool_calls_per_case"] = (
            round(sum(len(r.get("tool_log") or []) for r in recs) / n, 1) if n else None
        )
        row["patient_questions_per_case"] = (
            round(sum(1 for r in recs for t in r.get("tool_log") or [] if t.get("tool") == "ask_patient") / n, 1)
            if n else None
        )
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] not in {"echo", "cxr", "ecg"}:
        print("Usage: python -m encounter_core.eval.aggregate_judges echo|cxr|ecg", file=sys.stderr)
        return 2
    modality = argv[0]
    rows = summarize(modality)
    if not rows:
        print(f"No runs for {modality}.")
        return 0
    fu = (["followup_acc", "followup_no_answer", "yes_no_balanced", "severity_within_one"]
          if modality == "echo" else
          ["followup_strict", "followup_lenient", "followup_no_answer", "majority_baseline"])
    cols = (["model", "folder", "status", "n_cases", "judges"]
            + [f"green_{j}" for j in JUDGES] + ["green_aggregate"] + fu
            + ["trace_score", "trace_valid", "tokens_per_case", "tool_calls_per_case", "patient_questions_per_case"])
    out_dir = AGENTS_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with (out_dir / f"{modality}_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + [f"green_{j}_n" for j in JUDGES] + ["green_cases_scored"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md = [f"# {modality.upper()} results (GREEN per open judge)", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    incomplete = [r for r in rows if r.get("green_cases_scored", 0) < r["n_cases"] or len(r["judges"].split()) < 3]
    if incomplete:
        md += ["", "Not fully judged yet (fewer than 3 judges, or cases without a GREEN score): "
               + ", ".join(r["model"] for r in incomplete)]
    (out_dir / f"{modality}_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote results/{modality}_summary.md and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
