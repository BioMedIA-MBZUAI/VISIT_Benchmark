"""Pool initial + additions per open model for the batch (RUN_BATCH, default
oracle_low_labs_2026-11), from the judge scores files written by scripts/run_eval.sh.

GREEN: per judge, mean over the pooled per_case scores (cases in exclusions.py skipped);
the model's GREEN = mean of the small open judges that scored it (qwen9, gemma12,
nemotron12, glm9), own family included; the mean without the own-family judge is also
given. Follow-up: multiple choice, judge-independent, taken from the scores files.
Baselines are recomputed over the pooled cases. Run from the repo root:

    python results/pooled_summary.py            # -> results/pooled_summary_open.{md,json}
    ROUTED=1 python results/pooled_summary.py   # + routed runs -> pooled_summary_open_routed.*
"""
import json, glob, math, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from encounter_core.eval.exclusions import green_excluded

B = os.environ.get("RUN_BATCH", "oracle_low_labs_2026-11")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from open_models import NAME  # noqa: E402  open models: run folder -> label
NAME = dict(NAME)
JUDGE_SET = {"qwen9", "gemma12", "nemotron12", "glm9"}   # the small open judges
SUFFIX = "_open"
JUDGE_FAMILY = {"qwen9": "qwen", "gemma12": "gemma", "nemotron12": "nemotron", "glm9": "glm"}
# ROUTED=1: also the routed runs (<model>_route_q<N> folders: triage router first, then the
# specialist with all imaging tools). Writes pooled_summary_open_routed.{md,json}.
if os.environ.get("ROUTED") == "1":
    for _m in ("qwen_think", "gemma_think", "glm_think", "glm9_think", "inkling_think"):
        for _q in (0, 2, 5):
            NAME[f"{_m}_route_q{_q}"] = NAME[_m] + f", routed q{_q}"
    SUFFIX = "_open_routed"
ORDER = list(NAME)
# MedGemma 2 is built on Gemma 4, so it is in the gemma family.
FAMILY = {m: next(fam for fam in ("qwen", "gemma", "nemotron", "glm", "inkling") if m.removeprefix("med").startswith(fam)) for m in NAME}

def wilson(k, n, z=1.96):
    if not n: return (None, None)
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c-h)/d, (c+h)/d)

def f(x, nd=2): return "" if x is None else f"{x:.{nd}f}"

out = {}; md = [f"# Pooled results (initial + additions), batch `{B}`\n",
      "GREEN = mean of the small open judges that scored the run (qwen9, gemma12, nemotron12, glm9; each "
      "judge's mean over all pooled cases), own family included; the judges column also gives the "
      "mean without the judge of the model's own family. "
      "Follow-up answers are multiple choice, so they do not depend on the judge. "
      "Baselines are recomputed over the pooled cases. 95% CI = Wilson.\n"]
for mod in ["cxr", "ecg", "echo"]:
    res = {}
    for m in ORDER:
        files = sorted(glob.glob(f"mimic_{mod}_dataset/outputs/encounters/{B}/{m}/*_scores_judge-*.json"))
        if not files: continue
        by_judge = defaultdict(list); runs = defaultdict(dict); trace = []; missing = []
        for fp in files:
            j = fp.rsplit("judge-", 1)[1][:-5]; run = fp.rsplit("_scores_judge-", 1)[0]
            if j not in JUDGE_SET: continue
            d = json.load(open(fp))
            for c in d["green"]["per_case"]:
                if green_excluded(mod, c["case_id"]): continue
                if c.get("green_score") is None:
                    if c.get("submitted"): missing.append((j, c["case_id"]))
                    continue
                by_judge[j].append(c["green_score"])
            runs[run] = d
        if not by_judge: continue
        judges = {j: sum(v)/len(v) for j, v in by_judge.items()}
        r = {"judges": judges, "green": sum(judges.values())/len(judges), "green_missing": missing,
             "n": 0}
        # mean without the judge of the model's own family
        other = [v for j, v in judges.items() if JUDGE_FAMILY[j] != FAMILY[m]]
        r["green_other_families"] = sum(other)/len(other) if other else None
        r["n_judges"] = len(judges)
        fu = []; tr = []
        for run, d in runs.items():
            key = {"cxr": "cxr_primary_dx", "ecg": "ecg_primary_dx", "echo": "echoqa"}[mod]
            fu += d[key]["per_case"]; tr += [t for t in d["trace"]["per_case"] if t.get("applicable")]
            r["n"] += d["n_cases"]
        r["trace_score"] = sum(t["process_score"] for t in tr if t.get("process_score") is not None)/len(tr)/100
        r["trace_valid"] = f"{sum(bool(t.get('trace_valid')) for t in tr)}/{len(tr)}"
        r["patient_first"] = sum(bool(t["constraints"].get("patient_before_imaging")) for t in tr)/len(tr)
        r["interview"] = sum(t["component_points"]["interview_quality"]/t["component_max"]["interview_quality"] for t in tr)/len(tr)
        r["questions_per_case"] = sum(t.get("n_distinct_patient_questions", 0) for t in tr)/len(tr)
        if mod in ("cxr", "ecg"):
            k = sum(bool(c.get("strict_correct")) for c in fu); n = len(fu)
            r.update(fu_n=n, fu_strict=k/n, fu_strict_ci=wilson(k, n),
                     fu_lenient=sum(bool(c.get("lenient_correct")) for c in fu)/n,
                     fu_no_answer=sum(c.get("status") != "answered" for c in fu)/n,
                     baseline=max(Counter(c["primary_group"] for c in fu).values())/n)
        else:
            k = sum(bool(c.get("correct")) for c in fu); n = len(fu)
            yn = [c for c in fu if c.get("question_type") == "yes_no"]
            sv = [c for c in fu if c.get("question_type") != "yes_no"]
            rec = {}
            for lab in ("yes", "no"):
                g = [c for c in yn if c.get("expected_label") == lab]
                rec[lab] = sum(bool(c["correct"]) for c in g)/len(g) if g else None
            r.update(fu_n=n, fu_acc=k/n, fu_acc_ci=wilson(k, n),
                     fu_no_answer=sum(c.get("status") != "answered" for c in fu)/n,
                     yn_n=len(yn), yn_acc=sum(bool(c["correct"]) for c in yn)/len(yn),
                     yn_recall_yes=rec["yes"], yn_recall_no=rec["no"],
                     yn_balanced=(rec["yes"]+rec["no"])/2 if None not in rec.values() else None,
                     yn_baseline=max(Counter(c["expected_label"] for c in yn).values())/len(yn),
                     sev_n=len(sv), sev_acc=sum(bool(c["correct"]) for c in sv)/len(sv),
                     sev_baseline=max(Counter(c.get("correct_answer") for c in sv).values())/len(sv),
                     all_baseline=(max(Counter(c["expected_label"] for c in yn).values())
                                   + max(Counter(c.get("correct_answer") for c in sv).values()))/n)
        res[m] = r
    out[mod] = res
    if not res:
        md.append(f"\n## {mod.upper()}\n\nNo judged runs yet.")
        continue
    md.append(f"\n## {mod.upper()}\n")
    if mod in ("cxr", "ecg"):
        b = next(iter(res.values()))["baseline"]
        md.append(f"Majority baseline (pooled, always the most common primary group): **{b:.2f}**\n")
        md.append("| Model | n | GREEN | judges | Follow-up strict [95% CI] | lenient | Trace | valid |")
        md.append("|---|---|---|---|---|---|---|---|")
        for m, r in sorted(res.items(), key=lambda x: -x[1]["green"]):
            js = " ".join(f"{j}={v:.2f}" for j, v in sorted(r["judges"].items()))
            js += f" · without own family: {f(r['green_other_families'], 3)}"
            lo, hi = r["fu_strict_ci"]
            md.append(f"| {NAME[m]} | {r['n']} | **{r['green']:.3f}** | {js} | {r['fu_strict']:.2f} [{lo:.2f}–{hi:.2f}] "
                      f"| {r['fu_lenient']:.2f} | {r['trace_score']:.3f} | {r['trace_valid']} |")
    else:
        r0 = next(iter(res.values()))
        md.append(f"Baselines (pooled): overall majority **{r0['all_baseline']:.2f}**; yes/no always-'{'no'}' "
                  f"**{r0['yn_baseline']:.2f}** (n={r0['yn_n']}); severity most-common answer **{r0['sev_baseline']:.2f}** (n={r0['sev_n']})\n")
        md.append("| Model | n | GREEN | judges | Follow-up [95% CI] | yes/no acc | yes/no balanced | recall yes | severity acc | Trace | valid |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for m, r in sorted(res.items(), key=lambda x: -x[1]["green"]):
            js = " ".join(f"{j}={v:.2f}" for j, v in sorted(r["judges"].items()))
            js += f" · without own family: {f(r['green_other_families'], 3)}"
            lo, hi = r["fu_acc_ci"]
            md.append(f"| {NAME[m]} | {r['n']} | **{r['green']:.3f}** | {js} | {r['fu_acc']:.2f} [{lo:.2f}–{hi:.2f}] "
                      f"| {r['yn_acc']:.2f} | {f(r['yn_balanced'])} | {f(r['yn_recall_yes'])} | {r['sev_acc']:.2f} "
                      f"| {r['trace_score']:.3f} | {r['trace_valid']} |")
    miss = [(m, x) for m, r in res.items() for x in r["green_missing"]]
    if miss: md.append(f"\nGREEN still missing (left out of that judge's mean): {miss}")
open(f"results/pooled_summary{SUFFIX}.md", "w").write("\n".join(md) + "\n")
json.dump(out, open(f"results/pooled_summary{SUFFIX}.json", "w"), indent=1, default=str)
print("\n".join(md))
