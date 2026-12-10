"""Output tokens of the model under test per case, for the open models (tab:mimic_main).

Counts the physician turns, the follow-up question and the model's own study reads
(role "vlm"; ECG reads use ECGFounder and no model tokens) from token_usage_by_role in
the run files. Patient-simulator and router tokens are left out. Output tokens include
thinking. Run from the repo root:

    python results/token_summary.py          # -> results/token_summary_open.{md,json}
"""
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from open_models import NAME  # noqa: E402

B = os.environ.get("RUN_BATCH", "oracle_low_labs_2026-11")

ROLES = ("physician", "followup", "vlm")
out: dict = {}
md = [f"# Tokens per case (thousands), batch `{B}`\n",
      "| Model | CXR in | CXR out | ECG in | ECG out | Echo in | Echo out | out (mean over all cases) |",
      "|---|---|---|---|---|---|---|---|"]
for m, label in NAME.items():
    row = {}
    n_all = out_all = 0
    for mod in ("cxr", "ecg", "echo"):
        agg = defaultdict(int); n = 0
        # *Z.jsonl: the run files (timestamped), not scores or other JSONL beside them.
        for fp in glob.glob(f"mimic_{mod}_dataset/outputs/encounters/{B}/{m}/*Z.jsonl"):
            for line in list(open(fp))[1:]:
                r = json.loads(line)
                if not r.get("case_id"):
                    continue
                n += 1
                by = r.get("token_usage_by_role") or {}
                for role in ROLES:
                    u = by.get(role) or {}
                    agg["in"] += u.get("prompt_tokens", 0)
                    agg["out"] += u.get("completion_tokens", 0)
        if n:
            row[mod] = {"n": n, "in_per_case": agg["in"] / n, "out_per_case": agg["out"] / n}
            n_all += n; out_all += agg["out"]
    if not row:
        continue
    row["out_per_case_all"] = out_all / n_all
    out[m] = row
    cells = []
    for mod in ("cxr", "ecg", "echo"):
        x = row.get(mod)
        cells += [f"{x['in_per_case']/1000:.1f}", f"{x['out_per_case']/1000:.2f}"] if x else ["", ""]
    md.append(f"| {label} | " + " | ".join(cells) + f" | {row['out_per_case_all']/1000:.2f} |")
open("results/token_summary_open.md", "w").write("\n".join(md) + "\n")
json.dump(out, open("results/token_summary_open.json", "w"), indent=1)
print("\n".join(md))
