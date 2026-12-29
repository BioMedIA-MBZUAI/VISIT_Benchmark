#!/usr/bin/env python3
"""Select the MRI-model results that are actually used into one clean folder.

Each variant's run_qiu.py folder holds every case it processed, including the
ones it did not score and the ones the rule does not use. This script applies
the same per-case rule as the case builder (adni_agent/mri_model.VariantResults: primary
variant if its QC is pass, otherwise the other variant if its QC is pass,
otherwise unavailable), with the same checks, and writes:

    <out>/decisions.json             what the case builder reads (--mri-results):
                                     rule, settings, hashes, per-case decisions
    <out>/final_results.csv          one row per case: decision, variant used,
                                     QC of both variants, reason if unavailable,
                                     score and label
    <out>/<case_id>/result.json      copied from the variant used
    <out>/<case_id>/qc.png           the image that was rated pass
    <out>/collect_summary.json       counts only

Unavailable cases get a row in final_results.csv but no folder. The source
folders are not changed. From here on, everything reads this folder only:
scripts/build_adni_cases.py --mri-results <out> checks it
again (hashes, settings, thresholds, the config's primary_variant). The output holds case IDs and scores (like the
source folders): keep it outside the repository and do not share it. The
printed summary is counts only.

--gold-dir (optional): adds each case's diagnosis group.

Example:
    python -m mri_model.select_mri_results \\
        --bet-b $ADNI_WORK_DIR/mri/qiu_bet_B --mnimask $ADNI_WORK_DIR/mri/qiu_mnimask \\
        --out $ADNI_WORK_DIR/mri/selected --gold-dir $ADNI_WORK_DIR/cases/adni_gold
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adni_agent.run_metadata import inside_repository
from mri_model.skull_strip import QC_PNG, RESULT_FILE
from adni_agent.mri_model import (
    COLLECTED_MANIFEST,
    QC_SHEET_NAME,
    THRESHOLD_CONFIG_PATH,
    DECISION_UNAVAILABLE,
    VariantResults,
    load_threshold_config,
    read_qc_review,
    make_collected_manifest,
)

FINAL_CSV = "final_results.csv"
SUMMARY_FILE = "collect_summary.json"
COLUMNS = (
    "case_id", "diagnosis_group", "decision", "variant_used",
    "qc_bet_B", "qc_mnimask", "unavailable_reason",
    "cog_score", "label_nc_mci_de",
)


def case_ids(dirs: dict[str, Path]) -> list[str]:
    """Every case in either variant's QC sheet or result folders."""

    found: set[str] = set()

    for folder in dirs.values():
        found.update(read_qc_review(folder / "attempt_0" / QC_SHEET_NAME))
        found.update(path.name for path in folder.iterdir()
                     if path.is_dir() and not path.name.startswith("attempt_"))

    return sorted(found)


def collect(dirs: dict[str, Path], out_dir: Path, config: dict[str, Any],
            gold_dir: Path | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir)

    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty; remove it or choose another --out.")

    for variant, folder in dirs.items():
        if not Path(folder).is_dir():
            raise ValueError(f"--{variant.lower().replace('_', '-')} folder not found.")

    results = VariantResults(dirs, config)
    ids = case_ids(results.dirs)
    decisions = results.decide(ids)   # raises, counts only, on any mismatch

    if gold_dir is not None:
        from mri_model.run_qiu import diagnosis_groups

        groups = diagnosis_groups(Path(gold_dir), ids)
    else:
        groups = {case_id: "" for case_id in ids}

    rows = []
    by_group: dict[str, Counter[str]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    for case_id in ids:
        decided = decisions[case_id]
        used, result = decided["variant"], decided["result"]

        if result is not None:
            source = results.dirs[used] / case_id / results.folders[used]
            target = out_dir / case_id
            target.mkdir()
            shutil.copy2(source / RESULT_FILE, target / RESULT_FILE)

            if (source / QC_PNG).is_file():
                shutil.copy2(source / QC_PNG, target / QC_PNG)

        by_group.setdefault(groups[case_id] or "all", Counter())[decided["decision"]] += 1
        rows.append({
            "case_id": case_id,
            "diagnosis_group": groups[case_id],
            "decision": decided["decision"],
            "variant_used": used or "",
            "qc_bet_B": decided["qc"]["bet_B"] or "",
            "qc_mnimask": decided["qc"]["mnimask"] or "",
            "unavailable_reason": decided["reason"] or "",
            "cog_score": "" if result is None else result["cog_score"],
            "label_nc_mci_de": "" if result is None else result["label_nc_mci_de"],
        })

    manifest = make_collected_manifest(results, decisions)
    (out_dir / COLLECTED_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with (out_dir / FINAL_CSV).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "rule_version": "v3",
        "primary_variant": results.primary,
        "cases": len(ids),
        "case_folders_written": sum(1 for d in decisions.values() if d["result"] is not None),
        "by_decision": dict(sorted(Counter(d["decision"] for d in decisions.values()).items())),
        "by_diagnosis_group": {group: dict(sorted(counts.items())) for group, counts in sorted(by_group.items())},
        "unavailable_reasons": dict(sorted(Counter(
            d["reason"] for d in decisions.values() if d["decision"] == DECISION_UNAVAILABLE).items())),
        "variant_used": dict(sorted(Counter(d["variant"] for d in decisions.values() if d["variant"]).items())),
    }
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bet-b", required=True, type=Path, help="run_qiu.py --strip-variant bet_B folder.")
    parser.add_argument("--mnimask", required=True, type=Path, help="run_qiu.py --strip-variant mnimask folder.")
    parser.add_argument("--out", required=True, type=Path, help="New, empty folder for the collected results.")
    parser.add_argument("--thresholds", type=Path, default=THRESHOLD_CONFIG_PATH,
                        help="Config with preprocessing.primary_variant (default: %(default)s).")
    parser.add_argument("--gold-dir", type=Path, default=None, help="Gold folder, for diagnosis groups (optional).")
    parsed = parser.parse_args(arguments)

    if inside_repository(parsed.out):
        parser.error("--out must be outside the repository: the results hold case IDs and scores.")

    try:
        summary = collect({"bet_B": parsed.bet_b, "mnimask": parsed.mnimask}, parsed.out,
                          load_threshold_config(parsed.thresholds), parsed.gold_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print("Selected MRI-model results (counts only):")
    print(json.dumps(summary, indent=2))
    print(f"Per-case table: {FINAL_CSV} in --out (holds case IDs and scores; do not share).")
    print("Build from this folder: python -m scripts.build_adni_cases ... --mri-results <--out>.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
