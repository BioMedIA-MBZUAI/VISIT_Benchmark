"""Precompute the segmentation cache for a cohort, outside any encounter.

Runs exactly what the agent's tools run (same tasks, ROIs, labels and output
names under outputs/segmentations/<case>/), so physician runs later reuse the
masks instead of segmenting during the encounter:

  liver     TotalSegmentator total (organ ROIs), liver_vessels, liver_segments,
            liver_lesions; and the nnU-Net lesion model (tumors.nii.gz)
  kidney    TotalSegmentator total (kidney ROIs); nnU-Net lesion model, then
            kidney_lesions.nii.gz
  pancreas  TotalSegmentator total (pancreas ROIs); nnU-Net lesion model, then
            pancreas_lesions.nii.gz; nnU-Net organ model (pancreas parts)

Masks that already exist are skipped, so it is safe to rerun or to stop.
--shard I/N splits the case list so two processes on two GPUs share the work:

    CUDA_VISIBLE_DEVICES=6 python precompute_segmentations.py --shard 0/2
    CUDA_VISIBLE_DEVICES=7 python precompute_segmentations.py --shard 1/2
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import datetime, timezone

from cancer_agentic.cancers import get_profile
from cancer_agentic.config import SETTINGS
from cancer_agentic.dataset import COHORTS, select_cases
from cancer_agentic.imaging import save_binary_mask
from cancer_agentic.segmentation import run_segmentation, run_totalsegmentator
from cancer_agentic.tools import _LESION_LABELS, _ORGAN_MASK_NAME, LIVER_TOTAL_ROIS

NO_TIMEOUT = 24 * 3600.0


def steps(cancer: str) -> list[tuple[str, dict]]:
    """(output file, how to make it) for one case, in tool order."""
    profile = get_profile(cancer)
    if cancer == "liver":
        return [
            ("organs_total.nii.gz", {"ts": "total", "roi_subset": LIVER_TOTAL_ROIS}),
            ("liver_vessels.nii.gz", {"ts": "liver_vessels", "keep_labels": (1,)}),
            ("liver_segments.nii.gz", {"ts": "liver_segments"}),
            ("liver_lesions.nii.gz", {"ts": "liver_lesions"}),
            ("tumors.nii.gz", {"nnunet": "tumors"}),
        ]
    out = [
        (_ORGAN_MASK_NAME[cancer], {"ts": "total", "roi_subset": profile.organ_names}),
        ("tumors.nii.gz", {"nnunet": "tumors"}),
        (profile.lesion_mask, {"binary_from": "tumors.nii.gz", "labels": _LESION_LABELS[cancer]}),
    ]
    if cancer == "pancreas":
        out.append(("organs.nii.gz", {"nnunet": "organs"}))
    return out


def run_step(case, name: str, how: dict, device: str) -> None:
    folder = SETTINGS.output_dir / "segmentations" / case.case_id
    if "ts" in how:
        run_totalsegmentator(
            task=how["ts"], output_name=name, case_id=case.case_id, ct_path=case.ct_path,
            output_root=SETTINGS.output_dir, conda_env=SETTINGS.conda_env, device=device,
            timeout_seconds=NO_TIMEOUT, roi_subset=tuple(how.get("roi_subset", ())),
            keep_labels=tuple(how.get("keep_labels", ())),
        )
    elif "nnunet" in how:
        run_segmentation(
            kind=how["nnunet"], case_id=case.case_id, ct_path=case.ct_path,
            output_root=SETTINGS.output_dir, conda_env=SETTINGS.conda_env, device=device,
            timeout_seconds=NO_TIMEOUT,
        )
    else:
        save_binary_mask(folder / how["binary_from"], tuple(how["labels"]), folder / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cancer", action="append", choices=("liver", "kidney", "pancreas"))
    parser.add_argument("--cohort", choices=COHORTS, default="expanded")
    parser.add_argument("--only-new", action="store_true",
                        help="Only the v2 additions (the original cases are already cached).")
    parser.add_argument("--shard", default="0/1", help="I/N: take every N-th case starting at I.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--log", help="JSONL log of every step (default outputs/segmentations/precompute_<shard>.jsonl).")
    args = parser.parse_args()
    index, total = (int(x) for x in args.shard.split("/"))
    cancers = args.cancer or ["liver", "kidney", "pancreas"]

    work = []
    for cancer in cancers:
        cases, _ = select_cases(cancer=cancer, cohort=args.cohort)
        work += [(cancer, c) for c in cases if c.added or not args.only_new]
    mine = work[index::total]
    log_path = args.log or SETTINGS.output_dir / "segmentations" / f"precompute_{index}of{total}.jsonl"
    print(f"shard {args.shard}: {len(mine)} of {len(work)} cases ({', '.join(cancers)}, {args.cohort})",
          flush=True)

    failed = 0
    with open(log_path, "a", encoding="utf-8") as log:
        for i, (cancer, case) in enumerate(mine, 1):
            folder = SETTINGS.output_dir / "segmentations" / case.case_id
            for name, how in steps(cancer):
                if (folder / name).is_file():
                    continue
                started = time.monotonic()
                entry = {"time": datetime.now(timezone.utc).isoformat(), "cancer": cancer,
                         "case_id": case.case_id, "output": name}
                try:
                    run_step(case, name, how, args.device)
                    entry["status"] = "ok"
                except Exception as exc:  # noqa: BLE001 - log and go on to the next case
                    entry["status"] = "error"
                    entry["error"] = f"{type(exc).__name__}: {exc}"[-2000:]
                    traceback.print_exc()
                entry["seconds"] = round(time.monotonic() - started, 1)
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(f"[{i}/{len(mine)}] {cancer} {case.case_id} {name}: {entry['status']} "
                      f"({entry['seconds']}s)", flush=True)
                failed += entry["status"] == "error"
    print(f"done; {failed} failed steps (see {log_path})", flush=True)


if __name__ == "__main__":
    main()
