"""
Echo cohort expansion: pick new cases to add to the 30-case initial subset.

The initial subset (30) and its results stay as they are. New cases come from the same
validated pool (echo_case_bundles_definitive.jsonl: visit linked, EchoQA answer agrees
with the admission ICD codes) with the same rules, plus quality checks:

  - yes/no or severity question (numeric excluded, as before)
  - one question per patient; no patient already in the initial subset
  - patient story from the discharge note (presentation_source mimic_discharge_note);
    the patient is the physician's only history source now that the note tool is off
  - the clip is on disk and gives the stills the models see (24 frames, not blank)

Stratified as agreed for the paper (Fable's review): yes/no reaches 25 yes / 25 no, and
severity gets 33 more, including every "Normal" answer; within each group, questions are
spread across heart structures. Seed 42.

    python mimic_echo_dataset/build_additions.py            # dry run: counts only
    python mimic_echo_dataset/build_additions.py --write    # write the additions files

Reads the definitive pool from $ENCOUNTER_DATASET_ROOT/work/echo/ and the initial subset from
$ENCOUNTER_DATASET_ROOT/cases/echo/; writes into $ENCOUNTER_DATASET_ROOT/cases/echo/:
    additions.jsonl, encounter_start_additions.jsonl, additions_manifest.json
Needs encounter_core on the path (run from the mimic/ folder) for the frame extraction.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # encounter_core

from data_paths import cases_dir, work_dir  # noqa: E402

POOL = work_dir("echo") / "echo_case_bundles_definitive.jsonl"
POOL_ENCOUNTER = work_dir("echo") / "encounter_start_definitive.jsonl"
PACK = cases_dir("echo")
CURRENT = PACK / "initial_subset.jsonl"

SEED = 42
# Additions per (question type, answer group). Initial subset has 13 yes/no (2 yes,
# 11 no) and 17 severity: 23 yes + 14 no -> 25/25; 33 severity -> 50; total 100.
# Severity: every good "Normal" answer is taken, and the rest of the 33 come from the
# other grades (the "other" target is 33 minus the Normal ones taken).
SEVERITY_ADD = 33
TARGETS = {("yes_no", "Yes"): 23, ("yes_no", "No"): 14, ("severity", "Normal"): None, ("severity", "other"): None}
N_FRAMES = 24
MIN_FRAME_STD = 8.0  # pixel std of a still; below this the still is essentially blank


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def data_video_path(bundle: dict) -> Path:
    return Path(bundle["echo_encounter"]["video_path"])


def clip_ok(video: Path) -> tuple[bool, str]:
    """Same extraction as the models get (vlm_client._extract_echo_frames)."""
    from PIL import Image, ImageStat

    from encounter_core.runner.vlm_client import _extract_echo_frames

    if not video.exists():
        return False, "video missing"
    frames = _extract_echo_frames(str(video), N_FRAMES)
    if len(frames) < N_FRAMES:
        return False, f"only {len(frames)} frames"
    stds = [sum(ImageStat.Stat(Image.open(f).convert("L")).stddev) for f in frames]
    if sorted(stds)[len(stds) // 2] < MIN_FRAME_STD:
        return False, "frames blank"
    return True, ""


def bucket(b: dict) -> tuple[str, str]:
    q = b["echo_encounter"]["question_type"]
    a = b["hidden_eval"]["answer"]
    if q == "yes_no":
        return q, a
    return q, "Normal" if a == "Normal" else "other"


def spread_pick(cands: list[dict], n: int | None, rng: random.Random, used_subjects: set) -> list[dict]:
    """Round-robin across structures so one structure does not dominate."""
    by_struct: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        by_struct[c["echo_encounter"]["structure"]].append(c)
    for v in by_struct.values():
        rng.shuffle(v)
    order = sorted(by_struct)
    rng.shuffle(order)
    picked: list[dict] = []
    while (n is None or len(picked) < n) and any(by_struct.values()):
        for s in order:
            if n is not None and len(picked) >= n:
                break
            while by_struct[s]:
                c = by_struct[s].pop()
                if c["subject_id"] in used_subjects:
                    continue
                picked.append(c)
                used_subjects.add(c["subject_id"])
                break
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    current = load(CURRENT)
    cur_ids = {c["case_id"] for c in current}
    cur_subjects = {c["subject_id"] for c in current}
    pool = [b for b in load(POOL) if b.get("included", True)]
    funnel = Counter()
    eligible = []
    for b in pool:
        funnel["definitive pool"] += 1
        if b["echo_encounter"]["question_type"] not in ("yes_no", "severity"):
            continue
        funnel["yes/no or severity"] += 1
        if b["case_id"] in cur_ids or b["subject_id"] in cur_subjects:
            continue
        funnel["not in initial subset (case or patient)"] += 1
        if (b.get("patient_actor") or {}).get("presentation_source") != "mimic_discharge_note":
            continue
        funnel["story from discharge note"] += 1
        eligible.append(b)

    rng = random.Random(SEED)
    rng.shuffle(eligible)
    # Clip check on the candidates only when needed (it extracts frames): check all
    # eligible ones so the report shows the true number of good-quality cases.
    good, bad = [], Counter()
    for b in eligible:
        ok, why = clip_ok(data_video_path(b))
        if ok:
            good.append(b)
        else:
            bad[why] += 1
    funnel["clip gives 24 usable stills"] = len(good)
    # One question per patient at the pool level (counts unique patients)
    funnel["unique patients"] = len({b["subject_id"] for b in good})

    by_bucket: dict[tuple, list] = defaultdict(list)
    for b in good:
        by_bucket[bucket(b)].append(b)
    print("Funnel:")
    for k, v in funnel.items():
        print(f"  {k}: {v}")
    if bad:
        print("  clip failures:", dict(bad))
    print("Good-quality candidates by group:", {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(by_bucket.items())})

    used: set = set()
    picked: list[dict] = []
    for key in [("yes_no", "Yes"), ("severity", "Normal"), ("yes_no", "No"), ("severity", "other")]:
        n = TARGETS[key]
        if key == ("severity", "other"):
            n = SEVERITY_ADD - sum(bucket(b) == ("severity", "Normal") for b in picked)
        got = spread_pick(by_bucket.get(key, []), n, rng, used)
        if n is not None and len(got) < n:
            print(f"  NOTE: {key} has only {len(got)} good cases (wanted {n})")
        picked += got
    picked_by = Counter(f"{bucket(b)[0]}:{b['hidden_eval']['answer']}" for b in picked)
    print(f"Selected {len(picked)} additions:", dict(sorted(picked_by.items())))
    print("  structures:", dict(Counter(b["echo_encounter"]["structure"] for b in picked).most_common()))
    total = Counter(f"{bucket(b)[0]}:{bucket(b)[1]}" for b in current + picked)
    print("Initial + additions:", len(current) + len(picked), dict(sorted(total.items())))

    if not args.write:
        print("\nDry run. Add --write to write the additions files.")
        return 0

    enc_index = {e["case_id"]: e for e in load(POOL_ENCOUNTER)}
    bundles, encounters = [], []
    for b in picked:
        b = json.loads(json.dumps(b))
        b["echo_encounter"]["video_path"] = str(data_video_path(b))
        bundles.append(b)
        e = json.loads(json.dumps(enc_index[b["case_id"]]))
        vis = e.setdefault("runtime_notes", {}).setdefault("physician_visible_fields", [])
        if "physician_objective" not in vis:
            vis.append("physician_objective")
        encounters.append(e)
    PACK.mkdir(parents=True, exist_ok=True)
    (PACK / "additions.jsonl").write_text("".join(json.dumps(b) + "\n" for b in bundles))
    (PACK / "encounter_start_additions.jsonl").write_text("".join(json.dumps(e) + "\n" for e in encounters))
    manifest = {
        "name": "additions",
        "extends": "initial_subset",
        "n_selected": len(picked),
        "seed": SEED,
        "source": str(POOL),
        "selection_rule": (
            "Definitive pool (visit linked, EchoQA answer agrees with admission ICDs); yes/no or "
            "severity; one question per patient; no patient from the initial subset; story from "
            "the discharge note; clip gives 24 non-blank stills. Stratified: yes/no to 25 yes / "
            "25 no; severity +33 including every Normal; spread across structures."
        ),
        "funnel": dict(funnel),
        "targets": {"yes_no:Yes": 23, "yes_no:No": 14, "severity (incl. every Normal)": SEVERITY_ADD},
        "selected_counts": dict(picked_by),
        "initial_plus_additions": dict(total),
        "case_ids": [b["case_id"] for b in bundles],
    }
    (PACK / "additions_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Wrote", PACK / "additions.jsonl", PACK / "encounter_start_additions.jsonl", PACK / "additions_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
