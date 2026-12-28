#!/usr/bin/env python3
"""Blind QC comparison of the two skull-strip variants (run_qiu.py --strip-variant).

Make mode: from the output folders of the candidate runs (--variant-dir,
two or more), every case's first-pass QC image of every candidate is copied
to --out-dir as qc_<code>.png, with a random code and its text chunks
removed. Each image's title is neutral (run_qiu.py writes no case ID,
variant or -f into the images) and the file name holds only the code. The
order is shuffled with a fixed seed. Two files are written: qc_blind.csv
(code and an empty qc column, the only file to fill in) and, separately,
key_DO_NOT_OPEN.csv (code -> case, variant, -f). Each image is checked
against the hash its attempt recorded.

Score mode (--score), after qc_blind.csv is filled in with pass,
fail_tissue, fail_cut or fail_other: joins it with the key and prints
counts only: per candidate, per candidate and diagnosis group (--gold-dir),
and how many cases the candidates disagree on. It writes each candidate's
ratings, in the case builder's format (case_id, qc), to
<variant-dir>/attempt_0/qc_review.csv.

Examples:
    python -m mri_model.make_qc_comparison \\
        --variant-dir $ADNI_WORK_DIR/mri/qiu_bet_B \\
        --variant-dir $ADNI_WORK_DIR/mri/qiu_mnimask \\
        --out-dir $ADNI_WORK_DIR/mri/qc_compare
    python -m mri_model.make_qc_comparison --score \\
        --out-dir $ADNI_WORK_DIR/mri/qc_compare --gold-dir $ADNI_WORK_DIR/cases/adni_gold
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_model.skull_strip import QC_PNG, RESULT_FILE, RULE_VERSION, canonical, sheet_dir
from mri_model.vendored import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BLIND_SHEET = "qc_blind.csv"
KEY_FILE = "key_DO_NOT_OPEN.csv"
INFO_FILE = "comparison_info.json"
KEY_COLUMNS = ("code", "case_id", "arm", "variant", "step7_f", "step7_g", "variant_dir")
QC_VALUES = ("pass", "fail_tissue", "fail_cut", "fail_other")
DEFAULT_SEED = 20261113
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Chunks that can carry text, dates or other metadata; image data is kept.
DROPPED_CHUNKS = {b"tEXt", b"zTXt", b"iTXt", b"tIME", b"eXIf"}


def inside_repository(path: Path) -> bool:
    resolved = Path(path).expanduser().resolve()
    return resolved == PROJECT_ROOT or PROJECT_ROOT in resolved.parents


def strip_png_metadata(data: bytes) -> bytes:
    """The PNG without text, time and EXIF chunks; every chunk's CRC is checked."""

    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("A QC image is not a PNG file.")

    out = [PNG_SIGNATURE]
    position = len(PNG_SIGNATURE)

    while position < len(data):
        if position + 8 > len(data):
            raise ValueError("A QC image is truncated.")

        length, kind = struct.unpack(">I4s", data[position:position + 8])
        end = position + 12 + length

        if end > len(data):
            raise ValueError("A QC image is truncated.")

        crc = struct.unpack(">I", data[end - 4:end])[0]

        if zlib.crc32(kind + data[position + 8:end - 4]) & 0xFFFFFFFF != crc:
            raise ValueError("A QC image has a damaged chunk.")

        if kind not in DROPPED_CHUNKS:
            out.append(data[position:end])

        position = end

        if kind == b"IEND":
            break

    return b"".join(out)


def first_pass_images(variant_dir: Path) -> list[dict[str, Any]]:
    """Every ok attempt-0 result in a run_qiu.py output folder."""

    found = []

    for path in sorted(Path(variant_dir).glob(f"*/*/{RESULT_FILE}")):
        stored = json.loads(path.read_text(encoding="utf-8"))
        preprocessing = stored.get("preprocessing") or {}

        if preprocessing.get("rule_version") != RULE_VERSION or preprocessing.get("attempt") != 0:
            continue

        if preprocessing.get("status") != "ok":
            continue

        found.append({
            "case_id": stored["case_id"],
            "variant": preprocessing["variant"],
            "step7_f": canonical(preprocessing["step7_f"]),
            "step7_g": canonical(preprocessing["step7_g"]),
            "png": path.parent / QC_PNG,
            "png_sha256": preprocessing.get("qc_image_sha256"),
            "mask_sha256": (stored.get("mask") or {}).get("sha256"),
            "variant_dir": str(Path(variant_dir).expanduser().resolve()),
        })

    return found


def arm_name(item: dict[str, Any]) -> str:
    return f"{item['variant']}_f{item['step7_f']}" + ("" if item["step7_g"] == "0.0" else f"_g{item['step7_g']}")


def make(variant_dirs: list[Path], out_dir: Path, seed: int) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    arms: dict[str, str] = {}

    for variant_dir in variant_dirs:
        found = first_pass_images(variant_dir)

        if not found:
            raise ValueError("A --variant-dir has no ok first-pass results.")

        for item in found:
            item["arm"] = arm_name(item)

            if arms.setdefault(item["arm"], item["variant_dir"]) != item["variant_dir"]:
                raise ValueError("Two --variant-dir folders hold the same variant and -f.")

        items += found

    per_case_arm = Counter((item["case_id"], item["arm"]) for item in items)

    if any(count > 1 for count in per_case_arm.values()):
        raise ValueError("A case has two first-pass images for one variant and -f.")

    for item in items:
        if not item["png"].is_file() or sha256_file(item["png"]) != item["png_sha256"]:
            raise ValueError("A QC image is missing or differs from the one its attempt recorded.")

    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("--out-dir must be new or empty (it may hold earlier ratings).")

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items.sort(key=lambda item: (item["case_id"], item["arm"]))
    rng.shuffle(items)
    codes: set[str] = set()

    for item in items:
        code = f"{rng.getrandbits(16):04x}"

        while code in codes:
            code = f"{rng.getrandbits(16):04x}"

        codes.add(code)
        item["code"] = code
        (out_dir / f"qc_{code}.png").write_bytes(strip_png_metadata(item["png"].read_bytes()))

    with (out_dir / BLIND_SHEET).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("code", "qc"))
        writer.writerows((item["code"], "") for item in items)

    with (out_dir / KEY_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(KEY_COLUMNS)
        writer.writerows([item[column] for column in KEY_COLUMNS] for item in items)

    cases = {item["case_id"] for item in items}
    cases_by_arm = {arm: {item["case_id"] for item in items if item["arm"] == arm} for arm in arms}
    identical = 0

    for case_id in cases:
        digests = [item["mask_sha256"] for item in items if item["case_id"] == case_id and item["mask_sha256"]]
        identical += len(digests) != len(set(digests))

    info = {
        "seed": seed,
        "images": len(items),
        "cases": len(cases),
        "candidates": len(arms),
        "cases_missing_a_candidate": sum(
            any(case_id not in arm_cases for arm_cases in cases_by_arm.values()) for case_id in cases
        ),
        "cases_with_identical_masks_across_candidates": identical,
    }
    (out_dir / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def read_blind_sheet(path: Path) -> dict[str, str]:
    ratings: dict[str, str] = {}
    unrated = bare_fail = 0

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)

        if [name for name in ("code", "qc") if name not in (reader.fieldnames or [])]:
            raise ValueError(f"{BLIND_SHEET} needs the columns code and qc.")

        for row in reader:
            code = (row.get("code") or "").strip()
            value = (row.get("qc") or "").strip().lower()

            if not code:
                continue

            if value == "fail":
                bare_fail += 1
            elif value not in QC_VALUES:
                unrated += 1
            else:
                ratings[code] = value

    if bare_fail:
        raise ValueError(f"{bare_fail} row(s) say 'fail'; use fail_tissue, fail_cut or fail_other.")

    if unrated:
        raise ValueError(f"{unrated} row(s) have no QC value; use one of {', '.join(QC_VALUES)}.")

    return ratings


def write_candidate_sheet(path: Path, decisions: dict[str, str]) -> None:
    """case_id, qc; an existing sheet's entered values must agree."""

    rows: dict[str, str] = {}

    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = {row["case_id"]: (row.get("qc") or "").strip() for row in csv.DictReader(handle)}

    conflicts = sum(1 for case_id, value in rows.items()
                    if value and case_id in decisions and decisions[case_id] != value)

    if conflicts:
        raise ValueError(f"{conflicts} row(s) of an existing attempt-0 QC sheet hold other values; "
                         "nothing was written.")

    rows.update(decisions)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case_id", "qc"))
        writer.writerows(sorted(rows.items()))


def score(out_dir: Path, gold_dir: Path | None) -> dict[str, Any]:
    from mri_model.run_qiu import diagnosis_groups

    ratings = read_blind_sheet(out_dir / BLIND_SHEET)

    with (out_dir / KEY_FILE).open(newline="", encoding="utf-8") as handle:
        key = list(csv.DictReader(handle))

    if {row["code"] for row in key} != set(ratings):
        raise ValueError(f"{BLIND_SHEET} and the key list different codes.")

    by_arm: dict[str, dict[str, str]] = {}
    arm_dirs: dict[str, Path] = {}

    for row in key:
        by_arm.setdefault(row["arm"], {})[row["case_id"]] = ratings[row["code"]]
        arm_dirs[row["arm"]] = Path(row["variant_dir"])

    cases = sorted({row["case_id"] for row in key})
    groups = diagnosis_groups(gold_dir, cases)
    counts = {arm: {value: sum(v == value for v in decisions.values()) for value in QC_VALUES}
              for arm, decisions in sorted(by_arm.items())}
    by_group = {
        arm: {
            group: {value: sum(1 for case_id, v in decisions.items() if groups[case_id] == group and v == value)
                    for value in QC_VALUES}
            for group in sorted(set(groups.values()))
        }
        for arm, decisions in sorted(by_arm.items())
    }
    in_all = [case_id for case_id in cases if all(case_id in decisions for decisions in by_arm.values())]
    disagree = sum(len({decisions[case_id] for decisions in by_arm.values()}) > 1 for case_id in in_all)
    summary: dict[str, Any] = {
        "images_rated": len(ratings),
        "cases": len(cases),
        "cases_rated_for_every_candidate": len(in_all),
        "counts_by_candidate": counts,
        "counts_by_candidate_and_diagnosis_group": by_group,
        "cases_where_candidates_disagree": disagree,
    }

    if len(by_arm) == 2:
        first, second = sorted(by_arm)
        pairs = Counter((by_arm[first][case_id], by_arm[second][case_id]) for case_id in in_all)
        summary["cross_table"] = {f"{first}={a} | {second}={b}": n for (a, b), n in sorted(pairs.items())}
        summary["both_pass"] = pairs[("pass", "pass")]

    for arm, decisions in by_arm.items():
        write_candidate_sheet(sheet_dir(arm_dirs[arm], 0) / "qc_review.csv", decisions)

    return summary


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant-dir", type=Path, action="append", default=[],
                        help="A run_qiu.py output folder (one per --strip-variant); give two or more.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Comparison folder, outside the repository (new or empty for make).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--score", action="store_true", help="Score a filled-in qc_blind.csv.")
    parser.add_argument("--gold-dir", type=Path, default=None, help="Score mode: counts by diagnosis group.")
    parsed = parser.parse_args(arguments)
    out_dir = parsed.out_dir.expanduser()

    if inside_repository(out_dir):
        parser.error("--out-dir must be outside the repository: the key holds case IDs.")

    try:
        if parsed.score:
            summary = score(out_dir, parsed.gold_dir)
            print("Counts only:")
            print(json.dumps(summary, indent=2))
            print("Wrote each candidate's attempt_0/qc_review.csv (do not share).")
            return 0

        if len(parsed.variant_dir) < 2:
            parser.error("Give at least two --variant-dir folders.")

        for variant_dir in parsed.variant_dir:
            if inside_repository(variant_dir):
                parser.error("--variant-dir must be outside the repository.")

        info = make([path.expanduser() for path in parsed.variant_dir], out_dir, parsed.seed)
    except ValueError as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 2

    print("Counts only:")
    print(json.dumps(info, indent=2))

    if info["cases_with_identical_masks_across_candidates"]:
        print(f"Warning: {info['cases_with_identical_masks_across_candidates']} case(s) have identical "
              "brain masks in two candidates.")

    print(f"Rate the images in {BLIND_SHEET}; do not open {KEY_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
