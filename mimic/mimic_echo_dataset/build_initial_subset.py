"""
Pick a stratified random initial_subset for experimentation.

Reads definitive case bundles and selects N cases with variety in:
  - question type (yes/no, severity, numeric)
  - echo structure / finding rule
  - prior MIMIC admission history (PMH present vs absent)

Reads $ENCOUNTER_DATASET_ROOT/work/echo/ (build_case_bundles.py, build_encounter_start.py).
Outputs ($ENCOUNTER_DATASET_ROOT/cases/echo/):
  initial_subset.jsonl                   — full case records
  initial_subset_manifest.json           — selection metadata
  encounter_start_initial_subset.jsonl   — if encounter_start_definitive.jsonl exists

Usage (the paper's 30-case subset):
  python build_initial_subset.py --n 30 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_paths import cases_dir, work_dir

WORK_DIR = work_dir("echo")
DEFAULT_INPUT = WORK_DIR / "echo_case_bundles_definitive.jsonl"
DEFAULT_OUTPUT = cases_dir("echo") / "initial_subset.jsonl"


def _is_ef_numeric_case(case: dict[str, Any]) -> bool:
    """Numeric ejection-fraction question (left out of the cohort)."""
    echo = case.get("echo_encounter") or {}
    if echo.get("question_type") != "numeric":
        return False
    question = (echo.get("question") or "").lower()
    hidden_q = ((case.get("hidden_eval") or {}).get("question") or "").lower()
    return "ejection fraction" in question or "ejection fraction" in hidden_q


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().strip().split("\n") if line.strip()]


def case_features(c: dict[str, Any]) -> dict[str, Any]:
    pre = (c.get("mimic_snapshot") or {}).get("pre_visit") or {}
    n_prior = pre.get("n_prior_admissions", 0)
    return {
        "case_id": c["case_id"],
        "question_type": c["echo_encounter"]["question_type"],
        "structure": c["echo_encounter"]["structure"],
        "rule_name": (c.get("mimic_validation") or {}).get("rule_name"),
        "has_prior_pmh": n_prior > 0 or len(pre.get("pmh_diagnoses") or []) > 0,
        "n_prior_admissions": n_prior,
        "presentation_source": (c.get("patient_actor") or {}).get("presentation_source"),
        "has_discharge_note": bool((c.get("mimic_notes") or {}).get("index_discharge")),
    }


def _proportional_quotas(n: int, cases: list[dict[str, Any]]) -> dict[str, int]:
    """Split n slots across question types in proportion to the definitive pool."""
    counts = Counter(c["echo_encounter"]["question_type"] for c in cases)
    total = sum(counts.values())
    qtypes = [q for q in ("yes_no", "severity", "numeric") if counts.get(q, 0) > 0]
    raw = {q: n * counts.get(q, 0) / total for q in qtypes}
    quotas = {q: int(raw[q]) for q in qtypes}
    remainder = n - sum(quotas.values())
    for q in sorted(qtypes, key=lambda x: raw[x] - quotas[x], reverse=True):
        if remainder <= 0:
            break
        quotas[q] += 1
        remainder -= 1
    return quotas


def stratified_pick(cases: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_qtype: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_qtype[c["echo_encounter"]["question_type"]].append(c)
    for pool in by_qtype.values():
        rng.shuffle(pool)

    quotas = _proportional_quotas(n, cases)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    used_structures: set[str] = set()

    def take(pool: list[dict], k: int) -> None:
        for c in pool:
            if len(selected) >= n or k <= 0:
                break
            if c["case_id"] in selected_ids:
                continue
            selected.append(c)
            selected_ids.add(c["case_id"])
            used_structures.add(c["echo_encounter"]["structure"])
            k -= 1

    # Fill each question-type quota with structure diversity
    for qtype, quota in quotas.items():
        pool = sorted(
            by_qtype.get(qtype, []),
            key=lambda c: c["echo_encounter"]["structure"] in used_structures,
        )
        take(pool, quota)

    # Balance prior PMH (~half with history)
    n_with_prior = sum(
        1
        for c in selected
        if (c.get("mimic_snapshot") or {}).get("pre_visit", {}).get("n_prior_admissions", 0) > 0
    )

    while len(selected) < n:
        need_prior = n_with_prior < n // 2
        pool = [c for c in cases if c["case_id"] not in selected_ids]
        if need_prior:
            sub = [
                c
                for c in pool
                if (c.get("mimic_snapshot") or {}).get("pre_visit", {}).get("n_prior_admissions", 0) > 0
            ]
            pool = sub or pool
        else:
            sub = [
                c
                for c in pool
                if (c.get("mimic_snapshot") or {}).get("pre_visit", {}).get("n_prior_admissions", 0) == 0
            ]
            pool = sub or pool
        pool.sort(
            key=lambda c: (
                c["echo_encounter"]["structure"] in used_structures,
                c["echo_encounter"]["question_type"]
                in Counter(x["echo_encounter"]["question_type"] for x in selected),
            )
        )
        if not pool:
            break
        c = pool[0]
        selected.append(c)
        selected_ids.add(c["case_id"])
        used_structures.add(c["echo_encounter"]["structure"])
        n_with_prior = sum(
            1
            for x in selected
            if (x.get("mimic_snapshot") or {}).get("pre_visit", {}).get("n_prior_admissions", 0) > 0
        )

    return selected[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified initial_subset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-numeric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude numeric ejection-fraction cases (default: true)",
    )
    args = parser.parse_args()

    cases = load_jsonl(args.input.resolve())
    if args.exclude_numeric:
        before = len(cases)
        cases = [c for c in cases if not _is_ef_numeric_case(c)]
        print(f"Excluded {before - len(cases)} numeric EF case(s); pool={len(cases)}")
    picked = stratified_pick(cases, args.n, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for c in picked:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    feats = [case_features(c) for c in picked]
    quotas = _proportional_quotas(args.n, cases)
    manifest = {
        "name": "initial_subset",
        "n_requested": args.n,
        "n_selected": len(picked),
        "seed": args.seed,
        "exclude_numeric": args.exclude_numeric,
        "source": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "question_type_quotas_target": quotas,
        "case_ids": [c["case_id"] for c in picked],
        "features": feats,
        "summary": {
            "question_type": dict(Counter(f["question_type"] for f in feats)),
            "structure": dict(Counter(f["structure"] for f in feats)),
            "rule_name": dict(Counter(f["rule_name"] for f in feats)),
            "has_prior_pmh": dict(Counter(f["has_prior_pmh"] for f in feats)),
            "presentation_source": dict(Counter(f["presentation_source"] for f in feats)),
            "has_discharge_note": sum(1 for f in feats if f["has_discharge_note"]),
        },
    }
    manifest_path = args.output.with_name("initial_subset_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # Encounter start subset if definitive encounters exist
    enc_path = WORK_DIR / "encounter_start_definitive.jsonl"
    enc_out = args.output.with_name("encounter_start_initial_subset.jsonl")
    if enc_path.exists():
        enc_all = {e["case_id"]: e for e in load_jsonl(enc_path)}
        with enc_out.open("w") as f:
            for c in picked:
                e = enc_all.get(c["case_id"])
                if e:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        manifest["encounter_start_output"] = str(enc_out)

    manifest_path.write_text(json.dumps(manifest, indent=2))

    print("=" * 60)
    print("initial_subset built")
    print("=" * 60)
    print(f"Selected: {len(picked)} / {len(cases)}")
    print(f"Output:   {args.output}")
    print(f"Manifest: {manifest_path}")
    print("\nCase IDs:")
    for c in picked:
        pre = (c.get("mimic_snapshot") or {}).get("pre_visit") or {}
        print(
            f"  {c['case_id']}  "
            f"{c['echo_encounter']['question_type']:8}  "
            f"{c['echo_encounter']['structure'][:20]:20}  "
            f"prior_adm={pre.get('n_prior_admissions', 0)}  "
            f"src={(c.get('patient_actor') or {}).get('presentation_source')}"
        )
    print("\nSummary:", json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
