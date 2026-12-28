#!/usr/bin/env python3
"""Run the L2C-FNN ensemble of one bundle on the input table.

Runs in the Python 3.8 environment (progression_model/environment.yml), from
the repository root:

    python -m progression_model.run_l2c --input-table T --map M --out-dir O \
        [--bundle-dir D] [--device cpu] [--cohort C]

The authors' own functions do the work, called directly, one case at a time
(the case's pseudo-participants together), so one failing case never stops
the run:

  step 2  data_processing.step2_baseline_gen.main      constants from the bl row
  step 3  data_processing.step3_fold_gen.main -> gen_test, with a test_mask.csv
          that keeps every input row (the authors' step 1 would keep only the
          first half of each participant's rows, to predict the second half)
  step 4  data_processing.step4_frog_gen.main -> gen_L2C_test, horizon 120
  step 5  data_processing.step5_gauss_data_process.gen_data with normaliser i
          of the bundle for model i (as step5_predict_only_data_process does)
  then    load_models_from_bundle, predict, build_pred_frame and
          average_ensemble_predictions over every model of the bundle.

The site is COHORT, so step 4 reads the AGE column and step 2 uses
ADNI_marriage_conv. CBIG_L2C_ROOT_PATH (and so the pretrained directory)
points at a temporary folder outside the repository. The device is set
here; predict_only_evaluation.main, which ignores --device, is not used.

Forecast month m starts at the last input row (the index visit): its
features are those m x 30.25 days later.

Outputs in --out-dir (outside any git repository: results hold values):
  results/<case_id>.json  per variant and call (under "current_only": prior
                          diagnoses missing, the call the only DX): CN/MCI/
                          Dementia probabilities at months 24 and 36 (ensemble
                          mean, unrounded) and the most likely state; with
                          bundle_id, bundle hashes, the vendored commit,
                          environment versions, row counts and status.
  run_summary.json        counts only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import time
import traceback
from argparse import Namespace
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from progression_model.vendored import (  # noqa: E402
    BUNDLE_FILES,
    BUNDLE_NORMALISERS,
    BUNDLE_WEIGHTS,
    L2C_COMMIT,
    RELEASED_BUNDLE_DIR,
    RELEASED_BUNDLE_ID,
    VENDOR_DIR,
    VENDORED_FILE_SHA256,
    bundle_hashes,
    check_vendored_files,
)


SITE = "COHORT"  # not ADNI: step 4 reads AGE, step 2 uses ADNI_marriage_conv
FORECAST_HORIZON = 120
FORECAST_MONTHS = (24, 36)
DAYS_PER_FORECAST_MONTH = 30.25  # step4_frog_gen.py:189 and :267
INPUT_DIM = 101
BATCH_SIZE = 512
SEED = 0
STATES = ("CN", "MCI", "Dementia")
CLASS_COLUMNS = {
    "CN": "CN relative probability",
    "MCI": "MCI relative probability",
    "Dementia": "AD relative probability",
}
# As in predict_only_evaluation.py:233-243.
AVERAGED_COLUMNS = [
    "CN relative probability",
    "MCI relative probability",
    "AD relative probability",
    "MMSE",
    "MMSE 50% CI lower",
    "MMSE 50% CI upper",
    "Ventricles_ICV",
    "Ventricles_ICV 50% CI lower",
    "Ventricles_ICV 50% CI upper",
]
RESULTS_SUBDIRECTORY = "results"
SUMMARY_FILE = "run_summary.json"
MAP_COLUMNS = ("pseudo_id", "case_id", "call", "variant", "history")
# The only history setting (adni_agent.progression_model.CURRENT_ONLY; this
# script runs in the Python 3.8 environment and does not import adni_agent).
HISTORY = "current_only"


# --- the vendored code ----------------------------------------------------------

def point_config_at(global_config: Any, root: Path) -> None:
    """Point every path of the authors' global_config at root.

    config.py reads CBIG_L2C_ROOT_PATH when it is imported; the attributes
    are set again here so that a second root (another run, a test) is used too.
    """

    root = Path(root)
    os.environ["CBIG_L2C_ROOT_PATH"] = str(root)
    global_config.root_path = root
    global_config.raw_data_path = root / "raw_data"
    global_config.split_path = root / "data" / "folds_split"
    global_config.baseline_path = root / "data" / "baselines"
    global_config.fold_gen_path = root / "data" / "fold_gen"
    global_config.frog_path = root / "data" / "frog_feature"
    global_config.processed_frog = root / "data" / "processed_frog"
    global_config.clean_gt_path = root / "data" / "folds_split" / "clean_gt"
    global_config.minrnn_path = root / "data" / "minrnn_data"
    global_config.checkpoint_dir = root / "checkpoints"
    global_config.prediction_dir = root / "predictions"
    global_config.reference_dir = root / "ref_results"
    global_config.pretrained_dir = root / "pretrained_model"


def load_vendored(root: Path) -> SimpleNamespace:
    """Import the authors' modules with every path under root."""

    os.environ["CBIG_L2C_ROOT_PATH"] = str(root)

    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))

    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from config import global_config
    from data_processing import step2_baseline_gen, step3_fold_gen, step4_frog_gen
    from data_processing import step5_gauss_data_process
    from models.L2C_FNN.dataset import TestDataset
    from models.L2C_FNN.evaluation import predict
    from models.L2C_FNN.misc import build_pred_frame
    from models.L2C_FNN.predict_only_evaluation import (
        average_ensemble_predictions,
        load_models_from_bundle,
    )

    point_config_at(global_config, root)
    return SimpleNamespace(
        np=np, pd=pd, torch=torch, DataLoader=DataLoader, global_config=global_config,
        step2=step2_baseline_gen, step3=step3_fold_gen, step4=step4_frog_gen,
        step5=step5_gauss_data_process, TestDataset=TestDataset, predict=predict,
        build_pred_frame=build_pred_frame, average_ensemble_predictions=average_ensemble_predictions,
        load_models_from_bundle=load_models_from_bundle,
    )


def environment_versions(v: SimpleNamespace) -> Dict[str, str]:
    import joblib
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": v.torch.__version__,
        "numpy": v.np.__version__,
        "pandas": v.pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def seed_everything(v: SimpleNamespace) -> None:
    random.seed(SEED)
    v.np.random.seed(SEED)
    v.torch.manual_seed(SEED)


# --- one case -------------------------------------------------------------------

class StepError(RuntimeError):
    def __init__(self, step: str, error: BaseException) -> None:
        super().__init__(f"{step}: {type(error).__name__}: {error}")
        self.step = step
        self.error = error


def reset_work(v: SimpleNamespace) -> None:
    for folder in (v.global_config.raw_data_path, v.global_config.root_path / "data",
                   v.global_config.prediction_dir):
        shutil.rmtree(str(folder), ignore_errors=True)

    v.global_config.raw_data_path.mkdir(parents=True)
    v.global_config.prediction_dir.mkdir(parents=True)


def write_case_inputs(v: SimpleNamespace, header: List[str], rows: List[List[str]]) -> None:
    """The case's rows as raw_data/COHORT.csv, and a mask keeping every row."""

    with (v.global_config.raw_data_path / f"{SITE}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    split = v.global_config.split_path / SITE
    split.mkdir(parents=True, exist_ok=True)
    rid, examdate = header.index("RID"), header.index("EXAMDATE")

    with (split / "test_mask.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["RID", "EXAMDATE", "test"])
        writer.writerows([[row[rid], row[examdate], 1] for row in rows])


def l2c_features(v: SimpleNamespace) -> None:
    """Steps 2 to 4: baselines, test inputs and L2C features."""

    try:
        v.step2.main(Namespace(site=SITE, seed=SEED))
    except Exception as error:
        raise StepError("step2_baseline", error)

    try:
        v.step3.main(Namespace(site=SITE, seed=SEED, need_split=False, independent_test=True,
                               forecast_horizon=FORECAST_HORIZON))
    except Exception as error:
        raise StepError("step3_gen_test", error)

    try:
        v.step4.main(Namespace(fold=0, site=SITE, seed=SEED, use_full=False, use_adas=False,
                               need_split=False, independent_test=True,
                               forecast_horizon=FORECAST_HORIZON))
    except Exception as error:
        raise StepError("step4_gen_L2C_test", error)


def ensemble_predictions(v: SimpleNamespace, models: list, normalisers: list, device: Any) -> Any:
    """Step 5 with normaliser i for model i, then the ensemble mean."""

    sub_frame = v.global_config.fold_gen_path / SITE / "submission_test.csv"
    frames = []

    for fold, model in enumerate(models):
        try:
            data = v.step5.gen_data(fold, Namespace(use_adas=False, independent_test=True, site=SITE),
                                    normalisers[fold])
        except Exception as error:
            raise StepError("step5_normalise", error)

        try:
            loader = v.DataLoader(v.TestDataset(data["test"]), batch_size=BATCH_SIZE,
                                  shuffle=False, drop_last=False)
            prediction = v.predict(model, loader, data, device)
            csv_path = v.global_config.prediction_dir / f"prediction_{fold}.csv"
            v.build_pred_frame(str(sub_frame), prediction, data["test"]["input"], str(csv_path))
            frames.append(v.pd.read_csv(csv_path))
        except Exception as error:
            raise StepError("predict", error)

    try:
        return v.average_ensemble_predictions(frames, AVERAGED_COLUMNS)
    except Exception as error:
        raise StepError("ensemble", error)


def most_likely(probabilities: Dict[str, float]) -> str:
    """The state with the highest unrounded probability (first on a tie)."""

    return max(STATES, key=lambda state: (probabilities[state], -STATES.index(state)))


def extract_results(averaged: Any, mapping_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    """history -> variant -> call -> month_24/month_36."""

    results: Dict[str, Any] = {}

    for entry in mapping_rows:
        frame = averaged[averaged["RID"] == int(entry["pseudo_id"])]
        forecast = {}

        for month in FORECAST_MONTHS:
            rows = frame[frame["Forecast Month"] == month]

            if len(rows) != 1:
                raise ValueError(f"{len(rows)} forecast rows for month {month} of one pseudo-participant")

            row = rows.iloc[0]
            probabilities = {state: float(row[column]) for state, column in CLASS_COLUMNS.items()}
            forecast[f"month_{month}"] = {
                "probabilities": probabilities,
                "most_likely": most_likely(probabilities),
            }

        results.setdefault(entry["history"], {}).setdefault(entry["variant"], {})[entry["call"]] = forecast

    return results


def run_case(v: SimpleNamespace, header: List[str], rows: List[List[str]],
             mapping_rows: List[Dict[str, str]], models: list, normalisers: list, device: Any
             ) -> Dict[str, Any]:
    """Every pseudo-participant of one case. Never raises."""

    record: Dict[str, Any] = {
        "status": "ok",
        "failed_step": None,
        "error": None,
        "input_rows": len(rows),
        "pseudo_participants": len(mapping_rows),
    }

    try:
        try:
            reset_work(v)
            write_case_inputs(v, header, rows)
        except Exception as error:
            raise StepError("write_inputs", error)

        l2c_features(v)
        averaged = ensemble_predictions(v, models, normalisers, device)

        try:
            record["results"] = extract_results(averaged, mapping_rows)
        except Exception as error:
            raise StepError("extract", error)
    except StepError as error:
        record.update(status="failed", failed_step=error.step,
                      error=f"{type(error.error).__name__}: {error.error}")
        record["traceback"] = "".join(traceback.format_exception(
            type(error.error), error.error, error.error.__traceback__))[-4000:]
    except Exception as error:  # anything not inside a step
        record.update(status="failed", failed_step="unknown", error=f"{type(error).__name__}: {error}")

    return record


# --- inputs ---------------------------------------------------------------------

def check_outside_repository(path: Path, label: str) -> None:
    resolved = Path(path).expanduser().resolve()

    for folder in (resolved, *resolved.parents):
        if (folder / ".git").exists():
            raise ValueError(f"{label} must be outside any git repository: it holds row-level results.")


def read_table(path: Path) -> tuple:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)

    if "RID" not in header or "EXAMDATE" not in header:
        raise ValueError(f"{Path(path).name} has no RID or EXAMDATE column.")

    return header, rows


def read_map(path: Path) -> List[Dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        if tuple(reader.fieldnames or ()) != MAP_COLUMNS:
            raise ValueError(f"{Path(path).name} must have the columns {', '.join(MAP_COLUMNS)}.")

        rows = list(reader)

    if any(row["history"] != HISTORY for row in rows):
        raise ValueError(f"{Path(path).name} has rows with a history other than {HISTORY}: "
                         "build the map again with build_l2c_input.py.")

    return rows


def case_groups(path: Optional[Path]) -> Dict[str, str]:
    """case_id -> INDEX_DIAGNOSIS from a cohort file (for counts only)."""

    if path is None:
        return {}

    groups = {}

    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            row = {key.strip().upper(): (value or "").strip() for key, value in row.items() if key}
            rid = str(int(float(row["RID"])))
            groups[f"adni_{rid}"] = row.get("INDEX_DIAGNOSIS") or "unknown"

    return groups


def resolve_bundle(bundle_dir: Optional[Path]) -> tuple:
    """(bundle folder, bundle_id, hashes) of the released ensemble.

    The folder is the vendored one by default, or --bundle-dir: a copy of the
    released files, checked against their hashes.
    """

    bundle_dir = Path(bundle_dir) if bundle_dir is not None else RELEASED_BUNDLE_DIR

    for name in BUNDLE_FILES:
        if not (bundle_dir / name).is_file():
            raise FileNotFoundError(f"The bundle folder has no {name}.")

    hashes = bundle_hashes(bundle_dir)
    released = {name: VENDORED_FILE_SHA256[f"predict_only/pretrained_model/{name}"] for name in BUNDLE_FILES}

    if hashes != released:
        raise ValueError("The bundle's files are not the released ones (released_6f9fed8).")

    return bundle_dir, RELEASED_BUNDLE_ID, hashes


def load_bundle(v: SimpleNamespace, bundle_dir: Path, device: Any) -> tuple:
    """(models, normalisers), loaded only by the authors' own code."""

    import joblib

    normalisers = joblib.load(str(bundle_dir / BUNDLE_NORMALISERS))
    entries = len(v.torch.load(str(bundle_dir / BUNDLE_WEIGHTS), map_location="cpu"))

    if entries != len(normalisers):
        raise ValueError(f"The bundle has {entries} models but {len(normalisers)} normalisers.")

    models = v.load_models_from_bundle(str(bundle_dir / BUNDLE_WEIGHTS), entries, INPUT_DIM)

    if len(models) != entries:
        raise ValueError(f"Only {len(models)} of {entries} models could be loaded.")

    return [model.to(device) for model in models], normalisers


# --- command line -----------------------------------------------------------------

def _counts(records: Dict[str, Dict[str, Any]], groups: Dict[str, str], case_ids) -> Dict[str, Any]:
    chosen = [case_id for case_id in records if case_id in case_ids]
    by_group: Dict[str, Counter] = {}

    for case_id in chosen:
        by_group.setdefault(groups.get(case_id, "unknown"), Counter())[records[case_id]["status"]] += 1

    return {
        "cases": len(chosen),
        "ok": sum(records[c]["status"] == "ok" for c in chosen),
        "failed": sum(records[c]["status"] == "failed" for c in chosen),
        "failed_by_step": dict(Counter(records[c]["failed_step"] for c in chosen if records[c]["status"] != "ok")),
        "by_group": {group: dict(counts) for group, counts in sorted(by_group.items())},
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-table", type=Path, required=True, help="build_l2c_input.py --input-table")
    parser.add_argument("--map", type=Path, required=True, help="build_l2c_input.py --map")
    parser.add_argument("--out-dir", type=Path, required=True, help="outside any git repository")
    parser.add_argument("--bundle-dir", type=Path, default=None,
                        help="A copy of the released L2C_FNN_weights.pt + L2C_FNN_ADNI_param.joblib "
                             "(default: the vendored pretrained_model folder)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cohort", type=Path, default=None, help="cohort.csv, for counts by group")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="scratch folder for the authors' files (default: a new temporary folder)")
    return parser


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def progress_line(number: int, total: int, status: str, case_seconds: float, elapsed_seconds: float) -> str:
    """One line per case: its number, status and time. Never the case ID."""

    left = elapsed_seconds / number * (total - number)
    return (f"[{number}/{total}] {status} in {case_seconds:.0f} s; "
            f"elapsed {elapsed_seconds / 60:.1f} min, about {left / 60:.0f} min left")


def run(arguments: argparse.Namespace) -> Dict[str, Any]:
    started = time.time()
    check_outside_repository(arguments.out_dir, "--out-dir")
    bundle_dir, bundle_id, hashes = resolve_bundle(arguments.bundle_dir)
    # The vendored bundle files only when the run uses the vendored folder;
    # a --bundle-dir copy was checked against the same hashes above.
    check_vendored_files(include_bundle=bundle_dir.resolve() == RELEASED_BUNDLE_DIR.resolve())
    header, table = read_table(arguments.input_table)
    mapping = read_map(arguments.map)
    rid_column = header.index("RID")
    rows_by_pid: Dict[str, List[List[str]]] = {}

    for row in table:
        rows_by_pid.setdefault(row[rid_column], []).append(row)

    cases: Dict[str, List[Dict[str, str]]] = {}

    for entry in mapping:
        cases.setdefault(entry["case_id"], []).append(entry)

    groups = case_groups(arguments.cohort)
    results_dir = Path(arguments.out_dir) / RESULTS_SUBDIRECTORY
    results_dir.mkdir(parents=True, exist_ok=True)
    work = arguments.work_dir
    temporary = None

    if work is None:
        temporary = tempfile.TemporaryDirectory(prefix="l2c_work_")
        work = Path(temporary.name)

    check_outside_repository(work, "--work-dir")

    try:
        v = load_vendored(Path(work))
        seed_everything(v)
        device = v.torch.device(arguments.device)
        environment = environment_versions(v)
        models, normalisers = load_bundle(v, bundle_dir, device)
        records: Dict[str, Dict[str, Any]] = {}
        progress(f"{len(models)} models loaded; {len(cases)} cases to run.")
        loop_started = time.time()

        for number, (case_id, mapping_rows) in enumerate(cases.items(), start=1):
            case_started = time.time()
            rows = [row for entry in mapping_rows for row in rows_by_pid.get(entry["pseudo_id"], [])]

            if any(entry["pseudo_id"] not in rows_by_pid for entry in mapping_rows):
                record = {"status": "failed", "failed_step": "read_input",
                          "error": "a pseudo-participant has no input rows",
                          "input_rows": len(rows), "pseudo_participants": len(mapping_rows)}
            else:
                record = run_case(v, header, rows, mapping_rows, models, normalisers, device)

            record = {
                "case_id": case_id,
                "bundle_id": bundle_id,
                "bundle_hashes": hashes,
                "vendored_commit": L2C_COMMIT,
                "environment": environment,
                "n_models": len(models),
                "forecast_months": list(FORECAST_MONTHS),
                "days_per_forecast_month": DAYS_PER_FORECAST_MONTH,
                **record,
            }
            records[case_id] = record
            (results_dir / f"{case_id}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            progress(progress_line(number, len(cases), record["status"], time.time() - case_started,
                                   time.time() - loop_started))
    finally:
        if temporary is not None:
            temporary.cleanup()

    summary = {
        "bundle_id": bundle_id,
        "bundle_hashes": hashes,
        "vendored_commit": L2C_COMMIT,
        "environment": environment,
        "device": arguments.device,
        "n_models": len(models),
        "pseudo_participants": len(mapping),
        "input_rows": len(table),
        "runtime_seconds": round(time.time() - started, 1),
        "cohort": _counts(records, groups, set(records)),
    }

    (Path(arguments.out_dir) / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)

    try:
        summary = run(arguments)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({key: summary[key] for key in summary if key not in ("environment",)}, indent=2))
    return 0 if summary["cohort"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
