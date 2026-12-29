"""The Qiu et al. 2022 MRI-only model: settings, labels and stored results.

The model runs once, offline (``mri_model/run_qiu.py``); one result file per
case is written there. The case builder reads those files into
``tool_data.mri_model`` and the hidden gold, and the ``diagnose_from_mri``
tool only looks the stored result up. Nothing here needs FSL or PyTorch.

``tool_data.mri_model`` holds, when the result can be used::

    {"available": true, "scan": "current_visit", "days_before_index": 45,
     "label_nc_mci_de": "MCI", "score": 1.123}

and ``{"available": false}`` otherwise. Built without Qiu results it is
``{}``, which the tool also reports as unavailable. It never holds a reason,
an image ID, per-fold scores or an absolute date; those go to gold only.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from adni_agent.agent_view import round_number, rounding_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
THRESHOLD_CONFIG_PATH = PROJECT_ROOT / "config" / "mri_thresholds.json"

MODEL_NAME = "Qiu et al. 2022 MRI model"
TOOL_NAME = "diagnose_from_mri"

# --mri-model: off leaves diagnose_from_mri out. The labels are always the
# three classes with the score; every run JSON and trace still records
# mri_labels as the paper's runs did, and the scorer reads it.
MRI_MODEL_SETTINGS = ("on", "off")
DEFAULT_MRI_MODEL = "on"
MRI_LABELS = "nc_mci_de"

POSSIBLE_CLASSIFICATIONS = ["CN", "MCI", "Dementia"]
# score_scale is written from config/mri_thresholds.json (score_scale_text),
# at the score's shown precision (config/agent_rounding.json).

TOOL_DESCRIPTION = (
    "Returns a deep-learning model's classification of cognitive state "
    "from the most recent T1 MRI scan at or within the 12 months before "
    "this visit, with the scan's days_before_index, and the model's "
    "continuous score."
)

# The five cross-validation fold models of the authors' ensemble.
FOLDS = 5


# QC values. A bare "fail" is refused.
QC_PASS = "pass"
QC_FAIL_TISSUE = "fail_tissue"
QC_FAIL_CUT = "fail_cut"
QC_FAIL_OTHER = "fail_other"
QC_VALUES = (QC_PASS, QC_FAIL_TISSUE, QC_FAIL_CUT, QC_FAIL_OTHER)
QC_COLUMNS = ("case_id", "qc")
QC_SHEET_NAME = "qc_review.csv"

FIRST_PASS = "first_pass"


def validate_mri_model_setting(mri_model: str) -> None:
    if mri_model not in MRI_MODEL_SETTINGS:
        raise ValueError(
            f"mri_model must be one of {MRI_MODEL_SETTINGS}, not {mri_model!r}."
        )


# --- labels -----------------------------------------------------------------

def label_nc_mci_de(score: float, t_nc: float, t_de: float) -> str:
    """score < T_NC -> CN; T_NC <= score <= T_DE -> MCI; above T_DE -> Dementia.

    The same comparisons as the authors' gen_score.
    """

    if score < t_nc:
        return "CN"

    if score <= t_de:
        return "MCI"

    return "Dementia"


# --- thresholds -------------------------------------------------------------

def load_threshold_config(path: str | Path = THRESHOLD_CONFIG_PATH) -> dict[str, Any]:
    """Read config/mri_thresholds.json and check its shape."""

    config = json.loads(Path(path).read_text(encoding="utf-8"))

    for key in ("t_nc", "t_de", "source"):
        if key not in config:
            raise ValueError(f"{path} has no {key!r}.")

    if config["source"] not in {"recovered", "code_default"}:
        raise ValueError(f"{path}: unknown threshold source {config['source']!r}.")

    if not config["t_nc"] < config["t_de"]:
        raise ValueError(f"{path}: t_nc must be below t_de.")

    return config


def threshold_record(config: dict[str, Any]) -> dict[str, Any]:
    """The threshold values and source, as stored in results and run JSON."""

    return {
        "t_nc": config["t_nc"],
        "t_de": config["t_de"],
        "source": config["source"],
    }


def run_threshold_record(path: str | Path = THRESHOLD_CONFIG_PATH) -> dict[str, Any] | None:
    """Threshold values for the run JSON, or None if the config is missing."""

    try:
        return threshold_record(load_threshold_config(path))
    except FileNotFoundError:
        return None


# --- score scale ------------------------------------------------------------

def score_decimals() -> int:
    """Decimals diagnose_from_mri's score is shown with (config/agent_rounding.json)."""

    return rounding_config()[TOOL_NAME]["score"]


def _shown(value: float, decimals: int) -> str:
    return f"{round_number(float(value), decimals):.{decimals}f}"


def score_scale_text(thresholds: Mapping[str, Any], decimals: int | None = None) -> str:
    """The cut-offs as the agent reads them, in label_nc_mci_de's rule.

    Below T_NC is CN, T_NC to T_DE (both included) is MCI, above T_DE is
    Dementia; each cut-off at the score's shown precision.
    """

    places = score_decimals() if decimals is None else decimals
    low, high = _shown(thresholds["t_nc"], places), _shown(thresholds["t_de"], places)
    return f"below {low} = CN; {low} to {high} = MCI; above {high} = Dementia"


def shown_score_disagrees(score: float, thresholds: Mapping[str, Any], decimals: int | None = None) -> bool:
    """Whether the score as shown, read against score_scale_text, gives
    another class than the model's label from the raw score.

    True only when the score is shown as a cut-off is shown but lies on the
    other side of the raw cut-off: with T_NC 0.675514008 and T_DE 1.07852252
    at 3 decimals, raw scores from 0.6755 up to T_NC (CN, shown 0.676) and
    from just above T_DE up to 1.0795 (Dementia, shown 1.079), which the text
    puts in MCI. The label shown is always the model's own.
    """

    places = score_decimals() if decimals is None else decimals
    t_nc, t_de = float(thresholds["t_nc"]), float(thresholds["t_de"])
    shown = round_number(float(score), places)
    as_read = label_nc_mci_de(shown, round_number(t_nc, places), round_number(t_de, places))
    return as_read != label_nc_mci_de(float(score), t_nc, t_de)


# --- tool output ------------------------------------------------------------

def mri_model_available(block: dict[str, Any] | None) -> bool:
    return isinstance(block, dict) and block.get("available") is True


def tool_output(
    block: dict[str, Any] | None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What diagnose_from_mri returns for one stored block.

    The model's label (CN, MCI or Dementia), its score and score_scale (the
    cut-offs, from ``thresholds``, by default config/mri_thresholds.json).
    """

    if not mri_model_available(block):
        return {"available": False}

    assert block is not None
    # The stored "scan" label is not shown: the scan can be up to 12 months
    # old, and days_before_index gives its age.
    output: dict[str, Any] = {
        "model": MODEL_NAME,
        "days_before_index": block["days_before_index"],
    }

    output["classification"] = block["label_nc_mci_de"]
    output["possible_classifications"] = list(POSSIBLE_CLASSIFICATIONS)
    output["score"] = block["score"]
    output["score_scale"] = score_scale_text(
        thresholds if thresholds is not None else load_threshold_config(THRESHOLD_CONFIG_PATH)
    )
    return output


# --- case builder: reading run_qiu.py output --------------------------------

def read_qc_review(path: str | Path) -> dict[str, str]:
    """case_id -> QC value from a filled-in qc_review.csv.

    Every row must hold pass, fail_tissue, fail_cut or fail_other; anything
    else stops the build, so a half-reviewed sheet is never used by
    mistake. A bare "fail" (an older QC sheet format) is refused with its own message.
    """

    decisions: dict[str, str] = {}
    unreviewed = 0
    bare_fail = 0

    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in QC_COLUMNS if name not in (reader.fieldnames or [])]

        if missing:
            raise ValueError(f"{path} has no column(s) {', '.join(missing)}.")

        for row in reader:
            case_id = (row.get("case_id") or "").strip()
            decision = (row.get("qc") or "").strip().lower()

            if not case_id:
                continue

            if decision == "fail":
                bare_fail += 1
            elif decision not in QC_VALUES:
                unreviewed += 1
            else:
                decisions[case_id] = decision

    if bare_fail:
        raise ValueError(
            f"{path}: {bare_fail} row(s) say 'fail'; the QC sheet needs "
            "fail_tissue, fail_cut or fail_other."
        )

    if unreviewed:
        raise ValueError(
            f"{path}: {unreviewed} row(s) have no QC value; use one of "
            f"{', '.join(QC_VALUES)}."
        )

    return decisions


# --- the preprocessing rule (config "preprocessing") --------------------------
#
# Two FSL-only variants of the second skull strip (mri_model/preprocess.sh),
# each at a fixed -f and -g 0, with no -f retries. After blind QC of both
# variants on every case, primary_variant is set in the config by hand. Per
# case, the primary variant is used if its QC is pass, otherwise the other
# variant if its QC is pass, otherwise the case is unavailable. A
# preprocessing crash counts as not pass. The config must hold exactly these
# settings; only primary_variant may change.

RULE_VERSION = "v3"
VARIANTS = ("bet_B", "mnimask")
STEP7_F = {"bet_B": "0.45", "mnimask": "0.30"}
STEP7_G = "0.0"
FALLBACK_POLICY = "other_variant"

# Per-case outcomes; the reason is kept in gold only.
DECISION_PRIMARY = "primary"
DECISION_FALLBACK = "fallback"
DECISION_UNAVAILABLE = "unavailable"
REASON_MISSING_IMAGE = "missing_image"
REASON_FAIL_BOTH = "fail_both"
REASON_CRASH_BOTH = "crash_both"
REASON_CRASH_AND_FAIL = "crash_and_fail"
MRI_UNAVAILABLE_REASONS = (
    REASON_MISSING_IMAGE,
    REASON_FAIL_BOTH,
    REASON_CRASH_BOTH,
    REASON_CRASH_AND_FAIL,
)
# run_qiu.py statuses of one variant's result.
STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_MISSING_IMAGE = "missing_image"


def _setting_value(value: str) -> Decimal:
    return Decimal(str(value).strip())


def rule_config(config: dict[str, Any]) -> dict[str, Any]:
    """The config's "preprocessing" block, checked against the fixed rule.

    Its "rule_version" "v3" is the tag every result file records."""

    block = config.get("preprocessing") or {}
    expected = {
        "rule_version": RULE_VERSION,
        "f": dict(STEP7_F),
        "g": STEP7_G,
        "fallback": FALLBACK_POLICY,
    }
    changed = sorted(key for key, value in expected.items() if block.get(key) != value)

    if changed:
        raise ValueError(
            "config/mri_thresholds.json preprocessing differs from the fixed rule in: "
            f"{', '.join(changed)}."
        )

    if sorted(block.get("variants") or {}) != sorted(VARIANTS):
        raise ValueError("config/mri_thresholds.json preprocessing must list bet_B and mnimask.")

    if block.get("primary_variant") not in (None, *VARIANTS):
        raise ValueError("config/mri_thresholds.json preprocessing has an unknown primary_variant.")

    return block


def other_variant(variant: str) -> str:
    return next(other for other in VARIANTS if other != variant)


def case_decision(
    primary: str,
    outcomes: dict[str, tuple[str, str | None]],
) -> tuple[str, str | None, str | None]:
    """The preprocessing rule for one case: (decision, used variant, unavailable reason).

    outcomes: variant -> (run_qiu.py status, QC value or None). Only an ok
    result rated pass counts as pass; a crash counts as not pass.
    """

    def passed(variant: str) -> bool:
        status, qc = outcomes[variant]
        return status == STATUS_OK and qc == QC_PASS

    other = other_variant(primary)

    if passed(primary):
        return DECISION_PRIMARY, primary, None

    if passed(other):
        return DECISION_FALLBACK, other, None

    statuses = [outcomes[variant][0] for variant in VARIANTS]

    if STATUS_MISSING_IMAGE in statuses:
        reason = REASON_MISSING_IMAGE
    elif all(status == STATUS_FAILED for status in statuses):
        reason = REASON_CRASH_BOTH
    elif STATUS_FAILED in statuses:
        reason = REASON_CRASH_AND_FAIL
    else:
        reason = REASON_FAIL_BOTH

    return DECISION_UNAVAILABLE, None, reason


def check_result_thresholds(result: dict[str, Any], config: dict[str, Any]) -> None:
    """Results must have been made with the committed thresholds."""

    stored = result.get("thresholds") or {}

    if (
        stored.get("source") != config["source"]
        or abs(float(stored.get("t_nc", "nan")) - config["t_nc"]) > 1e-9
        or abs(float(stored.get("t_de", "nan")) - config["t_de"]) > 1e-9
    ):
        raise ValueError(
            "A Qiu result file was made with thresholds that differ from "
            "config/mri_thresholds.json; rerun run_qiu.py or restore the config."
        )


def mri_model_block(result: dict[str, Any], days_before_index: int | None) -> dict[str, Any]:
    """tool_data.mri_model for a usable result. No dates, IDs or fold scores."""

    return {
        "available": True,
        "scan": "current_visit",
        "days_before_index": days_before_index,
        "label_nc_mci_de": result["label_nc_mci_de"],
        "score": result["cog_score"],
    }


def index_scan_days_before(mri_features: dict[str, Any]) -> int | None:
    """The MRI view's days_before_index for the selected scan."""

    values = set((mri_features.get("days_before_index") or {}).values())

    if len(values) == 1:
        return next(iter(values))

    if not values:
        return None

    raise ValueError("MRI view has more than one days_before_index value.")


class VariantResults:
    """Both variants' run_qiu.py output folders, checked and decided.

    dirs: variant -> the run_qiu.py --strip-variant output folder of that
    variant (each holds <case>/<variant>_f<f>/result.json and the filled-in
    attempt_0/qc_review.csv). decide() applies the per-case rule to every
    case and stops, with counts only, when anything does not match.
    """

    def __init__(self, dirs: dict[str, Path], config: dict[str, Any]) -> None:
        from mri_model.skull_strip import PREPROCESS_SH, canonical, setting_folder_name

        block = rule_config(config)

        if block.get("primary_variant") is None:
            raise ValueError(
                "config/mri_thresholds.json preprocessing has no primary_variant; set it "
                "after the blind QC, before selecting the results."
            )

        if sorted(dirs) != sorted(VARIANTS):
            raise ValueError("Selecting the MRI results needs the result folders of both bet_B and mnimask.")

        self.config = config
        self.primary = block["primary_variant"]
        self.dirs = {variant: Path(folder) for variant, folder in dirs.items()}
        self.settings = {variant: (canonical(block["f"][variant]), canonical(block["g"]))
                         for variant in VARIANTS}
        self.folders = {variant: setting_folder_name(variant, *self.settings[variant])
                        for variant in VARIANTS}
        self.script_sha256 = _sha256(PREPROCESS_SH)
        self.sheets = {variant: read_qc_review(self.dirs[variant] / "attempt_0" / QC_SHEET_NAME)
                       for variant in VARIANTS}
        self.decisions: dict[str, dict[str, Any]] = {}

    def result(self, variant: str, case_id: str) -> dict[str, Any] | None:
        path = self.dirs[variant] / case_id / self.folders[variant] / "result.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def _setting_problem(self, variant: str, result: dict[str, Any]) -> str | None:
        preprocessing = result.get("preprocessing") or {}
        f, g = self.settings[variant]

        try:
            same_setting = (_setting_value(preprocessing.get("step7_f")) == _setting_value(f)
                            and _setting_value(preprocessing.get("step7_g")) == _setting_value(g))
        except (ArithmeticError, TypeError, ValueError):
            same_setting = False

        if preprocessing.get("rule_version") != RULE_VERSION or preprocessing.get("variant") != variant:
            return "rule or variant"

        if not same_setting:
            return "-f or -g"

        if preprocessing.get("status") == STATUS_MISSING_IMAGE:
            return None

        if preprocessing.get("pipeline_sha256") != self.script_sha256:
            return "preprocess.sh hash"

        return None

    def decide(self, case_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Per case: decision, used variant, reason, QC by variant, the used result."""

        problems: Counter[str] = Counter()
        fsl_records: set[str] = set()

        for case_id in case_ids:
            results = {variant: self.result(variant, case_id) for variant in VARIANTS}

            if all(result is None for result in results.values()):
                outcomes = {variant: (STATUS_MISSING_IMAGE, None) for variant in VARIANTS}
            elif any(result is None for result in results.values()):
                problems["a result for only one variant"] += 1
                continue
            else:
                outcomes = {}

                for variant, result in results.items():
                    problem = self._setting_problem(variant, result)

                    if problem:
                        problems[f"recorded {problem} differs from the config"] += 1

                    status = result["preprocessing"].get("status")

                    if status not in (STATUS_OK, STATUS_FAILED, STATUS_MISSING_IMAGE):
                        problems["an unknown preprocessing status"] += 1

                    if status != STATUS_MISSING_IMAGE:
                        fsl_records.add(json.dumps(result["preprocessing"].get("fsl"), sort_keys=True))

                    qc = self.sheets[variant].get(case_id) if status == STATUS_OK else None

                    if status == STATUS_OK and qc is None:
                        problems["a processed scan with no QC row"] += 1

                    outcomes[variant] = (status, qc)

            decision, used, reason = case_decision(self.primary, outcomes)
            used_result = results[used] if used else None

            if used_result is not None:
                model_run = used_result.get("model_run") or {}

                if used_result.get("cog_score") is None or not used_result.get("label_nc_mci_de"):
                    problems["no model score for the variant used"] += 1
                elif model_run.get("preprocessed_sha256") != used_result["preprocessing"].get("preprocessed_sha256"):
                    problems["the scored volume is not the rated preprocessed volume"] += 1

                try:
                    check_result_thresholds(used_result, self.config)
                except ValueError:
                    problems["thresholds differ from the config"] += 1

            self.decisions[case_id] = {
                "decision": decision,
                "variant": used,
                "reason": reason,
                "qc": {variant: outcomes[variant][1] for variant in VARIANTS},
                "status": {variant: outcomes[variant][0] for variant in VARIANTS},
                "result": used_result,
                "any_result": next((r for r in (results[self.primary], *results.values()) if r), None),
            }

        if len(fsl_records) > 1:
            problems["results made with different FSL installations"] += len(fsl_records)

        self.fsl = json.loads(next(iter(fsl_records))) if len(fsl_records) == 1 else None

        if problems:
            raise ValueError(
                "The MRI results do not match: "
                + "; ".join(f"{count} case(s): {name}" for name, count in sorted(problems.items()))
                + "."
            )

        return self.decisions


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


COLLECTED_MANIFEST = "decisions.json"
COLLECTED_FORMAT = "rule_v3_collected/1"
IMAGE_FIELDS = ("index_image_id", "original_image_id", "match_method", "match_tie_step")


def expected_settings(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    from mri_model.skull_strip import canonical, setting_folder_name

    block = rule_config(config)
    return {
        variant: {
            "step7_f": canonical(block["f"][variant]),
            "step7_g": canonical(block["g"]),
            "folder": setting_folder_name(variant, block["f"][variant], block["g"]),
        }
        for variant in VARIANTS
    }


def make_collected_manifest(results: "VariantResults", decisions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """decisions.json of a collected folder (mri_model/select_mri_results.py): the
    rule, settings and per-case decisions, and each used result's hash."""

    cases = {}

    for case_id, decided in sorted(decisions.items()):
        used, first = decided["variant"], decided["any_result"]
        source = results.dirs[used] / case_id / results.folders[used] / "result.json" if used else None
        cases[case_id] = {
            "decision": decided["decision"],
            "variant": used,
            "reason": decided["reason"],
            "qc": dict(decided["qc"]),
            "status": dict(decided["status"]),
            "image": {key: first.get(key) for key in IMAGE_FIELDS} if first is not None else None,
            "result_sha256": _sha256(source) if source is not None else None,
        }

    return {
        "format": COLLECTED_FORMAT,
        "rule_version": RULE_VERSION,
        "primary_variant": results.primary,
        "settings": expected_settings(results.config),
        "pipeline_v3_sha256": results.script_sha256,
        "thresholds": threshold_record(results.config),
        "fsl": results.fsl,
        "cases": cases,
    }


class CollectedResults:
    """A selected MRI results folder (mri_model/select_mri_results.py), checked again.

    The folder holds decisions.json and, for each case with a usable result,
    <case_id>/result.json from the variant used. decide() returns the same
    per-case shape as VariantResults.decide(), so the case builder reads only
    this folder. Anything that no longer matches the config, the pipeline
    script or the recorded hashes stops it, with counts only.
    """

    def __init__(self, folder: Path, config: dict[str, Any]) -> None:
        from mri_model.skull_strip import PREPROCESS_SH

        block = rule_config(config)

        if block.get("primary_variant") is None:
            raise ValueError(
                "config/mri_thresholds.json preprocessing has no primary_variant; set it "
                "after the blind QC, before selecting the results."
            )

        self.folder = Path(folder)
        path = self.folder / COLLECTED_MANIFEST

        if not path.is_file():
            raise ValueError(
                f"--mri-results has no {COLLECTED_MANIFEST}; make the folder with "
                "python -m mri_model.select_mri_results."
            )

        manifest = json.loads(path.read_text(encoding="utf-8"))

        if manifest.get("format") != COLLECTED_FORMAT or manifest.get("rule_version") != RULE_VERSION:
            raise ValueError(f"{COLLECTED_MANIFEST} is not a selected MRI results folder ({COLLECTED_FORMAT}).")

        if manifest.get("primary_variant") != block["primary_variant"]:
            raise ValueError(
                f"The config's primary_variant ({block['primary_variant']}) differs from the one the "
                f"folder was collected with ({manifest.get('primary_variant')}); rerun mri_model.select_mri_results."
            )

        changed = [name for name, same in (
            ("-f/-g settings", manifest.get("settings") == expected_settings(config)),
            ("preprocess.sh hash", manifest.get("pipeline_v3_sha256") == _sha256(PREPROCESS_SH)),
            ("thresholds", manifest.get("thresholds") == threshold_record(config)),
        ) if not same]

        if changed:
            raise ValueError(
                "The collected folder was made under another "
                + ", ".join(changed) + " than now; rerun mri_model.select_mri_results."
            )

        self.config = config
        self.primary = block["primary_variant"]
        self.manifest = manifest
        self.decisions: dict[str, dict[str, Any]] = {}

    def decide(self, case_ids: list[str]) -> dict[str, dict[str, Any]]:
        problems: Counter[str] = Counter()
        cases = self.manifest.get("cases") or {}
        available = {case_id for case_id, entry in cases.items() if entry.get("variant")}
        on_disk = {path.name for path in self.folder.iterdir() if path.is_dir()}

        if on_disk != available:
            problems["case folder(s) that do not match decisions.json"] += len(on_disk ^ available)

        for case_id in case_ids:
            entry = cases.get(case_id)

            if entry is None:
                # Not processed under either variant: as in VariantResults.
                self.decisions[case_id] = {
                    "decision": DECISION_UNAVAILABLE, "variant": None, "reason": REASON_MISSING_IMAGE,
                    "qc": {variant: None for variant in VARIANTS},
                    "status": {variant: STATUS_MISSING_IMAGE for variant in VARIANTS},
                    "result": None, "any_result": None,
                }
                continue

            status = entry.get("status") or {}
            qc = entry.get("qc") or {}

            try:
                expected = case_decision(self.primary, {v: (status.get(v), qc.get(v)) for v in VARIANTS})
            except (KeyError, TypeError, ValueError):
                expected = None

            if expected != (entry.get("decision"), entry.get("variant"), entry.get("reason")):
                problems["a decision in decisions.json that does not follow the rule"] += 1

            used, result = entry.get("variant"), None

            if used:
                path = self.folder / case_id / "result.json"

                if not path.is_file():
                    problems["a used result.json that is missing"] += 1
                elif _sha256(path) != entry.get("result_sha256"):
                    problems["a result.json changed after collecting"] += 1
                else:
                    result = json.loads(path.read_text(encoding="utf-8"))
                    preprocessing = result.get("preprocessing") or {}
                    model_run = result.get("model_run") or {}

                    if preprocessing.get("rule_version") != RULE_VERSION or preprocessing.get("variant") != used:
                        problems["a result.json of another rule or variant"] += 1

                    if preprocessing.get("fsl") != self.manifest.get("fsl"):
                        problems["results made with different FSL installations"] += 1

                    if result.get("cog_score") is None or not result.get("label_nc_mci_de"):
                        problems["no model score for the variant used"] += 1
                    elif model_run.get("preprocessed_sha256") != preprocessing.get("preprocessed_sha256"):
                        problems["the scored volume is not the rated preprocessed volume"] += 1

                    try:
                        check_result_thresholds(result, self.config)
                    except ValueError:
                        problems["thresholds differ from the config"] += 1

            self.decisions[case_id] = {
                "decision": entry.get("decision"),
                "variant": used,
                "reason": entry.get("reason"),
                "qc": {variant: qc.get(variant) for variant in VARIANTS},
                "status": {variant: status.get(variant) for variant in VARIANTS},
                "result": result,
                "any_result": entry.get("image"),
            }

        if problems:
            raise ValueError(
                "The selected MRI results folder does not match: "
                + "; ".join(f"{count} case(s): {name}" for name, count in sorted(problems.items()))
                + "."
            )

        return self.decisions


def attach_mri_model(case: Any, gold: Any, decided: dict[str, Any], primary: str) -> tuple[str, str | None]:
    """Fill case.tool_data.mri_model and gold, from VariantResults.decide().

    The tool output holds no variant, QC or reason. Returns (decision, reason): primary, fallback, or unavailable.
    """

    result = decided["result"]
    first = decided["any_result"]
    case_image_id = case.tool_data.mri_features.get("image_uid")

    for stored in (result, first):
        if stored is not None and case_image_id is not None and str(stored["index_image_id"]) != str(case_image_id):
            raise ValueError(
                "A Qiu result's index image ID differs from the scan the case uses; "
                "remake the download list and rerun run_qiu.py."
            )

    gold.mri_rule = RULE_VERSION
    gold.mri_model_primary_variant = primary
    gold.mri_model_qc_by_variant = dict(decided["qc"])
    gold.mri_model_unavailable_reason = decided["reason"]
    gold.mri_model_index_image_id = first["index_image_id"] if first is not None else case_image_id

    if first is not None:
        gold.mri_model_original_image_id = first.get("original_image_id")
        gold.mri_model_match_method = first.get("match_method")
        gold.mri_model_match_tie_step = first.get("match_tie_step")

    if result is None:
        gold.mri_model_available = False
        case.tool_data.mri_model = {"available": False}
        return DECISION_UNAVAILABLE, decided["reason"]

    preprocessing = result["preprocessing"]
    gold.mri_model_available = True
    gold.mri_model_variant_used = decided["decision"]
    gold.mri_model_variant = decided["variant"]
    gold.mri_model_preprocessing_setting = preprocessing.get("setting")
    gold.mri_model_step7_f = preprocessing.get("step7_f")
    gold.mri_model_step7_g = preprocessing.get("step7_g")
    gold.mri_model_score = result.get("cog_score")
    gold.mri_model_score_per_fold = result.get("cog_score_per_fold")
    gold.mri_model_label_nc_mci_de = result.get("label_nc_mci_de")
    case.tool_data.mri_model = mri_model_block(result, index_scan_days_before(case.tool_data.mri_features))
    return decided["decision"], None
