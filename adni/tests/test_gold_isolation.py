"""Gold and hidden case fields never reach the agent (canary test), and the
exposure does not depend on the gold folder."""

import json
import re
from copy import deepcopy

import pytest

from case_fixtures import case_payload, gold_payload, report_arguments, write_case_and_gold
from scripts import leakage_audit, run_local_episode
from scripts.leakage_audit import AuditSettings, check_gold_independence
from adni_agent.exposure import build_exposure
from adni_agent.llm_backend import ModelResponse, ToolCall
from adni_agent.masking import MaskSettings
from adni_agent.schemas import AgentCase
from adni_agent.tools.extraction import TRACE_ONLY_FIELDS


CANARY = re.compile(r"CANARY_[A-Z0-9_]+")


def canary(name: str) -> str:
    return "CANARY_" + re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()


def canary_gold(payload: dict) -> dict:
    """Every gold field, nested ones too, replaced by its own canary."""

    def replace(value, path):
        if isinstance(value, dict):
            return {key: replace(item, f"{path}_{key}") for key, item in value.items()}
        return canary(path)

    return {"case_id": payload["case_id"], **{
        key: replace(value, key) for key, value in payload.items() if key != "case_id"
    }}


def canary_case(payload: dict) -> dict:
    """Hidden case fields replaced by canaries, and gold-only names added.

    Hidden: demographics, genetics, every trace-only field at any depth, and
    the visit code of every prior-visit record. Gold-only cohort columns are
    also put at the top of the case file, where loading must drop them.
    """

    payload = deepcopy(payload)
    tool_data = payload["tool_data"]

    def fill(value, path):
        if isinstance(value, dict):
            return {key: fill(item, f"{path}_{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [fill(item, f"{path}_{n}") for n, item in enumerate(value)]
        return canary(path)

    for section in ("demographics", "genetics"):
        tool_data[section] = fill(tool_data[section], section)

    def walk(value, path):
        if isinstance(value, dict):
            for key in list(value):
                if key in TRACE_ONLY_FIELDS:
                    value[key] = fill(value[key], f"{path}_{key}")
                else:
                    walk(value[key], f"{path}_{key}")
        elif isinstance(value, list):
            for n, item in enumerate(value):
                walk(item, f"{path}_{n}")

    walk(tool_data, "tool_data")

    for group, records in tool_data["longitudinal_data"].items():
        for n, record in enumerate(records):
            record["visit"] = canary(f"prior_{group}_{n}_visit")

    for column in ("INDEX_DIAGNOSIS", "PREV_DIAGNOSIS", "CHANGED_SINCE_PREV", "DX_AT_24M",
                   "DX_AT_36M", "CONVERTED_24M", "HAS_MRI_OUTLIER", "SELECTED_FOR",
                   "INDEX_MRI_DATE", "education_provenance"):
        payload[column] = canary(column)

    return payload


# The diagnose_from_mri result as the case builder stores it, plus fields
# that must never be stored there (a reason, an image ID, fold scores, a
# date) in case a later change puts them in: the tool shows only its own.
MRI_MODEL_BLOCK = {
    "available": True,
    "scan": "current_visit",
    "days_before_index": 45,
    "label_nc_mci_de": "MCI",
    "label_nc_vs_mcide": "MCI or Dementia",
    "score": 0.912,
    "unavailable_reason": canary("tool_data_mri_model_unavailable_reason"),
    "image_id": canary("tool_data_mri_model_image_id"),
    "cog_score_per_fold": [canary(f"tool_data_mri_model_fold_{k}") for k in range(5)],
    "scan_date": canary("tool_data_mri_model_scan_date"),
}

# The MRI model's gold fields, which the canary gold replaces by canaries.
MRI_MODEL_GOLD = {
    "mri_model_available": True,
    "mri_model_unavailable_reason": "failed_qc_after_retries:fail_tissue",
    "mri_model_label_nc_mci_de": "MCI",
    "mri_model_label_nc_vs_mcide": "MCI or Dementia",
    "mri_model_score": 0.912,
    "mri_model_score_per_fold": [0.9, 0.91, 0.912, 0.92, 0.93],
    "mri_model_index_image_id": 7654321,
    "mri_model_original_image_id": 7654322,
    "mri_model_match_method": "series_chain",
    "mri_model_match_tie_step": "not_repeat",
    "mri_model_preprocessing_setting": "tissue_1",
    "mri_model_step7_f": "0.55",
    "mri_model_step7_g": "0.0",
    "mri_model_attempts": [
        {"stage": "first_pass", "step7_f": "0.45", "step7_g": "0.0", "qc": "fail_tissue"},
        {"stage": "tissue_1", "step7_f": "0.55", "step7_g": "0.0", "qc": "pass"},
    ],
    # MRI-model fields from the selected results (build_adni_cases.py --mri-results).
    "mri_rule": "v3",
    "mri_model_variant_used": "fallback",
    "mri_model_variant": "mnimask",
    "mri_model_primary_variant": "bet_B",
    "mri_model_qc_by_variant": {"bet_B": "fail_cut", "mnimask": "pass"},
}


def _progression_results(extra: bool) -> dict:
    states = ("CN", "MCI", "Dementia")
    results = {}

    for history in ("current_only",):
        results[history] = {}

        for variant in ("full", "no_mmse_cdr"):
            results[history][variant] = {}

            for state in states:
                forecast = {}

                for month in (24, 36):
                    p = {s: (0.62 if s == state else 0.19) for s in states}
                    forecast[f"month_{month}"] = {"probabilities": p, "most_likely": state}

                    if extra:
                        forecast[f"month_{month}"].update(
                            mmse=canary(f"tool_data_progression_{history}_{variant}_{state}_{month}_mmse"),
                            ventricles_icv=canary(f"tool_data_progression_{history}_{variant}_{state}_{month}_vent"),
                        )

                if extra:
                    forecast["month_48"] = canary(f"tool_data_progression_{history}_{variant}_{state}_month_48")

                results[history][variant][state] = forecast

    return results


# The predict_progression block as the case builder stores it, plus fields
# that must never be stored there (MMSE/ventricle forecasts, a later month, a
# reason, the bundle, row counts, a date): the tool shows only its own.
PROGRESSION_BLOCK = {
    "available": True,
    "results": _progression_results(extra=True),
    "unavailable_reason": canary("tool_data_progression_unavailable_reason"),
    "bundle_id": canary("tool_data_progression_bundle_id"),
    "bundle_hashes": {"weights": canary("tool_data_progression_bundle_hash")},
    "input_rows": canary("tool_data_progression_input_rows"),
    "index_date": canary("tool_data_progression_index_date"),
}

# The L2C-FNN gold fields, which the canary gold replaces by canaries.
PROGRESSION_GOLD = {
    "progression_model_available": True,
    "progression_model_unavailable_reason": "failed:step5_normalise",
    "progression_model_results": {
        history: {
            variant: {
                state: {
                    month: {**entry, "mmse": 27.1, "ventricles_icv": 0.0321}
                    for month, entry in forecast.items()
                }
                for state, forecast in states.items()
            }
            for variant, states in variants.items()
        }
        for history, variants in _progression_results(extra=False).items()
    },
    "progression_model_bundle_id": "released_6f9fed8",
    "progression_model_bundle_hashes": {"L2C_FNN_weights.pt": "4d1d", "L2C_FNN_ADNI_param.joblib": "401c"},
    "progression_model_vendored_commit": "6f9fed852a552f0634a118f74d3daef5b6afb021",
}


@pytest.fixture
def canary_files(tmp_path):
    payload = case_payload()
    payload["tool_data"]["mri_model"] = deepcopy(MRI_MODEL_BLOCK)
    payload["tool_data"]["progression_model"] = deepcopy(PROGRESSION_BLOCK)
    case = canary_case(payload)
    gold = canary_gold({**gold_payload(), **MRI_MODEL_GOLD, **PROGRESSION_GOLD})
    cases_dir, gold_dir = write_case_and_gold(tmp_path, [case], [gold])
    return cases_dir / "adni_9001.json", gold_dir / "adni_9001.json", case, gold


def test_canaries_are_everywhere_they_should_be(canary_files):
    _, gold_path, case, gold = canary_files
    case_text = json.dumps(case)

    assert len(set(CANARY.findall(case_text))) > 20
    from adni_agent.leakage_checks import iter_leaves

    gold_values = [value for path, kind, value in iter_leaves(gold) if kind == "value" and path != "case_id"]
    assert gold_values and all(CANARY.fullmatch(str(value)) for value in gold_values)
    assert set(MRI_MODEL_GOLD) <= set(gold)
    assert all(
        CANARY.fullmatch(str(value))
        for name in MRI_MODEL_GOLD
        for value in (gold[name].values() if isinstance(gold[name], dict) else [gold[name]])
    )
    assert set(PROGRESSION_GOLD) <= set(gold)
    gold_text = json.dumps({name: gold[name] for name in PROGRESSION_GOLD})
    assert "CANARY_PROGRESSION_MODEL_RESULTS_CURRENT_ONLY_NO_MMSE_CDR_CN_MONTH_24_MMSE" in gold_text
    assert "CANARY_PROGRESSION_MODEL_BUNDLE_HASHES_L2C_FNN_WEIGHTS_PT" in gold_text
    assert "CANARY_PROGRESSION_MODEL_UNAVAILABLE_REASON" in gold_text
    assert "CANARY_TOOL_DATA_MRI_MODEL_IMAGE_ID" in case_text
    assert "CANARY_TOOL_DATA_PROGRESSION_BUNDLE_ID" in case_text
    assert "CANARY_TOOL_DATA_PROGRESSION_CURRENT_ONLY_FULL_MCI_24_MMSE" in case_text


def test_no_canary_in_the_exposure(canary_files):
    case_path, *_ = canary_files
    case = AgentCase.model_validate_json(case_path.read_text())

    for physician in ("physician",):
        for patient in ("patient",):
            for mask in (MaskSettings(), MaskSettings("no_criteria")):
                for mri_model in ("on", "off"):
                    for progression in ("on", "off"):
                        exposure = build_exposure(
                            case, physician, patient, mask=mask, mri_model=mri_model,
                            progression_model=progression,
                        )
                        assert CANARY.findall(json.dumps(exposure)) == []


def test_the_progression_result_is_in_the_exposure_without_hidden_fields(canary_files):
    case_path, *_ = canary_files
    case = AgentCase.model_validate_json(case_path.read_text())

    tools = build_exposure(case)["case"]["tools"]

    for state in ("CN", "MCI", "Dementia"):
        data = tools[f"predict_progression:{state}"]["data"]
        assert data["current_state"] == state and data["month_24"]["most_likely"] == state
        assert set(data) == {"model", "current_state", "month_24", "month_36"}
        assert set(data["month_36"]) == {"probabilities", "most_likely"}


def test_the_mri_model_result_is_in_the_exposure_without_hidden_fields(canary_files):
    case_path, *_ = canary_files
    case = AgentCase.model_validate_json(case_path.read_text())
    on = build_exposure(case)["case"]["tools"]["diagnose_from_mri"]["data"]

    assert on["classification"] == "MCI" and on["score"] == 0.912
    assert set(on) == {"model", "days_before_index", "classification", "possible_classifications", "score",
                       "score_scale"}


class FakeServerBackend:
    """What the runner reads from an OpenAI-compatible backend besides the calls."""

    thinking_fields: dict = {}
    max_tokens = 512

    def server_models(self):
        return [{"id": "test/model", "max_model_len": 32768}]


class ScriptedPhysician(FakeServerBackend):
    """Calls every tool, asks the patient once, then submits a report."""

    def __init__(self):
        self.sent: list = []
        self.responses = [
            ModelResponse(tool_calls=[ToolCall(name)])
            for name in (
                "check_data_availability",
                "get_cognitive_assessments",
                "get_clinical_history",
                "get_mri_features",
                "diagnose_from_mri",
                "get_biomarkers",
                "get_prior_visits",
            )
        ] + [
            ModelResponse(tool_calls=[ToolCall("predict_progression", {"current_state": "MCI"})]),
        ] + [
            ModelResponse(tool_calls=[ToolCall("ask_patient", {"question": "How old are you?"})]),
            ModelResponse(tool_calls=[ToolCall("submit_report", report_arguments())]),
        ]

    def generate_with_tools(self, model, messages, tools):
        self.sent.append(deepcopy({"messages": messages, "tools": tools}))
        return self.responses.pop(0)


class RecordingPatient(FakeServerBackend):
    last_done_reason = "stop"

    def __init__(self):
        self.sent: list = []

    def generate(self, model, messages):
        self.sent.append(deepcopy(messages))
        return "I am 74 years old."


def agent_visible(run: dict) -> dict:
    """The run JSON without trace_detail, which only the trace holds."""

    run = deepcopy(run)

    for event in run["trace"]:
        if isinstance(event["content"], dict):
            event["content"].pop("trace_detail", None)

    return run


@pytest.mark.parametrize(
    "mask_flags",
    [
        [],
        ["--mask", "no_criteria"],
    ],
)
def test_no_canary_reaches_either_model_or_the_visible_run(canary_files, tmp_path, monkeypatch, mask_flags,
                                                         committed_code_and_run_settings):
    case_path, *_ = canary_files
    physician, patient = ScriptedPhysician(), RecordingPatient()
    committed_code_and_run_settings.write_text(json.dumps({
        "setup": "test-setup", "backend": "openai", "base_url": "http://127.0.0.1:1/v1", "model": "test/model"}),
        encoding="utf-8")
    monkeypatch.setattr(run_local_episode, "create_openai_backends", lambda settings, sampling, **_: (patient, physician))
    out = tmp_path / "runs"

    assert run_local_episode.main(["--case-path", str(case_path), "--trace-output-dir", str(out), *mask_flags]) == 0

    run = json.loads(next(out.glob("*.json")).read_text())
    assert run["status"] == "success"
    assert len(physician.sent) == 10 and len(patient.sent) == 1
    assert CANARY.findall(json.dumps(physician.sent)) == []
    assert CANARY.findall(json.dumps(patient.sent)) == []
    assert CANARY.findall(json.dumps(agent_visible(run))) == []
    # The MRI-model call's trace detail is the label setting only.
    mri_event = next(e for e in run["trace"] if e["action"] == "diagnose_from_mri")
    assert set(mri_event["content"]["trace_detail"]) == {"mri_labels"}
    # The progression call's trace holds its output and nothing more.
    progression_event = next(e for e in run["trace"] if e["action"] == "predict_progression")
    assert progression_event["content"]["status"] == "success"
    assert "trace_detail" not in progression_event["content"]

    # Control: the hidden canaries do reach the trace detail, so the check
    # above would catch them if they reached the agent.
    assert CANARY.findall(json.dumps(run)) != []


# Gold-folder independence


def test_exposure_is_identical_with_and_without_gold(tmp_path):
    cases_dir, gold_dir = write_case_and_gold(
        tmp_path,
        [case_payload("9001"), case_payload("9002")],
        [gold_payload("9001"), gold_payload("9002", "CN")],
    )
    result = check_gold_independence(cases_dir, gold_dir)

    assert result["cases"] == 2
    assert result["identical"] == 2
    assert result["different"] == 0
    assert result["gold_files_opened_while_building"] == 0


def test_masked_exposure_is_also_independent_of_gold(tmp_path):
    cases_dir, gold_dir = write_case_and_gold(tmp_path, [case_payload()], [gold_payload()])
    settings = AuditSettings(mask=MaskSettings("no_criteria"))

    assert check_gold_independence(cases_dir, gold_dir, settings)["identical"] == 1


def test_a_gold_read_during_building_is_caught(tmp_path, monkeypatch):
    cases_dir, gold_dir = write_case_and_gold(tmp_path, [case_payload()], [gold_payload()])
    real = AuditSettings.exposure

    def peeking(self, case):
        (gold_dir / f"{case.case_id}.json").read_text()
        return real(self, case)

    monkeypatch.setattr(AuditSettings, "exposure", peeking)
    result = check_gold_independence(cases_dir, gold_dir)

    assert result["gold_files_opened_while_building"] == 2


def test_gold_dependent_exposure_hashes_differ(tmp_path, monkeypatch):
    cases_dir, gold_dir = write_case_and_gold(tmp_path, [case_payload()], [gold_payload()])
    real = AuditSettings.exposure
    calls = []

    def changing(self, case):
        exposure = real(self, case)
        calls.append(1)
        exposure["case"]["extra"] = len(calls)
        return exposure

    monkeypatch.setattr(AuditSettings, "exposure", changing)

    assert check_gold_independence(cases_dir, gold_dir)["different"] == 1


def test_cli_independence_check_writes_counts_only(tmp_path):
    cases_dir, gold_dir = write_case_and_gold(tmp_path, [case_payload()], [gold_payload()])
    out = tmp_path / "audit"

    assert leakage_audit.main([
        "--cases-dir", str(cases_dir), "--gold-dir", str(gold_dir),
        "--out-dir", str(out), "--check-gold-independence",
    ]) == 0

    text = (out / "gold_independence_mask_none.json").read_text() + (out / "gold_independence_mask_none.md").read_text()
    assert json.loads((out / "gold_independence_mask_none.json").read_text())["identical"] == 1
    assert "adni_9001" not in text
    assert not list(out.glob("leakage_audit*"))


def test_the_canary_gold_holds_every_mri_gold_field():
    from adni_agent.schemas import MRI_GOLD_FIELDS

    assert set(MRI_GOLD_FIELDS) <= set(MRI_MODEL_GOLD)
