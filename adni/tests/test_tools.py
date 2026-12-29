import json
from pathlib import Path

import pytest
from case_fixtures import report_arguments
from adni_agent.session import load_case
from adni_agent.schemas import ClinicalReport
from adni_agent.session import CaseSession, SessionTerminatedError
from adni_agent.tools.definitions import ASK_PATIENT_DEFINITION, TOOL_DEFINITIONS
from adni_agent.tools.registry import ToolRegistry, UnknownToolError


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASE_PATH = (
    PROJECT_ROOT
    / "sample_data"
    / "cases"
    / "sample_001.json"
)

# The registry's tools without the two specialist models.
TOOL_NAMES_MRI_MODEL_OFF = [
    "check_data_availability",
    "get_biomarkers",
    "get_clinical_history",
    "get_cognitive_assessments",
    "get_mri_features",
    "get_prior_visits",
    "submit_report",
]

# The default, --mri-model on.
EXPECTED_TOOL_NAMES = sorted(
    [*TOOL_NAMES_MRI_MODEL_OFF, "diagnose_from_mri", "predict_progression"]
)

NO_ARGUMENT_TOOLS = [
    name
    for name in EXPECTED_TOOL_NAMES
    if name not in {"submit_report", "predict_progression"}
]

TRACE_ONLY_FIELDS = (
    "provenance",
    "source_values",
    "measurement_metadata",
    "image_uid",
    "freesurfer_version",
    "batch",
    "batch_meaning",
    "assay_provenance",
    "excluded_measurements",
    "index_row_offsets",
)


def make_registry() -> tuple[CaseSession, ToolRegistry]:
    """Create a fresh session and registry for each test."""

    session = CaseSession.from_file(CASE_PATH)
    registry = ToolRegistry(session)

    return session, registry


def adapter_shaped_session() -> CaseSession:
    """Build a session whose stored blocks look like the adapter's output."""

    case = load_case(CASE_PATH)
    source = {"source_table": "T.csv", "source_date": "2020-01-01"}
    case.tool_data.cognitive_assessments = {
        "visit": "current_visit",
        "index_date": "2020-01-01",
        "mmse": 27,
        "cdr_global": 0.5,
        "days_before_index": {"mmse": 0, "cdr_global": 40},
        "index_row_offsets": {"mmse": -3, "cdr": 40},
        "provenance": {"mmse": source},
    }
    case.tool_data.mri_features = {
        "visit": "current_visit",
        "index_date": "2020-01-01",
        "morphometry_date": "2019-12-20",
        "hippocampal_volume_mm3": 6100,
        "image_uid": 777,
        "freesurfer_version": "7.4.1",
        "qc": {
            "overall_qc_raw": "Partial",
            "temporal_qc_raw": "Fail",
            "qc_finalized": True,
        },
        "source_values": {"ST29SV": "3000"},
        "measurement_metadata": {"x": {"units": "mm3"}},
        "excluded_measurements": [
            {"field": "a"},
            {"field": "b"},
        ],
        "days_before_index": {"hippocampal_volume_mm3": 12},
        "provenance": {"hippocampal_volume_mm3": source},
    }
    case.tool_data.biomarkers = {
        "csf": {
            "visit": "current_visit",
            "abeta42": 800,
            "batch": "BATCH_SENTINEL",
            "batch_meaning": "MEANING_SENTINEL",
            "days_before_index": {"abeta42": 30},
            "provenance": {"abeta42": source},
        },
        "amyloid_pet": {
            "visit": "current_visit",
            "tracer": "FBP",
            "centiloid": -1,
            "qc": {"raw_value": 1, "meaning": "Pass"},
            "days_before_index": {"centiloid": 5},
            "provenance": {"centiloid": source},
        },
        "tau_pet": None,
    }
    case.tool_data.clinical_history = {
        "visit": "current_visit",
        "health_problems": [
            {
                "description": "Hypertension",
                "body_system": "Cardiovascular",
                "onset_year": 2010,
                "current_when_recorded": "yes",
                "recorded_months_before_index": 12,
            }
        ],
        "medication_records": [
            {"name": "Aspirin", "provenance": {"name": source}}
        ],
    }
    case.tool_data.demographics = {"education_years": 16}
    case.tool_data.genetics = {"apoe_genotype": "APOE_SENTINEL"}
    case.tool_data.data_availability.update(
        {
            "csf_biomarkers": True,
            "amyloid_pet": True,
            "tau_pet": False,
        }
    )
    return CaseSession(_case=case)


def test_registry_contains_expected_tools() -> None:
    _, registry = make_registry()

    assert registry.names == EXPECTED_TOOL_NAMES


def test_check_data_availability_returns_yes_or_no_only() -> None:
    session, registry = make_registry()

    result = registry.execute("check_data_availability")

    assert result["status"] == "success"
    assert result["data"]["mri_features"] == "yes"
    assert result["data"]["tau_pet"] == "no"
    assert result["data"]["prior_visits"] == "no"
    assert "longitudinal_data" not in result["data"]
    assert "available_visits" not in result["data"]
    assert set(result["data"].values()) == {"yes", "no"}
    assert session.called_tools == ["check_data_availability"]


@pytest.mark.parametrize("tool_name", NO_ARGUMENT_TOOLS)
def test_visit_argument_is_gone(tool_name: str) -> None:
    _, registry = make_registry()

    with pytest.raises(TypeError):
        registry.execute(tool_name, {"visit": "baseline"})


def test_get_cognitive_assessments() -> None:
    session, registry = make_registry()

    result = registry.execute("get_cognitive_assessments")

    assert result["status"] == "success"
    assert result["data"]["mmse"]["value"] == 25
    assert result["data"]["moca"]["value"] == 21
    assert result["data"]["visit"] == "current_visit"
    assert "mri_features" not in result["data"]
    assert session.called_tools == ["get_cognitive_assessments"]


def test_days_before_index_is_per_measurement_and_hides_real_offset() -> None:
    registry = ToolRegistry(adapter_shaped_session())

    data = registry.execute("get_cognitive_assessments")["data"]

    assert data["mmse"] == {"value": 27, "days_before_index": 0}
    assert data["cdr_global"] == {"value": 0.5, "days_before_index": 40}
    assert "index_row_offsets" not in json.dumps(data)


def test_results_do_not_share_state_with_the_case() -> None:
    session = adapter_shaped_session()
    registry = ToolRegistry(session)

    first = registry.execute("get_clinical_history")
    first["data"]["health_problems"][0]["current_when_recorded"] = "changed"
    first["data"]["medication_records"].clear()
    second = registry.execute("get_clinical_history")

    assert second["data"]["health_problems"][0]["current_when_recorded"] == "yes"
    assert second["data"]["medication_records"]


def test_get_clinical_history() -> None:
    session, registry = make_registry()

    result = registry.execute("get_clinical_history")

    assert result["status"] == "success"
    assert result["data"] == {
        "family_history_of_dementia": None,
        "current_medications": [],
        "relevant_conditions": ["Hypertension"],
    }
    assert session.called_tools == ["get_clinical_history"]


def test_get_mri_features_trims_and_keeps_the_qc_summary_in_the_trace() -> None:
    session = adapter_shaped_session()
    registry = ToolRegistry(session)

    data = registry.execute("get_mri_features")["data"]
    detail = session.pop_trace_detail()

    assert data["hippocampal_volume_mm3"] == {
        "value": 6100,
        "days_before_index": 12,
    }
    # The QC line is for the trace only; the QC fields stay too.
    assert "qc_summary" not in data and "qc" not in data
    assert detail["qc_summary"] == (
        "overall QC: Partial; temporal: Fail; "
        "2 measurements withheld after failed QC."
    )
    assert "\n" not in detail["qc_summary"]
    assert detail["qc"]["overall_qc_raw"] == "Partial"
    assert len(detail["excluded_measurements"]) == 2


def test_get_biomarkers_groups_all_types() -> None:
    session = adapter_shaped_session()
    registry = ToolRegistry(session)

    result = registry.execute("get_biomarkers")
    detail = session.pop_trace_detail()
    data = result["data"]

    assert result["status"] == "success"
    assert set(data) == {"csf", "amyloid_pet", "tau_pet"}
    assert data["csf"]["abeta42"] == {
        "value": 800,
        "days_before_index": 30,
    }
    # The tracer and SUVR stay in the case file and the trace only.
    assert "tracer" not in data["amyloid_pet"] and "summary_suvr" not in data["amyloid_pet"]
    assert detail["amyloid_pet"]["tracer"] == "FBP"
    # -1 is a valid Centiloid and must survive.
    assert data["amyloid_pet"]["centiloid"]["value"] == -1
    # Failed PET scans are never selected, so no QC line is shown; the raw
    # flag stays in the trace.
    assert "qc_summary" not in data["amyloid_pet"]
    assert detail["amyloid_pet"]["qc"]["raw_value"] == 1
    assert data["tau_pet"] == "no result at or within the 12 months before this visit"
    assert "qc_summary" not in data["csf"]


def test_get_biomarkers_on_sample_and_with_nothing_available() -> None:
    _, registry = make_registry()
    data = registry.execute("get_biomarkers")["data"]

    assert data["csf"]["abeta42_pg_ml"]["value"] == 820.0
    assert data["tau_pet"] == "no result at or within the 12 months before this visit"

    case = load_case(CASE_PATH)
    case.tool_data.biomarkers = {}
    result = ToolRegistry(CaseSession(_case=case)).execute("get_biomarkers")

    assert result["status"] == "unavailable"
    assert set(result["data"].values()) == {"no result at or within the 12 months before this visit"}


@pytest.mark.parametrize(
    "tool_name",
    [
        "get_cognitive_assessments",
        "get_clinical_history",
        "get_mri_features",
        "get_biomarkers",
        "get_prior_visits",
    ],
)
def test_trace_only_fields_never_reach_the_model_but_reach_the_trace(
    tool_name: str,
) -> None:
    session = adapter_shaped_session()
    session._case.tool_data.data_availability["longitudinal_data"] = True
    session._case.tool_data.longitudinal_data = {
        "cognitive": [
            {
                "months_before_index": 12,
                "days_before_index": 365,
                "mmse": 28,
                "provenance": {"mmse": {"source_table": "T.csv"}},
            }
        ]
    }
    registry = ToolRegistry(session)

    result = registry.execute(tool_name)
    serialized = json.dumps(result)

    for field in TRACE_ONLY_FIELDS:
        assert f'"{field}"' not in serialized

    assert "SENTINEL" not in serialized
    assert "provenance" in json.dumps(session.pop_trace_detail())
    assert session.pop_trace_detail() is None


def test_get_prior_visits_lists_one_entry_per_time_point() -> None:
    case = load_case(CASE_PATH)
    case.tool_data.data_availability["longitudinal_data"] = True
    case.tool_data.longitudinal_data = {
        "cognitive": [
            {
                "visit": "month_12",
                "months_before_index": 24,
                "days_before_index": 730,
                "mmse": 28,
                "cdr_sum_of_boxes": 0.5,
                "logical_memory_delayed": 9,
                "provenance": {},
            },
            {
                "visit": "month_24",
                "months_before_index": 12,
                "days_before_index": 365,
                "mmse": 26,
                "ravlt_immediate": 30,
                "provenance": {},
            },
        ],
        "mri": [
            {
                "months_before_index": 24,
                "days_before_index": 725,
                "hippocampal_volume_mm3": 6200,
                "left_hippocampal_volume_mm3": 3100,
                "total_gray_matter_volume_mm3": 600000,
                "intracranial_volume_mm3": 1500000,
                "provenance": {},
            }
        ],
        "biomarkers": [
            {
                "source": "csf",
                "months_before_index": 36,
                "days_before_index": 1095,
                "abeta42": 800,
                "phosphorylated_tau": 30,
                "batch": "A",
                "provenance": {},
            },
            {
                "source": "amyloid_pet",
                "months_before_index": 12,
                "days_before_index": 360,
                "tracer": "FBP",
                "centiloid": -1,
                "summary_suvr": 1.1,
                "provenance": {},
            },
            {
                "source": "tau_pet",
                "months_before_index": 12,
                "days_before_index": 360,
                "meta_temporal_suvr": 1.3,
                "provenance": {},
            },
        ],
    }

    result = ToolRegistry(CaseSession(_case=case)).execute(
        "get_prior_visits"
    )

    assert result["status"] == "success"
    assert result["data"] == {
        "visits": [
            {"months_before_index": 36, "csf_abeta42": 800, "csf_ptau181": 30},
            {
                "months_before_index": 24,
                "mmse": 28,
                "cdr_sum_of_boxes": 0.5,
                "hippocampal_volume_mm3": 6200,
                "intracranial_volume_mm3": 1500000,
            },
            {
                "months_before_index": 12,
                "mmse": 26,
                "ravlt_immediate": 30,
                "amyloid_centiloid": -1,
                "tau_meta_temporal_suvr": 1.3,
            },
        ],
    }
    assert [list(entry) for entry in result["data"]["visits"]] == [
        ["months_before_index", "csf_abeta42", "csf_ptau181"],
        [
            "months_before_index",
            "mmse",
            "cdr_sum_of_boxes",
            "hippocampal_volume_mm3",
            "intracranial_volume_mm3",
        ],
        [
            "months_before_index",
            "mmse",
            "ravlt_immediate",
            "amyloid_centiloid",
            "tau_meta_temporal_suvr",
        ],
    ]


def test_get_prior_visits_closer_record_wins_within_a_month() -> None:
    case = load_case(CASE_PATH)
    case.tool_data.data_availability["longitudinal_data"] = True
    case.tool_data.longitudinal_data = {
        "cognitive": [
            {"months_before_index": 12, "days_before_index": 370, "mmse": 20},
            {"months_before_index": 12, "days_before_index": 360, "mmse": 21},
        ]
    }

    data = ToolRegistry(CaseSession(_case=case)).execute(
        "get_prior_visits"
    )["data"]

    assert data["visits"] == [{"months_before_index": 12, "mmse": 21}]


def test_prior_visits_is_unavailable_for_sample() -> None:
    _, registry = make_registry()

    result = registry.execute("get_prior_visits")

    assert result["status"] == "unavailable"
    assert result["data"] == {}


def test_prior_visits_is_unavailable_without_exposed_measures() -> None:
    case = load_case(CASE_PATH)
    case.tool_data.data_availability["longitudinal_data"] = True
    case.tool_data.longitudinal_data = {
        "mri": [
            {
                "months_before_index": 12,
                "acquisition_metadata": {"field_strength": "3T"},
            }
        ]
    }

    result = ToolRegistry(CaseSession(_case=case)).execute(
        "get_prior_visits"
    )

    assert result["status"] == "unavailable"


def test_apoe_and_demographics_reach_no_tool() -> None:
    session = adapter_shaped_session()
    registry = ToolRegistry(session)

    for tool_name in NO_ARGUMENT_TOOLS:
        serialized = json.dumps(registry.execute(tool_name))

        assert "APOE_SENTINEL" not in serialized
        assert "education_years" not in serialized


def test_results_are_json_serializable_and_hide_gold() -> None:
    _, registry = make_registry()

    serialized = json.dumps(
        [registry.execute(name) for name in NO_ARGUMENT_TOOLS]
    )

    for forbidden_field in (
        "gold_cognitive_state",
        "gold_progression",
        "gold_amyloid_status",
        "gold_tau_status",
        "required_tools",
        "optional_tools",
        "forbidden_tools",
        "reference_answer",
    ):
        assert forbidden_field not in serialized


def test_unexpected_retrieval_error_is_structured(
    monkeypatch,
) -> None:
    session, registry = make_registry()

    def fail_to_get_context():
        raise RuntimeError("synthetic retrieval failure")

    monkeypatch.setattr(
        session,
        "get_tool_context",
        fail_to_get_context,
    )

    result = registry.execute("get_mri_features")

    assert result["status"] == "error"
    assert result["tool_name"] == "get_mri_features"
    assert result["data"] == {}
    assert "synthetic retrieval failure" in result["message"]


def test_unknown_tool_is_rejected() -> None:
    _, registry = make_registry()

    with pytest.raises(UnknownToolError):
        registry.execute("read_hidden_diagnosis")


def test_removed_tools_are_rejected() -> None:
    _, registry = make_registry()

    for name in ("interpret_csf_biomarkers", "get_longitudinal_data"):
        with pytest.raises(UnknownToolError):
            registry.execute(name)


def test_tool_call_after_submission_is_rejected() -> None:
    session, registry = make_registry()

    report = ClinicalReport(
        case_id="sample_001",
        **report_arguments(),
    )
    session.submit_report(report)

    with pytest.raises(SessionTerminatedError):
        registry.execute("get_mri_features")


@pytest.mark.parametrize(
    ("mri_model", "progression_model", "absent", "line_absent"),
    [
        ("off", "on", "diagnose_from_mri", "mri_model"),
        ("on", "off", "predict_progression", "progression_model"),
    ],
)
def test_a_model_tool_that_is_off_is_not_offered(mri_model, progression_model, absent, line_absent) -> None:
    session = CaseSession.from_file(CASE_PATH)
    registry = ToolRegistry(session, mri_model=mri_model, progression_model=progression_model)
    offered = [definition["function"]["name"] for definition in registry.get_tool_definitions()]

    assert absent not in registry.names and absent not in offered
    assert sorted(offered) == [name for name in EXPECTED_TOOL_NAMES if name != absent]
    assert line_absent not in registry.execute("check_data_availability")["data"]

    with pytest.raises(UnknownToolError):
        registry.execute(absent, {"current_state": "MCI"} if absent == "predict_progression" else {})


def test_both_model_tools_off_offers_the_tools_before_them() -> None:
    session = CaseSession.from_file(CASE_PATH)
    registry = ToolRegistry(session, mri_model="off", progression_model="off")
    data = registry.execute("check_data_availability")["data"]

    assert registry.names == sorted(TOOL_NAMES_MRI_MODEL_OFF)
    assert "mri_model" not in data and "progression_model" not in data


# Tool definitions


def test_registry_offers_a_definition_per_tool() -> None:
    _, registry = make_registry()

    definitions = registry.get_tool_definitions()

    assert sorted(
        definition["function"]["name"]
        for definition in definitions
    ) == EXPECTED_TOOL_NAMES
    assert all(isinstance(item, dict) for item in definitions)


def test_definitions_have_descriptions_and_only_real_required_arguments() -> None:
    _, registry = make_registry()
    offered = {
        definition["function"]["name"]: definition
        for definition in registry.get_tool_definitions()
    }

    for name in NO_ARGUMENT_TOOLS:
        function = offered[name]["function"]

        assert function["description"]
        assert function["parameters"]["properties"] == {}
        assert function["parameters"]["required"] == []

    assert ASK_PATIENT_DEFINITION["function"]["parameters"]["required"] == [
        "question"
    ]
    assert set(
        TOOL_DEFINITIONS["submit_report"]["function"]["parameters"][
            "required"
        ]
    ) == set(ClinicalReport.model_fields) - {"case_id", "tools_used"}
