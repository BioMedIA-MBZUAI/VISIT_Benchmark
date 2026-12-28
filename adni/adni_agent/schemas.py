"""Shared data schemas for the ADNI agentic framework."""

import math
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)


NOT_AVAILABLE = "not available"

CognitiveState = Literal["CN", "MCI", "Dementia", "Uncertain"]

# Report fields other than the three cognitive states accept "not available".
ReportedStatements = list[str] | Literal["not available"]


class PatientVisibleData(BaseModel):
    """Information that may be provided to the patient agent."""

    case_id: str
    age: int = Field(ge=0, le=120)
    sex: Literal["Female", "Male", "Other", "Unknown"]

    # Whole years of education; None when not recorded. Only the patient
    # agent sees this; no tool and no tool_data section holds it.
    education_years: int | None = Field(default=None, ge=0, le=40)

    # ECog-Pt answers at the index visit, one "<item>: <rating>" line each.
    # Only the patient agent sees these; no tool returns them.
    ecog_items: list[str] = Field(default_factory=list)

    @field_validator("age", mode="before")
    @classmethod
    def round_down_to_completed_years(cls, value: Any) -> Any:
        """Express age in completed years, as the patient would state it."""

        if isinstance(value, float) and math.isfinite(value):
            return math.floor(value)

        return value


class ToolAccessibleData(BaseModel):
    """Clinical information available only through registered tools."""

    data_availability: dict[str, bool]

    demographics: dict[str, Any] = Field(default_factory=dict)
    clinical_history: dict[str, Any] = Field(default_factory=dict)
    cognitive_assessments: dict[str, Any] = Field(default_factory=dict)
    mri_features: dict[str, Any] = Field(default_factory=dict)
    biomarkers: dict[str, Any] = Field(default_factory=dict)
    longitudinal_data: dict[str, Any] = Field(default_factory=dict)

    # Read by the L2C-FNN input builder; no agent tool reads it.
    genetics: dict[str, Any] = Field(default_factory=dict)

    # The stored Qiu et al. 2022 MRI-model result read by diagnose_from_mri
    # (see adni_agent/mri_model.py). Empty when the case was built without Qiu
    # results; left out of the serialized case then, so those case files
    # are unchanged.
    mri_model: dict[str, Any] = Field(default_factory=dict)

    # The stored Zhang et al. 2025 L2C-FNN results read by predict_progression
    # (see adni_agent/progression_model.py): per history setting, input variant and
    # call, the 24- and 36-month probabilities and the most likely state.
    # Empty when the case was built without L2C-FNN results, and then left
    # out of the serialized case, as mri_model is.
    progression_model: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _omit_empty_mri_model(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> dict[str, Any]:
        data = handler(self)

        for name in ("mri_model", "progression_model"):
            if isinstance(data, dict) and data.get(name) == {}:
                data.pop(name)

        return data


class AgentCase(BaseModel):
    """One deidentified case supplied to the agentic environment."""

    case_id: str
    source: Literal["synthetic", "adni"]

    patient_visible: PatientVisibleData
    tool_data: ToolAccessibleData

class ClinicalReport(BaseModel):
    """Final structured report submitted by the physician agent."""

    case_id: str

    age: Annotated[float, Field(ge=0, le=120)] | Literal["not available"]
    sex: str

    data_reviewed: ReportedStatements
    relevant_history: ReportedStatements
    cognitive_findings: ReportedStatements
    mri_findings: ReportedStatements
    biomarker_findings: ReportedStatements

    cognitive_state: CognitiveState
    progression_24m: CognitiveState
    progression_36m: CognitiveState

    impression: ReportedStatements
    missing_information: ReportedStatements
    limitations: ReportedStatements

    # Added by the tool from the actual call history.
    tools_used: list[str] = Field(default_factory=list)


MRIModelStage = Literal["first_pass", "tissue_1", "cut_1", "tissue_2", "cut_2", "flip_2"]


class MRIModelAttempt(BaseModel):
    """One preprocessing attempt of the Qiu MRI model (a field kept in the gold schema)."""

    model_config = ConfigDict(extra="forbid")

    stage: MRIModelStage
    step7_f: str
    step7_g: str
    qc: Literal["pass", "fail_tissue", "fail_cut", "fail_other"] | None = None


class GoldProgression(BaseModel):
    """Observed diagnosis after the index visit, from the cohort file."""

    dx_at_24m: CognitiveState | None = None
    dx_at_36m: CognitiveState | None = None
    converted_24m: bool | None = None


class GoldEvaluationData(BaseModel):
    """Hidden information used only by the evaluator."""

    case_id: str

    gold_cognitive_state: CognitiveState | None = None
    gold_progression: GoldProgression | None = None
    gold_amyloid_status: Literal[
        "Positive", "Negative", "Indeterminate"
    ] | None = None
    gold_tau_status: Literal[
        "Positive", "Negative", "Indeterminate"
    ] | None = None

    required_tools: list[str] = Field(default_factory=list)
    optional_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)

    # Cohort metadata that must stay out of case files.
    index_viscode: str | None = None
    index_date: str | None = None
    prev_diagnosis: CognitiveState | None = None
    changed_since_prev: bool | None = None
    has_mri_outlier: bool | None = None
    mri_outlier_triggers: str | None = None
    selected_for: str | None = None
    phase: str | None = None

    # DXSUM diagnosis at the index date, kept only for the cross-check.
    dxsum_diagnosis_at_index: CognitiveState | None = None

    # The cohort's index scan date, and the scan the case actually uses.
    index_mri_date: str | None = None
    selected_mri_scan_date: str | None = None
    selected_mri_scan_flagged: bool | None = None
    selected_mri_acquisition_match: Literal[
        "date", "visit_code", "none"
    ] | None = None

    # Amyloid and tau PET: what the QC rule (adni_agent/adni_adapter.py) changed, per
    # source: {"current": no_scan | unchanged | changed | unavailable,
    # "prior_values_dropped": n}. For the build report only.
    pet_qc_effects: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Health problems (RECMHIST and INITHEALTH): rows left out by reason,
    # masked and kept entries by source table, and rows with no description
    # by "SOURCE:category". The source table never goes in a case.
    health_problems_dropped: dict[str, int] = Field(default_factory=dict)
    health_problems_masked_by_source: dict[str, int] = Field(
        default_factory=dict
    )
    health_problems_kept_by_source: dict[str, int] = Field(
        default_factory=dict
    )
    health_problems_no_description_by_category: dict[str, int] = Field(
        default_factory=dict
    )

    # Years of education given to the patient agent: whether a value was
    # found, and where it came from. The value itself is in the case file.
    education_recorded: bool | None = None
    education_provenance: dict[str, Any] | None = None

    # ECog-Pt given to the patient agent: whether any items were, how many
    # rated items (not counting CONCERN), and how many items per rating.
    ecog_available: bool | None = None
    ecog_item_count: int | None = None
    ecog_rating_counts: dict[str, int] = Field(default_factory=dict)

    # Qiu et al. 2022 MRI model (diagnose_from_mri). None when the case was
    # built without Qiu results. The reason, per-fold scores and image ID
    # never go to the case file.
    mri_model_available: bool | None = None
    mri_model_unavailable_reason: str | None = None
    mri_model_label_nc_mci_de: Literal["CN", "MCI", "Dementia"] | None = None
    mri_model_score: float | None = None
    mri_model_score_per_fold: list[float] | None = None
    # The index scan's image ID (UCSFFSX7 IMAGEUID, often a processed image),
    # the original acquisition the model ran on, and how it was matched
    # (mri_model/download_lists.py).
    mri_model_index_image_id: int | str | None = None
    mri_model_original_image_id: int | str | None = None
    mri_model_match_method: Literal[
        "already_original",
        "series_chain",
        "ida_source_description",
        "same_session_unique",
        "same_session_tie",
        "missing_image",
    ] | None = None
    mri_model_match_tie_step: Literal["not_repeat", "series_qc", "lowest_image_id"] | None = None
    # The stage and bet -f/-g of the attempt used. mri_model_attempts (every
    # attempt with its QC value) is kept in the schema but not filled: each
    # variant has one attempt. Scores and labels stay None when the result is
    # unavailable.
    mri_model_preprocessing_setting: MRIModelStage | None = None
    mri_model_step7_f: str | None = None
    mri_model_step7_g: str | None = None
    mri_model_attempts: list[MRIModelAttempt] | None = None

    # With MRI-model results (build_adni_cases.py --mri-results): the rule tag
    # ("v3", as result files record it), which variant the result comes from
    # (primary or fallback, and its name), the primary variant and both
    # variants' QC (None when preprocessing crashed). The unavailable reason
    # is in mri_model_unavailable_reason. Left out of the serialized gold when
    # unset, so gold built without MRI-model results is unchanged.
    mri_rule: Literal["v3"] | None = None
    mri_model_variant_used: Literal["primary", "fallback"] | None = None
    mri_model_variant: Literal["bet_B", "mnimask"] | None = None
    mri_model_primary_variant: Literal["bet_B", "mnimask"] | None = None
    mri_model_qc_by_variant: dict[str, Literal["pass", "fail_tissue", "fail_cut", "fail_other"] | None] | None = None

    # Zhang et al. 2025 L2C-FNN (predict_progression). None when the case was
    # built without L2C-FNN results. The results are those of the case file;
    # the reason and the bundle record are gold-only.
    progression_model_available: bool | None = None
    progression_model_unavailable_reason: str | None = None
    progression_model_results: dict[str, Any] | None = None
    progression_model_bundle_id: str | None = None
    progression_model_bundle_hashes: dict[str, str] | None = None
    progression_model_vendored_commit: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_mri_fields(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> dict[str, Any]:
        data = handler(self)

        if isinstance(data, dict) and data.get("mri_rule") is None:
            for name in MRI_GOLD_FIELDS:
                data.pop(name, None)

        return data


MRI_GOLD_FIELDS = (
    "mri_rule",
    "mri_model_variant_used",
    "mri_model_variant",
    "mri_model_primary_variant",
    "mri_model_qc_by_variant",
)
