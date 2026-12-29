"""The two prompts are byte-identical to the paper runs, and so is what the agents see.

Digests pinned below were computed with the paper-run code on the
synthetic sample case. Synthetic data only; no model is called.
"""

import hashlib
import json
from pathlib import Path

import pytest

from scripts import run_local_episode
from adni_agent.agents.patient import (
    DEFAULT_PATIENT_PROMPT_VERSION,
    PATIENT_ECOG,
    build_patient_system_prompt,
    patient_prompt_template,
)
from adni_agent.agents.physician import DEFAULT_PHYSICIAN_PROMPT_VERSION, load_physician_system_prompt
from adni_agent.session import load_case
from adni_agent.exposure import build_exposure
from adni_agent.schemas import PatientVisibleData

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "adni_agent" / "prompts"
SAMPLE_CASE = ROOT / "sample_data" / "cases" / "sample_001.json"

# SHA-256 of the two prompt files.
PROMPT_FILE_SHA256 = {
    "patient": "ddf03ecaf5e11d882a6387f73ca1a396b4cdab07815c2d32a46e2db2a6327975",
    "physician": "f0cfc5936722b36f8a59606c9fdf4a6ae2129fedb294a7bde0d80cbf7057f818",
}

# prompt_sha256 as the paper runs recorded it. The patient file had no education
# text (the code added it when rendering), so its file hash differs; the rendered
# template (patient_template) is the current file, byte for byte.
PAPER_PROMPT_SHA256 = {
    "physician_prompt": "f0cfc5936722b36f8a59606c9fdf4a6ae2129fedb294a7bde0d80cbf7057f818",
    "patient_prompt": "0f62a56f8648692e24d136c3fcab081c9dd844fe0631b76c81ce76b808408dbb",
    "patient_template": "ddf03ecaf5e11d882a6387f73ca1a396b4cdab07815c2d32a46e2db2a6327975",
    "ask_patient_definition": "6ff7093eee1a8f2b5a4cd2d47186843b52b0d33a7f996da7221205d4a41227f0",
}

# With the paper-run code, on the sample case with the paper settings: the physician's static exposure
# (system prompt, task, tool definitions) and the rendered patient prompt for several
# years of education (the sample's, missing, 0, 25), and with ECog items.
EXPOSURE_SHA256 = {
    "static": "38361d74d4c56ba79a842a2a1fbd6b05bb68623bf6018f9ff14ec3f90b5d9b6c",
    "patient|education=sample|ecog=on": "ad9f4e08e6d89aceba45ef0560d4bbe6eabdd3be06efefab5e7565a379e689ab",
    "patient|education=None|ecog=on": "05b1ebfc91dca506f20368b69198f4728cc29781489e0bdeb2124d2db45595ad",
    "patient|education=0|ecog=on": "ba17fe366ee27532263eff41e364f3aaa2c7319ab679a82974be12a88edbfe46",
    "patient|education=25|ecog=on": "86a30c6bec6939ed5bd05435d29f0dee72c75fb8e3a0a70d7545b385e97befe6",
    "patient|ecog_items|ecog=on": "9ee1e63a92aeef601adbae0cf65fad680473a75637ec0ce3b795c5d22853dbaf",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_only_the_two_paper_prompts_are_shipped_and_used_by_default():
    assert sorted(path.name for path in PROMPTS.iterdir()) == ["patient.txt", "physician.txt"]
    assert (DEFAULT_PHYSICIAN_PROMPT_VERSION, DEFAULT_PATIENT_PROMPT_VERSION, PATIENT_ECOG) == (
        "physician", "patient", "on")

    for load, other in ((load_physician_system_prompt, "patient"), (patient_prompt_template, "physician")):
        with pytest.raises(ValueError, match="Unknown"):
            load(other)


def test_the_prompt_files_have_their_hashes():
    assert {path.stem: sha256(path.read_bytes()) for path in PROMPTS.glob("*.txt")} == PROMPT_FILE_SHA256


def test_the_recorded_prompt_hashes_match_the_paper_runs_except_the_patient_file():
    metadata = run_local_episode.prompt_metadata("physician", "patient")
    recorded = metadata["prompt_sha256"]

    assert metadata["ask_patient_description"] == "physician"
    assert {k: v for k, v in recorded.items() if k != "patient_prompt"} == {
        k: v for k, v in PAPER_PROMPT_SHA256.items() if k != "patient_prompt"}
    assert recorded["patient_prompt"] == PROMPT_FILE_SHA256["patient"]


def test_the_scorer_counts_the_paper_and_current_patient_file_as_one_setting():
    config = json.loads((ROOT / "config" / "evaluation.json").read_text(encoding="utf-8"))

    assert [(g["prompt"], sorted(g["sha256"])) for g in config["equivalent_prompt_sha256"]] == [
        ("patient_prompt", sorted([PAPER_PROMPT_SHA256["patient_prompt"], PROMPT_FILE_SHA256["patient"]]))]


def test_without_the_education_text_the_patient_file_is_the_paper_runs_file():
    text = (PROMPTS / "patient.txt").read_text(encoding="utf-8")
    undone = (text.replace("- Years of education: {education}\n", "")
              .replace("Give your age, sex and years of education", "Give your age and sex"))

    assert sha256(undone.encode("utf-8")) == PAPER_PROMPT_SHA256["patient_prompt"]
    assert patient_prompt_template("patient") == text


def _patient(education, ecog_items=()):
    return PatientVisibleData(case_id="synthetic", age=70, sex="Male", education_years=education,
                              ecog_items=list(ecog_items))


def test_education_is_filled_in_from_the_file():
    assert "- Age: 70\n- Sex: Male\n- Years of education: 16\n" in build_patient_system_prompt(_patient(16))
    missing = build_patient_system_prompt(_patient(None))
    assert "- Years of education: not recorded\n" in missing and "None" not in missing
    assert "- Years of education: 0\n" in build_patient_system_prompt(_patient(0))


def test_what_the_agents_see_is_byte_identical_to_the_paper_code():
    case = load_case(SAMPLE_CASE)
    found = {"static": hashlib.sha256(json.dumps(build_exposure(case)["static"], sort_keys=True).encode()).hexdigest()}

    def patient_prompt(variant):
        return sha256(build_exposure(variant)["case"]["patient_system_prompt"].encode())

    for education in ("sample", None, 0, 25):
        variant = case if education == "sample" else case.model_copy(update={
            "patient_visible": case.patient_visible.model_copy(update={"education_years": education})})
        found[f"patient|education={education}|ecog=on"] = patient_prompt(variant)

    items = ["Concerned that you have a memory or other thinking problem: yes",
             "Synthetic memory item: consistently a little worse"]
    variant = case.model_copy(update={"patient_visible": case.patient_visible.model_copy(update={"ecog_items": items})})
    found["patient|ecog_items|ecog=on"] = patient_prompt(variant)

    assert found == EXPOSURE_SHA256

