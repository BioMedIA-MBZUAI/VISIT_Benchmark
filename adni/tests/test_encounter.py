"""One encounter end to end: the runner on the synthetic sample case against a fake vLLM server.

The run uses the paper's run settings (config/run_settings.json) and flags, with the
registry model qwen3.8-27b pointed at the fake server. Synthetic data only.
"""

import json
from pathlib import Path

from fake_openai_server import FakeOpenAIServer
from scripts import run_local_episode
from adni_agent.agents.patient import build_patient_system_prompt
from adni_agent.session import load_case

ROOT = Path(__file__).resolve().parents[1]
PAPER_FLAGS = ["--seed", "7", "--physician-max-tokens", "16384", "--patient-max-tokens", "2048"]
TOOLS = {"check_data_availability", "ask_patient", "get_clinical_history", "get_cognitive_assessments",
         "get_prior_visits", "get_mri_features", "get_biomarkers", "diagnose_from_mri", "predict_progression",
         "submit_report"}


def run_encounter(tmp_path, committed_code_and_run_settings, model_key="qwen3.8-27b", extra=(), models=None):
    settings = json.loads((ROOT / "config" / "run_settings.json").read_text(encoding="utf-8"))
    committed_code_and_run_settings.write_text(json.dumps(settings), encoding="utf-8")
    out = tmp_path / "runs"

    with FakeOpenAIServer(**({"models": models} if models else {})) as server:
        code = run_local_episode.main(["--case-path", str(run_local_episode.CASE_PATH), "--trace-output-dir", str(out),
                                       "--model-key", model_key, "--base-url", server.base_url, *PAPER_FLAGS,
                                       *extra])
        physician = server.chat_bodies(tools=True)
        patient = server.chat_bodies(tools=False)

    runs = sorted(out.glob("*.json"))
    return code, (json.loads(runs[0].read_text()) if runs else None), physician, patient


def test_an_encounter_runs_and_submits_a_report(tmp_path, committed_code_and_run_settings):
    code, run, physician, patient = run_encounter(tmp_path, committed_code_and_run_settings)

    assert code == 0 and run["status"] == "success"
    reports = [e for e in run["trace"] if e.get("actor") == "tool" and e.get("action") == "submit_report"
               and (e.get("content") or {}).get("status") == "success"]
    assert len(reports) == 1 and reports[0]["content"]["data"]["cognitive_state"] in {"CN", "MCI", "Dementia", "Uncertain"}
    assert len(physician) == 2 and len(patient) == 1   # ask_patient, the patient's answer, submit_report


def test_the_requests_carry_the_paper_settings(tmp_path, committed_code_and_run_settings):
    _, _, physician, patient = run_encounter(tmp_path, committed_code_and_run_settings)

    first = physician[0]
    assert first["model"] == "Qwen/Qwen3.8-27B" and first["chat_template_kwargs"] == {"enable_thinking": True}
    assert (first["temperature"], first["top_p"], first["top_k"], first["max_tokens"], first["seed"]) == (
        0.2, 0.95, 20, 16384, 7)
    assert {tool["function"]["name"] for tool in first["tools"]} == TOOLS
    assert first["messages"][0]["content"] == (ROOT / "adni_agent" / "prompts" / "physician.txt").read_text(
        encoding="utf-8").strip()

    answer = patient[0]
    assert answer["chat_template_kwargs"] == {"enable_thinking": False} and "tools" not in answer
    assert (answer["temperature"], answer["top_p"], answer["top_k"], answer["max_tokens"]) == (0.3, 0.95, 20, 2048)
    case = load_case(run_local_episode.CASE_PATH)
    assert answer["messages"][0]["content"] == build_patient_system_prompt(case.patient_visible)


def test_the_run_json_records_the_settings(tmp_path, committed_code_and_run_settings):
    _, run, _, _ = run_encounter(tmp_path, committed_code_and_run_settings)

    assert run["setup"] == "vllm" and run["code_commit"] == "0" * 40
    assert (run["physician_prompt"], run["patient_prompt"]) == ("physician", "patient")
    assert run["prompt_sha256"] == run_local_episode.prompt_metadata("physician", "patient")["prompt_sha256"]
    assert (run["physician_num_predict"], run["patient_num_predict"], run["seed"]) == (16384, 2048, 7)
    sampling = {agent: {k: v for k, v in values.items() if k != "source"} for agent, values in run["sampling"].items()}
    assert sampling == {"physician": {"temperature": 0.2, "top_p": 0.95, "top_k": 20},
                        "patient": {"temperature": 0.3, "top_p": 0.95, "top_k": 20}}


def test_physician_think_off_sends_no_thinking(tmp_path, committed_code_and_run_settings):
    # Qwen 3.5 9B has a thinking budget; with thinking off neither the budget nor
    # enable_thinking true is sent, and the fake server returns no reasoning.
    code, run, physician, patient = run_encounter(
        tmp_path, committed_code_and_run_settings, "qwen3.5-9b", ["--physician-think", "off"],
        models={"Qwen/Qwen3.5-9B": 32768})

    assert code == 0 and run["status"] == "success" and run["physician_think"] == "off"
    for body in physician + patient:
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "thinking_token_budget" not in body and "reasoning_effort" not in body
    assert run["reasoning_returned"] == {"physician": False, "patient": False}
    assert run["thinking_fields_sent"]["physician"] == {"chat_template_kwargs": {"enable_thinking": False}}
