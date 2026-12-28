"""Synthetic cases, gold and run folders for the evaluation scorer tests.

All values are invented. Cases follow tests/case_fixtures.py (the
adapter's layout) with an MRI-model and an L2C-FNN block added; runs follow
what scripts/run_local_episode.py writes, in the scripts/run_batch.py
folder layout. Every tool event carries a trace_detail canary and every
reasoning text a thinking canary, so the tests can check neither reaches an
output.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from case_fixtures import case_payload, gold_payload
from adni_agent.progression_model import CALLS, CURRENT_ONLY, INPUT_VARIANTS, most_likely, tool_output
from adni_agent.schemas import AgentCase

from scripts.evaluation.case_view import availability


TRACE_DETAIL_CANARY = "CANARY_TRACE_DETAIL"
THINKING_CANARY = "CANARY_THINKING"

# The forecast's most likely state (24 months, 36 months) per call.
DEFAULT_FORECAST = {
    "CN": ("CN", "CN"),
    "MCI": ("MCI", "Dementia"),
    "Dementia": ("Dementia", "Dementia"),
}

BASE_SETTINGS: dict[str, Any] = {
    "backend": "openai",
    "model": "synthetic-model",
    "model_reported": "synthetic-model",
    "code_commit": "a" * 40,
    "setup": "test-setup",
    "prompt_versions": {"physician": "physician", "patient": "patient"},
    "physician_prompt": "physician",
    "patient_prompt": "patient",
    "patient_ecog": "on",
    "prompt_sha256": {"physician_prompt": "b" * 64},
    "seed": 7,
    "sampling": {
        "physician": {"temperature": 0.2, "top_p": None, "top_k": None, "source": {"temperature": "cli"}},
        "patient": {"temperature": 0.3, "top_p": None, "top_k": None, "source": {"temperature": "cli"}},
    },
    "physician_think": "on",
    "physician_num_predict": 1000,
    "patient_num_predict": 500,
    "max_tokens": {"physician": 1000, "patient": 500},
    "max_context": 20000,
    "timeout_s": 600,
    "mask": "none",
    "mask_cognitive_drugs": "off",
    "mri_model": "on",
    "mri_labels": "nc_mci_de",
    "mri_thresholds": {"t_nc": 0.675514008, "t_de": 1.07852252},
    "progression_model": "on",
    "progression_dx_history": "current_only",
    "progression_model_bundle_id": "released_synthetic",
}


def _probabilities(target: str) -> dict[str, float]:
    p = {state: 0.15 for state in CALLS}
    p[target] = 0.7
    return p


def progression_block(forecast: dict[str, tuple[str, str]] | None = None,
                      near_tie: dict[tuple[str, int], tuple[str, str]] | None = None) -> dict[str, Any]:
    """An L2C-FNN block; near_tie[(call, month)] = (stored winner, other)
    makes two states tie once rounded to 2 decimals, the stored winner
    ahead in the 5th decimal."""

    forecast = forecast or DEFAULT_FORECAST
    near_tie = near_tie or {}
    results: dict[str, Any] = {}

    for history in (CURRENT_ONLY,):
        results[history] = {}

        for variant in INPUT_VARIANTS:
            results[history][variant] = {}

            for call in CALLS:
                entry = {}

                for index, month in enumerate((24, 36)):
                    if (call, month) in near_tie:
                        winner, other = near_tie[(call, month)]
                        p = {state: 0.2 for state in CALLS}
                        p[winner], p[other] = 0.40004, 0.40001
                        p[next(s for s in CALLS if s not in (winner, other))] = 0.19995
                    else:
                        p = _probabilities(forecast[call][index])

                    entry[f"month_{month}"] = {"probabilities": p, "most_likely": most_likely(p)}

                results[history][variant][call] = entry

    return {"available": True, "results": results}


def mri_block(label: str | None, score: float = 0.9) -> dict[str, Any]:
    if label is None:
        return {"available": False}

    return {
        "available": True,
        "scan": "current_visit",
        "days_before_index": 10,
        "label_nc_mci_de": label,
        "label_nc_vs_mcide": "CN" if label == "CN" else "MCI or Dementia",
        "score": score,
    }


def make_case_payload(
    rid: str,
    cdr: float | None = 0.5,
    mmse: float | None = 26,
    mri: str | None = "MCI",
    mri_score: float = 0.9,
    forecast: dict[str, tuple[str, str]] | None = None,
    near_tie: dict | None = None,
    l2c: bool = True,
    biomarkers: bool = True,
    prior_visits: bool = True,
) -> dict[str, Any]:
    payload = case_payload(rid)
    tool_data = payload["tool_data"]
    tool_data["cognitive_assessments"]["cdr_global"] = cdr
    tool_data["cognitive_assessments"]["mmse"] = mmse
    tool_data["mri_model"] = mri_block(mri, mri_score)
    tool_data["progression_model"] = progression_block(forecast, near_tie) if l2c else {"available": False}

    if not biomarkers:
        tool_data["biomarkers"] = {"csf": None, "amyloid_pet": None, "tau_pet": None}
        tool_data["data_availability"].update(csf_biomarkers=False, amyloid_pet=False, tau_pet=False)

    if not prior_visits:
        tool_data["longitudinal_data"] = {}
        tool_data["data_availability"]["longitudinal_data"] = False

    return payload


def make_gold_payload(
    rid: str,
    state: str | None,
    dx24: str | None = None,
    dx36: str | None = None,
    converted: bool | None = None,
    prev: str | None = None,
    changed: bool | None = False,
) -> dict[str, Any]:
    payload = gold_payload(rid, state or "MCI")
    payload["gold_cognitive_state"] = state
    payload["gold_progression"] = {"dx_at_24m": dx24, "dx_at_36m": dx36, "converted_24m": converted}
    payload["prev_diagnosis"] = prev
    payload["changed_since_prev"] = changed
    payload["progression_model_bundle_id"] = "released_synthetic"
    return payload


def write_cases_and_gold(root: Path, cases: list[dict], golds: list[dict]) -> tuple[Path, Path]:
    cases_dir, gold_dir = root / "adni_cases", root / "adni_gold"
    cases_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)

    for payload in cases:
        (cases_dir / f"{payload['case_id']}.json").write_text(json.dumps(payload), encoding="utf-8")

    for payload in golds:
        (gold_dir / f"{payload['case_id']}.json").write_text(json.dumps(payload), encoding="utf-8")

    return cases_dir, gold_dir


class RunBuilder:
    """Build one run JSON, a physician turn at a time."""

    def __init__(self, case: dict[str, Any], **settings: Any) -> None:
        self.case = AgentCase.model_validate(case)
        self.settings = {**deepcopy(BASE_SETTINGS), **settings}
        self.trace: list[dict[str, Any]] = []
        self.step = 0
        self.rejections = 0
        self.report: dict[str, Any] | None = None
        self.tools_called: list[str] = []

    # -- helpers

    def _usage(self, agent: str = "physician", **values: Any) -> dict[str, Any]:
        base = {
            "agent": agent,
            "step": self.step,
            "call_index": len([e for e in self.trace if "usage" in e]),
            "input_tokens": 1000 * self.step if agent == "physician" else 300,
            "output_tokens": 100 if agent == "physician" else 40,
            "reasoning_tokens": 50 if agent == "physician" else None,
            "hit_output_cap": False,
            "num_ctx": None,
            "num_predict": self.settings["physician_num_predict"] if agent == "physician" else 500,
            "near_ctx_limit": None,
            "thinking_chars": None,
            "durations_s": {"total": 2.0 if agent == "physician" else 0.5},
        }
        base.update(values)
        return base

    def _response(self, calls: list[dict[str, Any]], text: str | None = None,
                  thinking: str | None = None, **usage: Any) -> None:
        self.step += 1
        thought = f"{THINKING_CANARY} {thinking}" if thinking else None
        self.trace.append({
            "step": self.step,
            "actor": "physician",
            "action": "model_response",
            "content": {
                "text": text,
                "thinking": thought,
                "tool_calls": calls,
                "available_tools": self.offered(),
            },
            "usage": self._usage(thinking_chars=len(thought) if thought else None, **usage),
        })

    def offered(self) -> list[str]:
        names = ["check_data_availability", "get_biomarkers", "get_clinical_history",
                 "get_cognitive_assessments", "get_mri_features", "get_prior_visits", "submit_report",
                 "ask_patient"]

        if self.settings["mri_model"] == "on":
            names.append("diagnose_from_mri")

        if self.settings["progression_model"] == "on":
            names.append("predict_progression")

        return sorted(names)

    def _tool_event(self, name: str, content: dict[str, Any]) -> None:
        self.trace.append({
            "step": self.step,
            "actor": "tool",
            "action": name,
            "content": {**content, "trace_detail": {"note": f"{TRACE_DETAIL_CANARY}_{self.step}"}},
        })

    # -- physician turns

    def tool(self, name: str, status: str | None = None, thinking: str | None = None,
             data: dict[str, Any] | None = None, **usage: Any) -> "RunBuilder":
        """A data tool, check_data_availability or diagnose_from_mri."""

        self._response([{"name": name, "arguments": {}}], thinking=thinking, **usage)
        self.tools_called.append(name)

        if name == "check_data_availability" and data is None:
            found = availability(self.case, self.settings)
            data = {key: "yes" if value else "no" for key, value in found.items()}

        if name == "diagnose_from_mri" and data is None:
            block = self.case.tool_data.mri_model
            data = ({"classification": block["label_nc_mci_de"], "score": block["score"]}
                    if block.get("available") else {"available": False})
            status = status or ("success" if block.get("available") else "unavailable")

        self._tool_event(name, {"status": status or "success", "tool_name": name,
                                "data": data or {"value": 1}, "message": None})
        return self

    def progression(self, state: str, thinking: str | None = None) -> "RunBuilder":
        self._response([{"name": "predict_progression", "arguments": {"current_state": state}}], thinking=thinking)
        self.tools_called.append("predict_progression")

        if state not in CALLS:
            self._tool_event("predict_progression", {
                "status": "error", "tool_name": "predict_progression", "error_type": "ValidationError",
                "data": {}, "message": "Invalid predict_progression arguments"})
            return self

        output = tool_output(self.case.tool_data.progression_model, "full", state)
        self._tool_event("predict_progression", {"status": "success", "tool_name": "predict_progression",
                                                 "data": output, "message": None})
        return self

    def ask(self, question: str = "How is your memory?", failed: bool = False,
            truncated: bool = False, thinking: str | None = None) -> "RunBuilder":
        self._response([{"name": "ask_patient", "arguments": {"question": question}}], thinking=thinking)
        self.tools_called.append("ask_patient")

        if failed:
            self.trace.append({"step": self.step, "actor": "patient", "action": "answer_failed",
                               "content": {"question": question, "error_type": "OpenAITimeoutError",
                                           "message": "timed out"},
                               "usage": self._usage("patient")})
        else:
            self.trace.append({"step": self.step, "actor": "patient", "action": "answer",
                               "content": {"question": question, "answer": "Fine, thanks.",
                                           "answer_truncated": truncated},
                               "usage": self._usage("patient")})
        return self

    def ask_invalid(self) -> "RunBuilder":
        self._response([{"name": "ask_patient", "arguments": {}}])
        self.trace.append({"step": self.step, "actor": "runtime", "action": "invalid_ask_patient",
                           "content": {"arguments": {}, "feedback": "question must be a non-empty string."}})
        return self

    def unknown(self, name: str = "get_genetics") -> "RunBuilder":
        self._response([{"name": name, "arguments": {}}])
        self._tool_event(name, {"status": "error", "tool_name": name, "error_type": "UnknownToolError",
                                "message": f"Unknown tool: {name!r}"})
        return self

    def bad_arguments(self, name: str = "get_mri_features") -> "RunBuilder":
        self._response([{"name": name, "arguments": {"foo": 1}}])
        self.tools_called.append(name)
        self._tool_event(name, {"status": "error", "tool_name": name, "error_type": "TypeError",
                                "message": "unexpected keyword argument"})
        return self

    def multi(self, *names: str) -> "RunBuilder":
        self._response([{"name": name, "arguments": {}} for name in names])
        self.trace.append({"step": self.step, "actor": "runtime", "action": "invalid_multiple_tool_calls",
                           "content": {"tool_calls": [{"name": n, "arguments": {}} for n in names],
                                       "feedback": "one tool per turn", "consecutive_invalid_actions": 1}})

        if "submit_report" in names:
            self.rejections += 1
            self.trace.append({"step": self.step, "actor": "runtime", "action": "submit_report_rejected",
                               "content": {"rejection_number": self.rejections, "reason": "multiple_tool_calls"}})
        return self

    def plain(self) -> "RunBuilder":
        self._response([], text="I will now look at the MRI.")
        self.trace.append({"step": self.step, "actor": "runtime", "action": "invalid_plain_text",
                           "content": {"physician_text": "I will now look at the MRI.", "feedback": "act"}})
        return self

    def reject(self) -> "RunBuilder":
        self._response([{"name": "submit_report", "arguments": {"cognitive_state": "Maybe"}}])
        self._tool_event("submit_report", {"status": "error", "tool_name": "submit_report",
                                           "error_type": "ValidationError", "data": {}, "message": "Invalid"})
        self.rejections += 1
        self.trace.append({"step": self.step, "actor": "runtime", "action": "submit_report_rejected",
                           "content": {"rejection_number": self.rejections, "reason": "invalid_report"}})
        return self

    def submit(self, state: str, p24: str | None = None, p36: str | None = None,
               thinking: str | None = None) -> "RunBuilder":
        report = {
            "case_id": self.case.case_id,
            "cognitive_state": state,
            "progression_24m": p24 or state,
            "progression_36m": p36 or state,
            "impression": ["synthetic"],
            "tools_used": list(self.tools_called),
        }
        self._response([{"name": "submit_report", "arguments": report}], thinking=thinking)
        self._tool_event("submit_report", {"status": "success", "tool_name": "submit_report",
                                           "data": report, "message": "submitted"})
        self.report = report
        self.tools_called.append("submit_report")
        return self

    def model_error(self, error_type: str = "EmptyResponseError", finish_reason: str | None = "length") -> "RunBuilder":
        self.step += 1
        self.trace.append({"step": self.step, "actor": "physician", "action": "model_error",
                           "content": {"error_type": error_type, "finish_reason": finish_reason,
                                       "text": None, "thinking": None, "raw_tool_calls": None},
                           "usage": self._usage(hit_output_cap=finish_reason == "length",
                                                output_tokens=self.settings["physician_num_predict"])})
        return self

    # -- the run JSON

    def build(self, error_type: str | None = None, error_message: str | None = None,
              seed: int | None = None) -> dict[str, Any]:
        run = {
            **deepcopy(self.settings),
            "case_id": self.case.case_id,
            "submit_report_rejections": self.rejections,
            "tools_called": list(self.tools_called),
            "token_usage": {},
            "trace": deepcopy(self.trace),
        }

        if seed is not None:
            run["seed"] = seed

        if self.report is not None and error_type is None:
            run.update(status="success", steps=self.step, report=deepcopy(self.report))
        else:
            run.update(status="failed", error_type=error_type or "MaxStepsExceededError",
                       error_message=error_message or "The physician did not submit a report within 20 steps.")

        return run


def write_run(folder: Path, run: dict[str, Any], rep: int = 1) -> Path:
    target = folder / run["case_id"] / f"rep{rep}"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"local_{run['case_id']}_synthetic-model_20261118T000000_000000Z.json"
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return path


def write_batch_files(folder: Path, infra: list[dict[str, Any]] | None = None, commit: str = "a" * 40) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "batch_settings.json").write_text(json.dumps({
        "run_settings_file": {"setup": "test-setup"},
        "batch": {"physician_think": "on", "seed_base": 7, "passthrough": []},
        "invocations": [{"command": "python -m scripts.run_batch", "code_commit": commit, "repeats": 1}],
    }), encoding="utf-8")
    (folder / "infra_failures.json").write_text(json.dumps(infra or []), encoding="utf-8")


def standard_run(case: dict[str, Any], state: str, p24: str | None = None, p36: str | None = None,
                 **settings: Any) -> RunBuilder:
    """A complete, well-ordered episode."""

    return (
        RunBuilder(case, **settings)
        .tool("check_data_availability")
        .ask()
        .tool("get_clinical_history")
        .tool("get_cognitive_assessments")
        .tool("get_prior_visits")
        .tool("get_mri_features")
        .tool("diagnose_from_mri")
        .tool("get_biomarkers")
        .progression(state if state in CALLS else "MCI")
        .submit(state, p24, p36, thinking=f"The findings fit {state}.")
    )


def fast_config(root: Path, resamples: int = 200, **scoring: Any) -> Path:
    """config/evaluation.json with fewer resamples (and scoring overrides), for speed."""

    from scripts.evaluation.config import load_config

    config = load_config()
    config["bootstrap"]["resamples"] = resamples
    config["scoring"].update(scoring)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "evaluation_fast.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


# --- The hand-scored synthetic set ---------------------------------------------
#
# The hand-scored synthetic set of the scorer tests (six cases).
#
# case  gold      CDR  MMSE  MRI label (score)      DX 24m    DX 36m    conv.  prev
# 9201  CN        0    29    CN (0.67551, near cut) CN        CN        no     CN
# 9202  CN        0.5  28    MCI (0.9)              MCI       MCI       yes    CN
# 9203  MCI       0.5  26    MCI (0.9)              Dementia  Dementia  yes    MCI
# 9204  MCI       0.5  24    Dementia (1.3)         MCI       -         no     CN
# 9205  Dementia  1    20    Dementia (1.3)         Dementia  Dementia  no     MCI
# 9206  MCI       0.5  -     unavailable            MCI       MCI       no     MCI
#
# L2C-FNN forecast (24m, 36m): CN (CN, CN), MCI (MCI, Dementia), Dementia
# (Dementia, Dementia); in 9203 the MCI call at 24 months is a near tie:
# stored Dementia, shown MCI (rounded tie, first of CN, MCI, Dementia).
# 9202 and 9205 changed since the previous visit.


ROWS = [
    ("9201", "CN", 0, 29, "CN", 0.67551, "CN", "CN", False, "CN", False),
    ("9202", "CN", 0.5, 28, "MCI", 0.9, "MCI", "MCI", True, "CN", True),
    ("9203", "MCI", 0.5, 26, "MCI", 0.9, "Dementia", "Dementia", True, "MCI", False),
    ("9204", "MCI", 0.5, 24, "Dementia", 1.3, "MCI", None, False, "CN", False),
    ("9205", "Dementia", 1, 20, "Dementia", 1.3, "Dementia", "Dementia", False, "MCI", True),
    ("9206", "MCI", 0.5, None, None, 0.9, "MCI", "MCI", False, "MCI", False),
]


def payloads():
    cases, golds = {}, {}

    for rid, state, cdr, mmse, mri, score, dx24, dx36, converted, prev, changed in ROWS:
        near_tie = {("MCI", 24): ("Dementia", "MCI")} if rid == "9203" else None
        cases[rid] = make_case_payload(rid, cdr=cdr, mmse=mmse, mri=mri, mri_score=score, near_tie=near_tie)
        golds[rid] = make_gold_payload(rid, state, dx24, dx36, converted, prev, changed)

    return cases, golds


def write_set(root):
    cases, golds = payloads()
    cases_dir, gold_dir = write_cases_and_gold(root, list(cases.values()), list(golds.values()))
    return cases, cases_dir, gold_dir


# Run folder A (hand-scored): agent answers per case.
#
# case  agent (24m, 36m)            status   diagnose_from_mri  predict_progression calls
# 9201  CN (CN, CN)                 success  yes                CN
# 9202  MCI (MCI, MCI)              success  yes                MCI, then CN (probing)
# 9203  Uncertain (Unc., Unc.)      success  yes                MCI
# 9204  MCI (MCI, Dementia)         success  yes                MCI
# 9205  MCI (Dementia, Dementia)    success  no                 none
# 9206  -                           failed (step limit)


def _start(case):

    return (RunBuilder(case).tool("check_data_availability").ask().tool("get_clinical_history")
            .tool("get_cognitive_assessments").tool("get_prior_visits").tool("get_mri_features"))


def folder_a_runs(cases):
    return [
        _start(cases["9201"]).tool("diagnose_from_mri").tool("get_biomarkers").progression("CN")
        .submit("CN", "CN", "CN", thinking="Normal cognition overall.").build(),
        _start(cases["9202"]).tool("diagnose_from_mri").tool("get_biomarkers").progression("MCI").progression("CN")
        .submit("MCI", "MCI", "MCI", thinking="This is MCI, not dementia.").build(),
        _start(cases["9203"]).tool("diagnose_from_mri").tool("get_biomarkers").progression("MCI")
        .submit("Uncertain", "Uncertain", "Uncertain").build(),
        _start(cases["9204"]).tool("diagnose_from_mri").tool("get_biomarkers").progression("MCI")
        .submit("MCI", "MCI", "Dementia", thinking="Mild cognitive impairment.").build(),
        _start(cases["9205"]).tool("get_biomarkers").submit("MCI", "Dementia", "Dementia").build(),
        _start(cases["9206"]).build(),
    ]


def write_folder_a(folder, cases):

    write_batch_files(folder)

    for run in folder_a_runs(cases):
        write_run(folder, run)


def invalid_calls_run(case):
    """One episode with every kind of invalid call (hand-scored in the tests).

    step  call
    1     check_data_availability
    2     plain-text turn                 invalid
    3     ask_patient "How is your memory?"
    4     ask_patient " how is your memory? "   (a repeat)
    5     unknown tool                    invalid
    6     get_clinical_history
    7     get_cognitive_assessments + get_mri_features in one turn   invalid
    8     get_cognitive_assessments
    9     get_mri_features with a bad argument                        invalid
    10    get_mri_features -> unavailable
    11    ask_patient without a question  invalid
    12    submit_report rejected          invalid
    13    submit_report accepted
    """


    return (RunBuilder(case).tool("check_data_availability").plain().ask("How is your memory?")
            .ask(" how is your memory? ").unknown().tool("get_clinical_history")
            .multi("get_cognitive_assessments", "get_mri_features").tool("get_cognitive_assessments")
            .bad_arguments("get_mri_features").tool("get_mri_features", status="unavailable")
            .ask_invalid().reject().submit("CN", thinking="Cognitively normal.").build())
