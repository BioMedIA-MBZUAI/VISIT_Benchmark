"""Section 6: evaluation_summary.md from the summary.

The Markdown holds what the JSON holds, as tables; no case ID and no trace
text. check_per_case_path is the rule for the per-case files other scripts
write (scripts/converter_table.py): outside the repository, under a name
ending in _DO_NOT_SHARE.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.evaluation.stats import STATES
from scripts.leakage_audit import markdown_table


PER_CASE_SUFFIX = "_DO_NOT_SHARE.csv"


class PerCasePathError(ValueError):
    """The per-case file would be inside the repository or misnamed."""


def check_per_case_path(path: Path, project_root: Path) -> Path:
    resolved = Path(path).expanduser().resolve()

    if not resolved.name.endswith(PER_CASE_SUFFIX):
        raise PerCasePathError(f"The per-case file name must end in {PER_CASE_SUFFIX}.")

    root = Path(project_root).resolve()

    if resolved == root or root in resolved.parents:
        raise PerCasePathError("The per-case file holds case IDs and answers: write it outside the repository.")

    return resolved


# --- formatting -------------------------------------------------------------------


def num(value: Any, places: int = 4) -> str:
    if value is None:
        return "-"

    if isinstance(value, float):
        return f"{value:.{places}f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))

    return str(value)


def with_ci(block: dict[str, Any], key: str) -> str:
    value = block.get(key)
    ci = (block.get("ci") or {}).get(key)

    if ci and ci[0] is not None:
        return f"{num(value)} [{num(ci[0], 3)}, {num(ci[1], 3)}]"

    return num(value)


def metric_row(label: list[Any], block: dict[str, Any]) -> list[Any]:
    return [*label, block.get("evaluated"), block.get("no_prediction"), with_ci(block, "accuracy"),
            with_ci(block, "macro_f1") if "macro_f1" in block else "-"]


METRIC_HEADERS = ["Evaluated", "No prediction", "Accuracy [95% CI]", "Macro-F1 [95% CI]"]


def confusion_lines(block: dict[str, Any], rows: tuple[str, ...] = STATES) -> list[str]:
    matrix = block.get("confusion_matrix") or {}
    columns = list(next(iter(matrix.values())).keys()) if matrix else list(rows)
    return markdown_table(["Gold \\ answer", *columns],
                          [[gold, *(matrix.get(gold, {}).get(c, 0) for c in columns)] for gold in rows if gold in matrix])


def counts_text(counts: dict[str, Any]) -> str:
    return ", ".join(f"{key}: {num(value)}" for key, value in counts.items()) or "none"


def paired_row(label: str, block: dict[str, Any]) -> list[Any]:
    return [label, block["pairs"], block["both_right"], block["rescue_agent_right_tool_wrong"],
            block["harm_agent_wrong_tool_right"], block["both_wrong_same_answer"],
            block["both_wrong_different_answer"], num(block["agreement"]), num(block["mcnemar"]["p_value"])]


PAIRED_HEADERS = ["Comparison", "Pairs", "Both right", "Rescue (agent right, other wrong)",
                  "Harm (agent wrong, other right)", "Both wrong, same", "Both wrong, different", "Agreement",
                  "McNemar p (exact)"]


# --- sections -----------------------------------------------------------------------


def _folders(summary: dict[str, Any]) -> list[str]:
    rows = []

    for folder in summary["run_folders"]:
        s = folder["settings"]
        total = folder["coverage"]["total"]
        rows.append([
            folder["label"], s.get("model"), s.get("backend"),
            ", ".join(c[:12] for c in folder["code_commit"]) if isinstance(folder["code_commit"], list)
            else num(str(folder["code_commit"] or "")[:12]),
            s.get("mask"), s.get("mri_labels"), s.get("progression_dx_history"), s.get("physician_think"),
            f"{num(folder['sampling_values']['physician']['temperature'])}/"
            f"{num(folder['sampling_values']['patient']['temperature'])}",
            ", ".join(map(str, s["seed_base"])) if isinstance(s.get("seed_base"), list) else s.get("seed_base"),
            total["cases"], total["scored"], total["success"], total["failed"], total["missing"],
            total["infra_failure"],
        ])

    lines = ["## Run folders", ""]
    lines += markdown_table(["Folder", "Model", "Backend", "Code commit", "Mask", "MRI labels", "L2C history", "Think",
                             "Temp. physician/patient", "Seed base", "Cases", "Scored", "Success", "Failed",
                             "Missing", "Infra failures"], rows)

    for folder in summary["run_folders"]:
        coverage = folder["coverage"]
        lines += [f"### Coverage per group: {folder['label']}", ""]
        lines += markdown_table(
            ["Group", "Cases", "With run", "Missing", "Scored", "Success", "Failed", "Infra failure"],
            [[g, r["cases"], r["with_run"], r["missing"], r["scored"], r["success"], r["failed"], r["infra_failure"]]
             for g, r in coverage["by_group"].items()],
        )
        lines += [f"- incomplete rep folders: {coverage['incomplete_rep_folders']}; infra_failures.json entries: "
                  f"{coverage['infra_failures_listed']}; episodes without a case file: "
                  f"{coverage['episodes_without_case_file']}; repeats: {coverage['repeats']}"]


        if coverage.get("accepted_missing_bundle_records"):
            lines.append("- episodes with an empty L2C-FNN bundle record accepted "
                         "(config/evaluation.json accepted_missing_bundle_records): "
                         f"{coverage['accepted_missing_bundle_records']}")

        if isinstance(folder["code_commit"], list):
            lines.append("- code commits counted as one setting (config/evaluation.json equivalent_code_commits): "
                         + ", ".join(c[:12] for c in folder["code_commit"]))

        lines.append("")

    return lines


def _recall_lines(block: dict[str, Any]) -> list[str]:
    return markdown_table(["Gold group", "Cases", "Correct (recall)"],
                          [[g, r["cases"], r["correct"]] for g, r in block["by_group"].items()])


def _conversion_row(label: str, conversion: dict[str, Any]) -> list[Any]:
    c = conversion["primary"]
    return [label, c["converters"], c["stable"], with_ci(c, "sensitivity"), with_ci(c, "specificity")]


CONVERSION_HEADERS = ["", "Converters", "Stable", "Sensitivity [95% CI]", "Specificity [95% CI]"]


def _tool_accuracy(summary: dict[str, Any]) -> list[str]:
    tools = summary["tool_accuracy"]
    mri = tools["mri_model"]
    lines = [
        "## 3. Tool accuracy (models alone, no agent)", "",
        "### MRI model (diagnose_from_mri, Qiu et al. 2022)", "",
        f"- cases {mri['cases']}: available {mri['available']}, unavailable {mri['unavailable']}, "
        f"built without results {mri['not_built']}",
        "",
    ]
    lines += markdown_table(["Labels", *METRIC_HEADERS], [metric_row(["nc_mci_de (3 classes)"], mri["nc_mci_de"])])
    lines += _recall_lines(mri["nc_mci_de"])

    for key, setting in tools["by_setting"].items():
        l2c = setting["l2c_fnn"]
        lines += [
            f"### Progression model (predict_progression, L2C-FNN): {key}", "",
            f"- bundle: {', '.join(l2c['bundle_ids']) or 'none'}. {l2c['note']}",
            f"- input variant {l2c['input_variant']}; most_likely {l2c['most_likely']}",
            f"- available {l2c['available']}, unavailable {l2c['unavailable']}", "",
        ]
        rows, conversions = [], []

        for name, entry in l2c["inputs"].items():
            for month in ("24m", "36m"):
                rows.append(metric_row([entry["label"], month], entry[month]["all"]))

            conversions.append(_conversion_row(entry["label"], entry["mci_conversion_24m"]))

        lines += markdown_table(["Input current_state", "Month", *METRIC_HEADERS], rows)
        lines += ["MCI conversion at 24 months (MCI index cases):", ""]
        lines += markdown_table(CONVERSION_HEADERS, conversions)

    return lines


def _agent(folder: dict[str, Any]) -> list[str]:
    agent = folder["agent_accuracy"]
    current = agent["current_state"]
    primary = current["primary"]
    kappa = current["quadratic_weighted_kappa"]
    progression = agent["progression"]
    lines = [f"## 4. Agent accuracy: {folder['label']}", "", f"Episodes: {agent['episodes']}. {current['rule']}.", "",
             "### Current state", ""]
    lines += markdown_table(["View", *METRIC_HEADERS], [metric_row(["failed and Uncertain wrong"], primary)])
    lines += _recall_lines(primary)
    lines += ["Confusion matrix (rows gold, columns answer):", ""] + confusion_lines(primary)
    lines += [
        f"- quadratic weighted kappa (committed answers, n {kappa['n']}): {num(kappa['value'])} "
        f"[{num(kappa['ci'][0], 3)}, {num(kappa['ci'][1], 3)}]",
        f"- errors skipping a level (CN <-> Dementia): {current['skip_level_errors']['cn_dementia']} of "
        f"{current['skip_level_errors']['committed_errors']} committed errors",
        "",
        "### Progression (agent)", "", f"{progression['rule']}.", "",
    ]
    correct = progression["correct_state_only"]
    lines += markdown_table(["Month", "Subset", *METRIC_HEADERS], [
        metric_row(["24m", "all"], progression["24m"]["all"]),
        metric_row(["36m", "all"], progression["36m"]["all"]),
        metric_row(["24m", f"correct current state ({correct['episodes']})"], correct["24m"]["all"]),
    ])
    lines += ["MCI conversion at 24 months:", ""]
    lines += markdown_table(CONVERSION_HEADERS, [_conversion_row("agent", progression["mci_conversion_24m"])])
    tools = agent["agent_vs_tools"]
    mri = tools["mri_model"]
    l2c = tools["l2c_fnn"]
    lines += ["### Agent vs tools", "",
              f"Agent answers compared: {tools['agent_answers_compared']}; left out: {counts_text(tools['left_out'])}.", ""]
    lines += markdown_table(PAIRED_HEADERS, [paired_row(f"MRI model ({mri['labels']}), all", mri["all"])])
    lines += [
        *(f"- submitted progression_{m} equals the last predict_progression call's most_likely: "
          f"{l2c[m]['submitted_equals_last_call_most_likely']['equal']} of "
          f"{l2c[m]['submitted_equals_last_call_most_likely']['episodes']}" for m in ("24m", "36m")),
        "",
    ]
    return lines


def _comparison(summary: dict[str, Any]) -> list[str]:
    comparison = summary.get("comparison")

    if not comparison:
        return []

    lines = ["## 4.6 Comparison of run folders", "", f"Shared episodes: {comparison['shared_episodes']}. "
             f"{comparison['rule']}.", ""]
    rows = []

    for pair, targets in comparison["pairwise"].items():
        for target, entry in targets.items():
            only = [v for k, v in entry.items() if k.endswith("_right_only")]
            rows.append([pair, target, entry["pairs"], *only, num(entry["mcnemar"]["p_value"])])

    lines += markdown_table(["Pair", "Target", "Pairs", "First right only", "Second right only", "McNemar p (exact)"],
                            rows)
    return lines


def _process_and_interview(summary: dict[str, Any]) -> list[str]:
    rows = []

    for folder in summary["run_folders"]:
        total = folder["process_score"]["all_episodes"]["all"]
        interview = folder["trace_evaluation"]["patient_interview"]["all"]
        found = folder["trace_evaluation"]["evidence_coverage"]["all_required_retrieved"]
        mean = total["total"]
        rows.append([folder["label"], total["episodes"],
                     f"{num(mean['mean'])} [{num(mean['mean_ci'][0], 3)}, {num(mean['mean_ci'][1], 3)}]",
                     f"{interview['ask_before_data']['count']} ({num(interview['ask_before_data']['share'])})",
                     num(interview["distinct_questions_mean"]),
                     f"{found['episodes']} of {found['of']} ({num(found['share'])})"])

    lines = ["## 5. Process", ""]
    lines += markdown_table(["Folder", "Episodes", "Process score, mean of 100 [95% CI]",
                             "Ask % (asked before any data tool)", "Q (distinct patient questions, mean)",
                             "Evid. % (every required tool retrieved)"], rows)

    if summary["run_folders"]:
        first = summary["run_folders"][0]["trace_evaluation"]
        lines += [f"- Ask %: {first['patient_interview']['rules']['ask_before_data']}",
                  f"- Q: {first['patient_interview']['rules']['distinct_questions']}",
                  f"- Evid. %: {first['evidence_coverage']['all_required_retrieved']['rule']}",
                  "- the process score's weights and rules: config/evaluation.json process_score", ""]

    return lines


def _scorer_lines(summary: dict[str, Any]) -> list[str]:
    """The scorer's own commit (scripts.evaluate.scorer_code); nothing when the summary has none."""

    if "scorer_commit" not in summary:
        return []

    state = {True: "with uncommitted changes", False: "clean", None: "unknown"}[summary["scorer_uncommitted"]]
    return [f"- scorer code: commit {(summary['scorer_commit'] or '-')[:12]} ({state})"]


def summary_markdown(summary: dict[str, Any]) -> str:
    boot = summary["config"]["bootstrap"]
    lines = [
        "# Evaluation summary (counts and summary metrics only)", "",
        f"- cases {summary['cases']}, with gold {summary['cases_with_gold']}; shared across folders: "
        f"{summary['shared']['episodes']} episodes ({summary['shared']['cases']} cases)",
        f"- bootstrap: seed {boot['seed']}, {boot['resamples']} resamples over cases, {boot['confidence']} percentile CIs",
        *_scorer_lines(summary),
        "- failed episodes and Uncertain answers count as wrong; oracle = uses information the agent never gets",
        "",
    ]
    lines += _folders(summary)
    lines += _tool_accuracy(summary)

    for folder in summary["run_folders"]:
        lines += _agent(folder)

    lines += _comparison(summary)
    lines += _process_and_interview(summary)
    return "\n".join(lines) + "\n"
