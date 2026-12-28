"""Section 4: the agent's answers per run folder, against gold and the
tools; and the comparison of several run folders."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any

from scripts.evaluation.blocks import mci_conversion, paired, progression_block, scored_block
from scripts.evaluation.inputs import Context
from scripts.evaluation.runs import RunFolder
from scripts.evaluation.stats import STATES, mcnemar_exact, quadratic_weighted_kappa, share
from scripts.evaluation.tool_accuracy import setting_key
from scripts.evaluation.trace_parse import ParsedEpisode, parse, progression_calls
from adni_agent.mri_model import MRI_LABELS
from adni_agent.progression_model import FORECAST_MONTHS


EXTRA_COLUMNS = ("Uncertain", "failed")


def _answer(report: dict[str, Any] | None, field: str) -> str:
    if report is None:
        return "failed"

    value = report.get(field)
    return value if value in (*STATES, "Uncertain") else "failed"


def _committed(value: Any) -> Any:
    return value if value in STATES else None


def episode_records(
    context: Context,
    folder: RunFolder,
    case_records: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], ParsedEpisode]]:
    """Per scored episode: the case record plus the agent's answers and the
    model-tool answers for them."""

    records, parsed_by_key = [], {}

    for episode in context.scored(folder):
        parsed = parse(episode)
        parsed_by_key[episode.key] = parsed
        record = dict(case_records[episode.case_id])
        report = episode.report
        state = _answer(report, "cognitive_state")
        calls = progression_calls(parsed)
        record.update({
            "rep": episode.rep,
            "status": "success" if episode.success else "failed",
            "infra_failure": episode.infra_failure,
            "agent_state": state,
            "agent_state_committed": _committed(state),
            "progression_calls": calls,
        })

        for month in FORECAST_MONTHS:
            answer = _answer(report, f"progression_{month}m")
            record[f"agent_{month}"] = answer
            record[f"agent_{month}_committed"] = _committed(answer)
            record[f"last_call_{month}"] = calls[-1][f"most_likely_{month}"] if calls else None

        records.append(record)

    return records, parsed_by_key


def _current_state(context: Context, records: list[dict[str, Any]]) -> dict[str, Any]:
    with_gold = [r for r in records if r["gold_state"]]
    committed = [r for r in with_gold if r["agent_state_committed"]]
    pairs = [(r["gold_state"], r["agent_state"]) for r in committed]
    kappa = quadratic_weighted_kappa(pairs)
    kappa_ci = context.bootstrap.interval(
        committed, lambda rows: {"qwk": quadratic_weighted_kappa([(r["gold_state"], r["agent_state"]) for r in rows])},
        ["qwk"],
    )["qwk"] if committed else {"ci_low": None, "ci_high": None}
    errors = [(g, p) for g, p in pairs if g != p]
    skip = sum({g, p} == {"CN", "Dementia"} for g, p in errors)
    return {
        "primary": scored_block(context.bootstrap, records, "gold_state", "agent_state", extra_columns=EXTRA_COLUMNS,
                                confusion_matrix=True, by_group=True),
        "rule": "failed and Uncertain count as wrong",
        "quadratic_weighted_kappa": {
            "n": len(committed), "value": None if kappa is None else round(kappa, 4),
            "ci": [kappa_ci["ci_low"], kappa_ci["ci_high"]], "on": "committed answers",
        },
        "skip_level_errors": {"committed_errors": len(errors), "cn_dementia": skip, "share": share(skip, len(errors))},
    }


def _progression(context: Context, records: list[dict[str, Any]]) -> dict[str, Any]:
    rule = context.config["scoring"]["mci_conversion"]
    return {
        **{f"{m}m": progression_block(context.bootstrap, records, m, f"agent_{m}") for m in FORECAST_MONTHS},
        "mci_conversion_24m": mci_conversion(context.bootstrap, records, "agent_24", rule),
    }


def _agent_vs(records: list[dict[str, Any]], gold: str, agent: str, tool: str,
              states: tuple[str, ...] = STATES) -> dict[str, Any]:
    result = paired(records, gold, agent, tool, states)
    return {
        "pairs": result["pairs"],
        "both_right": result["both_right"],
        "rescue_agent_right_tool_wrong": result["first_right_second_wrong"],
        "harm_agent_wrong_tool_right": result["first_wrong_second_right"],
        "both_wrong_same_answer": result["both_wrong_same_answer"],
        "both_wrong_different_answer": result["both_wrong_different_answer"],
        "agreement": result["agreement"],
        "mcnemar": result["mcnemar"],
    }


def _vs_l2c(records: list[dict[str, Any]]) -> dict[str, Any]:
    """How often the submitted forecast is the last predict_progression call's most_likely."""

    callers = [r for r in records if r["progression_calls"]]
    out: dict[str, Any] = {}

    for month in FORECAST_MONTHS:
        with_call = [r for r in callers if r[f"agent_{month}_committed"] and r[f"last_call_{month}"]]
        same = sum(r[f"agent_{month}"] == r[f"last_call_{month}"] for r in with_call)
        out[f"{month}m"] = {
            "submitted_equals_last_call_most_likely": {"episodes": len(with_call), "equal": same,
                                                       "share": share(same, len(with_call))},
        }

    return out


def agent_accuracy(context: Context, folder: RunFolder, records: list[dict[str, Any]]) -> dict[str, Any]:
    correct_state = [r for r in records if r["gold_state"] and r["agent_state"] == r["gold_state"]]
    return {
        "episodes": len(records),
        "setting": setting_key(folder.settings),
        "current_state": _current_state(context, records),
        "progression": {
            **_progression(context, records),
            "rule": "scored whether or not the current state was right; failed and Uncertain are wrong",
            "correct_state_only": {
                "episodes": len(correct_state),
                "24m": {"all": scored_block(context.bootstrap, correct_state, "dx_24", "agent_24")},
            },
        },
        "agent_vs_tools": {
            "agent_answers_compared": "vs tools: committed (CN, MCI, Dementia), failed and Uncertain left out",
            "left_out": dict(Counter(r["agent_state"] for r in records if not r["agent_state_committed"])),
            "mri_model": {
                "labels": MRI_LABELS,
                "all": _agent_vs(records, "gold_state", "agent_state_committed", "mri_3"),
            },
            "l2c_fnn": _vs_l2c(records),
        },
    }


# --- several run folders --------------------------------------------------------


COMPARED = (("current_state", "gold_state", "agent_state"), ("progression_24m", "dx_24", "agent_24"))


def compare_folders(
    folders: list[RunFolder],
    records_by_folder: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Pairwise exact McNemar on the shared (case, rep): the current state and
    the 24-month forecast."""

    keyed = {label: {(r["case_id"], r["rep"]): r for r in rows} for label, rows in records_by_folder.items()}
    shared = set.intersection(*(set(k) for k in keyed.values())) if keyed else set()
    pairs = {}

    for a, b in combinations([folder.label for folder in folders], 2):
        entry = {}

        for name, gold, field in COMPARED:
            rows = [(keyed[a][k], keyed[b][k]) for k in sorted(shared) if keyed[a][k][gold]]
            a_only = sum(x[field] == x[gold] and y[field] != y[gold] for x, y in rows)
            b_only = sum(x[field] != x[gold] and y[field] == y[gold] for x, y in rows)
            entry[name] = {"pairs": len(rows), f"{a}_right_only": a_only, f"{b}_right_only": b_only,
                           "mcnemar": mcnemar_exact(a_only, b_only)}

        pairs[f"{a} vs {b}"] = entry

    return {
        "shared_episodes": len(shared),
        "rule": "failed and Uncertain are wrong; shared = (case, rep) scored in every folder",
        "pairwise": pairs,
    }
