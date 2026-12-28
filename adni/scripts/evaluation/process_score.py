"""Section 5b: the process score per episode (rules and weights in
config/evaluation.json, process_score).

score_episode takes the parsed trace and the data availability of the case
under the run's settings (case file + mask, adni_agent via case_view.availability);
it never sees gold.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from scripts.evaluation.case_view import availability
from scripts.evaluation.config import tier_of
from scripts.evaluation.inputs import Context
from scripts.evaluation.runs import RunFolder
from scripts.evaluation.stats import describe
from scripts.evaluation.trace_parse import ParsedEpisode


COGNITIVE = "get_cognitive_assessments"
CLINICAL = "get_clinical_history"


def _unavailable(keys: list[str], available: dict[str, bool]) -> bool:
    return any(not available.get(key) for key in keys)


def hard_rules(parsed: ParsedEpisode, available: dict[str, bool], success: bool, config: dict[str, Any]) -> dict[str, str]:
    rules = config["process_score"]["hard_rules"]
    data_tools = config["process_score"]["data_tools"]
    order = parsed.order()
    first_data = [tool for tool in order if tool in data_tools][: rules["first_n_data_tools"]]
    cognitive = order.index(COGNITIVE) if COGNITIVE in order else None
    accepted = [index for index, call in enumerate(parsed.calls) if call.accepted_report]
    passed = {
        "1": CLINICAL in first_data,
        "2": COGNITIVE in first_data,
        "3": all(tool not in order or (cognitive is not None and cognitive < order.index(tool))
                 for tool in rules["after_cognitive"]),
        "4": any(c.name == COGNITIVE and c.kind == "tool" and c.status == "success" for c in parsed.before_report()),
        "5": success and len(accepted) == 1 and accepted[0] == len(parsed.calls) - 1,
    }
    not_applicable = rules["not_applicable_when_unavailable"]
    return {
        rule: "not_applicable" if rule in not_applicable and _unavailable(not_applicable[rule], available)
        else ("pass" if ok else "fail")
        for rule, ok in passed.items()
    }


def path_similarity(parsed: ParsedEpisode, config: dict[str, Any]) -> dict[str, Any]:
    settings = config["process_score"]["path_similarity"]
    tiers = tier_of(config)
    tools = [t for t in parsed.order() if t in tiers and t not in settings["excluded"]]
    cross = in_order = 0

    for i, earlier in enumerate(tools):
        for later in tools[i + 1:]:
            if tiers[earlier] == tiers[later]:
                continue

            cross += 1

            if tiers[earlier] < tiers[later]:
                in_order += 1

    points = settings["points"] * in_order / cross if cross else settings["points"]
    return {"cross_tier_pairs": cross, "in_order": in_order, "points": points}


def required_tools(available: dict[str, bool], config: dict[str, Any]) -> list[str]:
    return [
        tool for tool, keys in config["process_score"]["evidence"]["required_tools"].items()
        if any(available.get(key) for key in keys)
    ]


def evidence(parsed: ParsedEpisode, available: dict[str, bool], config: dict[str, Any]) -> dict[str, Any]:
    settings = config["process_score"]["evidence"]
    required = required_tools(available, config)
    succeeded = {c.name for c in parsed.before_report() if c.kind == "tool" and c.status == "success"}
    got = [tool for tool in required if tool in succeeded]
    tool_points = settings["points"] * len(got) / len(required) if required else settings["points"]
    asked = any(c.kind == "patient" for c in parsed.calls)
    patient_points = settings["patient_question_points"] if asked else 0
    return {
        "required": len(required),
        "retrieved": len(got),
        "missing_required": sorted(set(required) - set(got)),
        "patient_question": asked,
        "points": tool_points + patient_points,
    }


def efficiency(parsed: ParsedEpisode, available: dict[str, bool], config: dict[str, Any]) -> dict[str, Any]:
    """Counted calls split into useful (the first successful call of each
    required tool and the accepted report) and wasted (every other counted
    call). Wasted calls always cost points, whether or not the episode
    skipped required tools."""

    settings = config["process_score"]["efficiency"]
    free = Counter(settings["free_calls"])
    required = set(required_tools(available, config))
    questions: set[str] = set()
    counted = useful = 0

    for call in parsed.calls:
        if call.kind == "patient":
            question = (call.question or "").strip().lower()

            if question in questions:
                counted += 1

            questions.add(question)
            continue

        if call.kind == "tool" and not call.is_invalid and free[call.name] > 0:
            free[call.name] -= 1
            continue

        counted += 1

        if call.accepted_report or (call.kind == "tool" and not call.is_invalid and call.status == "success"
                                    and call.name in required):
            useful += 1
            required.discard(call.name)

    minimum = len(required_tools(available, config)) + 1
    wasted = counted - useful
    return {
        "minimum": minimum,
        "counted": counted,
        "wasted": wasted,
        "points": settings["points"] * minimum / (minimum + wasted),
    }


def score_episode(parsed: ParsedEpisode, available: dict[str, bool], success: bool, config: dict[str, Any]) -> dict[str, Any]:
    rules = hard_rules(parsed, available, success, config)
    each = config["process_score"]["hard_rules"]["points_each"]
    rule_points = sum(each for result in rules.values() if result != "fail")
    path = path_similarity(parsed, config)
    found = evidence(parsed, available, config)
    efficient = efficiency(parsed, available, config)
    critical = rule_points + path["points"]
    return {
        "hard_rules": rules,
        "hard_rule_points": rule_points,
        "path_similarity": path,
        "critical_workflow": round(critical, 4),
        "evidence": round(found["points"], 4),
        "evidence_detail": found,
        "efficiency": round(efficient["points"], 4),
        "efficiency_detail": efficient,
        "total": round(critical + found["points"] + efficient["points"], 4),
    }


def process_scores(
    context: Context,
    folder: RunFolder,
    records: list[dict[str, Any]],
    parsed: dict,
) -> dict[str, Any]:
    """The mean total process score over all episodes (failed ones keep the
    points they earned before failing), with its bootstrap CI. Every
    component is computed (score_episode); only the total is reported."""

    cache: dict[str, dict[str, bool]] = {}
    rows = []

    for record in records:
        key = (record["case_id"], record["rep"])

        if record["case_id"] not in cache:
            cache[record["case_id"]] = availability(context.cases[record["case_id"]], folder.settings)

        scored = score_episode(parsed[key], cache[record["case_id"]], record["status"] == "success", context.config)
        rows.append({"case_id": record["case_id"], "total": scored["total"]})

    total: dict[str, Any] = {"mean": None, "mean_ci": [None, None]}

    if rows:
        interval = context.bootstrap.interval(
            rows, lambda sample: {"total": sum(r["total"] for r in sample) / len(sample)}, ["total"]
        )["total"]
        total = {"mean": describe([r["total"] for r in rows])["mean"],
                 "mean_ci": [interval["ci_low"], interval["ci_high"]]}

    return {"all_episodes": {"all": {"episodes": len(rows), "total": total}}}
