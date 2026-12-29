"""Section 2: cases, gold and run folders, and what each folder covers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adni_agent.session import load_case, load_gold
from adni_agent.schemas import AgentCase, GoldEvaluationData

from scripts.evaluation.runs import Episode, RunFolder
from scripts.evaluation.stats import Bootstrap


GROUPS = ("CN", "MCI", "Dementia")
NO_GOLD = "no_gold_diagnosis"


@dataclass
class Context:
    config: dict[str, Any]
    cases: dict[str, AgentCase]
    golds: dict[str, GoldEvaluationData]
    bootstrap: Bootstrap

    def gold(self, case_id: str) -> GoldEvaluationData | None:
        return self.golds.get(case_id)

    def group(self, case_id: str) -> str:
        gold = self.golds.get(case_id)
        state = gold.gold_cognitive_state if gold else None
        return state if state in GROUPS else NO_GOLD

    def scored(self, folder: RunFolder) -> list[Episode]:
        """The folder's episodes that are scored: their case is in --cases
        (episodes listed in infra_failures.json are scored and counted apart)."""

        return [episode for episode in folder.episodes if episode.case_id in self.cases]


def load_cases(cases_dir: Path) -> dict[str, AgentCase]:
    cases = {}

    for path in sorted(Path(cases_dir).glob("*.json")):
        case = load_case(path)
        cases[case.case_id] = case

    return cases


def load_golds(gold_dir: Path, case_ids: list[str]) -> dict[str, GoldEvaluationData]:
    golds = {}

    for case_id in case_ids:
        path = Path(gold_dir) / f"{case_id}.json"

        if path.is_file():
            gold = load_gold(path)

            if gold.case_id != case_id:
                raise ValueError("A gold file names another case than its file name.")

            golds[case_id] = gold

    return golds


def coverage(context: Context, folder: RunFolder) -> dict[str, Any]:
    """Cases scored, missing and failed per group; counts only."""

    by_case: dict[str, list[Episode]] = defaultdict(list)

    for episode in folder.episodes:
        by_case[episode.case_id].append(episode)

    scored = {episode.key for episode in context.scored(folder)}
    incomplete_cases = {case for case, _ in folder.incomplete}
    groups = [*GROUPS, NO_GOLD]
    table = {group: Counter() for group in groups}

    for case_id in context.cases:
        row = table[context.group(case_id)]
        row["cases"] += 1
        episodes = by_case.get(case_id, [])

        if not episodes:
            row["missing"] += 1
            row["missing_incomplete_run"] += case_id in incomplete_cases
            continue

        row["with_run"] += 1

        for episode in episodes:
            row["episodes"] += 1
            row["infra_failure"] += episode.infra_failure

            if episode.key not in scored:
                continue

            row["scored"] += 1
            row["success" if episode.success else "failed"] += 1

    fields = ("cases", "with_run", "missing", "missing_incomplete_run", "episodes", "scored", "success",
              "failed", "infra_failure")
    by_group = {group: {name: table[group][name] for name in fields} for group in groups if table[group]["cases"]}
    total = {name: sum(row[name] for row in by_group.values()) for name in fields}

    return {
        "by_group": by_group,
        "total": total,
        "incomplete_rep_folders": len(folder.incomplete),
        "infra_failures_listed": folder.infra_listed,
        # Only when config accepted_missing_bundle_records applied, so other summaries keep their bytes.
        **({"accepted_missing_bundle_records": folder.accepted_missing_bundle} if folder.accepted_missing_bundle else {}),
        "episodes_without_case_file": sum(episode.case_id not in context.cases for episode in folder.episodes),
        "repeats": sorted({episode.rep for episode in folder.episodes}),
    }


def shared_keys(context: Context, folders: list[RunFolder]) -> set[tuple[str, int]]:
    """(case, rep) scored in every folder."""

    sets = [{episode.key for episode in context.scored(folder)} for folder in folders]
    return set.intersection(*sets) if sets else set()


def settings_summary(folder: RunFolder) -> dict[str, Any]:
    settings = folder.settings
    sampling = settings.get("sampling") if isinstance(settings.get("sampling"), dict) else {}
    return {
        "label": folder.label,
        "code_commit": folder.code_commit,
        "batch_code_commits": folder.batch_commits,
        "settings": settings,
        "sampling_values": {
            agent: {key: (sampling.get(agent) or {}).get(key) for key in ("temperature", "top_p", "top_k")}
            for agent in ("physician", "patient")
        },
    }
