"""Read and check config/evaluation.json, which fixes every analysis choice."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "evaluation.json"


class ConfigError(ValueError):
    """The evaluation config is missing a field or its weights do not add up."""


def _require(config: dict[str, Any], *path: str) -> Any:
    value: Any = config

    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise ConfigError(f"config/evaluation.json: missing {'.'.join(path)}.")
        value = value[key]

    return value


COMMIT = re.compile(r"[0-9a-f]{40}")


def check_equivalent_commits(groups: Any) -> None:
    """equivalent_code_commits: groups of two or more full commit hashes, each with a note; no commit twice."""

    if not isinstance(groups, list):
        raise ConfigError("equivalent_code_commits must be a list of groups.")

    seen: set[str] = set()

    for group in groups:
        commits = group.get("commits") if isinstance(group, dict) else None
        note = group.get("note") if isinstance(group, dict) else None

        if not isinstance(commits, list) or len(commits) < 2 or not all(
                isinstance(commit, str) and COMMIT.fullmatch(commit) for commit in commits):
            raise ConfigError("equivalent_code_commits: each group needs two or more full 40-character commit hashes.")

        if not isinstance(note, str) or not note.strip():
            raise ConfigError("equivalent_code_commits: each group needs a note saying why the commits are equivalent.")

        if seen & set(commits) or len(set(commits)) != len(commits):
            raise ConfigError("equivalent_code_commits: a commit is listed more than once.")

        seen |= set(commits)


SHA256 = re.compile(r"[0-9a-f]{64}")


def check_equivalent_prompts(groups: Any) -> None:
    """equivalent_prompt_sha256: groups of one prompt_sha256 key, two or more SHA-256 hashes and a note; no hash twice."""

    if not isinstance(groups, list):
        raise ConfigError("equivalent_prompt_sha256 must be a list of groups.")

    seen: set[tuple[str, str]] = set()

    for group in groups:
        prompt = group.get("prompt") if isinstance(group, dict) else None
        hashes = group.get("sha256") if isinstance(group, dict) else None
        note = group.get("note") if isinstance(group, dict) else None

        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigError("equivalent_prompt_sha256: each group names its prompt_sha256 key (e.g. patient_prompt).")

        if not isinstance(hashes, list) or len(hashes) < 2 or not all(
                isinstance(value, str) and SHA256.fullmatch(value) for value in hashes):
            raise ConfigError("equivalent_prompt_sha256: each group needs two or more 64-character SHA-256 hashes.")

        if not isinstance(note, str) or not note.strip():
            raise ConfigError("equivalent_prompt_sha256: each group needs a note saying why the prompts are equivalent.")

        keys = {(prompt, value) for value in hashes}

        if seen & keys or len(set(hashes)) != len(hashes):
            raise ConfigError("equivalent_prompt_sha256: a hash is listed more than once.")

        seen |= keys


def check_missing_bundle_records(entries: Any) -> None:
    """accepted_missing_bundle_records: {run_folder, rep, build, note} each; no episode twice."""

    if not isinstance(entries, list):
        raise ConfigError("accepted_missing_bundle_records must be a list.")

    seen = set()

    for entry in entries:
        if not isinstance(entry, dict):
            raise ConfigError("accepted_missing_bundle_records: each entry must be an object.")

        folder, rep, build, note = (entry.get(k) for k in ("run_folder", "rep", "build", "note"))

        if not isinstance(folder, str) or not folder.strip() or "/" in folder:
            raise ConfigError("accepted_missing_bundle_records: run_folder must be a run folder name (no path).")

        if not isinstance(rep, int) or isinstance(rep, bool) or rep < 1:
            raise ConfigError("accepted_missing_bundle_records: rep must be a positive integer.")

        if not isinstance(build, str) or not build.strip():
            raise ConfigError("accepted_missing_bundle_records: build must name the build the case file must match.")

        if not isinstance(note, str) or not note.strip():
            raise ConfigError("accepted_missing_bundle_records: each entry needs a note saying why.")

        if (folder, rep) in seen:
            raise ConfigError("accepted_missing_bundle_records: an episode is listed more than once.")

        seen.add((folder, rep))


def check_config(config: dict[str, Any]) -> dict[str, Any]:
    seed = _require(config, "bootstrap", "seed")
    resamples = _require(config, "bootstrap", "resamples")
    confidence = _require(config, "bootstrap", "confidence")

    if not isinstance(seed, int) or not isinstance(resamples, int) or resamples < 1:
        raise ConfigError("bootstrap.seed and bootstrap.resamples must be integers (resamples >= 1).")

    if not 0 < confidence < 1:
        raise ConfigError("bootstrap.confidence must be between 0 and 1.")

    if _require(config, "scoring", "infra_failures") != "scored_and_listed":
        raise ConfigError("scoring.infra_failures: only scored_and_listed is implemented.")

    if _require(config, "scoring", "l2c_most_likely") != "shown":
        raise ConfigError("scoring.l2c_most_likely: only shown is implemented.")

    if _require(config, "scoring", "paired_comparisons_agent_answer") != "committed":
        raise ConfigError("scoring.paired_comparisons_agent_answer: only committed is implemented.")

    process = _require(config, "process_score")
    hard = process["hard_rules"]
    total = (
        hard["points_each"] * len(hard["rules"])
        + process["path_similarity"]["points"]
        + process["evidence"]["points"]
        + process["evidence"]["patient_question_points"]
        + process["efficiency"]["points"]
    )

    if total != process["total"]:
        raise ConfigError(f"process_score weights add up to {total}, not {process['total']}.")

    tiered = [tool for tools in process["tiers"].values() for tool in tools]

    if len(tiered) != len(set(tiered)):
        raise ConfigError("process_score.tiers: a tool is in more than one tier.")

    check_equivalent_commits(config.get("equivalent_code_commits", []))
    check_equivalent_prompts(config.get("equivalent_prompt_sha256", []))
    check_missing_bundle_records(config.get("accepted_missing_bundle_records", []))

    return config


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    path = Path(path)

    if not path.is_file():
        raise ConfigError(f"Evaluation config not found: {path}")

    return check_config(json.loads(path.read_text(encoding="utf-8")))


def tier_of(config: dict[str, Any]) -> dict[str, int]:
    return {
        tool: int(tier)
        for tier, tools in config["process_score"]["tiers"].items()
        for tool in tools
    }
