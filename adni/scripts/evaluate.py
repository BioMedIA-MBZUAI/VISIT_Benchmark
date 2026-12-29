#!/usr/bin/env python3
"""Score run folders against gold: what the paper reports (tool accuracy,
agent accuracy, Ask %, Q, Evid. % and the process score). Counts and summary
metrics only.

    python -m scripts.evaluate --runs <run folder> [<run folder> ...] \\
        --cases <build>/adni_cases --gold <build>/adni_gold --out <dir>

One run folder per setting (scripts/run_batch.py layout:
<folder>/<case>/rep<r>/local_*.json). A folder whose episodes differ in any
setting listed in config/evaluation.json (run_settings_compared) is refused,
with the differences. Every analysis choice (bootstrap seed and resamples,
how failed and Uncertain count, process-score weights) is in
config/evaluation.json.

Writes <out>/evaluation_summary.json and <out>/evaluation_summary.md: no case
ID, no text from a trace, no trace_detail (removed as each run is read).

The summary records the scorer's own code: scorer_commit (HEAD of this
checkout) and scorer_uncommitted (tracked files changed, or untracked code or
config files, as adni_agent.run_metadata decides for runs); null outside a git
checkout.

This script reads gold. Nothing on the episode path imports it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation.agent_accuracy import agent_accuracy, compare_folders, episode_records
from scripts.evaluation.config import ConfigError, DEFAULT_CONFIG, load_config
from scripts.evaluation.inputs import Context, coverage, load_cases, load_golds, settings_summary, shared_keys
from scripts.evaluation.runs import RunFolder, RunFolderError, load_run_folders
from scripts.evaluation.stats import Bootstrap
from scripts.evaluation.process_score import process_scores
from scripts.evaluation.report import summary_markdown
from scripts.evaluation.traces import trace_evaluation
from scripts.evaluation.tool_accuracy import setting_key, tool_accuracy
from adni_agent.run_metadata import code_state, untracked_code_files


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run folders, one per setting.")
    parser.add_argument("--cases", type=Path, required=True, help="The build's adni_cases folder.")
    parser.add_argument("--gold", type=Path, required=True, help="The build's adni_gold folder.")
    parser.add_argument("--out", type=Path, required=True, help="Folder for evaluation_summary.json and .md.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Default: %(default)s.")
    return parser


def scorer_code(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """The scorer's own code: HEAD of its checkout, and whether it differs from it
    (adni_agent.run_metadata's rule for runs). Both null outside a git checkout."""

    commit, changed = code_state(root)
    untracked = untracked_code_files(root)

    if commit is None or changed is None or untracked is None:
        return {"scorer_commit": None, "scorer_uncommitted": None}

    return {"scorer_commit": commit, "scorer_uncommitted": changed != 0 or untracked != []}


def evaluate(context: Context, folders: list[RunFolder]) -> dict[str, Any]:
    """The summary."""

    shared = shared_keys(context, folders)
    tools, case_records = tool_accuracy(context, [folder.settings for folder in folders])
    summary: dict[str, Any] = {
        "config": {
            "bootstrap": context.config["bootstrap"],
            "scoring": context.config["scoring"],
        },
        "cases": len(context.cases),
        "cases_with_gold": len(context.golds),
        "run_folders": [],
        "shared": {"episodes": len(shared), "cases": len({case for case, _ in shared})},
        "tool_accuracy": tools,
    }
    records_by_folder: dict[str, list[dict[str, Any]]] = {}

    for folder in folders:
        records, parsed = episode_records(context, folder, case_records[setting_key(folder.settings)])
        records_by_folder[folder.label] = records
        summary["run_folders"].append({
            **settings_summary(folder),
            "coverage": coverage(context, folder),
            "agent_accuracy": agent_accuracy(context, folder, records),
            "trace_evaluation": trace_evaluation(context, folder, records, parsed),
            "process_score": process_scores(context, folder, records, parsed),
        })

    if len(folders) > 1:
        summary["comparison"] = compare_folders(folders, records_by_folder)

    return summary


def main(arguments: list[str] | None = None) -> int:
    parsed = build_argument_parser().parse_args(arguments)

    try:
        config = load_config(parsed.config)
        cases = load_cases(parsed.cases)
        golds = load_golds(parsed.gold, list(cases))
        folders = load_run_folders(parsed.runs, config["run_settings_compared"],
                                   config.get("equivalent_code_commits", []),
                                   missing_bundle=config.get("accepted_missing_bundle_records", []),
                                   equivalent_prompts=config.get("equivalent_prompt_sha256", []))
    except (ConfigError, RunFolderError) as error:
        print(f"Refusing to run: {error}", file=sys.stderr)
        return 2

    context = Context(
        config=config,
        cases=cases,
        golds=golds,
        bootstrap=Bootstrap(
            config["bootstrap"]["seed"], config["bootstrap"]["resamples"], config["bootstrap"]["confidence"]
        ),
    )
    summary = evaluate(context, folders)
    summary = {**scorer_code(), **summary}
    parsed.out.mkdir(parents=True, exist_ok=True)
    (parsed.out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (parsed.out / "evaluation_summary.md").write_text(summary_markdown(summary), encoding="utf-8")

    print(f"Scored {len(folders)} run folder(s) on {len(cases)} cases: {parsed.out / 'evaluation_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
