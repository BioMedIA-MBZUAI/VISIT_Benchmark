#!/usr/bin/env python3
"""Tokens and calls per case, as means over the episodes (the paper's token tables).

Per run folder, from every usage record in the trace:
  in         physician input tokens per episode (usage.input_tokens);
  out        physician output tokens per episode (usage.output_tokens,
             reasoning included);
  reasoning  physician reasoning tokens per episode: the server-reported
             reasoning_tokens, else the tokenizer estimate for reasoning kept
             in content (scripts.evaluation.traces.reasoning_count); an
             output-token upper bound is never used;
  calls      physician model calls per episode: every model_response (also
             when its action was invalid: several tool calls, plain text, a
             rejected submit_report) and the model_error that ends a failed
             episode; a Nano call cut by the client thinking budget is one
             call;
  in+out     physician input plus output tokens per episode (episodes with
             both known).

Every episode of the folder counts, failed ones too, with the tokens they
used; with --cases only cases in that folder count. A value that is missing
is skipped in an episode's sum; an episode with no known value of a field is
left out of that field's mean. Patient-simulator tokens are not counted.

    python -m scripts.token_means \\
        --runs <folder> [<folder> ...] --labels <label> [<label> ...] \\
        --out $ADNI_WORK_DIR/evaluation/token_means

Writes <out>/token_means.md and .csv: one row per model, counts only (no
case ID, file name or text).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation.config import ConfigError, DEFAULT_CONFIG, load_config
from scripts.evaluation.inputs import load_cases
from scripts.evaluation.runs import Episode, RunFolder, RunFolderError, load_run_folders
from scripts.evaluation.trace_parse import ParsedEpisode, parse
from scripts.evaluation.traces import _number, reasoning_count
from scripts.leakage_audit import markdown_table


FIELDS = ("input", "output", "reasoning")
COLUMNS = ["model", "episodes", "in (mean)", "out (mean)", "reasoning (mean)", "calls (mean)", "in+out (mean)"]


class TokenMeansError(ValueError):
    pass


def episode_tokens(parsed: ParsedEpisode) -> dict[str, Any]:
    """The physician's calls and the sum of each field (None when no call has it)."""

    mine = [u for u in parsed.usage if u.get("agent") == "physician"]
    values = {
        "input": [_number(u.get("input_tokens")) for u in mine],
        "output": [_number(u.get("output_tokens")) for u in mine],
        "reasoning": [reasoning_count(u) for u in mine],
    }
    sums = {}

    for key, items in values.items():
        known = [v for v in items if v is not None]
        sums[key] = sum(known) if known else None

    return {"calls": len(mine), **sums}


def scored_episodes(folder: RunFolder, case_ids: set[str] | None) -> list[Episode]:
    """The episodes the scorer scores (inputs.Context.scored)."""

    return [e for e in folder.episodes if case_ids is None or e.case_id in case_ids]


def mean(values: list[float | int | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def model_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episodes": len(rows),
        **{key: mean([r[key] for r in rows]) for key in FIELDS},
        "calls": mean([r["calls"] for r in rows]),
        "in_out": mean([r["input"] + r["output"] if r["input"] is not None and r["output"] is not None else None
                        for r in rows]),
    }


def summarize(folders: list[RunFolder], labels: list[str], case_ids: set[str] | None) -> dict[str, Any]:
    models = {}

    for label, folder in zip(labels, folders):
        episodes = scored_episodes(folder, case_ids)
        models[label] = model_summary([episode_tokens(parse(e)) for e in episodes])

    return {"models": models}


# --- output -----------------------------------------------------------------------


def thousands(value: float | None) -> str:
    return "n/a" if value is None else f"{value / 1000:.1f}"


def one_decimal(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def summary_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "model": label,
            "episodes": m["episodes"],
            "in (mean)": thousands(m["input"]),
            "out (mean)": thousands(m["output"]),
            "reasoning (mean)": thousands(m["reasoning"]),
            "calls (mean)": one_decimal(m["calls"]),
            "in+out (mean)": thousands(m["in_out"]),
        }
        for label, m in summary["models"].items()
    ]


def summary_markdown(summary: dict[str, Any]) -> str:
    rows = summary_rows(summary)
    lines = ["# Tokens and calls per case: means", "",
             "Physician only. Tokens per case in thousands; calls = physician model calls per case "
             "(scripts/token_means.py says which calls and tokens count).", ""]
    lines += markdown_table(COLUMNS, [[r[c] for c in COLUMNS] for r in rows])
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --- main -------------------------------------------------------------------------


def check_labels(runs: list[Path], labels: list[str]) -> None:
    if len(labels) != len(runs):
        raise TokenMeansError(f"{len(runs)} run folders but {len(labels)} labels.")

    if len(set(labels)) != len(labels) or any(not label.strip() for label in labels):
        raise TokenMeansError("Labels must be distinct and not empty.")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run folders, one per model.")
    parser.add_argument("--labels", nargs="+", required=True, help="One short label per run folder, same order.")
    parser.add_argument("--out", type=Path, required=True, help="Folder for token_means.md and .csv.")
    parser.add_argument("--cases", type=Path, default=None,
                        help="Optional adni_cases folder: only its cases count (the scorer's --cases).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Default: %(default)s.")
    return parser


def main(arguments: list[str] | None = None) -> int:
    parsed = build_argument_parser().parse_args(arguments)

    try:
        check_labels(parsed.runs, parsed.labels)
        config = load_config(parsed.config)
        case_ids = set(load_cases(parsed.cases)) if parsed.cases else None
        folders = load_run_folders(parsed.runs, config["run_settings_compared"],
                                   config.get("equivalent_code_commits", []),
                                   missing_bundle=config.get("accepted_missing_bundle_records", []),
                                   equivalent_prompts=config.get("equivalent_prompt_sha256", []))
    except (ConfigError, RunFolderError, TokenMeansError) as error:
        print(f"Refusing to run: {error}", file=sys.stderr)
        return 2

    summary = summarize(folders, parsed.labels, case_ids)
    parsed.out.mkdir(parents=True, exist_ok=True)
    (parsed.out / "token_means.md").write_text(summary_markdown(summary), encoding="utf-8")
    write_csv(parsed.out / "token_means.csv", summary_rows(summary))

    for label, m in summary["models"].items():
        print(f"{label}: {m['episodes']} episodes")

    print(f"Summary: {parsed.out / 'token_means.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
