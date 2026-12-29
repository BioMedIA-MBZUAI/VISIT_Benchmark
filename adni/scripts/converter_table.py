#!/usr/bin/env python3
"""Which model caught which MCI converter at 24 months, beside the L2C-FNN oracle.

Only participants whose gold diagnosis at the visit is MCI:
  converter  gold diagnosis at 24 months is Dementia;
  stable     gold diagnosis at 24 months is CN or MCI.
MCI participants without a 24-month diagnosis are left out and counted.

Correct: a converter with a 24-month forecast of Dementia; a stable
participant with a 24-month forecast of CN or MCI. Uncertain, a missing
forecast and a failed run are always wrong (the scorer's rule).

The oracle is the L2C-FNN 24-month forecast for current state MCI (the gold
state), from the precomputed results in the case file, read as the scorer
reads them (config/evaluation.json scoring.l2c_most_likely); no result is
wrong.

    python -m scripts.converter_table \\
        --runs <folder> [<folder> ...] --labels <label> [<label> ...] \\
        --cases <build>/adni_cases --gold <build>/adni_gold \\
        --per-case-out <outside the repo>/<name>_DO_NOT_SHARE.csv --out <counts-only folder>

Refuses: a folder whose episodes differ in a setting of
config/evaluation.json run_settings_compared (the scorer's check); folders
that differ in the settings the oracle depends on (mask, dx history); a
folder that does not have exactly one scored episode for every case in
--cases and none for any other case; a per-case path inside the repository
or not ending in _DO_NOT_SHARE.csv.

Writes the per-case table (case IDs; do not share) and
<out>/converter_summary.md and .csv (counts only: no case ID, RID or text).
The summary checks each sensitivity and specificity against the scorer's
own computation (scripts/evaluation/blocks.mci_conversion) and flags any
difference.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation.agent_accuracy import episode_records
from scripts.evaluation.blocks import mci_conversion
from scripts.evaluation.case_view import l2c_most_likely, variant_of
from scripts.evaluation.config import ConfigError, DEFAULT_CONFIG, load_config
from scripts.evaluation.inputs import Context, load_cases, load_golds
from scripts.evaluation.report import PerCasePathError, check_per_case_path
from scripts.evaluation.runs import RunFolder, RunFolderError, load_run_folders
from scripts.evaluation.stats import STATES, Bootstrap, share
from scripts.evaluation.tool_accuracy import case_records, setting_key
from scripts.leakage_audit import markdown_table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORACLE = "oracle"
CONVERTER, STABLE = "converter", "stable"


class ConverterTableError(ValueError):
    """The run folders cannot be compared case by case."""


# --- rules ------------------------------------------------------------------------


def is_correct(group: str, forecast: Any) -> bool:
    if group == CONVERTER:
        return forecast == "Dementia"

    return forecast in STATES and forecast != "Dementia"


# --- inputs -----------------------------------------------------------------------


def check_labels(runs: list[Path], labels: list[str]) -> None:
    if len(labels) != len(runs):
        raise ConverterTableError(f"{len(runs)} run folders but {len(labels)} labels.")

    if len(set(labels)) != len(labels) or any(not label.strip() or label == ORACLE for label in labels):
        raise ConverterTableError(f"Labels must be distinct, not empty and not '{ORACLE}'.")


def check_folders(context: Context, folders: list[RunFolder], labels: list[str]) -> None:
    """One view setting across folders; exactly one scored episode per case in every folder."""

    views = {setting_key(folder.settings) for folder in folders}

    if len(views) > 1:
        raise ConverterTableError("The run folders differ in the settings the oracle depends on "
                                  f"(mask, dx history): {sorted(views)}.")

    expected = set(context.cases)

    for label, folder in zip(labels, folders):
        counts = Counter(episode.case_id for episode in context.scored(folder))
        missing = len(expected - set(counts))
        repeated = sum(n > 1 for n in counts.values())
        other = len({episode.case_id for episode in folder.episodes} - expected)

        if missing or repeated or other:
            raise ConverterTableError(
                f"{label} ({folder.path.name}): does not cover the same {len(expected)} cases: "
                f"{missing} case(s) without a scored episode, {repeated} with more than one, "
                f"{other} case(s) not in --cases."
            )


# --- the table --------------------------------------------------------------------


def shown_forecast(record: dict[str, Any]) -> str:
    """The submitted 24-month forecast as shown: failed for a failed run, missing when absent."""

    if record["status"] != "success":
        return "failed"

    return record["agent_24"] if record["agent_24"] != "failed" else "missing"


def build_table(context: Context, folders: list[RunFolder], labels: list[str]) -> dict[str, Any]:
    settings = folders[0].settings
    cases = case_records(context, settings)
    mci = [r for r in cases.values() if r["gold_state"] == "MCI"]
    groups = {CONVERTER: sorted(r["case_id"] for r in mci if r["dx_24"] == "Dementia"),
              STABLE: sorted(r["case_id"] for r in mci if r["dx_24"] in ("CN", "MCI"))}
    answers: dict[str, dict[str, dict[str, Any]]] = {}
    scorer: dict[str, dict[str, Any]] = {}
    rule = context.config["scoring"]["mci_conversion"]

    for label, folder in zip(labels, folders):
        records, _ = episode_records(context, folder, cases)
        answers[label] = {r["case_id"]: r for r in records}
        scorer[label] = mci_conversion(None, records, "agent_24", rule)["primary"]

    scorer[ORACLE] = mci_conversion(None, [r for r in cases.values() if r["l2c_available"]], "l2c_a_24", rule)["primary"]
    variant = variant_of(settings)
    rows = []

    for group, prefix in ((CONVERTER, "conv"), (STABLE, "stable")):
        for n, case_id in enumerate(groups[group], 1):
            oracle = cases[case_id]["l2c_a_24"]
            stored = l2c_most_likely(context.cases[case_id], "MCI", 24, variant, "stored")
            row = {"row_label": f"{prefix}-{n}", "case_id": case_id, "group": group,
                   "gold_24m": cases[case_id]["dx_24"], "oracle_24m": oracle,
                   "oracle_correct": is_correct(group, oracle), "oracle_stored_differs": stored != oracle,
                   "converted_flag_differs": cases[case_id]["converted"] is not (group == CONVERTER),
                   "models": {}}

            for label in labels:
                record = answers[label][case_id]
                row["models"][label] = {"now": record["agent_state"],
                                        "shown_24m": shown_forecast(record),
                                        "correct": is_correct(group, record["agent_24"])}

            row["n_models_correct"] = sum(m["correct"] for m in row["models"].values())
            rows.append(row)

    return {"labels": labels, "rows": rows, "scorer": scorer,
            "mci_without_dx_24": len(mci) - len(groups[CONVERTER]) - len(groups[STABLE]),
            "folders": {label: folder.path.name for label, folder in zip(labels, folders)},
            "models": {label: folder.settings.get("model") for label, folder in zip(labels, folders)}}


# --- the summary (counts only) ----------------------------------------------------


def summarize(table: dict[str, Any]) -> dict[str, Any]:
    labels, rows = table["labels"], table["rows"]
    converters = [r for r in rows if r["group"] == CONVERTER]
    stable = [r for r in rows if r["group"] == STABLE]
    columns = [*labels, ORACLE]

    def correct(row: dict[str, Any], column: str) -> bool:
        return row["oracle_correct"] if column == ORACLE else row["models"][column]["correct"]

    accuracy, checks = {}, []

    for column in columns:
        caught = sum(correct(r, column) for r in converters)
        kept = sum(correct(r, column) for r in stable)
        accuracy[column] = {"converters_caught": caught, "converters": len(converters),
                            "sensitivity": share(caught, len(converters)),
                            "stable_correct": kept, "stable": len(stable),
                            "specificity": share(kept, len(stable))}
        theirs = table["scorer"][column]
        ours = (caught, len(converters), kept, len(stable))
        scored = (theirs["true_positive"], theirs["converters"], theirs["true_negative"], theirs["stable"])

        if ours != scored:
            checks.append(f"{column}: this table {caught}/{len(converters)} converters, {kept}/{len(stable)} stable; "
                          f"the scorer {scored[0]}/{scored[1]} converters, {scored[2]}/{scored[3]} stable "
                          f"(sensitivity {theirs['sensitivity']}, specificity {theirs['specificity']})")

    caught_by = Counter(sum(r["models"][label]["correct"] for label in labels) for r in converters)
    oracle_caught = {r["case_id"] for r in converters if r["oracle_correct"]}
    overlap = {}

    for label in labels:
        caught = {r["case_id"] for r in converters if r["models"][label]["correct"]}
        overlap[label] = {"same_as_oracle": caught == oracle_caught,
                          "caught_oracle_missed": len(caught - oracle_caught),
                          "oracle_caught_model_missed": len(oracle_caught - caught)}

    return {
        "converters": len(converters),
        "stable": len(stable),
        "mci_without_dx_24": table["mci_without_dx_24"],
        "converted_flag_differs": sum(r["converted_flag_differs"] for r in rows),
        "oracle_stored_differs": sum(r["oracle_stored_differs"] for r in rows),
        "folders": table["folders"],
        "models": table["models"],
        "accuracy": accuracy,
        "scorer_differences": checks,
        "caught_by": {k: caught_by.get(k, 0) for k in range(len(labels), -1, -1)},
        "all_same_as_oracle": all(entry["same_as_oracle"] for entry in overlap.values()),
        "overlap": overlap,
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    labels = list(summary["models"])
    columns = [*labels, ORACLE]
    acc = summary["accuracy"]
    n_conv, n_stable = summary["converters"], summary["stable"]

    def ratio(part: int, whole: int, value: float | None) -> str:
        return f"{part}/{whole} ({'-' if value is None else f'{value:.3f}'})"

    lines = [
        "# MCI converters at 24 months: which model predicted what",
        "",
        "Counts only: no case ID, RID or text. The per-case table is a separate file (do not share).",
        "",
        f"MCI at the visit: {n_conv} converters (Dementia at 24 months), {n_stable} stable (CN or MCI at 24 months); "
        f"{summary['mci_without_dx_24']} MCI participant(s) without a 24-month diagnosis left out.",
        "",
        "Correct: a converter forecast Dementia at 24 months; a stable participant forecast CN or MCI. "
        "Uncertain, a missing forecast and a failed run are wrong. Oracle: the L2C-FNN 24-month forecast for "
        "the true current state (MCI), from the precomputed results, read as the scorer reads them.",
        "",
        "## Run folders",
        "",
        *markdown_table(["Label", "Model", "Run folder"],
                        [[label, summary["models"][label], summary["folders"][label]] for label in labels]),
        "## 1. Converters caught and stable correct",
        "",
        *markdown_table(["", *columns], [
            ["Converters caught (sensitivity)",
             *(ratio(acc[c]["converters_caught"], n_conv, acc[c]["sensitivity"]) for c in columns)],
            ["Stable correct (specificity)",
             *(ratio(acc[c]["stable_correct"], n_stable, acc[c]["specificity"]) for c in columns)],
        ]),
        "### Check against the scorer (scripts/evaluation/blocks.mci_conversion, primary block)",
        "",
    ]

    if summary["scorer_differences"]:
        lines += [f"- DIFFERENCE {text}" for text in summary["scorer_differences"]] + [""]
    else:
        lines += ["- Every model and the oracle: the same counts as the scorer.", ""]

    lines += [
        f"- Converter by gold DX at 24 months vs the gold converted_24m flag: {summary['converted_flag_differs']} "
        "participant(s) differ.",
        f"- Oracle forecast as read vs the stored most_likely: {summary['oracle_stored_differs']} participant(s) differ.",
        "",
        "## 2. Overlap",
        "",
        f"Converters caught by k of the {len(labels)} models:",
        "",
        *markdown_table(["Models catching", "Converters"], [[k, n] for k, n in summary["caught_by"].items()]),
        f"Every model caught exactly the oracle's converters: {'yes' if summary['all_same_as_oracle'] else 'no'}.",
        "",
        *markdown_table(["Model", "Same converters as the oracle", "Caught, oracle missed", "Oracle caught, model missed"],
                        [[label, "yes" if o["same_as_oracle"] else "no", o["caught_oracle_missed"],
                          o["oracle_caught_model_missed"]] for label, o in summary["overlap"].items()]),
    ]
    return "\n".join(lines)


def summary_rows(summary: dict[str, Any]) -> list[list[Any]]:
    """section, measure, column, value."""

    rows: list[list[Any]] = [
        ["cohort", "converters", "", summary["converters"]],
        ["cohort", "stable", "", summary["stable"]],
        ["cohort", "mci_without_dx_24", "", summary["mci_without_dx_24"]],
        ["checks", "converted_flag_differs", "", summary["converted_flag_differs"]],
        ["checks", "oracle_stored_differs", "", summary["oracle_stored_differs"]],
        ["checks", "scorer_differences", "", len(summary["scorer_differences"])],
    ]

    for column, values in summary["accuracy"].items():
        rows += [["accuracy", key, column, value] for key, value in values.items()]

    rows += [["caught_by", f"{k}_models", "", n] for k, n in summary["caught_by"].items()]
    rows.append(["overlap", "all_same_as_oracle", "", "yes" if summary["all_same_as_oracle"] else "no"])

    for label, values in summary["overlap"].items():
        rows += [["overlap", key, label, ("yes" if value else "no") if isinstance(value, bool) else value]
                 for key, value in values.items()]

    return rows


# --- files ------------------------------------------------------------------------


def per_case_columns(labels: list[str]) -> list[str]:
    columns = ["row_label", "case_id", "gold_24m", "oracle_24m", "oracle_correct"]

    for label in labels:
        columns += [f"{label}_now", f"{label}_24m", f"{label}_correct"]

    return columns + ["n_models_correct"]


def yes_no(value: bool) -> str:
    return "yes" if value else "no"


def per_case_lines(table: dict[str, Any], summary: dict[str, Any]) -> list[dict[str, Any]]:
    labels = table["labels"]
    lines = []

    for row in table["rows"]:
        line = {"row_label": row["row_label"], "case_id": row["case_id"], "gold_24m": row["gold_24m"],
                "oracle_24m": row["oracle_24m"] or "none", "oracle_correct": yes_no(row["oracle_correct"]),
                "n_models_correct": row["n_models_correct"]}

        for label in labels:
            model = row["models"][label]
            line.update({f"{label}_now": model["now"], f"{label}_24m": model["shown_24m"],
                         f"{label}_correct": yes_no(model["correct"])})

        lines.append(line)

    acc = summary["accuracy"]

    for name, part, whole in (("converters caught", "converters_caught", "converters"),
                              ("stable correct", "stable_correct", "stable")):
        line = {"row_label": name, "oracle_correct": f"{acc[ORACLE][part]}/{acc[ORACLE][whole]}"}
        line.update({f"{label}_correct": f"{acc[label][part]}/{acc[label][whole]}" for label in labels})
        lines.append(line)

    return lines


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]] | list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        if rows and isinstance(rows[0], dict):
            writer = csv.DictWriter(handle, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
        else:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)


# --- main -------------------------------------------------------------------------


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run folders, one per model.")
    parser.add_argument("--labels", nargs="+", required=True, help="One short label per run folder, same order.")
    parser.add_argument("--cases", type=Path, required=True, help="The build's adni_cases folder.")
    parser.add_argument("--gold", type=Path, required=True, help="The build's adni_gold folder.")
    parser.add_argument("--per-case-out", type=Path, required=True,
                        help="Per-case CSV; outside the repository, name ending in _DO_NOT_SHARE.csv.")
    parser.add_argument("--out", type=Path, required=True, help="Folder for converter_summary.md and .csv.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Default: %(default)s.")
    return parser


def main(arguments: list[str] | None = None) -> int:
    parsed = build_argument_parser().parse_args(arguments)

    try:
        per_case = check_per_case_path(parsed.per_case_out, PROJECT_ROOT)
        check_labels(parsed.runs, parsed.labels)
        config = load_config(parsed.config)
        cases = load_cases(parsed.cases)
        # No bootstrap is drawn here: the scorer's blocks are called without one.
        context = Context(config=config, cases=cases, golds=load_golds(parsed.gold, list(cases)),
                          bootstrap=Bootstrap(config["bootstrap"]["seed"], 1, config["bootstrap"]["confidence"]))
        folders = load_run_folders(parsed.runs, config["run_settings_compared"],
                                   config.get("equivalent_code_commits", []),
                                   missing_bundle=config.get("accepted_missing_bundle_records", []),
                                   equivalent_prompts=config.get("equivalent_prompt_sha256", []))
        check_folders(context, folders, parsed.labels)
    except (ConfigError, RunFolderError, PerCasePathError, ConverterTableError) as error:
        print(f"Refusing to run: {error}", file=sys.stderr)
        return 2

    table = build_table(context, folders, parsed.labels)
    summary = summarize(table)
    write_csv(per_case, per_case_columns(parsed.labels), per_case_lines(table, summary))
    parsed.out.mkdir(parents=True, exist_ok=True)
    (parsed.out / "converter_summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    write_csv(parsed.out / "converter_summary.csv", ["section", "measure", "column", "value"], summary_rows(summary))
    print(f"MCI at the visit: {summary['converters']} converters, {summary['stable']} stable, "
          f"{summary['mci_without_dx_24']} without a 24-month diagnosis.")
    print(f"Scorer check: {len(summary['scorer_differences'])} difference(s).")
    print(f"Per-case file (do not share): {per_case}")
    print(f"Summary: {parsed.out / 'converter_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
