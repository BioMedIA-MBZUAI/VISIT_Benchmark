#!/usr/bin/env python3
"""CLI: analyse which data ADNI participants have at each visit, and optionally select a cohort."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import adni_io
import build_visits
import config
import report
import select_cohort

log = logging.getLogger("analyze_visits")

# Default folders from the environment: ADNI_DATA_DIR (the ADNI download) and
# ADNI_WORK_DIR (outputs go to $ADNI_WORK_DIR/cohort). Without them both flags are required.
ENV_DATA_DIR = Path(os.environ["ADNI_DATA_DIR"]) if os.environ.get("ADNI_DATA_DIR") else None
ENV_OUT_DIR = Path(os.environ["ADNI_WORK_DIR"]) / "cohort" if os.environ.get("ADNI_WORK_DIR") else None
# The adni/ folder: outputs hold RIDs and are refused inside it.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _phase_list(text: str) -> tuple[str, ...]:
    phases = tuple(p.strip().upper() for p in text.split(",") if p.strip())
    unknown = [p for p in phases if p not in config.PHASE_ORDER]
    if not phases or unknown:
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated list from {', '.join(config.PHASE_ORDER)}; got {text!r}"
        )
    return phases


def _count(minimum: int):
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value

    return parse


def _per_group_counts(text: str) -> dict[str, int]:
    """Parse e.g. Dementia=5,MCI=5,CN=0. Every group must be named exactly once."""
    groups = {group.lower(): group for group in config.SELECTION_GROUP_ORDER}
    example = ",".join(f"{k}={v}" for k, v in config.MIN_CHANGED_DEFAULT.items())
    counts: dict[str, int] = {}
    for part in text.split(","):
        name, separator, number = part.partition("=")
        group = groups.get(name.strip().lower())
        if not separator or group is None or group in counts or not number.strip().isdigit():
            raise argparse.ArgumentTypeError(f"expected a count for each group, like {example}; got {text!r}")
        counts[group] = int(number)
    if len(counts) != len(groups):
        raise argparse.ArgumentTypeError(f"expected a count for each group, like {example}; got {text!r}")
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = select_cohort.SelectionOptions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=ENV_DATA_DIR is None, default=ENV_DATA_DIR, type=Path,
                        help="folder searched recursively for ADNI CSVs (default: $ADNI_DATA_DIR)")
    parser.add_argument("--out-dir", required=ENV_OUT_DIR is None, default=ENV_OUT_DIR, type=Path,
                        help="folder for the output files, outside the repository (default: $ADNI_WORK_DIR/cohort)")
    parser.add_argument("--lookback-months", type=int, default=12)
    parser.add_argument("--same-visit-days", type=int, default=30)
    parser.add_argument("--followup-tolerance-months", type=int, default=6)
    parser.add_argument(
        "--phases", type=_phase_list, default=config.ALLOWED_PHASES_DEFAULT,
        help="phases the index-visit rules allow (default: %(default)s)",
    )
    parser.add_argument(
        "--sc-bl-max-days", type=_count(0), default=config.SC_BL_MAX_DAYS_DEFAULT,
        help="sc data counts for bl if dated this many days before it at most (default: %(default)s)",
    )
    selection = parser.add_argument_group("cohort selection")
    selection.add_argument("--select-cohort", action="store_true", help="also write cohort.csv and the selection report")
    selection.add_argument("--per-group", type=_count(1), default=defaults.per_group)
    selection.add_argument("--seed", type=int, default=defaults.seed)
    selection.add_argument(
        "--min-changed", type=_per_group_counts, default=defaults.min_changed,
        metavar=",".join(f"{k}=N" for k in config.MIN_CHANGED_DEFAULT),
        help="minimum participants per group whose selected visit has CHANGED_SINCE_PREV true "
             f"(default: {','.join(f'{k}={v}' for k, v in config.MIN_CHANGED_DEFAULT.items())})",
    )
    selection.add_argument("--min-mci-converters", type=_count(0), default=defaults.min_mci_converters)
    selection.add_argument(
        "--balance-sex", action="store_true",
        help="aim for half female, half male in each group; if a pool can't support it, get as close as possible",
    )
    return parser.parse_args(argv)


def run(
    data_dir: Path,
    out_dir: Path,
    lookback_months: int = 12,
    same_visit_days: int = 30,
    followup_tolerance_months: int = 6,
    phases: tuple[str, ...] = config.ALLOWED_PHASES_DEFAULT,
    selection: select_cohort.SelectionOptions | None = None,
    sc_bl_max_days: int = config.SC_BL_MAX_DAYS_DEFAULT,
) -> dict:
    """Run the analysis and write its four outputs, then select a cohort if asked. Returns the summary."""
    tables, table_report = adni_io.load_all(data_dir)
    if "DXSUM" not in tables:
        raise FileNotFoundError(
            f"No DXSUM table found under {data_dir}. Visits are defined by diagnoses, so it is required."
        )
    visits, participants, quality = build_visits.build_tables(
        tables, lookback_months, same_visit_days, followup_tolerance_months, phases, sc_bl_max_days,
    )
    settings = {
        "lookback_months": lookback_months,
        "same_visit_days": same_visit_days,
        "followup_tolerance_months": followup_tolerance_months,
        "allowed_phases": list(phases),
        "sc_bl_max_days": sc_bl_max_days,
    }
    summary = report.build_summary(visits, participants, quality, table_report, settings)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_visits.visits_for_output(visits).to_csv(out_dir / "visits.csv", index=False, date_format="%Y-%m-%d")
    participants.to_csv(out_dir / "participants.csv", index=False)
    report.write_reports(summary, out_dir)

    if selection is not None:
        select_cohort.run(visits, selection, settings, out_dir, quality)
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    resolved = args.out_dir.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or REPOSITORY_ROOT in resolved.parents:
        log.error("--out-dir must be outside the repository: the outputs hold RIDs.")
        return 2
    if not args.data_dir.is_dir():
        log.error("--data-dir is not a folder: %s", args.data_dir)
        return 2
    selection = None
    if args.select_cohort:
        selection = select_cohort.SelectionOptions(
            per_group=args.per_group, seed=args.seed, min_changed=args.min_changed,
            min_mci_converters=args.min_mci_converters, balance_sex=args.balance_sex,
        )
    try:
        summary = run(
            args.data_dir, args.out_dir, args.lookback_months, args.same_visit_days,
            args.followup_tolerance_months, args.phases, selection, args.sc_bl_max_days,
        )
    except FileNotFoundError as error:
        log.error("%s", error)
        return 2
    except select_cohort.ShortfallError as error:
        log.error(
            "Cohort not selected: %s. The analysis outputs and selection report were written.", error,
        )
        return 2
    log.info(
        "Done: %d participants, %d diagnosis visits. Outputs are in %s",
        summary["cohort"]["participants"], summary["cohort"]["diagnosis_visits"], args.out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
