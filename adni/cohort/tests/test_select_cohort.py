"""Cohort selection is reproducible: the same tables and seed give the same cohort.

Synthetic visits and tables only: RIDs and dates are invented.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze_visits  # noqa: E402
from select_cohort import Selection, SelectionOptions, select  # noqa: E402

# Unusual RIDs, so they can't be mistaken for a count in the reports.
BASE_RID = 770000


def write_csv(folder: Path, name: str, rows: list[dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def dx_row(rid, viscode, date, diagnosis=1, phase="ADNI3", **extra) -> dict:
    return {
        "RID": rid, "PHASE": phase, "VISCODE": viscode, "VISCODE2": viscode,
        "EXAMDATE": date, "DIAGNOSIS": diagnosis, **extra,
    }


def visit_row(rid, viscode, date, **scores) -> dict:
    return {"PHASE": "ADNI3", "RID": rid, "VISCODE": viscode, "VISCODE2": viscode, "VISDATE": date, **scores}


def mri_row(rid, date, qc="", viscode="", icv=1000000.0, status="partial") -> dict:
    return {
        "RID": rid, "VISCODE": viscode, "VISCODE2": viscode, "EXAMDATE": date,
        "OVERALLQC": qc, "STATUS": status, "ST10CV": icv,
    }


def each(n: int) -> dict[str, int]:
    return {"Dementia": n, "MCI": n, "CN": n}


def visits_frame(rows: list[dict]) -> pd.DataFrame:
    """rows: dicts with RID and DIAGNOSIS; every other column has a default."""
    frame = pd.DataFrame([{
        "PHASE": "ADNI2", "VISCODE": "m12", "VISIT_DATE": "2020-01-01", "ELIGIBLE_INDEX_VISIT": True,
        "CHANGED_SINCE_PREV": False, "CONVERTED_24M": False, **row,
    } for row in rows])
    frame["VISIT_DATE"] = pd.to_datetime(frame["VISIT_DATE"])
    frame["CHANGED_SINCE_PREV"] = frame["CHANGED_SINCE_PREV"].astype("boolean")
    frame["CONVERTED_24M"] = frame["CONVERTED_24M"].astype("boolean")
    return frame


def group(start: int, count: int, diagnosis: str, **extra) -> list[dict]:
    return [{"RID": BASE_RID + start + i, "DIAGNOSIS": diagnosis, **extra} for i in range(count)]


def standard_pool(n=30, changed=8, converters=8) -> pd.DataFrame:
    """Each group has `n` people; the first `changed` have a changed visit; some MCI convert."""
    rows = []
    for offset, diagnosis in ((0, "Dementia"), (1000, "MCI"), (2000, "CN")):
        for i, row in enumerate(group(offset, n, diagnosis)):
            row["CHANGED_SINCE_PREV"] = i < changed
            if diagnosis == "MCI":
                row["CONVERTED_24M"] = changed <= i < changed + converters
            rows.append(row)
    return visits_frame(rows)


def picked(visits: pd.DataFrame, selection: Selection) -> pd.DataFrame:
    rows = visits.loc[list(selection.picks)].copy()
    rows["SELECTED_FOR"] = [selection.picks[i] for i in rows.index]
    return rows


def sexed_pool(females: dict[str, int], males: dict[str, int], unknown: int = 0) -> pd.DataFrame:
    """Each person has a changed visit; MCI people also convert. `females` and `males` are per group."""
    rows, next_rid = [], BASE_RID
    for sex, counts in (("Female", females), ("Male", males), (None, {g: unknown for g in females})):
        for diagnosis, count in counts.items():
            for _ in range(count):
                rows.append({"RID": next_rid, "DIAGNOSIS": diagnosis, "SEX": sex, "CHANGED_SINCE_PREV": True,
                             "CONVERTED_24M": diagnosis == "MCI"})
                next_rid += 1
    return visits_frame(rows)


class TestReproducibility:
    def _ids(self, visits, **kwargs):
        selection = select(visits, SelectionOptions(**kwargs))
        return sorted((int(visits.loc[row, "RID"]), reason, str(visits.loc[row, "VISIT_DATE"]))
                      for row, reason in selection.picks.items())

    def test_same_seed_same_cohort(self):
        assert self._ids(standard_pool(), seed=7) == self._ids(standard_pool(), seed=7)

    def test_different_seed_different_cohort(self):
        assert self._ids(standard_pool(), seed=7) != self._ids(standard_pool(), seed=8)

    def test_input_row_order_does_not_matter(self):
        visits = standard_pool()
        shuffled = visits.sample(frac=1, random_state=3).reset_index(drop=True)
        assert self._ids(visits, seed=7) == self._ids(shuffled, seed=7)

    def test_input_row_order_does_not_matter_with_several_visits(self):
        visits = pd.concat([standard_pool(), standard_pool().assign(VISIT_DATE=pd.Timestamp("2021-06-01"))], ignore_index=True)
        shuffled = visits.sample(frac=1, random_state=3).reset_index(drop=True)
        assert self._ids(visits, seed=7) == self._ids(shuffled, seed=7)

    def test_same_seed_same_balanced_cohort(self):
        plenty = {"Dementia": 40, "MCI": 40, "CN": 40}
        visits = sexed_pool(plenty, plenty)
        first = select(visits, SelectionOptions(balance_sex=True, seed=3)).picks
        assert first == select(visits, SelectionOptions(balance_sex=True, seed=3)).picks
        assert first != select(visits, SelectionOptions(balance_sex=True, seed=4)).picks


# Through the CLI


def write_dataset(folder, n=8, sexes=(1, 2)):
    """Groups of participants who meet the index-visit rules at m24, with an earlier MMSE and later diagnoses."""
    dx, mmse, cdr, mri, demog = [], [], [], [], []
    plans = [("Dementia", 3, 3, 0), ("MCI", 2, 2, 1000), ("CN", 1, 1, 2000)]
    for name, code, later, offset in plans:
        for i in range(n):
            rid = BASE_RID + offset + i
            changed_first = i < 3  # the first few changed since the previous visit
            prev = code if not changed_first else (2 if code == 1 else code - 1)
            future = 3 if name == "MCI" and i < 3 else later  # the first few MCI convert
            dx += [
                dx_row(rid, "m12", "2015-01-01", prev),
                dx_row(rid, "m24", "2016-01-01", code),
                dx_row(rid, "m48", "2018-01-01", future),
            ]
            mmse += [visit_row(rid, "m12", "2015-01-01", MMSCORE=28), visit_row(rid, "m24", "2016-01-01", MMSCORE=27)]
            cdr.append(visit_row(rid, "m24", "2016-01-01", CDGLOBAL=0.5))
            mri.append(mri_row(rid, "2015-12-20", qc="Pass", viscode="m24", status="complete"))
            demog.append(visit_row(rid, "sc", "2014-01-01", PTGENDER=sexes[i % len(sexes)], PTEDUCAT=12 + i % 5, PTDOB="06/1950"))
    write_csv(folder, "DXSUM_01Jan2025.csv", dx)
    write_csv(folder, "MMSE_01Jan2025.csv", mmse)
    write_csv(folder, "CDR_01Jan2025.csv", cdr)
    write_csv(folder, "UCSFFSX7_01Jan2025.csv", mri)
    write_csv(folder, "PTDEMOG_01Jan2025.csv", demog)


def cli(data, out, *flags):
    return analyze_visits.main(["--data-dir", str(data), "--out-dir", str(out), "--select-cohort",
                                "--per-group", "6", "--min-changed", "Dementia=2,MCI=2,CN=2", "--min-mci-converters", "2", *flags])


class TestCli:
    def test_same_seed_gives_identical_files(self, tmp_path):
        write_dataset(tmp_path / "data")
        assert cli(tmp_path / "data", tmp_path / "a", "--seed", "5") == 0
        assert cli(tmp_path / "data", tmp_path / "b", "--seed", "5") == 0
        assert (tmp_path / "a" / "cohort.csv").read_bytes() == (tmp_path / "b" / "cohort.csv").read_bytes()
        assert (tmp_path / "a" / "selection_report.json").read_bytes() == (tmp_path / "b" / "selection_report.json").read_bytes()

    def test_the_paper_command_parses_to_the_paper_parameters(self):
        args = analyze_visits.parse_args([
            "--data-dir", "d", "--out-dir", "o", "--select-cohort", "--per-group", "20",
            "--seed", "42", "--min-changed", "Dementia=5,MCI=5,CN=0", "--min-mci-converters", "5", "--balance-sex"])
        assert (args.per_group, args.seed, args.min_mci_converters) == (20, 42, 5)
        assert args.min_changed == {"Dementia": 5, "MCI": 5, "CN": 0}
        assert args.balance_sex
        assert args.phases == ("ADNIGO", "ADNI2", "ADNI3")
        assert (args.lookback_months, args.same_visit_days, args.sc_bl_max_days) == (12, 30, 90)
