import csv
import json
from pathlib import Path

import pytest

from scripts import build_adni_cases


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_requirements_are_pinned_one_per_line() -> None:
    lines = [line.split("#")[0].strip() for line in (PROJECT_ROOT / "requirements.txt").read_text().splitlines()]
    pins = dict(line.split("==") for line in lines if line)

    assert {"pytest", "httpx", "pydantic", "pandas", "scikit-learn"} <= set(pins)
    assert all(version and version[0].isdigit() for version in pins.values())


def test_all_locations_are_required_arguments(capsys) -> None:
    with pytest.raises(SystemExit):
        build_adni_cases.build_argument_parser().parse_args([])

    message = capsys.readouterr().err
    assert "--data-dir" in message
    assert "--cohort" in message
    assert "--out-dir" in message


@pytest.mark.parametrize(
    "folder_name",
    ["with|pipe", "with space", "with[bracket]*"],
)
def test_unusual_path_characters_are_plain_paths(
    tmp_path: Path,
    folder_name: str,
) -> None:
    root = tmp_path / folder_name
    data_dir = root / "data"
    cohort = root / "cohort.csv"
    out_dir = root / "out"
    write_csv(
        data_dir / "MMSE_TEST.csv",
        [
            {
                "RID": "9007",
                "VISCODE2": "bl",
                "VISDATE": "2020-01-01",
                "MMSCORE": "28",
            }
        ],
    )
    write_csv(
        cohort,
        [
            {
                "RID": "9007",
                "BASELINE_DATE": "2020-01-01",
                "BASELINE_AGE": "70",
                "SEX": "Female",
            }
        ],
    )

    exit_code = build_adni_cases.main(
        [
            "--data-dir",
            str(data_dir),
            "--cohort",
            str(cohort),
            "--out-dir",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    case = json.loads(
        (out_dir / "adni_cases" / "adni_9007.json").read_text()
    )
    assert case["tool_data"]["cognitive_assessments"]["mmse"] == 28
    assert (out_dir / "adni_gold" / "adni_9007.json").exists()


def test_generated_data_folders_are_gitignored() -> None:
    ignored = (PROJECT_ROOT / ".gitignore").read_text().split()

    for pattern in ("generated/", "runs/", "data/", "*.csv"):
        assert pattern in ignored
