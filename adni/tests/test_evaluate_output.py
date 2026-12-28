"""Section 6 of the scorer: the summary files."""

from __future__ import annotations

import json
import re

import pytest

from evaluation_fixtures import (THINKING_CANARY, TRACE_DETAIL_CANARY, fast_config, invalid_calls_run,
                                 write_folder_a, write_run, write_set)
from scripts import evaluate
from scripts.evaluation.report import PerCasePathError, check_per_case_path


SECRET_TEXT = ("How is your memory?", "Fine, thanks.", "I will now look at the MRI.", "Normal cognition overall",
               "synthetic", "get_genetics")


def build(root):
    cases, cases_dir, gold_dir = write_set(root / "build")
    folder = root / "runs" / "a"
    write_folder_a(folder, cases)
    other = root / "runs" / "t"
    write_run(other, invalid_calls_run(cases["9201"]))
    return [str(folder), str(other)], cases_dir, gold_dir


def test_summary_files(tmp_path):
    folders, cases_dir, gold_dir = build(tmp_path)
    out = tmp_path / "out"
    assert evaluate.main(["--runs", *folders, "--cases", str(cases_dir), "--gold", str(gold_dir), "--out", str(out),
                          "--config", str(fast_config(tmp_path / "cfg"))]) == 0
    markdown = (out / "evaluation_summary.md").read_text()

    for heading in ("## Run folders", "## 3. Tool accuracy", "## 4. Agent accuracy: a", "## 4. Agent accuracy: t",
                    "## 4.6 Comparison", "## 5. Process"):
        assert heading in markdown

    assert "oracle: the gold current diagnosis" in markdown and "Baselines" not in markdown

    # Nothing from a trace's text, no trace_detail and no case ID in the summary.
    for path in (out / "evaluation_summary.md", out / "evaluation_summary.json"):
        text = path.read_text()
        assert TRACE_DETAIL_CANARY not in text and THINKING_CANARY not in text
        assert not re.search(r"adni_\d", text) and "9201" not in text
        assert not [s for s in SECRET_TEXT if s in text and s != "synthetic"], path.name


@pytest.mark.parametrize("name", ["inside_DO_NOT_SHARE.csv", "scores.csv", "x_DO_NOT_SHARE.txt"])
def test_a_per_case_file_inside_the_repo_or_misnamed_is_refused(tmp_path, name):
    path = evaluate.PROJECT_ROOT / "runs" / name if name.startswith("inside") else tmp_path / name

    with pytest.raises(PerCasePathError):
        check_per_case_path(path, evaluate.PROJECT_ROOT)

    assert check_per_case_path(tmp_path / "x_DO_NOT_SHARE.csv", evaluate.PROJECT_ROOT).name == "x_DO_NOT_SHARE.csv"


def test_a_single_seed_folder_gives_the_same_summary_bytes_as_before(tmp_path):
    """tests/fixtures/evaluate_single_seed holds the scorer's summary of folder a.
    The scorer's own commit (scorer_commit, scorer_uncommitted and the "- scorer
    code" line) is removed before the comparison: everything else must be
    byte-identical."""

    from pathlib import Path

    cases, cases_dir, gold_dir = write_set(tmp_path / "build")
    folder = tmp_path / "runs" / "a"
    write_folder_a(folder, cases)
    out = tmp_path / "out"
    assert evaluate.main(["--runs", str(folder), "--cases", str(cases_dir), "--gold", str(gold_dir), "--out", str(out),
                          "--config", str(fast_config(tmp_path / "cfg"))]) == 0
    golden = Path(__file__).resolve().parent / "fixtures" / "evaluate_single_seed"

    summary = json.loads((out / "evaluation_summary.json").read_text())
    assert list(summary)[:2] == ["scorer_commit", "scorer_uncommitted"]
    del summary["scorer_commit"], summary["scorer_uncommitted"]
    assert (json.dumps(summary, indent=2) + "\n").encode() == (golden / "evaluation_summary.json").read_bytes()
    markdown = (out / "evaluation_summary.md").read_text()
    scorer = [x for x in markdown.splitlines(keepends=True) if x.startswith("- scorer code: commit ")]
    assert len(scorer) == 1
    assert markdown.replace(scorer[0], "").encode() == (golden / "evaluation_summary.md").read_bytes()


def test_scorer_code_records_the_commit_and_uncommitted_changes(tmp_path):
    import subprocess

    from scripts.evaluate import scorer_code
    from scripts.evaluation.report import _scorer_lines

    assert scorer_code(tmp_path) == {"scorer_commit": None, "scorer_uncommitted": None}

    def git(*arguments):
        subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "c")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    assert scorer_code(tmp_path) == {"scorer_commit": head, "scorer_uncommitted": False}
    assert _scorer_lines(scorer_code(tmp_path)) == [f"- scorer code: commit {head[:12]} (clean)"]

    (tmp_path / "scripts" / "a.py").write_text("x = 2\n")
    assert scorer_code(tmp_path) == {"scorer_commit": head, "scorer_uncommitted": True}

    git("checkout", "-q", "--", ".")
    (tmp_path / "scripts" / "b.py").write_text("y = 1\n")  # untracked code counts too, as for runs
    assert scorer_code(tmp_path)["scorer_uncommitted"] is True
    assert "with uncommitted changes" in _scorer_lines(scorer_code(tmp_path))[0]
    assert _scorer_lines({}) == []


def test_a_listed_episode_with_an_empty_bundle_record_is_accepted_only_when_listed(tmp_path):
    import shutil

    from adni_agent.progression_model import BUNDLE_RECORD_FILE
    from evaluation_fixtures import standard_run, write_batch_files
    from scripts.evaluation.config import DEFAULT_CONFIG, load_config
    from scripts.evaluation.runs import RunFolderError, load_run_folder

    # A one-case rerun made from a copied case file (no bundle record beside it), pooled by a link.
    cases, cases_dir, _ = write_set(tmp_path / "build")
    (tmp_path / "build" / BUNDLE_RECORD_FILE).write_text(json.dumps({"bundle_id": "released_synthetic"}))
    case_id = cases["9202"]["case_id"]
    copy = tmp_path / "copy" / "adni_cases"
    copy.mkdir(parents=True)
    shutil.copy(cases_dir / f"{case_id}.json", copy)
    rerun = tmp_path / "runs" / "rerun"
    write_batch_files(rerun)
    batch = json.loads((rerun / "batch_settings.json").read_text())
    batch["invocations"][0]["arguments"] = ["--cases-dir", str(copy)]
    (rerun / "batch_settings.json").write_text(json.dumps(batch))
    write_run(rerun, standard_run(cases["9202"], "MCI", progression_model_bundle_id=None).build())
    pool = tmp_path / "runs" / "pool"
    write_batch_files(pool)
    write_run(pool, standard_run(cases["9201"], "CN").build())
    (pool / case_id).symlink_to(rerun / case_id, target_is_directory=True)
    keys = json.loads(fast_config(tmp_path / "cfg").read_text())["run_settings_compared"]

    with pytest.raises(RunFolderError, match="mixed settings"):
        load_run_folder(pool, keys)

    entry = {"run_folder": "rerun", "rep": 1, "build": str(tmp_path / "build"), "note": "rerun from a copied case"}
    assert load_run_folder(pool, keys, missing_bundle=[entry]).accepted_missing_bundle == 1

    (copy / f"{case_id}.json").write_text("{}")  # no longer the build's case file

    with pytest.raises(RunFolderError, match="not byte-identical"):
        load_run_folder(pool, keys, missing_bundle=[entry])

    assert load_config(DEFAULT_CONFIG)["accepted_missing_bundle_records"] == []
