"""Where a run comes from: the code commit and the setup label.

The episode runner refuses to start when
tracked files have uncommitted changes, or when an untracked (not ignored)
.py or .json file sits under adni_agent/, scripts/, progression_model/, mri_model/
or config/ (code or config the commit would not hold), unless
--allow-uncommitted is given for development. Other untracked files and
ignored files do not count. The setup label ("where the
run happens") comes from config/run_settings.json, which holds the run
settings of the paper runs; editing it makes the tree uncommitted.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def inside_repository(path: str | Path, root: Path = PROJECT_ROOT) -> bool:
    """Whether path is this repository's folder or lies inside it."""

    resolved = Path(path).expanduser().resolve()
    return resolved == root or root in resolved.parents


# The synthetic sample cases; only their episodes may be saved inside the repository.
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"


def output_folder_problem(output_dir: str | Path, case_paths: list[str | Path], flag: str) -> str | None:
    """Why output_dir may not hold these cases' episodes, or None if it may.

    Episode traces hold the case ID and what the agents saw, so they go
    outside the repository, except for the synthetic cases in sample_data/.
    """

    if not inside_repository(output_dir):
        return None

    if case_paths and all(inside_repository(path, SAMPLE_DATA_DIR) for path in case_paths):
        return None

    return (
        f"{flag} {output_dir} is inside the repository, and episode traces hold case IDs and "
        "case data. Set ADNI_WORK_DIR to a folder outside the repository or pass "
        f"{flag} outside it (only the synthetic cases in sample_data/ may be saved inside)."
    )
CODE_ROOT = PROJECT_ROOT
RUN_SETTINGS_PATH = PROJECT_ROOT / "config" / "run_settings.json"
SETUP_KEY = "setup"
ALLOW_UNCOMMITTED_FLAG = "--allow-uncommitted"


class RunStartError(Exception):
    """The run cannot start; the message says why and how to fix it."""


def _git(root: Path, *arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    return completed.stdout if completed.returncode == 0 else None


def code_state(root: Path) -> tuple[str | None, int | None]:
    """(HEAD commit, number of tracked files with uncommitted changes).

    Staged and unstaged changes to tracked files count; untracked and
    ignored files do not. (None, None) when root is not a git checkout.
    """

    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")

    if commit is None or status is None:
        return None, None

    return commit.strip(), sum(1 for line in status.splitlines() if line.strip())


# Untracked files here are code or config a run could use without the
# commit holding them.
CODE_FOLDERS = ("adni_agent", "scripts", "progression_model", "mri_model", "config")
CODE_SUFFIXES = (".py", ".json")


def untracked_code_files(root: Path) -> list[str] | None:
    """Untracked, not ignored .py and .json files under CODE_FOLDERS, as
    repository paths, sorted; None when root is not a git checkout."""

    listing = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *CODE_FOLDERS)

    if listing is None:
        return None

    return sorted(path for path in listing.split("\0") if path.endswith(CODE_SUFFIXES))


def untracked_text(paths: list[str]) -> str:
    return f"{len(paths)} untracked code or config files ({', '.join(paths)})"


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def read_run_settings(path: Path) -> dict[str, Any]:
    """The local settings file, which must name a non-empty setup label."""

    how = (
        f"Restore {_relative(path)} from the repository (the paper's run settings); "
        f"\"{SETUP_KEY}\" is a short label for where the run happens (e.g. vllm)."
    )

    if not Path(path).is_file():
        raise RunStartError(f"{_relative(path)} not found. {how}")

    try:
        settings = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RunStartError(f"{_relative(path)} is not valid JSON ({error}). {how}") from error

    label = settings.get(SETUP_KEY) if isinstance(settings, dict) else None

    if not isinstance(label, str) or not label.strip():
        raise RunStartError(f"{_relative(path)} has no \"{SETUP_KEY}\" label. {how}")

    return settings


def check_code(allow_uncommitted: bool) -> dict[str, Any]:
    """code_commit, plus code_uncommitted when --allow-uncommitted is given."""

    commit, changed = code_state(CODE_ROOT)
    untracked = untracked_code_files(CODE_ROOT) if commit is not None else None

    if not allow_uncommitted:
        if commit is None:
            raise RunStartError(
                "the git commit of the code cannot be read (not a git checkout, or git is "
                f"missing). Run from the repository, or pass {ALLOW_UNCOMMITTED_FLAG} for "
                "development runs."
            )

        if changed:
            raise RunStartError(
                f"{changed} tracked files have uncommitted changes, so the run could not be "
                f"tied to commit {commit[:12]}. Commit them first, or pass "
                f"{ALLOW_UNCOMMITTED_FLAG} for development runs (recorded in the run JSON)."
            )

        if untracked:
            raise RunStartError(
                f"{untracked_text(untracked)}: the run could not be tied to commit "
                f"{commit[:12]}. Commit them, delete them or add them to .gitignore, or pass "
                f"{ALLOW_UNCOMMITTED_FLAG} for development runs (recorded in the run JSON)."
            )

        return {"code_commit": commit}

    # Recorded as found: true when tracked files differ from the commit, an
    # untracked code or config file is present, or the state cannot be read;
    # false when the tree turned out clean.
    return {"code_commit": commit, "code_uncommitted": changed != 0 or untracked != []}


def start_metadata(allow_uncommitted: bool) -> dict[str, Any]:
    """Every check before a run starts, and the fields for the run JSON.

    Raises RunStartError, before any model is contacted.
    """

    code = check_code(allow_uncommitted)
    settings = read_run_settings(RUN_SETTINGS_PATH)
    return {
        **code,
        "setup": settings[SETUP_KEY].strip(),
        "run_settings_file": settings,
    }
