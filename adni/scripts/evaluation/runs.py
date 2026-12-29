"""Load run folders: one episode per <case>/rep<r>/, trace_detail stripped.

A run folder is one setting (model, prompts, masks, model flags, sampling,
caps, code commit). Episodes in it whose settings differ are refused, with
the differences listed. The seed is not a setting: episodes may differ in
it, and the folder's seed_base is the one value present or, when there are
several, their sorted list. Code commits declared equivalent in
config/evaluation.json (equivalent_code_commits) count as one setting; the
folder's code_commit is then the sorted list of the commits present. Prompt-file
hashes declared equivalent (equivalent_prompt_sha256) count as one setting the
same way. trace_detail is removed from every event as the run
JSON is read, before anything else sees it.

An empty L2C-FNN bundle record (progression_model_bundle_id and _hashes both
null) is accepted only for an episode listed in config/evaluation.json
(accepted_missing_bundle_records: run folder name + rep), and only when the
scorer can show it is metadata only: the case file that run folder's batch
ran on is byte-identical to the listed build's, no bundle record sat beside
that case file, and the listed build's bundle record equals what every other
episode in the folder recorded. That build record then stands in for the
empty one in the settings check. Any failed check refuses the folder; any
other empty bundle record is compared like any other setting.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.run_batch import BATCH_SETTINGS_FILE, INFRA_FAILURES_FILE, run_state
from adni_agent.progression_model import BUNDLE_RECORD_FILE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_KEYS = ("progression_model_bundle_id", "progression_model_bundle_hashes")


REP_FOLDER = re.compile(r"rep(\d+)$")
ASIDE = ".aside-"
VALUE_LIMIT = 160


class RunFolderError(ValueError):
    """A run folder cannot be scored as one setting."""


def strip_trace_detail(value: Any) -> Any:
    """A copy without any "trace_detail" key, at any depth."""

    if isinstance(value, dict):
        return {key: strip_trace_detail(item) for key, item in value.items() if key != "trace_detail"}

    if isinstance(value, list):
        return [strip_trace_detail(item) for item in value]

    return value


@dataclass
class Episode:
    case_id: str
    rep: int
    run: dict[str, Any]
    infra_failure: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return (self.case_id, self.rep)

    @property
    def success(self) -> bool:
        return self.run.get("status") == "success"

    @property
    def report(self) -> dict[str, Any] | None:
        report = self.run.get("report")
        return report if self.success and isinstance(report, dict) else None


@dataclass
class RunFolder:
    label: str
    path: Path
    episodes: list[Episode]
    settings: dict[str, Any]
    incomplete: list[tuple[str, int]] = field(default_factory=list)
    infra_listed: int = 0
    batch_commits: list[str] = field(default_factory=list)
    accepted_missing_bundle: int = 0

    @property
    def code_commit(self) -> Any:
        return self.settings.get("code_commit")


def settings_record(run: dict[str, Any], rep: int, keys: list[str]) -> dict[str, Any]:
    record = {key: run.get(key) for key in keys if key != "seed_base"}

    if "seed_base" in keys:
        record["seed_base"] = seed_base_of(run, rep)

    return record


def seed_base_of(run: dict[str, Any], rep: int) -> Any:
    """The seed base an episode was run with: its seed minus (rep - 1)."""

    seed = run.get("seed")
    return seed - (rep - 1) if isinstance(seed, int) and not isinstance(seed, bool) else seed


def folder_seed_base(episodes: list["Episode"]) -> Any:
    """The one seed base of a folder's episodes, or the sorted list when there are several."""

    values = sorted({seed_base_of(episode.run, episode.rep) for episode in episodes}, key=lambda v: (v is None, str(v)))
    return values[0] if len(values) == 1 else values


def folder_settings(records: list[dict[str, Any]], episodes: list["Episode"]) -> dict[str, Any]:
    """The first episode's settings, with the seed bases and (equivalent) code commits present."""

    if not records:
        return {}

    settings = {**records[0], "seed_base": folder_seed_base(episodes)}
    commits = sorted({str(record.get("code_commit")) for record in records if "code_commit" in record})

    if len(commits) > 1:
        settings["code_commit"] = commits

    return settings


def _shown(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= VALUE_LIMIT else text[: VALUE_LIMIT - 3] + "..."


def settings_differences(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """{setting: {value as JSON: episodes}} for every setting with two or more values."""

    differences = {}

    for key in sorted({key for record in records for key in record}):
        values = Counter(_shown(record.get(key)) for record in records)

        if len(values) > 1:
            differences[key] = dict(sorted(values.items()))

    return differences


def commit_classes(equivalent: list[dict[str, Any]] | None) -> dict[str, str]:
    """commit -> the first commit of its equivalence group (config equivalent_code_commits)."""

    return {commit: group["commits"][0] for group in equivalent or [] for commit in group["commits"]}


def prompt_classes(equivalent: list[dict[str, Any]] | None) -> dict[tuple[str, str], str]:
    """(prompt_sha256 key, hash) -> the first hash of its group (config equivalent_prompt_sha256)."""

    return {(group["prompt"], value): group["sha256"][0] for group in equivalent or [] for value in group["sha256"]}


def _with_prompt_classes(record: dict[str, Any], classes: dict[tuple[str, str], str]) -> dict[str, Any]:
    hashes = record.get("prompt_sha256")

    if not classes or not isinstance(hashes, dict):
        return record

    return {**record, "prompt_sha256": {key: classes.get((key, value), value) if isinstance(value, str) else value
                                        for key, value in hashes.items()}}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cases_dirs(batch: dict[str, Any]) -> set[str]:
    """Every --cases-dir value in a batch_settings.json's invocations."""

    found = set()

    for invocation in batch.get("invocations") or []:
        arguments = list((invocation or {}).get("arguments") or [])

        for i, item in enumerate(arguments):
            if item == "--cases-dir" and i + 1 < len(arguments):
                found.add(str(arguments[i + 1]))
            elif str(item).startswith("--cases-dir="):
                found.add(str(item).split("=", 1)[1])

    return found


def accepted_bundle_record(rep_folder: Path, case_id: str, rep: int, run: dict[str, Any],
                           exceptions: list[dict[str, Any]] | None,
                           root: Path = PROJECT_ROOT) -> dict[str, Any] | None:
    """The listed build's bundle record for an episode whose own record is empty and
    that config accepted_missing_bundle_records lists; None when it is not listed or
    its record is not empty. Raises RunFolderError when a listed episode fails a check.
    Messages name run folders and files by role only, never cases."""

    if any(run.get(key) is not None for key in BUNDLE_KEYS):
        return None

    source = Path(rep_folder).resolve().parent.parent
    entry = next((e for e in exceptions or [] if e["run_folder"] == source.name and e["rep"] == rep), None)

    if entry is None:
        return None

    where = f"accepted_missing_bundle_records ({source.name}, rep {rep})"
    case_folders = [p for p in source.iterdir() if p.is_dir() and ASIDE not in p.name]

    if [p.name for p in case_folders] != [case_id]:
        raise RunFolderError(f"{where}: the listed run folder holds {len(case_folders)} case folder(s); it must hold "
                             "exactly the one episode it is listed for.")

    batch_path = source / BATCH_SETTINGS_FILE
    batch = json.loads(batch_path.read_text(encoding="utf-8")) if batch_path.is_file() else {}
    cases_dirs = _cases_dirs(batch)

    if len(cases_dirs) != 1 or not Path(next(iter(cases_dirs))).is_absolute():
        raise RunFolderError(f"{where}: its batch_settings.json does not record exactly one absolute --cases-dir.")

    used = Path(next(iter(cases_dirs))) / f"{case_id}.json"
    build = Path(entry["build"]) if Path(entry["build"]).is_absolute() else root / entry["build"]
    built = build / "adni_cases" / f"{case_id}.json"

    if not used.is_file() or not built.is_file():
        raise RunFolderError(f"{where}: the case file the batch ran on, or the listed build's, is missing.")

    if _sha256(used) != _sha256(built):
        raise RunFolderError(f"{where}: the case file the batch ran on is not byte-identical to the listed build's.")

    if (used.resolve().parent.parent / BUNDLE_RECORD_FILE).is_file():
        raise RunFolderError(f"{where}: a bundle record sits beside the case file the batch ran on, so the empty "
                             "record is not explained by a missing one.")

    record_path = build / BUNDLE_RECORD_FILE
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}

    if record.get("bundle_id") is None:
        raise RunFolderError(f"{where}: the listed build has no bundle record.")

    return {"progression_model_bundle_id": record.get("bundle_id"),
            "progression_model_bundle_hashes": record.get("bundle_hashes")}


def load_run_folder(path: Path, keys: list[str], label: str | None = None,
                    equivalent_commits: list[dict[str, Any]] | None = None,
                    missing_bundle: list[dict[str, Any]] | None = None,
                    root: Path = PROJECT_ROOT,
                    equivalent_prompts: list[dict[str, Any]] | None = None) -> RunFolder:
    path = Path(path)

    if not path.is_dir():
        raise RunFolderError(f"Not a run folder: {path}")

    infra_path = path / INFRA_FAILURES_FILE
    infra = json.loads(infra_path.read_text(encoding="utf-8")) if infra_path.is_file() else []
    infra_keys = {
        (entry.get("case_id"), entry.get("repeat"))
        for entry in infra
        if isinstance(entry, dict)
    }
    batch_path = path / BATCH_SETTINGS_FILE
    batch = json.loads(batch_path.read_text(encoding="utf-8")) if batch_path.is_file() else {}
    batch_commits = sorted({
        str(invocation.get("code_commit"))
        for invocation in batch.get("invocations") or []
        if isinstance(invocation, dict)
    })
    episodes: list[Episode] = []
    incomplete: list[tuple[str, int]] = []
    stand_in: dict[int, dict[str, Any]] = {}

    for case_folder in sorted(p for p in path.iterdir() if p.is_dir() and ASIDE not in p.name):
        for rep_folder in sorted(p for p in case_folder.iterdir() if p.is_dir()):
            match = REP_FOLDER.match(rep_folder.name)

            if ASIDE in rep_folder.name or not match:
                continue

            rep = int(match.group(1))
            state = run_state(rep_folder)

            if state.run is None:
                incomplete.append((case_folder.name, rep))
                continue

            run = strip_trace_detail(state.run)

            if run.get("case_id") != case_folder.name:
                raise RunFolderError(
                    f"{path.name}: a run JSON names another case than its folder (case folder {len(episodes) + 1})."
                )

            if all(key in keys for key in BUNDLE_KEYS):
                record = accepted_bundle_record(rep_folder, case_folder.name, rep, run, missing_bundle, root)

                if record is not None:
                    stand_in[len(episodes)] = record

            episodes.append(Episode(case_folder.name, rep, run, (case_folder.name, rep) in infra_keys))

    records = [settings_record(episode.run, episode.rep, keys) for episode in episodes]

    for index, record in stand_in.items():
        others = [{key: r.get(key) for key in BUNDLE_KEYS} for i, r in enumerate(records) if i not in stand_in]

        if not others or any(other != record for other in others):
            raise RunFolderError(
                f"{path.name}: accepted_missing_bundle_records: the listed build's bundle record is not the one every "
                f"other episode in the folder recorded ({len(others)} other episodes)."
            )

        records[index].update(record)
    classes = commit_classes(equivalent_commits)
    prompts = prompt_classes(equivalent_prompts)
    differences = settings_differences([
        _with_prompt_classes(
            {**record, "code_commit": classes.get(record["code_commit"], record["code_commit"])}
            if "code_commit" in record else record,
            prompts,
        )
        for record in records
    ])

    if differences:
        lines = [f"{path.name}: mixed settings in one run folder; split it or rerun. Differences (value: episodes):"]

        for key, values in differences.items():
            lines.append(f"  {key}: " + "; ".join(f"{value}: {n}" for value, n in values.items()))

        raise RunFolderError("\n".join(lines))

    return RunFolder(
        label=label or path.name,
        path=path,
        episodes=episodes,
        settings=folder_settings(records, episodes),
        incomplete=incomplete,
        infra_listed=len(infra_keys),
        batch_commits=batch_commits,
        accepted_missing_bundle=len(stand_in),
    )


def load_run_folders(paths: list[Path], keys: list[str],
                     equivalent_commits: list[dict[str, Any]] | None = None,
                     missing_bundle: list[dict[str, Any]] | None = None,
                     equivalent_prompts: list[dict[str, Any]] | None = None) -> list[RunFolder]:
    labels = Counter(Path(path).name for path in paths)
    seen: Counter = Counter()
    folders = []

    for path in paths:
        name = Path(path).name
        seen[name] += 1
        label = name if labels[name] == 1 else f"{name}#{seen[name]}"
        folders.append(load_run_folder(Path(path), keys, label, equivalent_commits, missing_bundle,
                                       equivalent_prompts=equivalent_prompts))

    return folders
