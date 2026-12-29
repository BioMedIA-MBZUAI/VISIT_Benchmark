"""Shared test setup.

The episode runner refuses to start without a committed tree and a
run settings file (adni_agent/run_metadata.py). Every test gets a clean synthetic
commit and its own temporary settings file, so the suite passes on a working tree
with changes and on a fresh clone.
"""

from __future__ import annotations

import json

import pytest

from adni_agent import run_metadata


TEST_COMMIT = "0" * 40
TEST_SETUP = "test-setup"


@pytest.fixture(autouse=True)
def committed_code_and_run_settings(tmp_path_factory, monkeypatch):
    settings = tmp_path_factory.mktemp("run_settings") / "run_settings.json"
    settings.write_text(json.dumps({"setup": TEST_SETUP}), encoding="utf-8")
    monkeypatch.setattr(run_metadata, "RUN_SETTINGS_PATH", settings)
    monkeypatch.setattr(run_metadata, "code_state", lambda root: (TEST_COMMIT, 0))
    monkeypatch.setattr(run_metadata, "untracked_code_files", lambda root: [])
    return settings
