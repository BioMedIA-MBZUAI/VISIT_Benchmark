"""Filesystem roots for the shared encounter runtime."""

from __future__ import annotations

from pathlib import Path

# Repository root (the folder holding encounter_core/).
AGENTS_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = Path(__file__).resolve().parent
