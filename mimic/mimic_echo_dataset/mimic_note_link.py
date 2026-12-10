"""
MIMIC-IV-Note integration (separate from mimic_snapshot / patient_presentation).

Parses discharge summaries for index admissions. Used for:
  - Optional enrichment of patient presentation (chief complaint, HPI excerpt)
  - Tool-time access via mimic_notes block on case bundles (not physician t=0 by default)

Only presentation-safe sections are exposed to the patient agent:
  Chief Complaint, History of Present Illness (truncated).
Full note text stays in oracle / get_clinical_note tool (future).
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from data_paths import MIMIC_NOTE as MIMIC_NOTE_ROOT

DISCHARGE_PATH = MIMIC_NOTE_ROOT / "discharge.csv.gz"

# Section headers in MIMIC discharge summaries
_SECTION_RE = re.compile(
    r"^(Chief Complaint|History of Present Illness|Past Medical History|"
    r"Major Surgical or Invasive Procedure|Physical Exam|Brief Hospital Course|"
    r"Discharge Diagnosis|Discharge Condition|Discharge Instructions|"
    r"Medications on Admission|Allergies|Social History|Family History):",
    re.MULTILINE | re.IGNORECASE,
)


def _clean_note_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    t = text.replace("\r\n", "\n").strip()
    # Collapse long runs of whitespace but keep paragraph breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t


def parse_discharge_sections(text: str) -> dict[str, str]:
    """Split discharge note text into named sections."""
    text = _clean_note_text(text)
    if not text:
        return {}

    sections: dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(text))
    for i, m in enumerate(matches):
        name = m.group(1).strip().lower().replace(" ", "_")
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body and body not in {"___", "None", "none"}:
            sections[name] = body
    return sections


def _truncate(text: str, max_chars: int = 1200) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def load_discharge_notes_for_hadm_ids(hadm_ids: set[int]) -> dict[int, pd.Series]:
    """
    Chunk-read discharge.csv.gz; return hadm_id -> row (last note if multiple).
    """
    if not DISCHARGE_PATH.exists() or not hadm_ids:
        return {}

    hadm_ids = {int(h) for h in hadm_ids}
    found: dict[int, pd.Series] = {}
    usecols = ["note_id", "subject_id", "hadm_id", "charttime", "text"]
    for chunk in pd.read_csv(DISCHARGE_PATH, usecols=usecols, chunksize=100_000):
        sub = chunk[chunk["hadm_id"].isin(hadm_ids)]
        for _, row in sub.iterrows():
            hid = int(row["hadm_id"])
            # Keep latest charttime if duplicates
            if hid not in found:
                found[hid] = row
            else:
                prev = found[hid]
                if str(row.get("charttime", "")) >= str(prev.get("charttime", "")):
                    found[hid] = row
        if len(found) >= len(hadm_ids):
            break
    return found


def build_index_discharge_note(
    subject_id: int,
    hadm_id: int,
    discharge_row: pd.Series | None,
) -> dict[str, Any] | None:
    """Build mimic_notes.index_discharge block for one case."""
    if discharge_row is None:
        return None

    text = str(discharge_row.get("text", "") or "")
    sections = parse_discharge_sections(text)
    cc = sections.get("chief_complaint", "").strip()
    hpi = sections.get("history_of_present_illness", "").strip()
    major_proc = sections.get("major_surgical_or_invasive_procedure", "").strip()
    pmh_note = sections.get("past_medical_history", "").strip()

    # Skip de-identified empty placeholders
    if cc in {"___", ""}:
        cc = ""
    if hpi in {"___", ""}:
        hpi = ""

    return {
        "note_id": str(discharge_row.get("note_id", "")),
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "charttime": str(discharge_row.get("charttime", "")),
        "source": "mimic_iv_note_discharge",
        "sections_parsed": list(sections.keys()),
        "chief_complaint": cc,
        "hpi": hpi,
        "major_procedures_from_note": major_proc,
        "past_medical_history_from_note": _truncate(pmh_note, 800) if pmh_note else "",
        "presentation_safe": {
            "chief_complaint": cc,
            "hpi_excerpt": _truncate(hpi, 1200) if hpi else "",
        },
        "usage_rule": (
            "presentation_safe fields may inform patient_agent; "
            "full note text is tool/oracle only (contains hospital course and discharge dx)."
        ),
    }


def enrich_patient_from_note(
    patient_actor: dict[str, Any],
    note_block: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Override synthesized chief complaint / HPI when discharge note has usable CC/HPI.
    Does not inject discharge diagnoses or echo conclusions.
    """
    if not note_block:
        return patient_actor

    safe = note_block.get("presentation_safe") or {}
    cc = (safe.get("chief_complaint") or "").strip()
    hpi = (safe.get("hpi_excerpt") or "").strip()

    out = dict(patient_actor)
    if cc and len(cc) > 3 and cc != "___":
        out["chief_complaint"] = cc
        out["symptoms"] = {
            **(out.get("symptoms") or {}),
            "primary": cc,
        }
        out["presentation_source"] = "mimic_discharge_note"

    if hpi and len(hpi) > 20:
        demo = out.get("demographics", "The patient")
        out["history"] = f"{demo}. {hpi} They do not know the echocardiogram results yet."
        out["history_from_note"] = True

    if note_block.get("major_procedures_from_note"):
        out["procedures_from_note"] = note_block["major_procedures_from_note"]

    return out
