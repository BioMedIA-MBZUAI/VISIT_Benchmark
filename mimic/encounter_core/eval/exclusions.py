"""Cases left out of one measure, with the reason. Nothing is deleted: the scores stay
in the scores files; aggregation skips these cases for the named measure only.
"""

from __future__ import annotations

# modality -> case_id -> reason. GREEN only; the follow-up question still counts them.
GREEN_EXCLUDE: dict[str, dict[str, str]] = {
    "ecg": {
        # The reference itself has no findings: the machine/cardiologist report reads
        # "Recording unsuitable for analysis - please repeat - Analysis error". The raw
        # waveform is ~30% missing samples (ECGFounder scores came out nan). Some judges
        # returned no score, others a number with nothing to compare against.
        "10139387_49673612": "reference report is 'recording unsuitable for analysis'",
    },
}


def green_excluded(modality: str, case_id: str) -> bool:
    return case_id in GREEN_EXCLUDE.get(modality, {})
