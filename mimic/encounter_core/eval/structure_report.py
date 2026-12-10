"""Extract structure-scoped excerpts from oracle echo reports for eval."""

from __future__ import annotations

import re
from typing import Any

# EchoQA structure label -> phrases that anchor report sentences to that anatomy.
STRUCTURE_KEYWORDS: dict[str, list[str]] = {
    "Aortic Valve": ["aortic valve", "aortic root", "aortic regurgitation", "aortic stenosis"],
    "Mitral Valve": ["mitral valve", "mitral regurgitation", "mitral stenosis", "mitral annulus"],
    "Tricuspid Valve": ["tricuspid valve", "tricuspid regurgitation", "tricuspid stenosis"],
    "Pulmonary Artery": ["pulmonary artery", "pulmonary valve", "pulmonic valve", "pulmonary regurgitation"],
    "Pulmonic Valve": ["pulmonic valve", "pulmonary valve", "pulmonary regurgitation"],
    "Left Ventricle": [
        "left ventricular",
        "left ventricle",
        "lv systolic",
        "lv cavity",
        "lv wall",
        "ejection fraction",
    ],
    "Right Ventricle": ["right ventricular", "right ventricle", "rv systolic", "rv cavity"],
    "Left Atrium": ["left atrial", "left atrium", "la volume"],
    "Right Atrium": ["right atrial", "right atrium", "ra enlargement"],
    "Atrial Septum": ["atrial septum", "atrial septal", "interatrial"],
    "Pericardium": ["pericardial", "pericardium", "pericardial effusion"],
    "Aorta": ["aorta", "aortic root", "aortic arch", "descending aorta"],
    "Resting Segmental Wall Motion Analysis": [
        "wall motion",
        "hypokinesis",
        "akinesis",
        "dyskinesis",
        "regional left ventricular",
        "segmental",
    ],
    "IVC": ["inferior vena cava", " ivc "],
}


def structure_keywords(structure: str) -> list[str]:
    """Return lowercase keyword phrases for a structure label."""
    if structure in STRUCTURE_KEYWORDS:
        return STRUCTURE_KEYWORDS[structure]
    # Fallback: split label and use significant tokens (e.g. "Left Ventricle" -> left, ventricle).
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", structure) if len(w) > 2]
    if len(words) >= 2:
        return [" ".join(words[-2:]), words[-1]]
    return words or [structure.lower()]


def _split_sentences(report: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", report.strip())
    return [p.strip() for p in parts if p.strip()]


def extract_structure_excerpt(structure: str, report: str) -> dict[str, Any]:
    """
    Pull oracle report sentences relevant to the echo structure (not EchoQA question scope).

    Returns {structure, keywords, sentences, excerpt, n_sentences}.
    """
    if not report or not structure:
        return {
            "structure": structure,
            "keywords": [],
            "sentences": [],
            "excerpt": "",
            "n_sentences": 0,
        }

    keywords = structure_keywords(structure)
    sentences = _split_sentences(report)
    hits: list[str] = []

    for sent in sentences:
        sl = f" {sent.lower()} "
        if any(kw in sl or kw in sent.lower() for kw in keywords):
            hits.append(sent)

    # Broader fallback: any single significant token from structure name.
    if not hits:
        tokens = [w.lower() for w in re.findall(r"[A-Za-z]+", structure) if len(w) > 3]
        for sent in sentences:
            sl = sent.lower()
            if any(tok in sl for tok in tokens):
                hits.append(sent)

    excerpt = " ".join(hits[:8])
    return {
        "structure": structure,
        "keywords": keywords,
        "sentences": hits[:8],
        "excerpt": excerpt,
        "n_sentences": len(hits),
    }


def build_structure_ground_truth(backend: dict[str, Any]) -> dict[str, Any]:
    """Structure-scoped reference excerpt from oracle echo report."""
    echo = backend.get("echo_encounter") or {}
    hidden = backend.get("hidden_eval") or {}
    structure = hidden.get("structure") or echo.get("structure") or ""
    report = (backend.get("oracle") or {}).get("echo_report") or ""
    extracted = extract_structure_excerpt(structure, report)
    if not extracted.get("excerpt") and report.strip():
        # Short normal reports ("normal biventricular cavity sizes ... no valvular
        # pathology") name no structure keyword, so nothing is picked out. The whole
        # report is then short and all of it is relevant: use it (added 2026-11-18;
        # affected 2 additions cases, which had no GREEN score before).
        extracted = {**extracted, "excerpt": report.strip(), "sentences": [report.strip()],
                     "fallback": "whole_report"}
    return {
        "case_id": backend.get("case_id"),
        "structure": structure,
        "physician_objective": backend.get("physician_objective"),
        "structure_excerpt": extracted.get("excerpt"),
        "structure_sentences": extracted.get("sentences") or [],
        "structure_keywords": extracted.get("keywords") or [],
        "excerpt_fallback": extracted.get("fallback"),
        # EchoQA labels kept for audit / secondary comparison only.
        "echoqa_question": hidden.get("question"),
        "echoqa_answer": hidden.get("answer"),
        "question_type": hidden.get("question_type"),
    }
