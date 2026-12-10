"""Tier 2: reference-anchored, claim-level scoring with an LLM judge.

1. extract_reference: the judge reads a reference report and fills the schema
   (what the reference states, in short form, with a quote). Humans can review
   and override this step.
2. judge_candidate: for each stated, CT-assessable reference finding the judge
   decides whether a candidate report supports, partly supports, contradicts or
   does not mention it. The judge never sees which system wrote the candidate.
3. aggregate: recall and contradiction rates with bootstrap intervals, paired
   comparison between systems, and agreement between judges.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from cancer_agentic.evaluation.judge import JudgeError, LLMJudge
from cancer_agentic.evaluation.schema import REFERENCE_TYPES, VERDICTS, get_schema
from cancer_agentic.evaluation.stats import bootstrap_ci, cohen_kappa, paired_bootstrap_difference

_EXTRACTION_TEMPLATE = """You are a careful radiology annotator. You read ONE reference report \
about a patient with {condition} and record which findings it explicitly states.

Rules:
- Record only what the report explicitly says. Never infer or add medical knowledge.
- Keep numbers and units exactly as written.
- "evidence" is a short verbatim quote (at most 25 words) from the report; empty if not stated.
- "assessable_from_single_ct" is true only when the finding could be judged from a single \
abdominal CT. Set it to false when it depends on an earlier scan (regression, progression, \
stable, new), on clinical, laboratory or pathology information, or when it is a treatment \
decision, plan or recommendation.
{specific_rules}
- Answer with one JSON object and nothing else."""


def extraction_system(cancer: str = "liver") -> str:
    schema = get_schema(cancer)
    return _EXTRACTION_TEMPLATE.format(
        condition=schema.condition, specific_rules=schema.extraction_rules
    )


EXTRACTION_SYSTEM = extraction_system("liver")


def extraction_user_prompt(reference_report: str, cancer: str = "liver") -> str:
    schema = get_schema(cancer)
    fields = "\n".join(f'- "{k}": {d}' for k, d in schema.fields)
    return (
        f"Fields:\n{fields}\n\n"
        "Return JSON of this shape:\n"
        '{"reference_type": one of ' + json.dumps(list(REFERENCE_TYPES)) + ",\n"
        ' "fields": {"<field key>": {"stated": true or false, "value": "short text or empty", '
        '"assessable_from_single_ct": true or false, "evidence": "verbatim quote or empty"}, ...}}\n'
        "Include every field key listed above.\n\n"
        f"REFERENCE REPORT:\n\"\"\"\n{reference_report}\n\"\"\""
    )


def validate_extraction(obj: dict[str, Any], cancer: str = "liver") -> str | None:
    if obj.get("reference_type") not in REFERENCE_TYPES:
        return f"reference_type must be one of {list(REFERENCE_TYPES)}"
    fields = obj.get("fields")
    if not isinstance(fields, dict):
        return "fields must be an object"
    for key in get_schema(cancer).field_keys:
        entry = fields.get(key)
        if not isinstance(entry, dict) or not isinstance(entry.get("stated"), bool):
            return f'field "{key}" must be an object with a boolean "stated"'
        if entry["stated"] and not isinstance(entry.get("assessable_from_single_ct"), bool):
            return f'field "{key}" needs a boolean "assessable_from_single_ct"'
    return None


def extract_reference(
    judge: LLMJudge, reference_report: str, cancer: str = "liver"
) -> dict[str, Any]:
    result = judge.ask_json(
        extraction_system(cancer),
        extraction_user_prompt(reference_report, cancer),
        validate=lambda obj: validate_extraction(obj, cancer),
    )
    return normalise_extraction(result, cancer)


def normalise_extraction(result: dict[str, Any], cancer: str = "liver") -> dict[str, Any]:
    """Keep only schema fields and add the derived `scorable` flags."""
    schema = get_schema(cancer)
    FIELD_KEYS = schema.field_keys
    fields = {}
    for key in FIELD_KEYS:
        entry = result["fields"][key]
        stated = bool(entry["stated"])
        assessable = bool(entry.get("assessable_from_single_ct", False)) if stated else False
        fields[key] = {
            "stated": stated,
            "value": str(entry.get("value") or ""),
            "assessable_from_single_ct": assessable,
            "evidence": str(entry.get("evidence") or ""),
            "scorable": stated and assessable,
        }
    scorable_core = [k for k in schema.core_fields if fields[k]["scorable"]]
    return {
        "reference_type": result["reference_type"],
        "fields": fields,
        "usable": bool(scorable_core),
        "scorable_fields": [k for k in FIELD_KEYS if fields[k]["scorable"]],
    }


_JUDGE_TEMPLATE = """You are a careful radiology evaluator. You are given findings stated in a \
REFERENCE report and a CANDIDATE report about the same patient. For each reference finding \
decide how the candidate report treats it.

Verdicts:
- "supported": the candidate states the same finding. Compare meaning, not wording.
- "partially_supported": consistent with the reference but less specific, hedged, or only \
covering part of it {partial_examples}.
- "contradicted": the candidate explicitly states something incompatible with the reference \
finding {contradiction_examples}.
- "not_mentioned": the candidate says nothing about it, or only declines to assess it.

Rules:
- Judge only the listed findings. Ignore everything else in the candidate, including extra \
findings, and never penalise extra content.
- Exact counts must match for "supported". Sizes agree within about 20% or 5 mm. {region_rule}
- A reference "no X" is supported only if the candidate explicitly says there is no X.
- Disclaimers, limitations and caveats ("overlap does not by itself indicate invasion", \
"cannot be assessed", "requires pathology") are not statements about the finding: \
use "not_mentioned" for them.
- Numbers produced by automated tools in the candidate count as statements.
- "candidate_evidence" is a short verbatim quote (at most 25 words) from the candidate that \
justifies the verdict; empty for "not_mentioned".
{judge_rules}- Answer with one JSON object and nothing else."""


def judge_system(cancer: str = "liver") -> str:
    schema = get_schema(cancer)
    return _JUDGE_TEMPLATE.format(
        partial_examples=schema.partial_examples,
        contradiction_examples=schema.contradiction_examples,
        region_rule=schema.region_rule,
        judge_rules=(schema.judge_rules + "\n") if schema.judge_rules else "",
    )


JUDGE_SYSTEM = judge_system("liver")


def judge_user_prompt(
    findings: dict[str, dict[str, Any]], candidate_report: str, cancer: str = "liver"
) -> str:
    descriptions = get_schema(cancer).field_descriptions
    lines = []
    for key, entry in findings.items():
        lines.append(
            f'- "{key}" ({descriptions[key]}) reference states: {entry["value"] or "(see quote)"}'
            f' | quote: "{entry["evidence"]}"'
        )
    return (
        "REFERENCE FINDINGS:\n" + "\n".join(lines) + "\n\n"
        'Return JSON: {"verdicts": [{"key": "<field key>", "verdict": one of '
        + json.dumps(list(VERDICTS))
        + ', "candidate_evidence": "verbatim quote or empty", "reason": "one short sentence"}, ...]}\n'
        "Give exactly one verdict for every finding above.\n\n"
        f'CANDIDATE REPORT:\n"""\n{candidate_report}\n"""'
    )


def judge_candidate(
    judge: LLMJudge, extraction: dict[str, Any], candidate_report: str, cancer: str = "liver"
) -> list[dict[str, Any]]:
    findings = {k: extraction["fields"][k] for k in extraction["scorable_fields"]}
    expected = list(findings)

    def validate(obj: dict[str, Any]) -> str | None:
        verdicts = obj.get("verdicts")
        if not isinstance(verdicts, list):
            return "verdicts must be a list"
        seen = [v.get("key") for v in verdicts if isinstance(v, dict)]
        if sorted(seen) != sorted(expected):
            return f"need exactly one verdict for each of {expected}, got {seen}"
        for v in verdicts:
            if v.get("verdict") not in VERDICTS:
                return f"verdict must be one of {list(VERDICTS)}"
        return None

    result = judge.ask_json(
        judge_system(cancer), judge_user_prompt(findings, candidate_report, cancer),
        validate=validate,
    )
    by_key = {v["key"]: v for v in result["verdicts"]}
    return [
        {
            "key": key,
            "verdict": by_key[key]["verdict"],
            "candidate_evidence": str(by_key[key].get("candidate_evidence") or ""),
            "reason": str(by_key[key].get("reason") or ""),
        }
        for key in expected
    ]


# ----------------------------------------------------------------------------
# Aggregation


def case_scores(verdicts: list[dict[str, Any]]) -> dict[str, float | int]:
    n = len(verdicts)
    count = lambda name: sum(v["verdict"] == name for v in verdicts)  # noqa: E731
    supported, partial = count("supported"), count("partially_supported")
    return {
        "n_findings": n,
        "strict_recall": supported / n,
        "lenient_recall": (supported + partial) / n,
        "contradiction_rate": count("contradicted") / n,
        "supported": supported,
        "partially_supported": partial,
        "contradicted": count("contradicted"),
        "not_mentioned": count("not_mentioned"),
    }


def aggregate(
    judgments: list[dict[str, Any]], *, reference_extraction: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """judgments: rows {system, judge, case_id, verdicts | error}."""
    usable_cases = sorted(c for c, e in reference_extraction.items() if e["usable"])
    systems = sorted({j["system"] for j in judgments})
    judges = sorted({j["judge"] for j in judgments})
    index = {(j["system"], j["judge"], j["case_id"]): j for j in judgments}

    summary: dict[str, Any] = {
        "n_cases_with_reference": len(reference_extraction),
        "n_usable_cases": len(usable_cases),
        "usable_cases": usable_cases,
        "reference_types": _count(e["reference_type"] for e in reference_extraction.values()),
        "findings_per_field": _count(
            k for e in reference_extraction.values() if e["usable"] for k in e["scorable_fields"]
        ),
        "systems": {},
        "paired_differences": {},
        "judge_agreement": {},
    }
    per_case: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for system in systems:
        for judge in judges:
            rows = {}
            errors = []
            for case_id in usable_cases:
                row = index.get((system, judge, case_id))
                if row is None:
                    continue
                if "error" in row:
                    errors.append(case_id)
                    continue
                rows[case_id] = case_scores(row["verdicts"])
            per_case[(system, judge)] = rows
            all_verdicts = [
                v for case_id in rows for v in index[(system, judge, case_id)]["verdicts"]
            ]
            by_field: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for v in all_verdicts:
                by_field[v["key"]][v["verdict"]] += 1
                by_field[v["key"]]["n"] += 1
            summary["systems"].setdefault(system, {})[judge] = {
                "n_cases_judged": len(rows),
                "judge_errors": errors,
                "n_findings": len(all_verdicts),
                "strict_recall_by_case": bootstrap_ci([r["strict_recall"] for r in rows.values()]),
                "lenient_recall_by_case": bootstrap_ci([r["lenient_recall"] for r in rows.values()]),
                "contradiction_rate_by_case": bootstrap_ci(
                    [r["contradiction_rate"] for r in rows.values()]
                ),
                "verdict_counts": _count(v["verdict"] for v in all_verdicts),
                "by_field": {k: dict(v) for k, v in sorted(by_field.items())},
            }
    for judge in judges:
        for i, a in enumerate(systems):
            for b in systems[i + 1 :]:
                shared = sorted(set(per_case[(a, judge)]) & set(per_case[(b, judge)]))
                summary["paired_differences"].setdefault(f"{a} minus {b}", {})[judge] = {
                    metric: paired_bootstrap_difference(
                        [per_case[(a, judge)][c][metric] for c in shared],
                        [per_case[(b, judge)][c][metric] for c in shared],
                    )
                    for metric in ("strict_recall", "lenient_recall", "contradiction_rate")
                }
    for system in systems:
        for i, ja in enumerate(judges):
            for jb in judges[i + 1 :]:
                pairs = []
                for case_id in usable_cases:
                    ra, rb = index.get((system, ja, case_id)), index.get((system, jb, case_id))
                    if ra and rb and "verdicts" in ra and "verdicts" in rb:
                        va = {v["key"]: v["verdict"] for v in ra["verdicts"]}
                        vb = {v["key"]: v["verdict"] for v in rb["verdicts"]}
                        pairs += [(va[k], vb[k]) for k in va if k in vb]
                summary["judge_agreement"][f"{system}: {ja} vs {jb}"] = {
                    "n_findings": len(pairs),
                    "raw_agreement": (
                        sum(x == y for x, y in pairs) / len(pairs) if pairs else None
                    ),
                    "cohen_kappa": cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs]),
                }
    return summary


def _count(items) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        counts[item] += 1
    return dict(sorted(counts.items()))


__all__ = [
    "JudgeError", "aggregate", "case_scores", "extract_reference", "judge_candidate",
    "normalise_extraction", "validate_extraction",
]
