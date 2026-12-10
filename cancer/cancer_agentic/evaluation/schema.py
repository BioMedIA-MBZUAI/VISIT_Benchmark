"""Tier 2 schemas: the findings a reference report may state, per cancer.

The liver schema is the original; kidney was built the same way from what the
kidney reference reports actually contain (see KIDNEY_FIELDS).

The reference reports are short, unstructured and often partial, so the schema
is used asymmetrically: a case is scored only on the fields its reference
actually states (and that can be judged from one CT). Fields the reference does
not mention are never scored, and extra content in a candidate report is never
penalised unless it contradicts a stated reference finding.
"""

from __future__ import annotations

from dataclasses import dataclass

# (key, description). Order is the order shown to the judge.
FIELDS: tuple[tuple[str, str], ...] = (
    ("lesion_presence",
     "Whether a liver lesion, mass or tumour is present (yes/no)."),
    ("lesion_count",
     "How many liver lesions: an exact number, or single / multiple / numerous."),
    ("lesion_size",
     "Size of the liver lesion(s): diameter or dimensions, e.g. 3.2 cm, largest 15 mm."),
    ("lesion_location",
     "Where the lesion(s) are: Couinaud segment(s) or lobe(s)."),
    ("lesion_characterization",
     "What the lesion is or how it looks: HCC, LI-RADS category, metastasis, "
     "cyst, hemangioma, arterial enhancement, washout, necrosis, etc."),
    ("vascular_invasion",
     "Tumour thrombus or invasion of the portal or hepatic veins (present or absent)."),
    ("liver_background",
     "Background liver disease: cirrhosis, steatosis, portal hypertension, "
     "morphology changes."),
    ("extrahepatic_disease",
     "Lymph node, distant metastasis or other-organ tumour involvement "
     "(present or absent)."),
    ("ascites",
     "Whether ascites is present (yes/no)."),
    ("treatment_related_changes",
     "Post-treatment changes visible on the CT: ablation zone, TACE/lipiodol, "
     "SIRT, resection, hepatectomy."),
)
FIELD_KEYS = tuple(key for key, _ in FIELDS)
FIELD_DESCRIPTIONS = dict(FIELDS)

# The reference must state at least one of these (and judgeable from one CT)
# for the case to be used in report scoring.
CORE_FIELDS = (
    "lesion_presence", "lesion_count", "lesion_size", "lesion_location",
    "lesion_characterization", "vascular_invasion",
)

REFERENCE_TYPES = (
    "diagnostic_imaging_report",   # describes what the scan shows
    "follow_up_comparison",        # mainly compares with earlier scans
    "treatment_or_procedure",      # SIRT planning, ablation or TACE procedure note
    "other",
)

VERDICTS = ("supported", "partially_supported", "contradicted", "not_mentioned")


# ----------------------------------------------------------------------------
# Kidney
#
# Built from the 40 CancerVerse kidney references (median 93 words). Unlike the
# liver set they are all kidney-focused (a mass in 40/40), state a side in 40/40
# and a size in 36/40, mention lymph nodes or metastases in about 60%, and
# sometimes give a T category (cT3, T1a), renal-vein or IVC thrombus, perirenal
# fat infiltration. None is a follow-up or a treatment note. Findings in other
# organs (liver cysts, adrenal adenoma, colitis) are common but off topic.

KIDNEY_FIELDS: tuple[tuple[str, str], ...] = (
    ("lesion_presence",
     "Whether a kidney mass, lesion or tumour is present (yes/no)."),
    ("lesion_count",
     "How many kidney tumours or masses: an exact number, or single / multiple, "
     "including a mass in each kidney."),
    ("lesion_size",
     "Size of the kidney tumour(s): diameter or dimensions, e.g. 1.6 x 1.5 x 1.9 cm, "
     "up to 5.7 cm, 120 mm."),
    ("lesion_side",
     "Which kidney holds the tumour(s): right, left or both."),
    ("lesion_location",
     "Where in the kidney: upper / lower pole, pars intermedia (mid kidney), cortical, "
     "exophytic, towards the hilum or renal sinus."),
    ("lesion_characterization",
     "What the tumour is or how it looks: renal cell carcinoma, suspicion of malignancy, "
     "enhancement, solid, necrotic, hyperdense, cystic, Bosniak, angiomyolipoma."),
    ("renal_vein_ivc_involvement",
     "Tumour thrombus or invasion of the renal vein or inferior vena cava, or an explicit "
     "statement that these are free (present or absent)."),
    ("local_extension",
     "Growth beyond the kidney into perirenal fat, renal pelvis, Gerota's fascia, the "
     "adrenal gland or neighbouring organs (present or absent)."),
    ("stage_category",
     "The T category the report assigns (T1a, T2, cT3, T3a ...). Only the T part; "
     "lymph nodes and metastases belong under nodal_or_distant_disease."),
    ("nodal_or_distant_disease",
     "Lymph node involvement or distant metastasis (present or absent), including N0 / M0 "
     "statements, in the abdomen, lungs, bones, liver or elsewhere."),
    ("other_renal_findings",
     "Other kidney findings: cysts, other lesions in the other kidney, stones, "
     "hydronephrosis, renal enlargement or atrophy, polycystic kidneys."),
)

KIDNEY_CORE_FIELDS = (
    "lesion_presence", "lesion_count", "lesion_size", "lesion_side", "lesion_location",
    "lesion_characterization", "renal_vein_ivc_involvement", "local_extension",
    "stage_category",
)


@dataclass(frozen=True)
class CancerSchema:
    cancer: str
    condition: str                # "liver cancer", used in the extraction prompt
    fields: tuple[tuple[str, str], ...]
    core_fields: tuple[str, ...]
    extraction_rules: str         # cancer-specific bullet lines for the annotator
    partial_examples: str         # example of a "partially_supported" candidate
    contradiction_examples: str   # example of a "contradicted" candidate
    region_rule: str              # how locations are compared
    judge_rules: str = ""         # extra bullet lines for the judge

    @property
    def field_keys(self) -> tuple[str, ...]:
        return tuple(key for key, _ in self.fields)

    @property
    def field_descriptions(self) -> dict[str, str]:
        return dict(self.fields)


LIVER_SCHEMA = CancerSchema(
    cancer="liver",
    condition="liver cancer",
    fields=FIELDS,
    core_fields=CORE_FIELDS,
    extraction_rules=(
        "- Findings about organs other than the liver count only under extrahepatic_disease "
        "or ascites.\n"
        "- Past treatment that is visible as a change on the scan (ablation zone, lipiodol, "
        "resection) belongs to treatment_related_changes; a plan for future treatment does not."
    ),
    partial_examples=(
        '(for example "multiple lesions" when the reference gives an exact number, '
        '"possible" or "indeterminate" when the reference is definite, or one of two segments)'
    ),
    contradiction_examples=(
        "(a different lesion count or segment, absence of a finding the reference states, "
        "presence of one the reference rules out)"
    ),
    region_rule="Segment or lobe references agree when they name the same region.",
)

KIDNEY_SCHEMA = CancerSchema(
    cancer="kidney",
    condition="kidney cancer",
    fields=KIDNEY_FIELDS,
    core_fields=KIDNEY_CORE_FIELDS,
    extraction_rules=(
        "- Findings about organs other than the kidney (liver, pancreas, adrenal gland, lung, "
        "bone, bowel) are ignored, except under nodal_or_distant_disease when the report calls "
        "them metastases or suspected spread, or under local_extension when it says the kidney "
        "tumour grows into them.\n"
        "- lesion_characterization is about the kidney tumour only, not about cysts or other "
        "organs.\n"
        "- lesion_count is stated only when the report gives a number or says single, solitary, "
        "multiple or bilateral. \"A mass\" or \"the mass\" is not a count.\n"
        "- A recommendation (MRI, biopsy, ultrasound) is not a finding."
    ),
    partial_examples=(
        '(for example "multiple lesions" when the reference gives an exact number, '
        '"possible" or "indeterminate" when the reference is definite, or "mass" when the '
        'reference says renal cell carcinoma)'
    ),
    contradiction_examples=(
        "(the other kidney, a different lesion count, absence of a finding the reference states, "
        "presence of one the reference rules out, a different T category)"
    ),
    region_rule=(
        "The side (right or left) must match; a location within the kidney (upper pole, "
        "pars intermedia, lower pole) agrees when it names the same region."
    ),
    judge_rules=(
        "- The title or framing of the candidate (\"kidney cancer assessment\", \"known renal "
        "tumour\") is not a finding.\n"
        "- A statement that the tumour does or does not overlap a structure (IVC, adrenal "
        "gland) is about that structure only: it does not cover the renal vein, and \"does "
        "not overlap\" says nothing about fat invasion.\n"
        "- A size-based T category that the candidate gives while saying it cannot assign a "
        "final T category is a statement about size only: \"partially_supported\" if it equals "
        "the reference category, \"contradicted\" if it differs and the reference category is "
        "size-defined (T1 or T2), otherwise \"not_mentioned\".\n"
        "- A tumour part outside the kidney mask is not an extension statement unless the "
        "candidate says the tumour extends beyond the kidney."
    ),
)

# ----------------------------------------------------------------------------
# Pancreas
#
# Built from the 32 CancerVerse pancreas references (median 82 words). All are
# pancreas-focused (a mass in 32/32), 27 name a carcinoma or other tumour type,
# 23 give a size, 26 place it in the head (the body is named once, the tail
# four times, mostly for an incidental IPMN), 22 describe bile or pancreatic
# duct dilatation, 22 describe vessel contact or occlusion, and about 70% mention
# lymph nodes or metastases. A T category is never given (cT2 once); there is no
# follow-up or treatment note. Findings in other organs are common but off topic.

PANCREAS_FIELDS: tuple[tuple[str, str], ...] = (
    ("lesion_presence",
     "Whether a pancreatic mass, lesion or tumour is present (yes/no)."),
    ("lesion_count",
     "How many pancreatic tumours or masses: an exact number, or single / multiple."),
    ("lesion_size",
     "Size of the pancreatic tumour: diameter or dimensions, e.g. 25 x 22 x 20 mm, 4.5 cm."),
    ("lesion_location",
     "Which part of the pancreas holds the tumour: head (including uncinate process), "
     "neck, body or tail."),
    ("lesion_characterization",
     "What the tumour is or how it looks: pancreatic carcinoma, adenocarcinoma, "
     "neuroendocrine tumour, IPMN, cystic, solid, hypodense, hypervascular."),
    ("vascular_involvement",
     "Contact, encasement, infiltration, occlusion or thrombosis of the superior "
     "mesenteric vein or artery, portal vein, confluence, celiac trunk, hepatic or "
     "splenic vessels, with the degree if given; or an explicit statement that vessels "
     "are free (present or absent)."),
    ("ductal_dilatation",
     "Dilatation or obstruction of the common bile duct, intrahepatic bile ducts or "
     "pancreatic duct, double-duct sign, gallbladder hydrops (present or absent)."),
    ("local_extension",
     "Growth beyond the pancreas into the duodenum, stomach, adrenal gland or other "
     "neighbouring organs, or an explicit statement that there is none (present or absent)."),
    ("stage_category",
     "The T category the report assigns (cT1, T2, ...). Only the T part; lymph nodes "
     "and metastases belong under nodal_or_distant_disease."),
    ("nodal_or_distant_disease",
     "Lymph node involvement or distant metastasis (present or absent), including "
     "N0 / M0 statements, peritoneal carcinomatosis, and liver, lung or bone metastases."),
    ("other_pancreatic_findings",
     "Other pancreas findings: additional cysts or IPMN, atrophy, pancreatitis, "
     "calcification, post-obstructive changes of the gland."),
)

PANCREAS_CORE_FIELDS = (
    "lesion_presence", "lesion_count", "lesion_size", "lesion_location",
    "lesion_characterization", "vascular_involvement", "ductal_dilatation",
    "local_extension", "stage_category",
)

PANCREAS_SCHEMA = CancerSchema(
    cancer="pancreas",
    condition="pancreatic cancer",
    fields=PANCREAS_FIELDS,
    core_fields=PANCREAS_CORE_FIELDS,
    extraction_rules=(
        "- Findings about organs other than the pancreas (liver, lung, kidney, bile ducts, "
        "gallbladder, bowel, bone) are ignored, except: bile duct and gallbladder changes "
        "caused by the tumour go under ductal_dilatation; other-organ findings the report "
        "calls metastases or suspected spread go under nodal_or_distant_disease; growth of the "
        "tumour into a neighbouring organ goes under local_extension.\n"
        "- lesion_* fields describe the main pancreatic tumour. A separate incidental "
        "pancreatic lesion (for example a side-branch IPMN) goes under "
        "other_pancreatic_findings.\n"
        "- lesion_count is stated only when the report gives a number or says single, solitary "
        "or multiple. \"A mass\" or \"the mass\" is not a count.\n"
        "- A recommendation (MRI, EUS, biopsy) is not a finding."
    ),
    partial_examples=(
        '(for example "multiple lesions" when the reference gives an exact number, '
        '"possible" or "indeterminate" when the reference is definite, or "mass" when the '
        'reference says pancreatic carcinoma)'
    ),
    contradiction_examples=(
        "(a different part of the pancreas, a different lesion count, absence of a finding "
        "the reference states, presence of one the reference rules out, a different T category)"
    ),
    region_rule=(
        "Head, neck, body and tail must match; the uncinate process counts as the head."
    ),
    judge_rules=(
        "- The title or framing of the candidate (\"pancreatic cancer assessment\", \"known "
        "pancreatic tumour\") is not a finding.\n"
        "- A statement that the tumour does or does not overlap a structure (for example the "
        "celiac trunk) is about that structure only: it does not cover the superior "
        "mesenteric or portal veins, and \"does not overlap\" says nothing about contact "
        "degree or encasement.\n"
        "- A size-based T category that the candidate gives while saying it cannot assign a "
        "final T category is a statement about size only: \"partially_supported\" if it equals "
        "the reference category, \"contradicted\" if it differs and the reference category is "
        "size-defined (T1 or T2), otherwise \"not_mentioned\".\n"
        "- Tumour volume outside the pancreas mask is not an extension statement unless the "
        "candidate says the tumour extends beyond the pancreas.\n"
        "- A candidate that reports no duct, bile duct or vessel information at all has not "
        "mentioned those findings."
    ),
)

SCHEMAS = {"liver": LIVER_SCHEMA, "kidney": KIDNEY_SCHEMA, "pancreas": PANCREAS_SCHEMA}


def get_schema(cancer: str) -> CancerSchema:
    try:
        return SCHEMAS[cancer]
    except KeyError:
        raise ValueError(
            f"No Tier 2 schema for cancer {cancer!r}; available: {sorted(SCHEMAS)}"
        ) from None
