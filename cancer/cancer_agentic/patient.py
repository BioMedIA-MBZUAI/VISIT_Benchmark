"""A deliberately restricted patient role."""

from __future__ import annotations

import re

from cancer_agentic.dataset import CancerCase
from cancer_agentic.prompts import patient_system_prompt


class PatientAgent:
    """Rule-grounded patient that can disclose only age and sex."""

    def __init__(self, case: CancerCase) -> None:
        self.case = case
        self.system_prompt = patient_system_prompt(case.cancer)

    def answer(self, question: str) -> str:
        text = question.lower()
        asks_age = bool(re.search(r"\b(age|old|birth|demographic)", text))
        asks_sex = bool(re.search(r"\b(sex|gender|male|female|demographic)", text))

        facts: list[str] = []
        if asks_age:
            # An age may be text such as "above 89".
            facts.append(f"I am {self.case.age} years old.")
        if asks_sex:
            sex = {"M": "male", "F": "female"}.get(
                self.case.sex.upper(), self.case.sex
            )
            facts.append(f"My sex is {sex}.")
        if facts:
            return " ".join(facts)
        return "I can only provide my age and sex."
