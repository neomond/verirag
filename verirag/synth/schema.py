"""Typed task schema (pydantic) — every generated item is validated against it."""
from __future__ import annotations

from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

Skill = Literal["lookup", "boolean", "comparison", "multi_hop", "aggregation", "unanswerable"]
Domain = Literal["plan", "device", "region", "outage"]
Difficulty = Literal["easy", "medium", "hard"]
AnswerType = Literal["number", "string", "set", "bool", "unanswerable"]

UNANSWERABLE = "UNANSWERABLE"


class Evidence(BaseModel):
    doc_id: str
    span: str  # exact substring that must exist in the doc (verified by QC)


class Task(BaseModel):
    id: str
    question: str = Field(min_length=10, max_length=300)
    answer: str
    answer_type: AnswerType
    skill: Skill
    domain: Domain
    difficulty: Difficulty
    gold_docs: list[str]
    evidence: list[Evidence]
    template_id: str
    generator: str = "fact_template"
    prompt_version: str | None = None
    tolerance: float = 0.0  # numeric tolerance for graders

    @field_validator("gold_docs")
    @classmethod
    def _unanswerable_has_no_gold(cls, v, info):
        if info.data.get("answer_type") == "unanswerable" and v:
            raise ValueError("unanswerable tasks must have no gold docs")
        if info.data.get("answer_type") != "unanswerable" and not v:
            raise ValueError("answerable tasks need gold docs")
        return v

    @property
    def cell(self) -> tuple[str, str, str]:
        return (self.skill, self.domain, self.difficulty)


def load_taxonomy(path: str = "configs/taxonomy.yaml") -> dict:
    with open(path) as f:
        tax = yaml.safe_load(f)
    invalid = {tuple(x) for x in tax.get("invalid_cells", [])}
    cells = [(s, d, lvl) for s, spec in tax["skills"].items() for d in tax["domains"]
             for lvl in spec["difficulty"] if (s, d) not in invalid]
    tax["cells"] = cells
    return tax
