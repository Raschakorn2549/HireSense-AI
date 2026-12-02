"""What every extractor returns — the rules baseline (step 2.2) and the LLM (step 2.4).

One shape for both, so the scoring script cannot favour either. Every item carries the line
numbers it came from (hiresense.pdf_text numbering). Step 2.3 adds the evidence check that
drops items whose lines do not contain what they claim.

Fields an extractor does not attempt are left as None, and the scorer reports them as
"not attempted" rather than as wrong.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Degree = Literal["high_school", "vocational", "bachelor", "master", "phd"]


class Skill(BaseModel):
    id: str                                   # taxonomy id (normalized)
    lines: list[int] = Field(min_length=1)
    listed_only: bool = False                 # no evidence of use outside skills / summary


class Job(BaseModel):
    title: str | None = None
    employer: str | None = None
    start: str | None = None                  # "YYYY-MM"
    end: str | None = None                    # "YYYY-MM"; None while current
    current: bool = False
    lines: list[int] = Field(min_length=1)


class Education(BaseModel):
    degree: Degree | None = None
    field: str | None = None
    institution: str | None = None
    end_year: int | None = None
    expected: bool = False
    lines: list[int] = Field(min_length=1)


class Extraction(BaseModel):
    resume_id: str
    system: str                               # e.g. "rules-v1", "qwen3.5:4b/prompt-v1"
    skills: list[Skill] = []
    experience: list[Job] | None = None       # None = not attempted
    education: list[Education] | None = None
