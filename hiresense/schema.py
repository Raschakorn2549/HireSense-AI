"""What every extractor returns — the rules baseline (step 2.2) and the LLM (step 2.4).

One shape for both, so the scoring script cannot favour either. Every item carries the line
numbers it came from (hiresense.pdf_text numbering). The LLM does not produce this directly:
it answers in `LLMResume` (below), and hiresense.evidence keeps only what the resume supports.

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


class OOVSkill(BaseModel):
    text: str                                 # a skill the taxonomy does not know, as written
    lines: list[int] = Field(min_length=1)


class Extraction(BaseModel):
    resume_id: str
    system: str                               # e.g. "rules-v1", "qwen3.5:4b/prompt-v1"
    skills: list[Skill] = []
    experience: list[Job] | None = None       # None = not attempted
    education: list[Education] | None = None
    oov: list[OOVSkill] | None = None         # not scored; feeds taxonomy work


# ---------------------------------------------------------------------------
# What the LLM is asked to return (step 2.3). It is NOT trusted: hiresense.evidence checks
# every item against the resume and turns what survives into an Extraction.
#
# The model writes skill names as they appear ("Docker"), not taxonomy ids: it never has to
# memorise 118 ids, and mapping names to ids stays in deterministic code.
# Descriptions are part of the prompt — structured output sends them to the model.
# ---------------------------------------------------------------------------

class Evidence(BaseModel):
    line: int = Field(description="Line number Lnnn of the resume where the quote starts.")
    end_line: int | None = Field(default=None, description=(
        "Only if the quote runs onto the next line(s): the last line number. At most 2 lines after `line`."))
    quote: str = Field(min_length=1, max_length=300, description=(
        "Words copied exactly from those lines. Do not paraphrase. Use '...' to skip words."))


class LLMSkill(BaseModel):
    name: str = Field(description="The skill exactly as the resume writes it, e.g. 'PostgreSQL'.")
    evidence: list[Evidence] = Field(min_length=1, description="Where the resume states this skill.")


class LLMJob(BaseModel):
    title: str | None = Field(default=None, description="Job title as written.")
    employer: str | None = Field(default=None, description="Employer as written.")
    start: str | None = Field(default=None, description="Start as YYYY-MM, or YYYY if no month is given.")
    end: str | None = Field(default=None, description="End as YYYY-MM or YYYY; null if the job is current.")
    current: bool = Field(default=False, description="True only if the resume says Present / Current / Now.")
    evidence: list[Evidence] = Field(min_length=1, description="Quotes containing the title, employer and dates.")


class LLMEducation(BaseModel):
    degree: Degree | None = Field(default=None, description="Level of the degree.")
    field: str | None = Field(default=None, description="Field of study as written, e.g. 'Computer Science'.")
    institution: str | None = Field(default=None, description="Institution as written.")
    end_year: int | None = Field(default=None, description="Year finished, or expected to finish.")
    expected: bool = Field(default=False, description="True if the resume says the degree is expected / in progress.")
    evidence: list[Evidence] = Field(min_length=1, description="Quotes containing the degree, field, institution and year.")


class LLMResume(BaseModel):
    """Everything the resume STATES. Never infer: Django does not imply Python. Skills the
    person only wants to learn, is interested in, or says they lack are not skills."""
    skills: list[LLMSkill] = Field(default_factory=list)
    experience: list[LLMJob] = Field(default_factory=list)
    education: list[LLMEducation] = Field(default_factory=list)
