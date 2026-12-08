"""What every extractor returns — the rules baseline (step 2.2) and the LLM (step 2.4).

One shape for both, so the scoring script cannot favour either. Every item carries the line
numbers it came from (hiresense.pdf_text numbering). The LLM does not produce this directly:
it answers in `LLMResume` (below), and hiresense.evidence keeps only what the resume supports.

Fields an extractor does not attempt are left as None, and the scorer reports them as
"not attempted" rather than as wrong.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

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
    not_attempted: list[str] = []             # fields this system never fills, e.g. "job.title"


# ---------------------------------------------------------------------------
# What the LLM is asked to return (step 2.3). It is NOT trusted: hiresense.evidence checks
# every item against the resume and turns what survives into an Extraction.
#
# The model writes skill names as they appear ("Docker"), not taxonomy ids: it never has to
# memorise 118 ids, and mapping names to ids stays in deterministic code.
# Descriptions are part of the prompt — structured output sends them to the model.
# ---------------------------------------------------------------------------

def _every_field_required(schema: dict) -> None:
    """In the JSON schema the MODEL sees, every field is required (it may still say null).

    prompt-v1 finding (S-001, qwen3.5:4b): with optional fields the model quoted
    "Backend Developer Mar 2022 – Present" as evidence and still left title and dates null.
    Python code can still build these objects with defaults."""
    schema["required"] = list(schema.get("properties", {}))


_FOR_MODEL = ConfigDict(json_schema_extra=_every_field_required)


class Evidence(BaseModel):
    model_config = _FOR_MODEL
    line: int = Field(description="Line number Lnnn of the resume where the quote starts.")
    end_line: int | None = Field(default=None, description=(
        "null unless the quote runs onto the next line(s): then the last line number, at most 2 after `line`."))
    quote: str = Field(min_length=1, max_length=300, description=(
        "Words copied exactly from those lines. Do not paraphrase. Use '...' to skip words."))


# Evidence comes FIRST in each item: the model quotes the line, then copies values out of it.
#
# Every list has a maximum length. prompt-v2 finding (S-002, qwen3.5:4b): the model repeated the
# same item until the 4,096-token limit cut the JSON off. Ollama turns maxItems into the decoding
# grammar, so the model is FORCED to close the list — it cannot loop forever.
MAX_SKILLS, MAX_JOBS, MAX_DEGREES, MAX_QUOTES = 40, 10, 5, 3


class LLMSkill(BaseModel):
    model_config = _FOR_MODEL
    evidence: list[Evidence] = Field(min_length=1, max_length=2, description="Where the resume states this ONE skill.")
    name: str = Field(description="ONE skill, exactly as written in the quote, e.g. 'PostgreSQL'.")


class LLMJob(BaseModel):
    model_config = _FOR_MODEL
    evidence: list[Evidence] = Field(min_length=1, max_length=MAX_QUOTES, description=(
        "Quote EVERY line the values come from: the title line, the employer line and the dates line "
        "(they are often different lines)."))
    title: str | None = Field(default=None, description="Job title, copied from the quotes.")
    employer: str | None = Field(default=None, description="Employer, copied from the quotes.")
    start: str | None = Field(default=None, description="Start date from the quotes as YYYY-MM (YYYY if no month).")
    end: str | None = Field(default=None, description="End date from the quotes as YYYY-MM; null if current.")
    current: bool = Field(default=False, description="true only if the quotes say Present / Current / Now.")


class LLMEducation(BaseModel):
    model_config = _FOR_MODEL
    evidence: list[Evidence] = Field(min_length=1, max_length=MAX_QUOTES, description=(
        "Quote EVERY line the values come from, starting with the degree line (e.g. 'B.Sc. ...')."))
    degree: Degree | None = Field(default=None, description="Level of the degree named in the quotes.")
    field: str | None = Field(default=None, description=(
        "Subject of the degree copied from the quotes, e.g. 'Computer Science'. Never a section heading."))
    institution: str | None = Field(default=None, description="Institution, copied from the quotes.")
    end_year: int | None = Field(default=None, description="Year finished or expected, from the quotes.")
    expected: bool = Field(default=False, description="true if the quotes say expected / in progress.")


class LLMResume(BaseModel):
    """Everything the resume STATES. Never infer: Django does not imply Python. Skills the
    person only wants to learn, is interested in, or says they lack are not skills."""
    model_config = _FOR_MODEL
    skills: list[LLMSkill] = Field(default_factory=list, max_length=MAX_SKILLS, description=(
        "One item per skill, each skill once."))
    experience: list[LLMJob] = Field(default_factory=list, max_length=MAX_JOBS, description="One item per job.")
    education: list[LLMEducation] = Field(default_factory=list, max_length=MAX_DEGREES, description="One item per degree.")


class LLMStructure(BaseModel):
    """The resume's jobs and degrees only — what it STATES, never inferred.

    Step 3.0 (hybrid): skills come from the rules, so the model no longer spends its output on
    them. On real resumes the 40 skill slots used up the token budget before the model reached
    jobs and education (findings #39)."""
    model_config = _FOR_MODEL
    experience: list[LLMJob] = Field(default_factory=list, max_length=MAX_JOBS, description="One item per job.")
    education: list[LLMEducation] = Field(default_factory=list, max_length=MAX_DEGREES, description="One item per degree.")

    def as_resume(self) -> LLMResume:
        return LLMResume(experience=self.experience, education=self.education)
