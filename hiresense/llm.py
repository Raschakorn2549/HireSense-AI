"""Step 2.4 — reading a resume with a language model, behind one small interface.

    resume lines ──► Prompt ──► Reader.read() ──► LLMResume ──► evidence.verify() ──► Extraction

A Reader is anything that turns a prompt into an LLMResume: the mock readers in
hiresense.mock_llm (tests, no model needed) or OllamaReader (a local model). Swapping models
is a config change, not a code change.

prompt-v4 is the hybrid (step 3.0): the model answers in LLMStructure (jobs and degrees only)
and the skills come from the rules (hiresense.baseline, rules-v2). `check_answer` joins the two.

The model never sees identity sections (name, contact, pronouns, personal details) or hidden
text: `ResumeText.numbered(exclude=IDENTITY_SECTIONS)` leaves them out but keeps the original
line numbers, so its citations still point at the right lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from hiresense.baseline import extract_skills
from hiresense.evidence import Check, verify
from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText
from hiresense.schema import Extraction, LLMResume, LLMStructure

# prompt-v1: fields optional, evidence last  -> on S-001 the model quoted jobs but left every
#            field null (job and education scores 0).
# prompt-v2: evidence first, every field required, rule 1b. Tuned on dev only.
# prompt-v3: maxItems on every list (qwen looped on S-002 until the token limit); one skill per
#            item, each once (qwen grouped skills under "skills" / "Python"); quote every line
#            a value comes from (granite quoted the title line and lost the employer below it);
#            field is never a heading (granite answered "education"); a worked example built
#            from an invented resume — never from dataset lines. Tuned on dev only.
# prompt-v4: the hybrid (step 3.0). The model reads jobs and degrees only (LLMStructure); skills
#            come from the rules (rules-v2). On real resumes v3 spent its 4,096 output tokens on
#            40 skill quotes before reaching jobs and education (findings #39).
#            Rule 1 names the Lnnn label: on S-004 (first line shown is L003) the first draft
#            counted lines itself (1, 3, 5, ...) with right values on wrong lines. The example's
#            job spans three lines, each quoted on its own: with the title and dates on one
#            example line, the model glued S-004's title and dates into one quote that is on no
#            line. Tuned on dev only.
PROMPT_VERSION = "prompt-v3"        # the default for the Phase 2 scripts
HYBRID_SKILLS = "rules-v2"          # where prompt-v4's skills come from

SYSTEM_PROMPT = """\
You read one resume and report only what it states. Your answer is checked line by line
against the resume; anything you cannot quote is thrown away.

Rules
1. Every item needs evidence: the line number (L012 -> 12) and words copied EXACTLY from that
   line. Never paraphrase. If a sentence runs onto the next line, give end_line.
2. Quote first, then fill in every field by copying it out of your quotes. Quote EVERY line a
   value comes from: a job's title, employer and dates are often on three different lines.
   Leave a field null only when the resume really does not give it.
3. State, do not infer. "Django" does not mean Python; "pandas" does not mean Python.
4. Not skills: things the person wants to learn, is interested in, is currently learning,
   or says they have no experience with. Job titles and section headings are not skills.
5. Skills: ONE skill per item, each skill only once, written as the resume writes it.
   Skills are tools, languages, frameworks, platforms, methods and soft skills the person
   lists or describes using.
6. Experience: one item per job. Dates as YYYY-MM (or YYYY if no month). If the job is
   current ("Present"), end is null and current is true.
7. Education: one item per degree; quote the degree line ("B.Sc. ...", "Master of ...").
   field is the subject studied, never a section heading. "expected" -> expected true.
8. If something is not in the resume, use null. Do not guess. Never repeat an item.

Example (an invented resume, only to show the shape of the answer)
  L004 | SKILLS
  L005 | Java, Kotlin
  L007 | Mobile Developer · Mar 2021 – Present
  L008 | Fictional Apps Ltd
  L009 | Built Android apps in Kotlin. Eager to learn Flutter.
  L011 | B.A. Interaction Design, Fictional College, 2019
Answer:
  skills: [{evidence: [{line: 5, quote: "Java"}], name: "Java"},
           {evidence: [{line: 9, quote: "Built Android apps in Kotlin"}], name: "Kotlin"}]
           (no Flutter: it is only wanted)
  experience: [{evidence: [{line: 7, quote: "Mobile Developer · Mar 2021 – Present"},
                           {line: 8, quote: "Fictional Apps Ltd"}],
                title: "Mobile Developer", employer: "Fictional Apps Ltd",
                start: "2021-03", end: null, current: true}]
  education: [{evidence: [{line: 11, quote: "B.A. Interaction Design, Fictional College, 2019"}],
               degree: "bachelor", field: "Interaction Design", institution: "Fictional College",
               end_year: 2019, expected: false}]
"""


SYSTEM_PROMPT_V4 = """\
You read one resume and report its JOBS and DEGREES, exactly as it states them. Your answer is
checked line by line against the resume; anything you cannot quote is thrown away.
Do not list skills: they are read separately.

Rules
1. Every item needs evidence: the line number and words copied EXACTLY from that line.
   The line number is the label printed in front of the line (L021 -> 21). Never count lines
   yourself: the first line shown is often not L001. Never paraphrase. end_line is null
   unless the quote itself runs onto the next line.
2. Quote first, then fill in every field by copying it out of your quotes. Quote EVERY line a
   value comes from: a job's title, employer and dates are often on three different lines.
   Leave a field null only when the resume really does not give it.
3. Experience: one item per job. Dates as YYYY-MM (or YYYY if no month). If the job is
   current ("Present"), end is null and current is true.
4. Education: one item per degree; quote the degree line ("B.Sc. ...", "Master of ...").
   field is the subject studied, never a section heading. "expected" -> expected true.
5. If something is not in the resume, use null. Do not guess. Never repeat an item.

Example (an invented resume, only to show the shape of the answer)
  L004 | SKILLS
  L005 | Java, Kotlin
  L007 | Mobile Developer
  L008 | Fictional Apps Ltd, Chiang Mai
  L009 | Mar 2021 – Present
  L010 | Built Android apps in Kotlin.
  L012 | B.A. Interaction Design, Fictional College, 2019
Answer:
  experience: [{evidence: [{line: 7, quote: "Mobile Developer"},
                           {line: 8, quote: "Fictional Apps Ltd"},
                           {line: 9, quote: "Mar 2021 – Present"}],
                title: "Mobile Developer", employer: "Fictional Apps Ltd",
                start: "2021-03", end: null, current: true}]
  education: [{evidence: [{line: 12, quote: "B.A. Interaction Design, Fictional College, 2019"}],
               degree: "bachelor", field: "Interaction Design", institution: "Fictional College",
               end_year: 2019, expected: false}]
"""

# version -> (system prompt, the schema the model's answer is constrained to)
PROMPTS: dict[str, tuple[str, type[BaseModel]]] = {
    "prompt-v3": (SYSTEM_PROMPT, LLMResume),
    "prompt-v4": (SYSTEM_PROMPT_V4, LLMStructure),
}


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user: str
    schema: type[BaseModel] = LLMResume     # what the reader must return; part of the cache key

    @property
    def hybrid(self) -> bool:
        return self.schema is LLMStructure


def build_prompt(resume: ResumeText, version: str = PROMPT_VERSION) -> Prompt:
    if version not in PROMPTS:
        raise ValueError(f"unknown prompt {version!r}; choose from {sorted(PROMPTS)}")
    system, schema = PROMPTS[version]
    lines = resume.numbered(exclude=IDENTITY_SECTIONS)
    return Prompt(version, system, f"Resume (line number | text):\n{lines}", schema)


class Reader(Protocol):
    name: str          # recorded in Extraction.system, e.g. "qwen3.5:4b"

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> BaseModel: ...


@dataclass
class Result:
    extraction: Extraction      # what survived the evidence check
    check: Check                # what was dropped or cleared, and why
    raw: LLMResume              # the model's answer before checking


def check_answer(raw: BaseModel, resume: ResumeText, taxonomy: dict[str, dict], resume_id: str,
                 reader_name: str, prompt: Prompt) -> Result:
    """Evidence-check a reader's answer. For a hybrid prompt, skills come from the rules."""
    answer = raw.as_resume() if isinstance(raw, LLMStructure) else raw
    system = f"{reader_name}/{prompt.version}"
    if not prompt.hybrid:
        extraction, check = verify(answer, resume, taxonomy, resume_id, system)
        return Result(extraction, check, answer)
    answer = answer.model_copy(update={"skills": []})   # whatever the reader said, skills are the rules'
    extraction, check = verify(answer, resume, taxonomy, resume_id, system)
    extraction = extraction.model_copy(update={
        "system": f"{HYBRID_SKILLS}+{system}",
        "skills": extract_skills(resume, taxonomy, intent=True),
        "oov": None})                                   # the rules do not collect unknown skills
    return Result(extraction, check, answer)


def read_resume(resume_id: str, resume: ResumeText, reader: Reader, taxonomy: dict[str, dict],
                version: str = PROMPT_VERSION) -> Result:
    prompt = build_prompt(resume, version)
    raw = reader.read(resume_id, resume, prompt)
    return check_answer(raw, resume, taxonomy, resume_id, reader.name, prompt)
