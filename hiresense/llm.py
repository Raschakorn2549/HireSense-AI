"""Step 2.4 — reading a resume with a language model, behind one small interface.

    resume lines ──► Prompt ──► Reader.read() ──► LLMResume ──► evidence.verify() ──► Extraction

A Reader is anything that turns a prompt into an LLMResume: the mock readers in
hiresense.mock_llm (tests, no model needed) or OllamaReader (a local model). Swapping models
is a config change, not a code change.

The model never sees identity sections (name, contact, pronouns, personal details) or hidden
text: `ResumeText.numbered(exclude=IDENTITY_SECTIONS)` leaves them out but keeps the original
line numbers, so its citations still point at the right lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from hiresense.evidence import Check, verify
from hiresense.pdf_text import IDENTITY_SECTIONS, ResumeText
from hiresense.schema import Extraction, LLMResume

# prompt-v1: fields optional, evidence last  -> on S-001 the model quoted jobs but left every
#            field null (job and education scores 0).
# prompt-v2: evidence first, every field required, rule 1b. Tuned on dev only.
# prompt-v3: maxItems on every list (qwen looped on S-002 until the token limit); one skill per
#            item, each once (qwen grouped skills under "skills" / "Python"); quote every line
#            a value comes from (granite quoted the title line and lost the employer below it);
#            field is never a heading (granite answered "education"); a worked example built
#            from an invented resume — never from dataset lines. Tuned on dev only.
PROMPT_VERSION = "prompt-v3"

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


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user: str


def build_prompt(resume: ResumeText) -> Prompt:
    lines = resume.numbered(exclude=IDENTITY_SECTIONS)
    return Prompt(PROMPT_VERSION, SYSTEM_PROMPT, f"Resume (line number | text):\n{lines}")


class Reader(Protocol):
    name: str          # recorded in Extraction.system, e.g. "qwen3.5:4b"

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> LLMResume: ...


@dataclass
class Result:
    extraction: Extraction      # what survived the evidence check
    check: Check                # what was dropped or cleared, and why
    raw: LLMResume              # the model's answer before checking


def read_resume(resume_id: str, resume: ResumeText, reader: Reader, taxonomy: dict[str, dict]) -> Result:
    prompt = build_prompt(resume)
    raw = reader.read(resume_id, resume, prompt)
    extraction, check = verify(raw, resume, taxonomy, resume_id, f"{reader.name}/{prompt.version}")
    return Result(extraction, check, raw)
