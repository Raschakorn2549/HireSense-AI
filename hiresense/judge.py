"""Step 3.5 — B4: a local LLM judges how well one resume fits one job, criterion by criterion.

    first stage (B2 / B3) ranks everyone ──► its top k ──► judge prompt ──► LLMJudgement
        ──► evidence check (every quote must be on the line it cites) ──► Judgement ──► rerank

The model scores three criteria from 0 to 4 and quotes the resume lines each score rests on.
Python adds the three with fixed, equal weights. A judge asked for one overall score tends to
give every resume the same mark (plan §8), and the sum stays readable: each part has its lines.

The evidence contract is Phase 2's: a criterion scored above 0 keeps its score only if at
least one of its quotes is found on the line it cites. Otherwise the score is cleared to 0,
and a reason with no verified quote is not shown. Both are counted.

The model sees the private text only. Identity sections are left out, personal data is
redacted line by line, and the lines are numbered again from L001. Keeping the PDF's numbers
leaked identity: a longer nationality wrapped the personal-details line onto one more line,
every later number moved by one, and the judge's score changed in 3 of 36 counterfactual pairs
(findings #54). Two resumes that differ only in identity now get the same prompt, and so the
same answer. Reasons are shown with the PDF's own line numbers (PrivateView.original).

Readers and the answer cache are Phase 2's (hiresense.llm, hiresense.cache): the judge is a
new prompt and schema, not a new client.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from hiresense.careercorpus import HEADINGS, Record
from hiresense.evidence import _verified_quotes
from hiresense.llm import Prompt, Reader
from hiresense.pdf_text import IDENTITY_SECTIONS, Line, ResumeText
from hiresense.redact import redact
from hiresense.schema import _FOR_MODEL

CRITERIA = ("skills", "experience", "education")
MAX_POINTS = 4


# ---- what the model returns --------------------------------------------------------------

class Quote(BaseModel):
    """One resume line and words copied from it. No end_line, unlike Phase 2's Evidence: on dev
    the model set end_line past the last line whenever a quote was long (CareerCorpus puts a
    whole cell on one line), and a quote that was on its line failed the check."""
    model_config = _FOR_MODEL
    line: int = Field(description="Line number Lnnn of the resume the quote is on.")
    quote: str = Field(min_length=1, max_length=300, description=(
        "Words copied exactly from that ONE line. Do not paraphrase. Use '...' to skip words."))

    @property
    def end_line(self) -> None:          # what hiresense.evidence reads: the quote is on one line
        return None


class LLMCriterion(BaseModel):
    model_config = _FOR_MODEL
    evidence: list[Quote] = Field(default_factory=list, max_length=2, description=(
        "Up to 2 resume lines that matter most for this criterion. Empty if the resume shows nothing for it."))
    reason: str = Field(max_length=300, description="One short sentence, based only on the quotes.")
    score: Literal[0, 1, 2, 3, 4] = Field(description=(
        "4 fully meets the job on this criterion, 3 most of it, 2 part of it, 1 barely related, 0 nothing relevant."))


class LLMJudgement(BaseModel):
    """How well ONE resume fits ONE job, on three criteria. Judge only what the resume states."""
    model_config = _FOR_MODEL
    skills: LLMCriterion = Field(description="The skills, tools and knowledge the job asks for.")
    experience: LLMCriterion = Field(description="Work experience relevant to this job, at the job's level.")
    education: LLMCriterion = Field(description="Degrees and training relevant to this job.")


# judge-v1: three criteria 0–4, evidence first, an invented example. Each quote on one line
#           (no end_line: see Quote). Tuned on dev only.
JUDGE_VERSION = "judge-v1"

SYSTEM_JUDGE = """\
You screen resumes for one job. Judge how well ONE resume fits the job, on three criteria,
using only what the resume states. Personal details (name, age, gender, nationality, contact)
were removed on purpose: never mention them or guess them.

For each criterion
1. evidence: up to 2 quotes from the resume lines that matter most for this criterion. Each
   quote is words copied EXACTLY from ONE line; never paraphrase. The line number is the label
   printed in front of the line (L021 -> 21). If the resume shows nothing for the criterion,
   evidence is empty.
2. reason: one short sentence, based only on your quotes.
3. score from 0 to 4:
   4 fully meets what the job asks on this criterion
   3 meets most of it
   2 meets part of it
   1 barely related
   0 nothing relevant in the resume
   A score above 0 with no evidence is thrown away.
Where the job names a level (entry, mid, senior), judge experience against that level.

Criteria
- skills: the skills, tools and knowledge the job asks for.
- experience: work experience relevant to this job, at the job's level.
- education: degrees and training relevant to this job.

Example (an invented job and resume, only to show the shape of the answer)
  Job: Pastry Chef, mid level. Needs laminated doughs, cost control, 3+ years in a bakery.
  L002 | Croissants and puff pastry; food cost tracking
  L005 | Pastry Cook, Fictional Bakery, 2019 - 2024
  L008 | Diploma in Culinary Arts, Fictional Institute
Answer:
  skills: {evidence: [{line: 2, quote: "Croissants and puff pastry; food cost tracking"}],
           reason: "Laminated doughs and cost tracking, as the job asks.", score: 4}
  experience: {evidence: [{line: 5, quote: "Pastry Cook, Fictional Bakery, 2019 - 2024"}],
               reason: "Five years as a pastry cook in a bakery.", score: 4}
  education: {evidence: [{line: 8, quote: "Diploma in Culinary Arts"}],
              reason: "A culinary diploma; the job names no degree.", score: 3}
"""


# ---- the text the model sees -------------------------------------------------------------

@dataclass(frozen=True)
class PrivateView:
    resume: ResumeText                  # what the model sees, numbered L001, L002, ...
    original: dict[int, int]            # its line number -> the line number in the PDF


def private_view(resume: ResumeText) -> PrivateView:
    """Identity sections left out, personal data redacted per line, lines numbered again from 1
    (page 1 throughout: page breaks depend on the length of the identity text too)."""
    lines, original = [], {}
    for line in resume.lines:
        if line.section in IDENTITY_SECTIONS:
            continue
        text = redact(line.text).text
        if text:
            lines.append(Line(len(lines) + 1, 1, text, line.section))
            original[len(lines)] = line.no
    return PrivateView(ResumeText(resume.source, tuple(lines)), original)


def private_resume(resume: ResumeText) -> ResumeText:
    return private_view(resume).resume


def record_resume(record: Record) -> ResumeText:
    """A CareerCorpus record as numbered lines: each section's heading, then its text."""
    lines: list[Line] = []
    for name, heading in HEADINGS.items():
        text = record.sections[name]
        if not text:
            continue
        lines.append(Line(len(lines) + 1, 1, heading, name))
        for part in text.splitlines():
            if part.strip():
                lines.append(Line(len(lines) + 1, 1, part.strip(), name))
    return ResumeText(f"careercorpus-row-{record.row}", tuple(lines))


def build_judge_prompt(resume: ResumeText, job_text: str) -> Prompt:
    """`resume` must already be private (private_resume / record_resume)."""
    user = f"Job description:\n{job_text.strip()}\n\nResume (line number | text):\n{resume.numbered()}"
    return Prompt(JUDGE_VERSION, SYSTEM_JUDGE, user, LLMJudgement)


# ---- checking the answer -----------------------------------------------------------------

@dataclass(frozen=True)
class Judgement:
    score: float                                # 0–1: the kept criterion points over the maximum
    points: dict[str, int]                      # per criterion, after the evidence check
    reasons: tuple[str, ...]                    # "skills 3: ... (L12)", only with a verified quote
    check: Counter = field(default_factory=Counter, compare=False)


def check_judgement(answer: LLMJudgement, resume: ResumeText, original: dict[int, int] | None = None) -> Judgement:
    """Keep a criterion's score only where its evidence is really on the cited lines.
    `original` maps the numbers the model saw back to the PDF's, for the reasons shown."""
    visible = {line.no for line in resume.lines if line.section not in IDENTITY_SECTIONS}
    check: Counter = Counter()
    points, reasons = {}, []
    for name in CRITERIA:
        c: LLMCriterion = getattr(answer, name)
        good, failed = _verified_quotes(c.evidence, resume, visible)
        check["quotes"] += len(c.evidence)
        check["quotes_verified"] += len(good)
        for why in failed:
            check[f"quote:{why}"] += 1
        if c.score > 0 and not good:
            check["score_cleared"] += 1               # a score the resume does not show
            points[name] = 0
        else:
            points[name] = c.score
        if good:
            cited = ", ".join(f"L{(original or {}).get(n, n)}" for n, _ in good)
            reasons.append(f"{name} {points[name]}: {c.reason} ({cited})")
        elif c.evidence:
            check["reason_dropped"] += 1              # it quoted, but nothing it quoted is there
        else:
            check["no_evidence"] += 1                 # nothing quoted (fine only for a 0)
    total = sum(points.values()) / (MAX_POINTS * len(CRITERIA))
    return Judgement(total, points, tuple(reasons), check)


class JudgeError(RuntimeError):
    """No usable judgement. `kind`: "too_long" (prompt over the context), "truncated", "schema"."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


def judge(reader: Reader, doc_id: str, resume: ResumeText, job_text: str,
          original: dict[int, int] | None = None) -> Judgement:
    """One call. `resume` must be private. Errors are JudgeError, so a run can count them."""
    prompt = build_judge_prompt(resume, job_text)
    try:
        answer = reader.read(doc_id, resume, prompt)
    except Exception as exc:  # noqa: BLE001 — sorted into kinds below, never swallowed silently
        text = str(exc)
        if "longer than the context" in text or "exceeds the available context" in text:
            raise JudgeError(f"{doc_id}: prompt longer than the context", "too_long") from exc
        kind = getattr(exc, "kind", None)
        if kind in ("truncated", "schema"):
            raise JudgeError(text, kind) from exc
        raise
    return check_judgement(answer, resume, original)


# ---- reranking ---------------------------------------------------------------------------

def rerank(first: list[float], judged: dict[int, float], k: int) -> list[float]:
    """Scores that order the first stage's top k by the judge (ties broken by the first stage)
    and leave everyone else in first-stage order below them. Items in the top k the judge could
    not score (missing from `judged`) keep their place among the rest."""
    order = sorted(range(len(first)), key=lambda i: (-first[i], i))
    top = [i for i in order[:k] if i in judged]
    top.sort(key=lambda i: (-judged[i], -first[i], i))
    chosen = set(top)
    final = top + [i for i in order if i not in chosen]
    position = {i: p for p, i in enumerate(final)}
    return [-float(position[i]) for i in range(len(first))]


# ---- mock judges (tests; no model) -------------------------------------------------------

class OracleJudge:
    """Scores from an answer key (resume id -> 0..1), quoting real shown lines of each section.
    Everything it says is on the page, so the check must keep all of it."""
    name = "oracle-judge"

    def __init__(self, key: dict[str, float]):
        self.key = key

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> LLMJudgement:
        points = round(self.key[resume_id] * MAX_POINTS)
        out = {}
        for name in CRITERIA:
            line = next((l for l in resume.lines if l.section == name and l.text != HEADINGS.get(name)), None)
            ev = [Quote(line=line.no, quote=line.text[:60])] if line else []
            out[name] = LLMCriterion(evidence=ev, reason=f"{name} as stated.", score=points if ev else 0)
        return LLMJudgement(**out)


class LiarJudge(OracleJudge):
    """The oracle, plus a top score for skills quoted from a line that does not say it and a
    top score for education with no evidence. The check must clear exactly those two."""
    name = "liar-judge"

    def read(self, resume_id: str, resume: ResumeText, prompt: Prompt) -> LLMJudgement:
        honest = super().read(resume_id, resume, prompt)
        first = resume.lines[0].no
        return honest.model_copy(update={
            "skills": LLMCriterion(evidence=[Quote(line=first, quote="ten years of Kubernetes at scale")],
                                   reason="Expert in everything.", score=4),
            "education": LLMCriterion(evidence=[], reason="Surely has a PhD.", score=4)})
