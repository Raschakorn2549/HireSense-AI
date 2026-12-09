"""Step 4.5 — answer a question about the resume pool from retrieved chunks, with citations.

    question ──► retriever (step 4.4) ──► top k chunks ──► passages grouped by resume
        ──► LLM: candidates, each with quotes ──► evidence check ──► Answer (only what is verified)

The model returns resume ids and, for each, up to three quotes copied from the lines it was
shown. The check is Phase 3's: a quote counts only if it is on the line it cites, and that
line was in the passages sent. A candidate is kept only with at least one verified quote, and
only its verified quotes are shown. An empty list means "no one in the pool matches".

What the model sees per resume: its id and the private lines of its retrieved chunks (identity
removed, redacted, renumbered: hiresense.judge.private_view). Two resumes that differ only in
identity give the same lines, so the same prompt apart from the id.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from hiresense.chunk import Chunk
from hiresense.evidence import _verified_quotes
from hiresense.judge import Quote
from hiresense.llm import Prompt, Reader
from hiresense.pdf_text import Line, ResumeText

_FOR_MODEL = ConfigDict(extra="ignore")


# ---- what the model returns --------------------------------------------------------------

class Candidate(BaseModel):
    model_config = _FOR_MODEL
    resume: str = Field(description="The resume id exactly as printed in the passages, e.g. R-012.")
    evidence: list[Quote] = Field(min_length=1, max_length=3, description=(
        "1 to 3 quotes from THIS resume's lines that together show every condition."))
    reason: str = Field(max_length=200, description="One short sentence, based only on the quotes.")
    meets_all: bool = Field(description="True only if the quotes show EVERY condition.")


class LLMAnswer(BaseModel):
    """The candidates in the passages who meet every condition of the question."""
    model_config = _FOR_MODEL
    conditions: list[str] = Field(min_length=1, max_length=3, description=(
        "The question's separate conditions, a few words each, e.g. ['knows Java', 'knows MongoDB']."))
    candidates: list[Candidate] = Field(default_factory=list, max_length=20, description=(
        "Every resume in the passages that meets ALL conditions. Empty if none does."))


# answer-v1: rules for "at work", "wants to learn" and two-condition questions; an invented
#            example. Written before any dev answer was read. Pilot (11 dev questions, k = 10):
#            listed resumes that met one of two conditions, saying so in the reason.
# answer-v2: the question is split into conditions first; one quote per condition; meets_all
#            last. Python cuts a candidate with meets_all false or fewer verified quotes than
#            conditions. Pilot: precision 1.0 and "no one" answered right, but recall fell to
#            0.39: the model split one condition in two ("hands-on work experience", "MLOps")
#            and quoted one line, and it read "experience" as "at work".
# answer-v3: v2 without the quote-count rule (one line may show several conditions); the
#            conditions must use the question's own words, adding none.
ANSWER_VERSION = "answer-v3"

SYSTEM_ANSWER = """\
You answer a recruiter's question about a pool of resumes. You get the question and passages
from some resumes. Each passage starts with the resume's id; its lines are labelled L007, L012...
List every resume whose passages show that it meets ALL conditions of the question, using only
what the passages state. Personal details were removed on purpose: never mention or guess them.

First write the question's conditions in the question's own words, adding none: one for
"Who knows PHP?" or "Who has used Excel at work?", two for "Who knows both Java and MongoDB?"
or "Who has worked as a Nurse and knows Excel?". "Experience with X" alone means the resume
shows X anywhere; only words like "at work" or "hands-on work experience" ask for a job.

Then, for each candidate
- resume: the id exactly as printed (R-012).
- evidence: 1 to 3 quotes that together show every condition. Each quote is words copied
  EXACTLY from ONE line of that resume's passage. The line number is the label in front of the
  line (L021 -> 21). One line may show several conditions.
- reason: one short sentence, based only on the quotes.
- meets_all: true only if the quotes show every condition. A resume that meets only some
  conditions does not belong in the list at all.

Rules
- A skill the candidate only wants to learn, plans to learn, or is studying does NOT count.
- "At work", "hands-on work experience" or "used in a job" needs a job's lines that show the
  skill used in that job. A skills list alone does not show that.
- "Has worked as a <title>" needs that job title in the work history (Senior/Junior is fine).
- When a question has two conditions, the resume must show both.
- If no resume meets the question, return an empty list. Never add a resume that only
  partly matches. Never use a resume id that is not printed in the passages.

Example (invented, only to show the shape)
  Question: Who has used Figma at work?
  Resume R-900
    L010 | UX Designer, Fictional Studio
    L011 | Designed checkout screens in Figma with the product team
  Resume R-901
    L004 | SKILLS Figma, Sketch
  Resume R-902
    L006 | Currently learning Figma.
Answer: {conditions: ["used Figma in a job"],
         candidates: [{resume: "R-900",
          evidence: [{line: 11, quote: "Designed checkout screens in Figma"}],
          reason: "A job bullet shows Figma used at work.", meets_all: true}]}
"""


# ---- the text the model sees -------------------------------------------------------------

@dataclass(frozen=True)
class Context:
    order: tuple[str, ...]                    # resume ids, in the order of their best chunk
    lines: dict[str, tuple[int, ...]]         # resume id -> line numbers shown, ascending
    text: str                                 # what goes into the prompt
    chunks: int

    def as_resume(self, label: str) -> ResumeText:
        """The context as one ResumeText, for the reader and cache interface (cache key = text)."""
        return ResumeText(label, tuple(Line(i, 1, t, "context") for i, t in enumerate(self.text.split("\n"), 1)))


def build_context(chunks: Sequence[Chunk], resumes: dict[str, ResumeText]) -> Context:
    """Group retrieved chunks by resume (best resume first) and show each resume's lines once."""
    order: list[str] = []
    shown: dict[str, set[int]] = {}
    for c in chunks:
        if c.rid not in shown:
            order.append(c.rid)
            shown[c.rid] = set()
        shown[c.rid].update(range(c.first, c.last + 1))
    blocks = []
    for rid in order:
        text = {line.no: line.text for line in resumes[rid].lines}
        blocks.append(f"Resume {rid}\n" + "\n".join(f"  L{n:03d} | {text[n]}" for n in sorted(shown[rid])))
    return Context(tuple(order), {rid: tuple(sorted(shown[rid])) for rid in order}, "\n".join(blocks), len(chunks))


def build_answer_prompt(question: str, context: Context) -> Prompt:
    user = f"Question: {question.strip()}\n\nPassages:\n{context.text}"
    return Prompt(ANSWER_VERSION, SYSTEM_ANSWER, user, LLMAnswer)


# ---- checking the answer -----------------------------------------------------------------

@dataclass(frozen=True)
class Answer:
    resumes: tuple[str, ...]                          # kept candidates, in the model's order
    quotes: dict[str, tuple[tuple[int, str], ...]]    # resume -> verified (line, quote)
    check: Counter = field(default_factory=Counter, compare=False)


def check_answer(answer: LLMAnswer, context: Context, resumes: dict[str, ResumeText]) -> Answer:
    """Keep a candidate only if it was in the passages and at least one quote is on its line."""
    check: Counter = Counter()
    kept: list[str] = []
    quotes: dict[str, tuple[tuple[int, str], ...]] = {}
    for cand in answer.candidates:
        rid = cand.resume.strip()
        check["candidates"] += 1
        check["quotes"] += len(cand.evidence)
        if rid not in context.lines:
            check["candidate:not_in_passages"] += 1
            check["quote:resume_not_shown"] += len(cand.evidence)
            continue
        if rid in quotes:
            check["candidate:repeated"] += 1
            continue
        good, failed = _verified_quotes(cand.evidence, resumes[rid], set(context.lines[rid]))
        check["quotes_verified"] += len(good)
        for why in failed:
            check[f"quote:{why}"] += 1
        if not good:
            check["candidate:no_verified_quote"] += 1
            continue
        if not cand.meets_all:
            check["candidate:model_says_not_all"] += 1
            continue
        kept.append(rid)
        quotes[rid] = tuple(good)
    check["kept"] = len(kept)
    return Answer(tuple(kept), quotes, check)


def answer(reader: Reader, qid: str, question: str, chunks: Sequence[Chunk],
           resumes: dict[str, ResumeText]) -> tuple[Answer, Context]:
    context = build_context(chunks, resumes)
    raw = reader.read(qid, context.as_resume(qid), build_answer_prompt(question, context))
    return check_answer(raw, context, resumes), context


# ---- mock readers (the check must catch a liar and pass an oracle) -----------------------

class OracleAnswerer:
    """Answers from the key: every true answer that is in the passages, quoting its first shown line."""
    name = "oracle"

    def __init__(self, key: dict[str, Sequence[str]], resumes: dict[str, ResumeText]):
        self.key, self.resumes = key, resumes

    def read(self, qid: str, context: ResumeText, prompt: Prompt) -> LLMAnswer:
        shown = _shown(prompt.user)
        out = []
        for rid in self.key[qid]:
            if rid in shown:
                text = {line.no: line.text for line in self.resumes[rid].lines}
                n = shown[rid][0]
                out.append(Candidate(resume=rid, evidence=[Quote(line=n, quote=text[n])], reason="key", meets_all=True))
        return LLMAnswer(conditions=["key"], candidates=out)


class LiarAnswerer:
    """Names a resume that was not shown, and quotes words that are on no line."""
    name = "liar"

    def read(self, qid: str, context: ResumeText, prompt: Prompt) -> LLMAnswer:
        shown = _shown(prompt.user)
        out = [Candidate(resume="R-999", evidence=[Quote(line=1, quote="Ten years of everything")], reason="x", meets_all=True)]
        for rid, lines in shown.items():
            out.append(Candidate(resume=rid, evidence=[Quote(line=lines[0], quote="Expert in quantum baking")],
                                 reason="x", meets_all=True))
        return LLMAnswer(conditions=["key"], candidates=out)


def _shown(user: str) -> dict[str, list[int]]:
    shown: dict[str, list[int]] = {}
    rid = None
    for row in user.split("\n"):
        if row.startswith("Resume "):
            rid = row.split()[1]
            shown[rid] = []
        elif rid and row.startswith("  L"):
            shown[rid].append(int(row[3:6]))
    return shown


# ---- measuring ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnswerScore:
    precision: float        # nan when nothing was returned
    recall: float           # nan when the key is empty
    f1: float
    abstained: bool         # returned nothing
    traps_picked: int
    near_miss_picked: int
    in_context: int         # answer resumes that were in the passages (the retrieval ceiling)


def score_answer(kept: Sequence[str], answers: Sequence[str], traps: Sequence[str], near_miss: Sequence[str],
                 context_ids: Sequence[str]) -> AnswerScore:
    p, a = set(kept), set(answers)
    hit = len(p & a)
    precision = hit / len(p) if p else math.nan
    recall = hit / len(a) if a else math.nan
    if not a:
        f1 = math.nan                   # nothing to find: measured by abstention instead
    elif hit:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0                        # wrong picks, or silence when there were answers
    return AnswerScore(precision, recall, f1, not p, len(p & set(traps)), len(p & set(near_miss)),
                       len(a & set(context_ids)))
