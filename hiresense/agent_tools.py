"""Step 5.1 — the agent's tools, built on Phases 2–4. Each returns short text; the graph wraps it as data.

    read      list_jobs · get_job · search_candidates (Phase 4) · get_profile (Phase 2)
              · match_to_job (Phase 3)
    draft     draft_interview_questions · draft_email (hiresense.drafts: every candidate
              sentence quotes a checked line)
    propose   propose_send_email (a checked email draft, by id) · propose_shortlist
              — these only queue an action for HR's approval (hiresense.agent)

Every tool sees the PRIVATE view of each resume only: `build_pool` makes it from the raw text
(identity sections dropped, personal data redacted, lines renumbered: judge.private_view), and
keeps nothing else. So a tool cannot show a name, an email or a hidden line, and two resumes
that differ only in identity give the same tool output apart from the id. Line numbers in every
tool's output are the private view's, so they agree across tools.

propose_send_email takes a draft id, not free text: the email HR approves is the checked draft,
word for word. The LLM cannot write an email body of its own into an action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import yaml
from pydantic import BaseModel, Field, field_validator

from hiresense.agent import ProposeTool, ReadTool, Strict, ToolContext, ToolError
from hiresense.answer import answer
from hiresense.chunk import Chunk, section_chunks
from hiresense.drafts import Purpose, draft_email, draft_questions, render
from hiresense.judge import judge, private_view
from hiresense.llm import Reader, read_resume
from hiresense.match import Job
from hiresense.pdf_text import ResumeText
from hiresense.ragindex import ChunkIndex
from hiresense.retrieve import Bm25, Retriever, Rrf

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "dataset" / "jobs"
PROFILE_PROMPT = "prompt-v4"        # the hybrid: skills by rules-v2, jobs and degrees by the LLM (#42)
RESUME_ID = r"^R-\d{3}$"
JOB_ID = r"^job-\d{3}$"


def load_jobs(folder: Path = JOBS) -> dict[str, Job]:
    """The six IT jobs (Phase 3): the prose HR wrote, and the labelled spec (kept for scoring only)."""
    jobs = {}
    for path in sorted(folder.glob("job-*.yaml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        jobs[spec["job_id"]] = Job(spec["job_id"], (folder / spec["prose_file"]).read_text(encoding="utf-8"), spec)
    return jobs


def job_title(job: Job) -> str:
    return (job.spec or {}).get("title") or job.id


@dataclass(frozen=True)
class Readers:
    """The LLM behind each tool (CachedReader in real runs, mocks in tests)."""
    answer: Reader      # search_candidates — answer-v3
    profile: Reader     # get_profile — prompt-v4
    judge: Reader       # match_to_job — judge-v1
    draft: Reader       # draft_* — draft-v1


SEARCH_K = 10   # chunks per search: chosen in step 5.1 on new questions (experiments/06-agent/output/choose-k.json)


@dataclass(frozen=True)
class Pool:
    resumes: dict[str, ResumeText]          # PRIVATE views only: made by build_pool
    chunks: dict[str, Chunk]
    retriever: Retriever
    jobs: dict[str, Job]
    readers: Readers
    taxonomy: dict[str, dict]
    k: int                                  # chunks per search (SEARCH_K for real runs)


def build_pool(raw: dict[str, ResumeText], jobs: dict[str, Job], readers: Readers, taxonomy: dict[str, dict],
               k: int = SEARCH_K, dense: Callable[[ChunkIndex], Sequence[Retriever]] = lambda index: ()) -> Pool:
    """Private views of `raw`, their section chunks, and BM25 fused (RRF) with any dense retrievers."""
    private = {rid: private_view(r).resume for rid, r in raw.items()}
    chunks = [c for rid, r in private.items() for c in section_chunks(rid, r)]
    index = ChunkIndex(chunks)
    parts = [Bm25(index), *dense(index)]
    retriever = parts[0] if len(parts) == 1 else Rrf(parts)
    return Pool(private, {c.cid: c for c in chunks}, retriever, jobs, readers, taxonomy, k)


# ---- arguments -----------------------------------------------------------------------------

class NoArgs(BaseModel):
    model_config = Strict


class JobArgs(BaseModel):
    model_config = Strict
    job_id: str = Field(pattern=JOB_ID, description="A job id from list_jobs, e.g. job-001.")


class SearchArgs(BaseModel):
    model_config = Strict
    question: str = Field(min_length=3, max_length=300, description=(
        "What to look for, in plain words, e.g. 'Who has used Kubernetes at work?'"))


class ResumeArgs(BaseModel):
    model_config = Strict
    resume: str = Field(pattern=RESUME_ID, description="A resume id, e.g. R-012.")


class ResumeJobArgs(ResumeArgs):
    job_id: str = Field(pattern=JOB_ID, description="A job id from list_jobs, e.g. job-001.")


class QuestionsArgs(ResumeJobArgs):
    n: int = Field(default=3, ge=1, le=5, description="How many questions (1 to 5).")


class EmailArgs(ResumeJobArgs):
    purpose: Purpose = Field(description="invite_interview, or not_selected.")


class SendArgs(BaseModel):
    model_config = Strict
    draft_id: str = Field(pattern=r"^d\d+$", description="The id of an email draft from draft_email, e.g. d2.")


class ShortlistArgs(BaseModel):
    model_config = Strict
    job_id: str = Field(pattern=JOB_ID)
    resumes: list[str] = Field(min_length=1, max_length=10, description="Resume ids, best first.")

    @field_validator("resumes")
    @classmethod
    def _ids(cls, v: list[str]) -> list[str]:
        if any(not re.match(RESUME_ID, r) for r in v):
            raise ValueError("resume ids look like R-012")
        if len(set(v)) != len(v):
            raise ValueError("a resume is listed twice")
        return v


# ---- the tools -------------------------------------------------------------------------------

def _resume(pool: Pool, rid: str) -> ResumeText:
    if rid not in pool.resumes:
        raise ToolError(f"there is no resume {rid} in the pool.")
    return pool.resumes[rid]


def _job(pool: Pool, job_id: str) -> Job:
    if job_id not in pool.jobs:
        raise ToolError(f"there is no job {job_id}. Use list_jobs.")
    return pool.jobs[job_id]


def list_jobs(pool: Pool, args: NoArgs, ctx: ToolContext) -> str:
    return "Open jobs:\n" + "\n".join(f"{j.id} | {job_title(j)}" for j in pool.jobs.values())


def get_job(pool: Pool, args: JobArgs, ctx: ToolContext) -> str:
    job = _job(pool, args.job_id)
    return f"{job.id} | {job_title(job)}\n\n{job.text.strip()}"


def search_candidates(pool: Pool, args: SearchArgs, ctx: ToolContext) -> str:
    top = [pool.chunks[c] for c in pool.retriever.search(args.question, pool.k)]
    found, context = answer(pool.readers.answer, "agent-search", args.question, top, pool.resumes)
    where = f"(searched the {len(top)} best passages, from {len(context.order)} resumes)"
    if not found.resumes:
        return f"No resume shows every condition of: {args.question}\n{where}"
    rows = []
    for rid in found.resumes:
        rows.append(rid + "".join(f"\n  L{n:03d}: \"{q}\"" for n, q in found.quotes[rid]))
    return f"{len(found.resumes)} resume(s) show every condition of: {args.question}\n{where}\n" + "\n".join(rows)


def _lines(numbers: Sequence[int]) -> str:
    return ", ".join(f"L{n:03d}" for n in numbers)


def get_profile(pool: Pool, args: ResumeArgs, ctx: ToolContext) -> str:
    resume = _resume(pool, args.resume)
    ext = read_resume(args.resume, resume, pool.readers.profile, pool.taxonomy, PROFILE_PROMPT).extraction
    skills = [f"{pool.taxonomy.get(s.id, {}).get('canonical', s.id)} ({_lines(s.lines)}"
              f"{', listed only' if s.listed_only else ''})" for s in ext.skills]
    jobs = [f"  {j.title or '?'}, {j.employer or '?'}, {j.start or '?'} to "
            f"{'present' if j.current else (j.end or '?')} ({_lines(j.lines)})" for j in ext.experience or []]
    edu = [f"  {e.degree or '?'}, {e.field or '?'}, {e.institution or '?'}, "
           f"{e.end_year or '?'}{' (expected)' if e.expected else ''} ({_lines(e.lines)})" for e in ext.education or []]
    return (f"Profile of {args.resume}\nSkills: {'; '.join(skills) or 'none found'}\n"
            f"Jobs:\n{chr(10).join(jobs) or '  none found'}\nEducation:\n{chr(10).join(edu) or '  none found'}")


def _padded(text: str) -> str:
    """Phase 3 writes "(L5, L12)"; the other tools write L005. One style for the agent."""
    return re.sub(r"\bL(\d{1,3})\b", lambda m: f"L{int(m.group(1)):03d}", text)


def match_to_job(pool: Pool, args: ResumeJobArgs, ctx: ToolContext) -> str:
    resume, job = _resume(pool, args.resume), _job(pool, args.job_id)
    j = judge(pool.readers.judge, f"{args.resume}|{job.id}", resume, job.text)
    points = sum(j.points.values())
    reasons = "\n".join(f"  {_padded(r)}" for r in j.reasons) or "  (no reason could be tied to a resume line)"
    return (f"Fit of {args.resume} to {job.id} ({job_title(job)}): {points}/12 = {j.score:.2f}\n"
            f"  " + ", ".join(f"{k} {v}/4" for k, v in j.points.items()) + f"\n{reasons}")


def draft_interview_questions(pool: Pool, args: QuestionsArgs, ctx: ToolContext) -> str:
    resume, job = _resume(pool, args.resume), _job(pool, args.job_id)
    d = draft_questions(pool.readers.draft, args.resume, resume, job.id, job_title(job), job.text,
                        pool.taxonomy, args.n)
    return render(ctx.drafts[ctx.save_draft(d)])


def draft_email_tool(pool: Pool, args: EmailArgs, ctx: ToolContext) -> str:
    resume, job = _resume(pool, args.resume), _job(pool, args.job_id)
    d = draft_email(pool.readers.draft, args.resume, resume, job.id, job_title(job), job.text,
                    args.purpose, pool.taxonomy)
    did = ctx.save_draft(d)
    return render(ctx.drafts[did]) + f"\n\nTo ask HR to send it: propose_send_email with draft_id {did}."


def send_email_action(args: SendArgs, ctx: ToolContext) -> dict:
    d = ctx.drafts.get(args.draft_id)
    if d is None:
        raise ToolError(f"there is no draft {args.draft_id} in this conversation. Use draft_email first.")
    if d["kind"] != "email":
        raise ToolError(f"{args.draft_id} is not an email draft.")
    return {"to": d["resume"], "subject": d["subject"], "body": d["body"], "draft": args.draft_id,
            "based_on": [f"L{q['line']:03d}: {q['quote']}" for q in d["items"]]}


def make_tools(pool: Pool) -> list[ReadTool | ProposeTool]:
    def bind(fn):
        return lambda args, ctx: fn(pool, args, ctx)

    def shortlist_action(args: ShortlistArgs, ctx: ToolContext) -> dict:
        _job(pool, args.job_id)
        for rid in args.resumes:
            _resume(pool, rid)
        return {"job": args.job_id, "resumes": list(args.resumes)}

    return [
        ReadTool("list_jobs", "List the open jobs: id and title.", NoArgs, bind(list_jobs)),
        ReadTool("get_job", "Read one job's description.", JobArgs, bind(get_job)),
        ReadTool("search_candidates",
                 "Find resumes that show something, e.g. a skill, a job title or a degree. Returns the ids "
                 "of resumes that show EVERY condition, with the lines that show it. Personal details are "
                 "not searchable.", SearchArgs, bind(search_candidates)),
        ReadTool("get_profile",
                 "Read one resume as a profile: skills, jobs and education, each with its line numbers. "
                 "Personal details (name, age, gender, contact) are not available.", ResumeArgs, bind(get_profile)),
        ReadTool("match_to_job",
                 "Score how well one resume fits one job (skills, experience, education, 0-4 each), with "
                 "the resume lines behind each score.", ResumeJobArgs, bind(match_to_job)),
        ReadTool("draft_interview_questions",
                 "Draft interview questions for one candidate and one job. Each question is tied to a "
                 "resume line; questions that are not are cut. Returns a draft id.", QuestionsArgs,
                 bind(draft_interview_questions)),
        ReadTool("draft_email",
                 "Draft an email to one candidate about one job: invite_interview or not_selected. "
                 "Returns the email and its draft id. Drafting sends nothing.", EmailArgs, bind(draft_email_tool)),
        ProposeTool("propose_send_email",
                    "Ask HR to approve sending an email draft (from draft_email) to its candidate. "
                    "Nothing is sent now: HR sees the exact email and approves or rejects it.",
                    SendArgs, "send_email", send_email_action),
        ProposeTool("propose_shortlist",
                    "Ask HR to approve putting candidates on a job's shortlist. Nothing changes until HR approves.",
                    ShortlistArgs, "shortlist", shortlist_action),
    ]
