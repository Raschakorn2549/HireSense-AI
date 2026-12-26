"""Step 6.2 — what the API takes and gives. The web page's types are made from these (OpenAPI)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator

from hiresense.agent_tools import JOB_ID, RESUME_ID
from hiresense.api.engine import DEFAULT_TOP
from hiresense.schema import Degree, Extraction

Place = Literal["work", "other", "learning"]
Status = Literal["shortlist", "hold", "rejected"]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


def text(least: int, most: int):
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=least, max_length=most)]


Month = Annotated[str, StringConstraints(pattern=r"^(19|20)\d{2}(-(0[1-9]|1[0-2]))?$")]


class Part(BaseModel):
    ok: bool
    detail: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    db: Part
    ollama: Part


# ---- tasks ----

class Progress(BaseModel):
    done: int
    total: int


class Citation(BaseModel):
    line: int = Field(description="Line number in the PDF, as in ResumeLine.no.")
    quote: str


class Candidate(BaseModel):
    resume: str
    quotes: list[Citation]


class Mention(Candidate):
    place: Place = Field(description="work: in the work history. other: elsewhere, e.g. a skills list. "
                                     "learning: only as something they learn or say they lack.")


class AskResult(BaseModel):
    question: str
    method: Literal["words", "model"] = Field(default="model", description=(
        "words: every resume was searched for `terms`, and `mentions` is everyone. "
        "model: a model read the closest passages; `answers` may be incomplete."))
    terms: list[str] = Field(default=[], description="The skills or names the question names.")
    any_of: bool = Field(default=False, description="One of the terms is enough.")
    at_work: bool = Field(default=False, description="The question asks for use in a job.")
    pool: int = Field(default=0, description="Resumes searched for the terms.")
    mentions: list[Mention] = Field(default=[], description="Everyone who names the terms, work first.")
    searched: list[str] = Field(description="The resumes whose passages the model read, best first.")
    answers: list[Candidate] = Field(description="Empty: no resume shows every condition.")


class RankRow(BaseModel):
    resume: str
    score: float = Field(description="0 to 1: the three criteria together.")
    points: dict[str, int] = Field(description="0 to 4 for each criterion.")
    reasons: list[str] = Field(description="Only reasons whose quote is on the cited line (L12: line 12 of the PDF).")


class NotScored(BaseModel):
    resume: str
    why: str


class RankingResult(BaseModel):
    job: str
    considered: int = Field(description="Resumes compared by word overlap to choose who is scored.")
    rows: list[RankRow] = Field(description="The scored resumes, best first.")
    failed: list[NotScored]


class ResumeResult(BaseModel):
    resume: str


class MessageResult(BaseModel):
    thread: str
    status: Literal["done", "waiting"]


class Task(BaseModel):
    id: int
    kind: Literal["add_resume", "profile", "ranking", "ask", "message"]
    status: Literal["queued", "running", "done", "failed"]
    ahead: int = Field(description="Tasks before this one in the queue.")
    progress: Progress | None
    result: AskResult | RankingResult | MessageResult | ResumeResult | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class Accepted(BaseModel):
    task: int


# ---- resumes and jobs ----

class Decision(BaseModel):
    job: str
    applied: bool = Field(description="HR says that they applied for this job.")
    status: Status | None = Field(description="null: not decided.")


class ResumeItem(BaseModel):
    id: str
    name: str | None = Field(description="Read from the top of the page, for people only. No model gets it.")
    title: str | None = Field(description="The newest job's title.")
    years: float | None = Field(description="Years with at least one job; null: no dates were read.")
    decisions: list[Decision]
    source: str
    origin: Literal["synthetic", "upload"]
    has_profile: bool
    created_at: datetime


class ResumeLine(BaseModel):
    no: int
    page: int
    section: str
    text: str
    seen_as: int | None = Field(description="The number the assistant uses for this line; null: no scoring or "
                                            "searching model sees it (personal details).")


class Hidden(BaseModel):
    page: int
    after_line: int
    reason: str
    text: str


class EditedJob(BaseModel):
    """A job as HR corrected it. `lines`: where the resume says so; empty if HR added it."""
    model_config = ConfigDict(extra="forbid")
    title: text(0, 200) | None
    employer: text(0, 200) | None
    start: Month | None
    end: Month | None
    current: bool
    lines: list[int] = Field(max_length=50)


class EditedEducation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    degree: Degree | None
    field: text(0, 200) | None
    institution: text(0, 200) | None
    end_year: int | None = Field(ge=1900, le=2100)
    expected: bool
    lines: list[int] = Field(max_length=50)


class Edits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experience: list[EditedJob] = Field(max_length=30)
    education: list[EditedEducation] = Field(max_length=15)


class UnreadJob(BaseModel):
    """Dates in the work history that no job of the profile uses."""
    title: str | None
    start: str
    end: str | None
    current: bool
    line: int


class Resume(ResumeItem):
    lines: list[ResumeLine]
    hidden: list[Hidden] = Field(description="Text a person cannot see on the page. No model gets it.")
    profile: Extraction | None = Field(description="What was read, before any correction.")
    edits: Edits | None = Field(description="Jobs and degrees as HR corrected them; shown instead of the profile's.")
    unread: list[UnreadJob]
    thai: bool = Field(description="The page has Thai text, which is not read reliably.")
    skill_names: dict[str, str] = Field(description="How to write the skills of the profile for people, by id.")


class Uploaded(BaseModel):
    resume: str
    task: int


class JobItem(BaseModel):
    id: str
    title: str
    shortlisted: int = Field(description="Candidates on its shortlist.")


class Needs(BaseModel):
    """What a job requires, as code can check it. Skills by name."""
    model_config = ConfigDict(extra="forbid")
    required: list[text(1, 60)] = Field(max_length=30)
    preferred: list[text(1, 60)] = Field(max_length=30)
    min_years: float | None = Field(ge=0, le=50)
    max_years: float | None = Field(ge=0, le=50)
    min_degree: Degree | None
    fields: list[text(1, 100)] = Field(max_length=20, description="Fields of study the posting names. Shown, not checked.")


class JobPosting(JobItem):
    text: str
    needs: Needs


class Check(BaseModel):
    kind: Literal["skill", "years", "degree"]
    name: str
    required: bool
    state: Literal["met", "listed", "learning", "missing", "unknown"] = Field(description=(
        "Skill: met = in the work history, listed = only elsewhere. unknown: the page has nothing to judge it by."))
    lines: list[int]
    value: str = Field(description="Years worked, or the degree found.")


class Screened(BaseModel):
    resume: str
    name: str | None
    title: str | None
    years: float | None
    checks: list[Check]
    applied: bool
    status: Status | None


# ---- requests ----

class JobRequest(Request):
    title: text(2, 120)
    text: text(20, 20_000)
    needs: Needs


class PostingRequest(Request):
    text: text(20, 20_000)


class DecisionRequest(Request):
    """Both values are stored as given."""
    applied: StrictBool
    status: Status | None = Field(description="null: not decided.")


class LetterRequest(Request):
    subject: text(1, 300)
    body: text(1, 10_000)


class RankingRequest(Request):
    top: int = Field(default=DEFAULT_TOP, ge=1, le=200, description="How many resumes the model scores.")
    resumes: list[Annotated[str, StringConstraints(pattern=RESUME_ID)]] | None = Field(
        default=None, min_length=1, max_length=200, description="Compare only these.")

    @field_validator("resumes")
    @classmethod
    def _once(cls, v):
        if v and len(set(v)) != len(v):
            raise ValueError("a resume is listed twice")
        return v


class AskRequest(Request):
    question: text(3, 300)


class MessageRequest(Request):
    text: text(1, 2000)


class ApprovalRequest(Request):
    """One true or false for every action that is waiting, by action id."""
    approvals: dict[str, StrictBool] = Field(min_length=1, max_length=20)


# ---- the assistant ----

class ThreadItem(BaseModel):
    id: str
    created_at: datetime
    title: str | None = Field(default=None, description="The first message.")


class ToolUse(BaseModel):
    name: str
    args: dict[str, Any]
    result: str


class Message(BaseModel):
    role: Literal["user", "assistant", "note"]
    text: str
    tools: list[ToolUse] = []


class Action(BaseModel):
    id: str
    kind: Literal["send_email", "shortlist"]
    args: dict[str, Any] = Field(description="Exactly what is done if HR approves.")


class Thread(ThreadItem):
    status: Literal["idle", "working", "waiting"] = Field(description="waiting: for HR's approval.")
    task: int | None = Field(description="The newest message's task.")
    error: str | None = Field(description="Why the newest message was not answered.")
    messages: list[Message]
    pending: list[Action]


class WaitingThread(BaseModel):
    thread: str
    title: str | None
    actions: list[Action]


class Done(Action):
    thread: str
    done_at: datetime
