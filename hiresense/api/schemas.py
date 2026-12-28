"""Step 6.2 — what the API takes and gives. The web page's types are made from these (OpenAPI)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator

from hiresense.agent_tools import JOB_ID, RESUME_ID
from hiresense.api.engine import DEFAULT_TOP
from hiresense.find import Change
from hiresense.schema import Degree, Extraction

Place = Literal["work", "other", "learning"]
Status = Literal["new", "hold", "shortlist", "interview", "offer", "hired", "rejected", "withdrawn"]
JobState = Literal["draft", "open", "closed"]
# Why somebody is out. All about the job: age, sex or looks are not on the list on purpose.
Reason = Literal["", "skills", "experience", "education", "interview", "salary", "filled", "other_offer", "no_reply", "other"]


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
    place: Place | None = Field(description="work: in the work history. other: elsewhere, e.g. a skills list. "
                                     "learning: only as something they learn or say they lack. null: the question names nothing to look for.")


class Nearby(BaseModel):
    """Another question, one step wider, that somebody does fit. HR chooses it."""
    change: Change = Field(description="any: one of the terms is enough. fewer: without one of them. years, without: that "
                                       "condition is dropped. related: a related skill instead of one that was asked for.")
    question: str
    terms: list[str]
    any_of: bool
    people: int


class AskResult(BaseModel):
    question: str
    method: Literal["words", "model", "near"] = Field(default="model", description=(
        "words: every resume was searched for `terms`, and `mentions` is everyone. "
        "model: a model read the closest passages; `answers` may be incomplete. "
        "near: `answers` are the closest passages themselves; nobody checked that they fit."))
    terms: list[str] = Field(default=[], description="The skills or names the question names.")
    any_of: bool = Field(default=False, description="One of the terms is enough.")
    at_work: bool = Field(default=False, description="The question asks for use in a job.")
    without: list[str] = Field(default=[], description="None of these may be named.")
    without_at_work: bool = Field(default=False, description="They may be named, but not in a job.")
    min_years: float | None = Field(default=None, description="Years of work, all jobs together.")
    max_years: float | None = None
    pool: int = Field(default=0, description="Resumes searched for the terms.")
    mentions: list[Mention] = Field(default=[], description="Everyone who names the terms, work first.")
    unsure: list[Mention] = Field(default=[], description="They fit, but their years of work could not be read.")
    left_out: list[Mention] = Field(default=[], description="They would fit, but name one of `without`, on these lines.")
    nearby: list[Nearby] = Field(default=[], description="Only when nobody fits.")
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
    status: Status | None = Field(description="null: not a candidate for this job, there is only a note.")
    reason: Reason
    note: str = Field(description="HR's own words about this person and this job.")


class Event(BaseModel):
    """One change of where somebody stands."""
    job: str
    status: Status | None = Field(description="null: no longer a candidate for this job.")
    reason: Reason
    actor: Literal["hr", "assistant"] | None = Field(description="assistant: HR approved its shortlist. null: not recorded.")
    at: datetime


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
    history: list[Event] = Field(description="Every change of where they stand, newest first.")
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
    state: JobState
    openings: int | None = Field(description="How many people to hire. null: not said.")
    counts: dict[str, int] = Field(description="Candidates by status. A status nobody has is left out.")


class Needs(BaseModel):
    """What a job requires, as code can check it. Skills by name; "X or Y" is met by either."""
    model_config = ConfigDict(extra="forbid")
    required: list[text(1, 200)] = Field(max_length=30)
    preferred: list[text(1, 200)] = Field(max_length=30)
    min_years: float | None = Field(ge=0, le=50)
    max_years: float | None = Field(ge=0, le=50)
    min_degree: Degree | None
    fields: list[text(1, 100)] = Field(max_length=20, description="Fields of study the posting names. Shown, not checked.")


class Personal(BaseModel):
    kind: Literal["sex", "age"]
    text: str = Field(description="The line of the posting that asks for it.")


class PostingRead(BaseModel):
    title: str | None
    needs: Needs
    personal: list[Personal] = Field(description="Where the posting says which sex or age it wants. Never used to compare people.")


class JobPosting(JobItem):
    text: str
    needs: Needs
    personal: list[Personal]


class Check(BaseModel):
    kind: Literal["skill", "years", "degree"]
    name: str
    required: bool
    state: Literal["met", "listed", "learning", "missing", "unknown"] = Field(description=(
        "Skill: met = in the work history, listed = only elsewhere. unknown: the page has nothing to judge it by."))
    lines: list[int]
    value: str = Field(description="Years worked, the degree found, or which of \"X or Y\".")


class Screened(BaseModel):
    resume: str
    name: str | None
    title: str | None
    years: float | None
    checks: list[Check]
    applied: bool
    status: Status | None
    reason: Reason
    note: str


# ---- requests ----

class JobRequest(Request):
    title: text(2, 120)
    text: text(20, 20_000)
    needs: Needs
    state: JobState = "open"
    openings: int | None = Field(default=None, ge=1, le=999)


class PostingRequest(Request):
    text: text(20, 20_000)


class DecisionRequest(Request):
    """Stored as given, except that a missing note leaves the old one, and so does a missing reason
    as long as the status is the same. Somebody who applied is a candidate: null becomes "new"."""
    applied: StrictBool
    status: Status | None = Field(description="null: not a candidate for this job.")
    reason: Reason | None = Field(default=None, description="Why somebody is out: only with rejected or withdrawn.")
    note: text(0, 1000) | None = Field(default=None, description="HR's own words. null: leave the note as it is.")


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
    nearby: StrictBool = Field(default=False, description="Show the passages closest in meaning instead of an answer.")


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
