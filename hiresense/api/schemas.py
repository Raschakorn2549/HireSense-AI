"""Step 6.2 — what the API takes and gives. The web page's types are made from these (OpenAPI)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator

from hiresense.agent_tools import RESUME_ID
from hiresense.api.engine import DEFAULT_TOP
from hiresense.schema import Extraction


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


def text(least: int, most: int):
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=least, max_length=most)]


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


class AskResult(BaseModel):
    question: str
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

class ResumeItem(BaseModel):
    id: str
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


class Resume(ResumeItem):
    lines: list[ResumeLine]
    hidden: list[Hidden] = Field(description="Text a person cannot see on the page. No model gets it.")
    profile: Extraction | None
    skill_names: dict[str, str] = Field(description="How to write the skills of the profile for people, by id.")


class Uploaded(BaseModel):
    resume: str
    task: int


class JobItem(BaseModel):
    id: str
    title: str


class JobPosting(JobItem):
    text: str


# ---- requests ----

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


class Done(Action):
    thread: str
    done_at: datetime
