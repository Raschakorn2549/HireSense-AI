"""Step 6.2 — the endpoints of F1 to F4. No AI in here: they check, store, queue and show."""

from __future__ import annotations

import re
import secrets
import tempfile
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Annotated

import pypdfium2 as pdfium
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi import Path as InPath
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from hiresense.agent import Agent, Decision, NothingWaiting, OtherActions
from hiresense.agent_tools import JOB_ID, RESUME_ID, make_tools
from hiresense.api import schemas as s
from hiresense.api.engine import Engine, Models
from hiresense.api.tasks import DB_DOWN, Queue, QueueFull, ThreadHasTask, Worker, log
from hiresense.chunk import section_chunks
from hiresense.judge import private_view
from hiresense.pdf_text import ResumeText, extract
from hiresense.store_pg import AlreadyStored, ThreadBusy, insert_upload, load_resumes, pg_agent
from hiresense.taxonomy import load_taxonomy

MAX_PDF = 5 * 1024 * 1024
MAX_PAGES = 10
_PDFIUM = threading.Lock()                       # PDFium must not run in two threads at once
_DATA = re.compile(r'\A<data tool="[^"]*">\n(.*)\n</data>\Z', re.S)

ResumeId = Annotated[str, InPath(pattern=RESUME_ID)]
JobId = Annotated[str, InPath(pattern=JOB_ID)]
ThreadId = Annotated[str, InPath(pattern=r"^t-[0-9a-f]{16}$")]


class NoPolicy:
    """The requests' agent reads conversations and passes on HR's answers. It has no LLM."""
    name = "none"

    def decide(self, messages, tools) -> Decision:
        raise RuntimeError("no LLM work inside a request")


class Service:
    """The database, the queue and its worker. Nothing is opened before start()."""

    def __init__(self, open_db: Callable[[], ConnectionPool], models: Callable[[], Models], work: bool = True):
        self._open, self._models, self._work = open_db, models, work

    def start(self) -> None:
        self.db = self._open()
        self.queue = Queue(self.db)
        self.agent: Agent = pg_agent(self.db, NoPolicy(), make_tools(None))
        self.engine = Engine(self.db, self.queue, self._models)
        self.worker = Worker(self.queue, self.engine.handlers, self._recover)
        if self._work:
            self.worker.start()

    def stop(self) -> None:
        if self._work:
            self.worker.stop()
        self.db.close()

    def _recover(self) -> None:
        for t in self.rows("SELECT id FROM threads"):
            with suppress(ThreadBusy):                # an approval is being answered right now: that finishes it
                self.agent.finish_approved(t["id"])
        try:
            self.engine.index()                      # now, so that the first question need not wait for it
        except DB_DOWN:
            raise
        except Exception as e:  # noqa: BLE001 — Ollama is off: the first task that needs it tries again, and says so
            log.warning("resumes not indexed yet: %s", type(e).__name__)

    def rows(self, sql: str, args=()) -> list[dict]:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(sql, args).fetchall()


def read_pdf(pdf: bytes) -> ResumeText:
    """The uploaded file's text, or 422 with the reason."""
    if not pdf.startswith(b"%PDF-"):
        raise HTTPException(422, "this is not a PDF file")
    with _PDFIUM, tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"
        path.write_bytes(pdf)
        try:
            doc = pdfium.PdfDocument(path)
            pages = len(doc)
            doc.close()
            if pages > MAX_PAGES:
                raise HTTPException(422, f"the file has {pages} pages; at most {MAX_PAGES} are read")
            resume = extract(path)
        except pdfium.PdfiumError as e:
            raise HTTPException(422, "the PDF cannot be opened (damaged, or it needs a password)") from e
    if not section_chunks("R-000", private_view(resume).resume):
        raise HTTPException(422, "no resume text found in the PDF (a scanned image?)")
    return resume


def messages_for_hr(state: dict) -> list[s.Message]:
    """The conversation, with each tool's result next to the call instead of in between."""
    results = {m["call_id"]: m["content"] for m in state.get("messages", []) if m["role"] == "tool"}
    out = []
    for m in state.get("messages", []):
        if m["role"] == "tool":
            continue
        tools = []
        for c in m.get("tool_calls", []):
            result = results.get(c["id"], "")
            data = _DATA.match(result)
            tools.append(s.ToolUse(name=c["name"], args=c["args"], result=data.group(1) if data else result))
        out.append(s.Message(role=m["role"], text=m["content"], tools=tools))
    return out


def make_router(service: Service) -> APIRouter:
    r = APIRouter()

    def add(kind: str, payload: dict, thread: str | None = None) -> int:
        try:
            return service.queue.add(kind, payload, thread)
        except QueueFull as e:
            raise HTTPException(429, str(e)) from e
        except ThreadHasTask as e:
            raise HTTPException(409, str(e)) from e

    def one(sql: str, value: str, what: str) -> dict:
        rows = service.rows(sql, (value,))
        if not rows:
            raise HTTPException(404, f"there is no {what} {value}")
        return rows[0]

    # ---- tasks ----

    @r.get("/tasks/{task_id}")
    def get_task(task_id: Annotated[int, InPath(ge=1, le=2**63 - 1)]) -> s.Task:
        row = service.queue.get(task_id)
        if row is None:
            raise HTTPException(404, f"there is no task {task_id}")
        return s.Task.model_validate(row)

    # ---- F1: resumes ----

    item = ("SELECT r.id, r.source, r.origin, r.created_at, p.resume_id IS NOT NULL AS has_profile, p.extraction "
            "FROM resumes r LEFT JOIN profiles p ON p.resume_id = r.id ")

    @r.get("/resumes")
    def list_resumes() -> list[s.ResumeItem]:
        return [s.ResumeItem.model_validate(x) for x in service.rows(item + "ORDER BY r.id")]

    @r.get("/resumes/{resume_id}")
    def get_resume(resume_id: ResumeId) -> s.Resume:
        row = one(item + "WHERE r.id = %s", resume_id, "resume")
        resume = load_resumes(service.db, [resume_id])[resume_id]
        seen = {pdf: private for private, pdf in private_view(resume).original.items()}
        names = load_taxonomy()[1]
        skills = [x["id"] for x in (row["extraction"] or {}).get("skills", [])]
        return s.Resume(**{k: row[k] for k in s.ResumeItem.model_fields}, profile=row["extraction"],
                        skill_names={x: names[x]["canonical"] if x in names else x for x in skills},
                        lines=[s.ResumeLine(no=li.no, page=li.page, section=li.section, text=li.text,
                                            seen_as=seen.get(li.no)) for li in resume.lines],
                        hidden=[s.Hidden(page=h.page, after_line=h.after_line, reason=h.reason, text=h.text)
                                for h in resume.hidden])

    @r.post("/resumes", status_code=202)
    def upload_resume(file: UploadFile) -> s.Uploaded:
        pdf = file.file.read(MAX_PDF + 1)
        if len(pdf) > MAX_PDF:
            raise HTTPException(413, f"the file is larger than {MAX_PDF // 1024 // 1024} MB")
        resume = read_pdf(pdf)
        name = re.sub(r"[\x00-\x1f\x7f]", "", re.split(r"[\\/]", file.filename or "")[-1])[:200] or "resume.pdf"
        try:
            rid = insert_upload(service.db, name, pdf, resume)
        except AlreadyStored as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return s.Uploaded(resume=rid, task=add("add_resume", {"resume": rid}))

    @r.post("/resumes/{resume_id}/profile", status_code=202)
    def read_profile(resume_id: ResumeId) -> s.Accepted:
        one("SELECT id FROM resumes WHERE id = %s", resume_id, "resume")
        return s.Accepted(task=add("add_resume", {"resume": resume_id}))      # also indexes it, if that failed before

    # ---- F2: jobs and ranking ----

    jobs = "SELECT id, coalesce(spec ->> 'title', id) AS title, text FROM jobs "

    @r.get("/jobs")
    def list_jobs() -> list[s.JobItem]:
        return [s.JobItem(id=x["id"], title=x["title"]) for x in service.rows(jobs + "ORDER BY id")]

    @r.get("/jobs/{job_id}")
    def get_job(job_id: JobId) -> s.JobPosting:
        return s.JobPosting.model_validate(one(jobs + "WHERE id = %s", job_id, "job"))

    @r.post("/jobs/{job_id}/ranking", status_code=202)
    def rank(job_id: JobId, body: s.RankingRequest) -> s.Accepted:
        get_job(job_id)
        if body.resumes:
            known = {x["id"] for x in service.rows("SELECT id FROM resumes WHERE id = ANY(%s)", (body.resumes,))}
            if missing := [x for x in body.resumes if x not in known]:
                raise HTTPException(404, f"there is no resume {missing[0]}")
        return s.Accepted(task=add("ranking", {"job": job_id, "resumes": body.resumes, "top": body.top}))

    @r.get("/jobs/{job_id}/ranking")
    def last_ranking(job_id: JobId) -> s.Task | None:
        """The newest finished ranking of this job, so a reloaded page need not run it again."""
        get_job(job_id)
        row = service.queue.latest("ranking", "job", job_id, "done")
        return s.Task.model_validate(row) if row else None

    # ---- F3: questions ----

    @r.post("/ask", status_code=202)
    def ask(body: s.AskRequest) -> s.Accepted:
        return s.Accepted(task=add("ask", {"question": body.question}))

    # ---- F4: the assistant ----

    threads = ("SELECT id, created_at, (SELECT payload ->> 'text' FROM tasks WHERE thread = threads.id "
               "ORDER BY tasks.id LIMIT 1) AS title FROM threads ")

    def thread_row(thread_id: str) -> dict:
        return one(threads + "WHERE id = %s", thread_id, "conversation")

    @r.get("/agent/threads")
    def list_threads() -> list[s.ThreadItem]:
        return [s.ThreadItem.model_validate(x) for x in service.rows(threads + "ORDER BY created_at DESC, id")]

    @r.post("/agent/threads", status_code=201)
    def new_thread() -> s.ThreadItem:
        return s.ThreadItem.model_validate(service.rows("INSERT INTO threads (id) VALUES (%s) RETURNING *",
                                                        (f"t-{secrets.token_hex(8)}",))[0])

    @r.get("/agent/threads/{thread_id}")
    def get_thread(thread_id: ThreadId) -> s.Thread:
        row = thread_row(thread_id)
        task = service.queue.latest("message", "thread", thread_id)        # before the state: "done" means it is all there
        state, asked = service.agent.view(thread_id)
        working = task is not None and task["status"] in ("queued", "running")
        return s.Thread(**row, status="working" if working else "waiting" if asked else "idle",
                        task=task and task["id"], error=task and task["error"], messages=messages_for_hr(state),
                        pending=[] if working else [s.Action.model_validate(a) for a in asked])

    @r.post("/agent/threads/{thread_id}/messages", status_code=202)
    def send_message(thread_id: ThreadId, body: s.MessageRequest) -> s.Accepted:
        thread_row(thread_id)
        if service.agent.view(thread_id)[1]:
            raise HTTPException(409, "an approval is waiting: approve or reject it first")
        return s.Accepted(task=add("message", {"thread": thread_id, "text": body.text}, thread_id))

    @r.post("/agent/threads/{thread_id}/approvals")
    def approve(thread_id: ThreadId, body: s.ApprovalRequest) -> s.Thread:
        thread_row(thread_id)
        try:
            service.agent.approve(thread_id, body.approvals)
        except (NothingWaiting, OtherActions, ThreadBusy) as e:
            raise HTTPException(409, str(e)) from e
        return get_thread(thread_id)

    @r.get("/outbox")
    def outbox() -> list[s.Done]:
        """What was done after HR approved it, newest first. Nothing leaves this machine."""
        return [s.Done.model_validate(x) for x in service.rows(
            "SELECT thread, id, kind, args, done_at FROM actions ORDER BY done_at DESC, thread, id")]

    return r
