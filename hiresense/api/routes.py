"""Steps 6.2 and 6.7 — the endpoints of F1 to F4, and what HR decides and corrects by hand.
No AI in here: they check, store, queue and show."""

from __future__ import annotations

import re
import secrets
import tempfile
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import date
from pathlib import Path
from typing import Annotated

import pypdfium2 as pdfium
from fastapi import APIRouter, Form, HTTPException, Response, UploadFile
from fastapi import Path as InPath
from psycopg import errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from hiresense import screen
from hiresense.agent import Agent, Decision, NothingWaiting, OtherActions
from hiresense.agent_tools import JOB_ID, RESUME_ID, make_tools
from hiresense.api import schemas as s
from hiresense.api.engine import Engine, Models
from hiresense.api.people import People
from hiresense.api.tasks import DB_DOWN, Queue, QueueFull, ThreadHasTask, Worker, log
from hiresense.chunk import section_chunks
from hiresense.fair import personal
from hiresense.find import ask as read_question
from hiresense.judge import private_view
from hiresense.pdf_text import ResumeText, extract
from hiresense.store_pg import (
    AlreadyStored,
    InUse,
    ThreadBusy,
    delete_resume,
    insert_upload,
    load_resumes,
    pg_agent,
    set_decision,
)
from hiresense.taxonomy import load_taxonomy

MAX_PDF = 5 * 1024 * 1024
MAX_PAGES = 10
_PDFIUM = threading.Lock()                       # PDFium must not run in two threads at once
_JOBS_LOCK = 6_700_002
# Thai letters, and the private codes that some Thai fonts use for vowels and tone marks.
_THAI = re.compile(r"[\u0e01-\u0e5b\uf700-\uf71a]")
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
        self.people = People(self.db)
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
        if is_thai(resume):
            raise HTTPException(422, "the resume is in Thai: only resumes with English headings can be read")
        raise HTTPException(422, "no resume text found in the PDF (a scanned image?)")
    return resume


def is_thai(resume: ResumeText) -> bool:
    """More than a Thai name or address: enough that part of the resume is not understood."""
    return sum(len(_THAI.findall(line.text)) for line in resume.lines) >= 40


def needs_of(spec: dict | None) -> s.Needs:
    r = screen.requirements(spec, load_taxonomy()[1])
    return s.Needs(required=[t.name for t in r.required], preferred=[t.name for t in r.preferred], min_years=r.min_years,
                   max_years=r.max_years, min_degree=r.min_degree, fields=list(r.fields))


def personal_of(posting: str) -> list[s.Personal]:
    return [s.Personal(kind=p.kind, text=p.text) for p in personal(posting)]


def spec_of(title: str, needs: s.Needs, old: dict | None = None) -> dict:
    """The needs in the form of dataset/jobs/*.yaml: taxonomy ids where there is one, else HR's words."""
    taxonomy = load_taxonomy()[1]

    def ids(names: list[str]) -> list[str]:
        return list(dict.fromkeys(screen.key(screen.term(n, taxonomy)) for n in names))
    required = ids(needs.required)
    return {**(old or {}), "title": title, "required_skills": required,
            "preferred_skills": [x for x in ids(needs.preferred) if x not in required],
            "experience": {"min_years": needs.min_years, "max_years": needs.max_years},
            "education": {"min_degree": needs.min_degree, "fields": needs.fields}}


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
            return service.queue.add(kind, payload, thread, once=thread is None)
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

    def known() -> dict[str, dict]:
        """What the lists show about each person, on top of the stored row."""
        decided: dict[str, list] = {}
        for d in service.rows("SELECT resume_id, job_id AS job, applied, status, reason, note FROM decisions ORDER BY job_id"):
            decided.setdefault(d.pop("resume_id"), []).append(d)
        return {rid: {"name": p.card.name, "title": p.title, "years": p.years, "decisions": decided.get(rid, [])}
                for rid, p in service.people.all().items()}

    @r.get("/resumes")
    def list_resumes() -> list[s.ResumeItem]:
        rows, about = service.rows(item + "ORDER BY r.id"), known()
        return [s.ResumeItem.model_validate(x | about[x["id"]]) for x in rows if x["id"] in about]

    @r.get("/resumes/{resume_id}")
    def get_resume(resume_id: ResumeId) -> s.Resume:
        row = one(item + "WHERE r.id = %s", resume_id, "resume")
        about, person = known().get(resume_id), service.people.all().get(resume_id)
        if about is None or person is None:                          # deleted a moment ago
            raise HTTPException(404, f"there is no resume {resume_id}")
        row |= about
        resume = load_resumes(service.db, [resume_id])[resume_id]
        shown = person.edits or row["extraction"]
        used = [n for j in (shown or {}).get("experience") or [] for n in j["lines"]]
        unread = screen.unread_dates(person.card.spans, used) if shown else []
        seen = {pdf: private for private, pdf in private_view(resume).original.items()}
        names = load_taxonomy()[1]
        skills = [x["id"] for x in (row["extraction"] or {}).get("skills", [])]
        return s.Resume(**{k: row[k] for k in s.ResumeItem.model_fields}, profile=row["extraction"],
                        history=service.rows("SELECT job_id AS job, status, reason, actor, at FROM decision_events "
                                             "WHERE resume_id = %s ORDER BY id DESC", (resume_id,)),
                        edits=person.edits, unread=[s.UnreadJob.model_validate(vars(x)) for x in unread], thai=is_thai(resume),
                        skill_names={x: names[x]["canonical"] if x in names else x for x in skills},
                        lines=[s.ResumeLine(no=li.no, page=li.page, section=li.section, text=li.text,
                                            seen_as=seen.get(li.no)) for li in resume.lines],
                        hidden=[s.Hidden(page=h.page, after_line=h.after_line, reason=h.reason, text=h.text)
                                for h in resume.hidden])

    @r.post("/resumes", status_code=202)
    def upload_resume(file: UploadFile, job: Annotated[str | None, Form(pattern=JOB_ID)] = None) -> s.Uploaded:
        """job: the posting this person applied for, if HR says so."""
        if job:
            one("SELECT id FROM jobs WHERE id = %s", job, "job")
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
        if job:
            decide(job, rid, s.DecisionRequest(applied=True, status=None))
        return s.Uploaded(resume=rid, task=add("add_resume", {"resume": rid}))

    @r.get("/resumes/{resume_id}/pdf", response_class=Response)
    def original_pdf(resume_id: ResumeId) -> Response:
        """The file as it was uploaded."""
        row = one("SELECT pdf FROM resumes WHERE id = %s", resume_id, "resume")
        return Response(bytes(row["pdf"]), media_type="application/pdf", headers={
            "Content-Disposition": f'inline; filename="{resume_id}.pdf"', "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store"})

    @r.delete("/resumes/{resume_id}")
    def remove_resume(resume_id: ResumeId) -> s.ResumeResult:
        try:
            if not delete_resume(service.db, resume_id):
                raise HTTPException(404, f"there is no resume {resume_id}")
        except InUse as e:
            raise HTTPException(409, str(e)) from e
        return s.ResumeResult(resume=resume_id)

    @r.put("/resumes/{resume_id}/edits")
    def correct(resume_id: ResumeId, body: s.Edits) -> s.Resume:
        """Jobs and degrees as HR says they are. What was read is kept beside it."""
        one("SELECT id FROM resumes WHERE id = %s", resume_id, "resume")
        with service.db.connection() as conn:
            conn.execute("INSERT INTO profile_edits (resume_id, edits) SELECT id, %s FROM resumes WHERE id = %s "
                         "ON CONFLICT (resume_id) DO UPDATE SET edits = excluded.edits, edited_at = now()",
                         (Jsonb(body.model_dump(mode="json")), resume_id))
        return get_resume(resume_id)

    @r.delete("/resumes/{resume_id}/edits")
    def undo_corrections(resume_id: ResumeId) -> s.Resume:
        with service.db.connection() as conn:
            conn.execute("DELETE FROM profile_edits WHERE resume_id = %s", (resume_id,))
        return get_resume(resume_id)

    @r.post("/resumes/{resume_id}/profile", status_code=202)
    def read_profile(resume_id: ResumeId) -> s.Accepted:
        one("SELECT id FROM resumes WHERE id = %s", resume_id, "resume")
        return s.Accepted(task=add("add_resume", {"resume": resume_id}))      # also indexes it, if that failed before

    # ---- F2: jobs and ranking ----

    jobs = ("SELECT id, coalesce(spec ->> 'title', id) AS title, text, spec, state, openings, (SELECT coalesce(jsonb_object_agg(status, n), '{}') "
            "FROM (SELECT status, count(*) AS n FROM decisions d WHERE d.job_id = jobs.id AND status IS NOT NULL GROUP BY status) c) "
            "AS counts FROM jobs ")

    @r.get("/jobs")
    def list_jobs() -> list[s.JobItem]:
        return [s.JobItem.model_validate(x) for x in service.rows(jobs + "ORDER BY id")]

    @r.get("/skills")
    def list_skills() -> list[str]:
        """The skills that are known by more than one name. Any other word can be required too."""
        return sorted({x["canonical"] for x in load_taxonomy()[1].values()}, key=str.lower)

    @r.post("/postings")
    def read_posting(body: s.PostingRequest) -> s.PostingRead:
        """The title and requirements a pasted posting seems to state, for HR to correct. Stores nothing."""
        n = screen.read_posting(body.text, load_taxonomy()[1])
        return s.PostingRead(title=screen.posting_title(body.text), personal=personal_of(body.text), needs=s.Needs(required=[t.name for t in n.required][:30], preferred=[t.name for t in n.preferred][:30],
                       min_years=n.min_years, max_years=n.max_years, min_degree=n.min_degree, fields=list(n.fields)[:20]))

    @r.post("/jobs", status_code=201)
    def new_job(body: s.JobRequest) -> s.JobPosting:
        with service.db.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_JOBS_LOCK,))
            last = conn.execute("SELECT max(id) FROM jobs").fetchone()[0]
            number = int(last[4:]) + 1 if last else 1
            if number > 999:
                raise HTTPException(422, "there is no room for more jobs (999)")
            job_id = f"job-{number:03d}"
            conn.execute("INSERT INTO jobs (id, text, spec, state, openings) VALUES (%s, %s, %s, %s, %s)",
                         (job_id, body.text, Jsonb(spec_of(body.title, body.needs)), body.state, body.openings))
        return get_job(job_id)

    @r.put("/jobs/{job_id}")
    def change_job(job_id: JobId, body: s.JobRequest) -> s.JobPosting:
        old = one(jobs + "WHERE id = %s", job_id, "job")
        with service.db.connection() as conn:
            conn.execute("UPDATE jobs SET text = %s, spec = %s, state = %s, openings = %s WHERE id = %s",
                         (body.text, Jsonb(spec_of(body.title, body.needs, old["spec"])), body.state, body.openings, job_id))
        return get_job(job_id)

    @r.get("/jobs/{job_id}/candidates")
    def candidates(job_id: JobId) -> list[s.Screened]:
        """Everyone in the pool against the job's requirements, most requirements met first. By rules: no model."""
        need = screen.requirements(one(jobs + "WHERE id = %s", job_id, "job")["spec"], load_taxonomy()[1])
        decided = {d["resume_id"]: d for d in service.rows("SELECT * FROM decisions WHERE job_id = %s", (job_id,))}
        rows = []
        for rid, p in service.people.all().items():
            checks = screen.check(p.card, need, date.today(), p.jobs, p.degrees)
            d = decided.get(rid, {})
            rows.append((*screen.order(checks), rid, s.Screened(
                resume=rid, name=p.card.name, title=p.title, years=p.years, checks=[s.Check(**vars(c)) for c in checks],
                applied=d.get("applied", False), status=d.get("status"), reason=d.get("reason", ""), note=d.get("note", ""))))
        return [x[-1] for x in sorted(rows, key=lambda x: x[:-1])]

    @r.put("/jobs/{job_id}/candidates/{resume_id}")
    def decide(job_id: JobId, resume_id: ResumeId, body: s.DecisionRequest) -> s.DecisionRequest:
        """HR's own decision about a candidate. It is a note on this machine: nothing is sent."""
        status = body.status or ("new" if body.applied else None)
        if body.reason and status not in ("rejected", "withdrawn"):
            raise HTTPException(422, "a reason goes with rejected or withdrawn")
        try:
            with service.db.connection() as conn, conn.transaction():
                now = set_decision(conn, job_id, resume_id, "hr", status, body.applied, body.reason, body.note)
        except errors.ForeignKeyViolation as e:
            raise HTTPException(404, f"there is no job {job_id} or no resume {resume_id}") from e
        return s.DecisionRequest(**now)

    @r.get("/jobs/{job_id}")
    def get_job(job_id: JobId) -> s.JobPosting:
        row = one(jobs + "WHERE id = %s", job_id, "job")
        return s.JobPosting.model_validate(row | {"needs": needs_of(row["spec"]), "personal": personal_of(row["text"])})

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
        """A question about skills and years of work is answered here, from every resume. The others go to the model."""
        if body.nearby:
            return s.Accepted(task=add("ask", {"question": body.question, "nearby": True}))
        asked = read_question(body.question, load_taxonomy()[1])
        if not asked.complete:
            return s.Accepted(task=add("ask", {"question": body.question}))
        result = s.AskResult(question=body.question, method="words", searched=[], answers=[], **service.people.find(asked))
        return s.Accepted(task=service.queue.add_done("ask", {"question": body.question}, result.model_dump(mode="json")))

    # ---- F4: the assistant ----

    threads = ("SELECT id, created_at, (SELECT payload ->> 'text' FROM tasks WHERE thread = threads.id "
               "ORDER BY tasks.id LIMIT 1) AS title FROM threads ")

    def thread_row(thread_id: str) -> dict:
        return one(threads + "WHERE id = %s", thread_id, "conversation")

    @r.get("/agent/threads")
    def list_threads() -> list[s.ThreadItem]:
        return [s.ThreadItem.model_validate(x) for x in service.rows(threads + "ORDER BY created_at DESC, id")]

    @r.get("/agent/waiting")
    def list_waiting() -> list[s.WaitingThread]:
        """Every conversation with something that waits for HR's approval, newest first."""
        found = ((t, service.agent.view(t["id"])[1]) for t in service.rows(threads + "ORDER BY created_at DESC, id"))
        return [s.WaitingThread(thread=t["id"], title=t["title"], actions=asked) for t, asked in found if asked]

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

    @r.put("/agent/threads/{thread_id}/letters/{action_id}")
    def edit_letter(thread_id: ThreadId, action_id: Annotated[str, InPath(pattern=r"^a\d{1,6}$")], body: s.LetterRequest) -> s.Thread:
        """HR's own wording of a letter that waits. It still has to be approved, under a new id."""
        thread_row(thread_id)
        try:
            service.agent.edit_email(thread_id, action_id, body.subject, body.body)
        except (NothingWaiting, OtherActions, ThreadBusy) as e:
            raise HTTPException(409, str(e)) from e
        return get_thread(thread_id)

    @r.get("/outbox")
    def outbox() -> list[s.Done]:
        """What was done after HR approved it, newest first. Nothing leaves this machine."""
        return [s.Done.model_validate(x) for x in service.rows(
            "SELECT thread, id, kind, args, done_at FROM actions ORDER BY done_at DESC, thread, id")]

    return r
