"""Step 6.1 — the library's data in PostgreSQL.

    PgVectorStore   the VectorStore interface over pgvector (exact search, same order as the others)
    add_resume      one PDF -> its lines, chunks and vectors, all or nothing
    load_pool       the agent's Pool from the database; built by the same build_pool as Phase 5
    pg_agent        an Agent whose state, approvals and outbox survive a restart
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import errors, sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from hiresense.agent import MAX_STEPS, Agent, Policy, ProposeTool, ReadTool, audit_actions
from hiresense.agent_tools import SEARCH_K, Pool, Readers, build_pool
from hiresense.chunk import Chunk, section_chunks
from hiresense.embed import Embedder, EmbedError
from hiresense.judge import private_view
from hiresense.match import Job
from hiresense.pdf_text import HiddenText, Line, ResumeText, extract
from hiresense.retrieve import Dense
from hiresense.vectorstore import _ranked, _unit

log = logging.getLogger("uvicorn.error")

EMBED = "bge-m3"
DIM = 1024                           # the vector(1024) column


# ---- vectors ---------------------------------------------------------------------------------

class PgVectorStore:
    """Vectors in a table (id text, embedding vector(dim)). `within` limits every search to those
    ids: one table holds the whole pool, while an evaluation runs on the part it was measured on."""

    def __init__(self, pool: ConnectionPool, dim: int = DIM, table: str = "chunk_vectors",
                 within: Sequence[str] | None = None):
        if not re.fullmatch(r"[a-z_]+", table):
            raise ValueError("table name")
        self.dim, self._pool, self._table = dim, pool, sql.Identifier(table)
        self._within = None if within is None else sorted(set(within))

    def _sql(self, text: str) -> sql.Composed:
        return sql.SQL(text).format(t=self._table)

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        unit = _unit(vectors, self.dim)
        try:
            with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.executemany(self._sql("INSERT INTO {t} (id, embedding) VALUES (%s, %s)"), list(zip(ids, unit)))
        except errors.UniqueViolation as exc:
            raise ValueError("ids must be new and unique") from exc

    def search(self, query: Sequence[float], k: int) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        q = _unit([query], self.dim)[0]
        # A few more than k, then the same ranking code as the other stores.
        with self._pool.connection() as conn:
            rows = conn.execute(self._sql(
                "SELECT id, embedding <=> %(q)s AS d FROM {t} WHERE %(ids)s::text[] IS NULL OR id = ANY(%(ids)s) "
                "ORDER BY d, id LIMIT %(n)s"), {"q": q, "ids": self._within, "n": k + 10}).fetchall()
        return _ranked([(i, 1.0 - d) for i, d in rows], k)

    def delete(self, ids: Sequence[str]) -> None:
        with self._pool.connection() as conn:
            conn.execute(self._sql("DELETE FROM {t} WHERE id = ANY(%s)"), (list(ids),))

    def __len__(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute(self._sql("SELECT count(*) FROM {t} WHERE %(ids)s::text[] IS NULL OR id = ANY(%(ids)s)"),
                                {"ids": self._within}).fetchone()[0]


# ---- resumes and jobs --------------------------------------------------------------------------

def add_resume(db: ConnectionPool, rid: str, path: Path, origin: str, embedder: Embedder | None) -> bool:
    """Reads the PDF and saves it with everything derived from it. False if this id already holds
    the same file; a different file under the id replaces the old one and all that came from it.
    Without an embedder only the text is saved: index_missing does the rest later."""
    pdf = Path(path).read_bytes()
    sha = hashlib.sha256(pdf).hexdigest()
    with db.connection() as conn:
        row = conn.execute("SELECT pdf_sha256 FROM resumes WHERE id = %s", (rid,)).fetchone()
    if row and row[0] == sha:
        return False
    resume = extract(path)
    chunks = section_chunks(rid, private_view(resume).resume) if embedder else []
    vectors = embedder.embed([c.text for c in chunks], "document") if chunks else []     # slow: before the transaction
    with db.connection() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM resumes WHERE id = %s", (rid,))
        _insert_text(cur, rid, origin, Path(path).name, pdf, resume)
        _insert_chunks(cur, rid, chunks, vectors)
    return True


def _insert_text(cur, rid: str, origin: str, name: str, pdf: bytes, resume: ResumeText) -> None:
    cur.execute("INSERT INTO resumes (id, origin, source, pdf, pdf_sha256) VALUES (%s, %s, %s, %s, %s)",
                (rid, origin, name, pdf, hashlib.sha256(pdf).hexdigest()))
    cur.executemany("INSERT INTO resume_lines (resume_id, no, page, section, text) VALUES (%s, %s, %s, %s, %s)",
                    [(rid, li.no, li.page, li.section, li.text) for li in resume.lines])
    cur.executemany("INSERT INTO resume_hidden_text VALUES (%s, %s, %s, %s, %s, %s)",
                    [(rid, n, h.page, h.after_line, h.reason, h.text) for n, h in enumerate(resume.hidden)])


def _insert_chunks(cur, rid: str, chunks: Sequence[Chunk], vectors: Sequence) -> None:
    kept = [(c.cid, v) for c, v in zip(chunks, vectors, strict=True) if v is not None]     # None: too long for the model
    unit = _unit([list(v) for _, v in kept], DIM) if kept else []
    cur.executemany("INSERT INTO chunks (id, resume_id, text) VALUES (%s, %s, %s)", [(c.cid, rid, c.text) for c in chunks])
    cur.executemany("INSERT INTO chunk_vectors (id, embedding) VALUES (%s, %s)",
                    [(cid, u) for (cid, _), u in zip(kept, unit)])


class AlreadyStored(ValueError):
    """The same PDF is in the database; `.rid` says as which resume."""

    def __init__(self, rid: str):
        super().__init__(f"this file is already stored as {rid}")
        self.rid = rid


def insert_upload(db: ConnectionPool, name: str, pdf: bytes, resume: ResumeText) -> str:
    """Saves an uploaded resume under the next free id. It can be searched after index_resume."""
    with db.connection() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("LOCK TABLE resumes IN SHARE ROW EXCLUSIVE MODE")          # two uploads, two ids
        if row := cur.execute("SELECT id FROM resumes WHERE pdf_sha256 = %s", (hashlib.sha256(pdf).hexdigest(),)).fetchone():
            raise AlreadyStored(row[0])
        last = cur.execute("SELECT max(id) FROM (SELECT id FROM resumes UNION ALL SELECT id FROM deleted_resumes) x").fetchone()[0]
        number = int(last[2:]) + 1 if last else 1
        if number > 999:
            raise ValueError("the pool is full (999 resumes)")
        rid = f"R-{number:03d}"
        _insert_text(cur, rid, "upload", name, pdf, resume)
    return rid


class InUse(RuntimeError):
    """A task is working on this resume right now."""


def delete_resume(db: ConnectionPool, rid: str) -> bool:
    """Deletes the file and all that was made from it: text, vectors, profile, corrections,
    decisions, and finished tasks that name it. False if there is no such resume.
    What stays: conversations and approved letters that mention its id, and the models' answer
    cache (files keyed by a hash). The page says so before HR confirms."""
    with db.connection() as conn, conn.transaction():
        if conn.execute("SELECT 1 FROM tasks WHERE status IN ('queued', 'running') AND thread IS NULL "
                        "AND (payload ->> 'resume' = %(r)s OR payload -> 'resumes' ? %(r)s) LIMIT 1", {"r": rid}).fetchone():
            raise InUse(f"{rid} is being read right now; try again when that is done")
        if not conn.execute("DELETE FROM resumes WHERE id = %s", (rid,)).rowcount:
            return False
        conn.execute("INSERT INTO deleted_resumes (id) VALUES (%s) ON CONFLICT DO NOTHING", (rid,))
        conn.execute("DELETE FROM tasks WHERE thread IS NULL AND status IN ('done', 'failed') "
                     "AND (payload::text LIKE %(like)s OR result::text LIKE %(like)s)", {"like": f'%"{rid}"%'})
    return True


def index_resume(db: ConnectionPool, rid: str, embedder: Embedder) -> None:
    """Cuts and embeds a stored resume, so that searches find it. Does nothing the second time."""
    with db.connection() as conn:
        if conn.execute("SELECT 1 FROM chunks WHERE resume_id = %s LIMIT 1", (rid,)).fetchone():
            return
    chunks = section_chunks(rid, private_view(load_resumes(db, [rid])[rid]).resume)
    vectors = embedder.embed([c.text for c in chunks], "document") if chunks else []
    with db.connection() as conn, conn.transaction(), conn.cursor() as cur:
        _insert_chunks(cur, rid, chunks, vectors)


def index_missing(db: ConnectionPool, embedder: Callable[[], Embedder]) -> None:
    """index_resume for every stored resume that has not been indexed. The embedder is asked for only
    if there is one. A resume the model refuses is left out (tried again next time) and does not
    stop the others; if that leaves nothing to search, the refusal is raised."""
    waiting = ("SELECT id FROM resumes r WHERE NOT EXISTS (SELECT 1 FROM chunks WHERE resume_id = r.id) ORDER BY id")
    with db.connection() as conn:
        ids = [r for r, in conn.execute(waiting)]
    refused = None
    for rid in ids:
        try:
            index_resume(db, rid, embedder())
        except EmbedError as e:
            refused = e
            log.warning("%s cannot be searched: the embedding model refused it", rid)
    if refused:
        with db.connection() as conn:
            if not conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0]:
                raise refused


def load_resumes(db: ConnectionPool, ids: Sequence[str] | None = None) -> dict[str, ResumeText]:
    """The resumes as extract() returned them (`source` is the bare file name). NOT private: pass them on through build_pool."""
    want = {"ids": None if ids is None else list(ids)}
    where = "WHERE %(ids)s::text[] IS NULL OR {} = ANY(%(ids)s)"
    with db.connection() as conn:
        sources = dict(conn.execute(f"SELECT id, source FROM resumes {where.format('id')} ORDER BY id", want).fetchall())
        lines: dict[str, list[Line]] = {rid: [] for rid in sources}
        hidden: dict[str, list[HiddenText]] = {rid: [] for rid in sources}
        for rid, no, page, text, section in conn.execute(
                f"SELECT resume_id, no, page, text, section FROM resume_lines {where.format('resume_id')} "
                "ORDER BY resume_id, no", want):
            lines[rid].append(Line(no, page, text, section))
        for rid, page, after, reason, text in conn.execute(
                "SELECT resume_id, page, after_line, reason, text FROM resume_hidden_text "
                f"{where.format('resume_id')} ORDER BY resume_id, seq", want):
            hidden[rid].append(HiddenText(page, after, reason, text))
    if ids is not None and (missing := set(ids) - set(sources)):
        raise KeyError(f"not in the database: {sorted(missing)[:5]}")
    return {rid: ResumeText(s, tuple(lines[rid]), tuple(hidden[rid])) for rid, s in sources.items()}


def job_spec(job: Job) -> dict | None:
    """The spec as JSON keeps it: YAML dates become "YYYY-MM-DD"."""
    return None if job.spec is None else json.loads(json.dumps(job.spec, default=str))


def save_jobs(db: ConnectionPool, jobs: Sequence[Job]) -> None:
    with db.connection() as conn, conn.cursor() as cur:
        cur.executemany("INSERT INTO jobs (id, text, spec) VALUES (%s, %s, %s) "
                        "ON CONFLICT (id) DO UPDATE SET text = excluded.text, spec = excluded.spec",
                        [(j.id, j.text, None if j.spec is None else Jsonb(job_spec(j))) for j in jobs])


def load_jobs(db: ConnectionPool) -> dict[str, Job]:
    with db.connection() as conn:
        return {i: Job(i, text, spec) for i, text, spec in conn.execute("SELECT id, text, spec FROM jobs ORDER BY id")}


def load_pool(db: ConnectionPool, readers: Readers, taxonomy: dict[str, dict], embedder: Embedder,
              ids: Sequence[str] | None = None, k: int = SEARCH_K) -> Pool:
    """build_pool over the stored resumes (default: all that are indexed) and vectors. The chunks are cut again and must equal the
    stored ones: vectors of an older chunking (or redaction) must not answer for the new text."""
    if ids is None:
        with db.connection() as conn:
            ids = [r for r, in conn.execute("SELECT DISTINCT resume_id FROM chunks ORDER BY resume_id")]

    def dense(index):
        with db.connection() as conn:
            stored = dict(conn.execute("SELECT id, text FROM chunks WHERE resume_id = ANY(%s)", (list(ids),)).fetchall())
        if stored != {c.cid: c.text for c in index.chunks}:
            raise RuntimeError("the stored chunks are out of date: add the resumes again")
        index.stores[EMBED] = PgVectorStore(db, within=list(index.by_id))
        return [Dense(index, EMBED, embedder)]

    return build_pool(load_resumes(db, ids), load_jobs(db), readers, taxonomy, k, dense)


# ---- the agent -----------------------------------------------------------------------------------

class ThreadBusy(RuntimeError):
    """Another request is working on this thread right now."""


@contextmanager
def thread_lock(db: ConnectionPool, thread: str) -> Iterator[None]:
    """One request per thread at a time, across processes. The lock belongs to the connection, so
    a program that dies lets go of it. Not waiting: the other request may take minutes (an LLM)."""
    with db.connection() as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 61))", (thread,)).fetchone()[0]:
            raise ThreadBusy(f"thread {thread} is busy")
        try:
            yield
        finally:
            conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 61))", (thread,))


FURTHER = ("interview", "offer", "hired")              # an approved shortlist must not pull anyone back from here


def set_decision(conn, job: str, resume: str, actor: str, status: str | None, applied: bool | None = None,
                 reason: str | None = None, note: str | None = None) -> dict:
    """Where somebody stands for a job, and the line in its history. None leaves `applied` and the note as
    they are; the reason too, as long as the status is the same. The caller holds the transaction."""
    old = conn.execute("SELECT applied, status, reason, note FROM decisions WHERE job_id = %s AND resume_id = %s FOR UPDATE",
                       (job, resume)).fetchone() or (False, None, "", "")
    now = {"applied": old[0] if applied is None else applied, "status": status,
           "reason": (old[2] if status == old[1] else "") if reason is None else reason, "note": old[3] if note is None else note}
    if status is None and not now["note"]:
        conn.execute("DELETE FROM decisions WHERE job_id = %s AND resume_id = %s", (job, resume))
    else:
        conn.execute("INSERT INTO decisions AS d (job_id, resume_id, applied, status, reason, note) "
                     "VALUES (%(job)s, %(resume)s, %(applied)s, %(status)s, %(reason)s, %(note)s) "
                     "ON CONFLICT (job_id, resume_id) DO UPDATE SET applied = excluded.applied, status = excluded.status, "
                     "reason = excluded.reason, note = excluded.note, "
                     "decided_at = CASE WHEN d.status IS DISTINCT FROM excluded.status THEN now() ELSE d.decided_at END",
                     now | {"job": job, "resume": resume})
    if status != old[1]:
        conn.execute("INSERT INTO decision_events (job_id, resume_id, status, reason, actor) VALUES (%s, %s, %s, %s, %s)",
                     (job, resume, status, now["reason"], actor))
    elif now["reason"] != old[2]:                              # why, said a moment later: the same step
        conn.execute("UPDATE decision_events SET reason = %s WHERE id = (SELECT max(id) FROM decision_events "
                     "WHERE job_id = %s AND resume_id = %s)", (now["reason"], job, resume))
    return now


def write_action(db: ConnectionPool, action: dict) -> str:
    """The "send". Asked twice for the same action it does nothing the second time: that happens
    when the program died after this row was saved and before the agent's state was. Asked for
    different content under the same id, it refuses. An approved shortlist also becomes the
    candidates' status for that job, in the same transaction, unless they are further along already."""
    key = (action["thread"], action["id"])
    with db.connection() as conn, conn.transaction():
        new = conn.execute("INSERT INTO actions (thread, id, kind, args, hash) VALUES (%s, %s, %s, %s, %s) "
                           "ON CONFLICT DO NOTHING", (*key, action["kind"], Jsonb(action["args"]), action["hash"])).rowcount
        if new and action["kind"] == "shortlist":
            job = action["args"].get("job")
            for (resume,) in conn.execute(
                    "SELECT r.id FROM jobs j, resumes r WHERE j.id = %s AND r.id = ANY(%s) AND NOT EXISTS (SELECT 1 FROM decisions d "
                    "WHERE d.job_id = j.id AND d.resume_id = r.id AND d.status = ANY(%s)) ORDER BY r.id",
                    (job, action["args"].get("resumes") or [], list(FURTHER))).fetchall():
                set_decision(conn, job, resume, "assistant", "shortlist")
        if not new:
            old = conn.execute("SELECT kind, args, hash FROM actions WHERE thread = %s AND id = %s", key).fetchone()
            if old != (action["kind"], action["args"], action["hash"]):
                raise RuntimeError(f"action {key[1]} of thread {key[0]} was already done with other content")
    return "-".join(key)


def outbox(db: ConnectionPool, thread: str | None = None) -> list[dict]:
    with db.connection() as conn:
        rows = conn.execute("SELECT thread, id, kind, args, hash FROM actions "
                            "WHERE %(t)s::text IS NULL OR thread = %(t)s ORDER BY done_at, thread, id", {"t": thread}).fetchall()
    return [dict(zip(("thread", "id", "kind", "args", "hash"), r)) for r in rows]


def pg_agent(db: ConnectionPool, policy: Policy, tools: Sequence[ReadTool | ProposeTool],
             max_steps: int = MAX_STEPS) -> Agent:
    write = lambda action, _folder: write_action(db, action)           # noqa: E731
    return Agent(policy, tools, None, executors={"send_email": write, "shortlist": write}, max_steps=max_steps,
                 checkpointer=PostgresSaver(db), lock=lambda thread: thread_lock(db, thread))


def audit_thread(db: ConnectionPool, agent: Agent, thread: str) -> list[str]:
    return audit_actions(agent.events(thread), [(f"{a['thread']}-{a['id']}", a) for a in outbox(db, thread)])
