"""Step 6.2 — slow work in a queue: the request gets a task id at once, one worker does the work.

One worker, one task at a time, because there is one GPU. The queue is a table, so a task waits
through a restart; one that was running when the program died is run again (at most MAX_ATTEMPTS
times), so every handler must be safe to repeat.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolClosed, PoolTimeout

from hiresense.db import migrate
from hiresense.embed import EmbedError

log = logging.getLogger("uvicorn.error")
MAX_OPEN = 50                        # queued + running; more is refused
MAX_ATTEMPTS = 3
_WORKER_LOCK = 6_200_001
_ONCE_LOCK = 6_700_001
DB_DOWN = (psycopg.OperationalError, PoolTimeout, PoolClosed)


class QueueFull(RuntimeError):
    pass


class ThreadHasTask(RuntimeError):
    """A message in this conversation is still being answered."""


class TaskFailed(Exception):
    """A reason written for HR; shown as it is."""


class Stopping(Exception):
    """The program is shutting down: leave the task as it is, it runs again after the start."""


@dataclass(frozen=True)
class Job:
    """What a handler gets: the task, and `progress(done, total)` for the page."""
    id: int
    payload: dict
    progress: Callable[[int, int], None]


Handler = Callable[[Job], dict]


def error_text(e: Exception) -> str:
    if isinstance(e, TaskFailed):
        return str(e)
    kind = getattr(e, "kind", None)                                       # ReaderError, JudgeError
    if kind == "too_long":
        return "The text is too long for the model."
    if kind in ("truncated", "schema"):
        return "The model's answer was cut off or did not have the right form."
    if isinstance(e, EmbedError):
        return "Ollama refused the request (bge-m3)."
    if type(e).__module__.split(".")[0] in ("httpx", "httpcore", "ollama", "urllib") or isinstance(e, ConnectionError):
        return f"Ollama cannot be reached or refused the request ({type(e).__name__})."
    return f"Something went wrong ({type(e).__name__})."                   # the message may quote a resume


class Queue:
    def __init__(self, db: ConnectionPool):
        self.db = db
        self.added = threading.Event()

    def add(self, kind: str, payload: dict, thread: str | None = None, once: bool = False) -> int:
        """once: if the same request is still open (a double click), its task is the answer."""
        with self.db.connection() as conn, conn.transaction():
            if once:
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (_ONCE_LOCK,))
                if same := conn.execute("SELECT id FROM tasks WHERE status IN ('queued', 'running') AND kind = %s "
                                        "AND payload = %s ORDER BY id LIMIT 1", (kind, Jsonb(payload))).fetchone():
                    return same[0]
            if conn.execute("SELECT count(*) FROM tasks WHERE status IN ('queued', 'running')").fetchone()[0] >= MAX_OPEN:
                raise QueueFull(f"{MAX_OPEN} tasks are waiting already")
            try:
                tid = conn.execute("INSERT INTO tasks (kind, payload, thread) VALUES (%s, %s, %s) RETURNING id",
                                   (kind, Jsonb(payload), thread)).fetchone()[0]
            except errors.UniqueViolation as e:
                raise ThreadHasTask("the last message is still being answered") from e
        self.added.set()
        return tid

    def add_done(self, kind: str, payload: dict, result: dict) -> int:
        """Work that needed no model and is finished already. It has a task so that its address works like any other."""
        with self.db.connection() as conn:
            return conn.execute("INSERT INTO tasks (kind, payload, status, result, started_at, finished_at) "
                                "VALUES (%s, %s, 'done', %s, now(), now()) RETURNING id",
                                (kind, Jsonb(payload), Jsonb(result))).fetchone()[0]

    def _rows(self, where: str, args: Mapping[str, Any]) -> list[dict]:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                "SELECT t.*, CASE WHEN t.status = 'queued' THEN (SELECT count(*) FROM tasks a WHERE a.id < t.id "
                f"AND a.status IN ('queued', 'running')) ELSE 0 END AS ahead FROM tasks t WHERE {where}", args).fetchall()

    def get(self, tid: int) -> dict | None:
        return next(iter(self._rows("t.id = %(id)s", {"id": tid})), None)

    def latest(self, kind: str, key: str, value: str, status: str | None = None) -> dict | None:
        """The newest task of a kind whose payload has key = value (and that status)."""
        return next(iter(self._rows(
            "t.kind = %(kind)s AND t.payload ->> %(key)s = %(value)s AND (%(status)s::text IS NULL OR t.status = %(status)s) "
            "ORDER BY t.id DESC LIMIT 1", {"kind": kind, "key": key, "value": value, "status": status})), None)

    # ---- used by the worker only ----

    def claim(self) -> dict | None:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            return cur.execute("UPDATE tasks SET status = 'running', started_at = now(), attempts = attempts + 1 WHERE id = "
                               "(SELECT id FROM tasks WHERE status = 'queued' ORDER BY id LIMIT 1) RETURNING *").fetchone()

    def requeue_running(self) -> None:
        with self.db.connection() as conn:
            conn.execute("UPDATE tasks SET status = 'failed', finished_at = now(), "
                         "error = 'The program stopped every time it ran this.' WHERE status = 'running' AND attempts >= %s",
                         (MAX_ATTEMPTS,))
            conn.execute("UPDATE tasks SET status = 'queued', progress = NULL WHERE status = 'running'")

    def update(self, tid: int, **columns) -> None:
        names = {"payload", "progress"}
        assert columns and set(columns) <= names
        with self.db.connection() as conn:
            conn.execute(f"UPDATE tasks SET {', '.join(f'{c} = %({c})s' for c in columns)} WHERE id = %(id)s",
                         {**{k: Jsonb(v) for k, v in columns.items()}, "id": tid})

    def finish(self, tid: int, result: dict | None, error: str | None = None) -> None:
        with self.db.connection() as conn:
            conn.execute("UPDATE tasks SET status = %s, result = %s, error = %s, finished_at = now() WHERE id = %s",
                         ("failed" if error else "done", None if result is None else Jsonb(result), error, tid))


class Worker(threading.Thread):
    """Runs `handlers[kind](job)` for one task after another. `recover` runs once, before the first."""

    def __init__(self, queue: Queue, handlers: Mapping[str, Handler], recover: Callable[[], None] = lambda: None):
        super().__init__(name="hiresense-worker", daemon=True)
        self.queue, self.handlers, self.recover = queue, handlers, recover
        self.stopping = threading.Event()

    def stop(self, timeout: float = 5) -> None:
        self.stopping.set()
        self.queue.added.set()
        self.join(timeout)

    def run(self) -> None:
        while not self.stopping.is_set():
            try:
                self._session()
            except Stopping:
                return
            except Exception as e:  # noqa: BLE001 — the database went away, or a bug: try again, never die silently
                log.warning("worker: %s, trying again", type(e).__name__)
            self.stopping.wait(1)

    def _session(self) -> None:
        """Works until the connection that holds the worker lock is lost. The lock makes sure that
        a second API process never runs a task at the same time, or calls ours abandoned."""
        with self.queue.db.connection() as conn:
            if not conn.execute("SELECT pg_try_advisory_lock(%s)", (_WORKER_LOCK,)).fetchone()[0]:
                return
            try:
                migrate(self.queue.db)
                self.queue.requeue_running()
                self.recover()
                while not self.stopping.is_set():
                    conn.execute("SELECT 1")
                    self.queue.added.clear()
                    if task := self.queue.claim():
                        self._do(task)
                    else:
                        self.queue.added.wait(2)
            finally:
                if not conn.broken:
                    conn.execute("SELECT pg_advisory_unlock(%s)", (_WORKER_LOCK,))

    def _do(self, task: dict) -> None:
        tid = task["id"]

        def progress(done: int, total: int) -> None:
            if self.stopping.is_set():
                raise Stopping
            self.queue.update(tid, progress={"done": done, "total": total})

        try:
            result = self.handlers[task["kind"]](Job(tid, task["payload"], progress))
        except (Stopping, *DB_DOWN):
            raise                                                 # still "running": it is queued again
        except Exception as e:  # noqa: BLE001 — a failed task is a result, shown to HR
            log.warning("task %s (%s) failed: %s", tid, task["kind"], type(e).__name__)
            self.queue.finish(tid, None, error_text(e))
        else:
            self.queue.finish(tid, result)
