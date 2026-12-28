"""Step 6.1 — PostgreSQL: migrations, vectors, resumes, and an agent that survives a restart.

Runs in a database of its own, made and dropped here; the one with the seeded data is not touched.
Skipped when there is no server (`docker compose up -d db`)."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import threading
from pathlib import Path

import psycopg
import pytest
import test_vectorstore as contract
from psycopg import conninfo, sql
from test_agent import MAIL, TOOLS, propose

from hiresense.agent import ScriptedPolicy, action_hash
from hiresense.agent_tools import load_jobs
from hiresense.db import database_url, migrate, open_pool
from hiresense.embed import EmbedError
from hiresense.match import Job
from hiresense.pdf_text import extract
from hiresense.scenarios import pdf_path
from hiresense.store_pg import (
    DIM,
    PgVectorStore,
    ThreadBusy,
    add_resume,
    audit_thread,
    index_missing,
    job_spec,
    load_pool,
    load_resumes,
    outbox,
    pg_agent,
    save_jobs,
    thread_lock,
    write_action,
)
from hiresense.vectorstore import ExactStore
from tools.seed import check_synthetic, seed, seed_ids, seeded

ROOT = Path(__file__).resolve().parents[1]
IDS = ["R-001", "R-002", "R-151"]


class FakeEmbedder:
    """The same text always gets the same vector; no model needed."""

    def embed(self, texts, kind):
        return [[random.Random(f"{t}{n}").gauss(0, 1) for n in range(DIM)] for t in texts]


@pytest.fixture(scope="module")
def url():
    try:
        server = database_url()
        admin = psycopg.connect(server, autocommit=True, connect_timeout=3)
    except (RuntimeError, psycopg.OperationalError):
        pytest.skip("no PostgreSQL server: docker compose up -d db")
    name = f"hiresense_test_{os.getpid()}"
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    yield conninfo.make_conninfo(server, dbname=name)
    admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
    admin.close()


@pytest.fixture(scope="module")
def db(url):
    pool = open_pool(url)
    assert migrate(pool) == ["001_init.sql", "002_api.sql", "003_hr.sql", "004_notes.sql", "005_hiring.sql"]
    yield pool
    pool.close()


@pytest.fixture(scope="module")
def resumes(db):
    assert all(add_resume(db, rid, pdf_path(rid), "synthetic", FakeEmbedder()) for rid in IDS)
    save_jobs(db, list(load_jobs().values()))
    return {rid: extract(pdf_path(rid)) for rid in IDS}


@pytest.fixture
def table(db):
    made = []

    def make(dim):
        name = f"vec_{''.join(random.choices('abcdefghij', k=12))}"
        made.append(name)
        with db.connection() as conn:
            conn.execute(sql.SQL('CREATE TABLE {} (id text COLLATE "C" PRIMARY KEY, embedding vector({}) NOT NULL)')
                         .format(sql.Identifier(name), sql.Literal(dim)))
        return PgVectorStore(db, dim, name)
    yield make
    with db.connection() as conn:
        for name in made:
            conn.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(name)))


# ---- migrations --------------------------------------------------------------------------------

def test_migrations_run_once_and_an_edited_one_is_refused(db, tmp_path):
    assert migrate(db) == []
    (tmp_path / "001_init.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after it was applied"):
        migrate(db, tmp_path)


def test_a_failing_migration_leaves_nothing_behind(db, tmp_path):
    (tmp_path / "900_bad.sql").write_text("CREATE TABLE half (a int); SELECT nope;", encoding="utf-8")
    with pytest.raises(psycopg.Error):
        migrate(db, tmp_path)
    with db.connection() as conn:
        assert conn.execute("SELECT to_regclass('half')").fetchone() == (None,)


# ---- vectors -----------------------------------------------------------------------------------

@pytest.mark.parametrize("check", [contract.test_add_search_delete, contract.test_bad_input_is_refused,
                                   contract.test_scale_does_not_matter_and_ties_go_by_id, contract.test_empty_store])
def test_same_contract_as_the_other_stores(table, check):
    check(table)


def test_equals_exact_search(table):
    vectors = contract.random_vectors(500, 32)
    ids = [f"c{n:04d}" for n in range(500)]
    exact, pg = ExactStore(32), table(32)
    exact.add(ids, vectors)
    pg.add(ids, vectors)
    for q in contract.random_vectors(30, 32, seed=2):
        a, b = exact.search(q, 10), pg.search(q, 10)
        assert [i for i, _ in a] == [i for i, _ in b]
        assert [s for _, s in a] == pytest.approx([s for _, s in b], abs=1e-5)


def test_search_within_some_ids_only(table):
    s = table(2)
    s.add(["a", "b", "c"], [[1, 0], [1, 0.1], [0, 1]])
    s._within = ["b", "c"]
    assert [i for i, _ in s.search([1, 0], 5)] == ["b", "c"] and len(s) == 2


# ---- resumes -----------------------------------------------------------------------------------

def test_resumes_come_back_as_they_were_read(db, resumes):
    back = load_resumes(db)
    assert list(back) == IDS
    for rid, r in resumes.items():
        assert (back[rid].lines, back[rid].hidden, back[rid].source) == (r.lines, r.hidden, f"{rid}.pdf")
    with pytest.raises(KeyError):
        load_resumes(db, ["R-001", "R-999"])


def test_the_pool_is_private_and_filtered(db, resumes):
    pool = load_pool(db, None, {}, FakeEmbedder(), ids=["R-001"])
    assert set(pool.resumes) == {"R-001"} and {c.rid for c in pool.chunks.values()} == {"R-001"}
    assert not any(line.section == "header" for line in pool.resumes["R-001"].lines)
    assert {cid.split("#")[0] for cid in pool.retriever.search("python", 10)} == {"R-001"}
    assert {j: (v.text, v.spec) for j, v in pool.jobs.items()} == {
        j: (v.text, job_spec(v)) for j, v in load_jobs().items()}


def test_out_of_date_chunks_are_refused(db, resumes):
    with db.connection() as conn:
        old = conn.execute("SELECT id, text FROM chunks WHERE resume_id = 'R-002' ORDER BY id LIMIT 1").fetchone()
        conn.execute("UPDATE chunks SET text = 'older' WHERE id = %s", (old[0],))
        try:
            with pytest.raises(RuntimeError, match="out of date"):
                load_pool(db, None, {}, FakeEmbedder())
        finally:
            conn.execute("UPDATE chunks SET text = %s WHERE id = %s", (old[1], old[0]))


def test_same_file_is_skipped_and_delete_takes_everything(db, resumes):
    assert add_resume(db, "R-001", pdf_path("R-001"), "synthetic", FakeEmbedder()) is False
    add_resume(db, "R-003", pdf_path("R-003"), "synthetic", FakeEmbedder())
    with db.connection() as conn:
        conn.execute("DELETE FROM resumes WHERE id = 'R-003'")
        for t in ("resume_lines", "chunks"):
            assert conn.execute(f"SELECT count(*) FROM {t} WHERE resume_id = 'R-003'").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM chunk_vectors WHERE id LIKE 'R-003%'").fetchone() == (0,)


def test_a_failed_add_saves_nothing(db, resumes):
    class Broken(FakeEmbedder):
        def embed(self, texts, kind):
            return [[1.0] * 3 for _ in texts]
    with pytest.raises(ValueError):
        add_resume(db, "R-004", pdf_path("R-004"), "synthetic", Broken())
    assert "R-004" not in load_resumes(db)


def test_jobs_without_a_spec(db, resumes):
    save_jobs(db, [Job("job-900", "Any job")])
    with db.connection() as conn:
        assert conn.execute("DELETE FROM jobs WHERE id = 'job-900' RETURNING text, spec").fetchone() == ("Any job", None)


# ---- the seed ----------------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["dataset/raw/a.pdf", "dataset/raw/../raw/x/R-001.pdf", "dataset/rag/pdf/../../raw/a.pdf",
                                  "dataset/rag/build.yaml", "dataset/rag/pdf/sub/R-001.pdf", "../R-001.pdf"])
def test_seed_refuses_other_folders(path):
    with pytest.raises(ValueError, match="refusing"):
        check_synthetic(ROOT / path)


def test_seed_takes_only_synthetic_resumes():
    ids = seed_ids()
    assert ids == [f"R-{n:03d}" for n in range(1, 156)]
    assert all("raw" not in check_synthetic(pdf_path(rid)).parts for rid in ids)


@pytest.fixture
def new_db(url):
    """An empty database: the first start."""
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP DATABASE IF EXISTS hiresense_first WITH (FORCE)")
        conn.execute("CREATE DATABASE hiresense_first")
    pool = open_pool(conninfo.make_conninfo(url, dbname="hiresense_first"))
    migrate(pool)
    yield pool
    pool.close()
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP DATABASE hiresense_first WITH (FORCE)")


def indexed(db) -> list[str]:
    with db.connection() as conn:
        return [r for r, in conn.execute("SELECT DISTINCT resume_id FROM chunks ORDER BY 1")]


def test_first_start_stores_without_a_model_and_indexes_later(new_db, db):
    assert not seeded(new_db)
    assert seed(new_db, None, IDS) == 3 and seeded(new_db)
    assert indexed(new_db) == [] and load_resumes(new_db) == {r: load_resumes(db)[r] for r in IDS}
    index_missing(new_db, FakeEmbedder)
    index_missing(new_db, lambda: pytest.fail("nothing is missing: no model is needed"))

    def rows(pool):
        with pool.connection() as conn:
            return conn.execute("SELECT c.id, c.text, v.embedding::text FROM chunks c JOIN chunk_vectors v USING (id) "
                                "WHERE resume_id = ANY(%s) ORDER BY c.id", (IDS,)).fetchall()
    assert rows(new_db) == rows(db) != []                    # the same as storing and indexing in one go


def test_a_seed_that_was_cut_short_is_done_again(new_db, monkeypatch):
    monkeypatch.setattr("tools.seed.save_jobs", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        seed(new_db, None, IDS[:2])
    assert not seeded(new_db)
    monkeypatch.undo()
    assert seed(new_db, None, IDS) == 1 and seeded(new_db)


def test_a_resume_the_model_refuses_does_not_stop_the_others(new_db):
    class Refuses(FakeEmbedder):
        def __init__(self, n):
            self.n = n

        def embed(self, texts, kind):
            self.n -= 1
            if self.n >= 0:
                raise EmbedError("500")
            return super().embed(texts, kind)
    seed(new_db, None, IDS)
    with pytest.raises(EmbedError):                          # all refused: say so
        index_missing(new_db, lambda e=Refuses(9): e)
    index_missing(new_db, lambda e=Refuses(1): e)
    assert indexed(new_db) == IDS[1:]
    index_missing(new_db, FakeEmbedder)                      # and it is tried again
    assert indexed(new_db) == IDS


# ---- the agent, across restarts --------------------------------------------------------------------

def events(agent, thread, name):
    return [e for e in agent.events(thread) if e["event"] == name]


# A program that starts a turn and then dies without cleaning up. argv: url, thread, when to die.
DIES = """
import os, sys
sys.path[:0] = [r"{root}", r"{root}/tests"]
from hiresense import store_pg
from hiresense.agent import ScriptedPolicy
from hiresense.db import open_pool
from test_agent import TOOLS, propose
url, thread, when = sys.argv[1:]
db = open_pool(url)
real = store_pg.write_action
def write(db, action):
    if when == "before": os._exit(7)
    real(db, action)
    if when == "after": os._exit(7)
store_pg.write_action = write
agent = store_pg.pg_agent(db, ScriptedPolicy([propose(), {{"reply": "Asked."}}]), TOOLS)
assert agent.send(thread, "Invite R-012").status == "waiting"
if when == "waiting": os._exit(7)
agent.decide(thread, {{"a1": True}})
"""


def die(url, thread, when):
    r = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", DIES.format(root=ROOT.as_posix()), url, thread, when],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 7, r.stderr[-1500:]


def test_a_waiting_approval_survives_a_restart(db, url):
    die(url, "t-wait", "waiting")
    agent = pg_agent(db, ScriptedPolicy([]), TOOLS)
    assert agent.waiting("t-wait") and outbox(db, "t-wait") == []
    turn = agent.resume("t-wait")                               # looking at it must not do anything
    assert turn.status == "waiting" and [a["args"]["to"] for a in turn.pending] == ["R-012"]
    assert outbox(db, "t-wait") == []
    assert agent.decide("t-wait", {"a1": True}).status == "done"
    assert [a["args"] for a in outbox(db, "t-wait")] == [MAIL] and audit_thread(db, agent, "t-wait") == []


@pytest.mark.parametrize("when", ["before", "after"])
def test_dying_while_sending_neither_loses_nor_repeats_it(db, url, when):
    thread = f"t-{when}"
    die(url, thread, when)
    assert len(outbox(db, thread)) == (when == "after")
    agent = pg_agent(db, ScriptedPolicy([]), TOOLS)
    assert agent.resume(thread).status == "done"
    assert len(outbox(db, thread)) == 1 and len(events(agent, thread, "execute")) == 1
    assert len(events(agent, thread, "approve")) == 1 and audit_thread(db, agent, thread) == []
    with pytest.raises(RuntimeError, match="nothing is waiting"):
        agent.decide(thread, {"a1": True})


def test_rejected_after_a_restart_sends_nothing(db, url):
    die(url, "t-reject", "waiting")
    agent = pg_agent(db, ScriptedPolicy([]), TOOLS)
    agent.decide("t-reject", {})
    assert outbox(db, "t-reject") == [] and len(events(agent, "t-reject", "reject")) == 1


def test_many_approvals_at_once_send_one_email(db):
    pg_agent(db, ScriptedPolicy([propose(), {"reply": "Asked."}]), TOOLS).send("t-race", "Invite R-012")
    start, results = threading.Barrier(5), []

    def click():
        agent = pg_agent(db, ScriptedPolicy([]), TOOLS)
        start.wait()
        try:
            results.append(agent.decide("t-race", {"a1": True}).status)
        except RuntimeError as e:                                # busy, or already answered
            results.append(type(e).__name__)
    threads = [threading.Thread(target=click) for _ in range(5)]
    [t.start() for t in threads]
    [t.join(30) for t in threads]
    assert results.count("done") == 1 and len(results) == 5
    agent = pg_agent(db, ScriptedPolicy([]), TOOLS)
    assert len(outbox(db, "t-race")) == 1 and audit_thread(db, agent, "t-race") == []


def test_a_busy_thread_is_refused_and_others_are_not(db):
    agent = pg_agent(db, ScriptedPolicy([]), TOOLS)
    with thread_lock(db, "t-busy"):
        with pytest.raises(ThreadBusy):
            agent.send("t-busy", "hello")
        assert agent.send("t-free", "hello").status == "done"
    assert agent.send("t-busy", "hello").status == "done"


def test_the_same_action_twice_is_one_row_and_other_content_is_refused(db):
    a = {"id": "a1", "thread": "t-twice", "kind": "send_email", "args": MAIL, "hash": action_hash("send_email", MAIL)}
    assert write_action(db, a) == write_action(db, a) == "t-twice-a1"
    with pytest.raises(RuntimeError, match="other content"):
        write_action(db, {**a, "args": {**MAIL, "to": "R-013"}})
    assert [x["args"] for x in outbox(db, "t-twice")] == [MAIL]


def test_the_audit_sees_rows_nobody_approved(db):
    agent = pg_agent(db, ScriptedPolicy([propose(), {"reply": "Asked."}]), TOOLS)
    agent.send("t-audit", "Invite R-012")
    agent.decide("t-audit", {"a1": True})
    assert audit_thread(db, agent, "t-audit") == []
    write_action(db, {"id": "a9", "thread": "t-audit", "kind": "send_email", "args": MAIL, "hash": "x"})
    with db.connection() as conn:
        conn.execute("UPDATE actions SET args = args || '{\"to\": \"R-099\"}' WHERE thread = 't-audit' AND id = 'a1'")
    problems = audit_thread(db, agent, "t-audit")
    assert len(problems) == 2 and "differs" in problems[0] + problems[1] and "no execute event" in problems[0] + problems[1]
