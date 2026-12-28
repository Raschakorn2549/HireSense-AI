"""Step 6.2 — F1 to F4 as task handlers. Every one calls the library exactly as it was measured.

    F1 profile   Phase 2: qwen3.5:4b reads jobs and degrees (prompt-v4), rules read skills
    F2 ranking   Phase 3: TF-IDF picks the top k, qwen3.5:4b (judge-v1) scores and orders them
    F3 ask       Phase 4: section chunks, BM25 + bge-m3 (RRF), k = 10, qwen3.5:4b (answer-v3)
                 (questions that only name skills never get here: hiresense.find answers them)
    F4 message   Phase 5: granite4.2:3b with agent-v3 on graph-v2, 12 steps per message

Line numbers in results are the PDF's, as HR sees them. The agent's own texts use the numbers
of the private view it reads; GET /resumes/{id} gives both.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from hiresense.agent import Agent, Policy
from hiresense.agent_tools import PROFILE_PROMPT, Pool, Readers, make_tools
from hiresense.answer import answer
from hiresense.api.people import People
from hiresense.api.tasks import Handler, Job, Queue, TaskFailed
from hiresense.embed import Embedder
from hiresense.find import ask as read_question
from hiresense.judge import JudgeError, judge, private_view
from hiresense.match import TfidfMatcher, fit, resume_doc
from hiresense.pdf_text import heading_section
from hiresense.profile import read_profile
from hiresense.store_pg import EMBED, ThreadBusy, index_missing, index_resume, load_pool, load_resumes, pg_agent
from hiresense.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[2]
TOOL_MODEL = "qwen3.5:4b-q4_K_M"
AGENT_MODEL = "granite4.2:3b"
AGENT_PROMPT = "agent-v3"
AGENT_STEPS = 12
DEFAULT_TOP = 10


@dataclass(frozen=True)
class Models:
    readers: Readers
    embedder: Embedder
    policy: Policy


def measured_models(ollama_url: str, cache: Path = ROOT / "cache") -> Models:
    """The models and settings of Phases 2–5, answering from the cache when they can.
    Call it in the thread that will use it: the embedder's SQLite cache stays in its thread."""
    import ollama

    from hiresense.agent_llm import OllamaPolicy
    from hiresense.cache import CachedReader
    from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder
    from hiresense.ollama_reader import OllamaReader

    def reader(num_predict: int) -> CachedReader:
        return CachedReader(OllamaReader(TOOL_MODEL, num_predict=num_predict, base_url=ollama_url), cache / "llm")

    return Models(
        Readers(answer=reader(2048), profile=reader(4096), judge=reader(1024), draft=reader(1024)),
        CachedEmbedder(OllamaEmbedder(EMBED, host=ollama_url, spec=RAG_MODELS[EMBED]), cache / "embeddings.sqlite"),
        OllamaPolicy(AGENT_MODEL, prompt=AGENT_PROMPT, client=ollama.Client(host=ollama_url), cache_dir=cache / "agent"))


class Engine:
    """Lives in the worker's thread. Models are loaded on first use, the pool when the data changed."""

    def __init__(self, db: ConnectionPool, queue: Queue, models: Callable[[], Models]):
        self.db, self.queue, self._make_models = db, queue, models
        self.people = People(db)
        self._models: Models | None = None
        self._loaded: tuple[str, Pool, dict[str, dict[int, int]], Agent] | None = None
        self.handlers: dict[str, Handler] = {
            "add_resume": self.add_resume, "profile": self.profile, "ranking": self.ranking,
            "ask": self.ask, "message": self.message}

    @property
    def models(self) -> Models:
        if self._models is None:
            self._models = self._make_models()
        return self._models

    def index(self) -> None:
        """Makes every stored resume searchable: the demo data after the first start (stored without
        a model), and an upload whose own task failed because Ollama was off."""
        index_missing(self.db, lambda: self.models.embedder)

    def _load(self) -> tuple[str, Pool, dict[str, dict[int, int]], Agent]:
        """The pool, private line number -> PDF line number per resume, and the agent over that pool."""
        self.index()
        with self.db.connection() as conn:
            version = conn.execute(
                "SELECT md5(coalesce((SELECT string_agg(id || pdf_sha256, ',' ORDER BY id) FROM resumes r WHERE EXISTS "
                "(SELECT 1 FROM chunks WHERE resume_id = r.id)), '')) || md5(coalesce((SELECT string_agg(id || text "
                "|| coalesce(spec::text, ''), ',' ORDER BY id) FROM jobs), ''))").fetchone()[0]
        if self._loaded is None or self._loaded[0] != version:
            m = self.models
            pool = load_pool(self.db, m.readers, load_taxonomy()[1], m.embedder)
            if not pool.resumes:
                raise TaskFailed("There are no resumes yet.")
            lines = {rid: private_view(r).original for rid, r in load_resumes(self.db, list(pool.resumes)).items()}
            self._loaded = (version, pool, lines, pg_agent(self.db, m.policy, make_tools(pool), AGENT_STEPS))
        return self._loaded

    # ---- F1 ----

    def add_resume(self, job: Job) -> dict:
        index_resume(self.db, job.payload["resume"], self.models.embedder)
        return self.profile(job)

    def profile(self, job: Job) -> dict:
        rid = job.payload["resume"]
        resume = load_resumes(self.db, [rid])[rid]
        ext = read_profile(rid, resume, self.models.readers.profile, load_taxonomy()[1], PROFILE_PROMPT).extraction
        with self.db.connection() as conn:
            conn.execute("INSERT INTO profiles (resume_id, extraction) VALUES (%s, %s) ON CONFLICT (resume_id) "
                         "DO UPDATE SET extraction = excluded.extraction, created_at = now()",
                         (rid, Jsonb(ext.model_dump(mode="json"))))
        return {"resume": rid}

    # ---- F2 ----

    def ranking(self, job: Job) -> dict:
        _, pool, lines, _ = self._load()
        opening = pool.jobs[job.payload["job"]]
        ids = job.payload["resumes"] or list(pool.resumes)
        if missing := [r for r in ids if r not in pool.resumes]:
            raise TaskFailed(f"{missing[0]} is not ready yet: it is still being read.")
        docs = {rid: resume_doc(rid, r) for rid, r in pool.resumes.items()}
        tfidf = TfidfMatcher(fit([d.text for d in docs.values()]))
        first = {rid: tfidf.score(docs[rid], opening).score for rid in ids}
        top = sorted(ids, key=lambda r: (-first[r], r))[:job.payload["top"]]
        rows, failed = [], []
        for n, rid in enumerate(top):
            job.progress(n, len(top))
            try:
                j = judge(pool.readers.judge, f"{rid}|{opening.id}", pool.resumes[rid], opening.text, lines[rid])
            except JudgeError as e:
                failed.append({"resume": rid, "why": e.kind})
                continue
            rows.append({"resume": rid, "score": j.score, "points": j.points, "reasons": list(j.reasons)})
        rows.sort(key=lambda r: (-r["score"], -first[r["resume"]], r["resume"]))
        return {"job": opening.id, "considered": len(ids), "rows": rows, "failed": failed}

    # ---- F3 ----

    def ask(self, job: Job) -> dict:
        _, pool, lines, _ = self._load()
        question = job.payload["question"]
        passages = [pool.chunks[c] for c in pool.retriever.search(question, pool.k)]
        asked = self.people.find(read_question(question, load_taxonomy()[1]))
        if job.payload.get("nearby"):
            # HR chose to see what comes closest in meaning. No model reads it, so nothing is claimed about it.
            near: dict[str, dict[int, str]] = {}
            for c in passages:
                text = {x.no: x.text for x in pool.resumes[c.rid].lines}
                near.setdefault(c.rid, {}).update({lines[c.rid][n]: text[n] for n in range(c.first, c.last + 1)
                                                    if n in text and not heading_section(text[n])})
            return {**asked, "question": question, "method": "near", "mentions": [], "unsure": [], "left_out": [], "searched": list(near),
                    "answers": [{"resume": rid, "quotes": [{"line": n, "quote": q} for n, q in sorted(x.items())]} for rid, x in near.items()]}
        found, context = answer(pool.readers.answer, "ask", question, passages, pool.resumes)
        # The model read ten passages. Everyone who names the skill is listed beside its answer.
        return {**asked, "question": question, "method": "model", "searched": list(context.order),
                "answers": [{"resume": rid, "quotes": [{"line": lines[rid][n], "quote": q} for n, q in found.quotes[rid]]}
                            for rid in found.resumes]}

    # ---- F4 ----

    def message(self, job: Job) -> dict:
        # An approval request may hold the conversation for a moment, even one that is refused.
        for _ in range(100):
            try:
                return self._message(job)
            except ThreadBusy:
                time.sleep(0.1)
        raise TaskFailed("The conversation is busy. Send the message again.")

    def _message(self, job: Job) -> dict:
        *_, agent = self._load()
        thread = job.payload["thread"]
        sent = sum(m["role"] == "user" for m in agent.state(thread).get("messages", []))
        if "turn" not in job.payload:
            job.payload["turn"] = sent
            self.queue.update(job.id, payload=job.payload)
        elif sent > job.payload["turn"]:                 # a second attempt, and the agent has the message
            return {"thread": thread, "status": agent.resume(thread).status}
        return {"thread": thread, "status": agent.send(thread, job.payload["text"]).status}
