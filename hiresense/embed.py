"""Step 3.4 — embeddings: B3 scores a resume by the cosine of its vector and the job's.

    job ──► "query" vector ─┐
                            ├─► cosine ──► Match
    resume ─► "document" vector(s)  (whole text, or one per section, weighted)

Vectors come from a local Ollama model (OllamaEmbedder) and are cached on disk (CachedEmbedder,
cache/embeddings.sqlite, git-ignored: the vectors are of real resumes too). Tests use
HashEmbedder, which needs no model.

Ollama is called with truncate=False: a text longer than the context is never silently shortened
(the lesson of findings #40). It gets no vector (None); B3 ranks it last and the run counts it.
Vectors are float32 whether they come from Ollama or the cache, so a rerun gives equal scores.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import urllib.error
import urllib.request
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from hiresense.match import Doc, Job, Match

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "embeddings.sqlite"


@dataclass(frozen=True)
class EmbedModel:
    name: str
    query_prefix: str = ""          # put in front of a job description (the query side)
    document_prefix: str = ""       # put in front of a resume
    num_ctx: int = 8192


# Prompt formats from the model cards (checked 2026-12-08, docs/phase-3-plan.md §7):
#   Qwen3-Embedding: "Instruct: {task}\nQuery:{query}" for queries, nothing for documents
#   bge-m3: no instruction on either side
MODELS = {
    "qwen3-embedding:0.6b": EmbedModel(
        "qwen3-embedding:0.6b",
        query_prefix="Instruct: Given a job description, retrieve resumes of candidates who fit the job\nQuery:"),
    "bge-m3": EmbedModel("bge-m3"),
}

# Phase 4: a question about the candidate pool, against resume passages (chunks).
RAG_MODELS = {
    "qwen3-embedding:0.6b": EmbedModel(
        "qwen3-embedding:0.6b",
        query_prefix="Instruct: Given a question about job candidates, retrieve resume passages that answer it\nQuery:"),
    "bge-m3": EmbedModel("bge-m3"),
}


Vector = array      # array("f"): float32, a quarter of the memory of a list of floats

TOO_LONG = "exceeds the context length"


class EmbedError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], role: str) -> list[Vector | None]: ...   # role: "query" | "document"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class OllamaEmbedder:
    """127.0.0.1, not "localhost": on Windows, localhost tries IPv6 first and every request
    waited ~2 s (measured 2026-12-08). One text per request was the fastest here (0.1 s per
    resume on an RTX 3060 6 GB), faster than batches of 16."""

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", batch: int = 1,
                 spec: EmbedModel | None = None):
        self.spec = spec or MODELS[model]          # spec: another task's prefixes (RAG_MODELS)
        self.name = model
        self.host = host
        self.batch = batch
        self._digest: str | None = None

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(self.host + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise EmbedError(f"{self.name}: {exc.code} {exc.read().decode()[:200]}") from exc

    @property
    def digest(self) -> str:
        """The model's digest, so a re-pulled model never reuses old vectors."""
        if self._digest is None:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=30) as response:
                models = json.loads(response.read())["models"]
            wanted = {self.name, self.name + ":latest"}
            found = [m["digest"] for m in models if m["name"] in wanted or m["model"] in wanted]
            if not found:
                raise EmbedError(f"{self.name} is not pulled")
            self._digest = found[0]
        return self._digest

    def prepared(self, text: str, role: str) -> str:
        prefix = self.spec.query_prefix if role == "query" else self.spec.document_prefix
        return prefix + text

    def _embed(self, inputs: list[str]) -> list[Vector]:
        reply = self._post("/api/embed", {"model": self.name, "input": inputs, "truncate": False,
                                          "options": {"num_ctx": self.spec.num_ctx}})
        return [array("f", v) for v in reply["embeddings"]]

    def _embed_or_split(self, inputs: list[str]) -> list[Vector | None]:
        """One request; if a text in it is too long, split the batch in halves to find it."""
        try:
            return self._embed(inputs)
        except EmbedError as exc:
            if TOO_LONG not in str(exc):
                raise
            if len(inputs) == 1:
                return [None]
            half = len(inputs) // 2
            return self._embed_or_split(inputs[:half]) + self._embed_or_split(inputs[half:])

    def embed(self, texts: list[str], role: str) -> list[Vector | None]:
        out: list[Vector | None] = []
        for i in range(0, len(texts), self.batch):
            out += self._embed_or_split([self.prepared(t, role) for t in texts[i:i + self.batch]])
        return out


class CachedEmbedder:
    """Vectors kept in SQLite by hash of (model, digest, role, prefixed text, context size)."""

    def __init__(self, inner: OllamaEmbedder, path: Path = CACHE):
        self.inner = inner
        self.name = inner.name
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vec BLOB)")
        self._memory: dict[str, Vector | None] = {}
        self.hits = self.misses = 0

    def _key(self, text: str, role: str) -> str:
        payload = [self.inner.name, self.inner.digest, role, self.inner.prepared(text, role), self.inner.spec.num_ctx]
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def embed(self, texts: list[str], role: str) -> list[Vector | None]:
        keys = [self._key(t, role) for t in texts]
        missing = []
        for key, text in zip(keys, texts):
            if key in self._memory:
                continue
            row = self._db.execute("SELECT vec FROM vectors WHERE key = ?", (key,)).fetchone()
            if row:
                self._memory[key] = None if row[0] is None else array("f", row[0])
                self.hits += 1
            elif text not in missing:
                missing.append(text)
        if missing:
            vectors = self.inner.embed(missing, role)
            self.misses += len(missing)
            for text, vec in zip(missing, vectors):
                key = self._key(text, role)
                self._memory[key] = vec
                self._db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                                 (key, None if vec is None else vec.tobytes()))
            self._db.commit()
        return [self._memory[k] for k in keys]


@dataclass
class HashEmbedder:
    """A stand-in for tests: words hashed into a fixed number of buckets. No model needed."""
    dim: int = 64
    name: str = "hash"
    calls: int = 0

    max_words: int | None = None        # longer texts get no vector, like Ollama's context limit

    def embed(self, texts: list[str], role: str) -> list[Vector | None]:
        self.calls += 1
        out: list[Vector | None] = []
        for text in texts:
            words = re.findall(r"[a-z0-9+#.]+", text.lower())
            if self.max_words is not None and len(words) > self.max_words:
                out.append(None)
                continue
            vec = array("f", [0.0] * self.dim)
            for word in words:
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            out.append(vec)
        return out


@dataclass(frozen=True)
class EmbeddingMatcher:
    """B3. With `weights`, each resume section is embedded on its own and the cosines are
    averaged with those weights (over the sections the resume has); otherwise the whole text."""
    embedder: object = field(hash=False, compare=False)
    weights: tuple[tuple[str, float], ...] | None = None
    label: str = ""

    @property
    def name(self) -> str:
        return f"B3-{self.embedder.name}{'-' + self.label if self.label else ''}"

    def prepare(self, docs: list[Doc], jobs: list[Job]) -> dict:
        """Embed everything first, so scoring only reads vectors; returns counts for the report."""
        start = time.perf_counter()
        self.embedder.embed(sorted({j.text for j in jobs}), "query")
        texts = sorted({d.text for d in docs} if self.weights is None else
                       {text for d in docs for _, text in d.sections if text})
        vectors = self.embedder.embed(texts, "document")
        return {"texts_embedded": len(texts), "too_long": sum(v is None for v in vectors),
                "embed_seconds": round(time.perf_counter() - start, 1)}

    def section_sims(self, doc: Doc, job: Job) -> dict[str, float | None]:
        """Cosine of the job with each non-empty section (None: too long to embed)."""
        query = self.embedder.embed([job.text], "query")[0]
        if query is None:
            raise EmbedError(f"job {job.id} is too long for {self.embedder.name}")
        parts = [(name, text) for name, text in doc.sections if text]
        vectors = self.embedder.embed([text for _, text in parts], "document")
        return {name: None if v is None else cosine(query, v) for (name, _), v in zip(parts, vectors)}

    def score(self, doc: Doc, job: Job) -> Match:
        if self.weights is None:
            query = self.embedder.embed([job.text], "query")[0]
            if query is None:
                raise EmbedError(f"job {job.id} is too long for {self.embedder.name}")
            vec = self.embedder.embed([doc.text], "document")[0]
            if vec is None:
                return Match(-math.inf, ("too long to embed",))
            return Match(cosine(query, vec))
        return combine(self.section_sims(doc, job), self.weights)


def combine(sims: dict[str, float | None], weights: tuple[tuple[str, float], ...]) -> Match:
    """Weighted mean of the section cosines, over the sections the resume has. A resume with
    none of them (or only ones too long to embed) is ranked last."""
    present = [(name, w) for name, w in weights if w and sims.get(name) is not None]
    if not present:
        return Match(-math.inf, ("no section to compare",))
    total = sum(w for _, w in present)
    reasons = tuple(f"{name} {sims[name]:.2f}" for name, _ in present)
    return Match(sum(w * sims[name] for name, w in present) / total, reasons)
