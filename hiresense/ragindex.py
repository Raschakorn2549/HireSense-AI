"""Step 4.3 — the chunk index: BM25 over chunk words, and chunk vectors in a vector store.

    index = ChunkIndex(chunks)
    index.add_vectors("qwen3-embedding:0.6b", embedder, store)   # any VectorStore
    index.bm25(question, k)            -> [(chunk id, score), ...]
    index.dense(name, embedder, q, k)  -> [(chunk id, cosine), ...]

BM25 statistics (document frequency, average length) come from the indexed chunks themselves:
the collection is what a search engine is allowed to know, the questions are not used.
Retrieval methods and fusion (RRF) are step 4.4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from hiresense.chunk import Chunk
from hiresense.embed import Embedder
from hiresense.match import _counts, fit, tokens
from hiresense.vectorstore import VectorStore


@dataclass
class ChunkIndex:
    chunks: list[Chunk]
    k1: float = 1.2
    b: float = 0.75
    stores: dict[str, VectorStore] = field(default_factory=dict)
    too_long: dict[str, list[str]] = field(default_factory=dict)   # chunks a model could not embed

    def __post_init__(self):
        self.by_id = {c.cid: c for c in self.chunks}
        if len(self.by_id) != len(self.chunks):
            raise ValueError("chunk ids must be unique")
        self.stats = fit([c.text for c in self.chunks])

    # ---- lexical ------------------------------------------------------------------------------
    def bm25(self, question: str, k: int) -> list[tuple[str, float]]:
        terms = set(tokens(question))
        n, avg = self.stats.n_docs, self.stats.avg_len
        idf = {t: math.log(1 + (n - self.stats.df.get(t, 0) + 0.5) / (self.stats.df.get(t, 0) + 0.5)) for t in terms}
        scored = []
        for c in self.chunks:
            counts = _counts(c.text)
            norm = self.k1 * (1 - self.b + self.b * sum(counts.values()) / avg)
            s = sum(idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm) for t in terms if counts.get(t))
            if s > 0:
                scored.append((c.cid, s))
        return sorted(scored, key=lambda p: (-p[1], p[0]))[:k]

    # ---- dense --------------------------------------------------------------------------------
    def add_vectors(self, name: str, embedder: Embedder, store: VectorStore, batch: int = 64) -> None:
        """Embed every chunk into an EMPTY store. Vectors come from the embedder's cache, so
        rebuilding a store costs seconds; a half-filled store is never trusted."""
        if len(store):
            raise ValueError(f"{name}: the store must be empty (it holds {len(store)} vectors)")
        self.stores[name] = store
        self.too_long[name] = []
        for i in range(0, len(self.chunks), batch):
            part = self.chunks[i:i + batch]
            vectors = embedder.embed([c.text for c in part], "document")
            keep = [(c.cid, v) for c, v in zip(part, vectors) if v is not None]
            self.too_long[name] += [c.cid for c, v in zip(part, vectors) if v is None]
            if keep:
                store.add([cid for cid, _ in keep], [list(v) for _, v in keep])

    def dense(self, name: str, embedder: Embedder, question: str, k: int) -> list[tuple[str, float]]:
        (vector,) = embedder.embed([question], "query")
        if vector is None:
            raise ValueError("the question is too long to embed")
        return self.stores[name].search(list(vector), k)
