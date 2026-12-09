"""Step 4.4 — retrieve chunks for a question, and measure how well the answers are found.

Retrievers return chunk ids, best first:
    Bm25(index)                       words
    Dense(index, name, embedder)      meaning (cosine of vectors)
    Rrf([a, b, ...])                  Reciprocal Rank Fusion: score = sum of 1 / (60 + rank)

The unit is the CHUNK, because chunks are what the LLM will read (step 4.5): "recall@10" is the
share of a question's answer resumes that have at least one chunk among the top 10 chunks.
A resume with several chunks in the list still counts once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from hiresense.embed import Embedder
from hiresense.questions import Question
from hiresense.ragindex import ChunkIndex

RRF_K = 60          # the constant from Cormack, Clarke & Buettcher (2009); not tuned
DEPTH = 100         # how many chunks each retriever hands to the fusion


class Retriever(Protocol):
    name: str

    def search(self, question: str, k: int) -> list[str]: ...


@dataclass
class Bm25:
    index: ChunkIndex
    name: str = "bm25"

    def search(self, question: str, k: int) -> list[str]:
        return [cid for cid, _ in self.index.bm25(question, k)]


@dataclass
class Dense:
    index: ChunkIndex
    model: str
    embedder: Embedder
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"dense-{self.model.split(':')[0]}"

    def search(self, question: str, k: int) -> list[str]:
        return [cid for cid, _ in self.index.dense(self.model, self.embedder, question, k)]


@dataclass
class Rrf:
    parts: Sequence[Retriever]
    name: str = ""
    k: int = RRF_K
    depth: int = DEPTH

    def __post_init__(self):
        self.name = self.name or "rrf(" + "+".join(p.name for p in self.parts) + ")"

    def search(self, question: str, k: int) -> list[str]:
        score: dict[str, float] = {}
        for part in self.parts:
            for rank, cid in enumerate(part.search(question, self.depth), 1):
                score[cid] = score.get(cid, 0.0) + 1.0 / (self.k + rank)
        return sorted(score, key=lambda c: (-score[c], c))[:k]


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------

def resume_order(chunk_ids: Sequence[str]) -> list[str]:
    """Resume ids in the order their first chunk appears."""
    seen: dict[str, None] = {}
    for cid in chunk_ids:
        seen.setdefault(cid.split("#")[0], None)
    return list(seen)


@dataclass(frozen=True)
class Scored:
    qid: str
    recall: dict[int, float]        # k -> share of answers with a chunk in the top k chunks
    rr: float                       # 1 / rank (in chunks) of the first chunk of any answer; 0 if none
    ndcg10: float                   # over resumes in first-chunk order
    traps_in: dict[int, int]        # k -> trap resumes with a chunk in the top k
    found: dict[int, tuple[str, ...]]   # k -> answer resumes found (for per-resume analysis)


def score(question: Question, chunk_ids: Sequence[str], ks: Sequence[int] = (5, 10, 20)) -> Scored:
    answers = set(question.answers)
    traps = set(question.traps)
    recall, traps_in, found = {}, {}, {}
    for k in ks:
        top = set(resume_order(chunk_ids[:k]))
        found[k] = tuple(sorted(top & answers))
        recall[k] = len(top & answers) / len(answers) if answers else math.nan
        traps_in[k] = len(top & traps)
    rr = 0.0
    for rank, cid in enumerate(chunk_ids, 1):
        if cid.split("#")[0] in answers:
            rr = 1.0 / rank
            break
    order = resume_order(chunk_ids)[:10]
    dcg = sum(1.0 / math.log2(i + 2) for i, rid in enumerate(order) if rid in answers)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(answers), 10)))
    return Scored(question.qid, recall, rr if answers else math.nan, dcg / ideal if ideal else math.nan,
                  traps_in, found)


def mean(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else math.nan
