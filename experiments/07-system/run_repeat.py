"""Step 6.5 — does the model give the same answer when it is really asked again?

    .venv/Scripts/python.exe -I -B -X utf8 experiments/07-system/run_repeat.py

Parity (run_parity.py) compares answers from the cache, so it says nothing about this. Here the cache
is off: the same prompt goes to the model 4 times, with other prompts in between, as in real use.
  F2  12 pairs: 6 resumes x 2 jobs          the score (0-12) and the order of the 6
  F3  10 dev questions of Phase 4           the resumes in the answer
Synthetic dev data. No target: this was not foreseen in the plan (§5).

    … run_repeat.py --why      Added after the first result: rounds 2-4 were all alike and only round
                               1 differed. Is it chance, or what the model server did before? The 12
                               pairs again, each time with the model loaded anew: in the same order
                               twice, then in reverse. Writes repeat-why.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

from hiresense.agent_tools import SEARCH_K, build_pool, load_jobs  # noqa: E402
from hiresense.answer import answer  # noqa: E402
from hiresense.api.engine import TOOL_MODEL  # noqa: E402
from hiresense.embed import RAG_MODELS, CachedEmbedder, OllamaEmbedder  # noqa: E402
from hiresense.judge import judge, private_view  # noqa: E402
from hiresense.ollama_reader import OllamaReader  # noqa: E402
from hiresense.pdf_text import extract  # noqa: E402
from hiresense.questions import read_jsonl  # noqa: E402
from hiresense.retrieve import Dense  # noqa: E402
from hiresense.scenarios import pdf_path, pool_ids  # noqa: E402
from hiresense.store_pg import DIM, EMBED  # noqa: E402
from hiresense.taxonomy import load_taxonomy  # noqa: E402
from hiresense.vectorstore import SqliteVecStore  # noqa: E402

TIMES = 4
PAIRS = {"job-002": ["R-047", "R-041", "R-084", "R-101", "R-080", "R-105"]}
PAIRS["job-005"] = PAIRS["job-002"]


def why() -> int:
    first = json.loads((HERE / "output" / "repeat.json").read_text(encoding="utf-8"))["F2"]["scores"]
    reader, jobs = OllamaReader(TOOL_MODEL, num_predict=1024), load_jobs()
    pairs = [(r, j) for j, rs in PAIRS.items() for r in rs]
    resumes = {r: private_view(extract(pdf_path(r))).resume for r, _ in pairs}
    rounds = {"round_1": {p: s[0] for p, s in first.items()}, "rounds_2_to_4": {p: s[1] for p, s in first.items()}}
    for name, order in (("fresh_same_order", pairs), ("fresh_same_order_again", pairs), ("fresh_reverse_order", pairs[::-1])):
        subprocess.run(["ollama", "stop", TOOL_MODEL], check=True, capture_output=True)
        rounds[name] = {f"{r}|{j}": judge(reader, f"{r}|{j}", resumes[r], jobs[j].text).score for r, j in order}
        print(name, flush=True)
    names = list(rounds)
    report = {"pairs": len(pairs), "same_scores": {f"{a} = {b}": sum(rounds[a][p] == rounds[b][p] for p in first)
                                                   for i, a in enumerate(names) for b in names[i + 1:]},
              "largest_difference": max(max(x[p] for x in rounds.values()) - min(x[p] for x in rounds.values()) for p in first)}
    (HERE / "output" / "repeat-why.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


def main() -> int:
    began = time.time()
    embedder = CachedEmbedder(OllamaEmbedder(EMBED, spec=RAG_MODELS[EMBED]))

    def dense(index):
        index.add_vectors(EMBED, embedder, SqliteVecStore(DIM))
        return [Dense(index, EMBED, embedder)]
    ids = [r for r in pool_ids("dev") if int(r[2:]) <= 150]
    pool = build_pool({r: extract(pdf_path(r)) for r in ids}, load_jobs(), None, load_taxonomy()[1], dense=dense)
    questions = [q for q in read_jsonl() if q.split == "dev"][::14][:10]
    passages = {q.qid: [pool.chunks[c] for c in pool.retriever.search(q.text, SEARCH_K)] for q in questions}
    judging, answering = OllamaReader(TOOL_MODEL, num_predict=1024), OllamaReader(TOOL_MODEL, num_predict=2048)
    scores: dict[tuple[str, str], list[float]] = {(j, r): [] for j, rs in PAIRS.items() for r in rs}
    found: dict[str, list[list[str]]] = {q.qid: [] for q in questions}
    for n in range(TIMES):
        for (job, rid), seen in scores.items():
            seen.append(judge(judging, f"{rid}|{job}", pool.resumes[rid], pool.jobs[job].text).score)
        for q in questions:
            found[q.qid].append(sorted(answer(answering, q.qid, q.text, passages[q.qid], pool.resumes)[0].resumes))
        print(f"round {n + 1}: {time.time() - began:.0f}s", flush=True)

    def order(job, n):
        return sorted(PAIRS[job], key=lambda r: (-scores[job, r][n], r))
    report = {
        "times_asked": TIMES,
        "F2": {"pairs": len(scores), "always_the_same_score": sum(len(set(s)) == 1 for s in scores.values()),
               "largest_difference": max(max(s) - min(s) for s in scores.values()),
               "orders_of_the_6": {j: len({tuple(order(j, n)) for n in range(TIMES)}) for j in PAIRS},
               "scores": {f"{r}|{j}": s for (j, r), s in scores.items()}},
        "F3": {"questions": len(found), "always_the_same_resumes": sum(all(x == f[0] for x in f) for f in found.values()),
               "different": {q: f for q, f in found.items() if any(x != f[0] for x in f)}},
        "minutes": round((time.time() - began) / 60, 1)}
    (HERE / "output" / "repeat.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(why() if "--why" in sys.argv[1:] else main())
